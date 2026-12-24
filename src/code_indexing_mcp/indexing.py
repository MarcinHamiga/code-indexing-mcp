"""Explicit incremental indexing orchestration."""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import logging
import multiprocessing
import os
import queue
import re
import sqlite3
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil
from filelock import FileLock, Timeout

from . import __version__
from . import scanner as scanner_module
from .embedding import (
    EmbeddedSegment,
    Embedder,
    PassageCandidate,
    PassageEmbedder,
    SegmentingEmbedder,
    SegmentPlan,
    compose_passage,
    pack_vector,
)
from .embedding_worker import TelemetrySource
from .errors import CodeIndexingError, ErrorCode
from .extractor import TreeSitterExtractor
from .git_state import (
    GitProbeOutcome,
    GitState,
    changed_paths_between,
    checkout_head,
    head_snapshot,
    probe_git_state,
)
from .git_state import (
    slot_id as git_slot_id,
)
from .history import HistoryStore
from .memory_budget import check_parent_memory_budget, indexing_memory_budget

# REFERENCE_SCHEMA_VERSION and content_digest (as `_digest`) moved to models.py
# (D3 in docs/plans/2026-09-02-review-remediation-5-application-split-plan.md):
# reference_service.py needs both too, and importing them from here made that a
# sideways dependency between two peer services. Imported here so
# `from .indexing import REFERENCE_SCHEMA_VERSION` (daemon.py) still works.
from .models import (
    REFERENCE_SCHEMA_VERSION as REFERENCE_SCHEMA_VERSION,  # re-exported, see comment above
)
from .models import (
    ExtractedChunk,
    ExtractedDeclarationShape,
    ExtractedReference,
    IndexIssue,
    IndexReport,
    IndexTrigger,
    ProjectInfo,
    ReferenceBackfillReport,
    ReferenceCoverage,
    RunAudit,
    ScannedFile,
    SkippedFile,
    StoredFile,
)
from .models import content_digest as _digest
from .parse_pool import (
    ENVIRONMENT_ERROR_CODES as ENVIRONMENT_ERROR_CODES,
)
from .parse_pool import (
    PARSE_BATCH_FILES,
    PARSE_POOL_MIN_FILES,
    ParseTask,
    ParseWorkerPool,
    WireChunk,
    build_reference_columns,
    process_parse_batch,
    resolve_parse_workers,
)
from .parse_pool import (
    content_rejection as _content_rejection,
)
from .passage_cache import PassageReuseContext
from .progress import IndexProgress, ProgressPublisher
from .scanner import SourceScanner
from .source_io import read_source
from .staging import (
    ChunkRow,
    ReferenceRow,
    StagingJob,
    has_committing_journal,
    recover_staged_commits,
)
from .storage import SCHEMA_VERSION, ActiveIndexTarget, LanceStore, PartitionRef

logger = logging.getLogger(__name__)

# Token windows overlap by at most half a budget, so windowing a file can never
# legitimately double the text its chunks already carried. Exceeding this means
# planning misbehaved; the file is rejected rather than flooding the index.
SEGMENT_TEXT_GROWTH_LIMIT = 2
# One planning request carries its candidates' text to the worker and their
# vectors back. Grouping keeps that round trip bounded on files that extract
# into thousands of chunks, and keeps a retry from re-embedding the whole file.
CANDIDATE_GROUP_CHARS = 512 * 1024
CANDIDATE_GROUP_COUNT = 512

_DEFAULT_SCANNER_ITER_SCAN = SourceScanner.iter_scan
_DEFAULT_EXTRACTOR_EXTRACT = TreeSitterExtractor.extract
_DEFAULT_EXTRACTOR_MAKE_CHUNK = TreeSitterExtractor._make_chunk
_DEFAULT_READ_SOURCE = read_source


@dataclass
class _PendingFile:
    record: StoredFile
    chunks: list[ExtractedChunk]
    references: list[ExtractedReference] = field(default_factory=list)
    declarations: list[ExtractedDeclarationShape] = field(default_factory=list)
    source_chars: int = 0
    varying_reference_columns: tuple[list[Any], ...] | None = None
    error: Exception | None = None
    embedded_chunks: int = 0
    emitted_chars: int = 0


@dataclass(frozen=True)
class _PendingCandidate:
    owner: int
    chunk: ExtractedChunk


@dataclass(frozen=True, slots=True)
class _ParsedWorkItem:
    record: StoredFile
    chunks: list[ExtractedChunk] | None
    chunk_tuples: list[WireChunk] | None
    varying_reference_columns: tuple[list[Any], ...] | None
    source_chars: int
    byte_count: int
    staged_ref_count: int
    reference_extraction_ns: int
    chunk_count: int
    embedding_chars: int


@dataclass(frozen=True, slots=True)
class _ScanBatchEvent:
    items: list[tuple[Any, ...]]
    cum_scan_ns: int
    cum_parse_ns: int


@dataclass(frozen=True, slots=True)
class _ParsedBatchEvent:
    files: list[_ParsedWorkItem]
    cum_scan_ns: int
    cum_parse_ns: int


@dataclass(frozen=True, slots=True)
class _ProducerDoneEvent:
    cum_scan_ns: int
    cum_parse_ns: int


@dataclass(frozen=True, slots=True)
class _ProducerErrorEvent:
    error: BaseException
    cum_scan_ns: int
    cum_parse_ns: int


_ProducerEvent = _ScanBatchEvent | _ParsedBatchEvent | _ProducerDoneEvent | _ProducerErrorEvent


def _candidate_groups(
    candidates: list[_PendingCandidate],
) -> Iterator[list[_PendingCandidate]]:
    """Split cross-file candidates into bounded worker round trips."""
    group: list[_PendingCandidate] = []
    characters = 0
    for candidate in candidates:
        if group and (
            len(group) >= CANDIDATE_GROUP_COUNT
            or characters + len(candidate.chunk.embedding_text) > CANDIDATE_GROUP_CHARS
        ):
            yield group
            group = []
            characters = 0
        group.append(candidate)
        characters += len(candidate.chunk.embedding_text)
    if group:
        yield group


@dataclass
class _PhaseTimer:
    """Accumulate wall time per indexing phase across an interleaved run."""

    totals: dict[str, int] = field(default_factory=dict)

    @contextlib.contextmanager
    def measure(self, phase: str) -> Iterator[None]:
        started = time.monotonic_ns()
        try:
            yield
        finally:
            self.totals[phase] = self.totals.get(phase, 0) + (time.monotonic_ns() - started)

    def milliseconds(self, phase: str) -> int:
        return self.totals.get(phase, 0) // 1_000_000


#: A file whose replacement failed is retried on later runs (its size and mtime
#: are not trusted as "unchanged") until this many consecutive attempts have
#: failed on the same file version; after that it is left alone until the file
#: changes or the index is forced. The count lives in the stored error string
#: so no schema change is needed.
MAX_FAILED_ATTEMPTS = 3
_FAILED_ATTEMPTS = re.compile(r" \[failed attempts: (\d+)\]$")


def _failed_attempts(error: str | None) -> int:
    match = _FAILED_ATTEMPTS.search(error or "")
    return int(match.group(1)) if match else 1


# Git's "racy clean" rule. A file modified within one filesystem timestamp tick
# of being indexed can be edited again to the same size without its mtime moving,
# so size and mtime cannot vouch for it. Only filesystems with coarse timestamps
# are exposed, and they show themselves: a whole-second mtime is the signature
# of 1 s or 2 s granularity (a nanosecond-granular filesystem lands on an exact
# second about once in a billion writes). Restricting the rule to those rows
# keeps it from re-hashing every recently indexed file on ordinary filesystems.
# The slack covers the coarsest common granularity (FAT, 2 s); re-verifying a
# racy row restamps ``indexed_at``, so it stops being racy once the window
# passes and the extra hashing is bounded to files edited moments before a run.
RACY_SLACK_NS = 2_000_000_000
_NS_PER_SECOND = 1_000_000_000


def _is_racy(previous: StoredFile) -> bool:
    return (
        previous.mtime_ns % _NS_PER_SECOND == 0
        and previous.mtime_ns >= previous.indexed_at - RACY_SLACK_NS
    )


def _is_retryable_failure(previous: StoredFile | None) -> bool:
    """True for a stored genuine failure that still has retries left."""
    return (
        previous is not None
        and previous.has_errors
        and previous.error is not None
        and not previous.error.startswith("rejected:")
        and _failed_attempts(previous.error) < MAX_FAILED_ATTEMPTS
    )


@dataclass(frozen=True)
class _ReferenceGap:
    """Which files lack current structural coverage, as read at one moment."""

    existing: dict[str, StoredFile]
    stale_schema_file_ids: set[str]
    missing: dict[str, StoredFile]
    # The finished report when there is no parse work to do, else None.
    settled: ReferenceBackfillReport | None


@dataclass(frozen=True)
class _GitGuard:
    """Git identity captured under the index lock and re-verified at commit.

    A guard of ``None`` means Git could not be probed at all; there is then no
    selector to verify, and the commit deliberately records no indexed HEAD so
    the next successful probe forces full freshness validation.
    """

    state: GitState
    slot_id: str

    @property
    def selector(self) -> str:
        return f"{self.state.selector_kind.value}:{self.state.selector_value}"


@dataclass
class _IndexScanState:
    """Mutable counters and staging state owned by one index scan."""

    current_paths: set[str] = field(default_factory=set)
    indexed: int = 0
    parsed: int = 0
    embedded: int = 0
    unchanged: int = 0
    metadata_only: int = 0
    removed: int = 0
    skipped: int = 0
    candidates_seen: int = 0
    bytes_read: int = 0
    chunks_extracted: int = 0
    chunks_staged: int = 0
    staged_bytes: int = 0
    skipped_by_reason: dict[str, int] = field(default_factory=dict)
    skipped_samples: list[str] = field(default_factory=list)
    fallback_count: int = 0
    errors: list[IndexIssue] = field(default_factory=list)
    job: StagingJob | None = None
    pending: list[_PendingFile] = field(default_factory=list)
    pending_chunks: int = 0
    pending_chars: int = 0
    reference_extraction_ns: int = 0
    staged_reference_rows: int = 0
    peak_memory_bytes: int = 0
    partition: PartitionRef | None = None
    guard: _GitGuard | None = None

    def record_skip(self, path: str, reason: str) -> None:
        self.skipped += 1
        self.skipped_by_reason[reason] = self.skipped_by_reason.get(reason, 0) + 1
        if len(self.skipped_samples) < 20:
            self.skipped_samples.append(path)

    def add_pending(self, pending_file: _PendingFile) -> None:
        self.pending.append(pending_file)
        self.pending_chunks += len(pending_file.chunks)
        self.pending_chars += sum(len(chunk.embedding_text) for chunk in pending_file.chunks)

    def clear_pending(self) -> None:
        self.pending.clear()
        self.pending_chunks = 0
        self.pending_chars = 0

    def sample_memory(self, process: psutil.Process) -> None:
        # Diagnostics must never turn a successful index into a failure.
        with contextlib.suppress(psutil.Error):
            self.peak_memory_bytes = max(self.peak_memory_bytes, process.memory_info().rss)

    def to_report(self, project_id: str, timer: _PhaseTimer, batch_size: int) -> IndexReport:
        scan_ms = timer.milliseconds("scan")
        parse_ms = timer.milliseconds("parse")
        embed_ms = timer.milliseconds("embed")
        commit_ms = timer.milliseconds("commit")
        return IndexReport(
            project_id=project_id,
            discovered_files=len(self.current_paths),
            indexed_files=self.indexed,
            parsed_files=self.parsed,
            embedded_chunks=self.embedded,
            unchanged_files=self.unchanged,
            metadata_only_files=self.metadata_only,
            removed_files=self.removed,
            skipped_files=self.skipped,
            errors=self.errors,
            scan_duration_ms=scan_ms,
            parse_duration_ms=parse_ms,
            embed_duration_ms=embed_ms,
            commit_duration_ms=commit_ms,
            embedding_backend="cpu",
            embedding_batch_size=batch_size,
            scan_ms=scan_ms,
            parse_ms=parse_ms,
            embed_ms=embed_ms,
            commit_ms=commit_ms,
            fallback_count=self.fallback_count,
            peak_memory_bytes=self.peak_memory_bytes,
            reference_extraction_duration_ms=min(
                self.reference_extraction_ns, timer.totals.get("parse", 0)
            )
            // 1_000_000,
            staged_reference_rows=self.staged_reference_rows,
            failed_files=len(self.errors),
            skip_reasons=self.skipped_by_reason,
            skipped_samples=self.skipped_samples,
            bytes_read=self.bytes_read,
            chunks_extracted=self.chunks_extracted,
            chunks_staged=self.chunks_staged,
            staged_bytes=self.staged_bytes,
        )


class _RunRecord:
    """The audit trail of one indexing or backfill run.

    Owns the whole row lifecycle: the ``running`` insert and pre-run storage
    snapshot on ``start``, and the ``completed``/``failed`` finish with the
    post-run snapshot. A deferred record is started by the run itself once it
    knows real work is about to happen, so a no-op backfill never leaves a
    durable row behind to evict genuine runs from the bounded history window.

    Audit writes are never allowed to break an index (the same rule progress
    publishing follows): a full disk or a runs.sqlite locked past its busy
    timeout costs the audit row, not the run.
    """

    def __init__(
        self,
        *,
        history: HistoryStore | None,
        run_id: str,
        audit: Callable[[], RunAudit],
        snapshot: Callable[[], dict[str, int]],
    ) -> None:
        self._history = history
        self._run_id = run_id
        self._audit = audit
        self._snapshot = snapshot
        self._started = False
        self._storage_before: dict[str, int] = {}

    def start(self) -> None:
        if self._started or self._history is None:
            return
        self._started = True
        self._write(self._history.begin, self._audit())
        self._storage_before = self._snapshot()

    def complete(self, **counters: object) -> None:
        self._finish(state="completed", **counters)

    def fail(self, error: BaseException) -> None:
        # A host may already have received INDEX_BUSY while this job runs in
        # the background. Keep its eventual failure available via index_history,
        # bounded like the per-file issues (empty path denotes a run-level error).
        self._finish(state="failed", errors=[IndexIssue(path="", message=str(error)[:2000])])

    def _finish(self, *, state: str, **counters: object) -> None:
        if not self._started or self._history is None:
            return
        self._write(
            self._history.finish,
            self._run_id,
            state=state,
            finished_at=datetime.now(UTC).isoformat(),
            storage_before=self._storage_before,
            storage_after=self._snapshot(),
            **counters,
        )

    @staticmethod
    def _write(operation: Callable[..., None], *args: object, **kwargs: object) -> None:
        try:
            operation(*args, **kwargs)
        except (sqlite3.Error, OSError):
            logger.warning("Recording audit history failed; the run is unaffected", exc_info=True)


class Indexer:
    def __init__(
        self,
        *,
        store: LanceStore,
        scanner: SourceScanner,
        extractor: TreeSitterExtractor,
        embedder: Embedder,
        lock_directory: Path,
        batch_size: int = 1,
        segment_plan: SegmentPlan | None = None,
        passage_session_factory: Callable[[], AbstractContextManager[PassageEmbedder]]
        | None = None,
        passage_cache_factory: Callable[
            [ProjectInfo, bool], AbstractContextManager[PassageReuseContext]
        ]
        | None = None,
        staging_directory: Path | None = None,
        progress_directory: Path | None = None,
        history: HistoryStore | None = None,
        memory_ceiling_bytes: int = 2 * 1024**3,
        parse_workers: int = 0,
    ) -> None:
        self.memory_ceiling_bytes = memory_ceiling_bytes
        self.parse_workers = parse_workers
        self.store = store
        self.scanner = scanner
        self.extractor = extractor
        self.embedder = embedder
        self.lock_directory = lock_directory
        self.batch_size = batch_size
        self.segment_plan = segment_plan or SegmentPlan(max_items=batch_size)
        self.passage_session_factory = passage_session_factory
        self.passage_cache_factory = passage_cache_factory
        self.staging_directory = staging_directory or lock_directory.parent / "staging"
        self.progress_directory = progress_directory or lock_directory.parent / "progress"
        self.history = history

    def _can_use_parse_pool(self) -> bool:
        """Whether this run can safely offload read/parse work to spawned workers."""
        if multiprocessing.current_process().daemon:
            return False
        if resolve_parse_workers(self.parse_workers, self.memory_ceiling_bytes) <= 1:
            return False
        if (
            type(self.scanner) is not SourceScanner
            or type(self.extractor) is not TreeSitterExtractor
        ):
            return False
        if getattr(scanner_module, "read_source", None) is not getattr(
            scanner_module, "_default_read_source", None
        ):
            return False
        if read_source is not _DEFAULT_READ_SOURCE:
            return False
        if (
            "iter_scan" in self.scanner.__dict__
            or type(self.scanner).iter_scan is not _DEFAULT_SCANNER_ITER_SCAN
        ):
            return False
        if "extract" in self.extractor.__dict__ or "_make_chunk" in self.extractor.__dict__:
            return False
        return (
            TreeSitterExtractor.extract is _DEFAULT_EXTRACTOR_EXTRACT
            and TreeSitterExtractor._make_chunk is _DEFAULT_EXTRACTOR_MAKE_CHUNK
        )

    def index(
        self,
        project: ProjectInfo,
        *,
        partition: PartitionRef | None = None,
        target: ActiveIndexTarget | None = None,
        force: bool = False,
        wait_for_lock: bool = False,
        on_progress: Callable[[IndexProgress], None] | None = None,
        trigger: IndexTrigger = "manual",
    ) -> IndexReport:
        if partition is None and target is not None:
            partition = target.partition
        elif partition is not None and target is not None and partition != target.partition:
            raise ValueError("index partition and target disagree")
        started = time.monotonic_ns()
        run_id = uuid.uuid4().hex
        self.lock_directory.mkdir(parents=True, exist_ok=True)
        global_lock = FileLock(self.lock_directory / "index-global.lock")
        project_lock = FileLock(self.lock_directory / f"{project.id}.lock")
        try:
            with (
                global_lock.acquire() if wait_for_lock else global_lock.acquire(timeout=0),
                project_lock.acquire() if wait_for_lock else project_lock.acquire(timeout=0),
            ):
                if partition is None:
                    try:
                        partition = self.store.active_partition(project.id)
                    except CodeIndexingError as exc:
                        if exc.code is not ErrorCode.PROJECT_NOT_FOUND:
                            raise
                        self.store.upsert_project(
                            project, model_id=self.embedder.model_id, state="pending"
                        )
                        partition = self.store.active_partition(project.id)
                if partition.project_id != project.id:
                    raise ValueError("index partition does not belong to project")
                self._recover_interrupted_commits(project, partition)
                # Capture the checkout identity before scanning. The guard is
                # verified again immediately before the staged commit, so a
                # branch that moved mid-scan can never publish rows into the
                # slot of a branch that no longer exists in the worktree.
                guard = self._capture_git_guard(
                    project,
                    partition,
                    cached_git=target.git_state if target is not None else None,
                )
                progress = ProgressPublisher(
                    project.id,
                    run_id=run_id,
                    trigger=trigger,
                    directory=self.progress_directory,
                    listener=on_progress,
                    slot_id=partition.slot_id,
                    activation_epoch=partition.activation_epoch,
                    selector=guard.selector if guard is not None else None,
                    expected_head=guard.state.head_oid if guard is not None else None,
                )
                rebuild_reason = self.store.incompatibility_reason(
                    project.id, self.embedder.model_id, partition_id=partition.partition_id
                )
                effective_trigger = trigger if rebuild_reason is None else "schema-rebuild"
                with self._recorded_run(
                    project,
                    run_id,
                    effective_trigger,
                    force=force,
                    rebuild_reason=rebuild_reason,
                    partition_id=partition.partition_id,
                ) as record:
                    if rebuild_reason is not None:
                        self._prepare_rebuild(project, rebuild_reason, partition)
                    try:
                        report = self._index_locked(
                            project,
                            partition=partition,
                            force=force,
                            progress=progress,
                            guard=guard,
                        )
                    finally:
                        # Only the run that holds the lock owns the snapshot, so
                        # clearing here can never delete another process's progress.
                        progress.clear()
                    report = report.model_copy(
                        update={
                            "run_id": run_id,
                            "trigger": effective_trigger,
                            "failed_files": len(report.errors),
                        }
                    )
                    record.complete(
                        phase_durations=self._phase_durations(report),
                        eligible_files=report.discovered_files,
                        changed_files=report.indexed_files,
                        unchanged_files=report.unchanged_files,
                        parsed_files=report.parsed_files,
                        failed_files=report.failed_files,
                        removed_files=report.removed_files,
                        skipped_total=report.skipped_files,
                        chunks_extracted=report.chunks_extracted,
                        chunks_embedded=report.embedded_chunks,
                        chunks_staged=report.chunks_staged,
                        staged_bytes=report.staged_bytes,
                        bytes_read=report.bytes_read,
                        skip_reasons=report.skip_reasons,
                        errors=report.errors[:20],
                        skipped_samples=report.skipped_samples[:20],
                        embedding_backend=report.embedding_backend,
                        embedding_fallback_reason=report.embedding_fallback_reason,
                        worker_used=report.worker_used,
                        reused_candidates=report.reused_candidates,
                        reused_segments=report.reused_segments,
                        embedding_cache_setup_ms=report.embedding_cache_setup_ms,
                        embedding_cache_lookup_ms=report.embedding_cache_lookup_ms,
                        embedding_cache_write_ms=report.embedding_cache_write_ms,
                        embedding_cache_status=report.embedding_cache_status,
                    )
        except Timeout as exc:
            raise CodeIndexingError(
                ErrorCode.INDEX_BUSY,
                f"Another indexing job is already active: {project.name}",
                project=project.id,
            ) from exc
        duration_ms = (time.monotonic_ns() - started) // 1_000_000
        return report.model_copy(update={"duration_ms": duration_ms})

    def backfill_references(
        self,
        project: ProjectInfo,
        *,
        partition: PartitionRef | None = None,
        target: ActiveIndexTarget | None = None,
        wait_for_lock: bool = False,
        lock_timeout: float | None = None,
        on_progress: Callable[[IndexProgress], None] | None = None,
        trigger: IndexTrigger = "reference-backfill",
    ) -> ReferenceBackfillReport:
        """Parse missing structural generations without embedding source chunks."""

        if partition is None and target is not None:
            partition = target.partition
        elif partition is not None and target is not None and partition != target.partition:
            raise ValueError("reference partition and target disagree")
        if partition is None:
            try:
                partition = self.store.active_partition(project.id)
            except CodeIndexingError as exc:
                if exc.code is ErrorCode.PROJECT_NOT_FOUND:
                    return ReferenceBackfillReport(project_id=project.id)
                raise
        if partition.project_id != project.id:
            raise ValueError("reference partition does not belong to project")
        if (
            self.store.incompatibility_reason(
                project.id, self.embedder.model_id, partition_id=partition.partition_id
            )
            is not None
        ):
            # An incompatible partition cannot be healed by a parse-only
            # backfill: its rows were written by an older model or schema.
            # Rebuild it with a full embedding run (recorded as its own
            # schema-rebuild audit row), then report every file current so
            # the caller proceeds to serve queries against the fresh index.
            self.index(
                project,
                partition=partition,
                wait_for_lock=wait_for_lock,
                on_progress=on_progress,
                trigger="schema-rebuild",
            )
            # A full rebuild can leave syntax-error files structurally
            # uncovered. Continue through normal backfill accounting so the
            # caller sees those coverage limitations instead of a false clean
            # report.

        # Reference tools call this on every query and the usual answer is
        # "nothing to do". Decide that from a lock-free read so a query never
        # queues behind an unrelated project's index run. A concurrent writer
        # can only make the read look incomplete (it replaces files and
        # references together), which falls through to the locked path.
        with contextlib.suppress(CodeIndexingError):
            early = self._reference_gap(project, partition).settled
            if early is not None:
                return early

        self.lock_directory.mkdir(parents=True, exist_ok=True)
        run_id = uuid.uuid4().hex
        # Backfill writes only this project's tables and never embeds, and
        # every other writer of those tables takes the project lock too, so it
        # does not need the global lock that an unrelated project's index run
        # holds for its whole duration.
        project_lock = FileLock(self.lock_directory / f"{project.id}.lock")
        try:
            with (
                project_lock.acquire(
                    timeout=(-1 if lock_timeout is None else lock_timeout) if wait_for_lock else 0
                ),
                # Deferred: reference tools run a backfill on every query, and
                # the overwhelmingly common outcome is "nothing missing". Only
                # a backfill that actually starts work earns an audit row.
                self._recorded_run(
                    project,
                    run_id,
                    trigger,
                    deferred=True,
                    partition_id=partition.partition_id,
                ) as record,
            ):
                self._recover_interrupted_commits(project, partition)
                # Same contract as index(): capture the checkout identity
                # under the lock so a branch switch while waiting cannot
                # publish progress or staged rows for the wrong selector.
                guard = self._capture_git_guard(
                    project,
                    partition,
                    cached_git=target.git_state if target is not None else None,
                )
                progress = ProgressPublisher(
                    project.id,
                    run_id=run_id,
                    trigger=trigger,
                    directory=self.progress_directory,
                    listener=on_progress,
                    slot_id=partition.slot_id,
                    activation_epoch=partition.activation_epoch,
                    selector=guard.selector if guard is not None else None,
                    expected_head=guard.state.head_oid if guard is not None else None,
                )
                try:
                    report = self._backfill_references_locked(
                        project,
                        partition=partition,
                        progress=progress,
                        run_record=record,
                        guard=guard,
                    )
                finally:
                    progress.clear()
                record.complete(
                    eligible_files=report.files_current,
                    changed_files=report.files_backfilled,
                    failed_files=len(report.incomplete_paths),
                    # Failures live in failed_files and errors; the skip pair
                    # stays in lockstep (skipped_total == sum of the reasons).
                    skipped_total=len(report.stale_paths),
                    skip_reasons=({"stale": len(report.stale_paths)} if report.stale_paths else {}),
                    errors=[
                        IndexIssue(path=path, message="reference extraction incomplete")
                        for path in report.incomplete_paths[:20]
                    ],
                    skipped_samples=report.stale_paths[:20],
                )
                return report
        except Timeout as exc:
            raise CodeIndexingError(
                ErrorCode.INDEX_BUSY,
                f"Another indexing job is already active: {project.name}",
                project=project.id,
            ) from exc

    def _recover_interrupted_commits(self, project: ProjectInfo, partition: PartitionRef) -> None:
        """Roll back a dead writer's ``committing`` journal before writing.

        Called with the project writer lock held, so any journal for this slot
        belongs to a writer that is gone (or to this process's own failed
        rollback). Replaying it later, after a newer commit, would undo that
        commit; restoring it now, before anything is written, cannot. A journal
        that still cannot be rolled back blocks the run: writing on top of it
        would bury the versions it needs.
        """
        root = self.staging_directory
        if not root.is_dir():
            return
        recover_staged_commits(
            root,
            self.store,
            project_id=project.id,
            slot_id=partition.slot_id,
            project_lock_held=True,
        )
        if has_committing_journal(root, project.id, partition.slot_id):
            raise CodeIndexingError(
                ErrorCode.INTERNAL_ERROR,
                f"An interrupted commit for {project.name} could not be rolled back yet; "
                "the index was left untouched. Retry, or restart to run recovery again.",
                project=project.id,
            )

    @contextlib.contextmanager
    def _recorded_run(
        self,
        project: ProjectInfo,
        run_id: str,
        trigger: IndexTrigger,
        *,
        force: bool = False,
        deferred: bool = False,
        rebuild_reason: str | None = None,
        partition_id: str | None = None,
    ) -> Iterator[_RunRecord]:
        """Record one run's audit trail around the body of a locked run.

        Entered after the writer locks are acquired, so a run that never got
        to start (INDEX_BUSY) records nothing. The body calls ``complete`` with
        its counters; any escaping exception marks the run ``failed`` before
        propagating. With ``deferred=True`` nothing is written until the body
        calls ``record.start()``, which it does when real work begins.
        ``rebuild_reason`` names why the partition was replaced, so the audit
        row explains a schema-rebuild run without mislabeling its trigger.
        """

        record = _RunRecord(
            history=self.history,
            run_id=run_id,
            audit=lambda: self._run_audit(
                project, run_id, trigger, force, rebuild_reason=rebuild_reason
            ),
            snapshot=lambda: self._storage_snapshot(project.id, partition_id=partition_id),
        )
        if not deferred:
            record.start()
        try:
            yield record
        except BaseException as exc:
            record.fail(exc)
            raise

    def _run_audit(
        self,
        project: ProjectInfo,
        run_id: str,
        trigger: IndexTrigger,
        force: bool,
        *,
        rebuild_reason: str | None = None,
    ) -> RunAudit:
        """The start-of-run audit row: identity and environment, nothing counted yet."""

        return RunAudit(
            run_id=run_id,
            project_id=project.id,
            trigger=trigger,
            server_version=__version__,
            git_revision=checkout_head(Path(__file__).resolve().parents[2]),
            model_id=self.embedder.model_id,
            schema_version=SCHEMA_VERSION,
            scan_config_hash=hashlib.sha256(project.scan.model_dump_json().encode()).hexdigest()[
                :16
            ],
            force=force,
            pid=os.getpid(),
            started_at=datetime.now(UTC).isoformat(),
            rebuild_reason=rebuild_reason,
        )

    def _prepare_rebuild(self, project: ProjectInfo, reason: str, partition: PartitionRef) -> None:
        """Delete *project*'s partition when its generation is incompatible.

        Called under the writer locks after the run's audit row is written.
        The caller records the reason before calling this method. The registry row and the
        ``.ci-mcp/project.toml`` marker survive the deletion, so a rebuild
        that fails or crashes leaves a registered, re-indexable project; the
        registry row is re-stamped to the current generation because no rows
        remain for the old generation's claim to describe.
        """
        self.store.delete_partition(
            project.id, model_id=self.embedder.model_id, partition_id=partition.partition_id
        )
        logger.warning("Rebuilding incompatible index for %s: %s", project.id, reason)

    @staticmethod
    def _phase_durations(report: IndexReport) -> dict[str, int]:
        durations: dict[str, int] = {}
        for phase in ("scan", "parse", "embed", "commit"):
            value = getattr(report, f"{phase}_ms")
            if value is not None:
                durations[phase] = value
        return durations

    def _storage_snapshot(
        self, project_id: str, *, partition_id: str | None = None
    ) -> dict[str, int]:
        """Best-effort pre/post table versions; empty when there is no partition yet."""

        with contextlib.suppress(Exception):
            physical = partition_id or project_id
            if (self.store.directory / "projects" / physical).exists():
                versions = self.store.table_versions(project_id, partition_id=partition_id)
                return {
                    "files": versions.files,
                    "chunks": versions.chunks,
                    "references": versions.references,
                }
        return {}

    def _reference_gap(self, project: ProjectInfo, partition: PartitionRef) -> _ReferenceGap:
        """Read which files lack current structural coverage, and whether that is final.

        Reads only; takes no lock. The locked backfill recomputes it, so an
        unlocked caller may use ``settled`` to skip taking any lock at all when
        a concurrent writer cannot have changed the answer.
        """

        existing = {
            record.path: record
            for record in self.store.list_files(project.id, partition_id=partition.partition_id)
        }
        coverage_rows = self.store.reference_coverage(
            project.id, partition_id=partition.partition_id
        )
        coverage = {
            row["file_id"]: ReferenceCoverage(
                file_id=row["file_id"],
                path=row["path"],
                content_hash=row["content_hash"],
                schema_version=row["schema_version"],
            )
            for row in coverage_rows
            if row["schema_version"] == REFERENCE_SCHEMA_VERSION
        }
        # Files that still carry rows from a schema version below the current
        # one. The version 4 bump was supposed to discard every generation
        # version 3 wrote (its colliding ids made a project unindexable), but
        # a file routed to `incomplete_paths` -- never re-covered -- kept its
        # old rows forever. Retire them below wherever such a file surfaces,
        # independent of whether its current content can be parsed at all.
        stale_schema_file_ids = {
            row["file_id"]
            for row in coverage_rows
            if row["schema_version"] != REFERENCE_SCHEMA_VERSION
        }
        missing = {
            record.file_id: record
            for record in existing.values()
            if (known := coverage.get(record.file_id)) is None
            or known.content_hash != record.content_hash
        }
        settled: ReferenceBackfillReport | None = None
        if not missing:
            settled = ReferenceBackfillReport(project_id=project.id, files_current=len(existing))
        # A parse-failed file (not a deliberate rejection) with no reference
        # rows of any generation has nothing left to retire and nothing this
        # parse-only pass can add: it stays uncovered until a successful index
        # replaces it. Without this split it is "missing" on every call and
        # each call scans the tree, stages a retirement, and writes an audit
        # row for nothing. The marker is the absence of any row for the file,
        # so no schema change is needed. The reference table must already
        # exist, though: creating it is real work (S8).
        rows_on_file = {row["file_id"] for row in coverage_rows}
        known_incomplete = {
            file_id: record
            for file_id, record in missing.items()
            if record.has_errors
            and not (record.error or "").startswith("rejected:")
            and file_id not in rows_on_file
        }
        if (
            missing
            and len(known_incomplete) == len(missing)
            and self.store.has_reference_table(project.id, partition_id=partition.partition_id)
        ):
            settled = ReferenceBackfillReport(
                project_id=project.id,
                files_current=len(existing) - len(known_incomplete),
                incomplete_paths=sorted(record.path for record in known_incomplete.values()),
            )

        return _ReferenceGap(
            existing=existing,
            stale_schema_file_ids=stale_schema_file_ids,
            missing=missing,
            settled=settled,
        )

    def _backfill_references_locked(
        self,
        project: ProjectInfo,
        *,
        partition: PartitionRef,
        progress: ProgressPublisher,
        run_record: _RunRecord,
        guard: _GitGuard | None = None,
    ) -> ReferenceBackfillReport:
        # Backfill never embeds or re-parses chunks; it must not use its own
        # (always error-free) run to promote a project past whatever state a
        # prior full index earned it (S2 -- e.g. "partial" from a failed
        # index must stay "partial" until a real index run heals it).
        slot = self.store.get_slot(partition.slot_id)
        if slot is not None and slot.state != "pending":
            prior_state = slot.state
        else:
            try:
                prior_state = self.store.project_state(project.id)
            except CodeIndexingError as exc:
                if exc.code is not ErrorCode.PROJECT_NOT_FOUND:
                    raise
                # A marker-resolved project that was never registered -- e.g. it
                # has zero eligible source files, so `_project_is_stale` never
                # called `index()` to register it, or the data directory was
                # wiped while the on-disk marker survived (S11) -- has no prior
                # run to protect. `existing` below reads the same per-project
                # partition this lookup just proved absent, so it comes back
                # empty and the early "nothing missing" return fires before this
                # value would ever be read; it exists only so a future change to
                # that invariant fails safe instead of crashing.
                prior_state = "ready"
        gap = self._reference_gap(project, partition)
        existing = gap.existing
        stale_schema_file_ids = gap.stale_schema_file_ids
        missing = gap.missing
        if gap.settled is not None:
            return gap.settled

        # Real work is about to start; only now does this run earn its audit
        # row. The storage snapshot inside start() still precedes every write.
        run_record.start()
        progress.update(
            phase="extracting_references",
            candidates_total=len(missing),
            force=True,
        )
        job: StagingJob | None = None
        files_checked = 0
        files_backfilled = 0
        incomplete_paths: list[str] = []
        stale_paths: list[str] = []
        seen_file_ids: set[str] = set()

        def staging_job() -> StagingJob:
            nonlocal job
            if job is None:
                job = self._new_staging_job(project, partition)
            return job

        try:
            for item in self._iter_scan(project, existing, read_contents=False, guard=guard):
                if not isinstance(item, ScannedFile):
                    continue
                record = existing.get(item.path.as_posix())
                if record is None or record.file_id not in missing:
                    continue
                seen_file_ids.add(record.file_id)
                files_checked += 1
                progress.update(
                    phase="extracting_references",
                    candidates_seen=files_checked,
                    eligible_files=len(existing),
                    changed_files=files_backfilled,
                    current_path=record.path,
                )
                if record.has_errors:
                    if record.error is not None and record.error.startswith("rejected:"):
                        # Deliberate content rejection (binary/minified) will
                        # never parse -- it is not a parse failure, it is a
                        # permanent, intentional exclusion. A coverage-only
                        # row (zero references, current schema) is durable
                        # proof of that decision, so this file stops showing
                        # up as "missing" -- and being misreported as
                        # `parse_error` -- on every future backfill and query
                        # (S10).
                        staging_job().stage_reference_columns(
                            file_id=record.file_id,
                            project_id=project.id,
                            path=record.path,
                            language=record.language,
                            content_hash=record.content_hash,
                            schema_version=REFERENCE_SCHEMA_VERSION,
                            varying_columns=build_reference_columns(record.file_id, [], []),
                        )
                        staging_job().mark_references_replaced(record.file_id)
                        files_backfilled += 1
                        continue
                    # This file carries has_errors yet has no current coverage:
                    # it never produced a successful generation (a first-time
                    # failure, whose row keeps its own content_hash) or its
                    # coverage is otherwise absent. There is nothing trustworthy
                    # to keep -- any surviving rows would be from an unknown
                    # generation and could target unrelated text at their old
                    # byte offsets. Retire them and leave the file honestly
                    # uncovered until a successful index replaces chunks and
                    # references together. A *changed* file whose replacement
                    # failed keeps its previous content_hash and live
                    # references, so it never reaches this branch (S2).
                    staging_job().mark_references_replaced(record.file_id)
                    incomplete_paths.append(record.path)
                    continue
                try:
                    source, _ = read_source(project.root, item.path, project.scan.max_file_bytes)
                except OSError:
                    stale_paths.append(record.path)
                    continue
                if _content_rejection(source) is not None or _digest(source) != record.content_hash:
                    stale_paths.append(record.path)
                    continue
                try:
                    with indexing_memory_budget(self.memory_ceiling_bytes):
                        extraction = self.extractor.extract(item.path, item.language, source)
                except CodeIndexingError:
                    raise
                except Exception:
                    # A broken parser/query must not erase a prior structural
                    # generation -- it says nothing about whether this file's
                    # own content is valid. Leave this file uncovered so the
                    # next backfill retries it after the extractor is
                    # healthy, but still retire a retired-schema generation:
                    # that is wrong on its own terms, independent of whether
                    # today's extractor run succeeded.
                    if record.file_id in stale_schema_file_ids:
                        staging_job().mark_references_replaced(record.file_id)
                    incomplete_paths.append(record.path)
                    continue
                if extraction.has_errors:
                    # The bytes just read are confirmed (above) to match this
                    # file's current content_hash, so any reference rows
                    # already on file for it -- current schema or not -- are
                    # from a different generation than the one just proven
                    # invalid. Retire them: serving stale byte offsets against
                    # today's bytes is a wrong-edit hazard (S4), strictly
                    # worse than the honest "missing" this file already is.
                    staging_job().mark_references_replaced(record.file_id)
                    incomplete_paths.append(record.path)
                    continue
                staging_job().stage_reference_columns(
                    file_id=record.file_id,
                    project_id=project.id,
                    path=record.path,
                    language=record.language,
                    content_hash=record.content_hash,
                    schema_version=REFERENCE_SCHEMA_VERSION,
                    varying_columns=build_reference_columns(
                        record.file_id,
                        extraction.references,
                        extraction.declarations,
                    ),
                )
                staging_job().mark_references_replaced(record.file_id)
                files_backfilled += 1

            stale_paths.extend(
                record.path for file_id, record in missing.items() if file_id not in seen_file_ids
            )
            if stale_paths:
                # Do not publish a partial generation when the normal index
                # must first make a changed/deleted source and its embeddings
                # consistent with storage.
                if job is not None:
                    job.discard()
                return ReferenceBackfillReport(
                    project_id=project.id,
                    files_checked=files_checked,
                    files_backfilled=files_backfilled,
                    files_current=len(existing) - len(missing),
                    incomplete_paths=sorted(incomplete_paths),
                    stale_paths=sorted(set(stale_paths)),
                )
            progress.update(
                phase="committing",
                candidates_seen=files_checked,
                candidates_total=files_checked,
                eligible_files=len(existing),
                changed_files=files_backfilled,
                current_path=None,
                force=True,
            )
            if job is None:
                # Every file in `missing` errored or was rejected without
                # ever staging anything (a legacy pre-feature partition whose
                # only structural files fail to parse is exactly this case).
                # `has_reference_table` is only ever made true by a commit,
                # so without one it stays false forever and every future
                # `find_references`/`analyze_refactor` call is told to run
                # the exact backfill that just ran and cannot help (S8). An
                # otherwise-empty commit still creates the table.
                job = staging_job()
            # Structural rows describe the checkout the guard captured; a
            # reference backfill that outlived a branch switch must not pin
            # its generations into the moved-from slot.
            self._verify_git_guard(project, partition, guard)
            self._commit_staged(
                project, job, partition=partition, errors=[], state=prior_state, guard=guard
            )
            return ReferenceBackfillReport(
                project_id=project.id,
                files_checked=files_checked,
                files_backfilled=files_backfilled,
                # `files_current` describes state *after* this report, not
                # work done *during* it, so a file this run just backfilled
                # counts the same as one that was already covered coming in
                # -- otherwise this call and the next idempotent one (which
                # sees it already covered and short-circuits before ever
                # computing `missing`) would report different totals for the
                # same converged project. Every file in `missing` reached
                # this point via either a successful backfill or
                # `incomplete_paths` (the only other outcome, `stale_paths`,
                # already returned above), so `existing` minus the latter is
                # exactly the files with current coverage now.
                files_current=len(existing) - len(incomplete_paths),
                incomplete_paths=sorted(incomplete_paths),
            )
        except BaseException:
            if job is not None:
                job.discard()
            raise

    def _iter_scan(
        self,
        project: ProjectInfo,
        known_files: dict[str, StoredFile],
        *,
        read_contents: bool = True,
        guard: _GitGuard | None = None,
    ) -> Iterator[ScannedFile | SkippedFile]:
        git_state = guard.state if guard is not None else None
        if git_state is None:
            return self.scanner.iter_scan(project, known_files, read_contents=read_contents)
        try:
            return self.scanner.iter_scan(
                project,
                known_files,
                read_contents=read_contents,
                git_state=git_state,
            )
        except TypeError:
            return self.scanner.iter_scan(project, known_files, read_contents=read_contents)

    def _capture_git_guard(
        self,
        project: ProjectInfo,
        partition: PartitionRef,
        *,
        cached_git: GitState | None = None,
    ) -> _GitGuard | None:
        """Snapshot the checkout identity this run will be verified against.

        Raises :class:`CodeIndexingError` with ``REPOSITORY_CHANGED`` when the
        checkout has already moved off *partition*'s slot: indexing it now
        would stage the wrong branch's rows, and the caller's retry re-resolves
        the target against the new selector.
        """
        if cached_git is not None:
            try:
                state = probe_git_state(project.root, include_status=True, cached=cached_git)
            except TypeError:
                state = probe_git_state(project.root, include_status=True)
        else:
            state = probe_git_state(project.root, include_status=True)
        if state.probe is not GitProbeOutcome.GIT:
            return None
        if git_slot_id(project.id, state) != partition.slot_id:
            raise CodeIndexingError(
                ErrorCode.REPOSITORY_CHANGED,
                f"The Git checkout of {project.name} moved before indexing started",
                project=project.id,
            )
        return _GitGuard(state=state, slot_id=partition.slot_id)

    def _verify_git_guard(
        self, project: ProjectInfo, partition: PartitionRef, guard: _GitGuard | None
    ) -> None:
        """Refuse to publish rows the captured checkout no longer describes."""
        if guard is None:
            return
        if head_snapshot(guard.state) == (
            guard.state.selector_kind,
            guard.state.selector_value,
            guard.state.head_oid,
        ):
            return
        state = probe_git_state(project.root)
        if state.probe is not GitProbeOutcome.GIT:
            # A transient Git failure cannot prove the checkout moved. The
            # staged rows still describe the working tree that was scanned,
            # and the commit records no indexed HEAD, so the next successful
            # probe forces full freshness validation.
            return
        if (
            git_slot_id(project.id, state) != guard.slot_id
            or state.head_oid != guard.state.head_oid
        ):
            raise CodeIndexingError(
                ErrorCode.REPOSITORY_CHANGED,
                f"The Git checkout of {project.name} changed while it was being indexed",
                project=project.id,
            )

    def _abort_if_checkout_moved(self, project: ProjectInfo, state: _IndexScanState) -> None:
        """Stop before embedding a batch when the checkout already left the guard.

        The commit-time :meth:`_verify_git_guard` is the authority; this is a
        file-read-only early exit (no Git subprocess) so a branch switch does
        not cost the rest of the run's embeddings. An unreadable HEAD defers to
        the commit-time check.
        """
        guard = state.guard
        if guard is None:
            return
        snapshot = head_snapshot(guard.state)
        expected = (guard.state.selector_kind, guard.state.selector_value, guard.state.head_oid)
        if snapshot is not None and snapshot != expected:
            raise CodeIndexingError(
                ErrorCode.REPOSITORY_CHANGED,
                f"The Git checkout of {project.name} changed while it was being indexed",
                project=project.id,
            )

    def _validation_plan(
        self, project: ProjectInfo, partition: PartitionRef, guard: _GitGuard | None
    ) -> tuple[frozenset[str], bool]:
        """Paths whose stored size/mtime must not be trusted this run.

        A same-slot HEAD advance validates only the paths the commits touched,
        plus whatever Git currently reports dirty or untracked. A diff that
        cannot be computed, or a slot with no recorded HEAD or clean state,
        validates every path; content hashes are still reused, so unchanged
        files pay a read and a digest, never a re-parse or re-embed.
        """
        if guard is None:
            return frozenset(), False
        state = guard.state
        verify_paths: set[str] = {*state.dirty_paths, *state.untracked_paths}
        slot = self.store.get_slot(partition.slot_id)
        if slot is None:
            return frozenset(verify_paths), False
        if slot.indexed_head is None or slot.indexed_clean is None:
            return frozenset(verify_paths), True
        if state.head_oid is not None and slot.indexed_head != state.head_oid:
            changed = changed_paths_between(
                project.root,
                slot.indexed_head,
                state.head_oid,
                project_prefix=state.project_prefix,
            )
            if changed is None:
                return frozenset(verify_paths), True
            verify_paths |= changed
        return frozenset(verify_paths), False

    def _index_locked(
        self,
        project: ProjectInfo,
        *,
        partition: PartitionRef,
        force: bool,
        progress: ProgressPublisher,
        guard: _GitGuard | None = None,
    ) -> IndexReport:
        slot_row = self.store.get_slot(partition.slot_id)
        previous_state = slot_row.state if slot_row is not None else "pending"
        verify_paths, verify_all = self._validation_plan(project, partition, guard)
        try:
            self.store.upsert_project(project, model_id=self.embedder.model_id, state="indexing")
            self.store.set_slot_state(partition, "indexing")
            cache_context = (
                self.passage_cache_factory(project, force)
                if self.passage_cache_factory is not None
                else contextlib.nullcontext(None)
            )
            with indexing_memory_budget(self.memory_ceiling_bytes), cache_context as passage_reuse:
                context = (
                    self.passage_session_factory()
                    if self.passage_session_factory is not None
                    else contextlib.nullcontext(self.embedder)
                )
                with context as passage_embedder:
                    report = self._index_scan(
                        project,
                        partition=partition,
                        force=force,
                        passage_embedder=passage_embedder,
                        passage_reuse=passage_reuse,
                        progress=progress,
                        verify_paths=verify_paths,
                        verify_all=verify_all,
                        guard=guard,
                    )
                if isinstance(context, TelemetrySource):
                    # Read after the context exits, so a session that fell back from
                    # an accelerator to CPU reports the backend it finished on and
                    # the totals from both.
                    measured = context.telemetry()
                    report = report.model_copy(
                        update={
                            "embedding_backend": measured.backend,
                            "memory_budget_bytes": measured.memory_budget_bytes,
                            "peak_memory_bytes": measured.peak_memory_bytes,
                            "worker_used": measured.worker_used,
                            "embedded_segments": measured.segment_count,
                            "embedded_tokens": measured.token_count,
                            "embedding_retries": measured.retry_count,
                            "fallback_count": report.fallback_count + measured.fallback_count,
                            "worker_termination_reason": measured.termination_reason,
                            "token_windowing": measured.tokenizer_available,
                            "embedding_fallback_reason": measured.fallback_reason,
                            "embedded_characters": measured.character_count,
                            "embedding_crossover_characters": measured.crossover_characters or None,
                            "embedding_selection_reason": measured.selection_reason,
                        }
                    )
                if passage_reuse is not None:
                    report = report.model_copy(
                        update={
                            "reused_candidates": passage_reuse.reused_candidates,
                            "reused_segments": passage_reuse.reused_segments,
                            "embedding_cache_setup_ms": passage_reuse.setup_duration_ms,
                            "embedding_cache_lookup_ms": passage_reuse.lookup_duration_ms,
                            "embedding_cache_write_ms": passage_reuse.write_duration_ms,
                            "embedding_cache_status": passage_reuse.status,
                            "embedding_artifact_digest": (
                                passage_reuse.namespace.artifact_digest
                                if passage_reuse.namespace is not None
                                else None
                            ),
                            "embedding_tokenizer_digest": (
                                passage_reuse.namespace.tokenizer_digest
                                if passage_reuse.namespace is not None
                                else None
                            ),
                        }
                    )
                else:
                    report = report.model_copy(update={"embedding_cache_status": "disabled"})
            return report
        except Exception as exc:
            # Never leave the project stuck in "indexing" after a crash. A
            # repository that moved under the run is retryable rather than
            # failed, so its slot returns to the pre-run state instead of
            # "error" and keeps its last-good indexed HEAD.
            fallback = (
                previous_state
                if isinstance(exc, CodeIndexingError) and exc.code is ErrorCode.REPOSITORY_CHANGED
                else "error"
            )
            with contextlib.suppress(Exception):
                self.store.upsert_project(project, model_id=self.embedder.model_id, state=fallback)
                self.store.set_slot_state(partition, fallback)
            raise

    def _staging_job(self, project: ProjectInfo, state: _IndexScanState) -> StagingJob:
        if state.job is None:
            if state.partition is None:
                raise RuntimeError("index scan has no pinned partition")
            state.job = self._new_staging_job(project, state.partition)
        return state.job

    def _new_staging_job(self, project: ProjectInfo, partition: PartitionRef) -> StagingJob:
        """Construct and begin a staging job, cleaning it up if begin fails."""
        job = StagingJob(
            self.staging_directory,
            project.id,
            file_schema=LanceStore.file_arrow_schema(),
            chunk_schema=LanceStore.chunk_arrow_schema(
                self.store.vector_dimension, self.store.vector_dtype
            ),
            reference_schema=LanceStore.reference_arrow_schema(),
            partition=partition,
        )
        try:
            job.begin()
        except BaseException:
            with contextlib.suppress(Exception):
                job.discard()
            raise
        return job

    def _stage_file_failure(
        self,
        project: ProjectInfo,
        existing: dict[str, StoredFile],
        state: _IndexScanState,
        record: StoredFile,
        exc: Exception,
    ) -> None:
        # Failures are reported separately from skips, whose total must equal
        # the sum of their reason counts.
        state.errors.append(IndexIssue(path=record.path, message=str(exc)))
        previous = existing.get(record.path)
        message = str(exc)
        attempts = 1
        if (
            previous is not None
            and previous.has_errors
            and previous.error is not None
            and not previous.error.startswith("rejected:")
            and previous.size == record.size
            and previous.mtime_ns == record.mtime_ns
        ):
            # The same file version failed again: carry the count forward.
            attempts = _failed_attempts(previous.error) + 1
        stored_error = _FAILED_ATTEMPTS.sub("", message) + f" [failed attempts: {attempts}]"
        # Retained chunks and references still describe the previous content, so
        # a failed replacement must keep that generation's hash on the file row.
        self._staging_job(project, state).stage_file(
            record.model_copy(
                update={
                    "content_hash": (
                        previous.content_hash if previous is not None else record.content_hash
                    ),
                    "has_errors": True,
                    "error": stored_error,
                    "indexed_at": time.time_ns(),
                }
            )
        )

    def _live_telemetry(
        self,
        state: _IndexScanState,
        timer: _PhaseTimer,
        passage_embedder: PassageEmbedder,
        passage_reuse: PassageReuseContext | None,
    ) -> dict[str, object]:
        """Collect live runtime counters and backend telemetry for progress snapshots."""
        parse_ns = timer.totals.get("parse", 0)
        reference_extraction_ns = min(state.reference_extraction_ns, parse_ns)
        return {
            "parsed_files": state.parsed,
            "failed_files": len(state.errors),
            "bytes_read": state.bytes_read,
            "chunks_extracted": state.chunks_extracted,
            "embedding_backend": str(getattr(passage_embedder, "backend_used", "cpu")),
            "embedding_fallback_reason": getattr(passage_embedder, "fallback_reason", None),
            "reused_candidates": (
                passage_reuse.reused_candidates if passage_reuse is not None else 0
            ),
            "reused_segments": passage_reuse.reused_segments if passage_reuse is not None else 0,
            "peak_memory_bytes": state.peak_memory_bytes or None,
            "memory_budget_bytes": (
                self.memory_ceiling_bytes if self.memory_ceiling_bytes > 0 else None
            ),
            "phase_durations_ms": {
                "scan": timer.milliseconds("scan"),
                "parse": timer.milliseconds("parse"),
                "cache_setup": passage_reuse.setup_duration_ms if passage_reuse is not None else 0,
                "embed": timer.milliseconds("embed"),
                "commit": timer.milliseconds("commit"),
                "reference_extraction": reference_extraction_ns // 1_000_000,
            },
            "recent_errors": state.errors[-10:],
        }

    def _flush_pending(
        self,
        project: ProjectInfo,
        existing: dict[str, StoredFile],
        passage_embedder: PassageEmbedder,
        progress: ProgressPublisher,
        timer: _PhaseTimer,
        process: psutil.Process,
        state: _IndexScanState,
        passage_reuse: PassageReuseContext | None = None,
    ) -> None:
        if not state.pending:
            return
        self._abort_if_checkout_moved(project, state)
        candidates = [
            _PendingCandidate(owner, chunk)
            for owner, pending_file in enumerate(state.pending)
            for chunk in pending_file.chunks
        ]
        # Embedding is the longest gap between progress updates, so announce it
        # before starting each pending batch.
        progress.update(
            phase="embedding",
            current_path=None,
            force=True,
            **self._live_telemetry(state, timer, passage_embedder, passage_reuse),
        )
        if state.partition is None:
            raise RuntimeError("index scan has no pinned partition")
        slot_id = state.partition.slot_id
        if passage_reuse is not None and not isinstance(passage_embedder, SegmentingEmbedder):
            passage_reuse = None
        for group in _candidate_groups(candidates):
            active = [
                candidate for candidate in group if state.pending[candidate.owner].error is None
            ]
            if not active:
                continue
            if passage_reuse is not None:
                # Keep first-use hashing and SQLite setup out of embedding time.
                passage_reuse.prepare()
            with timer.measure("embed"):
                try:
                    succeeded, failed, retries = self._embed_candidates(
                        passage_embedder, active, passage_reuse=passage_reuse
                    )
                finally:
                    state.sample_memory(process)
            state.fallback_count += retries
            staged_rows: dict[int, list[ChunkRow]] = {}
            for candidate, segments in succeeded:
                target = state.pending[candidate.owner]
                if target.error is not None:
                    continue
                windowed = self._windowed_chunks([candidate.chunk], [segments])
                rows = [
                    self._chunk_row(project.id, target.record, chunk, vector, slot_id=slot_id)
                    for chunk, vector in windowed
                ]
                staged_rows.setdefault(candidate.owner, []).extend(rows)
                target.embedded_chunks += len(rows)
                target.emitted_chars += sum(len(chunk.content) for chunk, _ in windowed)
            for candidate, exc in failed:
                target = state.pending[candidate.owner]
                if target.error is None:
                    target.error = exc
            with timer.measure("commit"):
                for owner in sorted(staged_rows):
                    rows = staged_rows[owner]
                    self._staging_job(project, state).stage_chunks(rows)
                    state.chunks_staged += len(rows)
                    state.staged_bytes += sum(len(row.content.encode("utf-8")) for row in rows)
            # Publish the running totals after every group, not only when the
            # flush ends: embedding is the longest phase, and a counter-less
            # update leaves TTY and log watchers staring at a frozen line.
            # state.embedded only lands at the end of the flush, so add what
            # this flush has banked so far. Files that already failed are
            # excluded, matching the end-of-flush total (a file tripping the
            # growth check below can still nudge one update above it).
            progress.update(
                phase="embedding",
                changed_files=state.indexed,
                chunks_embedded=state.embedded
                + sum(target.embedded_chunks for target in state.pending if target.error is None),
                chunks_staged=state.chunks_staged,
                staged_bytes=state.staged_bytes,
                current_path=state.pending[active[0].owner].record.path,
                force=True,
                **self._live_telemetry(state, timer, passage_embedder, passage_reuse),
            )

        with timer.measure("commit"):
            for target in state.pending:
                if (
                    target.error is None
                    and target.emitted_chars > SEGMENT_TEXT_GROWTH_LIMIT * target.source_chars
                ):
                    target.error = ValueError(
                        f"Token windowing emitted {target.emitted_chars} characters from "
                        f"{target.source_chars} characters of chunk text, above the "
                        f"{SEGMENT_TEXT_GROWTH_LIMIT}x limit"
                    )
                if target.error is not None:
                    self._stage_file_failure(project, existing, state, target.record, target.error)
                    continue
                job = self._staging_job(project, state)
                job.stage_file(target.record)
                job.mark_replaced(target.record.file_id)
                if target.record.has_errors:
                    # Syntax-error chunks are useful for search, but their structural
                    # offsets are unsafe. Retire any previous reference generation.
                    job.mark_references_replaced(target.record.file_id)
                else:
                    varying_cols = (
                        target.varying_reference_columns
                        if target.varying_reference_columns is not None
                        else build_reference_columns(
                            target.record.file_id,
                            target.references,
                            target.declarations,
                        )
                    )
                    job.stage_reference_columns(
                        file_id=target.record.file_id,
                        project_id=project.id,
                        path=target.record.path,
                        language=target.record.language,
                        content_hash=target.record.content_hash,
                        schema_version=REFERENCE_SCHEMA_VERSION,
                        varying_columns=varying_cols,
                    )
                    job.mark_references_replaced(target.record.file_id)
                state.indexed += 1
                state.embedded += target.embedded_chunks
        progress.update(
            phase="embedding",
            changed_files=state.indexed,
            chunks_embedded=state.embedded,
            chunks_staged=state.chunks_staged,
            staged_bytes=state.staged_bytes,
            force=True,
            **self._live_telemetry(state, timer, passage_embedder, passage_reuse),
        )
        state.clear_pending()

    @staticmethod
    def _is_stat_unchanged(
        previous: StoredFile | None,
        item: ScannedFile,
        rel_posix: str,
        *,
        force: bool,
        retrying: bool,
        verify_paths: frozenset[str],
        verify_all: bool,
    ) -> bool:
        return (
            not force
            and not retrying
            and not verify_all
            and rel_posix not in verify_paths
            and previous is not None
            and previous.size == item.size
            and previous.mtime_ns == item.mtime_ns
            and previous.language == item.language
            and not _is_racy(previous)
        )

    def _produce_scan_events(
        self,
        *,
        project: ProjectInfo,
        existing: dict[str, StoredFile],
        force: bool,
        verify_paths: frozenset[str],
        verify_all: bool,
        guard: _GitGuard | None,
        use_pool: bool,
        work_queue: queue.Queue[_ProducerEvent],
        stop_event: threading.Event,
    ) -> None:
        """Background producer scanning, reading, and extracting while embedding runs."""
        cum_scan_ns = 0
        cum_parse_ns = 0
        scan_events: list[tuple[Any, ...]] = []
        parsed_batch: list[_ParsedWorkItem] = []
        parsed_chunks = 0
        parsed_chars = 0
        last_scan_emit = 0.0
        pool: ParseWorkerPool | None = None
        stream: Iterator[ScannedFile | SkippedFile] | None = None
        aborted = False

        def put_event(event: _ProducerEvent) -> bool:
            while not stop_event.is_set():
                try:
                    work_queue.put(event, timeout=0.05)
                    return True
                except queue.Full:
                    continue
            return False

        def flush_scan_events() -> None:
            nonlocal scan_events, last_scan_emit
            if scan_events:
                events, scan_events = scan_events, []
                last_scan_emit = time.monotonic()
                put_event(_ScanBatchEvent(events, cum_scan_ns, cum_parse_ns))

        def add_scan_event(entry: tuple[Any, ...]) -> None:
            scan_events.append(entry)
            if len(scan_events) >= 32 or time.monotonic() - last_scan_emit >= 0.05:
                flush_scan_events()

        def emit_parsed_batch() -> None:
            nonlocal parsed_batch, parsed_chunks, parsed_chars
            flush_scan_events()
            if parsed_batch:
                batch = parsed_batch
                parsed_batch = []
                parsed_chunks = 0
                parsed_chars = 0
                put_event(_ParsedBatchEvent(batch, cum_scan_ns, cum_parse_ns))

        def queue_parsed_item(item: _ParsedWorkItem) -> None:
            nonlocal parsed_chunks, parsed_chars
            group_count = CANDIDATE_GROUP_COUNT
            group_chars = CANDIDATE_GROUP_CHARS
            if parsed_batch and (
                len(parsed_batch) >= group_count
                or parsed_chunks + item.chunk_count > group_count
                or parsed_chars + item.embedding_chars > group_chars
            ):
                emit_parsed_batch()
            parsed_batch.append(item)
            parsed_chunks += item.chunk_count
            parsed_chars += item.embedding_chars

        def consume_worker_results(results: list[tuple[Any, ...]]) -> None:
            for outcome in results:
                tag = outcome[0]
                if tag == "fatal_error":
                    _, code_str, message, details = outcome
                    raise CodeIndexingError(ErrorCode(code_str), message, **details)
                if tag == "read_skip":
                    _, rel_posix, reason, _detail = outcome
                    add_scan_event(("skip", rel_posix, reason))
                    continue
                if tag in {"rejected", "unchanged_hash", "extract_error"}:
                    add_scan_event(outcome)
                    continue
                (
                    _,
                    rel_posix,
                    language,
                    size,
                    mtime_ns,
                    content_hash,
                    file_id,
                    byte_count,
                    has_errors,
                    chunks_tuples,
                    varying_columns,
                    staged_ref_count,
                    _parse_ns,
                    ref_ns,
                ) = outcome
                embedding_chars = sum(len(row.embedding_text) for row in chunks_tuples)
                source_chars = sum(len(row.content) for row in chunks_tuples)
                record = StoredFile(
                    file_id=file_id,
                    project_id=project.id,
                    path=rel_posix,
                    language=language,
                    size=size,
                    mtime_ns=mtime_ns,
                    content_hash=content_hash,
                    has_errors=has_errors,
                    indexed_at=time.time_ns(),
                )
                queue_parsed_item(
                    _ParsedWorkItem(
                        record=record,
                        chunks=None,
                        chunk_tuples=chunks_tuples,
                        varying_reference_columns=varying_columns,
                        source_chars=source_chars,
                        byte_count=byte_count,
                        staged_ref_count=staged_ref_count,
                        reference_extraction_ns=ref_ns,
                        chunk_count=len(chunks_tuples),
                        embedding_chars=embedding_chars,
                    )
                )
            check_parent_memory_budget()

        def run_pool(scan_stream: Iterator[ScannedFile | SkippedFile]) -> None:
            nonlocal cum_scan_ns, cum_parse_ns, pool
            workers = resolve_parse_workers(self.parse_workers, self.memory_ceiling_bytes)
            root_resolved = project.root.resolve()
            max_file_bytes = project.scan.max_file_bytes
            warmup_buffer: list[ParseTask] = []
            batch_buffer: list[ParseTask] = []
            # Batches handed to the pool but not consumed yet. A pool failure can
            # re-run them in-process because nothing has been staged from a batch
            # until its results reach consume_worker_results.
            in_flight_tasks: deque[list[ParseTask]] = deque()
            fallback_tasks: deque[ParseTask] = deque()
            pool_unavailable = False

            def consume_in_process(tasks: list[ParseTask]) -> None:
                nonlocal cum_scan_ns, cum_parse_ns
                if not tasks or stop_event.is_set():
                    return
                t_total = time.monotonic_ns()
                results = process_parse_batch(
                    root_resolved,
                    max_file_bytes,
                    project.id,
                    tasks,
                    self.extractor,
                )
                elapsed = time.monotonic_ns() - t_total
                parse_part = sum(row[12] for row in results if row[0] == "parsed")
                bounded_parse = min(elapsed, parse_part)
                cum_parse_ns += bounded_parse
                cum_scan_ns += max(0, elapsed - bounded_parse)
                consume_worker_results(results)

            def process_fallback_batches() -> None:
                while len(fallback_tasks) >= PARSE_BATCH_FILES and not stop_event.is_set():
                    tasks = [fallback_tasks.popleft() for _ in range(PARSE_BATCH_FILES)]
                    consume_in_process(tasks)

            def activate_fallback(
                exc: Exception,
                *,
                warmup: bool = False,
                extra_tasks: Sequence[ParseTask] = (),
            ) -> None:
                nonlocal pool, pool_unavailable
                if pool_unavailable:
                    return
                pool_unavailable = True
                logger.warning(
                    "Parse worker pool is unavailable; continuing this run in-process",
                    exc_info=True,
                )
                if pool is not None:
                    with contextlib.suppress(Exception):
                        pool.close(abort=True)
                    pool = None
                if warmup:
                    # Warmup submitted batches whose results we never consumed.
                    # All warmup tasks are still in warmup_buffer, including any
                    # partial chunk parked in batch_buffer, so discard both
                    # futures and the parked copy instead of duplicating work.
                    in_flight_tasks.clear()
                    batch_buffer.clear()
                    fallback_tasks.extend(warmup_buffer)
                    warmup_buffer.clear()
                else:
                    fallback_tasks.extend(task for batch in in_flight_tasks for task in batch)
                    in_flight_tasks.clear()
                    fallback_tasks.extend(extra_tasks)
                    fallback_tasks.extend(batch_buffer)
                    batch_buffer.clear()
                    fallback_tasks.extend(warmup_buffer)
                    warmup_buffer.clear()
                process_fallback_batches()

            def drain_ready() -> None:
                nonlocal cum_parse_ns
                if pool is None:
                    return
                while not stop_event.is_set():
                    t0 = time.monotonic_ns()
                    try:
                        ready = pool.try_drain_one()
                    except Exception as exc:
                        cum_parse_ns += time.monotonic_ns() - t0
                        activate_fallback(exc)
                        return
                    cum_parse_ns += time.monotonic_ns() - t0
                    if ready is None:
                        break
                    in_flight_tasks.popleft()
                    consume_worker_results(ready)

            def drain_for_capacity() -> None:
                nonlocal cum_parse_ns
                if pool is None:
                    return
                while pool.pending_count >= pool.max_in_flight and not stop_event.is_set():
                    t0 = time.monotonic_ns()
                    try:
                        batch = pool.drain_one(stop_event)
                    except Exception as exc:
                        cum_parse_ns += time.monotonic_ns() - t0
                        activate_fallback(exc)
                        return
                    cum_parse_ns += time.monotonic_ns() - t0
                    if batch is None:
                        break
                    in_flight_tasks.popleft()
                    consume_worker_results(batch)

            def submit_batch(tasks: list[ParseTask]) -> None:
                """Hand one batch to the pool; fall back in-process when it refuses."""
                nonlocal cum_parse_ns
                if pool is None:
                    return
                t_sub = time.monotonic_ns()
                try:
                    pool.submit(root_resolved, max_file_bytes, project.id, tasks)
                except Exception as exc:
                    cum_parse_ns += time.monotonic_ns() - t_sub
                    activate_fallback(exc, extra_tasks=tasks)
                    return
                cum_parse_ns += time.monotonic_ns() - t_sub
                in_flight_tasks.append(list(tasks))

            while not stop_event.is_set():
                t_scan = time.monotonic_ns()
                item = next(scan_stream, None)
                cum_scan_ns += time.monotonic_ns() - t_scan
                if item is None:
                    break
                if isinstance(item, SkippedFile):
                    add_scan_event(("skip", item.path.as_posix(), item.reason))
                    drain_ready()
                    continue
                rel_posix = item.path.as_posix()
                previous = existing.get(rel_posix)
                retrying = _is_retryable_failure(previous)
                if self._is_stat_unchanged(
                    previous,
                    item,
                    rel_posix,
                    force=force,
                    retrying=retrying,
                    verify_paths=verify_paths,
                    verify_all=verify_all,
                ):
                    add_scan_event(("unchanged", rel_posix))
                    drain_ready()
                    continue
                task = ParseTask(
                    rel_posix=rel_posix,
                    language=item.language,
                    prev_content_hash=previous.content_hash if previous is not None else None,
                    prev_language=previous.language if previous is not None else None,
                    force=force,
                    retrying=retrying,
                    size=item.size,
                    mtime_ns=item.mtime_ns,
                    expected_identity=(
                        (item.dev, item.ino)
                        if item.dev is not None and item.ino is not None
                        else None
                    ),
                    stat_matched_previous=(
                        previous is not None
                        and previous.size == item.size
                        and previous.mtime_ns == item.mtime_ns
                    ),
                )
                if pool is None:
                    if pool_unavailable:
                        fallback_tasks.append(task)
                        process_fallback_batches()
                        continue
                    warmup_buffer.append(task)
                    if len(warmup_buffer) >= PARSE_POOL_MIN_FILES:
                        t_pool = time.monotonic_ns()
                        try:
                            pool = ParseWorkerPool(
                                workers,
                                max_chars=self.extractor.max_chars,
                                max_lines=self.extractor.max_lines,
                                overlap_lines=self.extractor.overlap_lines,
                                memory_ceiling_bytes=self.memory_ceiling_bytes,
                            )
                        except Exception as exc:
                            cum_parse_ns += time.monotonic_ns() - t_pool
                            activate_fallback(exc, warmup=True)
                            continue
                        cum_parse_ns += time.monotonic_ns() - t_pool
                        started = True
                        for offset in range(0, len(warmup_buffer), PARSE_BATCH_FILES):
                            chunk = warmup_buffer[offset : offset + PARSE_BATCH_FILES]
                            if len(chunk) == PARSE_BATCH_FILES:
                                t_sub = time.monotonic_ns()
                                try:
                                    pool.submit(root_resolved, max_file_bytes, project.id, chunk)
                                except Exception as exc:
                                    cum_parse_ns += time.monotonic_ns() - t_sub
                                    activate_fallback(exc, warmup=True)
                                    started = False
                                    break
                                cum_parse_ns += time.monotonic_ns() - t_sub
                                in_flight_tasks.append(list(chunk))
                            else:
                                batch_buffer.extend(chunk)
                        if started:
                            warmup_buffer.clear()
                        continue
                else:
                    batch_buffer.append(task)
                    if len(batch_buffer) >= PARSE_BATCH_FILES:
                        tasks = list(batch_buffer)
                        batch_buffer.clear()
                        submit_batch(tasks)
                        drain_ready()
                        drain_for_capacity()

            if stop_event.is_set():
                return

            if pool is not None and batch_buffer:
                tasks = list(batch_buffer)
                batch_buffer.clear()
                submit_batch(tasks)
            if pool is not None:
                while pool.pending_count > 0 and not stop_event.is_set():
                    t_drain = time.monotonic_ns()
                    try:
                        batch = pool.drain_one(stop_event)
                    except Exception as exc:
                        cum_parse_ns += time.monotonic_ns() - t_drain
                        activate_fallback(exc)
                        break
                    cum_parse_ns += time.monotonic_ns() - t_drain
                    if batch is None:
                        break
                    in_flight_tasks.popleft()
                    consume_worker_results(batch)
            if pool is None and not stop_event.is_set():
                fallback_tasks.extend(warmup_buffer)
                warmup_buffer.clear()
                process_fallback_batches()
                if fallback_tasks:
                    consume_in_process(list(fallback_tasks))
                    fallback_tasks.clear()

        def run_in_process(scan_stream: Iterator[ScannedFile | SkippedFile]) -> None:
            nonlocal cum_scan_ns, cum_parse_ns
            while not stop_event.is_set():
                t_scan = time.monotonic_ns()
                item = next(scan_stream, None)
                cum_scan_ns += time.monotonic_ns() - t_scan
                if item is None:
                    break
                if isinstance(item, SkippedFile):
                    add_scan_event(("skip", item.path.as_posix(), item.reason))
                    continue
                rel_posix = item.path.as_posix()
                previous = existing.get(rel_posix)
                retrying = _is_retryable_failure(previous)
                if self._is_stat_unchanged(
                    previous,
                    item,
                    rel_posix,
                    force=force,
                    retrying=retrying,
                    verify_paths=verify_paths,
                    verify_all=verify_all,
                ):
                    add_scan_event(("unchanged", rel_posix))
                    continue
                content_hash: str | None = None
                source: bytes | None = None
                t_read = time.monotonic_ns()
                try:
                    source = (
                        item.content
                        if item.content is not None
                        else read_source(project.root, item.path, project.scan.max_file_bytes)[0]
                    )
                    rejection = _content_rejection(source)
                    content_hash = _digest(source)
                except Exception as exc:
                    cum_scan_ns += time.monotonic_ns() - t_read
                    if isinstance(exc, CodeIndexingError) and exc.code in ENVIRONMENT_ERROR_CODES:
                        raise
                    add_scan_event(
                        (
                            "extract_error",
                            rel_posix,
                            item.language,
                            item.size,
                            item.mtime_ns,
                            content_hash,
                            len(source) if source is not None else 0,
                            str(exc),
                        )
                    )
                    continue
                cum_scan_ns += time.monotonic_ns() - t_read

                if rejection is not None:
                    add_scan_event(
                        (
                            "rejected",
                            rel_posix,
                            item.language,
                            item.size,
                            item.mtime_ns,
                            content_hash,
                            rejection,
                            len(source),
                        )
                    )
                    continue
                if (
                    not force
                    and not retrying
                    and previous is not None
                    and previous.content_hash == content_hash
                    and previous.language == item.language
                ):
                    add_scan_event(
                        (
                            "unchanged_hash",
                            rel_posix,
                            item.language,
                            item.size,
                            item.mtime_ns,
                            content_hash,
                            len(source),
                        )
                    )
                    continue

                file_id = _digest(f"{project.id}\0{rel_posix}")
                t_parse = time.monotonic_ns()
                try:
                    extraction = self.extractor.extract(item.path, item.language, source)
                    check_parent_memory_budget()
                    if not extraction.has_errors:
                        varying_columns: tuple[list[Any], ...] | None = build_reference_columns(
                            file_id, extraction.references, extraction.declarations
                        )
                        staged_ref_count = len(extraction.references)
                    else:
                        varying_columns = None
                        staged_ref_count = 0
                except Exception as exc:
                    cum_parse_ns += time.monotonic_ns() - t_parse
                    if isinstance(exc, CodeIndexingError) and exc.code in ENVIRONMENT_ERROR_CODES:
                        raise
                    add_scan_event(
                        (
                            "extract_error",
                            rel_posix,
                            item.language,
                            item.size,
                            item.mtime_ns,
                            content_hash,
                            len(source),
                            str(exc),
                        )
                    )
                    continue
                cum_parse_ns += time.monotonic_ns() - t_parse

                record = StoredFile(
                    file_id=file_id,
                    project_id=project.id,
                    path=rel_posix,
                    language=item.language,
                    size=item.size,
                    mtime_ns=item.mtime_ns,
                    content_hash=content_hash,
                    has_errors=extraction.has_errors,
                    indexed_at=time.time_ns(),
                )
                queue_parsed_item(
                    _ParsedWorkItem(
                        record=record,
                        chunks=extraction.chunks,
                        chunk_tuples=None,
                        varying_reference_columns=varying_columns,
                        source_chars=sum(len(chunk.content) for chunk in extraction.chunks),
                        byte_count=len(source),
                        staged_ref_count=staged_ref_count,
                        reference_extraction_ns=extraction.reference_extraction_ns,
                        chunk_count=len(extraction.chunks),
                        embedding_chars=sum(
                            len(chunk.embedding_text) for chunk in extraction.chunks
                        ),
                    )
                )

        try:
            last_scan_emit = time.monotonic()
            stream = self._iter_scan(project, existing, read_contents=not use_pool, guard=guard)
            if use_pool:
                run_pool(stream)
            else:
                run_in_process(stream)
            if not stop_event.is_set():
                emit_parsed_batch()
                put_event(_ProducerDoneEvent(cum_scan_ns, cum_parse_ns))
        except BaseException as exc:
            aborted = True
            if not stop_event.is_set():
                put_event(_ProducerErrorEvent(exc, cum_scan_ns, cum_parse_ns))
        finally:
            if pool is not None:
                pool.close(abort=aborted or stop_event.is_set())
            if stream is not None:
                close_fn = getattr(stream, "close", None)
                if callable(close_fn):
                    with contextlib.suppress(Exception):
                        close_fn()

    def _index_scan(
        self,
        project: ProjectInfo,
        *,
        partition: PartitionRef,
        force: bool,
        passage_embedder: PassageEmbedder,
        passage_reuse: PassageReuseContext | None = None,
        progress: ProgressPublisher,
        verify_paths: frozenset[str] = frozenset(),
        verify_all: bool = False,
        guard: _GitGuard | None = None,
    ) -> IndexReport:
        timer = _PhaseTimer()
        with timer.measure("scan"):
            existing = {
                record.path: record
                for record in self.store.list_files(project.id, partition_id=partition.partition_id)
            }
        # Streaming scans do not know their total until the walk finishes.
        progress.update(phase="scanning", force=True)
        state = _IndexScanState(partition=partition, guard=guard)
        process = psutil.Process()
        state.sample_memory(process)

        work_queue: queue.Queue[_ProducerEvent] = queue.Queue(maxsize=4)
        stop_event = threading.Event()
        use_pool = self._can_use_parse_pool()
        context = contextvars.copy_context()
        producer = threading.Thread(
            target=context.run,
            args=(
                lambda: self._produce_scan_events(
                    project=project,
                    existing=existing,
                    force=force,
                    verify_paths=verify_paths,
                    verify_all=verify_all,
                    guard=guard,
                    use_pool=use_pool,
                    work_queue=work_queue,
                    stop_event=stop_event,
                ),
            ),
            name="index-scan-producer",
            daemon=True,
        )
        producer.start()

        accounted_scan_ns = 0
        accounted_parse_ns = 0

        def attribute_wait(wait_ns: int, cum_scan_ns: int, cum_parse_ns: int) -> None:
            """Attribute consumer queue-wait wall time proportionally to scan vs parse.

            Charging only consumer wait time preserves the non-overlapping wall-time
            invariant ``sum(phase_durations_ms) <= duration_ms`` when parsing overlaps
            with embedding on the background producer thread.
            """
            nonlocal accounted_scan_ns, accounted_parse_ns
            scan_delta = max(0, cum_scan_ns - accounted_scan_ns)
            parse_delta = max(0, cum_parse_ns - accounted_parse_ns)
            accounted_scan_ns = max(accounted_scan_ns, cum_scan_ns)
            accounted_parse_ns = max(accounted_parse_ns, cum_parse_ns)
            total_delta = scan_delta + parse_delta
            if total_delta > 0:
                scan_share = (wait_ns * scan_delta) // total_delta
                parse_share = wait_ns - scan_share
                timer.totals["scan"] = timer.totals.get("scan", 0) + scan_share
                timer.totals["parse"] = timer.totals.get("parse", 0) + parse_share
            else:
                timer.totals["scan"] = timer.totals.get("scan", 0) + wait_ns

        def apply_scan_entry(entry: tuple[Any, ...]) -> str | None:
            kind = entry[0]
            state.candidates_seen += 1
            if kind == "skip":
                _, rel_posix, reason = entry
                state.record_skip(rel_posix, reason)
                return None
            if kind == "unchanged":
                _, rel_posix = entry
                state.current_paths.add(rel_posix)
                state.unchanged += 1
                return str(rel_posix)
            if kind == "rejected":
                _, rel_posix, language, size, mtime_ns, content_hash, rejection, byte_count = entry
                state.current_paths.add(rel_posix)
                state.bytes_read += byte_count
                previous = existing.get(rel_posix)
                rejected_record = StoredFile(
                    file_id=_digest(f"{project.id}\0{rel_posix}"),
                    project_id=project.id,
                    path=rel_posix,
                    language=language,
                    size=size,
                    mtime_ns=mtime_ns,
                    content_hash=content_hash,
                    has_errors=True,
                    error=f"rejected: {rejection}",
                    indexed_at=time.time_ns(),
                )
                with timer.measure("commit"):
                    job = self._staging_job(project, state)
                    job.stage_file(rejected_record)
                    if previous is not None:
                        job.mark_replaced(rejected_record.file_id)
                        job.mark_references_replaced(rejected_record.file_id)
                state.record_skip(rel_posix, rejection)
                return str(rel_posix)
            if kind == "unchanged_hash":
                _, rel_posix, _language, size, mtime_ns, _content_hash, byte_count = entry
                state.current_paths.add(rel_posix)
                state.bytes_read += byte_count
                previous = existing.get(rel_posix)
                assert previous is not None
                racy = _is_racy(previous)
                if previous.size == size and previous.mtime_ns == mtime_ns and not racy:
                    state.unchanged += 1
                else:
                    with timer.measure("commit"):
                        restamp = {"indexed_at": time.time_ns()} if racy else {}
                        self._staging_job(project, state).stage_file(
                            previous.model_copy(
                                update={"size": size, "mtime_ns": mtime_ns, **restamp}
                            )
                        )
                    state.metadata_only += 1
                return str(rel_posix)
            if kind == "extract_error":
                _, rel_posix, language, size, mtime_ns, content_hash, byte_count, message = entry
                state.current_paths.add(rel_posix)
                state.bytes_read += byte_count
                previous = existing.get(rel_posix)
                failed_record = StoredFile(
                    file_id=_digest(f"{project.id}\0{rel_posix}"),
                    project_id=project.id,
                    path=rel_posix,
                    language=language,
                    size=size,
                    mtime_ns=mtime_ns,
                    content_hash=(
                        content_hash
                        if content_hash is not None
                        else previous.content_hash
                        if previous is not None
                        else ""
                    ),
                    indexed_at=time.time_ns(),
                )
                with timer.measure("commit"):
                    self._stage_file_failure(
                        project, existing, state, failed_record, RuntimeError(message)
                    )
                return str(rel_posix)
            raise RuntimeError(f"Unexpected scan entry kind: {kind!r}")

        def live_telemetry_fields() -> dict[str, object]:
            return self._live_telemetry(state, timer, passage_embedder, passage_reuse)

        def next_producer_event() -> _ProducerEvent:
            while True:
                try:
                    return work_queue.get(timeout=0.5)
                except queue.Empty:
                    if not producer.is_alive():
                        try:
                            return work_queue.get_nowait()
                        except queue.Empty as exc:
                            raise RuntimeError(
                                "Index scan producer exited without completing"
                            ) from exc

        try:
            while True:
                wait_started = time.monotonic_ns()
                event = next_producer_event()
                wait_ns = time.monotonic_ns() - wait_started
                attribute_wait(wait_ns, event.cum_scan_ns, event.cum_parse_ns)
                if isinstance(event, _ProducerDoneEvent):
                    break
                if isinstance(event, _ProducerErrorEvent):
                    raise event.error
                if isinstance(event, _ScanBatchEvent):
                    for entry in event.items:
                        current_path = apply_scan_entry(entry)
                        if current_path is None:
                            progress.update(
                                phase="scanning",
                                candidates_seen=state.candidates_seen,
                                skipped_total=state.skipped,
                                skipped_by_reason=state.skipped_by_reason,
                                current_path=None,
                            )
                        else:
                            progress.update(
                                phase="scanning",
                                candidates_seen=state.candidates_seen,
                                eligible_files=len(state.current_paths),
                                unchanged_files=state.unchanged,
                                skipped_total=state.skipped,
                                skipped_by_reason=state.skipped_by_reason,
                                current_path=current_path,
                                force=False,
                                lazy_fields=live_telemetry_fields,
                            )
                else:
                    last_path: str | None = None
                    for item in event.files:
                        state.candidates_seen += 1
                        state.current_paths.add(item.record.path)
                        state.bytes_read += item.byte_count
                        state.parsed += 1
                        state.chunks_extracted += item.chunk_count
                        state.reference_extraction_ns += item.reference_extraction_ns
                        state.staged_reference_rows += item.staged_ref_count
                        last_path = item.record.path
                        chunks = (
                            item.chunks
                            if item.chunks is not None
                            else [row.to_extracted() for row in item.chunk_tuples or ()]
                        )
                        state.add_pending(
                            _PendingFile(
                                record=item.record,
                                chunks=chunks,
                                source_chars=item.source_chars,
                                varying_reference_columns=item.varying_reference_columns,
                            )
                        )
                    progress.update(
                        phase="scanning",
                        candidates_seen=state.candidates_seen,
                        eligible_files=len(state.current_paths),
                        unchanged_files=state.unchanged,
                        skipped_total=state.skipped,
                        skipped_by_reason=state.skipped_by_reason,
                        current_path=last_path,
                        force=False,
                        lazy_fields=live_telemetry_fields,
                    )
                    self._flush_pending(
                        project,
                        existing,
                        passage_embedder,
                        progress,
                        timer,
                        process,
                        state,
                        passage_reuse,
                    )

            self._flush_pending(
                project,
                existing,
                passage_embedder,
                progress,
                timer,
                process,
                state,
                passage_reuse,
            )
            progress.update(
                phase="committing",
                candidates_seen=state.candidates_seen,
                candidates_total=state.candidates_seen,
                eligible_files=len(state.current_paths),
                unchanged_files=state.unchanged,
                changed_files=state.indexed,
                chunks_embedded=state.embedded,
                chunks_staged=state.chunks_staged,
                staged_bytes=state.staged_bytes,
                skipped_total=state.skipped,
                skipped_by_reason=state.skipped_by_reason,
                current_path=None,
                force=True,
                **self._live_telemetry(state, timer, passage_embedder, passage_reuse),
            )
            with timer.measure("commit"):
                # The staged rows describe the checkout the guard captured
                # before scanning; publish them only if it still does.
                self._verify_git_guard(project, partition, guard)
                for path, record in existing.items():
                    if path not in state.current_paths:
                        self._staging_job(project, state).mark_removed(record.file_id)
                        state.removed += 1
                if state.job is not None:
                    self._commit_staged(
                        project, state.job, partition=partition, errors=state.errors, guard=guard
                    )
                else:
                    final_state = self._derive_index_state(
                        project.id, state.errors, partition_id=partition.partition_id
                    )
                    self.store.upsert_project(
                        project,
                        model_id=self.embedder.model_id,
                        state=final_state,
                    )
                    self.store.set_slot_state(
                        partition,
                        final_state,
                        project=project,
                        scanned_git=guard.state if guard is not None else None,
                    )
        except BaseException:
            stop_event.set()
            # Discard staged bytes unless a failed rollback left a committing
            # journal that startup recovery still needs.
            if state.job is not None:
                state.job.discard()
            raise
        finally:
            stop_event.set()
            while producer.is_alive():
                with contextlib.suppress(queue.Empty):
                    while True:
                        work_queue.get_nowait()
                producer.join(timeout=0.05)
            with contextlib.suppress(queue.Empty):
                while True:
                    work_queue.get_nowait()
            producer.join()
        state.reference_extraction_ns = min(
            state.reference_extraction_ns, timer.totals.get("parse", 0)
        )
        return state.to_report(project.id, timer, self.batch_size)

    def _derive_index_state(
        self, project_id: str, errors: list[IndexIssue], *, partition_id: str | None = None
    ) -> str:
        """A project is partial while *this* run errored or any stored file row
        still records a genuine error.

        The stored rows are checked after the commit, so a file that failed
        this run is already visible there; the important case is the reverse:
        a no-op run with no fresh errors must not promote a project that still
        has stored file errors back to "ready" (it earned "partial" and only a
        run that heals every failed file may clear it). Ordinary runs retry a
        failed file up to ``MAX_FAILED_ATTEMPTS`` times; a file that has used
        up its attempts keeps the project partial until it is edited or a
        forced run rebuilds it. Rejection tombstones are skips, not errors, so
        they do not keep a project partial.
        """
        if errors:
            return "partial"
        if self.store.has_file_errors(project_id, partition_id=partition_id):
            return "partial"
        return "ready"

    def _commit_staged(
        self,
        project: ProjectInfo,
        job: StagingJob,
        *,
        partition: PartitionRef,
        errors: list[IndexIssue],
        state: str | None = None,
        guard: _GitGuard | None = None,
    ) -> None:
        """Apply a fully staged run, rolling the live tables back on any failure.

        The journal switches to ``committing`` -- with the versions to restore
        -- before the first live write, so a crash anywhere in this method is
        recoverable: the rollback here handles the live failure, and startup
        recovery handles a process death.

        ``state`` lets reference backfill preserve an existing project state;
        backfill commits no chunks or embeddings and therefore cannot promote a
        project whose earlier indexing failure left it partial.
        """
        if job.partition != partition:
            raise ValueError("staged job and commit partition do not match")
        versions = self.store.table_versions(project.id, partition_id=partition.partition_id)
        job.begin_commit(versions)
        try:
            with self.store.partition_access(project.id, partition_id=partition.partition_id):
                self.store.replace_files_from_arrow(
                    project.id,
                    files=job.files_table(),
                    chunk_batches=job.iter_chunk_batches(),
                    reference_batches=job.iter_reference_batches(),
                    removed_file_ids=job.removed_file_ids,
                    partition_id=partition.partition_id,
                )
                if job.replace_file_ids or job.replace_reference_file_ids or job.removed_file_ids:
                    self.store.ensure_indexes(project.id, partition_id=partition.partition_id)
                final_state = (
                    state
                    if state is not None
                    else self._derive_index_state(
                        project.id, errors, partition_id=partition.partition_id
                    )
                )
                self.store.upsert_project(
                    project,
                    model_id=self.embedder.model_id,
                    state=final_state,
                )
                self.store.set_slot_state(
                    partition,
                    final_state,
                    project=project,
                    scanned_git=guard.state if guard is not None else None,
                )
        except BaseException:
            try:
                with self.store.partition_access(project.id, partition_id=partition.partition_id):
                    self.store.restore_versions(
                        project.id, versions, partition_id=partition.partition_id
                    )
            except Exception:
                # The journal stays in "committing" and StagingJob.discard
                # deliberately keeps the directory, so the next startup's
                # recovery retries the rollback. Report the original commit
                # failure rather than this one -- it is the real cause.
                logger.exception(
                    "Could not roll back the interrupted commit for %s; keeping %s "
                    "for startup recovery",
                    project.id,
                    job.directory,
                )
            else:
                job.rolled_back()
            raise
        job.complete()

    def _embed_chunks(
        self, passage_embedder: PassageEmbedder, chunks: list[ExtractedChunk]
    ) -> list[list[EmbeddedSegment]]:
        """Embed one candidate group, bounded by tokens where supported."""
        if not chunks:
            return []
        if isinstance(passage_embedder, SegmentingEmbedder):
            candidates = [
                PassageCandidate(chunk.embedding_prefix, chunk.content) for chunk in chunks
            ]
            return passage_embedder.plan_and_embed(candidates, self.segment_plan)
        # An embedder without token planning (a test double, or a future
        # backend) still indexes; its sequence length is simply unbounded.
        vectors: list[list[float]] = []
        texts = [chunk.embedding_text for chunk in chunks]
        for offset in range(0, len(texts), self.batch_size):
            vectors.extend(
                passage_embedder.embed_passages(texts[offset : offset + self.batch_size])
            )
        return [
            [EmbeddedSegment(0, len(chunk.content), 0, pack_vector(vector))]
            for chunk, vector in zip(chunks, vectors, strict=True)
        ]

    def _embed_candidates(
        self,
        passage_embedder: PassageEmbedder,
        candidates: list[_PendingCandidate],
        *,
        passage_reuse: PassageReuseContext | None = None,
    ) -> tuple[
        list[tuple[_PendingCandidate, list[EmbeddedSegment]]],
        list[tuple[_PendingCandidate, Exception]],
        int,
    ]:
        """Embed a bounded group, reusing hits and bisecting misses."""
        if passage_reuse is not None:
            planned_candidates = [
                PassageCandidate(candidate.chunk.embedding_prefix, candidate.chunk.content)
                for candidate in candidates
            ]
            hits, miss_indices = passage_reuse.lookup(planned_candidates, self.segment_plan)
            if not miss_indices:
                return [(candidates[index], hits[index]) for index in range(len(candidates))], [], 0
            misses = [candidates[index] for index in miss_indices]
            embedded, failed, retries = self._embed_candidates(passage_embedder, misses)
            embedded_by_candidate = {id(candidate): segments for candidate, segments in embedded}
            new_results = {
                index: embedded_by_candidate[id(candidate)]
                for index, candidate in enumerate(candidates)
                if id(candidate) in embedded_by_candidate
            }
            passage_reuse.store(
                planned_candidates,
                new_results,
                self.segment_plan,
                producer=passage_embedder,
            )
            succeeded = [
                (candidates[index], hits[index] if index in hits else new_results[index])
                for index in range(len(candidates))
                if index in hits or index in new_results
            ]
            return succeeded, failed, retries
        try:
            segments = self._embed_chunks(
                passage_embedder, [candidate.chunk for candidate in candidates]
            )
        except Exception as exc:
            if isinstance(exc, MemoryError) or (
                isinstance(exc, CodeIndexingError) and exc.code in ENVIRONMENT_ERROR_CODES
            ):
                raise
            if len(candidates) == 1:
                return [], [(candidates[0], exc)], 0
            midpoint = len(candidates) // 2
            left_ok, left_failed, left_retries = self._embed_candidates(
                passage_embedder, candidates[:midpoint]
            )
            right_ok, right_failed, right_retries = self._embed_candidates(
                passage_embedder, candidates[midpoint:]
            )
            return (
                [*left_ok, *right_ok],
                [*left_failed, *right_failed],
                1 + left_retries + right_retries,
            )
        return list(zip(candidates, segments, strict=True)), [], 0

    def _windowed_chunks(
        self, chunks: list[ExtractedChunk], segments: list[list[EmbeddedSegment]]
    ) -> list[tuple[ExtractedChunk, bytes]]:
        """Pair each chunk's token windows with the vector that covers them."""
        windowed: list[tuple[ExtractedChunk, bytes]] = []
        for chunk, planned in zip(chunks, segments, strict=True):
            if not planned:
                continue
            if (
                len(planned) == 1
                and planned[0].start_char == 0
                and planned[0].end_char >= len(chunk.content)
            ):
                # The whole chunk fit one window, which is every ordinary chunk.
                # Reuse it untouched so unwindowed files keep identical output.
                windowed.append((chunk, planned[0].vector))
                continue
            windowed.extend(
                (self._window_chunk(chunk, segment), segment.vector) for segment in planned
            )
        return windowed

    @staticmethod
    def _is_synthetic_chunk(chunk: ExtractedChunk) -> bool:
        """Whether *chunk.content* was synthesized rather than sliced verbatim from source."""
        return (
            chunk.end_line < chunk.start_line + chunk.content.count("\n")
            or len(chunk.content.encode("utf-8")) > chunk.end_byte - chunk.start_byte
        )

    @staticmethod
    def _window_chunk(chunk: ExtractedChunk, segment: EmbeddedSegment) -> ExtractedChunk:
        """Rebuild a chunk around one token window of its content.

        Byte offsets derive from the window's character offsets against the
        chunk's own content so coverage can be checked and each window keeps a
        distinct id. Verbatim source chunks also derive line offsets from
        ``head`` and ``content``; synthesized container skeletons keep the
        extracted header's true source line span and preserve ``chunk.end_byte``
        in ``original_end_byte`` so retrieval and outline queries stay anchored
        to the header rather than synthetic skeleton lines.
        """
        head = chunk.content[: segment.start_char]
        content = chunk.content[segment.start_char : segment.end_char]
        start_byte = chunk.start_byte + len(head.encode("utf-8"))
        synthetic = Indexer._is_synthetic_chunk(chunk)
        start_line = chunk.start_line if synthetic else chunk.start_line + head.count("\n")
        end_line = chunk.end_line if synthetic else start_line + content.count("\n")
        embedding_text = compose_passage(chunk.embedding_prefix, content)
        # search_suffix (the normalized identifier terms) is deliberately not
        # recomputed per window: it derives from the path and qualified name,
        # which are the same for every window of the chunk.
        return chunk.model_copy(
            update={
                "start_byte": start_byte,
                "end_byte": start_byte + len(content.encode("utf-8")),
                "start_line": start_line,
                "end_line": end_line,
                "content": content,
                "embedding_text": embedding_text,
                "source_start_byte": chunk.start_byte,
                # Extractor parts may trim trailing whitespace from content
                # while keeping a wider syntax span. Retrieval bounds describe
                # the actual stored text so coverage can be checked exactly.
                "source_end_byte": chunk.start_byte + len(chunk.content.encode("utf-8")),
                "original_end_byte": chunk.end_byte if synthetic else None,
                # The file hash scopes sibling windows to one generation; this
                # identifies the source chunk itself, so equal code in pinned
                # checkouts that differ elsewhere in the file stays one result.
                "source_content_hash": _digest(chunk.content),
            }
        )

    @staticmethod
    def _reference_rows(
        project_id: str,
        file: StoredFile,
        references: list[ExtractedReference],
        declarations: list[ExtractedDeclarationShape],
    ) -> list[ReferenceRow]:
        """Build one deterministic structural generation for *file*.

        Delegates to :func:`build_reference_columns` so identity hashing,
        shape serialization, and coverage-row emission have a single source
        of truth shared with columnar Arrow staging.
        """
        varying = build_reference_columns(file.file_id, references, declarations)
        return [
            ReferenceRow(
                reference_id=reference_id,
                record_kind=record_kind,
                file_id=file.file_id,
                project_id=project_id,
                path=file.path,
                language=file.language,
                kind=kind,
                source_qualified_symbol=source_qualified_symbol,
                written_name=written_name,
                target_name=target_name,
                module_path=module_path,
                imported_name=imported_name,
                alias=alias,
                receiver_text=receiver_text,
                start_byte=start_byte,
                end_byte=end_byte,
                start_line=start_line,
                end_line=end_line,
                shape_json=shape_json,
                content_hash=file.content_hash,
                schema_version=REFERENCE_SCHEMA_VERSION,
            )
            for (
                reference_id,
                record_kind,
                kind,
                source_qualified_symbol,
                written_name,
                target_name,
                module_path,
                imported_name,
                alias,
                receiver_text,
                start_byte,
                end_byte,
                start_line,
                end_line,
                shape_json,
            ) in zip(*varying, strict=True)
        ]

    @staticmethod
    def _chunk_row(
        project_id: str,
        file: StoredFile,
        chunk: ExtractedChunk,
        vector: bytes,
        *,
        slot_id: str,
    ) -> ChunkRow:
        identity = "\0".join(
            [
                slot_id,
                file.file_id,
                file.content_hash,
                chunk.kind,
                chunk.qualified_symbol or "",
                str(chunk.start_byte),
                str(chunk.end_byte),
                str(chunk.part_index),
            ]
        )
        # The logical project prefix routes get_chunk to the owning registry
        # entry; the slot participates in the digest so equal content in two
        # physical branch partitions cannot share a selector.
        return ChunkRow(
            chunk_id=f"{project_id}:{_digest(identity)}",
            file_id=file.file_id,
            path=file.path,
            language=file.language,
            kind=chunk.kind,
            symbol=chunk.symbol,
            qualified_symbol=chunk.qualified_symbol,
            parent_symbol=chunk.parent_symbol,
            start_byte=chunk.start_byte,
            end_byte=chunk.end_byte,
            start_line=chunk.start_line,
            end_line=chunk.end_line,
            content=chunk.content,
            # The normalized identifier terms are the compact search payload:
            # they replace the persisted search_text without copying the
            # source content a second time.
            identifier_terms=chunk.search_suffix,
            part_index=chunk.part_index,
            vector=vector,
            is_test=chunk.is_test,
            content_hash=file.content_hash,
            source_start_byte=chunk.source_start_byte,
            source_end_byte=chunk.source_end_byte,
            original_end_byte=chunk.original_end_byte,
            source_content_hash=chunk.source_content_hash,
        )
