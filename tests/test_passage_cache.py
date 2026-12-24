from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from code_indexing_mcp.embedding import EmbeddedSegment, PassageCandidate, SegmentPlan
from code_indexing_mcp.passage_cache import (
    PassageCacheNamespace,
    PassageEmbeddingCache,
    PassageReuseContext,
    artifact_digest,
    candidate_key,
    decode_segments,
    encode_segments,
    validate_segments,
)

DIMENSION = 4
PLAN = SegmentPlan(max_tokens=8, overlap_tokens=2, max_windows=4)


def _namespace(**overrides: object) -> PassageCacheNamespace:
    values: dict[str, object] = {
        "project_id": "project-a",
        "artifact_digest": "artifact-a",
        "tokenizer_digest": "tokenizer-a",
        "producer": "cpu-float32",
        "runtime_version": "python-3.12",
        "dimension": DIMENSION,
        "precision": "float32-le",
    }
    values.update(overrides)
    return PassageCacheNamespace(**values)


def _candidate(
    prefix: str = "kind: function", content: str = "héllo🙂 world!!"
) -> PassageCandidate:
    return PassageCandidate(prefix, content)


def _segments() -> list[EmbeddedSegment]:
    return [
        EmbeddedSegment(0, 8, 3, np.asarray([1, 2, 3, 4], dtype="<f4").tobytes()),
        EmbeddedSegment(6, 14, 3, np.asarray([4, 3, 2, 1], dtype="<f4").tobytes()),
    ]


def _larger_segments() -> list[EmbeddedSegment]:
    return [
        *_segments(),
        EmbeddedSegment(12, 14, 1, np.asarray([1, 1, 1, 1], dtype="<f4").tobytes()),
    ]


def test_candidate_key_is_stable_and_ignores_batch_scheduling() -> None:
    candidate = _candidate()

    first = candidate_key(_namespace(), candidate, PLAN)
    second = candidate_key(
        _namespace(),
        candidate,
        SegmentPlan(
            max_tokens=8, overlap_tokens=2, max_windows=4, max_items=99, max_token_product=1
        ),
    )

    assert first == second
    assert first != candidate_key(_namespace(project_id="project-b"), candidate, PLAN)
    assert first != candidate_key(_namespace(tokenizer_digest="tokenizer-b"), candidate, PLAN)
    assert first != candidate_key(_namespace(precision="float16"), candidate, PLAN)
    assert first != candidate_key(_namespace(), _candidate(content="changed"), PLAN)
    assert first != candidate_key(_namespace(), _candidate(prefix="kind: class"), PLAN)
    assert first != candidate_key(
        _namespace(), candidate, SegmentPlan(max_tokens=16, overlap_tokens=2, max_windows=4)
    )


def test_segment_encoding_round_trips_unicode_and_overlapping_windows() -> None:
    segments = _segments()
    candidate = _candidate()
    validate_segments(segments, content_length=len(candidate.content), plan=PLAN)

    encoded = encode_segments(segments, dimension=DIMENSION, max_windows=PLAN.max_windows)
    decoded = decode_segments(
        encoded.metadata,
        encoded.vectors,
        encoded.checksum,
        dimension=DIMENSION,
        max_windows=PLAN.max_windows,
    )

    assert decoded == segments


@pytest.mark.parametrize(
    "metadata, vectors, checksum",
    [
        ("{", b"", ""),
        (json.dumps([[0, 1, 1]]), b"short", "bad"),
    ],
)
def test_malformed_entries_are_rejected(metadata: str, vectors: bytes, checksum: str) -> None:
    with pytest.raises(ValueError):
        decode_segments(metadata, vectors, checksum, dimension=DIMENSION, max_windows=4)


def test_nonfinite_or_zero_vectors_are_rejected() -> None:
    with pytest.raises(ValueError, match="finite"):
        encode_segments(
            [
                EmbeddedSegment(
                    0,
                    1,
                    1,
                    np.asarray([np.nan, 1, 2, 3], dtype="<f4").tobytes(),
                )
            ],
            dimension=DIMENSION,
        )

    with pytest.raises(ValueError, match="nonzero"):
        encode_segments([EmbeddedSegment(0, 1, 1, bytes(DIMENSION * 4))], dimension=DIMENSION)


def test_segment_validation_rejects_gaps_and_excessive_windows() -> None:
    with pytest.raises(ValueError, match="cover"):
        validate_segments(
            [EmbeddedSegment(0, 2, 1, b""), EmbeddedSegment(4, 6, 1, b"")],
            content_length=6,
            plan=PLAN,
        )

    with pytest.raises(ValueError, match="window"):
        validate_segments(
            [EmbeddedSegment(index, index + 1, 1, b"") for index in range(5)],
            content_length=5,
            plan=PLAN,
        )


def test_artifact_digest_detects_a_same_size_replacement(tmp_path: Path) -> None:
    artifact = tmp_path / "model.onnx"
    artifact.write_bytes(b"aaaa")
    first = artifact_digest(artifact)
    artifact.write_bytes(b"bbbb")

    assert first is not None
    assert artifact_digest(artifact) != first


def test_cache_persists_bulk_entries_and_returns_only_hits(tmp_path: Path) -> None:
    path = tmp_path / "passage.sqlite3"
    with PassageEmbeddingCache(path, dimension=DIMENSION) as cache:
        cache.put_many({"a": _segments(), "b": _segments()})
        assert set(cache.get_many(["a", "missing", "b"])) == {"a", "b"}

    with PassageEmbeddingCache(path, dimension=DIMENSION) as cache:
        assert cache.get_many(["a"]) == {"a": _segments()}


def test_cache_evicts_old_entries_to_stay_within_the_logical_quota(tmp_path: Path) -> None:
    cache = PassageEmbeddingCache(
        tmp_path / "passage.sqlite3", dimension=DIMENSION, max_payload_bytes=80
    )
    with cache:
        cache.put_many({"a": _segments()})
        cache.put_many({"b": _segments()})
        assert cache.payload_bytes <= 160
        assert set(cache.get_many(["a", "b"])) == {"b"}


def test_cache_rejects_entries_larger_than_the_entry_limit(tmp_path: Path) -> None:
    with PassageEmbeddingCache(
        tmp_path / "passage.sqlite3", dimension=DIMENSION, max_entry_bytes=32
    ) as cache:
        cache.put_many({"too-large": _segments()})
        assert cache.get_many(["too-large"]) == {}


def test_a_too_large_replacement_preserves_the_previous_entry(tmp_path: Path) -> None:
    path = tmp_path / "passage.sqlite3"
    with PassageEmbeddingCache(
        path, dimension=DIMENSION, max_payload_bytes=70, max_entry_bytes=100
    ) as cache:
        cache.put_many({"a": _segments()})
        cache.put_many({"a": _larger_segments()})

        assert cache.get_many(["a"]) == {"a": _segments()}


def test_corrupt_database_rows_are_treated_as_misses(tmp_path: Path) -> None:
    path = tmp_path / "passage.sqlite3"
    with PassageEmbeddingCache(path, dimension=DIMENSION) as cache:
        cache.put_many({"a": _segments()})

    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE entries SET vectors = ? WHERE cache_key = ?", (b"bad", "a"))

    with PassageEmbeddingCache(path, dimension=DIMENSION) as cache:
        assert cache.get_many(["a"]) == {}


def test_replacing_an_entry_does_not_drift_payload_accounting(tmp_path: Path) -> None:
    path = tmp_path / "passage.sqlite3"
    with PassageEmbeddingCache(path, dimension=DIMENSION) as cache:
        cache.put_many({"a": _segments()})
        first_size = cache.payload_bytes
        cache.put_many({"a": _segments()})

        assert cache.payload_bytes == first_size


def test_cache_disables_itself_after_a_database_error(tmp_path: Path) -> None:
    cache = PassageEmbeddingCache(tmp_path / "passage.sqlite3", dimension=DIMENSION)
    with cache:
        assert cache._connection is not None
        cache._connection.close()
        assert cache.get_many(["a"]) == {}
        assert cache.disabled is True


def test_contending_writer_skips_only_the_contended_batch(tmp_path: Path) -> None:
    path = tmp_path / "passage.sqlite3"
    first = PassageEmbeddingCache(path, dimension=DIMENSION)
    second = PassageEmbeddingCache(path, dimension=DIMENSION, busy_timeout_ms=1)
    with first, second:
        assert first._connection is not None
        first._connection.execute("BEGIN IMMEDIATE")
        second.put_many({"a": _segments()})
        assert second.disabled is False
        assert second.skipped_batches == 1
        first._connection.execute("ROLLBACK")

        assert first.disabled is False
        assert second.get_many(["a"]) == {}
        second.put_many({"b": _segments()})
        assert second.disabled is False
        assert set(second.get_many(["a", "b"])) == {"b"}
        assert set(first.get_many(["b"])) == {"b"}


def test_cache_uses_rollback_journaling_and_respects_the_page_ceiling(tmp_path: Path) -> None:
    path = tmp_path / "passage.sqlite3"
    with PassageEmbeddingCache(path, dimension=DIMENSION, max_database_bytes=128 * 1024) as cache:
        assert cache._connection is not None
        journal_mode = cache._connection.execute("PRAGMA journal_mode").fetchone()[0]
        page_size = cache._connection.execute("PRAGMA page_size").fetchone()[0]
        max_pages = cache._connection.execute("PRAGMA max_page_count").fetchone()[0]

        cache.put_many({str(index): _segments() for index in range(10)})

        page_count = cache._connection.execute("PRAGMA page_count").fetchone()[0]
        assert journal_mode == "delete"
        assert page_count <= max_pages
        assert page_count * page_size <= 128 * 1024


def test_reuse_context_bulk_resolves_hits_and_writes_misses(tmp_path: Path) -> None:
    path = tmp_path / "passage.sqlite3"
    namespace = _namespace()
    candidates = [_candidate(), _candidate(content="changed text!!")]
    with PassageEmbeddingCache(path, dimension=DIMENSION) as cache:
        cache.put_many({candidate_key(namespace, candidates[0], PLAN): _segments()})

    with PassageReuseContext(path, namespace) as reuse:
        hits, misses = reuse.lookup(candidates, PLAN)
        assert hits == {0: _segments()}
        assert misses == [1]
        reuse.store(
            candidates,
            {1: _segments()},
            PLAN,
            producer=SimpleNamespace(tokenizer_available=True),
        )
        assert reuse.status == "active"
        assert reuse.lookup(candidates, PLAN)[0].keys() == {0, 1}
        assert reuse.reused_candidates == 3
        assert reuse.reused_segments == 6
        assert reuse.lookup_duration_ms >= 0
        assert reuse.write_duration_ms >= 0


def test_reuse_context_reads_hits_before_a_producer_starts(tmp_path: Path) -> None:
    path = tmp_path / "passage.sqlite3"
    namespace = _namespace()
    candidate = _candidate()
    with PassageEmbeddingCache(path, dimension=DIMENSION) as cache:
        cache.put_many({candidate_key(namespace, candidate, PLAN): _segments()})

    with PassageReuseContext(path, namespace) as reuse:
        assert reuse.lookup([candidate], PLAN) == ({0: _segments()}, [])


def test_reuse_context_requires_a_known_tokenizer_only_for_writes(
    tmp_path: Path,
) -> None:
    path = tmp_path / "passage.sqlite3"
    namespace = _namespace()
    candidates = [_candidate(), _candidate(content="changed text!!")]
    with PassageEmbeddingCache(path, dimension=DIMENSION) as cache:
        cache.put_many({candidate_key(namespace, candidates[0], PLAN): _segments()})

    with PassageReuseContext(path, namespace) as reuse:
        assert reuse.lookup(candidates, PLAN) == ({0: _segments()}, [1])
        reuse.store(
            candidates,
            {1: _segments()},
            PLAN,
            producer=None,
        )

    with PassageEmbeddingCache(path, dimension=DIMENSION) as cache:
        assert set(
            cache.get_many([candidate_key(namespace, item, PLAN) for item in candidates])
        ) == {candidate_key(namespace, candidates[0], PLAN)}


@pytest.mark.parametrize(
    "producer",
    [
        SimpleNamespace(tokenizer_available=None),
        SimpleNamespace(tokenizer_available=False),
    ],
)
def test_reuse_context_requires_unknown_tokenizers_only_for_writes(
    tmp_path: Path, producer: object
) -> None:
    path = tmp_path / "passage.sqlite3"
    namespace = _namespace()
    candidates = [_candidate(), _candidate(content="changed text!!")]
    with PassageEmbeddingCache(path, dimension=DIMENSION) as cache:
        cache.put_many({candidate_key(namespace, candidates[0], PLAN): _segments()})

    with PassageReuseContext(path, namespace) as reuse:
        assert reuse.lookup(candidates, PLAN) == ({0: _segments()}, [1])
        reuse.store(candidates, {1: _segments()}, PLAN, producer=producer)

    with PassageEmbeddingCache(path, dimension=DIMENSION) as cache:
        assert set(
            cache.get_many([candidate_key(namespace, item, PLAN) for item in candidates])
        ) == {candidate_key(namespace, candidates[0], PLAN)}


def test_reuse_context_requires_the_matching_producer_only_for_writes(
    tmp_path: Path,
) -> None:
    path = tmp_path / "passage.sqlite3"
    namespace = _namespace()
    candidates = [_candidate(), _candidate(content="changed text!!")]
    expected = SimpleNamespace(tokenizer_available=True)
    other = SimpleNamespace(tokenizer_available=True)
    with PassageEmbeddingCache(path, dimension=DIMENSION) as cache:
        cache.put_many({candidate_key(namespace, candidates[0], PLAN): _segments()})

    with PassageReuseContext(
        path,
        namespace,
        producer_matches=lambda producer: producer is expected,
    ) as reuse:
        assert reuse.lookup(candidates, PLAN) == ({0: _segments()}, [1])
        reuse.store(candidates, {1: _segments()}, PLAN, producer=other)

    with PassageEmbeddingCache(path, dimension=DIMENSION) as cache:
        assert cache.get_many([candidate_key(namespace, candidates[1], PLAN)]) == {}


def test_reuse_context_bypasses_reads_in_strict_mode(tmp_path: Path) -> None:
    with PassageReuseContext(tmp_path / "passage.sqlite3", _namespace(), strict=True) as reuse:
        assert reuse.status == "bypassed"
        assert reuse.lookup([_candidate()], PLAN) == ({}, [0])


def test_interleaved_writers_share_authoritative_payload_accounting(tmp_path: Path) -> None:
    path = tmp_path / "passage.sqlite3"
    size = encode_segments(_segments(), dimension=DIMENSION).payload_bytes
    with (
        PassageEmbeddingCache(path, dimension=DIMENSION, max_payload_bytes=size) as first,
        PassageEmbeddingCache(path, dimension=DIMENSION, max_payload_bytes=size) as second,
    ):
        first.put_many({"a": _segments()})
        second.put_many({"b": _segments()})
        first.put_many({"c": _segments()})
        with sqlite3.connect(path) as connection:
            actual = connection.execute("SELECT SUM(payload_bytes) FROM entries").fetchone()[0]
            recorded = connection.execute("SELECT payload_bytes FROM cache_meta").fetchone()[0]
        assert actual == recorded == size
        assert set(first.get_many(["a", "b", "c"])) == {"c"}


def test_reuse_rejects_windows_cached_before_special_token_accounting(tmp_path: Path) -> None:
    path = tmp_path / "passage.sqlite3"
    candidate = _candidate()
    old_key = candidate_key(_namespace(embedding_contract_version=1), candidate, PLAN)
    with PassageEmbeddingCache(path, dimension=DIMENSION) as cache:
        cache.put_many({old_key: _segments()})

    with PassageReuseContext(path, _namespace()) as reuse:
        hits, misses = reuse.lookup([candidate], PLAN)
        assert hits == {}
        assert misses == [0]


def test_a_run_deferred_to_cpu_stores_under_the_cpu_namespace_and_reads_both(
    tmp_path: Path,
) -> None:
    """EMB-9: an accelerator-selected run that embedded on CPU used to store
    nothing. CPU vectors go under the CPU namespace only, and are served to a
    later run of either producer."""
    path = tmp_path / "passage.sqlite3"
    accelerator = _namespace(producer="mlx-float32")
    cpu = _namespace(producer="cpu-float32")
    by_backend = {"mlx": accelerator, "cpu": cpu}

    def context() -> PassageReuseContext:
        return PassageReuseContext(
            path,
            accelerator,
            alternate_namespaces=[cpu],
            producer_namespace=lambda producer: by_backend.get(
                getattr(producer, "backend_used", None)
            ),
        )

    candidates = [_candidate(), _candidate(content="changed text!!")]
    cpu_producer = SimpleNamespace(backend_used="cpu", tokenizer_available=True)
    with context() as reuse:
        reuse.store(candidates, {0: _segments()}, PLAN, producer=cpu_producer)

    with PassageEmbeddingCache(path, dimension=DIMENSION) as cache:
        stored = cache.get_many(
            [
                candidate_key(cpu, candidates[0], PLAN),
                candidate_key(accelerator, candidates[0], PLAN),
            ]
        )
    assert list(stored) == [candidate_key(cpu, candidates[0], PLAN)], "CPU vectors only under cpu"

    with context() as reuse:
        hits, misses = reuse.lookup(candidates, PLAN)
        assert list(hits) == [0]
        assert misses == [1]
        reuse.store(
            candidates,
            {1: _segments()},
            PLAN,
            producer=SimpleNamespace(backend_used="mlx", tokenizer_available=True),
        )
    with PassageEmbeddingCache(path, dimension=DIMENSION) as cache:
        assert candidate_key(accelerator, candidates[1], PLAN) in cache.get_many(
            [candidate_key(accelerator, candidates[1], PLAN)]
        )
        assert not cache.get_many([candidate_key(cpu, candidates[1], PLAN)])


def test_artifact_digest_hashes_a_model_once_through_its_symlinks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """EMB-8: the Hugging Face layout links snapshots/<rev>/file to blobs/<sha>;
    both names are one inode and one hash."""
    from code_indexing_mcp import passage_cache

    root = tmp_path / "models--org--name"
    (root / "blobs").mkdir(parents=True)
    (root / "snapshots" / "rev").mkdir(parents=True)
    (root / "blobs" / "abc").write_bytes(b"weights" * 100)
    (root / "snapshots" / "rev" / "model.onnx").symlink_to(root / "blobs" / "abc")
    passage_cache._DIGEST_CACHE.clear()

    opened: list[str] = []
    original = Path.open

    def counting_open(self: Path, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        if "rb" in args:
            opened.append(str(self))
        return original(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "open", counting_open)
    assert artifact_digest(root) is not None
    assert len(opened) == 1


def test_a_cache_opened_or_read_while_another_process_holds_the_file_stays_usable(
    tmp_path: Path,
) -> None:
    """EMB-12: SQLITE_BUSY while opening or reading is contention, not damage.
    (A busy *write* still disables; an existing test pins that.)"""
    path = tmp_path / "passage.sqlite3"
    with PassageEmbeddingCache(path, dimension=DIMENSION) as cache:
        cache.put_many({"seed": _segments()})

    blocker = sqlite3.connect(path, isolation_level=None)
    blocker.execute("BEGIN EXCLUSIVE")
    try:
        with PassageEmbeddingCache(path, dimension=DIMENSION, busy_timeout_ms=1) as cache:
            assert cache.get_many(["seed"]) == {}
            assert not cache.disabled
            blocker.execute("ROLLBACK")
            assert list(cache.get_many(["seed"])) == ["seed"]
    finally:
        blocker.close()


def test_eviction_reads_oldest_entries_in_batches(tmp_path: Path) -> None:
    size = encode_segments(_segments(), dimension=DIMENSION).payload_bytes
    with PassageEmbeddingCache(
        tmp_path / "cache", dimension=DIMENSION, max_payload_bytes=256 * size
    ) as cache:
        cache.put_many({f"old-{i}": _segments() for i in range(256)})
        connection = cache._connection
        assert connection is not None
        sql: list[str] = []
        connection.set_trace_callback(sql.append)
        incoming = {f"new-{i}": _segments() for i in range(256)}
        cache.put_many(incoming)
        assert cache.get_many(list(incoming)) == incoming
        assert cache.payload_bytes == 256 * size
        assert len([q for q in sql if "ORDER BY written_at_ns" in q]) <= 3


@pytest.mark.parametrize("timestamps", [(10, 10, 10, 10), (10, 11, 9, 12)])
def test_bulk_eviction_reorders_inserts_when_clock_stalls_or_rewinds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, timestamps: tuple[int, ...]
) -> None:
    clock = iter(timestamps)
    monkeypatch.setattr("code_indexing_mcp.passage_cache.time.time_ns", lambda: next(clock))
    size = encode_segments(_segments(), dimension=DIMENSION).payload_bytes
    with PassageEmbeddingCache(
        tmp_path / "cache", dimension=DIMENSION, max_payload_bytes=2 * size
    ) as cache:
        cache.put_many({key: _segments() for key in "bc"})
        # Inserting a evicts b. The new a sorts before the prefetched c,
        # so inserting d must evict a, just as a separate write would.
        cache.put_many({key: _segments() for key in "ad"})
        assert set(cache.get_many(list("abcd"))) == {"c", "d"}
        assert cache.payload_bytes == 2 * size


def test_bulk_eviction_matches_sequential_replacements(tmp_path: Path) -> None:
    from code_indexing_mcp.passage_cache import PassageCacheEntry

    size = encode_segments(_segments(), dimension=DIMENSION).payload_bytes
    initial = {key: _segments() for key in "abcdefgh"}
    changes = [
        PassageCacheEntry(key, tuple(_larger_segments() if i % 3 else _segments()))
        for i, key in enumerate("ibjckkbmlnopq")
    ]

    def run(name: str, bulk: bool) -> dict[str, list[EmbeddedSegment]]:
        with PassageEmbeddingCache(
            tmp_path / name, dimension=DIMENSION, max_payload_bytes=8 * size
        ) as cache:
            cache.put_many(initial)
            if bulk:
                cache.put_many(changes)
            else:
                for entry in changes:
                    cache.put_many([entry])
            actual = cache.get_many(list("abcdefghijklmnopq"))
            assert not cache.disabled
            assert cache.payload_bytes == sum(
                encode_segments(v, dimension=DIMENSION).payload_bytes for v in actual.values()
            )
            assert cache.payload_bytes <= 8 * size
            return actual

    assert run("bulk", True) == run("single", False)
