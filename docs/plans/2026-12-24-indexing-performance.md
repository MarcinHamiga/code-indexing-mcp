# Indexing performance review and Phase 1 implementation plan

**Goal** — Reduce embedding latency and unnecessary disk work while preserving vector
identity, memory limits, incremental indexing and recovery.

**Architecture** — The parser already overlaps scanning and extraction with embedding.
Phase 1 changes the disposable MLX worker's allocation policy, SQLite eviction inside
the existing transaction, and the timing of passage identity resolution. It leaves
the model, cache keys, database format and query ranking unchanged.

**Stack** — Python 3.12, MLX 0.32.0 on Apple Silicon, ONNX Runtime, SQLite and LanceDB.

## Evidence at 7b0b585

A manual MLX build on an M4 Pro with 48 GiB processed 318 files (5,262,324 bytes),
7,656 extracted chunks and 7,708 staged windows in 70.85 s. It reused 51 segments.
The index history attributed 67.26 s to embedding, 791 ms to commit, 205 ms to
exposed parsing and 35 ms to exposed scanning. These timings overlap producer work.
The embedding phase includes 194 ms of cache reads and 1.76 s of cache writes.
It is not a GPU kernel timing. Linux and CUDA need separate measurements.

| Experiment | Observation | Decision |
| --- | --- | --- |
| MLX, real F2LLM weights, 8 × 48 tokens | 14.89 → 13.33 ms with a 128 MiB cache | Retain bounded scratch space |
| MLX, 192 synthetic code passages, batches of eight, 28–450 padded tokens | 1,625 → 1,577 ms median across eight runs per mode, identical vectors, 1,191 MiB peak active memory plus about 130 MiB cached | Measure resident memory as well as active allocations |
| Saturated temporary SQLite database, 256 one-window 640-dimensional writes | 23–26 ms with repeated 100-row reads, 10–11 ms fetching one victim at a time | Amortize oldest-row reads across each write group |
| First digest in a fresh process, local model files | Source 130 ms, MLX 114 ms, ONNX 232 ms. Warm process under 1 ms combined | Resolve only when needed |

These are local microbenchmarks. Their percentages cannot be summed or applied
directly to total indexing time.

## Phase 1

1. **MLX** — In `tests/test_embedding_worker.py` and `tests/test_mlx_backend.py`,
   check the effective memory budget and repeated inference. In `embedding_worker.py`
   pass a cache allowance of 1/32 of the effective ceiling, capped at 128 MiB.
   In `mlx_backend.py` configure the process once and let worker exit release memory.
   Keep external RSS supervision and retry behavior.
2. **SQLite** — Trace eviction queries in `tests/test_passage_cache.py`. Exercise
   replacement, duplicate, oversize and variable-sized writes. In `passage_cache.py`,
   amortize age-ordered reads under BEGIN IMMEDIATE and verify payload totals.
3. **Lazy identity** — In `tests/test_passage_cache_namespace.py` count resolutions
   on unused, forced, strict and active contexts. Defer the application factories
   in `application.py` and the connection in `passage_cache.py` until first use.
   Preserve producer-specific writes and CPU fallback reads.

For each step reproduce failure before editing, rerun the focused tests, then run
`uv run ruff format .`, `uv run ruff check .`, `uv run mypy src` and
`uv run pytest -n auto --dist worksteal`. Run the additional Apple Silicon gate
with `uv run --with "mlx==0.32.0" --with "onnx>=1.22,<2" pytest tests/test_mlx_backend.py`.

## Follow-up experiments

- **Phase 2, inference** — Reuse composed token IDs from `token_batching._plan_span`
  in both backends. Preserve offset, overlap, EOS and right-padding semantics.
  Move last-token gathering into `direct_onnx.export_qwen3_onnx`. At 8 × 1,024
  tokens the float32 output would shrink from 20 MiB to 20 KiB. A CPU prototype
  gathered before the final output projection and MLP, with identical sampled
  vectors and 21.10 → 19.59 ms at 1 × 192, 183.12 → 182.01 ms at 1 × 1,024.
  Measure CUDA transfers separately. Test 30–60 s idle worker reuse for small edits
  against measured startup costs of 581 ms MLX and 698 ms CPU. Retire on pressure
  or configuration changes.
- **Phase 3, Linux** — Extend `BackendCoordinator._passage_namespace` and the
  application producer mapping beyond CPU and MLX for verified CUDA providers.
  Include precision, runtime and provider options in cache identity. Account for
  affinity and cgroup quotas in parser and inference thread sizing. Test fused
  attention and INT8 on representative CPUs, checking retrieval quality.
- **Phase 4, search** — Precompute damping and weight sums for
  `GraphIndexService.seeded_ppr`, then visit active nodes in deterministic order.
  Test fetching content after fusion in `LanceStore._hybrid_search_rows` with
  equivalent deduplication. Measure the cost of the two extra FTS explanation
  probes and optional vector probe before changing the search API.

Fused MLX QKV projection and broadcast ONNX grouped attention did not improve
this Mac's timings consistently. CPU arena and higher thread counts also gave
mixed results. Retain the current defaults. Compare cold builds, warm rebuilds,
one-file edits and query latency separately on each target.
