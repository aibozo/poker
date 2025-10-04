# MCCFR Parallel Traversal Design

## Context

Stage 2 delivered a batched best-response bridge capable of streaming policy slices from Python,
persisting infoset payloads via LMDB, and issuing lightweight telemetry (queue depth, batch bytes,
policy cache latency). Runs such as `configs/eval/universal_dev_small_quick.yaml` complete in under a
second on the workstation (210 infosets processed, policy cache hits ≈6.3k, queue depth mean ≈0.21),
demonstrating that the batching infrastructure is healthy. However, the core MCCFR iteration loop
(`run_iteration` / `iteration`) continues to execute serially on a single thread. For larger
abstractions the traversal dominates wall time and overall CPU utilisation rarely exceeds ~1.5 cores.

Stage 3 targets traversal-side parallelism: sharding MCCFR work across CPU threads while preserving
determinism, cache compatibility, and the 48 GB memory ceiling mandated by the gating criteria.

## Objectives

- Achieve ≥4× speedup (wall clock and infosets/sec) over the Stage 2 baseline on both `dev_small` and
  `prod_full` profiles once the full thread-pool scheduler lands.
- Maintain determinism: given the same seed and abstraction profile, 1-thread and N-thread runs must
  produce identical regret/strategy trajectories within numerical tolerances (≤1e-6 exploitability
  delta after alignment).
- Respect resource guardrails: peak RSS < 48 GB, CPU utilisation capped via back-pressure knobs, and
  queue depth bounded to avoid runaway memory growth.
- Integrate seamlessly with existing LMDB cache writer and telemetry stack (no format changes to
  chunk payloads or events).

## Current Bottlenecks (Stage 2)

1. **Serial traversal loop** – `NativeMCCFRSolver.run` calls `run_iteration()` sequentially, so only
   one worker is active irrespective of `resources.cpu_threads` or `batched_best_response.num_threads`.
2. **State expansion** – Even though the scheduler seeds street-level batches, those batches are
   consumed serially by the caller, limiting throughput for large public-state frontiers.
3. **Regret aggregation** – Regrets are updated directly in solver-owned data structures; without a
   reduction stage, concurrent writes would race.

## Proposed Architecture

### Work Decomposition

- **TraversalCoordinator** (new) seeds frontier batches per street similar to the Stage 2 scheduler
  but pushes them into a shared `TraversalTaskQueue` sized by `max_queue_depth` and guarded by
  `memory_watermark`.
- **Worker threads** (`num_threads`) pop batches and run local traversal loops. Each worker maintains
  per-player accumulators for regret deltas, reach probabilities, and cached policy slices.
- **Staged reduction** occurs when a worker buffer reaches `reduction_threshold` (configurable) or at
  iteration end. Reductions take a global lock per player to merge buffers deterministically.
- **Deterministic ordering** is enforced through canonical batch sorting (street, depth, info-state
  hash) so the merge sequence is identical across runs.

### Deterministic Randomness

- Each worker receives a deterministic stream by hashing `(iteration, player, worker_id,
  info_state_fingerprint)` into a 64-bit seed and initialising a per-worker RNG (Philox or XORSHIFT).
  Hashing uses a fixed mix (SplitMix64) to ensure cross-platform stability. The fingerprint comes
  from the OpenSpiel history string or a precomputed hash provided by the abstraction.
- The coordinator records the seed metadata in telemetry so parity tests can reconstruct the exact
  randomness path (e.g., emit `seed_base`, `seed_stride`, and per-worker offsets).

### Scheduler Guardrails

- `TraversalTaskQueue` exposes `max_queue_depth`, `scheduler_tick_ms`, and `cpu_target_util`.
- Coordinator samples process RSS (via `getrusage`) and throttles seeding if RSS/target exceeds the
  configured watermark.
- When queue depth falls below `min_queue_depth`, coordinator injects additional frontier batches;
  when above `max_queue_depth`, workers drain without new seeding.

### Telemetry Extensions

- Track per-worker utilisation (`worker_util_mean`, `worker_util_p95`) based on busy vs idle time.
- Record queue depth histogram and reduction latency (`reduction_ms_mean/p95`).
- Count throttling/backpressure events and surface them in `cache_stats()` and events JSONL.
- Emit per-worker RSS deltas if available (using `proc/self/statm` sampling) to detect skew.

### Integration with LMDB Cache

- Worker buffers continue to push batched infoset payloads into the existing `AsyncCacheWriter`.
- Chunk payload format remains unchanged; additional metadata is exposed via telemetry rather than
  altering cache contents.
- Ensure writer thread is aware of parallel traversal by tagging metrics with `writer_from_pool` to
  monitor contention.

## Implementation Roadmap

1. **Design finalisation** (this document) → referenced by backlog item “Traversal decomposition &
   design doc”.
2. **Thread-pool scheduler**
   - Implement `TraversalTaskQueue` (bounded deque + condition variables) and per-worker buffers.
   - Integrate with existing Stage 2 scheduler metrics (extend `SchedulerMetrics`).
   - Add pybind options: `max_queue_depth`, `scheduler_tick_ms`, `cpu_target_util`,
     `reduction_threshold`.
3. **Determinism harness**
   - Native test: compare 1-thread vs 4-thread runs on dev_small abstraction; assert matching
     exploitability/regret tables (within 1e-6).
   - Python regression: extend `tests/unit/test_mccfr_solvers.py` to run native solver with 
     `num_threads=4` and confirm telemetry/utilisation values are sane.
4. **Telemetry plumbing**
   - Extend `SchedulerMetrics` to capture per-worker stats.
   - Surface new metrics through `compute_batched_best_response` and `cache_stats()`.
   - Add alerting thresholds in runner (e.g., utilisation <70 % → warning).
5. **Benchmark harness**
   - Script `tools/benchmarks/mccfr_traversal.py` to compare Stage 2 vs Stage 3 configurations across
     dev_small and prod_full. Output Markdown + JSON summary for training log.
6. **Documentation & guardrails**
   - Update `docs/mccfr_native_plan.md`, `docs/evaluation.md`, and `AGENTS.md` describing Stage 3
     workflow, gating criteria, and how to enable parallel traversal.

## Risks & Mitigations

- **Non-deterministic reductions** – Use deterministic batch ordering and isolate reductions behind
  per-player locks; fallback to single-thread for debugging via config switch.
- **Memory spikes** – Watermark controls throttle seeding; per-worker buffers limit outstanding state.
- **Telemetry overhead** – Sample at configurable intervals (`scheduler_tick_ms`) to cap logging cost.
- **LMDB contention** – Writer remains single-threaded; monitor queue size and consider batching
  writes per street if contention surfaces.

## References

- Stage 2 telemetry: `logs/eval_universal_dev_small_quick/events.jsonl` (queue depth, policy cache
  metrics).
- Stage 2 implementation: `native/mccfr/batched_traversal.cc`, `native/python/bindings.cc`,
  `src/evaluation/exploitability/solvers.py` (Stage 2 scheduler + metrics wiring).
