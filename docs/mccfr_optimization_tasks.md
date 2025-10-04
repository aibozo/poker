# MCCFR Optimisation Task Breakdown

This checklist tracks the concrete engineering tasks required to finish Stage 2 (batched best response) and prepare Stage 3 optimisation. Reference this document when scheduling work or compacting context.

## Stage 2 — Batched Best Response (P3 focus)

> Card/action abstraction roadmap: see `docs/abstraction_bucketing_plan.md` for the two supported profiles (`dev_small`, `prod_full`) and required integration steps.

1. **LMDB Cache API (Native)**
   - [x] Define `native/mccfr/cache/cache.hpp/cpp` with abstractions for LMDB transactions, key canonicalisation, and CRC checks. (2025-09-30T19:34:00Z — CRC-protected payload encoding + legacy fallback implemented.)
   - [x] Extend CMake to link LMDB and add unit tests that cover read/write, version mismatch, and map-size rollover.
     - 2025-09-30T19:45:00Z — Version-mismatch regression (native/tests/lmdb_cache_test.cc) in place; map-size rollover still blocked pending LMDB sandbox strategy.
     - 2025-09-30T22:14:15Z — Python fall-back regression exercises map-size overflow without aborting native envs; revisit native test once safe approach identified.
   - 2025-09-30T22:17:53Z — Native map-size helper/test landed (`mccfr_lmdb_map_size_test`) using a subprocess to avoid LMDB abort.
   - 2025-10-01T08:40:00Z — Async LMDB chunk staging (action mask metadata + writer telemetry) implemented via `AsyncCacheWriter` and covered by `tests/unit/test_mccfr_solvers.py::test_native_solver_batched_best_response_caches_batches`.
2. **Infoset Serializer**
   - [x] Implement native utilities to serialise action-values / regrets for universal poker infosets (street + bucket + bet profile). (2025-09-30T23:45:02Z — Best-response payloads now encode counterfactual reach + action value strings via `InfosetSerializer`.)
   - [x] Add Python parity tests comparing serialised payloads against the existing Python best-response traversal. (2025-10-02T09:15:00Z — `tests/unit/test_mccfr_solvers.py::test_native_batched_chunks_match_python_traversal` now round-trips native serialization via `poker_mccfr_native` bindings.)
3. **Batched Traversal Engine**
   - [x] Port OpenSpiel best-response traversal into a batched variant that consumes cached infosets and writes back deltas. (2025-09-30T23:45:02Z — Native traversal computes per-player deltas, aggregates infoset payloads, and streams chunked LMDB writes via the pybind bridge.)
     - 2025-09-30T19:45:00Z — Skeleton interface (`native/include/poker/mccfr/batched_traversal.hpp`) and placeholder implementation landed; real traversal logic outstanding.
     - 2025-09-30T22:14:15Z — Infoset serializer stub + traversal placeholder now compile and return neutral metrics; replace with real traversal once serializer integration is finalised.
     - 2025-09-30T23:45:02Z — Action items 1–4 delivered; remaining validation (item 5) tracked below until universal/bucketed smoke runs finish.
     - 2025-10-01T06:20:00Z — Street-level batch scheduler + telemetry landed (`logs/20250930_025855_dev/training_log.md`, entry 2025-10-01T06:20:00Z). Queue depth/batch sizing now emitted via `queue_depth_*`, `batch_bytes_*`, and `batches_{enqueued,dequeued}` metrics.
     - **Action Items**:
       1. Create pybind11 binding exposing `ComputeBatchedBestResponse` to Python (inputs: OpenSpiel `Game`, serialized average-policy payload, batch descriptor). 2025-09-30T23:45:02Z — completed.
       2. Translate LMDB chunk strings (`info_state|action|values`) into OpenSpiel tabular policies and reconstruct counterfactual reach values. 2025-09-30T23:45:02Z — completed.
       3. Implement per-player batched traversal using OpenSpiel BR routines with configurable batch size / depth, tracking runtime + memory metrics. 2025-09-30T23:45:02Z — completed.
       4. Emit traversal outputs back to Python (exploitability, cache stats, optional debug traces) and ensure deterministic ordering. 2025-09-30T23:45:02Z — completed.
      5. Validate against Python fallback on Kuhn/Leduc + universal poker smoke configs (≤ tolerance) and add performance assertions (batch latency, bytes processed). ▢ (Kuhn/Leduc threaded smoke run: 2025-10-01T06:20:00Z; universal poker smoke still pending once policy reconstruction fix lands.)
         - 2025-10-02T05:43:21Z — Native vs Python chunk parity regression (`tests/unit/test_mccfr_solvers.py::test_native_batched_chunks_match_python_traversal`) compares counterfactual values within 1e-6 and ensures the Python-selected action is present in the native action mask; use this harness before enabling any new abstraction.
   - [x] Introduce configuration knobs for batch size and memory watermark; expose metrics (`br_batch_ms`, `infoset_bytes`). (2025-09-30T23:45:02Z — chunk_limit, cache_* telemetry, and policy latency metrics plumbed through native bridge.)
4. **Python Adapter Integration**
   - [x] Update `NativeMCCFRSolver` to request batches, read/write the LMDB cache, and surface batch metrics via `cache_stats`. (2025-09-30T19:11:10Z — see `logs/20250930_025855_dev/training_log.md`).
   - [x] Extend runner logging to emit batch-level telemetry (`best_response_batches`, `batch_elapsed_ms`).
5. **Benchmark & Validation**
   - [x] Add smoke config for native Leduc threaded traversal (`configs/eval/leduc_native_threaded.yaml`) and capture queue telemetry (2025-10-01T06:13:09Z — see `logs/eval_leduc_threaded/events.jsonl`).
   - [ ] Add universal 3-max / bucketed 6-max threaded smokes once policy reconstruction fix lands.
     - 2025-10-02T10:54:56Z — Heads-up `universal_dev_small_quick` smoke (dev_small abstraction, truncated ranks/raises) completes in <1s with native telemetry; use as Stage-2 guardrail while awaiting 3-max/bucketed abstractions.
   - [ ] Record baseline before/after metrics (wall-clock, peak RSS, cache hit rate) in the training log.

## Stage 3 — Parallel Traversal Prep (P3–P4)

> Goal: push traversal-side parallelism so native MCCFR (iterations + batched BR) achieves ≥4× speedup over Stage 2 while staying deterministic and within the 48 GB memory ceiling.

1. **Work Decomposition Study**
   - [x] Catalogue traversal hot spots (strategy updates, sampling, regret aggregation) using Stage 2 telemetry; document proposed split points for parallel work queues (public state frontiers vs. action branches). (2025-10-02T11:10:00Z — see `docs/mccfr_parallel_design.md` and `logs/20250930_025855_dev/training_log.md`.)
   - [x] Produce seed/PRNG strategy ensuring each worker receives deterministic random streams (e.g., hash(info_state, iteration, worker_id)). (2025-10-02T11:35:00Z — deterministic SplitMix/FNV seeding integrated in `native/mccfr/batched_traversal.cc`, telemetry surfaced via `seed_*` metrics; see `logs/20250930_025855_dev/training_log.md` entry 2025-10-02T11:35:00Z.)
2. **Thread-Pool Scheduler Prototype**
   - [ ] Implement `TraversalTaskQueue` + worker pool in `native/mccfr/batched_traversal.cc` that shards traversal across `config.num_threads` with bounded queue depth and memory watermark compliance.
     - 2025-10-02T11:50:00Z — Initial worker pool with deterministic seeds, queue throttling, CPU sampling, and staged accumulator flushes landed (`native/mccfr/batched_traversal.cc`, `native/python/bindings.cc`); remaining work: dynamic backpressure tuned for prod_full workloads.
   - [x] Introduce per-worker buffers for regret and value deltas; flush via staged reductions to avoid contention. Ensure compatibility with existing LMDB cache writer. (2025-10-02T11:50:00Z — reduction_threshold option + async writer verified in unit regression.)
   - [x] Expose new knobs via pybind (`max_queue_depth`, `scheduler_tick_ms`, `cpu_target_util`) and plumb through `src/evaluation/exploitability/solvers.py`. (2025-10-02T11:50:00Z — options now surfaced through `BatchedBestResponseOptions`; telemetry reports worker flushes, throttle events, and CPU utilisation.)
3. **Determinism & Correctness Harness**
   - [x] Add native regression (`mccfr_traversal_threaded_test`) verifying identical exploitability/regret traces when running 1 vs N threads (seed fixed). (2025-10-02T12:05:00Z — `native/tests/batched_traversal_determinism_test.cc`.)
   - [x] Extend `tests/unit/test_mccfr_solvers.py` with a multi-thread parity case on dev_small abstraction, asserting exploitability parity and identical LMDB chunks. (2025-10-02T12:05:00Z — `test_native_solver_thread_parity`.)
4. **Instrumentation & Telemetry**
   - [x] Emit worker utilisation, queue depth histogram, per-worker RSS, and reduction latency (`worker_util_mean`, `queue_depth_hist`, `reduction_ms_mean`) from the native bridge; surface via `cache_stats()`. (2025-10-03T08:40:00Z — native telemetry now reports infosets/sec, wall time, queue histograms, reduction latencies, peak RSS, and worker/cpu utilisation; Python adapter propagates the fields into cache stats.)
   - [x] Log scheduler backpressure events and throttling decisions; add alert when utilisation <70 % with threads>1. (2025-10-03T04:28:00Z — `native/mccfr/batched_traversal.cc` now records `backpressure_events`, pybind exposes the metric, and `evaluation.runner` raises `scheduler_backpressure` alerts when producers stall.)
   - [x] Allow per-config CPU utilisation guardrails: `resources.cpu_util_threshold` overrides the default for whole runs, while `solver.batched_best_response.cpu_util_alert_threshold` tunes candidate-specific limits (2025-10-02T20:35:30Z — evaluation runner + configs updated; dev_small benchmark clears alerts at 0.60/0.35 thresholds).
5. **Performance Benchmarks**
   - [x] Create benchmarking harness (`tools/benchmarks/mccfr_traversal.py`) comparing Stage 2 vs Stage 3 on dev_small and prod_full configs. Record wall time, RSS, infosets/sec.
     - 2025-10-02T12:25:00Z — Initial harness stub added (executes eval_runner for baseline/candidate configs and captures elapsed time + native telemetry).
     - 2025-10-03T08:05:00Z — Harness now accepts optional `prod_full` configs, parses alerts, and writes Markdown/JSON summaries for training-log ingestion; CI wiring blocks runs with scheduler alerts.
     - 2025-10-02T20:40:00Z — Added prod_full benchmark configs (`configs/eval/universal_prod_full_quick.yaml`, `tmp/universal_prod_full_mt.yaml`) to mirror dev_small runs with Stage‑3 guard thresholds at ≥0.70.
   - [ ] Update training log with before/after metrics (≥4× speedup target) and attach plots (events.jsonl entries `metric":"stage3_parallel_speedup"`).
   - [ ] Generate prod_full abstraction assets (card + action buckets per `docs/abstraction_bucketing_plan.md`), add Stage 3 benchmark configs mirroring the dev_small setup, and record CPU thresholds (retain ≥0.70 guard) before enabling prod_full runs.
6. **Documentation & Guardrails**
   - [ ] Update `docs/mccfr_native_plan.md` and `docs/evaluation.md` with Stage 3 workflow, config knobs, and gating criteria. Note required hardware assumptions (32 CPU threads, 48 GB RAM budget).
   - [ ] Amend `AGENTS.md` to enforce Stage 3 guardrail: no prod_full evals until parallel traversal parity and perf targets logged.

## Instrumentation & Tooling

- [ ] Add `mccfr_cache_usage` metric to `events.jsonl` summarising hits/misses/bytes per run.
- [ ] Wire `--cache-path` override into evaluation configs to allow per-run cache directories.
- [ ] Document cache maintenance (purge command, version bump protocol) in `docs/evaluation.md`.

> Update this document as tasks are completed (include timestamps + training-log references) and synchronise with `docs/backlog.md`.
