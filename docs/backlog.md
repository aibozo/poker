# Backlog & Open Prerequisites

This list tracks tasks discovered while executing the phase roadmap that must be completed before dependent work can continue. Update this file whenever a dependency blocks progress and reference the relevant training log entry.

## Cross-Phase — Performance Optimizations
> 2025-10-01T06:06:52Z — PERF optimization guide landed; Tier 0 tasks are unmet (no TF32 toggle in repo, OpenSpiel build still default).

- [x] [range:P2] [effort:medium] **Implement Tier 0 O1 release builds & TF32 enablement**: add Release-flagged OpenSpiel build target and wire TF32/fused AdamW defaults into learner bootstrap; required before benchmarking P1 perf tests. (2025-10-01T07:10:00Z — `logs/20250930_025855_dev/training_log.md` entry appended.)
- [range:P3] [effort:medium] **Evaluation runtime guardrails**: make the exploitability runner detect universal/bucketed configurations before launch, emit warnings with estimated state counts, and refuse runs unless the Stage‑2 optimisation flag is flipped. Include unit coverage.

## P3 — Deep CFR & Evaluation
> 2025-09-30T15:10:43Z — Implemented Monte Carlo CFR solver adapter with external/outcome sampling plus validation suite; see `logs/20250930_025855_dev/training_log.md` (entry 2025-09-30T15:10:43Z).

### Card & Action Abstractions
- [range:P3] [effort:medium] **Ship `dev_small` abstraction profile**: implement card/action bucketing registry, generate development bucket assets, wire Hydra configs, and update observation/action encoders. Blocker for enabling threaded universal smokes without tabular blow-up.
- [range:P3-P4] [effort:high] **Ship `prod_full` abstraction profile**: generate high-resolution buckets (EHS-driven flop/turn/river) and action tables, integrate with native MCCFR cache keys, and document resource expectations. Requires `dev_small` + Stage-2 traversal validation.
- [range:P3] [effort:low] **Abstraction guardrails & tests**: add unit/property tests for bucket determinism, enforce profile selection guardrails in exploitability runner, and log active bucket metadata.

### MCCFR Optimization Track
> 2025-09-30T17:44:23Z — Stage 1 native MCCFR bridge landed (`logs/20250930_025855_dev/training_log.md`, entries 2025-09-30T17:44:23Z & 2025-09-30T17:32:31Z).
- [range:P3-P4] [effort:high] **Implement batched best-response evaluator**: cache per-abstraction best-response trees and reuse traversal state across iterations to keep peak memory <48 GB on 6-max buckets.
  - 2025-09-30T19:11:10Z — Python adapter + LMDB batch cache landed (`logs/20250930_025855_dev/training_log.md`, entry 2025-09-30T19:11:10Z). Native traversal (Stage 2 C++ tasks) still open; keep item until universal_poker smoke passes.
  - 2025-09-30T19:34:00Z — Native LMDB cache now stores CRC-protected payloads with legacy fallback; C++ traversal remains outstanding.
  - 2025-09-30T19:45:00Z — Batched traversal C++ stub + placeholder test added; full traversal logic still outstanding (blocked pending infoset serializer design).
  - 2025-09-30T22:14:15Z — Python map-size regression (`tests/unit/test_native_cache_limits.py`) guards against LMDB overflows; native env-level map-size test remains unsafe and is deferred.
  - 2025-09-30T22:17:53Z — Native `mccfr_lmdb_map_size_test` invokes helper binary to assert map-size overflow without aborting ctest; remaining work is real batched traversal implementation.
  - 2025-09-30T23:45:02Z — Native traversal now hydrates infoset chunks into LMDB and surfaces cache telemetry (`logs/20250930_025855_dev/training_log.md`, entry 2025-09-30T23:45:02Z); outstanding validation tasks moved to checklist item 5.
  - **Open items (Stage 2 traversal delivery)**
    1. Add regression suite (toy games + universal poker smoke) validating parity vs Python fallback and logging throughput/memory.
    2. Document new build flow (OpenSpiel flags, pybind prerequisites) and update Stage 2 exit criteria.
    3. Stream policy slices for universal poker so the native bridge no longer materialises the entire tabular policy (`tabular_policy_from_callable`)—current implementation throws `std::bad_alloc` on bucketed smoke (see `logs/eval_bucketed_smoke_native/events.jsonl`).
  - Subtasks tracked in `docs/mccfr_optimization_tasks.md#stage-2--batched-best-response-p3-focus`.
- [range:P3] [effort:medium] **LMDB cache scaffolding for Stage 2**: build `native/mccfr/cache` helpers per `docs/mccfr_stage2_design.md` and add instrumentation hooks for cache hit/miss stats.
- [range:P3-P4] [effort:medium] **Add parallel traversal harness**: shard MCCFR traversals across CPU workers (Ray actors or thread pool) while preserving determinism; define performance gates (≥4× speedup over Python baseline).
  - Subtasks tracked in `docs/mccfr_optimization_tasks.md#stage-3--parallel-traversal-prep-p3p4`.
- [range:P4] [effort:low] **Integrate CUDA policy evaluation hook**: optionally offload average-policy evaluation to TorchScript to remove Python bottleneck during exploitability logging.
- [range:P3] [effort:medium] **Patch native policy export for multi-player games**: resolve `GetStatePolicy` failures by augmenting pyspiel bindings or falling back to Python best response when native extraction is unsupported.

> When a backlog item is completed, annotate it with the completion timestamp and training log reference, then remove it once verified.
- [x] Stage 2 — Native MCCFR: implement multi-threaded batched traversal workers with queue guardrails (`native/mccfr/batched_traversal.cc`), exposing `num_threads`, utilization clamps, and telemetry fields via `native/python/bindings.cc`. (2025-10-01T06:20:00Z — `logs/20250930_025855_dev/training_log.md` entry appended.)
- [x] Stage 2 — Extend LMDB cache writer with asynchronous chunk staging, include action-mask metadata, ensure thread-safe inserts (`native/mccfr/cache/lmdb_cache.*`). (2025-10-01T08:40:00Z — see `logs/20250930_025855_dev/training_log.md`.)
- [x] Stage 2 — Python adapter: surface threading options (`num_threads`, `cpu_target_util`, `policy_latency_clip`) and updated cache stats parsing (`src/evaluation/exploitability/solvers.py`). (2025-10-01T06:20:00Z — see same training log entry.)
- [x] Stage 2 — Tests: add C++ multi-thread parity test, Python integration quick universal config (<2 min), perf benchmark logging utilization. (2025-10-02T10:55:00Z — `make native-test` now runs `mccfr_batched_traversal_parity_test`; `configs/eval/universal_dev_small_quick.yaml` completes in ≈0.27s with queue telemetry logged to `logs/eval_universal_dev_small_quick/events.jsonl`; metrics recorded in `logs/20250930_025855_dev/training_log.md`.)
- [x] Stage 2 — Documentation: update `docs/mccfr_optimization_tasks.md` and `docs/evaluation.md` with threading design, telemetry expectations, and runtime clamp guidance. (2025-10-01T06:20:00Z — `logs/20250930_025855_dev/training_log.md` entry appended.)
- [range:P3] [effort:low] **CI gate for bucket utilisation alerts**: add automation that fails the pipeline if exploitability runs emit `bucket_util_status=low` (e.g., scan `alerts.md`/`events.jsonl`). Update AGENTS.md to require alert resolution before retry.
- [x] **Stage 3 — Traversal decomposition & design doc**: document worker split strategy, deterministic seeding, and queue layout in `docs/mccfr_parallel_design.md`; required before implementing the thread-pool scheduler. (2025-10-02T11:10:00Z — see `docs/mccfr_parallel_design.md` and `logs/20250930_025855_dev/training_log.md`.)
- [range:P3-P4] [effort:high] **Stage 3 — Native thread-pool scheduler**: add `TraversalTaskQueue` + worker buffers in `native/mccfr/batched_traversal.cc`, expose scheduler knobs via pybind, and keep LMDB writer compatibility.
  - 2025-10-02T11:50:00Z — Initial worker pool + staged flushes merged; follow-up: dynamic backpressure tuning and prod_full benchmarking.
  - 2025-10-04T06:23:30Z — Reduced worker pop wait to 10µs and normalised utilisation by active/(active+idle) time. Dev_small 16-thread run now reports `worker_util_mean≈0.92`, `cpu_util_mean≈0.65`, `queue_depth_mean≈7.4`, `worker_idle_ms≈4.9`, `throttle_events=0`. Ready to extend profiling to prod_full before removing gate.
- [x] **Stage 3 — Determinism & parity harness**: create native test (`mccfr_traversal_threaded_test`) and Python regression to assert 1-thread vs N-thread exploitability within 1e-6 for dev_small abstraction. (2025-10-02T12:05:00Z — `native/tests/batched_traversal_determinism_test.cc`, `tests/unit/test_mccfr_solvers.py::test_native_solver_thread_parity`.)
- [x] [range:P3-P4] [effort:medium] **Stage 3 — Telemetry extensions**: emit worker utilisation, queue histograms, and reduction latency; surface via `cache_stats()` and trigger alerts when utilisation <70 % with threads >1. (2025-10-03T08:40:00Z — native telemetry now reports worker util, queue histograms, reduction latencies, peak RSS, and infoset rates; alert wiring in `evaluation.runner` consumes the new fields.)
- [x] [range:P3-P4] [effort:medium] **Stage 3 — Benchmark harness**: implement `tools/benchmarks/mccfr_traversal.py`, compare Stage 2 vs Stage 3 wall time/RSS/infosets-per-sec, and log `stage3_parallel_speedup` metrics.
  - 2025-10-02T12:25:00Z — Skeleton harness scripted (runs baseline vs candidate configs and records timing/telemetry).
  - 2025-10-03T08:05:00Z — Harness now covers prod_full configs, emits Markdown/JSON summaries, and surfaces scheduler alerts for CI; remaining follow-up is to wire RSS/infosets-per-sec telemetry once native metrics expose them.
  - 2025-10-03T04:28:00Z — Dev_small baseline/candidate benchmark recorded (cpu_util_mean 0.58 → 0.52, worker_util_mean 0.28 → 0.10, infosets/sec 25.6k → 10.4k). Prod_full runs remain blocked pending Stage 3 gate; continue tracking progress with dev_small only.
- [range:P3-P4] [effort:low] **Stage 3 — Documentation & guardrails**: update `docs/mccfr_native_plan.md`, `docs/evaluation.md`, and `AGENTS.md` with Stage 3 workflow plus gating criteria (≥4× speedup, memory <48 GB) before enabling prod_full evals.
