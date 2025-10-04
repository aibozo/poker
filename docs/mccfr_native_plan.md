# MCCFR Native Optimization Roadmap

## Goals
- Reduce wall-clock time for exploitability sweeps on bucketed No-Limit abstractions to < 2h.
- Cap solver memory below 48 GB during gating runs while preserving determinism/logging.
- Provide a repeatable C++ build + packaging workflow that integrates with the existing Python evaluation stack.

## Phased Workstream

### Stage 0 — Baseline (current)
- Python OpenSpiel MCCFR wrapper (`OpenSpielMCCFRSolver`) with progress/resource logging.
- Known limitations: single-threaded traversal, expensive best-response (Python `best_response.py`), high memory consumption for 6-max.

### Stage 1 — Native Binding Lift (range: P3, effort: medium)
- Author `native/mccfr` library exporting thin C++ wrappers around OpenSpiel's C++ MCCFR APIs.
- Bind via pybind11 (`src/evaluation/native/mccfr.py`) exposing `run_iterations`, `average_strategy`, and deterministic seeding controls.
- Acceptance tests: parity vs Python solver on Kuhn/Heads-up abstractions (≤1e-4 exploitability delta after 1k iterations); iteration time improvement ≥3× on bucketed smoke config.
- Status 2025-09-30: Completed initial bridge using pyspiel-backed native solver with configurable backend, unit parity checks, and build scaffold ready for further optimisation.

### Stage 2 — Batched Best Response (range: P3-P4, effort: high)
- Implement reusable best-response traversal storing infoset tables in a compressed LMDB cache keyed by abstraction + bet size set.
- Update runner to stream intermediate exploitability estimates using cached BR results; add memory watchdog to abort if >48 GB.
- Instrument C++ layer to emit per-iteration timing/heap metrics back to Python logging.
- Design details captured in `docs/mccfr_stage2_design.md`; implement cache scaffolding before enabling multi-player native runs.

### Stage 3 — Parallel Traversal (range: P3-P4, effort: medium)
- Introduce a native task scheduler (thread pool) that shards traversal across `num_threads`, honours
  queue guardrails (`max_queue_depth`, `min_queue_depth`), and throttles via CPU-util backpressure
  (`cpu_target_util`, `scheduler_tick_ms`).
- Maintain determinism with per-task fingerprints and seed hashing (`seed_base`, `seed_stride`),
  staged accumulator flushing, and parity tests that compare 1-thread vs N-thread LMDB payloads.
- Surface telemetry for queue depth, worker flushes, throttle events, and CPU utilisation through the
  pybind bridge so evaluation runs can raise alerts when utilisation <70 % or excessive throttling
  occurs.
- Exit criteria: ≥4× speedup versus Stage 2 on `dev_small` and `prod_full` benchmarks (wall time and
  infosets/sec), RSS <48 GB, deterministic parity across seeds/threads, and documented guardrails in
  AGENTS/evaluation guides before enabling large bucketed evals.
- Until these criteria are met, prod_full exploitability runs stay blocked; rely on `dev_small`
  benchmarks to measure progress. Record the gate clearance in the training log
  (`stage3_parallel_speedup`, `stage3_memory_envelope`) before scheduling any prod_full evaluation.

### Stage 4 — GPU-Assisted Policy Evaluation (range: P4, effort: low)
- Optional CUDA kernel or TorchScript bridge for evaluating average policies when computing exploitability.
- Use asynchronous streams to overlap evaluation with traversal; gate entrance on passing Stage 3 metrics.

## Build Workflow
- Source tree: C++ under `native/` (mirrors `src/evaluation/native/` Python bindings).
- Build system: CMake + Makefile wrapper (`make native-build`) generating artifacts in `build/native` (default Release). Tier-0 optimisations are enabled by default via `POKER_TIER0_NATIVE=ON`, which sets `CMAKE_BUILD_TYPE=Release`, applies `-O1 -DNDEBUG`, and forces OpenSpiel to configure as Release. Disable with `-DPOKER_TIER0_NATIVE=OFF` if debug builds are required.
- Compiler requirements: GCC ≥ 11 (C++20), pybind11 (via `uv` extras or vendored), OpenSpiel headers/libraries accessible through `uv` environment.
- Tests: add `ctest` targets for native unit tests; from Python run `uv run pytest tests/native` after build.

## Documentation & Logging
- All stages must update `docs/mccfr_native_plan.md` with completion notes and gating metrics.
- Each run involving native solver must record `mccfr_native_version` tag in `events.jsonl` (to be added during Stage 1 implementation).
- Backlog items in `docs/backlog.md` track status; training log entries should reference the relevant stage and measured speedups.

## Next Actions
1. Stage 1 implementation backlog item (bridge to C++ binding).
2. Extend CI to build native target (`make native-build`) on optional path; document fallback when compiler unavailable.
3. Prepare benchmarking harness comparing Python vs native iteration (toy + bucketed smoke configs).
