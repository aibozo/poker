# Evaluation Harness Specification

## Objectives
- Quantify exploitability throughout training using configurable subgame solvers.
- Manage league play between blueprint checkpoints, historical agents, and scripted opponents.
- Produce reproducible Markdown and JSON summaries for ingestion by the logging workflow.

## Components
- `src/evaluation/exploitability/runner.py`: Entry script orchestrating CFR-based exploitability measurement on configurable abstractions.
- `src/evaluation/exploitability/cfr.py`: Library for running CFR/Deep CFR/RCFR variants on toy subgames with shared interfaces.
- `src/evaluation/league/scheduler.py`: Builds match schedules and handles bankroll accounting.
- `src/evaluation/league/agents.py`: Adapter layer to wrap policies (blueprint, microsolver, scripted).
- `src/evaluation/report.py`: Aggregates metrics, generates Markdown/JSON reports, and writes into `logs/<run>/eval.md`.

## Exploitability Pipeline
1. **Config Selection**: Hydra config defines abstraction (`toy_heads_up`, `bucketed_6max`), iterations, solver backend (`mccfr`, `external_sampling_mccfr`, `outcome_sampling_mccfr`, or `decay` fallback), convergence tolerance, RNG seed, and a resource envelope (`resources`) encoding CPU thread caps, memory ceiling, and progress logging cadence. Set `solver.backend: native` to opt into the pyspiel-backed C++ MCCFR implementation (default `python`). Toggle native cache scaffolding with `solver.cache.enabled` (defaults to `true`).
2. **Solver Setup**: Create solver instance with access to engine abstractions; ensure deterministic deck when comparing across versions. Monte Carlo CFR (external or outcome sampling) must be configured for bucketed No-Limit sweeps—tabular CFR (`open_spiel_cfr`) is only permitted for toy heads-up tasks.
3. **Execution**: Run CFR iterations, logging per-iteration regret, exploitability estimates, and runtime metrics via `LogEvent`. Use the `progress_interval` option to stream progress events so resource spikes can be detected early. When the native batched best-response path is enabled the runner also emits `exploitability_native_metrics_{snapshot,progress,final}` events capturing queue telemetry (`queue_depth_mean`, `queue_depth_p95`), batch sizing (`batch_bytes_mean`, `batch_bytes_p95`), batch counters (`batches_enqueued`, `batches_dequeued`), policy latency percentiles, and Stage 3 scheduler stats (`worker_flushes`, `throttle_events`, `cpu_util_mean`, `cpu_util_p95`, `seed_*`). Monitor these events in `logs/<run>/events.jsonl`; any `throttle_events > 0`, `cpu_util_mean` below the configured guard (`resources.cpu_util_threshold` or `solver.batched_best_response.cpu_util_alert_threshold`), or `seed_checksum` mismatch invalidates the run until investigated and logged.
4. **Gating Criteria** (runtime-aware):
   - **Current phase (P3)** — gate only on *toy abstractions* that complete in minutes: Kuhn/`toy_heads_up` and Leduc (`leduc_native`). Require exploitability ≤10 mbb/100 before advancing.
   - **Deferred (post-Stage‑2 optimisations)** — bucketed 3-max/6-max and universal poker configs remain offline until the Stage 3 scheduler work (backpressure + benchmarking) is fully complete. Use `configs/eval/universal_dev_small_quick.yaml` for development smokes; it applies conservative guardrails (including `cpu_util_threshold: 0.6`) and completes in <1 s while exercising the native pipeline.
   - `solver.name`: use `mccfr`/`external_sampling_mccfr` (set `sampling: external`) or `outcome_sampling_mccfr` for Monte Carlo runs; use `decay` only for lightweight dry runs. Avoid `open_spiel_cfr` except for legacy experiments—it is tabular and will explode on 6-max.
5. **Artifacts**: Persist JSON summary with fields (`exploitability`, `iterations`, `runtime_sec`, `confidence_ci`) and Markdown table for `AGENTS.md` log template. Use `just eval-holdem` (wraps `tools.eval_runner`) to run the OpenSpiel baseline sweep (defaults to `kuhn_poker`; swap the `solver.game` string for the desired `universal_poker` configuration). For large abstractions run the job in a dedicated terminal and monitor `logs/<run>/events.jsonl` to ensure memory stays within budget and resource events confirm the applied envelope.

### Native Batched Best-Response Parity & Action Masks

- **Purpose**: ensure the native pyspiel bridge serialises the same counterfactual values as the legacy Python traversal and that the streamed action masks include every action requested by downstream evaluators. Run this check whenever the batched traversal, cache schema, or LMDB writer changes, and before promoting new abstractions (e.g., universal/bucketed) into CI.
- **Command**: `uv run pytest tests/unit/test_mccfr_solvers.py::test_native_batched_chunks_match_python_traversal -q`. The regression drives the native bridge on Kuhn poker, replays the Python batched evaluator, and asserts:
  1. Per-infoset counterfactual values match to ≤1e-6.
  2. Action masks emitted by the native payload include the Python-selected action (mask tokens are comma-separated integers appended as the fourth column in `info_state|action|cf,br|mask`).
- **Adapting to other abstractions**: point the config override inside the test (or a copy of it) at the desired abstraction, then rerun the parity check before re-enabling universal or bucketed eval configs. Treat a mismatch as a hard blocker; investigate policy reconstruction or cache staging before running long exploits.
- **LMDB layout reminder**: native chunks are CRC-wrapped; each line encodes `info_state|action|cf_value,best_response_value|mask`. The Python evaluator still stores `info_state|action|cf_value`; use the parity harness to compare the `cf_value` column while treating mask semantics as native-only metadata.

### Dependency Checklist (Exploitability)
1. MCCFR solver adapter implemented and unit-tested (`evaluation.exploitability.solvers`).
2. Toy heads-up exploitability check passes (≤10 mbb/100) using the same solver configuration.
3. Progress logging verified locally before scheduling long-running bucketed sweeps.
4. Resource envelopes agreed (CPU threads, memory cap) and documented in the training log prior to launch.

## League Play Workflow
- **Opponent Pools**: YAML spec listing opponents with metadata (policy path, type, weighting). Supports `fixed`, `historical`, `external`.
- **Scheduling**:
  1. Expand matchups into round-robin or Swiss-style pairings based on pool config.
  2. Generate seeds per matchup to guarantee reproducibility (seed = hash(opponent ids + hand index)).
  3. Persist schedule manifest for restart (`logs/<run>/league_schedule.json`).
- **Execution**: Each match comprises batched hand blocks (e.g., 500-hand segments) executed via async runtime; results streamed back as `LogEvent`s.
- **Metrics**:
  - EV (mbb/100) with Wilson 95% CI.
  - Std dev of bankroll after each block.
  - Action frequency deltas vs blueprint.
  - Leak detectors (fold-to-3bet, cbet frequencies).
- **Termination Criteria**: Minimum 20k hands per core opponent. Early stop allowed if CI half-width < 20 mbb/100 and result direction clear.

## Reporting Format
- Markdown sections:
  - Overview (checkpoint name, config, seeds).
  - Exploitability summary table.
  - League results table.
  - Leak analysis bullet list capturing major deviations.
- JSON summary replicates key metrics for automated tracking (`logs/<run>/eval.json`).
- Reference `tools.logging.MarkdownEntry` for structured updates appended to training log.

## Validation & Tests
- Unit tests for schedule generation (balanced matches, deterministic seeds).
- Property tests: verifying bankroll conservation and symmetry when identical agents face each other.
- Regression tests referencing published bot results (e.g., Slumbot logs) to confirm harness alignment.
- Continuous integration smoke test: stub policies playing 200 hands to ensure pipeline wiring.

## Integration Points
- Training loop triggers `evaluation.exploitability.runner` after each curriculum stage completion.
- Control plane exposes `uv run python -m evaluation.league.launch --schedule ...` for manual runs.
- Reports feed back into `AGENTS.md` workflows; gate checks read from JSON summary to guard progression into later phases.


## CFR Baseline (Kuhn Poker)
- `max_iterations`: 2000 (decay ~1e-3 exploitability).
- `just eval-holdem`, `just eval-kuhn`, `just eval-leduc`, and `just eval-universal-dev` commands produce JSONL logs under their respective `logs/eval_*` directories; override `solver.name` with `mccfr` (plus `sampling`) for No-Limit abstractions. The wrapper automatically updates `logs/latest` and enforces bucket-utilisation checks.
- Gate suggestion: require exploitability ≤1e-3 before progressing from solver integration to policy distillation.

## Resource Envelope Defaults

- Bucketed CFR sweeps run with `cpu_threads=24` while capping BLAS/OpenMP thread pools (`omp_threads=24`) to keep CPU utilisation around 90% without saturating all cores.
- `max_memory_gb=96` enforces an address-space limit via `resource.setrlimit`, ensuring tabular buffers cannot overrun the 128 GB host RAM.
- `progress_interval=50` and `progress_log_interval_sec=60` throttle structured progress updates to at most once per minute, reducing log churn while still providing liveness indicators.
- The runner emits an `exploitability_resource_envelope` event at start-up; verify this before launching long sweeps and adjust overrides when running on alternate hardware.

## MCCFR Optimisation Path

- See `docs/mccfr_native_plan.md` for the staged roadmap migrating the solver to native C++ (pybind11 bridge, batched best response, parallel traversal, and optional GPU hooks).
- Backlog tags in `docs/backlog.md` capture priority, phase range, and engineering effort; Stage 1 (native binding lift) is complete as of 2025-09-30T17:44:23Z—subsequent phases remain outstanding.
- During transition phases, record whether the Python or native backend is in use via `mccfr_backend` tag in the evaluation events.
- Known limitation: native `average_policy` queries currently return `Infinity` for multi-player universal poker because OpenSpiel does not expose `GetStatePolicy`—use the Python backend until Stage 2 batched best-response work resolves this.
- Current workaround: the native adapter falls back to the Python MCCFR implementation when native `SpielError`/`MemoryError` is raised, ensuring exploitability remains finite while still benefiting from native iteration speedups. Progress/final events include `cache_hits`/`cache_misses` tags so cache behaviour is observable.
- Stage 2 partial delivery: enabling `solver.batched_best_response` (see configs) switches exploitability queries to the batched evaluator, writing per-player chunks to the LMDB cache and emitting `br_cache_hits`, `br_cache_misses`, `br_chunks`, `br_elapsed_ms`, and queue telemetry (`queue_depth_mean`, `queue_depth_p95`, `batch_bytes_mean`, `batch_bytes_p95`, `batches_{enqueued,dequeued}`) alongside the usual cache metrics. Reference `configs/eval/leduc_native_threaded.yaml` for a minimal threaded smoke exercising the scheduler. **Do not enable the universal/bucketed configs until Stage‑2 items are complete**; they still fall back to exhaustive traversal and can run for many hours.

### Runtime Guardrails & Deferred Evaluations

- **Required before any native change**: run `configs/eval/universal_dev_small_quick.yaml` (dev_small) and capture the telemetry snapshot.
- **Prod_full configs remain blocked** until Stage 3 gating metrics are recorded (≥4× speedup vs Stage 2 dev_small, RSS <48 GB, zero throttles/backpressure). Do **not** schedule `configs/eval/universal_prod_full_quick.yaml` or the benchmark harness variants until the block is cleared and logged in the training diary/backlog.
- `configs/eval/universal_native_quick.yaml`, `configs/eval/bucketed_smoke_native.yaml`, and other heavy universal/bucketed configs stay offline until Stage 3 notes explicitly mark them enabled. Running them today causes multi-hour stalls or OOMs—stop immediately and log a blocker if they are triggered accidentally.
- Always stop and log a backlog item if wall-clock estimates exceed a few minutes; never rely on ad-hoc timeouts for long traversals.
  ```yaml
  solver:
    name: mccfr
    backend: native
    sampling: external
    batched_best_response:
      enabled: true
      batch_size: 4096
      cache_namespace: br_batch
  ```
