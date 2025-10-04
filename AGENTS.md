# AGENTS WORKFLOW & EXECUTION PLAN

## Purpose
This document is the authoritative workflow for Codex agents contributing to the superhuman 6-max No-Limit Hold'em project. Follow the roadmap and gate criteria exactly—do not improvise unaudited architecture or hyperparameters. Every change must reference the relevant phase/milestone below and update the training log instructions when necessary.

## High-Level Objectives
1. Implement a bug-free ACPC-compatible 6-max engine and observation stack.
2. Build an asynchronous actor–learner runtime that saturates AMD 7950X CPU cores and the RTX 3090 GPU.
3. Train Deep CFR-style advantage/value networks with curriculum scheduling, then integrate ReBeL-style belief models for inference-time microsolvers.
4. Maintain rigorous sanity checks, logging, and evaluation (exploitability, league play) before advancing between phases.
5. Deliver an inference stack capable of sub-150 ms decisions with on-the-fly subgame solving.

## Canonical Workflow
1. **Sync Context**: Read `docs/roadmap.md` and `docs/project_structure.md`. Confirm your task belongs to the active phase.
2. **Dependency Check**: Validate that every prerequisite listed for the task/gate is satisfied. If any dependency is missing, halt, mark the training-log entry as `Status: blocked`, and add the unmet work to `docs/backlog.md` before proceeding.
3. **Plan**: Draft a 3+ step plan before modifying files unless the task is trivial.
4. **Resource Safety Review**: Before executing or scheduling any command, estimate memory/CPU/GPU footprint **and wall-time**. Clamp datasets, iteration counts, and duration; confirm the command was previously marked safe or is bounded. Inline heredoc scripts (e.g., `uv run python - <<'PY'`) must include explicit limits (sample sizes, early exits, capped traversals, runtime caps) and document the reasoning in the run log. If the review exposes uncertainty or predicts excessive runtime, pause, evaluate faster alternatives, note the blocker, and add a backlog task for deeper profiling.
   - When evaluations produce bucket telemetry, immediately inspect `logs/<run>/regret_overview.md` (generated via `uv run python tools/reporting/regret_dashboard.py logs/<run>/events.jsonl --out logs/<run>`) and record bucket utilisation status in the training log. Treat `bucket_util_status: low` as a hard blocker—halt optimisation until street coverage diagnostics are complete.
5. **Implement**: Work within the prescribed module. Adhere to directory layout and coding standards.
6. **Test**: Run mandatory tests for the touched subsystem (unit/property/perf as listed below). Capture results for the run log.
7. **Log**: Append an entry to the active run log (see *Training Log Protocol*). Include task summary, tests executed, metrics, safety clamps (memory/time) applied, observed wall-times, and any anomalies.
8. **Review Gate**: Compare outcomes against the phase exit criteria. If unmet, escalate findings; do not proceed to later phases.
9. **Document**: Update inline docs or configs when behavior changes. Keep top-level docs succinct—prefer linking to detailed READMEs if needed.

### Native Solver Build Workflow
- Native C++ sources reside under `native/`; build artifacts live in `build/native`.
- Run `make native-build` after any change under `native/` or `src/evaluation/native/`. This wraps CMake (Release build by default) and produces the `libmccfr_native` static library.
- Use `make native-clean` to remove the build directory when reconfiguring toolchains; run `make native-test` (alias for `ctest --output-on-failure`) whenever native code changes.
- Ensure `cmake` ≥3.20 and `gcc`/`clang` with C++20 support are available. Install OS packages before invoking the build; never skip logging build failures.
- Record the native build status (success/failure, toolchain, commit) in the training log alongside Python test results.
- Install validation dependencies before native runs: `uv sync --group dev --group validation` (provides `pyspiel`, `pybind11`, and headers for the native MCCFR bridge).

### Task Ordering & Dependency Discipline
- Treat the roadmap phases and checklists as a strict linear series. Do not begin a task unless every prior dependency in that phase’s checklist (and the subsystem roadmap) is complete and logged.
- When a dependency is uncovered mid-task, stop immediately, record the blocker in the training log, and push the prerequisite task to `docs/backlog.md` before resuming.
- Gates that require new tooling (e.g., solver adapters, curriculum configs) must have that tooling implemented and tested in isolation before the gate command is executed.
- Never “skip ahead” to later evaluation or scaling steps to gather data; only advance after the previous gate is explicitly marked `complete` in the training diary.

## Phase Checklist & Gate Criteria
### P0. Foundations
- Install dependencies via `uv sync --group dev`.
- Implement CI scaffolding (`just` or Make targets) for lint, type, unit tests.
- Confirm lints & type checks pass locally.
- Gate: `just ci` green (uses the uv-managed virtual environment).

### P1. Engine & Abstractions
- Build deterministic engine (`src/env/core/engine.py`) with full betting support.
- Implement hand evaluator (first in Python, optimize later via C++ if needed) and verify against known hands.
- Observation builder outputs fixed-size tensors; document schema in `src/env/README.md`.
- Tests: `pytest tests/unit/test_observers.py tests/property/test_random_rollouts.py` plus `pytest tests/integration/test_open_spiel_parity.py` (requires `uv sync --group validation`).
- Gate: No invariant violations over 10M random hands; pot accounting errors < 1e-6.

### P2. Simulation Runtime
- Use Ray actors for simulators (`src/infra/runtime/actors.py`), one actor per CPU core cluster (pin via `ray.init(num_cpus=32)` etc).
- Implement prioritized replay buffer backed by LMDB with async writes.
- Control plane (`src/infra/control/controller.py`) handles pause/resume, configuration reloads, and run metadata.
- Synthetic load test: spawn ≥512 concurrent tables, feed fake experience to learner stub to ensure queue stability.
- Metrics: GPU utilization ≥85%, queue latency <100 ms (median), zero dropped batches.
- Gate: 12h soak test with monitoring summary appended to training log.

### P3. Deep CFR Networks
- Advantage network per street (`models/advantage/<street>.py`), shared trunk + street-specific heads.
- Value network approximates counterfactual values conditioned on public state + private card encoding.
- Training loop (`src/training/loops/deep_cfr.py`) with alternating traversals and supervised updates.
- Curriculum config: start preflop + flop with coarse abstraction, progressively unlock finer bet sizes.
- Sanity checks: regret reduction per iteration (≥50% drop from start), exploitability on toy subgame ≤ 10 mbb/100.
- Gate: Full-iteration run (>=1k iterations) matches targets across three random seeds (within ±5%).

### P4. ReBeL Integration & Microsolver
- Belief state encoder unifying public state + opponent range posterior.
- On-policy search uses limited-depth CFR (≤200 iterations) warm-started from blueprint networks.
- Inference service exports TorchScript modules and runs dedicated CFR micro-iterations on GPU to respect latency budget.
- Benchmarks: 95th percentile decision latency ≤150 ms; exploitability vs blueprint policy ≤5 mbb/100 on evaluation suite.
- Gate: Stress test 5k decision points; log worst-case latency, ensure cache hits >70% for preflop beliefs.

### P5. Evaluation & Packaging
- League evaluator pits current agent vs baselines (random, rule-based, previous checkpoints, public bots if accessible).
- Statistical significance: 20k-hand matches with bankroll confidence intervals (95%).
- Produce Markdown report summarizing EV, exploitability, leak diagnostics, and training curves.
- Package inference CLI (`src/scripts/play_cli.py`) and optional REST service.
- Gate: Agent beats strongest available baseline by ≥50 mbb/100 over 20k hands with p<0.05; evaluation harness automated.

## Actor–Learner Loop Specification
- **Actors**: Ray actors hosting environment instances. Each actor batches multiple hands (vectorized) to minimize IPC overhead.
- Use `infra.runtime.env_adapter.apply_action_with_control` so payout summaries automatically reach the control-plane logs and write cumulative bankroll updates (`bankroll.json`). Run `uv run python -m tools.reporting.bankroll_report logs/<run>/bankroll.json` when reporting bankroll deltas.
- **Learner**: Single GPU learner consuming prioritized samples. Use PyTorch DDP only if multiple GPUs are added in the future.
- **Replay Buffer**: Distributed priority queue (sum-tree) sharded by stage. Disk persistence via LMDB; include checksum + schema version.
- **Control Plane**: `src/infra/control/controller.py` exposes CLI commands: `pause`, `resume`, `checkpoint`, `status`, `switch_curriculum`.
- **Backpressure Handling**: Learner publishes desired queue depth; actors adapt rollout speed or drop low-priority trajectories under sustained pressure.
- **Pausing**: When paused, flush in-flight batches, persist actor RNG states, and write manifest to `logs/<run>/pause.json`.

## Sanity Checks & Expected Outcomes
| Stage | Check | Expected Result |
| --- | --- | --- |
| Engine | Shuffle determinism toggle | Deterministic seed reproduction verified over 1M deals |
| Engine | Pot accounting | Sum of stack deltas equals pot distribution ±1e-6 |
| Engine | Randomized rollout invariants | No bankroll deviation >1e-6 over 10M hands (`uv run python -m tools.validation.random_rollout --hands 10000000 --workers 32`). |
| Engine | OpenSpiel transcript parity | Stack deltas ≤1e-6 vs universal_poker transcripts (`uv run python -m tools.validation.open_spiel_parity --hands 50`). |
| Runtime | 12h soak test | Memory growth < 5%, no actor crashes |
| Runtime | GPU saturation test | Utilization 85-97%, no CUDA OOM |
| Deep CFR | Regret trend | Regret delta monotonic decreasing (allow ≤1% jitter) |
| Deep CFR | Exploitability audit | ≤10 mbb/100 on toy game (A5 heads-up) |
| ReBeL | Microsolver latency | ≤150 ms at 95th percentile |
| ReBeL | Belief consistency | Posterior distributions sum to 1.0 ±1e-6 |
| Eval | League stability | Duplicate matches <0.5% of scheduled games |
| Eval | Statistical confidence | Wilson interval half-width ≤20 mbb/100 |

## Training Log Protocol
- **Location**: `logs/<YYYYMMDD>_<run_id>/training_log.md` (Markdown) + `events.jsonl` for structured metrics.
- **Entry Template (append at bottom)**:
  ```markdown
  ## <ISO timestamp> — <phase>/<task>
  - Summary: <1-2 sentence description>
  - Code refs: <files touched>
  - Tests: <commands + pass/fail>
  - Metrics: <key numbers>
  - Status: {blocked|in-progress|complete}
  - Next: <immediate follow-ups>
  ```
- Always mirror critical metrics in `events.jsonl` (`{"timestamp":..., "metric":..., "value":..., "tags":{...}}`).
- If a gate is not satisfied, mark `Status: blocked` and describe blockers.
- On exploitability runs, if `bucket_util_status` appears in event tags, add a separate alert entry to `training_log.md` using:
  ```markdown
  ### ALERT bucket_util_low — <ISO timestamp>
  - Summary: Bucket utilisation below threshold; halted evaluation.
  - bucket_util_status: low
  - abstraction: <profile>
  - iterations: <int>
  ```
  Investigate street mix coverage, update `docs/backlog.md` with remediation tasks, and only rerun once coverage is restored.

## Pausable Training Workflow
1. Issue `uv run python -m training.control pause --run <id>`.
2. Wait for confirmation that actors flushed (log entry `control:pause:complete`).
3. Persist outstanding replay shards (`infra/runtime/checkpoint.py`).
4. Log pause summary (elapsed time, buffer size, outstanding batches).
5. Resume via `uv run python -m training.control resume --run <id>`; verify metrics reset.

## Evaluation Workflow
- Before advancing phases P3+, ensure the Monte Carlo CFR solver adapter is implemented (`evaluation.exploitability.solvers`) and validated on toy abstractions. **Do not** schedule `configs/eval/universal_native_smoke.yaml`, any `configs/eval/bucketed_*`, or `configs/eval/holdem6max.yaml` until the Stage‑3 scheduler backlog items (benchmark harness + documentation/guardrails) are marked complete—they still require hours and risk destabilising the workstation. For native smoke tests use `configs/eval/universal_dev_small_quick.yaml`; it exercises the pipeline with conservative guardrails.
- League evaluation command: `uv run python -m evaluation.league.launch --schedule configs/eval/league.yaml`.
- Generate Markdown summary via `uv run python -m evaluation.report --run <id> --out logs/<run>/eval.md`.
- Archive opponent strategies & match logs under `data/eval/<run_id>/`.
- The exploitability runner now exits with `SystemExit` if `bucket_util_status` resolves to `low`. Treat this as a failure requiring immediate investigation; document remediation steps in the training log before rerunning.
- Before marking an evaluation pass, run `uv run python -m tools.ci.check_bucket_alerts logs/<run>`; the script now fails on bucket-util, `cpu_util_low`, and `scheduler_throttle` alerts. Resolve the underlying utilisation/backpressure issue before proceeding.
- Prefer `uv run python -m tools.eval_runner --config <cfg> --log-dir logs/<run> [--out …]` for exploitability jobs; it runs the evaluation, updates `logs/latest`, and checks utilisation alerts automatically. When using the native scheduler, supply queue/cpu guardrails (`batched_best_response.max_queue_depth`, `min_queue_depth`, `scheduler_tick_ms`, `cpu_target_util`, `reduction_threshold`) and log the chosen envelope. If the runner is invoked manually, follow up with `uv run python tools/publish_run.py logs/<run>` and `uv run python -m tools.ci.check_bucket_alerts logs/<run>` before `just ci`.
- For Stage‑3 speedup tracking, run `uv run python -m tools.benchmarks.mccfr_traversal --baseline <stage2_cfg> --candidate <stage3_cfg> [--prod-full-baseline … --prod-full-candidate …]`. Attach the generated `summary.json`/`summary.md` under `logs/benchmarks/mccfr_traversal/` to the training log entry and flag any alerts surfaced in the summary before enabling prod_full evaluations.
- Prod_full configurations (`configs/eval/universal_prod_full_quick.yaml`, `tmp/universal_prod_full_mt.yaml`, etc.) are **blocked** until Stage 3 gating metrics are recorded (≥4× speedup vs Stage 2 dev_small, RSS <48 GB, no throttles/backpressure). Only run `dev_small` (and any approved dev-medium profile) during Stage 3 execution; log the gate clearance explicitly before touching prod_full.

## Coding Standards
- Python: black + isort + flake8 + mypy (strict). C++: clang-format, ccache for builds.
- Type hints mandatory; prefer dataclasses/Pydantic for structured payloads.
- Unit tests must accompany new logic. Include property tests for probabilistic code.
- Document non-obvious algorithms inline; reference academic sources (e.g., Brown & Sandholm 2019).

## Communication Protocol
- Keep responses concise but complete; reference file paths & line numbers when summarizing changes.
- If unexpected repo changes unrelated to your work appear, halt and request guidance.
- Never run destructive commands without explicit instruction (approval mode is `never`).

## When In Doubt
- Re-read this document and the roadmap. If ambiguity remains, prefer the most conservative interpretation and document the uncertainty in the training log.
- Do not implement alternative algorithms or heuristics unless explicitly added to the roadmap and sanctioned here.
