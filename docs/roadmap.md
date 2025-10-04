# Poker Agent Master Roadmap

## Vision
Build a superhuman 6-max No-Limit Hold'em agent that combines large-scale self-play training, recursive game solving, and inference-time microsolvers. The stack must leverage the local workstation (AMD 7950X, RTX 3090, 128 GB RAM) for high-throughput simulation and GPU-accelerated learning while remaining reproducible and debuggable end-to-end.

## Guiding Principles
- **Deterministic progression**: Advance only when objective exit criteria are satisfied; no stage proceeds on intuition alone.
- **Instrumentation-first**: Every subsystem exposes metrics, sanity checks, and reproducible seeds before integration.
- **Async efficiency**: CPU cores drive simulators and buffer preparation; GPU remains saturated with batched updates.
- **Microsolver alignment**: Training representations must translate cleanly into the inference-time subgame solver.
- **Modular upgrades**: Encapsulate environment, data, learning, evaluation, and deployment to enable targeted refactors.

## Global Roadmap
| Phase | Objective | Key Deliverables | Exit Criteria |
| --- | --- | --- | --- |
| P0. Foundations | Establish repo structure, configs, dependency management, CI hooks, logging utilities. | Project skeleton, Hydra/ConfigArgParse configs, `AGENTS.md` workflow, automated formatting & linting. | `pre-commit`/lint clean; sample config loads; baseline logging round-trip tested. |
| P1. Game Engine & Validation | Implement deterministic 6-max Hold'em engine with move legality, betting rounds, payouts. Introduce abstraction scaffolding. | Core engine, table manager, public/private state tensors, unit/integration tests, fast hand evaluator. | 100% engine test pass; cross-check vs known hands & pot sizes; Monte Carlo rollouts match OpenSpiel/ACPC transcripts within tolerances. |
| P2. Data Gen & Async Runtime | Build actor processes, replay buffers, trajectory format, networking or multiprocessing fabric, checkpointable queues. | Actor/learner orchestration, prioritized buffer, episode shard persistence, pausable control plane. | GPU utilization ≥85% in synthetic load test; no data loss on pause/resume; backpressure metrics stable under 512+ concurrent games. |
| P3. Advantage & Value Networks | Train Deep CFR-style networks (advantage/value) with curriculum (preflop → river). Support belief state encoding & counterfactual regret updates. | PyTorch models, optimizer schedules, distributed training loop, curriculum configs, validation scripts. | Regret loss converges per street; exploitability vs small CFR benchmark ≤ 10 mbb/100; network checkpoints reproducible across seeds. |
| P4. Recursive Solving & Policy Distillation | Integrate ReBeL-style search using learned value/strategy models, including inference-time CFR microsolver. | Search module, belief updates, action selection policy, distillation pipeline. | On-policy exploitability ≤ 5 mbb/100 vs blueprint; real-time microsolver latency ≤ 60 ms per decision on RTX 3090. |
| P5. Evaluation & Iteration | Rigorous evaluation, regression suite, opponent modeling, deployment packaging. | Head-to-head league, bankroll tracking, stratified test sets, inference packaging. | Beats baseline pros (Slumbot or best available) over 20k hands; evaluation harness automated; documentation refreshed. |

## Subsystem Roadmaps

### Game Environment & State Abstractions
1. Author deterministic engine with immutable state transitions.
2. Validate betting edge cases (side pots, all-in runouts, blinds posting).
3. Introduce observation builders (public, private, opponent stats) with schema design.
4. Add optional action abstraction (bucketed betting sizes) toggled via config.
5. Stress-test with 10M random hands; ensure no invalid transitions occur.

### Simulation & Async Runtime
1. Choose `ray`-style distributed actors (or `torch.distributed` multiprocessing) optimized for CPU pinning.
2. Implement configurable actor pools (per street / per abstraction) with telemetry.
3. Create prioritized replay buffers with disk-backed shards (LMDB or parquet) for pause/resume.
4. Build control plane for pausing, resuming, adjusting curriculum, seeding.
5. Profile throughput; tune batch sizes to saturate GPU without memory overflow.

### Learning Algorithms & Models
1. Implement Deep CFR training loop (advantage regret networks + average strategy network).
2. Schedule street-wise training (preflop, flop, turn, river) with increasing abstraction detail.
3. Adopt ReBeL-style belief state embedding and value prediction for subgame solving.
4. Introduce reinforcement fine-tuning (e.g., PPO) against current best policy for exploit improvements.
5. Automate hyperparameter sweeps via config overrides and tracked experiment IDs.

### Evaluation & Quality Assurance
1. Build scripted exploitability estimates using CFR on simplified subgames (small pot/no-limit).
2. Maintain regression suite of canonical hands with expected equities and action frequencies.
3. Run leak analysis (EV by street, fold-to-bet rates) on each new policy checkpoint.
4. Integrate opponent pools (fixed agents, random, previous checkpoints) for league play.
5. Visualize metrics (TensorBoard + Markdown summaries) aligned with `AGENTS.md` logging workflow.
6. Implement Monte Carlo CFR solver adapters (external/outcome sampling) for bucketed No-Limit evaluations before attempting large-scale exploitability sweeps.

### Inference & Microsolver Deployment
1. Package trained models with on-device inference graph (TorchScript or TensorRT) for RTX 3090.
2. Implement belief tracking and real-time subgame expansion limited by depth/branch budgets.
3. Run CFR iterations on the fly (≤ 200 iterations) with warm-start from blueprint strategy.
4. Validate latency envelopes; ensure end-to-end decision < 150 ms under load.
5. Produce CLI/REST interface for playing and evaluation harness integration.

## Milestone Readiness Checklist
- ✅ Environment deterministic tests & cross-validation complete.
- ✅ Async runtime soak-tested 12h with zero deadlocks/data corruption.
- ✅ Advantage/value nets meet loss & exploitability targets on validation sets.
- ✅ Microsolver latency/exploitability validated on held-out scenarios.
- ✅ Evaluation league automated with archival of match logs and statistical significance tests.
- ✅ Documentation and configs updated; `AGENTS.md` reflects latest workflow.
