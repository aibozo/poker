# PERF_OPTIMIZATION_GUIDE.md

**Scope.** This guide specifies *exact* optimization work for the SixMax‑Strongest project. Implement tasks in priority order. Do not substitute algorithms or libraries unless explicitly instructed here.

**Hardware assumptions.** 1× RTX 3090 24 GB (Ampere/TF32), 1× Ryzen 9 7950X (16C/32T), 128 GB RAM, fast NVMe.

**KPIs (must track):**

* **GPU util.** `gpu.util >= 80%` during learning steps.
* **Throughput.** `actor.decisions_per_sec >= 25k` aggregate (6‑max, discrete actions).
* **Latency.** Resolver P95 `<= 1.5×` budget (Phase 4 gates).
* **Data freshness.** Actor→learner staleness `< 120s`.
* **I/O overhead.** Logging < 3% wall time; checkpoint < 10s (async).

---

## Tier 0 — **Immediate, highest impact** (implement before long runs)

### O1. **Release builds & CPU/GPU math modes**  *(Critical)*

**Why:** Free 10–40% across the stack.
**Do:**

* Build OpenSpiel in **Release** (`-O3 -DNDEBUG -march=native -fno-omit-frame-pointer`).
* Enable **TF32** matmuls on Ampere: in training init

  ```python
  torch.backends.cuda.matmul.allow_tf32 = True
  torch.set_float32_matmul_precision("high")
  ```
* Use **PyTorch 2.x** with **fused AdamW** (`torch.optim.AdamW(..., fused=True)` if available; otherwise standard AdamW).
* Set `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128` to reduce allocator fragmentation in long runs.
  **Exit:** Micro‑benchmark (5k steps of MLP 1024×5) ≥1.2× speedup vs debug build / TF32‑off baseline.

---

### O2. **AMP + `torch.compile` on the learner**  *(Critical)*

**Why:** 1.3–1.8× faster MLP training on 3090 plus lower VRAM.
**Do:**

* Use autocast + GradScaler; keep loss in fp32.
* Wrap advantage nets with `torch.compile(dynamic=False)` (inductor). Compile once per street.
* Freeze shapes (batch, feature dims) to keep compiler happy.
  **Exit:** `gpu.util >= 80%` and `steps/sec` improves ≥ 30% vs eager fp32 baseline.

---

### O3. **Actor batching + CPU inference pipeline**  *(Critical)*

**Why:** Actors bottleneck if they call the network per environment step.
**Do:**

* Each actor manages **N environments (N=64 default)** and **batches forward passes**: accumulate `(obs, legal_mask)` until `B>=512` or 2 ms, then run a single CPU forward on **TorchScript** model loaded with MKL (or OpenBLAS).
* Use **regret‑matching on batched logits**; apply legal masks as bitsets, not Python loops.
* Pin actor processes to **distinct CPU cores**; set `OMP_NUM_THREADS=1` for each actor; reserve a small pool (2–4 threads) for BLAS within the actor to process the batch.
* Pull weights every 5 s; avoid GPU use on actors to prevent contention.
  **Exit:** `actor.decisions_per_sec >= 25k` on 28 actors; `illegal_action_rate == 0`.

---

### O4. **Zero‑copy, disk‑backed reservoirs**  *(Critical, correctness + perf)*

**Why:** Keeps RAM pressure low and avoids Python GC stalls.
**Do:**

* Store per‑street memories as **NumPy memmaps** (contiguous, dtype‑stable).
* Write via **chunked appenders** (e.g., 64 k samples/chunk) and **single writer thread** per actor; no per‑sample Python object allocation.
* For the learner, sample using **`torch.frombuffer`** to avoid copies, then `.to(device, non_blocking=True)` with **pinned memory**.
  **Exit:** Learner input pipeline sustains target batch sizes without blocking (`Data wait` < 5% in profiler).

---

### O5. **Asynchronous logging & checkpointing**  *(Critical for stability)*

**Why:** Synchronous JSON and large `.pt` writes can stall training.
**Do:**

* Buffer JSONL logs (64 kB chunks) to an async writer thread; flush at 1 s or on phase change.
* Checkpoints: write to a temp file then atomic rename; offload serialization to a worker process using `torch.save` with `use_new_zipfile_serialization=True`.
  **Exit:** 15‑minute eval cadence unaffected; checkpoint wall time < 10 s.

---

### O6. **Pausable control plane with safe barriers**  *(Critical)*

**Why:** Prevents partial writes and inconsistent weights.
**Do:**

* Actors poll `pause.flag` every 500 ms; on pause: finish hand, flush buffers, stop producing samples.
* Learner: on pause: complete step, checkpoint, flush logs.
  **Exit:** Pause/resume cycle causes **no** data corruption; reservoirs remain loadable; training restarts within 60 s.

---

### O7. **Resolver thread‑pool + time‑box enforcement**  *(Critical for inference)*

**Why:** Keeps tail latency within budgets.
**Do:**

* Implement resolver as a **work‑stealing thread pool** pinned to CPU cores with deadlines per decision.
* Hard stop at budget (preflop/postflop), return fallback action; avoid GC by reusing node buffers.
  **Exit:** Resolver P95 latency ≤ 1.5× budget on scenario suite; zero overruns.

---

## Tier 1 — **High ROI after Tier 0** (implement during Phase 2–3)

### Stage 3 Scheduler Guardrails

Stage 3 introduces a native batched traversal scheduler with richer telemetry. When configuring evaluations, expose the following knobs through the Hydra/YAML configs so alerts stay meaningful:

* `scheduler_tick_ms`, `max_queue_depth`, `min_queue_depth`, `target_batch_size` — balance queue fill vs worker utilisation.
* `cpu_target_util` — throttles prefetch when process-wide CPU exceeds the target (default `0.85`).
* `cpu_util_threshold` (new) — add under the top-level `resources` block when a job intentionally runs on fewer cores (e.g., dev-sized smokes). Set to `~0.6` for single/dual-thread smokes so they do not trigger failures.
* `cpu_util_alert_threshold` (new) — optional override under `solver.batched_best_response` when you need different thresholds per candidate/baseline. Example: a 4-thread Stage 3 candidate running on a compact abstraction can use `0.35` while the production config remains at `≥0.70`.

Always document threshold choices in the training log and benchmarking summary; production configs must keep thresholds high enough (≥0.70) to surface genuine regressions.

### O8. **C++ fastpath for actor rollout & sample writing**

**Why:** Python ↔ C++ crossing per step is costly.
**Do:**

* Implement a **C++ “SelfPlayWorker”** using OpenSpiel C++ API that:

  * Runs external sampling loops entirely in C++.
  * Batches calls to **TorchScript CPU** nets through a thin pybind11 interface (one call per batch).
  * Writes samples directly to **memmap** using POSIX `pwrite` into pre‑allocated files.
* Maintain the Python actor as a fallback; feature‑gate via config.
  **Exit:** `actor.decisions_per_sec` improves by ≥ 30% vs Tier‑0 actors at same N environments.

---

### O9. **Fused advantage→policy step**

**Why:** Regret‑matching + masking can be memory‑bound in Python.
**Do:**

* Write a small **C++/CUDA extension** (or Triton) that:

  * Accepts `advantages [B, A], legal_mask [B, A]`.
  * Computes masked regret‑matching and returns policy + exploration noise in one pass.
* Use on learner (GPU) and actor (CPU) paths.
  **Exit:** Forward+RM step is ≤ 30% of learner time; actor policy construction < 10% of wall.

---

### O10. **Learner batch accumulation & gradient fusion**

**Why:** Fit large effective batch on 24 GB VRAM without starving GPU.
**Do:**

* Accumulate gradients over K micro‑batches; keep **optimizer.step** every K.
* Use **gradient bucketing** and `torch.cuda.graphs` for the steady‑state training step if shapes are static.
  **Exit:** GPU memory < 21 GB steady; `steps/sec` +10–20% vs naive accumulation.

---

### O11. **Priority mixing for memories (lightweight)**

**Why:** Improve sample efficiency without heavy prioritized replay.
**Do:**

* Maintain **per‑street strata** by recentness (e.g., 4 buckets) and **advantage magnitude** (2 buckets). Sample by fixed ratios (e.g., 50% recent/high mag, 25% recent/low, 25% old/mix).
* Keep pure reservoir semantics *within* strata to limit bias.
  **Exit:** Loss curves improve (≥ 5% lower MSE at same steps) without instability; gate metrics unchanged or better.

---

### O12. **Process/Thread affinity & NUMA hygiene**

**Why:** Stabilizes throughput on 7950X.
**Do:**

* Pin Ray actors to disjoint CPU sets; ensure BLAS threads don’t oversubscribe.
* Use **huge pages** for memmaps if available; disable CPU frequency scaling (performance governor).
  **Exit:** Variance of `actor.decisions_per_sec` across 30‑min windows < 5%.

---

### O13. **Evaluation cost control**

**Why:** Frequent evals can steal CPU.
**Do:**

* Run **AIVAT** evals with **fixed seeds** and **bounded hands**; throttle to every 30 min when training throughput falls below target.
  **Exit:** Eval never reduces learner `steps/sec` by more than 5% on average.

---

## Tier 2 — **Advanced (do when Tier 1 is solid)**

### O14. **Full C++ resolver with incremental tree reuse**

**Why:** Big constant-factor gain and lower jitter.
**Do:**

* Implement MCCFR resolver in C++; reuse per-street buffers across decisions; warm-start from blueprint priors; expose via pybind11 with a strict deadline interface.
  **Exit:** Same A/B strength at **≤ 60%** of Tier-0 resolver CPU time.

---

### O15. **ONNX Runtime path for CPU actor inference**

**Why:** Potential 1.2–1.5× over TorchScript on some CPUs.
**Do:** Export street nets to ONNX; run ORT with OpenVINO/MKL EP; measure vs TorchScript. Keep TorchScript as default if gains < 15%.
**Exit:** Switch default only if throughput gain ≥ 15% and memory overhead < 10%.

---

### O16. **I/O compression for cold storage**

**Why:** Reduce disk footprint with minimal CPU cost.
**Do:** Background compress old reservoir chunks with **zstd** level 1–3; on sample, mmap compressed blocks into a RAM cache and decompress in a background thread.
**Exit:** Disk reduced by ≥ 40% with < 3% sampling slowdown.

---

### O17. **Static hand-feature caches**

**Why:** Avoid recomputing card encodings.
**Do:** Precompute one-hot/bucket encodings for all 52 cards and common board patterns; store in read-only shared memory.
**Exit:** Actor CPU time on feature encoding drops by ≥ 50%.

---

## Tier 3 — **Shelved / only if needed** (documented, not scheduled)

* **Custom CUDA kernels for MLPs.** The 3090 + inductor already performs well; only revisit if profiler shows GEMM isn’t the bottleneck.
* **Multi-GPU learner.** Out-of-scope for single-workstation requirement.
* **Massive action-set expansion.** Increases state/action space; rely on resolver for fine-grained sizing instead.
* **Exotic network backbones** (attention/ResNets). MLPs are sufficient; defer until blueprint converges and resolver passes gates.

---

## Instrumentation & perf tests (gates)

Add these **CI-blocking perf tests**:

| ID | Scope            | Command                                                             | Pass                                             |
| -- | ---------------- | ------------------------------------------------------------------- | ------------------------------------------------ |
| P1 | Learner step     | `python -m cli.inspect bench-learner --steps 2000`                  | `gpu.util >= 80%`, `steps/sec >= baseline*1.3`   |
| P2 | Actor throughput | `python -m cli.inspect bench-actors --actors 28 --secs 120`         | `>= 25k decisions/sec`, `illegal_action_rate==0` |
| P3 | End-to-end       | `python -m cli.inspect bench-e2e --mins 30`                         | Staleness `<120s`, learner idle `<10%`           |
| P4 | Resolver latency | `python -m cli.inspect bench-resolver --suite fixed`                | P95 ≤ 1.5× budget, 0 overruns                    |
| P5 | Pause/resume     | `python -m cli.main pause && sleep 10 && python -m cli.main resume` | No data corruption; restart `<60s`               |

> **Note:** Baselines are measured on first working version of each module and stored in `logs/perf_baselines.yaml`.

---

## Coding patterns (do exactly this)

* **No Python loops over actions** in hot paths. Use vectorized tensor ops or fused kernels.
* **No Python objects in memories.** Fixed-dtype arrays only.
* **Freeze tensor shapes** on learner paths (`[B, F]`, `[B, A]`) to maximize compiler wins.
* **Use `non_blocking=True`** on all H2D copies with pinned host memory.
* **Set random seeds** (global + per worker) and log them for reproducibility.
* **Avoid `.cpu().numpy()`** in training; use device-side reductions and log scalars only.

---

## Concrete task board (ready to paste into an issue tracker)

> **Owner for all tasks: coding agent** (no questions asked; use file paths indicated).

### Tier 0

* [ ] **O1:** Release builds & TF32
  *Files:* `build/openspiel_build.sh`, `src/learner/train_loop.py`
  *DoD:* P1 passes with ≥1.2× speedup vs debug/TF32-off.

* [ ] **O2:** AMP + `torch.compile`
  *Files:* `src/nets/advantage_net.py`, `src/learner/train_loop.py`
  *DoD:* Learner `steps/sec` +30%, VRAM < 21 GB.

* [ ] **O3:** Actor batching & CPU inference
  *Files:* `src/actors/selfplay_worker.py`, `src/actors/rollout_policy.py`
  *DoD:* P2 passes (≥25k dps), zero illegal actions.

* [ ] **O4:** Disk-backed reservoirs (zero-copy)
  *Files:* `src/memory/reservoir.py`, `src/memory/schema.py`
  *DoD:* No GC spikes; learner data wait < 5%.

* [ ] **O5:** Async logging + async checkpoints
  *Files:* `src/utils/logging.py`, `src/learner/train_loop.py`
  *DoD:* Checkpoint < 10 s, no training stall; logs buffered.

* [ ] **O6:** Control plane (pause/resume)
  *Files:* `src/utils/control_plane.py`, `src/cli/main.py`
  *DoD:* P5 passes.

* [ ] **O7:** Resolver thread-pool + deadlines
  *Files:* `src/resolver/continual_resolver.py`
  *DoD:* P4 passes on scenario suite.

### Tier 1

* [ ] **O8:** C++ SelfPlayWorker & pybind bridge
  *Files:* `cpp/selfplay_worker.{cc,h}`, `src/actors/selfplay_worker_cpp.py`
  *DoD:* Throughput +30% vs Python actor.

* [ ] **O9:** Fused regret-matching kernel
  *Files:* `cpp/kernels/rm.{cu,cc}`, `src/actors/rollout_policy.py`, `src/learner/losses.py`
  *DoD:* Actor policy step <10% time; learner forward+RM ≤30% time.

* [ ] **O10:** Grad accumulation + CUDA graphs
  *Files:* `src/learner/train_loop.py`
  *DoD:* Steps/sec +10–20% at same effective batch.

* [ ] **O11:** Priority mixing strata
  *Files:* `src/memory/reservoir.py`
  *DoD:* Train MSE −5% @ same steps; stability unchanged.

* [ ] **O12:** Affinity & NUMA hygiene
  *Files:* `scripts/affinity.py`, Ray options in `configs/blueprint.default.yaml`
  *DoD:* Actor throughput variance <5%.

* [ ] **O13:** Eval throttling
  *Files:* `src/evals/ladders.py`
  *DoD:* Eval overhead ≤5% on learner.

### Tier 2

* [ ] **O14:** C++ resolver (incremental tree reuse)
  *Files:* `cpp/resolver/*`, `src/resolver/continual_resolver_cpp.py`
  *DoD:* Same strength; 40% CPU time reduction.

* [ ] **O15:** ONNX Runtime path (optional)
  *Files:* `export/export_onnx.py`, `src/actors/rollout_policy.py`
  *DoD:* ≥15% actor throughput gain; otherwise keep TorchScript.

* [ ] **O16:** zstd reservoir compaction (background)
  *Files:* `src/memory/reservoir_compact.py`
  *DoD:* Disk −40%; sampling slowdown <3%.

* [ ] **O17:** Static hand-feature caches
  *Files:* `src/features/encoder.py`
  *DoD:* Feature encoding CPU time −50%.

---

## Config knobs (defaults to set now)

`configs/blueprint.default.yaml` (add/confirm):

```yaml
learner:
  amp: true
  compile: true
  optimizer: "adamw"
  fused_optimizer: true
  allow_tf32: true
actors:
  batch_inference: true
  envs_per_actor: 64
  batch_min: 512
  batch_timeout_ms: 2
  cpu_inference: "torchscript"  # or "onnxrt"
memory:
  memmap_chunk: 65536
  pinned_host: true
logging:
  async: true
  flush_every_s: 1
checkpointing:
  async: true
resolver:
  threads: 16
  deadline_ms:
    preflop: 250
    postflop: 600
```

---

## What’s **not** worth it now (explicit deferrals)

* Custom CUDA GEMMs or attention models for the blueprint.
* Multi-GPU sharding or DDP.
* Full prioritized replay with per-sample IS weights (complexity > benefit at this stage).
* Heavy action-set expansion (use resolver for fine granularity instead).
* Training actors on GPU (contention with learner; CPU batching suffices).

---

## Failure handling & fallbacks

* **If GPU falls < 70% util** → increase learner micro-batch or reduce eval cadence; verify pinned memory & non-blocking copies.
* **If actors starve learner** → lower envs/actor, increase batch_min to 1024, or enable C++ SelfPlayWorker (O8).
* **If resolver misses deadlines** → lower iterations, reduce threads (oversubscription causes stalls), or temporarily disable contextual size insertion.

---

## Quick self-check list (run before long training)

* [ ] P1–P5 all green.
* [ ] `actor.decisions_per_sec >= 25k` sustained for 30 min.
* [ ] `gpu.util >= 80%` with stable temps; no OOMs or NaNs.
* [ ] Pause/resume works; last checkpoint reloads and continues.
* [ ] Logs readable and machine-parseable by `cli/inspect.py`.

---

**End of guide.** Implement Tier 0 in order, verify gates, then proceed.
