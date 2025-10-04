# Stage 2: Batched Best-Response Design

## Objectives
- Prevent native MCCFR exploitability calls from re-enumerating full best-response trees, eliminating the `std::bad_alloc` failures seen on universal poker smoke runs.
- Keep peak memory under 48 GB while supporting 6-max bucketed abstractions.
- Maintain deterministic iteration order so cached responses are reproducible across runs/seeds.

## Proposed Architecture
1. **Infoset Cache** (`native/mccfr/cache/`)
   - LMDB-backed store keyed by `(abstraction_id, street, bet_size_profile, player)`.
   - Stores action-values and policy slices needed by the best-response algorithm.
   - Includes checksum + schema version for compatibility checks.
2. **Batched Traversal API**
   - Extend native library with `ComputeBestResponseBatch(Game, Policy, CacheHandle)` returning exploitability over a batch of root states.
   - Splits the tree by public state buckets so each batch fits into memory.
3. **Python Orchestration**
   - `NativeMCCFRAdapter` will request batches sequentially; if cache miss occurs, native layer populates and writes to LMDB.
   - Adds monitoring hooks emitting `best_response_batch_ms`, `cache_hits`, `cache_size_mb` to the logging stream.

## Milestones
1. **Prototype Cache Format** (ETA: 2 engineer-days)
   - Implement LMDB schema, CRUD operations, and eviction policy documentation.
2. **Native Batch Implementation** (ETA: 4 engineer-days)
   - C++ traversal that reuses cached infosets; unit tests on Leduc/3-player universal abstractions.
3. **Integration & Telemetry** (ETA: 2 engineer-days)
   - Python adapter updates, metrics exposure, regression suite comparing cached vs non-cached runs.

## Open Questions
- How to canonicalise abstraction IDs across Hydra configs?
- Do we need per-iteration cache invalidation when parameters (e.g., bet sizing) change mid-run?
- Should cache writes be synchronous or lazy-flushed at progress intervals?

## Next Steps
- Finalise cache key schema and write skeleton LMDB helper (`native/mccfr/cache.hpp`).
- Add backlog tracking for cache implementation and telemetry wiring (`docs/backlog.md`).
  - 2025-09-30T19:34:00Z — LMDB helper encodes CRC-protected payloads with legacy fallback to keep pre-Stage 2 caches readable; native traversal still pending.
- Stand up batched traversal skeleton (`native/mccfr/batched_traversal.cc`) so integration points can be fleshed out without blocking on full native implementation.
- Extend native cache tests to cover checksum/version drift; LMDB map-size rollover still under investigation (see `docs/mccfr_optimization_tasks.md`).
- Native helper (`mccfr_lmdb_map_size_helper`) enables map-size regression without destabilising ctest; expand once Stage 2 traversal consumes cached payloads.
- Cache chunk payloads currently encode newline-delimited `info_state|action|serialized_values` (using comma-separated doubles) so C++ readers can hydrate per-infoset metrics.
- Provide an `InfosetSerializer` shim for stage-two experimentation; replace placeholder CSV encoding once the C++ microsolver consumes real policy tensors.
- Expose pybind11 bridge (`ComputeBatchedBestResponse`) accepting OpenSpiel `Game` handles plus cached payloads so Python can stream batches without manual serialization glue.
- Benchmark prototype on scaled-down universal poker to measure memory savings before full 6-max deployment.
