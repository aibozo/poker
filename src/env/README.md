# Environment Subsystem Specification

## Goals
- Provide a deterministic, ACPC-compatible 6-max No-Limit Hold'em engine with complete betting flow.
- Expose immutable state transitions suitable for parallel simulation and counterfactual traversal.
- Surface observation builders that map core engine state into tensor features used by learners and microsolvers.

## Architecture Overview
- `src/env/core/engine.py`: Functional core (table state, player state, action application, pot settlement).
- `src/env/core/constants.py`: Blinds, antes, betting limits, action enums, error types.
- `src/env/core/deck.py`: Deterministic RNG-backed deck shuffler with seed control.
- `src/env/observers/`: Observation builders grouped by feature schema (`public`, `private`, `belief`).
- `tests/env/`: Unit and property tests validating transitions, accounting, and determinism.

### State Model
- `PlayerState`: stack, bet, contribution, cards, status (active/folded/all-in), seat index.
- `Street`: enum (`PREFLOP`, `FLOP`, `TURN`, `RIVER`, `SHOWDOWN`).
- `TableState` fields:
  - `button_index`, `acting_index`, `street`, `board`, `pot`, `side_pots`.
  - `current_bet`, `min_raise_to`, `last_aggressor`, `last_raise_size`, `deck`.
- State transitions return a new `TableState` object (no in-place mutation) to simplify rewind and counterfactual traversals.

### Action Semantics
- Actions enumerated as `Fold`, `Check`, `Call(amount)`, `BetTo(amount)`, `RaiseTo(amount)`, `AllIn`.
- `auto_settle_showdown` evaluates remaining hands and routes to `settle_showdown`, ensuring pot distribution is derived from board + hole cards.
- Validation pipeline per action:
  1. Seat status check (player must be active and not all-in).
  2. Street legality (e.g., `Check` only when `current_bet == player.bet`).
  3. Bet sizing guardrail (`RaiseTo` must be ≥ `min_raise_to` and ≤ stack).
  4. Pot limit (only relevant if variant toggled later).
- `apply_action` returns the next immutable `TableState`; provide `payout_callback` to receive `PayoutSummary` data when a hand resolves.

### Determinism Strategy
- Deck shuffle seeded via `rng_seed`; ability to enable/disable deterministic mode per config.
- All randomness (shuffling, tie-breaking) routed through `rng: random.Random` stored in `TableState` metadata.
- Tests compare multiple runs with identical seeds to ensure identical states across iterations.

## Testing Plan
- **Unit Tests** (`tests/unit/env`):
  - Hand evaluation correctness against canonical hands (royal flush, quads, etc.).
  - Action validation edge cases (short stacks, side pots, multiway all-in).
- **Property Tests** (`tests/property/env`):
  - Deck determinism: same seed yields identical deals; different seeds produce disjoint sequences with high probability.
  - Pot conservation: sum(stack deltas) + pot == initial bankroll.
  - No illegal actions generated during randomized legal action traversal.
- **Integration Tests** (`tests/integration/env`):
  - Play out ACPC transcripts and assert final pot and player stacks match.

## Implementation Milestones
1. **MVP Engine**: Post blinds, deal cards, handle basic betting until fold/call resolution (no side pots).
2. **Side Pots & All-in Handling**: Introduce `side_pots` and contribution tracking for multiway all-ins.
3. **Showdown & Hand Evaluation**: Integrate evaluator, support split pots, mucking.
4. **Observation Builders**: Encode public and private state tensors aligning with training requirements.
5. **Performance Pass**: Profile hotspots, consider PyBind11 for evaluator once correctness verified.

Each milestone requires updated tests and documentation before progression per P1 gate criteria.

## Observation Schema

### Public Tensor (`build_public_observation`)
- Street encoded as 5-way one-hot (`street_*`).
- 52-D board multi-hot (`board_<card>`) plus scalar counts of pot, current bet, min-raise target, and last raise size (all normalised by the big blind) and number of exposed community cards.
- Absolute seat indicators for last aggressor and current actor (`last_aggressor_*`, `acting_index_*`).
- Per-seat feature blocks (`seat{n}_*`) covering stack/bet/contribution (big-blind normalised), button flag, and status one-hots. Empty seats are flagged via `status_out`.

### Private Tensor (`build_private_observation`)
- Inherits the public core scalars/board street encodings.
- Relative one-hots for acting player and last aggressor (`acting_rel_*`, `last_aggressor_rel_*`).
- Hero absolute seat indicator (`hero_abs_seat_*`).
- Rotated per-seat feature blocks (`rel_seat{n}_*`) with the hero at index 0 and clockwise ordering thereafter.
- Hero hole cards encoded as a 52-D multi-hot (`hero_hole_<card>`).

Both tensors are 1-D NumPy arrays validated against `ObservationSpec` definitions and used across environment adapters and learners.
