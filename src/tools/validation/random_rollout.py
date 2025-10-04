"""Randomized rollout harness for engine invariants."""

from __future__ import annotations

import argparse
import random
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

from env.core.constants import ActionType, PlayerStatus, Street
from env.core.engine import PlayerAction, TableConfig, TableState, apply_action, initialize_table


@dataclass
class RolloutStats:
    """Aggregate statistics emitted by randomized rollouts."""

    hands: int
    max_deviation: float
    showdowns: int
    folds: int

    def combine(self, other: RolloutStats) -> RolloutStats:
        return RolloutStats(
            hands=self.hands + other.hands,
            max_deviation=max(self.max_deviation, other.max_deviation),
            showdowns=self.showdowns + other.showdowns,
            folds=self.folds + other.folds,
        )


def _legal_random_action(state: TableState, rng: random.Random) -> PlayerAction:
    seat = state.acting_index
    player = state.players[seat]

    if player.status != PlayerStatus.ACTIVE:
        raise RuntimeError("Inactive player asked to act")

    actions: list[PlayerAction] = []
    current_bet = state.current_bet
    call_amount = current_bet - player.bet

    if call_amount > 0:
        actions.append(PlayerAction(seat=seat, action_type=ActionType.FOLD))

    if call_amount <= 0:
        actions.append(PlayerAction(seat=seat, action_type=ActionType.CHECK))
        max_target = player.bet + player.stack
        min_target = max(state.config.big_blind, state.min_raise_to)
        if player.stack > 0 and max_target > min_target:
            target = rng.randint(min_target, max_target - 1)
            actions.append(PlayerAction(seat=seat, action_type=ActionType.BET, amount=target))
        if player.stack > 0:
            actions.append(PlayerAction(seat=seat, action_type=ActionType.ALL_IN))
    else:
        if player.stack > 0:
            actions.append(PlayerAction(seat=seat, action_type=ActionType.CALL))
        max_target = player.bet + player.stack
        min_target = max(state.min_raise_to, current_bet + state.last_raise_size)
        if player.stack > call_amount and max_target > min_target:
            target = rng.randint(min_target, max_target - 1)
            actions.append(PlayerAction(seat=seat, action_type=ActionType.RAISE, amount=target))
        if player.stack > call_amount:
            actions.append(PlayerAction(seat=seat, action_type=ActionType.ALL_IN))

    if not actions:
        actions.append(
            PlayerAction(
                seat=seat, action_type=ActionType.CALL if call_amount > 0 else ActionType.CHECK
            )
        )

    return rng.choice(actions)


def _run_chunk(
    *,
    hands: int,
    seed: int,
    num_players: int,
    starting_stack: int,
    start_hand_index: int,
) -> RolloutStats:
    rng = random.Random(seed)
    cfg = TableConfig(deterministic_shuffle=False)

    max_deviation = 0.0
    showdowns = 0
    folds = 0

    for offset in range(hands):
        hand_index = start_hand_index + offset
        button = (hand_index + num_players - 1) % num_players
        state = initialize_table(
            [starting_stack] * num_players,
            button_index=button,
            config=cfg,
            seed=rng.randrange(2**32),
        )
        total_bankroll = sum(player.stack for player in state.players) + state.pot

        while state.street != Street.SHOWDOWN:
            action = _legal_random_action(state, rng)
            state = apply_action(state, action)

        final_total = sum(player.stack for player in state.players)
        deviation = abs(final_total - total_bankroll)
        max_deviation = max(max_deviation, deviation)

        if deviation > 1e-6:
            raise AssertionError(f"bankroll deviation {deviation} detected")
        if any(player.contribution != 0 for player in state.players):
            raise AssertionError("player contribution not cleared at terminal state")
        if state.pot != 0:
            raise AssertionError("pot not cleared at showdown")

        active_players = sum(player.status != PlayerStatus.FOLDED for player in state.players)
        if active_players > 1:
            showdowns += 1
        else:
            folds += 1

    return RolloutStats(hands=hands, max_deviation=max_deviation, showdowns=showdowns, folds=folds)


def _split_work(hands: int, workers: int) -> list[int]:
    workers = max(1, min(workers, hands))
    base = hands // workers
    remainder = hands % workers
    chunks: list[int] = []
    for idx in range(workers):
        size = base + (1 if idx < remainder else 0)
        if size:
            chunks.append(size)
    return chunks


def run_rollouts(
    *,
    hands: int,
    seed: int,
    num_players: int,
    starting_stack: int,
    workers: int = 1,
) -> RolloutStats:
    if hands <= 0:
        return RolloutStats(hands=0, max_deviation=0.0, showdowns=0, folds=0)

    workers = max(1, workers)
    if workers == 1:
        return _run_chunk(
            hands=hands,
            seed=seed,
            num_players=num_players,
            starting_stack=starting_stack,
            start_hand_index=0,
        )

    chunk_sizes = _split_work(hands, workers)
    rng = random.Random(seed)
    seeds = [rng.randrange(2**32) for _ in chunk_sizes]

    stats = RolloutStats(hands=0, max_deviation=0.0, showdowns=0, folds=0)

    with ProcessPoolExecutor(max_workers=len(chunk_sizes)) as executor:
        futures = [
            executor.submit(
                _run_chunk,
                hands=size,
                seed=chunk_seed,
                num_players=num_players,
                starting_stack=starting_stack,
                start_hand_index=sum(chunk_sizes[:idx]),
            )
            for idx, (size, chunk_seed) in enumerate(zip(chunk_sizes, seeds))
        ]
        for future in futures:
            stats = stats.combine(future.result())

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run randomized engine rollouts and assert invariants."
    )
    parser.add_argument(
        "--hands", type=int, default=10000, help="Number of hands to simulate (default: 10k)"
    )
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for reproducibility")
    parser.add_argument("--players", type=int, default=6, help="Number of players (default: 6)")
    parser.add_argument("--stack", type=int, default=200, help="Starting stack per player")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel worker processes (default: 1)",
    )
    args = parser.parse_args()

    stats = run_rollouts(
        hands=args.hands,
        seed=args.seed,
        num_players=args.players,
        starting_stack=args.stack,
        workers=args.workers,
    )

    print(
        f"Simulated {stats.hands} hands | showdowns={stats.showdowns} | folds={stats.folds} | "
        f"max_bankroll_deviation={stats.max_deviation:.3g}"
    )


if __name__ == "__main__":  # pragma: no cover
    main()
