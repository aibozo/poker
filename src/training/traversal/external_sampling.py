"""External-sampling CFR traverser for Hold'em engine states."""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, replace
from typing import List, Sequence, Tuple

from env.core.constants import PlayerStatus
from env.core.engine import (
    ActionType,
    PlayerAction,
    TableConfig,
    TableState,
    apply_action,
    auto_settle_showdown,
)
from env.observers import build_private_observation, build_public_observation
from infra.runtime.action_encoding import ADVANTAGE_VECTOR_DIM, encode_action_metadata


@dataclass(frozen=True)
class TraversalResult:
    transitions: List[dict]
    payout_summary: Tuple[int, ...]
    terminal_state: TableState


class ExternalSamplingTraverser:
    """Generates CFR-style regret samples via external sampling traversals."""

    def __init__(
        self,
        *,
        table_config: TableConfig,
        initial_stacks: Sequence[int],
        rng: random.Random | None = None,
        max_depth: int = 2,
    ) -> None:
        self._table_config = table_config
        self._initial_stacks = tuple(initial_stacks)
        self._rng = rng or random.Random()
        self._transitions: list[dict] = []
        self._num_players = len(initial_stacks)
        self._max_depth = max(1, max_depth)

    def generate(self, state: TableState) -> TraversalResult:
        self._transitions.clear()
        payouts_total = [0 for _ in range(self._num_players)]
        terminal_state = None

        for target_player in range(self._num_players):
            payoffs, terminal_state, payouts = self._traverse(
                copy.deepcopy(state),
                target_player=target_player,
                depth=self._max_depth,
                reach_probs=tuple(1.0 for _ in range(self._num_players)),
                sampling_prob=1.0,
            )
            payouts_total = [a + b for a, b in zip(payouts_total, payouts)]

        normalized_payouts = tuple(int(value / self._num_players) for value in payouts_total)
        terminal_state = terminal_state or state

        return TraversalResult(
            transitions=list(self._transitions),
            payout_summary=normalized_payouts,
            terminal_state=terminal_state,
        )

    # Internal helpers -----------------------------------------------------

    def _traverse(
        self,
        state: TableState,
        *,
        target_player: int,
        depth: int,
        reach_probs: Tuple[float, ...],
        sampling_prob: float,
    ) -> Tuple[Tuple[float, ...], TableState, Tuple[int, ...]]:
        terminal = self._terminal_payoffs(state)
        if terminal is not None:
            values, terminal_state, payouts = terminal
            return values, terminal_state, payouts

        if depth <= 0:
            return self._rollout_values(state)

        player = state.acting_index
        legal_actions = self._candidate_actions(state)
        strategy = self._uniform_strategy(len(legal_actions))

        if player == target_player:
            action_values: list[Tuple[float, ...]] = []
            terminal_states: list[TableState] = []
            payout_summaries: list[Tuple[int, ...]] = []
            encoded_actions = [
                encode_action_metadata(action, state.config.big_blind) for action in legal_actions
            ]

            for idx, action in enumerate(legal_actions):
                next_state = copy.deepcopy(state)
                child_state = self._apply_action(next_state, action)
                values, terminal_state, payouts = self._traverse(
                    child_state,
                    target_player=target_player,
                    depth=depth - 1,
                    reach_probs=self._update_reach(reach_probs, player, strategy, idx),
                    sampling_prob=sampling_prob * strategy[idx],
                )
                action_values.append(values)
                terminal_states.append(terminal_state)
                payout_summaries.append(payouts)

            player_values = [vals[target_player] for vals in action_values]
            node_value = sum(prob * val for prob, val in zip(strategy, player_values))
            regrets = [val - node_value for val in player_values]

            advantage_vector = [0.0] * ADVANTAGE_VECTOR_DIM
            indicator_mask = [0.0] * ADVANTAGE_VECTOR_DIM
            policy_vector = [0.0] * ADVANTAGE_VECTOR_DIM

            for idx, meta in enumerate(encoded_actions):
                index = int(meta.get("index", -1))
                if 0 <= index < ADVANTAGE_VECTOR_DIM:
                    advantage_vector[index] = regrets[idx]
                    indicator_mask[index] = 1.0
                    policy_vector[index] = strategy[idx]
                    meta["expected_value"] = player_values[idx]
                    meta["policy_prob"] = strategy[idx]

            public_obs = build_public_observation(state).values.tolist()
            private_obs = build_private_observation(state, player).values.tolist()
            player_reach = reach_probs[target_player]
            opponent_reach = 1.0
            for seat, prob in enumerate(reach_probs):
                if seat == target_player:
                    continue
                opponent_reach *= prob

            transition = {
                "street": state.street.name,
                "seat": player,
                "public_observation": public_obs,
                "private_observation": private_obs,
                "observation": public_obs,
                "legal_actions": [dict(meta) for meta in encoded_actions],
                "action_index": None,
                "taken_action": {},
                "legal_action_mask": indicator_mask,
                "policy_probabilities": policy_vector,
                "advantage_vector": advantage_vector,
                "value_target": node_value,
                "player_reach_prob": player_reach,
                "opponent_reach_prob": opponent_reach,
                "sampling_probability": sampling_prob,
                "big_blind": state.config.big_blind,
            }
            chosen_idx = self._sample_action(strategy)
            if encoded_actions:
                transition["action_index"] = encoded_actions[chosen_idx].get("index")
                transition["taken_action"] = dict(encoded_actions[chosen_idx])
            self._transitions.append(transition)

            return (
                action_values[chosen_idx],
                terminal_states[chosen_idx],
                payout_summaries[chosen_idx],
            )

        chosen_idx = self._sample_action(strategy)
        chosen_action = legal_actions[chosen_idx]
        next_state = copy.deepcopy(state)
        child_state = self._apply_action(next_state, chosen_action)
        return self._traverse(
            child_state,
            target_player=target_player,
            depth=depth - 1,
            reach_probs=self._update_reach(reach_probs, player, strategy, chosen_idx),
            sampling_prob=sampling_prob * strategy[chosen_idx],
        )

    def _terminal_payoffs(
        self, state: TableState
    ) -> Tuple[Tuple[float, ...], TableState, Tuple[int, ...]] | None:
        active_players = [
            player for player in state.players if player.status == PlayerStatus.ACTIVE
        ]
        if state.street.name == "SHOWDOWN":
            settled_state, summary = auto_settle_showdown(state)
            normalized = tuple(
                float(payout) / max(self._table_config.big_blind, 1) for payout in summary.payouts
            )
            return normalized, settled_state, summary.payouts
        if len(active_players) <= 1:
            payouts = [0 for _ in state.players]
            if active_players:
                winner = active_players[0].seat
                payouts[winner] = state.pot
            normalized = tuple(
                float(payout) / max(self._table_config.big_blind, 1) for payout in payouts
            )
            updated_players = []
            for idx, player in enumerate(state.players):
                updated_players.append(replace(player, stack=player.stack + payouts[idx]))
            settled_state = replace(state, players=tuple(updated_players), pot=0)
            return normalized, settled_state, tuple(payouts)
        return None

    def _apply_action(self, state: TableState, action: PlayerAction) -> TableState:
        next_state = apply_action(state, action)
        return next_state

    def _rollout_values(
        self, state: TableState
    ) -> Tuple[Tuple[float, ...], TableState, Tuple[int, ...]]:
        rollout_state = copy.deepcopy(state)
        payout_summary = None

        def capture(summary):
            nonlocal payout_summary
            payout_summary = summary

        depth_guard = 0
        while payout_summary is None and depth_guard < 200:
            candidates = self._candidate_actions(rollout_state)
            if not candidates:
                break
            action = self._rng.choice(candidates)
            rollout_state = apply_action(rollout_state, action, payout_callback=capture)
            terminal = self._terminal_payoffs(rollout_state)
            if terminal is not None:
                return terminal
            depth_guard += 1

        terminal = self._terminal_payoffs(rollout_state)
        if terminal is not None:
            return terminal
        # Fallback to zero values if rollout fails to terminate.
        zero_values = tuple(0.0 for _ in range(self._num_players))
        return zero_values, rollout_state, tuple(0 for _ in range(self._num_players))

    def _uniform_strategy(self, count: int) -> List[float]:
        if count <= 0:
            return []
        prob = 1.0 / count
        return [prob for _ in range(count)]

    def _sample_action(self, strategy: Sequence[float]) -> int:
        if not strategy:
            return 0
        total = sum(strategy)
        if total <= 0:
            return 0
        normalized = [prob / total for prob in strategy]
        return self._rng.choices(range(len(normalized)), weights=normalized, k=1)[0]

    def _update_reach(
        self,
        reach_probs: Tuple[float, ...],
        acting_player: int,
        strategy: Sequence[float],
        action_index: int,
    ) -> Tuple[float, ...]:
        updated = list(reach_probs)
        if 0 <= action_index < len(strategy):
            updated[acting_player] *= strategy[action_index]
        return tuple(updated)

    def _candidate_actions(self, state: TableState) -> List[PlayerAction]:
        seat = state.acting_index
        player = state.players[seat]
        actions: list[PlayerAction] = []
        call_amount = max(0, state.current_bet - player.bet)
        actions.append(PlayerAction(seat=seat, action_type=ActionType.FOLD))
        if call_amount == 0:
            actions.append(PlayerAction(seat=seat, action_type=ActionType.CHECK))
        if call_amount > 0 and player.stack > 0:
            actions.append(PlayerAction(seat=seat, action_type=ActionType.CALL))
        bb = max(1, state.config.big_blind)
        if player.stack > 0:
            if state.current_bet == 0:
                for mult in (2, 3, 4):
                    target = max(state.min_raise_to, bb * mult)
                    total = min(player.bet + player.stack, target)
                    if total > player.bet:
                        actions.append(
                            PlayerAction(seat=seat, action_type=ActionType.BET, amount=total)
                        )
            else:
                min_raise = max(state.min_raise_to, state.current_bet + state.last_raise_size)
                for mult in (0, 1, 2):
                    target = min(player.bet + player.stack, min_raise + bb * mult)
                    if target >= min_raise and target > state.current_bet:
                        actions.append(
                            PlayerAction(seat=seat, action_type=ActionType.RAISE, amount=target)
                        )
            actions.append(PlayerAction(seat=seat, action_type=ActionType.ALL_IN))
        return actions


__all__ = ["ExternalSamplingTraverser", "TraversalResult"]
