from __future__ import annotations

from env.core.evaluator import evaluate_best_five, evaluate_player


def test_evaluate_best_five_detects_straight_flush() -> None:
    cards = ["Ah", "Kh", "Qh", "Jh", "Th", "2c", "3d"]
    rank = evaluate_best_five(cards)
    assert rank.label() == "straight_flush"
    assert rank.kickers == (12,)


def test_evaluate_player_detects_full_house() -> None:
    hole = ("As", "Ad")
    board = ("Ac", "Kc", "Ks", "2d", "3h")
    rank = evaluate_player(hole, board)
    assert rank.label() == "full_house"
    assert rank.kickers[0] == 12  # trips aces
    assert rank.kickers[1] == 11  # pair of kings


def test_evaluate_player_handles_kicker_comparison() -> None:
    board = ("9c", "9d", "4s", "2h", "7c")
    rank_a = evaluate_player(("Ah", "Kd"), board)
    rank_b = evaluate_player(("Qh", "Jd"), board)
    assert rank_a > rank_b
