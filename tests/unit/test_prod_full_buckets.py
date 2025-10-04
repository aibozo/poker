"""Unit tests for prod_full street bucket heuristics."""

from __future__ import annotations

from env.abstractions.prod_full import flop_bucket_id, river_bucket_id, turn_bucket_id


def test_flop_bucket_range_prod_full() -> None:
    board = ["Ah", "Kd", "Qd"]
    hole = ["Ad", "Kc"]
    bucket = flop_bucket_id(board, hole)
    assert 0 <= bucket < 128


def test_flop_draw_changes_bucket_prod_full() -> None:
    board_draw = ["Ah", "9h", "4h"]
    board_plain = ["Ah", "9d", "4c"]
    hole = ["2h", "Jd"]
    assert flop_bucket_id(board_draw, hole) != flop_bucket_id(board_plain, hole)


def test_turn_bucket_range_prod_full() -> None:
    board = ["Ah", "Kd", "Qd", "Jh"]
    hole = ["2c", "2d"]
    bucket = turn_bucket_id(board, hole)
    assert 0 <= bucket < 160


def test_turn_bucket_strength_order_prod_full() -> None:
    board = ["Ah", "Kd", "Qd", "Jh"]
    weak_hole = ["9c", "8c"]
    strong_hole = ["Ad", "Ac"]
    assert turn_bucket_id(board, strong_hole) >= turn_bucket_id(board, weak_hole)


def test_river_bucket_range_prod_full() -> None:
    board = ["Ah", "Kd", "Qd", "Jh", "Ts"]
    hole = ["Ac", "Ad"]
    bucket = river_bucket_id(board, hole)
    assert 0 <= bucket < 200


def test_river_bucket_strength_order_prod_full() -> None:
    board = ["Ah", "9d", "5c", "2s", "7h"]
    straight_hole = ["8c", "6c"]
    pair_hole = ["Ad", "Kc"]
    assert river_bucket_id(board, straight_hole) > river_bucket_id(board, pair_hole)
