"""Unit tests for dev_small street bucket assignment."""

from __future__ import annotations

from env.abstractions.dev_small import flop_bucket_id, river_bucket_id, turn_bucket_id


def test_flop_bucket_in_range() -> None:
    board = ["Ah", "Kd", "Qd"]
    hole = ["Ad", "Kc"]
    bucket = flop_bucket_id(board, hole)
    assert 0 <= bucket < 24


def test_flop_flush_draw_bucket_differs() -> None:
    board = ["Ah", "Kh", "2h"]
    hole = ["Qh", "Jd"]
    bucket_draw = flop_bucket_id(board, hole)
    board_no_draw = ["Ah", "Kd", "2c"]
    bucket_no_draw = flop_bucket_id(board_no_draw, hole)
    assert bucket_draw != bucket_no_draw


def test_turn_bucket_stronger_hand_higher_bucket() -> None:
    board = ["Ah", "Kd", "Qd", "Jh"]
    hole_weak = ["9c", "8c"]
    hole_strong = ["Ad", "Ac"]
    weak_bucket = turn_bucket_id(board, hole_weak)
    strong_bucket = turn_bucket_id(board, hole_strong)
    assert strong_bucket >= weak_bucket


def test_river_bucket_respects_final_hand() -> None:
    board = ["Ah", "9d", "5c", "2s", "7h"]
    hole_straight = ["8c", "6c"]
    hole_pair = ["Ad", "Kc"]
    straight_bucket = river_bucket_id(board, hole_straight)
    pair_bucket = river_bucket_id(board, hole_pair)
    assert straight_bucket > pair_bucket


def test_turn_bucket_range() -> None:
    board = ["Ah", "Kd", "Qd", "Jh"]
    hole = ["2c", "2d"]
    bucket = turn_bucket_id(board, hole)
    assert 0 <= bucket < 20


def test_river_bucket_range() -> None:
    board = ["Ah", "Kd", "Qd", "Jh", "Ts"]
    hole = ["Ac", "Ad"]
    bucket = river_bucket_id(board, hole)
    assert 0 <= bucket < 15
