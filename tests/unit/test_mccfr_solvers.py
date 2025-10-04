from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest
from omegaconf import DictConfig, OmegaConf

from evaluation.exploitability.batched_best_response import BatchedBestResponseEvaluator
from evaluation.exploitability.cfr import CFRSolver
from evaluation.exploitability.runner import run as run_exploit
from evaluation.exploitability.solvers import build_solver
from evaluation.native.cache import CacheKey, MCCFRCache
from evaluation.native.mccfr import BatchedBestResponseOptions
from tools.logging import LogWriter

pytest.importorskip("pyspiel")
lmdb = pytest.importorskip("lmdb")
poker_mccfr_native = pytest.importorskip("poker_mccfr_native")


def test_external_sampling_mccfr_solver_converges_on_kuhn() -> None:
    cfg = OmegaConf.create(
        {
            "exploitability": {
                "abstraction": "toy_heads_up",
                "max_iterations": 400,
                "solver": {
                    "name": "external_sampling_mccfr",
                    "game": "kuhn_poker",
                    "seed": 123,
                    "average_type": "simple",
                },
            }
        }
    )
    solver = build_solver(cfg)
    baseline = solver.exploitability()
    solver.run(400)
    converged = solver.exploitability()
    assert converged < baseline
    assert converged < 0.2


def test_outcome_sampling_mccfr_solver_converges_on_kuhn() -> None:
    cfg = OmegaConf.create(
        {
            "exploitability": {
                "abstraction": "toy_heads_up",
                "max_iterations": 4000,
                "solver": {
                    "name": "outcome_sampling_mccfr",
                    "game": "kuhn_poker",
                    "seed": 7,
                    "exploration": 0.5,
                },
            }
        }
    )
    solver = build_solver(cfg)
    baseline = solver.exploitability()
    solver.run(4000)
    converged = solver.exploitability()
    assert converged < baseline
    assert converged < 0.25


def test_native_external_sampling_mccfr_solver_converges_on_kuhn() -> None:
    cfg = OmegaConf.create(
        {
            "exploitability": {
                "abstraction": "toy_heads_up",
                "max_iterations": 400,
                "solver": {
                    "name": "mccfr",
                    "backend": "native",
                    "sampling": "external",
                    "game": "kuhn_poker",
                    "seed": 321,
                    "average_type": "simple",
                },
            }
        }
    )
    solver = build_solver(cfg)
    baseline = solver.exploitability()
    solver.run(400)
    converged = solver.exploitability()
    assert converged < baseline
    assert converged < 0.2


def test_native_solver_falls_back_to_python_for_leduc(tmp_path: Path) -> None:
    cfg = OmegaConf.create(
        {
            "exploitability": {
                "abstraction": "leduc_native",
                "max_iterations": 50,
                "solver": {
                    "name": "mccfr",
                    "backend": "native",
                    "sampling": "external",
                    "game": "leduc_poker",
                    "seed": 77,
                    "cache": {
                        "enabled": True,
                        "path": str(tmp_path / "cache"),
                    },
                },
            }
        }
    )
    solver = build_solver(cfg)
    solver.run(50)
    value = solver.exploitability()
    value_cached = solver.exploitability()
    assert not math.isinf(value)
    assert value > 0
    assert pytest.approx(value) == value_cached
    stats = solver.cache_stats()  # type: ignore[attr-defined]
    assert stats["misses"] >= 1
    assert stats["hits"] >= 1


def test_native_solver_batched_best_response_caches_batches(tmp_path: Path) -> None:
    cache_dir = tmp_path / "cache"
    cfg = OmegaConf.create(
        {
            "exploitability": {
                "abstraction": "toy_heads_up",
                "max_iterations": 40,
                "solver": {
                    "name": "mccfr",
                    "backend": "native",
                    "sampling": "external",
                    "game": "kuhn_poker",
                    "seed": 888,
                    "cache": {
                        "enabled": True,
                        "path": str(cache_dir),
                    },
                    "batched_best_response": {
                        "enabled": True,
                        "batch_size": 2,
                    },
                },
            }
        }
    )
    solver = build_solver(cfg)
    solver.run(25)
    value_first = solver.exploitability()
    stats_first = solver.cache_stats()  # type: ignore[attr-defined]
    assert stats_first.get("br_chunks", 0) >= 1
    assert stats_first.get("br_infosets", 0) > 0
    assert stats_first.get("br_cache_misses", 0) >= 0
    assert stats_first.get("br_cache_hits", 0) == 0
    assert stats_first.get("br_cache_bytes", 0) > 0
    assert stats_first.get("batches_dequeued", 0) >= 1
    assert stats_first.get("queue_depth_mean") is not None
    assert stats_first.get("writer_writes", 0) == stats_first.get("br_cache_misses", 0)
    assert stats_first.get("writer_queue_max", 0) >= 0
    assert stats_first.get("writer_latency_ms_mean", 0.0) >= 0.0
    assert stats_first.get("seed_base") == 0
    assert stats_first.get("seed_stride") == 1
    seed_checks = stats_first.get("player_seed_checksums")
    assert isinstance(seed_checks, dict)
    assert stats_first.get("worker_flushes", 0) >= 0
    assert stats_first.get("throttle_events", 0) >= 0

    metrics = solver._batched_metrics  # type: ignore[attr-defined]
    assert metrics.get("infosets_processed", 0) > 0
    assert metrics.get("policy_latency_ms_mean", 0.0) >= 0.0
    assert metrics.get("cache_misses", 0) >= 1
    assert "queue_depth_mean" in metrics
    assert "batch_bytes_mean" in metrics
    assert metrics.get("cache_bytes", 0) > 0
    assert metrics.get("writer_writes", 0) == metrics.get("cache_misses", 0)
    assert metrics.get("writer_bytes", 0) == metrics.get("cache_bytes", 0)
    assert metrics.get("writer_latency_ms_mean", 0.0) >= 0.0
    assert metrics.get("writer_latency_ms_p95", 0.0) >= 0.0
    assert metrics.get("seed_base") == 0
    assert metrics.get("seed_stride") == 1
    assert metrics.get("seed_checksum", 0) >= 0
    assert isinstance(metrics.get("player_seed_checksums"), dict)
    assert metrics.get("worker_flushes", 0) >= 0
    assert metrics.get("throttle_events", 0) >= 0

    value_second = solver.exploitability()
    stats_second = solver.cache_stats()  # type: ignore[attr-defined]
    assert pytest.approx(value_first) == value_second
    assert stats_second.get("br_cache_hits", 0) >= 1

    cache_file = Path(solver._ensure_native_cache_path())  # type: ignore[attr-defined]
    assert cache_file.exists()
    env = lmdb.open(
        str(cache_file),
        readonly=True,
        subdir=False,
        lock=False,
        max_dbs=1,
    )
    try:
        with env.begin() as txn:
            cursor = txn.cursor()
            assert cursor.first()
            assert cursor.value()
    finally:
        env.close()


def test_native_solver_thread_parity(tmp_path: Path) -> None:
    single_cache = tmp_path / "single"
    multi_cache = tmp_path / "multi"

    base_cfg = {
        "exploitability": {
            "abstraction": "toy_heads_up",
            "max_iterations": 30,
            "solver": {
                "name": "mccfr",
                "backend": "native",
                "sampling": "external",
                "game": "kuhn_poker",
                "seed": 999,
                "cache": {
                    "enabled": True,
                },
                "batched_best_response": {
                    "enabled": True,
                    "batch_size": 2,
                    "seed_base": 12345,
                    "seed_stride": 7919,
                    "max_queue_wait_ms": 0.1,
                    "reduction_threshold": 4,
                    "scheduler_tick_ms": 0.1,
                    "cpu_target_util": 0.9,
                },
            },
        }
    }

    cfg_single = OmegaConf.create(base_cfg)
    cfg_single["exploitability"]["solver"]["cache"]["path"] = str(single_cache)
    cfg_single["exploitability"]["solver"]["batched_best_response"]["num_threads"] = 1
    cfg_single["exploitability"]["solver"]["batched_best_response"]["max_queue_depth"] = 8
    cfg_single["exploitability"]["solver"]["batched_best_response"]["min_queue_depth"] = 2

    solver_single = build_solver(cfg_single)
    solver_single.run(20)
    value_single = solver_single.exploitability()
    stats_single = solver_single.cache_stats()  # type: ignore[attr-defined]

    cfg_multi = OmegaConf.create(base_cfg)
    cfg_multi["exploitability"]["solver"]["cache"]["path"] = str(multi_cache)
    cfg_multi["exploitability"]["solver"]["batched_best_response"]["num_threads"] = 4
    cfg_multi["exploitability"]["solver"]["batched_best_response"]["max_queue_depth"] = 16
    cfg_multi["exploitability"]["solver"]["batched_best_response"]["min_queue_depth"] = 4

    solver_multi = build_solver(cfg_multi)
    solver_multi.run(20)
    value_multi = solver_multi.exploitability()
    stats_multi = solver_multi.cache_stats()  # type: ignore[attr-defined]

    assert pytest.approx(value_single, rel=1e-9, abs=1e-9) == value_multi
    assert stats_single.get("seed_checksum") == stats_multi.get("seed_checksum")

    single_chunks = _read_native_chunks(
        Path(solver_single._ensure_native_cache_path())  # type: ignore[attr-defined]
    )
    multi_chunks = _read_native_chunks(
        Path(solver_multi._ensure_native_cache_path())  # type: ignore[attr-defined]
    )

    assert single_chunks.keys() == multi_chunks.keys()
    for info_state, payload_single in single_chunks.items():
        payload_multi = multi_chunks[info_state]
        assert payload_single.action == payload_multi.action
        assert pytest.approx(payload_single.cf_value, rel=1e-9, abs=1e-9) == payload_multi.cf_value
        assert (
            pytest.approx(payload_single.action_value, rel=1e-9, abs=1e-9)
            == payload_multi.action_value
        )
        assert payload_single.mask == payload_multi.mask


def test_native_cache_stats_include_bucket_counts() -> None:
    cfg = OmegaConf.create(
        {
            "exploitability": {
                "abstraction": "toy_heads_up",
                "max_iterations": 0,
                "solver": {
                    "name": "mccfr",
                    "backend": "native",
                    "sampling": "external",
                    "game": "kuhn_poker",
                    "seed": 5,
                },
            }
        }
    )
    solver = build_solver(cfg)
    solver._batched_metrics["street_bucket_counts"] = {  # type: ignore[attr-defined]
        "flop": 24,
        "turn": 20,
        "river": 15,
    }
    solver._batched_metrics["street_mix"] = {  # type: ignore[attr-defined]
        "flop": 18,
        "turn": 2,
    }
    stats = solver.cache_stats()  # type: ignore[attr-defined]
    assert stats["street_bucket_counts"] == {"flop": 24, "turn": 20, "river": 15}
    assert stats.get("bucket_util_status") in {"ok", "low", "n/a"}


def test_native_batched_chunks_match_python_traversal(tmp_path: Path) -> None:
    cache_dir_native = tmp_path / "native_cache"
    cache_dir_python = tmp_path / "python_cache"

    cfg = OmegaConf.create(
        {
            "exploitability": {
                "abstraction": "toy_heads_up",
                "max_iterations": 30,
                "solver": {
                    "name": "mccfr",
                    "backend": "native",
                    "sampling": "external",
                    "game": "kuhn_poker",
                    "seed": 42,
                    "cache": {
                        "enabled": True,
                        "path": str(cache_dir_native),
                    },
                    "batched_best_response": {
                        "enabled": True,
                        "batch_size": 2,
                    },
                },
            }
        }
    )

    solver = build_solver(cfg)
    solver.run(20)

    # Trigger native traversal to populate the LMDB chunk cache.
    native_value = solver.exploitability()
    assert native_value > 0.0

    cache_path = Path(solver._ensure_native_cache_path())  # type: ignore[attr-defined]
    native_chunks = _read_native_chunks(cache_path)
    assert native_chunks, "native traversal did not emit any cached chunks"

    # Run the Python batched evaluator against the same policy to obtain the legacy payloads.
    options = BatchedBestResponseOptions(enabled=True, batch_size=2)
    python_cache = MCCFRCache(cache_dir_python)
    evaluator = BatchedBestResponseEvaluator(options, python_cache)
    native_solver = solver._native  # type: ignore[attr-defined]
    native_options = solver._options  # type: ignore[attr-defined]
    evaluator.compute(
        game=native_solver.game,
        policy=native_solver.average_policy(),
        game_name=native_options.game_name,
        sampling=native_options.sampling,
        seed=native_options.seed,
        average_type=native_options.average_type,
        iterations=native_solver.iterations,
    )

    python_chunks = _read_python_chunks(
        cache=python_cache,
        namespace=str(options.cache_namespace),
        game_name=native_options.game_name,
        sampling=native_options.sampling,
        seed=native_options.seed,
        average_type=native_options.average_type,
        iterations=native_solver.iterations,
        num_players=native_solver.game.num_players(),
    )

    assert native_chunks.keys() == python_chunks.keys()
    for info_state, native_payload in native_chunks.items():
        python_action, python_cf = python_chunks[info_state]
        native_cf = native_payload.cf_value
        assert pytest.approx(native_cf, rel=1e-9, abs=1e-6) == python_cf
        assert native_payload.mask, "native chunk missing action mask"
        mask_actions = {int(token) for token in native_payload.mask.split(",") if token}
        assert python_action in mask_actions

        deserialized = poker_mccfr_native.deserialize_infoset_values(native_payload.raw_values)
        assert len(deserialized) == 2
        assert pytest.approx(deserialized[0], rel=1e-9, abs=1e-6) == python_cf
        assert math.isfinite(deserialized[1])
        round_trip = poker_mccfr_native.serialize_infoset_values(deserialized)
        assert round_trip == native_payload.raw_values


def _build_universal_solver(abstraction: str | None) -> CFRSolver:
    params = {
        "betting": "nolimit",
        "bettingAbstraction": "fcpa",
        "numPlayers": 2,
        "numRounds": 2,
        "blind": "1 2",
        "stack": "24 24",
        "firstPlayer": "1 1",
        "maxRaises": "0 0",
        "numSuits": 2,
        "numRanks": 3,
        "numHoleCards": 2,
        "numBoardCards": "0 2",
    }
    cfg = {
        "exploitability": {
            "abstraction": abstraction or "",
            "max_iterations": 0,
            "solver": {
                "name": "mccfr",
                "backend": "native",
                "sampling": "external",
                "game": "universal_poker",
                "params": params,
                "seed": 1357,
                "average_type": "simple",
                "batched_best_response": {
                    "enabled": True,
                    "batch_size": 32,
                    "chunk_limit": 128,
                    "num_threads": 8,
                    "target_batch_size": 24,
                    "max_subtree_depth": 3,
                    "max_queue_depth": 48,
                    "min_queue_depth": 0,
                    "max_queue_wait_ms": 0.1,
                    "cpu_target_util": 0.8,
                    "scheduler_tick_ms": 0.1,
                    "reduction_threshold": 16,
                },
            },
        }
    }
    return build_solver(OmegaConf.create(cfg))


def test_native_bucket_deduper_matches_baseline() -> None:
    solver_baseline = _build_universal_solver(abstraction=None)
    baseline_value = solver_baseline.exploitability()
    baseline_metrics = solver_baseline.cache_stats()  # type: ignore[attr-defined]

    solver_dedup = _build_universal_solver(abstraction="dev_small")
    dedup_value = solver_dedup.exploitability()
    dedup_metrics = solver_dedup.cache_stats()  # type: ignore[attr-defined]

    assert pytest.approx(baseline_value, rel=1e-9, abs=1e-6) == dedup_value

    assert dedup_metrics.get("bucket_dedupe_enabled") is True
    assert dedup_metrics.get("bucket_dedupe_queries", 0) > 0
    assert dedup_metrics.get("bucket_dedupe_errors", 0) == 0

    assert baseline_metrics.get("bucket_dedupe_enabled") in {False, None, 0}


class _NativeChunkPayload:
    __slots__ = ("action", "cf_value", "action_value", "mask", "raw_values")

    def __init__(
        self,
        action: int,
        cf_value: float,
        action_value: float,
        mask: str,
        raw_values: str,
    ) -> None:
        self.action = action
        self.cf_value = cf_value
        self.action_value = action_value
        self.mask = mask
        self.raw_values = raw_values


def _read_native_chunks(cache_path: Path) -> dict[str, _NativeChunkPayload]:
    import struct

    import lmdb

    result: dict[str, _NativeChunkPayload] = {}
    env = lmdb.open(str(cache_path), readonly=True, subdir=False, lock=False, max_dbs=1)
    try:
        with env.begin() as txn:
            cursor = txn.cursor()
            valid = cursor.first()
            while valid:
                raw = cursor.value()
                if len(raw) >= 12:
                    magic, _, _ = struct.unpack("<III", raw[:12])
                    if magic == 0x4D434352:
                        raw = raw[12:]
                payload = raw.decode("utf-8")
                for line in payload.splitlines():
                    info_state, action_str, values_str, mask = line.split("|")
                    cf_str, action_value_str = values_str.split(",")
                    action = int(action_str)
                    if info_state in result:
                        raise AssertionError(f"duplicate native chunk for {info_state}")
                    result[info_state] = _NativeChunkPayload(
                        action=action,
                        cf_value=float(cf_str),
                        action_value=float(action_value_str),
                        mask=mask,
                        raw_values=values_str,
                    )
                valid = cursor.next()
    finally:
        env.close()
    return result


def _read_python_chunks(
    *,
    cache: MCCFRCache,
    namespace: str,
    game_name: str,
    sampling: str,
    seed: int | None,
    average_type: str | None,
    iterations: int,
    num_players: int,
) -> dict[str, tuple[int, float]]:
    result: dict[str, tuple[int, float]] = {}
    for player in range(num_players):
        meta_key = CacheKey(
            game_name=game_name,
            sampling=sampling,
            seed=seed,
            average_type=average_type,
            iterations=iterations,
            chunk_index=None,
            category=f"{namespace}:meta:p{player}",
        )
        meta = cache.load(meta_key)
        assert isinstance(meta, dict), "python evaluator did not write meta payload"
        total_chunks = int(meta["total_chunks"])
        for chunk_index in range(total_chunks):
            chunk_key = CacheKey(
                game_name=game_name,
                sampling=sampling,
                seed=seed,
                average_type=average_type,
                iterations=iterations,
                chunk_index=chunk_index,
                category=f"{namespace}:chunk:p{player}",
            )
            chunk_value = cache.load(chunk_key)
            assert isinstance(chunk_value, str), "chunk payload missing"
            for line in chunk_value.splitlines():
                info_state, action_str, payload = line.split("|")
                action = int(action_str)
                result[info_state] = (action, float(payload))
    return result


class _DummySolver(CFRSolver):
    def __init__(self) -> None:
        self._runs = 0

    def run(self, iterations: int) -> None:
        self._runs += iterations

    def exploitability(self) -> float:
        return 0.42

    def cache_stats(self) -> dict[str, object]:  # type: ignore[override]
        return {
            "cache_hits": 1,
            "cache_misses": 2,
            "street_bucket_counts": {"flop": 24, "turn": 20, "river": 15},
        }


def test_runner_logs_cache_stats_for_native_solver(tmp_path) -> None:
    run_dir = tmp_path / "run"
    cfg = OmegaConf.create(
        {
            "exploitability": {
                "abstraction": "dev_small",
                "max_iterations": 10,
                "progress_interval": 5,
                "solver": {
                    "name": "mccfr",
                    "backend": "native",
                    "sampling": "external",
                    "game": "kuhn_poker",
                },
            }
        }
    )
    writer = LogWriter.from_run_directory(run_dir)
    solver = _DummySolver()

    def _factory(_cfg: DictConfig) -> CFRSolver:
        return solver

    run_exploit(cfg, solver_factory=_factory, log_writer=writer)
    events = [
        json.loads(line)
        for line in (run_dir / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    final_event = events[-1]
    assert final_event["tags"].get("cache_misses") is not None
    assert json.loads(final_event["tags"]["street_bucket_counts"]) == {
        "flop": 24,
        "turn": 20,
        "river": 15,
    }


def test_mccfr_runner_logs_progress_events(tmp_path) -> None:
    run_dir = tmp_path / "run"
    cfg = OmegaConf.create(
        {
            "exploitability": {
                "abstraction": "toy_heads_up",
                "max_iterations": 5,
                "progress_interval": 2,
                "solver": {
                    "name": "external_sampling_mccfr",
                    "game": "kuhn_poker",
                    "seed": 11,
                },
            }
        }
    )
    writer = LogWriter.from_run_directory(run_dir)
    event = run_exploit(cfg, log_writer=writer)

    events_path = run_dir / "events.jsonl"
    text = events_path.read_text(encoding="utf-8")
    progress_lines = [line for line in text.splitlines() if "exploitability_progress" in line]
    assert len(progress_lines) >= 2
    # Ensure final event was written and matches returned value.
    payload = json.loads(text.splitlines()[-1])
    assert payload["metric"] == "exploitability"
    assert pytest.approx(event.value) == payload["value"]
    assert payload["tags"]["backend"] == "python"


def test_resource_envelope_applied_and_logged(tmp_path, monkeypatch) -> None:
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "PYTORCH_NUM_THREADS",
    ):
        monkeypatch.delenv(var, raising=False)

    run_dir = tmp_path / "run"
    cfg = OmegaConf.create(
        {
            "exploitability": {
                "abstraction": "toy_heads_up",
                "max_iterations": 4,
                "progress_interval": 1,
                "resources": {
                    "cpu_threads": 2,
                    "omp_threads": 2,
                    "max_memory_gb": 4,
                    "progress_log_interval_sec": 3600,
                },
                "solver": {
                    "name": "external_sampling_mccfr",
                    "game": "kuhn_poker",
                    "seed": 19,
                },
            }
        }
    )
    writer = LogWriter.from_run_directory(run_dir)
    run_exploit(cfg, log_writer=writer)

    assert os.environ["OMP_NUM_THREADS"] == "2"
    assert os.environ["PYTORCH_NUM_THREADS"] == "2"

    events_path = run_dir / "events.jsonl"
    events = [json.loads(line) for line in events_path.read_text(encoding="utf-8").splitlines()]
    resource_events = [e for e in events if e["metric"] == "exploitability_resource_envelope"]
    assert len(resource_events) == 1
    assert resource_events[0]["tags"]["backend"] == "python"
    progress_events = [e for e in events if e["metric"] == "exploitability_progress"]
    assert len(progress_events) == 1  # throttled by progress_log_interval_sec
