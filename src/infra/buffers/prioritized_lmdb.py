"""Prioritized replay buffer backed by LMDB."""

from __future__ import annotations

import bisect
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence

import lmdb

from infra.runtime.state import TrajectoryBatch


@dataclass(frozen=True)
class PrioritizedSample:
    """A sampled trajectory along with its stored priority."""

    key: str
    priority: float
    batch: TrajectoryBatch


@dataclass(frozen=True)
class PrioritizedLMDBConfig:
    """Configuration for a prioritized LMDB shard."""

    path: Path
    stage: str
    map_size: int = 1 << 30  # 1 GiB default


class PrioritizedLMDB:
    """Synchronous prioritized replay stub backed by LMDB storage."""

    def __init__(self, config: PrioritizedLMDBConfig) -> None:
        self._config = config
        self._path = config.path
        self._path.mkdir(parents=True, exist_ok=True)
        self._env = lmdb.open(
            str(self._path),
            create=True,
            subdir=True,
            max_dbs=2,
            map_size=config.map_size,
            lock=True,
        )
        self._data_db = self._env.open_db(b"data")
        self._meta_db = self._env.open_db(b"meta")
        self._sorted_index: list[tuple[float, str]] = []  # stored as (-priority, key)
        self._load_index()

    def close(self) -> None:
        """Flush changes and close the LMDB environment."""

        if self._env is not None:
            self._env.sync()
            self._env.close()
            self._env = None  # type: ignore[assignment]

    def __enter__(self) -> "PrioritizedLMDB":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def append(self, batches: Sequence[TrajectoryBatch], priorities: Sequence[float]) -> List[str]:
        """Append a batch of trajectories with priorities. Returns the assigned keys."""

        if len(batches) != len(priorities):
            raise ValueError("batches and priorities must be the same length")

        keys: list[str] = []
        with self._env.begin(write=True) as txn:  # type: ignore[union-attr]
            next_id = self._next_id(txn)
            for batch, priority in zip(batches, priorities):
                key_str = f"{self._config.stage}:{next_id:016d}"
                record = {
                    "priority": float(priority),
                    "batch": batch,
                }
                txn.put(key_str.encode("utf-8"), pickle.dumps(record), db=self._data_db)
                self._insert_index(key_str, float(priority))
                keys.append(key_str)
                next_id += 1
            txn.put(b"next_id", str(next_id).encode("utf-8"), db=self._meta_db)
        return keys

    def sample(self, k: int) -> List[PrioritizedSample]:
        """Return the highest-priority samples up to ``k`` entries."""

        if k <= 0 or not self._sorted_index:
            return []
        selected = self._sorted_index[: min(k, len(self._sorted_index))]
        samples: list[PrioritizedSample] = []
        with self._env.begin(db=self._data_db) as txn:  # type: ignore[union-attr]
            for neg_priority, key in selected:
                raw = txn.get(key.encode("utf-8"))
                if raw is None:
                    continue
                record = pickle.loads(raw)
                samples.append(
                    PrioritizedSample(
                        key=key,
                        priority=float(record["priority"]),
                        batch=record["batch"],
                    )
                )
        return samples

    def __len__(self) -> int:
        return len(self._sorted_index)

    # Internal helpers -----------------------------------------------------------------

    def _load_index(self) -> None:
        self._sorted_index.clear()
        with self._env.begin(db=self._data_db) as txn:  # type: ignore[union-attr]
            cursor = txn.cursor()
            for key_bytes, value_bytes in cursor:
                key = key_bytes.decode("utf-8")
                record = pickle.loads(value_bytes)
                priority = float(record["priority"])
                self._insert_index(key, priority)

    def _insert_index(self, key: str, priority: float) -> None:
        entry = (-priority, key)
        bisect.insort(self._sorted_index, entry)

    def _next_id(self, txn: lmdb.Transaction) -> int:
        raw = txn.get(b"next_id", db=self._meta_db)
        if raw is None:
            txn.put(b"next_id", b"0", db=self._meta_db)
            return 0
        return int(raw.decode("utf-8"))


__all__ = ["PrioritizedLMDB", "PrioritizedLMDBConfig", "PrioritizedSample"]
