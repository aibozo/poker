"""LMDB-backed cache for MCCFR fallback results."""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import lmdb


@dataclass(frozen=True)
class CacheKey:
    game_name: str
    sampling: str
    seed: Optional[int]
    average_type: Optional[str]
    iterations: int
    chunk_index: Optional[int] = None
    category: str = "scalar"
    version: int = 1

    def encode(self) -> bytes:
        payload = {
            "game": self.game_name,
            "sampling": self.sampling,
            "seed": self.seed,
            "avg_type": self.average_type,
            "iters": self.iterations,
            "chunk": self.chunk_index,
            "category": self.category,
            "ver": self.version,
        }
        return json.dumps(payload, sort_keys=True).encode("utf-8")


class MCCFRCache:
    """LMDB wrapper for caching MCCFR solver artifacts (scalars & batches)."""

    def __init__(self, path: Path, map_size_bytes: int = 1 << 29) -> None:
        path.mkdir(parents=True, exist_ok=True)
        self._env = lmdb.open(
            str(path),
            map_size=map_size_bytes,
            subdir=True,
            max_dbs=1,
            metasync=False,
            sync=False,
        )
        self._db = self._env.open_db()

    def _serialize(self, category: str, value: Any) -> bytes:
        payload = {
            "category": category,
            "value": value,
        }
        raw_value = json.dumps(value, sort_keys=True)
        payload["crc32"] = zlib.crc32(raw_value.encode("utf-8")) & 0xFFFFFFFF
        return json.dumps(payload, sort_keys=True).encode("utf-8")

    def _deserialize(self, blob: bytes) -> dict[str, Any]:
        data = json.loads(blob.decode("utf-8"))
        if not isinstance(data, dict):  # pragma: no cover - defensive
            raise ValueError("cache record must decode to mapping")
        expected_crc = data.get("crc32")
        category = data.get("category")
        value = data.get("value")
        if expected_crc is None or category is None:
            raise ValueError("cache record missing metadata")
        raw_value = json.dumps(value, sort_keys=True)
        crc = zlib.crc32(raw_value.encode("utf-8")) & 0xFFFFFFFF
        if crc != int(expected_crc):
            raise ValueError("cache record checksum mismatch")
        return data

    def load(self, key: CacheKey, *, category: Optional[str] = None) -> Optional[Any]:
        lookup_key = key
        if category is not None and category != key.category:
            lookup_key = CacheKey(
                game_name=key.game_name,
                sampling=key.sampling,
                seed=key.seed,
                average_type=key.average_type,
                iterations=key.iterations,
                chunk_index=key.chunk_index,
                category=category,
                version=key.version,
            )
        with self._env.begin(db=self._db) as txn:
            raw = txn.get(lookup_key.encode())
        if raw is None:
            return None
        try:
            record = self._deserialize(raw)
        except ValueError:
            # Backwards compatibility with scalar-only entries.
            try:
                return float(raw.decode("utf-8"))
            except ValueError as err:  # pragma: no cover - defensive
                raise ValueError("invalid legacy cache payload") from err
        if category is not None and record["category"] != category:
            return None
        return record["value"]

    def store(self, key: CacheKey, value: Any, *, category: Optional[str] = None) -> None:
        target_category = category or key.category
        target_key = CacheKey(
            game_name=key.game_name,
            sampling=key.sampling,
            seed=key.seed,
            average_type=key.average_type,
            iterations=key.iterations,
            chunk_index=key.chunk_index,
            category=target_category,
            version=key.version,
        )
        payload = self._serialize(target_category, value)
        with self._env.begin(db=self._db, write=True) as txn:
            txn.put(target_key.encode(), payload)

    def close(self) -> None:
        self._env.close()


__all__ = ["MCCFRCache", "CacheKey"]
