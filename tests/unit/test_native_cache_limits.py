from __future__ import annotations

import lmdb
import pytest

from evaluation.native.cache import CacheKey, MCCFRCache

pytest.importorskip("lmdb")


def test_mccfr_cache_map_size_limit(tmp_path) -> None:
    cache_dir = tmp_path / "map_limit"
    cache = MCCFRCache(cache_dir, map_size_bytes=1 << 16)
    key = CacheKey(
        game_name="kuhn_poker",
        sampling="external",
        seed=1,
        average_type="simple",
        iterations=1,
    )
    payload = "x" * (1 << 18)
    with pytest.raises(lmdb.MapFullError):
        cache.store(key, payload)
