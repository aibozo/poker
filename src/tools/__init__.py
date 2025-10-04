"""Auxiliary tools such as profilers, log parsers, and visualization helpers."""

from __future__ import annotations

from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent
_ROOT_TOOLS = _PKG_DIR.parent.parent / "tools"

# Extend package search path so that modules under repo-level `tools/` remain
# importable (e.g. benchmarks) while keeping src/tools/ imports preferred.
_paths = [str(_PKG_DIR)]
if _ROOT_TOOLS.exists():
    _paths.append(str(_ROOT_TOOLS))
for existing in list(__path__):  # type: ignore[name-defined]
    if existing not in _paths:
        _paths.append(existing)
__path__ = _paths  # type: ignore[name-defined]

__all__ = []
