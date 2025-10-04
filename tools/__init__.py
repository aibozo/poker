"""Shared tooling namespace bridging src/tools and repo-level utilities."""

from __future__ import annotations

from pathlib import Path

_PKG_DIR = Path(__file__).resolve().parent
_SRC_TOOLS = _PKG_DIR.parent / "src" / "tools"

_paths = []
if _SRC_TOOLS.exists():
    _paths.append(str(_SRC_TOOLS))
_paths.append(str(_PKG_DIR))
for existing in list(__path__):  # type: ignore[name-defined]
    if existing not in _paths:
        _paths.append(existing)
__path__ = _paths  # type: ignore[name-defined]

__all__ = []
