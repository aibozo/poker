"""Top-level package for the poker agent project."""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

__all__ = ["__version__", "get_version"]


try:
    __version__ = _pkg_version("poker-agent")
except PackageNotFoundError:  # pragma: no cover - occurs in editable installs
    __version__ = "0.0.0"


def get_version() -> str:
    """Return the installed package version."""
    return __version__
