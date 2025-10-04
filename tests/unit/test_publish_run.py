from __future__ import annotations

from pathlib import Path

from tools.publish_run import publish_run


def test_publish_run_creates_symlink(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_a"
    run_dir.mkdir()
    latest = tmp_path / "latest"

    publish_run(run_dir, latest)

    assert latest.is_symlink()
    assert latest.resolve() == run_dir.resolve()

    run_dir2 = tmp_path / "run_b"
    run_dir2.mkdir()
    publish_run(run_dir2, latest)
    assert latest.resolve() == run_dir2.resolve()
