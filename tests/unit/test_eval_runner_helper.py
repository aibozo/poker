from __future__ import annotations

import subprocess
from pathlib import Path
from unittest import mock

import pytest

from tools.eval_runner import run_eval


@mock.patch("tools.eval_runner.publish_run")
@mock.patch("subprocess.run")
def test_run_eval_invokes_publish_and_check(
    mock_run: mock.Mock, mock_publish: mock.Mock, tmp_path: Path
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("name: test", encoding="utf-8")
    log_dir = tmp_path / "logs"
    log_dir.mkdir()

    def fake_run(cmd, check):  # noqa: ANN001
        return None

    mock_run.side_effect = fake_run
    run_eval(config, log_dir, latest=tmp_path / "latest")

    assert mock_publish.called
    assert (
        "tools.ci.check_bucket_alerts" in mock_run.call_args_list[-1][0][0]
        and str(tmp_path / "latest") in mock_run.call_args_list[-1][0][0]
    )


@mock.patch("tools.eval_runner.publish_run")
@mock.patch("subprocess.run", side_effect=subprocess.CalledProcessError(returncode=1, cmd="cmd"))
def test_run_eval_bubbles_failure(
    mock_run: mock.Mock, mock_publish: mock.Mock, tmp_path: Path
) -> None:
    config = tmp_path / "config.yaml"
    config.write_text("name: test", encoding="utf-8")
    log_dir = tmp_path / "logs"
    log_dir.mkdir()

    with pytest.raises(subprocess.CalledProcessError):
        run_eval(config, log_dir)
