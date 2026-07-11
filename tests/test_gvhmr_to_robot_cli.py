from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "gvhmr_to_robot.py"


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_help_exposes_no_viewer_mode() -> None:
    result = run_cli("--help")

    assert result.returncode == 0
    assert "--no_viewer" in result.stdout


@pytest.mark.parametrize(
    ("args", "message"),
    (
        (("--no_viewer",), "--no_viewer requires --save_path"),
        (
            ("--no_viewer", "--save_path", "motion.pkl", "--loop"),
            "--loop cannot be used with --no_viewer",
        ),
        (
            ("--no_viewer", "--save_path", "motion.pkl", "--record_video"),
            "--record_video cannot be used with --no_viewer",
        ),
    ),
)
def test_no_viewer_rejects_incompatible_cli_options(
    args: tuple[str, ...],
    message: str,
) -> None:
    result = run_cli(*args)

    assert result.returncode == 2
    assert message in result.stderr
