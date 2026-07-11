from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from scripts import gvhmr_to_robot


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


def test_default_mode_creates_viewer() -> None:
    calls: list[dict[str, object]] = []
    expected_viewer = object()

    def viewer_factory(**kwargs: object) -> object:
        calls.append(kwargs)
        return expected_viewer

    args = SimpleNamespace(
        robot="engineai_pm01",
        gvhmr_pred_file="dance.pt",
        record_video=False,
        no_viewer=False,
    )

    viewer = gvhmr_to_robot.create_robot_motion_viewer(
        args,
        aligned_fps=30,
        viewer_factory=viewer_factory,
    )

    assert viewer is expected_viewer
    assert calls == [
        {
            "robot_type": "engineai_pm01",
            "motion_fps": 30,
            "transparent_robot": 0,
            "record_video": False,
            "video_path": "videos/engineai_pm01_dance.mp4",
        }
    ]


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
