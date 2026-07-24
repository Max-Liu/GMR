"""Public helpers for loading GVHMR-compatible prediction artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .utils.smpl import get_gvhmr_data_offline_fast, load_gvhmr_pred_file


@dataclass(frozen=True)
class GVHMRPrediction:
    """GVHMR prediction converted to GMR's frame representation."""

    smplx_data: dict[str, Any]
    body_model: Any
    output: Any
    human_height: float
    frames: tuple[dict[str, Any], ...]
    fps: float


def load_gvhmr_prediction(
    prediction_path: str | Path,
    body_models_dir: str | Path,
    *,
    target_fps: int = 30,
) -> GVHMRPrediction:
    """Load one ``hmr4d_results.pt`` without importing the GVHMR project."""

    smplx_data, body_model, output, human_height = load_gvhmr_pred_file(
        str(Path(prediction_path).expanduser().resolve()),
        Path(body_models_dir).expanduser().resolve(),
    )
    frames, fps = get_gvhmr_data_offline_fast(
        smplx_data,
        body_model,
        output,
        tgt_fps=target_fps,
    )
    return GVHMRPrediction(
        smplx_data=smplx_data,
        body_model=body_model,
        output=output,
        human_height=float(human_height),
        frames=tuple(frames),
        fps=float(fps),
    )
