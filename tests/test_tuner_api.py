from __future__ import annotations

import inspect

from general_motion_retargeting import (
    GVHMRPrediction,
    GeneralMotionRetargeting,
    load_gvhmr_prediction,
)


def test_retargeter_accepts_explicit_tuner_paths() -> None:
    parameters = inspect.signature(GeneralMotionRetargeting).parameters

    assert "ik_config_path" in parameters
    assert "robot_xml_path" in parameters


def test_gvhmr_loader_is_public() -> None:
    assert callable(load_gvhmr_prediction)
    assert "frames" in GVHMRPrediction.__dataclass_fields__
