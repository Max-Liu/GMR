from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from general_motion_retargeting import robot_motion_viewer


class _Model:
    def body(self, _name: str) -> SimpleNamespace:
        return SimpleNamespace(id=1)


def _make_viewer(*, camera_follow: bool) -> robot_motion_viewer.RobotMotionViewer:
    viewer = robot_motion_viewer.RobotMotionViewer.__new__(
        robot_motion_viewer.RobotMotionViewer
    )
    viewer.model = _Model()
    viewer.data = SimpleNamespace(
        qpos=np.zeros(9),
        xpos=np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]),
    )
    viewer.robot_base = "base"
    viewer.viewer_cam_distance = 4.0
    viewer.camera_follow = camera_follow
    viewer.record_video = False
    viewer.rate_limiter = SimpleNamespace(sleep=lambda: None)
    viewer.viewer = SimpleNamespace(
        cam=SimpleNamespace(
            lookat=np.array([8.0, 9.0, 10.0]),
            distance=7.0,
            elevation=25.0,
        ),
        sync=lambda: None,
    )
    return viewer


def _step(viewer: robot_motion_viewer.RobotMotionViewer, **kwargs: object) -> None:
    viewer.step(
        root_pos=np.zeros(3),
        root_rot=np.array([1.0, 0.0, 0.0, 0.0]),
        dof_pos=np.zeros(2),
        rate_limit=False,
        **kwargs,
    )


def test_step_preserves_free_camera_when_following_is_disabled(monkeypatch) -> None:
    monkeypatch.setattr(robot_motion_viewer.mj, "mj_forward", lambda *_args: None)
    viewer = _make_viewer(camera_follow=False)

    _step(viewer)

    np.testing.assert_array_equal(viewer.viewer.cam.lookat, [8.0, 9.0, 10.0])
    assert viewer.viewer.cam.distance == 7.0
    assert viewer.viewer.cam.elevation == 25.0


def test_step_follows_robot_when_enabled(monkeypatch) -> None:
    monkeypatch.setattr(robot_motion_viewer.mj, "mj_forward", lambda *_args: None)
    viewer = _make_viewer(camera_follow=True)

    _step(viewer)

    np.testing.assert_array_equal(viewer.viewer.cam.lookat, [1.0, 2.0, 3.0])
    assert viewer.viewer.cam.distance == 4.0
    assert viewer.viewer.cam.elevation == -10.0


def test_step_can_override_camera_mode_for_one_frame(monkeypatch) -> None:
    monkeypatch.setattr(robot_motion_viewer.mj, "mj_forward", lambda *_args: None)
    viewer = _make_viewer(camera_follow=False)

    _step(viewer, follow_camera=True)

    np.testing.assert_array_equal(viewer.viewer.cam.lookat, [1.0, 2.0, 3.0])
