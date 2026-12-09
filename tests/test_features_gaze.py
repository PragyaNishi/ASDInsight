"""Unit tests for eye contact / gaze cone and head orientation indicators."""

from __future__ import annotations

import pytest

from asdinsight.config import FeatureConfig
from asdinsight.features.gaze import (
    estimate_head_pose_deg,
    estimate_iris_offset_ratio,
    extract_gaze_indicators,
)
from asdinsight.schemas import FrameLandmarks, LandmarkPoint


def _make_synthetic_face(
    *,
    nose_dx: float = 0.0,
    nose_dy: float = 0.0,
    iris_dx: float = 0.0,
) -> tuple[list[LandmarkPoint], list[LandmarkPoint], list[LandmarkPoint]]:
    face = [LandmarkPoint(x=0.0, y=0.0, z=0.0) for _ in range(468)]
    # Eyes centered around y=-0.2, IOD = 0.4
    face[33] = LandmarkPoint(x=-0.20, y=-0.20)   # right eye outer
    face[133] = LandmarkPoint(x=-0.06, y=-0.20)  # right eye inner
    face[159] = LandmarkPoint(x=-0.13, y=-0.22)  # right eye top
    face[145] = LandmarkPoint(x=-0.13, y=-0.18)  # right eye bottom

    face[362] = LandmarkPoint(x=0.06, y=-0.20)   # left eye inner
    face[263] = LandmarkPoint(x=0.20, y=-0.20)   # left eye outer
    face[386] = LandmarkPoint(x=0.13, y=-0.22)   # left eye top
    face[374] = LandmarkPoint(x=0.13, y=-0.18)   # left eye bottom

    face[10] = LandmarkPoint(x=0.0, y=-0.45)     # forehead
    face[152] = LandmarkPoint(x=0.0, y=0.30)     # chin
    neutral_nose_y = 0.65 * (-0.20) + 0.35 * 0.30
    face[1] = LandmarkPoint(x=nose_dx, y=neutral_nose_y + nose_dy)

    iris_r = [LandmarkPoint(x=-0.13 + iris_dx, y=-0.20) for _ in range(5)]
    iris_l = [LandmarkPoint(x=0.13 + iris_dx, y=-0.20) for _ in range(5)]
    return face, iris_l, iris_r


def test_direct_gaze_and_averted_gaze_sequences() -> None:
    cfg = FeatureConfig()
    face_direct, iris_l_c, iris_r_c = _make_synthetic_face(nose_dx=0.0, iris_dx=0.0)
    direct_frames = [
        FrameLandmarks(
            frame_index=i,
            timestamp_sec=i / 15.0,
            subject_detected=True,
            face_detected=True,
            face_landmarks=face_direct,
            iris_left_landmarks=iris_l_c,
            iris_right_landmarks=iris_r_c,
        )
        for i in range(10)
    ]
    res_direct = extract_gaze_indicators(direct_frames, cfg)
    assert res_direct["gaze_cone_ratio"] == pytest.approx(1.0)
    assert res_direct["iris_offset_mean"] == pytest.approx(0.0, abs=1e-6)
    assert res_direct["head_yaw_mean_abs_deg"] == pytest.approx(0.0, abs=1e-6)
    assert res_direct["gaze_shift_rate_hz"] == pytest.approx(0.0)

    # Averted iris (0.06 / 0.14 eye_w ~= 0.43 > 0.25) -> outside cone
    face_avert, iris_l_a, iris_r_a = _make_synthetic_face(nose_dx=0.0, iris_dx=0.06)
    avert_frames = [
        FrameLandmarks(
            frame_index=i,
            timestamp_sec=i / 15.0,
            subject_detected=True,
            face_detected=True,
            face_landmarks=face_avert,
            iris_left_landmarks=iris_l_a,
            iris_right_landmarks=iris_r_a,
        )
        for i in range(10)
    ]
    res_avert = extract_gaze_indicators(avert_frames, cfg)
    assert res_avert["gaze_cone_ratio"] == pytest.approx(0.0)
    assert res_avert["iris_offset_mean"] is not None
    assert res_avert["iris_offset_mean"] > cfg.gaze_max_iris_offset_ratio


def test_gaze_shift_rate_and_euler_override() -> None:
    cfg = FeatureConfig(gaze_max_yaw_deg=20.0, gaze_max_pitch_deg=18.0)
    frames = []
    # Alternate 5 frames in cone, 5 frames averted yaw=35 deg -> 1 transition over ~0.9s
    for i in range(10):
        yaw = 2.0 if i < 5 else 35.0
        frames.append(
            FrameLandmarks(
                frame_index=i,
                timestamp_sec=i * 0.1,
                subject_detected=True,
                face_detected=True,
                head_pose_euler={"yaw": yaw, "pitch": 0.0, "roll": 0.0},
            )
        )
    res = extract_gaze_indicators(frames, cfg)
    assert res["gaze_cone_ratio"] == pytest.approx(0.5)
    assert res["gaze_shift_rate_hz"] == pytest.approx(1.0 / 0.9, abs=1e-4)
    assert estimate_head_pose_deg(frames[0]) == (2.0, 0.0)
    assert estimate_iris_offset_ratio(frames[0]) is None


def test_gaze_handles_no_face_frames_cleanly() -> None:
    cfg = FeatureConfig()
    no_face_frames = [
        FrameLandmarks(frame_index=i, timestamp_sec=i * 0.1, subject_detected=False)
        for i in range(5)
    ]
    res = extract_gaze_indicators(no_face_frames, cfg)
    assert res["gaze_cone_ratio"] is None
    assert res["valid_face_frame_ratio"] == 0.0
