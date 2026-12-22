"""Unit tests for pointing, waving, showing gesture and posture indicators."""

from __future__ import annotations

import math

import pytest

from asdinsight.config import FeatureConfig
from asdinsight.features.gestures import extract_gesture_and_posture_indicators
from asdinsight.landmarks.skeleton import build_upper_body_skeleton
from asdinsight.schemas import FrameLandmarks, LandmarkPoint


def _make_hand(*, pointing: bool = False, open_hand: bool = False) -> list[LandmarkPoint]:
    pts = [LandmarkPoint(x=0.0, y=0.0) for _ in range(21)]
    # PIP joints at distance 0.05 from wrist (0)
    for pip_idx in (6, 10, 14, 18):
        pts[pip_idx] = LandmarkPoint(x=0.0, y=-0.05)

    if pointing:
        pts[8] = LandmarkPoint(x=0.0, y=-0.12)   # index extended
        for tip_idx in (12, 16, 20):
            pts[tip_idx] = LandmarkPoint(x=0.0, y=-0.03)  # curled
    elif open_hand:
        for tip_idx in (8, 12, 16, 20):
            pts[tip_idx] = LandmarkPoint(x=0.0, y=-0.11)  # all extended
    else:
        for tip_idx in (8, 12, 16, 20):
            pts[tip_idx] = LandmarkPoint(x=0.0, y=-0.04)
    return pts


def _make_gesture_frame(
    idx: int,
    t: float,
    *,
    lw_xy: tuple[float, float],
    le_xy: tuple[float, float],
    left_hand: list[LandmarkPoint] | None = None,
) -> FrameLandmarks:
    joints = {
        "head": LandmarkPoint(x=0.0, y=-0.6, visibility=0.95),
        "left_shoulder": LandmarkPoint(x=0.3, y=-0.3, visibility=0.95),
        "right_shoulder": LandmarkPoint(x=-0.3, y=-0.3, visibility=0.95),
        "left_elbow": LandmarkPoint(x=le_xy[0], y=le_xy[1], visibility=0.95),
        "right_elbow": LandmarkPoint(x=-0.35, y=0.0, visibility=0.95),
        "left_wrist": LandmarkPoint(x=lw_xy[0], y=lw_xy[1], visibility=0.95),
        "right_wrist": LandmarkPoint(x=-0.35, y=0.3, visibility=0.95),
        "left_hip": LandmarkPoint(x=0.2, y=0.4, visibility=0.95),
        "right_hip": LandmarkPoint(x=-0.2, y=0.4, visibility=0.95),
    }
    return FrameLandmarks(
        frame_index=idx,
        timestamp_sec=t,
        subject_detected=True,
        pose_detected=True,
        left_hand_detected=bool(left_hand),
        left_hand_landmarks=left_hand or [],
        upper_body=build_upper_body_skeleton(joints),
        normalized=True,
    )


def test_pointing_gesture_detected_and_counted_once() -> None:
    cfg = FeatureConfig()
    frames = []
    # Rest 0.5s, straight extended arm + index pointing for 0.8s, rest 0.5s at 15 FPS
    for i in range(27):
        t = i / 15.0
        if 8 <= i <= 19:
            frame = _make_gesture_frame(
                i,
                t,
                le_xy=(0.70, -0.30),
                lw_xy=(1.10, -0.30),  # distance 0.80 >= 0.70, straightness = 1.0
                left_hand=_make_hand(pointing=True),
            )
        else:
            frame = _make_gesture_frame(i, t, le_xy=(0.35, 0.0), lw_xy=(0.35, 0.30))
        frames.append(frame)

    res = extract_gesture_and_posture_indicators(frames, cfg)
    assert res["pointing_count"] == pytest.approx(1.0)
    assert res["waving_count"] == pytest.approx(0.0)
    assert res["showing_count"] == pytest.approx(0.0)
    assert res["total_gesture_count"] == pytest.approx(1.0)
    assert res["pointing_duration_ratio"] is not None and res["pointing_duration_ratio"] > 0.2


def test_waving_gesture_detected() -> None:
    cfg = FeatureConfig()
    fps = 15.0
    frames = []
    # Elevated wrist oscillating laterally at 2.0 Hz for 1.5s -> 3 cycles
    for i in range(24):
        t = i / fps
        wx = 0.45 + 0.15 * math.sin(2.0 * math.pi * 2.0 * t)
        frames.append(
            _make_gesture_frame(
                i,
                t,
                le_xy=(0.45, -0.25),
                lw_xy=(wx, -0.55),  # above shoulder y=-0.3
                left_hand=_make_hand(open_hand=True),
            )
        )

    res = extract_gesture_and_posture_indicators(frames, cfg)
    assert res["waving_count"] == pytest.approx(1.0)
    assert res["pointing_count"] == pytest.approx(0.0)
    assert res["showing_count"] == pytest.approx(0.0)


def test_showing_gesture_detected_and_empty_handled() -> None:
    cfg = FeatureConfig()
    # Steady wrist genuinely elevated ABOVE shoulder (y=-0.48 vs shoulder y=-0.30 -> +0.18 >= 0.15)
    frames = [
        _make_gesture_frame(
            i,
            i / 15.0,
            le_xy=(0.35, -0.05),
            lw_xy=(0.10, -0.48),
            left_hand=_make_hand(open_hand=False),
        )
        for i in range(18)
    ]
    res = extract_gesture_and_posture_indicators(frames, cfg)
    assert res["showing_count"] == pytest.approx(1.0)
    assert res["pointing_count"] == pytest.approx(0.0)
    assert res["waving_count"] == pytest.approx(0.0)

    empty_res = extract_gesture_and_posture_indicators([], cfg)
    assert empty_res["total_gesture_count"] is None
    assert empty_res["valid_gesture_frame_ratio"] == 0.0


def test_wrist_elevation_sign_convention_both_sides_neutral_and_missing() -> None:
    """Task 4 regression: y-down coords — wrists BELOW/LEVEL with shoulder must not count as elevated."""
    from asdinsight.features.gestures import wrist_elevation_above_shoulder

    cfg = FeatureConfig(showing_min_wrist_elevation_ratio=0.15)
    sh = LandmarkPoint(x=0.3, y=-0.30)
    assert wrist_elevation_above_shoulder(LandmarkPoint(x=0.3, y=-0.50), sh) == pytest.approx(0.20)
    assert wrist_elevation_above_shoulder(LandmarkPoint(x=0.3, y=-0.30), sh) == pytest.approx(0.0)
    assert wrist_elevation_above_shoulder(LandmarkPoint(x=0.3, y=-0.10), sh) == pytest.approx(-0.20)

    # 1. Wrist BELOW shoulder (-0.25 vs -0.30) must NOT trigger showing
    below_frames = [
        _make_gesture_frame(i, i / 15.0, le_xy=(0.35, -0.05), lw_xy=(0.10, -0.25))
        for i in range(18)
    ]
    assert extract_gesture_and_posture_indicators(below_frames, cfg)["showing_count"] == pytest.approx(0.0)

    # 2. Neutral hanging arms (wrist at +0.30) must trigger zero gestures
    neutral_frames = [
        _make_gesture_frame(i, i / 15.0, le_xy=(0.35, 0.0), lw_xy=(0.35, 0.30))
        for i in range(24)
    ]
    neu_res = extract_gesture_and_posture_indicators(neutral_frames, cfg)
    assert neu_res["total_gesture_count"] == pytest.approx(0.0)

    # 3. Right wrist elevated ABOVE right shoulder triggers showing; missing shoulders/wrists safe
    right_frames = []
    for i in range(18):
        joints = {
            "head": LandmarkPoint(x=0.0, y=-0.6, visibility=0.95),
            "left_shoulder": LandmarkPoint(x=0.3, y=-0.3, visibility=0.95),
            "right_shoulder": LandmarkPoint(x=-0.3, y=-0.3, visibility=0.95),
            "left_elbow": LandmarkPoint(x=0.35, y=0.0, visibility=0.95),
            "right_elbow": LandmarkPoint(x=-0.35, y=-0.1, visibility=0.95),
            "left_wrist": LandmarkPoint(x=0.35, y=0.3, visibility=0.95),
            "right_wrist": LandmarkPoint(x=-0.10, y=-0.50, visibility=0.95),  # +0.20 above shoulder
        }
        right_frames.append(
            FrameLandmarks(
                frame_index=i,
                timestamp_sec=i / 15.0,
                subject_detected=True,
                pose_detected=True,
                upper_body=build_upper_body_skeleton(joints),
                normalized=True,
            )
        )
    assert extract_gesture_and_posture_indicators(right_frames, cfg)["showing_count"] == pytest.approx(1.0)

    # 4. Missing wrist & shoulder landmarks yield 0 counts without crashing
    missing_frames = [
        FrameLandmarks(
            frame_index=i,
            timestamp_sec=i / 15.0,
            subject_detected=True,
            pose_detected=True,
            upper_body=build_upper_body_skeleton({"head": LandmarkPoint(x=0.0, y=-0.5)}),
            normalized=True,
        )
        for i in range(18)
    ]
    miss_res = extract_gesture_and_posture_indicators(missing_frames, cfg)
    assert miss_res["total_gesture_count"] == pytest.approx(0.0)
