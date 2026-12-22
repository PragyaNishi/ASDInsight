"""Unit tests for coordinate/torso normalization, interpolation, and temporal smoothing."""

from __future__ import annotations

import pytest

from asdinsight.landmarks.normalizer import (
    interpolate_missing_landmarks,
    normalize_frame_landmarks,
    normalize_landmark_sequence,
    smooth_landmark_sequence,
)
from asdinsight.landmarks.skeleton import build_upper_body_skeleton
from asdinsight.schemas import FrameLandmarks, LandmarkPoint


def _build_frame(
    idx: int,
    *,
    offset_x: float = 0.5,
    offset_y: float = 0.5,
    scale: float = 1.0,
    wrist_dx: float = 0.25,
    include_wrist: bool = True,
) -> FrameLandmarks:
    joints = {
        "head": LandmarkPoint(x=offset_x, y=offset_y - 0.35 * scale, visibility=0.95),
        "left_shoulder": LandmarkPoint(
            x=offset_x + 0.15 * scale, y=offset_y - 0.20 * scale, visibility=0.95
        ),
        "right_shoulder": LandmarkPoint(
            x=offset_x - 0.15 * scale, y=offset_y - 0.20 * scale, visibility=0.95
        ),
        "left_elbow": LandmarkPoint(
            x=offset_x + 0.20 * scale, y=offset_y, visibility=0.90
        ),
        "right_elbow": LandmarkPoint(
            x=offset_x - 0.20 * scale, y=offset_y, visibility=0.90
        ),
        "left_wrist": (
            LandmarkPoint(x=offset_x + wrist_dx * scale, y=offset_y + 0.10 * scale, visibility=0.9)
            if include_wrist
            else None
        ),
        "right_wrist": LandmarkPoint(
            x=offset_x - wrist_dx * scale, y=offset_y + 0.10 * scale, visibility=0.9
        ),
        "left_hip": LandmarkPoint(
            x=offset_x + 0.10 * scale, y=offset_y + 0.20 * scale, visibility=0.95
        ),
        "right_hip": LandmarkPoint(
            x=offset_x - 0.10 * scale, y=offset_y + 0.20 * scale, visibility=0.95
        ),
    }
    skel = build_upper_body_skeleton(joints, source_format="mediapipe_pose")
    return FrameLandmarks(
        frame_index=idx,
        timestamp_sec=idx / 15.0,
        subject_detected=True,
        pose_detected=True,
        upper_body=skel,
    )


def test_coordinate_and_torso_normalization_invariance() -> None:
    frame_small = _build_frame(0, offset_x=0.30, offset_y=0.40, scale=0.5)
    frame_large = _build_frame(1, offset_x=0.70, offset_y=0.60, scale=1.25)

    norm_a = normalize_frame_landmarks(frame_small)
    norm_b = normalize_frame_landmarks(frame_large)

    assert norm_a.normalized is True
    assert norm_a.upper_body is not None and norm_b.upper_body is not None
    assert norm_a.upper_body.torso_center is not None
    assert norm_a.upper_body.torso_center.x == pytest.approx(0.0, abs=1e-6)
    assert norm_a.upper_body.torso_center.y == pytest.approx(0.0, abs=1e-6)
    assert norm_a.upper_body.torso_length == pytest.approx(1.0, abs=1e-6)

    lw_a = norm_a.upper_body.joints["left_wrist"]
    lw_b = norm_b.upper_body.joints["left_wrist"]
    assert lw_a is not None and lw_b is not None
    assert lw_a.x == pytest.approx(lw_b.x, abs=1e-6)
    assert lw_a.y == pytest.approx(lw_b.y, abs=1e-6)


def test_face_only_interocular_normalization_fallback() -> None:
    face_pts = [LandmarkPoint(x=0.5, y=0.5) for _ in range(468)]
    face_pts[33] = LandmarkPoint(x=0.40, y=0.50)   # right eye outer
    face_pts[263] = LandmarkPoint(x=0.60, y=0.50)  # left eye outer
    face_pts[1] = LandmarkPoint(x=0.50, y=0.55)    # nose tip

    frame = FrameLandmarks(
        frame_index=0,
        timestamp_sec=0.0,
        subject_detected=True,
        face_detected=True,
        face_landmarks=face_pts,
    )
    norm = normalize_frame_landmarks(frame)
    assert norm.normalized is True
    assert norm.torso_scale == pytest.approx(0.20)
    assert norm.face_landmarks[33].x == pytest.approx(-0.5)
    assert norm.face_landmarks[263].x == pytest.approx(0.5)


def test_missing_landmark_short_gap_interpolation_and_long_gap_preservation() -> None:
    # Short 1-frame dropout at index 1 should be interpolated.
    short_seq = [
        _build_frame(0, wrist_dx=0.20, include_wrist=True),
        _build_frame(1, include_wrist=False),
        _build_frame(2, wrist_dx=0.40, include_wrist=True),
    ]
    interp_short = interpolate_missing_landmarks(short_seq, max_gap_frames=2)
    assert interp_short[1].is_interpolated is True
    assert interp_short[1].upper_body is not None
    lw_mid = interp_short[1].upper_body.joints["left_wrist"]
    assert lw_mid is not None
    assert lw_mid.x == pytest.approx(0.5 + 0.30, abs=1e-6)

    # Long 4-frame dropout exceeds max_gap_frames=2 and must remain None.
    long_seq = [
        _build_frame(0, wrist_dx=0.20, include_wrist=True),
        _build_frame(1, include_wrist=False),
        _build_frame(2, include_wrist=False),
        _build_frame(3, include_wrist=False),
        _build_frame(4, include_wrist=False),
        _build_frame(5, wrist_dx=0.40, include_wrist=True),
    ]
    interp_long = interpolate_missing_landmarks(long_seq, max_gap_frames=2)
    assert interp_long[2].upper_body is not None
    assert interp_long[2].upper_body.joints["left_wrist"] is None


def test_temporal_smoothing_reduces_jitter_and_preserves_timestamps() -> None:
    # Oscillating wrist jitter around x=0.70
    frames = [
        normalize_frame_landmarks(_build_frame(i, wrist_dx=0.20 + (0.08 if i % 2 == 1 else -0.08)))
        for i in range(6)
    ]
    raw_xs = [f.upper_body.joints["left_wrist"].x for f in frames]  # type: ignore[union-attr]
    raw_span = max(raw_xs) - min(raw_xs)

    smoothed = smooth_landmark_sequence(frames, method="ema", alpha=0.4)
    smooth_xs = [f.upper_body.joints["left_wrist"].x for f in smoothed]  # type: ignore[union-attr]
    smooth_span = max(smooth_xs[1:]) - min(smooth_xs[1:])

    assert smooth_span < raw_span
    assert [f.frame_index for f in smoothed] == [f.frame_index for f in frames]
    assert [f.timestamp_sec for f in smoothed] == [f.timestamp_sec for f in frames]
    assert all(f.is_smoothed for f in smoothed)


def test_normalize_landmark_sequence_prevents_pixel_jump_when_torso_occluded() -> None:
    # Pixel-scale frames (~120 px torso): frame 1 loses shoulders & hips (torso_center=None)
    # while wrist remains at pixel x=430 -> must use clip fallback anchor & median scale!
    f0 = _build_frame(0, offset_x=400.0, offset_y=200.0, scale=300.0, wrist_dx=0.10)
    f1_joints = {
        "head": None,
        "left_shoulder": None,
        "right_shoulder": None,
        "left_elbow": None,
        "right_elbow": None,
        "left_wrist": LandmarkPoint(x=430.0, y=230.0, visibility=0.9),
        "right_wrist": None,
        "left_hip": None,
        "right_hip": None,
    }
    f1 = FrameLandmarks(
        frame_index=1,
        timestamp_sec=1 / 15.0,
        subject_detected=True,
        pose_detected=True,
        upper_body=build_upper_body_skeleton(f1_joints, source_format="mediapipe_pose"),
    )
    f2 = _build_frame(2, offset_x=400.0, offset_y=200.0, scale=300.0, wrist_dx=0.10)

    norm_seq = normalize_landmark_sequence([f0, f1, f2])
    assert all(f.normalized for f in norm_seq)
    w0 = norm_seq[0].upper_body.joints["left_wrist"]  # type: ignore[union-attr]
    w1 = norm_seq[1].upper_body.joints["left_wrist"]  # type: ignore[union-attr]
    assert w0 is not None and w1 is not None
    assert w1.x == pytest.approx(w0.x, abs=1e-6)
    assert w1.y == pytest.approx(w0.y, abs=1e-6)


def test_cross_dataset_shoulder_width_normalization_matches_with_and_without_hips() -> None:
    """Task 5 regression: equivalent skeletons with vs. without hips match under shoulder_width."""
    with_hips = _build_frame(0, offset_x=0.50, offset_y=0.50, scale=1.0, wrist_dx=0.25)
    no_hip_joints = dict(with_hips.upper_body.joints)  # type: ignore[union-attr]
    no_hip_joints["left_hip"] = None
    no_hip_joints["right_hip"] = None
    without_hips = FrameLandmarks(
        frame_index=0,
        timestamp_sec=0.0,
        subject_detected=True,
        pose_detected=True,
        upper_body=build_upper_body_skeleton(no_hip_joints, source_format="kinect_v2"),
    )

    # Under auto mode, provenance honestly distinguishes torso_length vs shoulder_width_fallback
    auto_with = normalize_frame_landmarks(with_hips, strategy="auto")
    auto_without = normalize_frame_landmarks(without_hips, strategy="auto")
    assert auto_with.normalization_method == "torso_length"
    assert auto_without.normalization_method == "shoulder_width_fallback"
    assert auto_with.torso_scale != pytest.approx(auto_without.torso_scale)

    # Under shoulder_width cross-dataset mode, upper-body coordinates are IDENTICAL
    sw_with = normalize_frame_landmarks(with_hips, strategy="shoulder_width")
    sw_without = normalize_frame_landmarks(without_hips, strategy="shoulder_width")
    assert sw_with.normalization_method == "shoulder_width"
    assert sw_without.normalization_method == "shoulder_width"
    assert sw_with.torso_scale == pytest.approx(sw_without.torso_scale, abs=1e-6)
    for joint_name in ("head", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist"):
        pa = sw_with.upper_body.joints[joint_name]  # type: ignore[union-attr]
        pb = sw_without.upper_body.joints[joint_name]  # type: ignore[union-attr]
        assert pa is not None and pb is not None
        assert pa.x == pytest.approx(pb.x, abs=1e-6)
        assert pa.y == pytest.approx(pb.y, abs=1e-6)

    # Missing hips remain None (never fabricated)
    assert sw_without.upper_body.joints["left_hip"] is None  # type: ignore[union-attr]
    assert sw_without.upper_body.joints["right_hip"] is None  # type: ignore[union-attr]

    # Strict torso_length mode refuses to substitute shoulder width when hips are missing
    strict_no_hips = normalize_frame_landmarks(without_hips, strategy="torso_length")
    assert strict_no_hips.normalized is False
    assert strict_no_hips.normalization_method == "unavailable_no_hips"
