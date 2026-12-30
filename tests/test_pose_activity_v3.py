"""Synthetic unit tests for the isolated pose_activity_v3.0.0 full-body pipeline.

NOTE: Synthetic software verification ONLY — does NOT establish real-person validation or clinical accuracy.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from pydantic import ValidationError

from asdinsight.features.pose_activity_v3 import (
    FULL_BODY_JOINT_NAMES_V3,
    MEDIAPIPE33_TO_V3_INDEX,
    POSE_ACTIVITY_V3_FEATURE_NAMES,
    POSE_ACTIVITY_V3_SCHEMA_VERSION,
    SMPL24_TO_V3_INDEX,
    FullBodyFrameV3,
    PreprocessingSpecV3,
    extract_pose_activity_v3_features,
    from_mediapipe_pose33,
    from_romp_smpl24,
)


def _standing_joints() -> dict[str, tuple[float, float] | None]:
    # Image y-down coordinates; torso length = 1.0 (shoulders at y=0, hips at y=1.0)
    return {
        "head": (0.0, -0.35),
        "left_shoulder": (0.35, 0.0),
        "right_shoulder": (-0.35, 0.0),
        "left_elbow": (0.42, 0.45),
        "right_elbow": (-0.42, 0.45),
        "left_wrist": (0.45, 0.90),
        "right_wrist": (-0.45, 0.90),
        "left_hip": (0.18, 1.0),
        "right_hip": (-0.18, 1.0),
        "left_knee": (0.18, 1.75),
        "right_knee": (-0.18, 1.75),
        "left_ankle": (0.18, 2.50),
        "right_ankle": (-0.18, 2.50),
        "left_foot": (0.28, 2.65),
        "right_foot": (-0.28, 2.65),
    }


def _make_clip(
    duration_sec: float = 5.0,
    fps: float = 30.0,
    modifier=None,
) -> list[FullBodyFrameV3]:
    n = int(round(duration_sec * fps))
    frames: list[FullBodyFrameV3] = []
    for i in range(n):
        t = i / fps
        j = dict(_standing_joints())
        if modifier is not None:
            modifier(i, t, j)
        frames.append(
            FullBodyFrameV3(
                frame_index=i,
                timestamp_sec=t,
                joints=j,  # type: ignore[arg-type]
                source_backend="synthetic",
            )
        )
    return frames


def test_schema_integrity_explicit_fps_and_backend_mappings() -> None:
    with pytest.raises(ValidationError):
        PreprocessingSpecV3()  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        PreprocessingSpecV3(source_fps_hz=30.0, target_fs_hz=10.0, antialias_cutoff_hz=6.0)
    with pytest.raises(ValidationError):
        PreprocessingSpecV3(source_fps_hz=30.0, near_zero_std_tol=1e-2, near_zero_var_tol=1e-12)

    assert POSE_ACTIVITY_V3_SCHEMA_VERSION == "3.0.0"
    assert len(POSE_ACTIVITY_V3_FEATURE_NAMES) == 24
    assert len(FULL_BODY_JOINT_NAMES_V3) == 15
    assert set(SMPL24_TO_V3_INDEX.keys()) == set(FULL_BODY_JOINT_NAMES_V3)
    assert set(MEDIAPIPE33_TO_V3_INDEX.keys()) == set(FULL_BODY_JOINT_NAMES_V3)

    # SMPL-24 converter treats (0, 0) & NaN as missing (never fabricates)
    arr = np.ones((24, 2), dtype=np.float32) * 100.0
    arr[4] = [0.0, 0.0]         # left_knee missing
    arr[5] = [np.nan, 120.0]    # right_knee invalid
    fr_smpl = from_romp_smpl24(arr, frame_index=0, timestamp_sec=0.0)
    assert fr_smpl.joints["left_knee"] is None
    assert fr_smpl.joints["right_knee"] is None
    assert fr_smpl.joints["left_ankle"] == (100.0, 100.0)

    # MediaPipe Pose 33 converter applies visibility threshold & ear->eye->nose head fallback
    mp_lms = [{"x": 0.5, "y": 0.5, "visibility": 0.95} for _ in range(33)]
    mp_lms[7] = {"x": 0.4, "y": 0.1, "visibility": 0.1}  # occluded ear
    mp_lms[2] = {"x": 0.45, "y": 0.12, "visibility": 0.9}
    mp_lms[5] = {"x": 0.55, "y": 0.12, "visibility": 0.9}
    mp_lms[25] = {"x": 0.4, "y": 0.7, "visibility": 0.2}  # occluded left knee
    fr_mp = from_mediapipe_pose33(mp_lms, frame_index=0, timestamp_sec=0.0, min_visibility=0.5)
    assert fr_mp.joints["head"] == pytest.approx((0.5, 0.12))
    assert fr_mp.joints["left_knee"] is None


def test_static_upright_skeleton_returns_exact_geometry_and_zeros() -> None:
    res = extract_pose_activity_v3_features(_make_clip(5.0, 30.0), PreprocessingSpecV3(source_fps_hz=30.0))
    assert res.success is True and res.status == "ok"
    f = res.features
    assert list(f.to_ordered_dict().keys()) == list(POSE_ACTIVITY_V3_FEATURE_NAMES)
    assert f.knee_angle_mean_deg is not None and math.isclose(f.knee_angle_mean_deg, 180.0, abs_tol=1e-3)
    assert f.knee_angle_asymmetry_deg is not None and math.isclose(f.knee_angle_asymmetry_deg, 0.0, abs_tol=1e-6)
    # Exact interior angle for shoulder=(0.35,0), hip=(0.18,1.0), knee=(0.18,1.75):
    expected_hip_deg = 180.0 - math.degrees(math.atan2(0.35 - 0.18, 1.0))
    assert f.hip_angle_mean_deg is not None and math.isclose(f.hip_angle_mean_deg, expected_hip_deg, abs_tol=1e-3)
    assert f.trunk_inclination_mean_deg is not None and math.isclose(f.trunk_inclination_mean_deg, 0.0, abs_tol=1e-3)
    assert f.ankle_elevation_asymmetry_ratio is not None and math.isclose(f.ankle_elevation_asymmetry_ratio, 0.0, abs_tol=1e-12)
    assert f.pelvis_sway_rms_x is not None and math.isclose(f.pelvis_sway_rms_x, 0.0, abs_tol=1e-12)
    assert f.head_above_pelvis_sway_rms is not None and math.isclose(f.head_above_pelvis_sway_rms, 0.0, abs_tol=1e-12)
    assert f.upper_body_energy is not None and math.isclose(f.upper_body_energy, 0.0, abs_tol=1e-24)
    assert f.lower_body_energy is not None and math.isclose(f.lower_body_energy, 0.0, abs_tol=1e-24)
    assert f.whole_body_energy is not None and math.isclose(f.whole_body_energy, 0.0, abs_tol=1e-24)
    assert f.upper_to_total_energy_fraction == 0.0
    assert f.bilateral_wrist_speed_corr == 0.0
    assert f.bilateral_knee_speed_corr == 0.0
    assert f.upper_lower_speed_corr == 0.0
    assert f.dominant_wrist_freq_hz == 0.0
    assert f.dominant_pelvis_freq_hz == 0.0


def test_dynamic_squat_vs_arm_only_and_tree_pose_asymmetry() -> None:
    # 1. Dynamic squat (0.5 Hz pelvis drop + knee bend)
    def _squat(_i: int, t: float, j: dict) -> None:
        drop = 0.25 * (1.0 - math.cos(2.0 * math.pi * 0.5 * t))
        j["left_hip"] = (0.18, 1.0 + drop)
        j["right_hip"] = (-0.18, 1.0 + drop)
        j["left_shoulder"] = (0.35, 0.0 + drop)
        j["right_shoulder"] = (-0.35, 0.0 + drop)
        j["head"] = (0.0, -0.35 + drop)
        j["left_knee"] = (0.18 + 0.35 * drop, 1.75)
        j["right_knee"] = (-0.18 - 0.35 * drop, 1.75)

    r_sq = extract_pose_activity_v3_features(_make_clip(6.0, 15.0, _squat), PreprocessingSpecV3(source_fps_hz=15.0))
    assert r_sq.features.knee_angle_min_deg is not None and r_sq.features.knee_angle_min_deg < 155.0
    assert r_sq.features.pelvis_height_ratio_std is not None and r_sq.features.pelvis_height_ratio_std > 0.1
    assert r_sq.features.lower_body_energy is not None and r_sq.features.lower_body_energy > 0.01
    assert r_sq.features.dominant_pelvis_freq_hz is not None and abs(r_sq.features.dominant_pelvis_freq_hz - 0.5) < 0.18
    assert r_sq.features.bilateral_knee_speed_corr is not None and r_sq.features.bilateral_knee_speed_corr > 0.99

    # 2. Arm-only shaking (2.0 Hz wrists, stationary legs) -> upper_to_total_energy_fraction == 1.0
    def _arms(_i: int, t: float, j: dict) -> None:
        dy = 0.20 * math.sin(2.0 * math.pi * 2.0 * t)
        j["left_wrist"] = (0.45, 0.90 + dy)
        j["right_wrist"] = (-0.45, 0.90 + dy)

    r_arm = extract_pose_activity_v3_features(_make_clip(5.0, 15.0, _arms), PreprocessingSpecV3(source_fps_hz=15.0))
    assert r_arm.features.upper_to_total_energy_fraction == 1.0
    assert r_arm.features.lower_body_energy == 0.0
    assert r_arm.features.upper_lower_speed_corr is None  # one moving, one static -> None!
    assert r_arm.features.dominant_wrist_freq_hz is not None and abs(r_arm.features.dominant_wrist_freq_hz - 2.0) < 0.18

    # 3. Tree pose asymmetry (left knee bent & ankle lifted, right leg straight)
    def _tree(_i: int, _t: float, j: dict) -> None:
        j["left_knee"] = (0.55, 1.45)
        j["left_ankle"] = (0.18, 1.85)
        j["left_foot"] = (0.18, 1.98)

    r_tree = extract_pose_activity_v3_features(_make_clip(4.0, 15.0, _tree), PreprocessingSpecV3(source_fps_hz=15.0))
    assert r_tree.features.knee_angle_asymmetry_deg is not None and r_tree.features.knee_angle_asymmetry_deg > 40.0
    assert r_tree.features.ankle_elevation_asymmetry_ratio is not None and r_tree.features.ankle_elevation_asymmetry_ratio > 0.5


def test_crouching_and_sideways_postures_retained_without_mnar_drop() -> None:
    # Sideways/oblique view: shoulders collapsed near x=0 (tl/sw >> 3.5), torso intact -> RETAINED with flag!
    def _sideways(_i: int, _t: float, j: dict) -> None:
        j["left_shoulder"] = (0.02, 0.0)
        j["right_shoulder"] = (-0.02, 0.0)
        j["left_hip"] = (0.02, 1.0)
        j["right_hip"] = (-0.02, 1.0)

    r_side = extract_pose_activity_v3_features(_make_clip(4.0, 15.0, _sideways), PreprocessingSpecV3(source_fps_hz=15.0))
    assert r_side.status == "ok"
    assert r_side.scale_estimate.is_oblique_view is True
    assert any("Oblique" in w for w in r_side.warnings)

    # Forward-leaning crouch (frog-like): low hip & knee angles, inclined trunk -> RETAINED with status ok!
    def _crouch(_i: int, _t: float, j: dict) -> None:
        j["left_shoulder"] = (0.35, 0.40)
        j["right_shoulder"] = (-0.35, 0.40)
        j["head"] = (0.0, 0.15)
        j["left_hip"] = (0.20, 1.0)
        j["right_hip"] = (-0.20, 1.0)
        j["left_knee"] = (0.55, 1.25)
        j["right_knee"] = (-0.55, 1.25)

    r_cr = extract_pose_activity_v3_features(_make_clip(4.0, 15.0, _crouch), PreprocessingSpecV3(source_fps_hz=15.0))
    assert r_cr.status == "ok"
    assert r_cr.features.knee_angle_mean_deg is not None and r_cr.features.knee_angle_mean_deg < 120.0
    assert r_cr.features.hip_angle_mean_deg is not None and r_cr.features.hip_angle_mean_deg < 150.0


def test_missing_joints_invalid_coords_gaps_fps_and_determinism() -> None:
    # 1. Occluded lower body returns None for lower-body angles/energy while upper-body remains valid
    def _no_legs(_i: int, _t: float, j: dict) -> None:
        for k in ("left_knee", "right_knee", "left_ankle", "right_ankle", "left_foot", "right_foot"):
            j[k] = None

    r_nl = extract_pose_activity_v3_features(_make_clip(4.0, 15.0, _no_legs), PreprocessingSpecV3(source_fps_hz=15.0))
    assert r_nl.status == "ok"
    assert r_nl.features.knee_angle_mean_deg is None
    assert r_nl.features.ankle_angle_mean_deg is None
    assert r_nl.features.lower_body_energy is None
    assert r_nl.features.upper_to_total_energy_fraction is None
    assert r_nl.features.pelvis_sway_rms_x is None
    assert r_nl.features.upper_body_energy is not None and math.isclose(r_nl.features.upper_body_energy, 0.0, abs_tol=1e-24)

    # 2. Invalid non-finite coordinates rejected by schema
    with pytest.raises(ValidationError, match="non-finite"):
        FullBodyFrameV3(frame_index=0, timestamp_sec=0.0, joints={"head": (float("nan"), 0.0)})

    # 3. Timestamp mismatch vs explicit FPS rejected
    with pytest.raises(ValueError, match="disagrees with source_fps_hz"):
        extract_pose_activity_v3_features(_make_clip(3.0, 60.0), PreprocessingSpecV3(source_fps_hz=30.0))

    # 4. Omitted frames within max_gap_sec regridded cleanly with warning
    omitted = [fr for i, fr in enumerate(_make_clip(4.0, 30.0)) if i not in (30, 31, 32)]
    r_om = extract_pose_activity_v3_features(omitted, PreprocessingSpecV3(source_fps_hz=30.0))
    assert r_om.status == "ok" and r_om.regridded_segments > 0

    # 5. Long gap splits segments cleanly without bridging (> 0.20s)
    def _long_gap(_i: int, t: float, j: dict) -> None:
        if 2.0 <= t < 3.0:
            j["left_wrist"] = None
            j["right_wrist"] = None

    r_lg = extract_pose_activity_v3_features(_make_clip(5.0, 15.0, _long_gap), PreprocessingSpecV3(source_fps_hz=15.0))
    assert r_lg.features.dominant_wrist_freq_hz is None  # two 2.0s segments < 3.0s

    # 6. Deterministic repeated execution
    c = _make_clip(5.0, 30.0)
    r1 = extract_pose_activity_v3_features(c, PreprocessingSpecV3(source_fps_hz=30.0))
    r2 = extract_pose_activity_v3_features(c, PreprocessingSpecV3(source_fps_hz=30.0))
    assert r1.features.to_ordered_dict() == r2.features.to_ordered_dict()
