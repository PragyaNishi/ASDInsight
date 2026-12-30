"""Synthetic cross-domain compatibility verification tests for `common_pose_features_v1`.

STRICT HONESTY NOTICE:
All inputs in this file are SYNTHETIC skeleton fixtures. Passing these tests establishes
SOFTWARE & MATHEMATICAL invariance/parity only — it does NOT establish real-world
ROMP2D-to-MediaPipe equivalence or target-domain classification accuracy.
"""

from __future__ import annotations

import numpy as np

from asdinsight.data.mediapipe_activity_dataset import (
    MEDIAPIPE_POSE33_LANDMARK_NAMES,
    RawMediaPipePoseSequence,
)
from asdinsight.data.temporal_mmasd import CANONICAL_JOINT_NAMES
from asdinsight.features.common_pose_features import (
    COMMON12_JOINT_NAMES,
    COMMON_POSE_FEATURE_NAMES,
    COMMON_POSE_SCHEMA_VERSION,
    MEDIAPIPE33_TO_COMMON12,
    ROMP2D_CANONICAL15_TO_COMMON12,
    adapt_mediapipe_pose33_to_common12,
    adapt_romp2d_canonical15_to_common12,
    extract_common_pose_features,
)


def _synthetic_common12_px(t_len: int = 40) -> np.ndarray:
    """Create a realistic synthetic 12-joint oscillating skeleton in pixel coordinates (y-down)."""
    t = np.linspace(0.0, 2.0 * np.pi * 2.0, t_len)
    coords = np.zeros((t_len, 12, 2), dtype=np.float64)
    # Base centered around (640, 360), torso length = 160 px
    for i in range(t_len):
        sway = 18.0 * np.sin(t[i])
        clap = 55.0 + 35.0 * np.cos(2.0 * t[i])
        lift = 25.0 * np.sin(2.0 * t[i])
        coords[i] = np.array([
            [640 - 65 + sway, 240],            # L_shoulder
            [640 + 65 + sway, 240],            # R_shoulder
            [640 - 90 + sway, 320],            # L_elbow
            [640 + 90 + sway, 320],            # R_elbow
            [640 - clap + sway, 260 + lift],   # L_wrist
            [640 + clap + sway, 260 + lift],   # R_wrist
            [640 - 45, 400],                   # L_hip
            [640 + 45, 400],                   # R_hip
            [640 - 50, 500],                   # L_knee
            [640 + 50, 500],                   # R_knee
            [640 - 52, 600],                   # L_ankle
            [640 + 52, 600],                   # R_ankle
        ], dtype=np.float64)
    return coords


def test_shared_12_joint_mapping_parity_excludes_head_and_feet() -> None:
    assert len(COMMON12_JOINT_NAMES) == 12
    for name in ("head", "nose", "left_foot", "right_foot", "left_foot_index", "right_foot_index"):
        assert name not in COMMON12_JOINT_NAMES
    for j, name in enumerate(COMMON12_JOINT_NAMES):
        assert CANONICAL_JOINT_NAMES[ROMP2D_CANONICAL15_TO_COMMON12[j]] == name
        assert MEDIAPIPE_POSE33_LANDMARK_NAMES[MEDIAPIPE33_TO_COMMON12[j]] == name


def test_romp2d_and_mediapipe_adapters_exact_schema_and_value_parity() -> None:
    c12 = _synthetic_common12_px(40)
    w, h = 1280, 720
    # Build matching ROMP2D (T, 15, 2)
    r15 = np.full((40, 15, 2), 999.0, dtype=np.float64)
    rm15 = np.ones((40, 15), dtype=np.float32)
    for j, idx in enumerate(ROMP2D_CANONICAL15_TO_COMMON12):
        r15[:, idx, :] = c12[:, j, :]
    # Build matching MediaPipe RawMediaPipePoseSequence (normalized [0,1]!)
    mp33 = np.full((40, 33, 3), np.nan, dtype=np.float32)
    mpm33 = np.zeros((40, 33), dtype=np.float32)
    for j, idx in enumerate(MEDIAPIPE33_TO_COMMON12):
        mp33[:, idx, 0] = c12[:, j, 0] / w
        mp33[:, idx, 1] = c12[:, j, 1] / h
        mp33[:, idx, 2] = 0.0
        mpm33[:, idx] = 1.0
    raw_mp = RawMediaPipePoseSequence(
        clip_id="syn_01", subject_id="SYN01", session_id="S01", activity_label="arm_swing_as",
        label_index=0, frame_width=w, frame_height=h, source_fps_hz=30.0,
        frame_indices=np.arange(40, dtype=np.int32),
        timestamps_sec=np.arange(40, dtype=np.float64) / 30.0,
        landmarks_norm_xyz=mp33, visibility=mpm33, presence=mpm33,
        valid_mask_33=mpm33, pose_detected_flags=np.ones((40,), dtype=bool),
    )

    rc, rm = adapt_romp2d_canonical15_to_common12(r15, rm15)
    mc, mm = adapt_mediapipe_pose33_to_common12(raw_mp)
    res_r, err_r = extract_common_pose_features(rc, rm, source_modality="romp2d")
    res_m, err_m = extract_common_pose_features(mc, mm, source_modality="mediapipe_pose33")
    assert err_r is None and err_m is None and res_r is not None and res_m is not None
    assert res_r.schema_version == COMMON_POSE_SCHEMA_VERSION
    assert list(res_r.features.keys()) == list(COMMON_POSE_FEATURE_NAMES)
    assert list(res_m.features.keys()) == list(COMMON_POSE_FEATURE_NAMES)
    assert res_r.vector.shape == (102,)
    assert np.all(np.isfinite(res_r.vector)) and np.all(np.isfinite(res_m.vector))
    assert np.allclose(res_r.vector, res_m.vector, atol=1e-4, rtol=1e-4)


def test_translation_uniform_scale_and_aspect_ratio_invariance() -> None:
    c12 = _synthetic_common12_px(40)
    m12 = np.ones((40, 12), dtype=np.float32)
    base, err = extract_common_pose_features(c12, m12, source_modality="synthetic")
    assert err is None and base is not None

    # Translation invariance
    trans, _ = extract_common_pose_features(c12 + np.array([[[215.0, -140.0]]]), m12)
    assert trans is not None and np.allclose(base.vector, trans.vector, atol=1e-5, rtol=1e-5)

    # Uniform scale invariance
    scaled, _ = extract_common_pose_features(c12 * 1.85, m12)
    assert scaled is not None and np.allclose(base.vector, scaled.vector, atol=1e-4, rtol=1e-4)

    # Non-square aspect ratio invariance via MediaPipe adapter (1920x1080 vs 720x1280)
    def _make_mp(w: int, h: int) -> RawMediaPipePoseSequence:
        mp33 = np.full((40, 33, 3), np.nan, dtype=np.float32)
        mpm33 = np.zeros((40, 33), dtype=np.float32)
        for j, idx in enumerate(MEDIAPIPE33_TO_COMMON12):
            mp33[:, idx, 0] = c12[:, j, 0] / w
            mp33[:, idx, 1] = c12[:, j, 1] / h
            mp33[:, idx, 2] = 0.0
            mpm33[:, idx] = 1.0
        return RawMediaPipePoseSequence(
            clip_id="syn", subject_id="SYN", session_id="S01", activity_label="squat_sq",
            label_index=8, frame_width=w, frame_height=h, source_fps_hz=30.0,
            frame_indices=np.arange(40, dtype=np.int32),
            timestamps_sec=np.arange(40, dtype=np.float64) / 30.0,
            landmarks_norm_xyz=mp33, visibility=mpm33, presence=mpm33,
            valid_mask_33=mpm33, pose_detected_flags=np.ones((40,), dtype=bool),
        )

    r_land, _ = extract_common_pose_features(*adapt_mediapipe_pose33_to_common12(_make_mp(1920, 1080)))
    r_port, _ = extract_common_pose_features(*adapt_mediapipe_pose33_to_common12(_make_mp(720, 1280)))
    assert r_land is not None and r_port is not None
    assert np.allclose(r_land.vector, r_port.vector, atol=1e-4, rtol=1e-4)


def test_mirror_invariance_of_symmetric_features_and_temporal_consistency() -> None:
    c30 = _synthetic_common12_px(30)
    m30 = np.ones((30, 12), dtype=np.float32)
    r30, _ = extract_common_pose_features(c30, m30)
    assert r30 is not None

    # Horizontal mirror + swap L/R anatomical pairs
    mir = c30.copy()
    mir[:, :, 0] = 1280.0 - mir[:, :, 0]
    for li, ri in ((0, 1), (2, 3), (4, 5), (6, 7), (8, 9), (10, 11)):
        mir[:, [li, ri], :] = mir[:, [ri, li], :]
    r_mir, _ = extract_common_pose_features(mir, m30)
    assert r_mir is not None
    for fname in (
        "ang_elbow_lr_mean", "ang_knee_lr_mean", "ang_hip_lr_mean",
        "ang_elbow_asym_mean", "ang_knee_asym_mean", "ang_hip_asym_mean",
        "inter_wrist_torso_mean", "bilateral_wrist_energy_asym_frac",
        "sh_sway_x_torso_std", "inter_wrist_dist_dom_cyc",
    ):
        assert np.isclose(r30.features[fname], r_mir.features[fname], atol=1e-4), fname

    # Temporal consistency: 30 vs 60 frames of identical harmonic trajectory
    c60 = _synthetic_common12_px(60)
    r60, _ = extract_common_pose_features(c60, np.ones((60, 12), dtype=np.float32))
    assert r60 is not None
    for fname in ("ang_elbow_lr_mean", "inter_wrist_torso_mean", "inter_wrist_dist_dom_cyc", "wrist_above_sh_frac"):
        assert np.isclose(r30.features[fname], r60.features[fname], atol=0.05), (fname, r30.features[fname], r60.features[fname])


def test_missing_landmarks_and_scale_unreliable_rejection() -> None:
    c12 = _synthetic_common12_px(30)
    m12 = np.ones((30, 12), dtype=np.float32)
    # Short gap (2 frames) still succeeds
    m_gap = m12.copy()
    m_gap[10:12, 4] = 0.0
    res_gap, err_gap = extract_common_pose_features(c12, m_gap)
    assert err_gap is None and res_gap is not None and np.all(np.isfinite(res_gap.vector))

    # Collapsed torso frames trigger explicit `scale_unreliable`
    m_no_hip = m12.copy()
    m_no_hip[:, 6:8] = 0.0
    res_bad, err_bad = extract_common_pose_features(c12, m_no_hip)
    assert res_bad is None and err_bad == "scale_unreliable"

    # Too few frames trigger explicit `too_few_frames`
    res_short, err_short = extract_common_pose_features(c12[:5], m12[:5])
    assert res_short is None and err_short == "too_few_frames"
