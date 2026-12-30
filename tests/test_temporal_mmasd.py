"""Synthetic unit tests for the reusable MMASD ROMP2D temporal skeleton dataset pipeline.

NOTE: Uses SYNTHETIC skeleton sequences ONLY for unit verification — never training evidence.
"""

from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path

import numpy as np
import pytest

from asdinsight.data.temporal_mmasd import (
    CANONICAL_JOINT_NAMES,
    JOINT_ANGLE_NAMES,
    LABEL_TO_INDEX,
    PreprocessConfig,
    apply_channel_scaler,
    build_sequence_from_smpl24_frames,
    fit_channel_scaler,
    load_mmasd_romp2d_sequences,
    preprocess_temporal_sequence,
    summarize_for_classical_baseline,
)


def _synthetic_smpl24_person(scale: float = 100.0, tx: float = 300.0, ty: float = 200.0) -> np.ndarray:
    """Create one upright synthetic SMPL-24 (24, 2) person in y-down pixels."""
    arr = np.ones((24, 2), dtype=np.float32) * 10.0
    # Canonical mapped joints
    pts = {
        15: (0.0, -1.35),   # head
        16: (0.35, -1.0),   # left_shoulder
        17: (-0.35, -1.0),  # right_shoulder
        18: (0.42, -0.55),  # left_elbow
        19: (-0.42, -0.55), # right_elbow
        20: (0.45, -0.10),  # left_wrist
        21: (-0.45, -0.10), # right_wrist
        1: (0.18, 0.0),     # left_hip
        2: (-0.18, 0.0),    # right_hip
        4: (0.18, 0.75),    # left_knee
        5: (-0.18, 0.75),   # right_knee
        7: (0.18, 1.50),    # left_ankle
        8: (-0.18, 1.50),   # right_ankle
        10: (0.28, 1.65),   # left_foot
        11: (-0.28, 1.65),  # right_foot
    }
    for idx, (x, y) in pts.items():
        arr[idx, 0] = tx + scale * x
        arr[idx, 1] = ty + scale * y
    return arr


def _make_clip_frames(n: int = 24, *, scale: float = 100.0, tx: float = 300.0, ty: float = 200.0, sway: float = 0.0) -> list[np.ndarray]:
    out = []
    for t in range(n):
        p = _synthetic_smpl24_person(scale=scale, tx=tx + sway * np.sin(2 * np.pi * t / max(n, 1)), ty=ty)
        out.append(p[None, ...])
    return out


def test_valid_loading_variable_lengths_and_metadata_preservation() -> None:
    cfg = PreprocessConfig(target_length=32, min_raw_frames=10, min_torso_valid_frames=10)
    for raw_len in (12, 32, 95):
        rec, rej = build_sequence_from_smpl24_frames(
            _make_clip_frames(raw_len, sway=15.0),
            clip_id=f"sq_99001_D1_{raw_len:03d}_y",
            activity_label="squat_sq",
            subject_id="99001",
            session_id="D1",
            min_raw_frames=cfg.min_raw_frames,
        )
        assert rej is None and rec is not None
        assert rec.raw_num_frames == raw_len
        assert rec.subject_id == "99001"
        assert rec.session_id == "D1"
        assert rec.activity_label == "squat_sq"
        assert rec.label_index == LABEL_TO_INDEX["squat_sq"]
        assert rec.coords_xy.shape == (raw_len, 15, 2)
        assert rec.valid_mask.shape == (raw_len, 15)

        seq, prej = preprocess_temporal_sequence(rec, config=cfg)
        assert prej is None and seq is not None
        assert seq.coords_xy.shape == (32, 15, 2)
        assert seq.angles_norm is not None and seq.angles_norm.shape == (32, len(JOINT_ANGLE_NAMES))
        assert seq.velocity_xy is not None and seq.velocity_xy.shape == (32, 15, 2)
        # 15*2 coords + 15 mask + 8 angles + 15*2 velocity = 83
        assert seq.features_seq.shape == (32, 83)
        assert seq.subject_id == "99001"
        assert seq.label_index == LABEL_TO_INDEX["squat_sq"]
        summary = summarize_for_classical_baseline(seq)
        # 4*30 coords + 15 mask + 4*8 angles + 3*15 speeds + 3 meta = 215
        assert summary.shape == (215,)


def test_missing_joints_invalid_coords_and_rejections() -> None:
    # 1. Missing joints via (0,0) and NaN are flagged in mask (never fabricated)
    frames = _make_clip_frames(20)
    frames[5][0, 20] = [0.0, 0.0]           # left_wrist origin-zero missing
    frames[5][0, 21] = [np.nan, 100.0]      # right_wrist NaN missing
    rec, rej = build_sequence_from_smpl24_frames(
        frames, clip_id="as_10001_D1_000_y", activity_label="arm_swing_as", subject_id="10001"
    )
    assert rej is None and rec is not None
    lw_i = CANONICAL_JOINT_NAMES.index("left_wrist")
    rw_i = CANONICAL_JOINT_NAMES.index("right_wrist")
    assert rec.valid_mask[5, lw_i] == 0.0 and np.all(np.isnan(rec.coords_xy[5, lw_i]))
    assert rec.valid_mask[5, rw_i] == 0.0 and np.all(np.isnan(rec.coords_xy[5, rw_i]))
    assert rec.missing_joint_ratio > 0.0

    # 2. Long missing-joint gap is NOT bridged across > max_gap_frames_interp
    frames_gap = _make_clip_frames(30)
    for t in range(10, 20):
        frames_gap[t][0, 20] = [0.0, 0.0]
    rec_g, _ = build_sequence_from_smpl24_frames(
        frames_gap, clip_id="as_10001_D1_001_y", activity_label="arm_swing_as", subject_id="10001"
    )
    assert rec_g is not None
    seq_g, _ = preprocess_temporal_sequence(rec_g, PreprocessConfig(target_length=30, max_gap_frames_interp=2))
    assert seq_g is not None
    assert np.sum(seq_g.valid_mask[11:19, lw_i]) == 0.0

    # 3. Malformed shape, too short, missing subject, unknown label, all invalid
    _, r_shape = build_sequence_from_smpl24_frames(
        [np.zeros((1, 10, 2), dtype=np.float32)] * 12,
        clip_id="x1", activity_label="squat_sq", subject_id="10001",
    )
    assert r_shape is not None and r_shape.reason == "invalid_shape"

    _, r_short = build_sequence_from_smpl24_frames(
        _make_clip_frames(5), clip_id="x2", activity_label="squat_sq", subject_id="10001", min_raw_frames=10
    )
    assert r_short is not None and r_short.reason == "too_few_frames"

    _, r_lbl = build_sequence_from_smpl24_frames(
        _make_clip_frames(12), clip_id="x3", activity_label="unknown_act", subject_id="10001"
    )
    assert r_lbl is not None and r_lbl.reason == "unknown_activity_label"

    _, r_subj = build_sequence_from_smpl24_frames(
        _make_clip_frames(12), clip_id="x4", activity_label="squat_sq", subject_id=""
    )
    assert r_subj is not None and r_subj.reason == "missing_subject_id"

    _, r_zero = build_sequence_from_smpl24_frames(
        [np.zeros((1, 24, 2), dtype=np.float32)] * 12,
        clip_id="x5", activity_label="squat_sq", subject_id="10001",
    )
    assert r_zero is not None and r_zero.reason == "all_joints_invalid"


def test_normalization_invariance_reproducibility_and_train_only_scaler() -> None:
    cfg = PreprocessConfig(target_length=24, min_raw_frames=10, min_torso_valid_frames=10)
    rec1, _ = build_sequence_from_smpl24_frames(
        _make_clip_frames(24, scale=80.0, tx=200.0, ty=150.0),
        clip_id="dr_20001_D1_000_y", activity_label="drumming_dr", subject_id="20001",
    )
    rec2, _ = build_sequence_from_smpl24_frames(
        _make_clip_frames(24, scale=160.0, tx=520.0, ty=380.0),
        clip_id="dr_20001_D1_001_y", activity_label="drumming_dr", subject_id="20001",
    )
    assert rec1 is not None and rec2 is not None
    s1a, _ = preprocess_temporal_sequence(rec1, cfg)
    s1b, _ = preprocess_temporal_sequence(rec1, cfg)
    s2, _ = preprocess_temporal_sequence(rec2, cfg)
    assert s1a is not None and s1b is not None and s2 is not None

    # Exact reproducibility
    assert np.array_equal(s1a.features_seq, s1b.features_seq)
    # Exact translation & uniform-scale invariance!
    assert np.allclose(s1a.coords_xy, s2.coords_xy, atol=1e-5)
    # Pelvis midpoint centered at (0, 0)
    lh_i = CANONICAL_JOINT_NAMES.index("left_hip")
    rh_i = CANONICAL_JOINT_NAMES.index("right_hip")
    pelv_mid = 0.5 * (s1a.coords_xy[:, lh_i, :] + s1a.coords_xy[:, rh_i, :])
    assert np.allclose(pelv_mid, 0.0, atol=1e-5)

    # Train-only scaler is unaffected by extreme validation values
    X = np.stack([s1a.features_seq, s1a.features_seq + 1.0, s1a.features_seq + 9999.0], axis=0)
    m, sd = fit_channel_scaler(X, train_indices=np.array([0, 1]))
    assert np.all(np.abs(m) < 10.0)
    X_scaled = apply_channel_scaler(X[:2], m, sd)
    assert X_scaled.shape == (2, 24, 83)


def test_zip_loader_preserves_source_archive_unchanged(tmp_path: Path) -> None:
    zpath = tmp_path / "synthetic_romp.zip"
    with zipfile.ZipFile(zpath, "w") as z:
        for i, arr in enumerate(_make_clip_frames(14)):
            buf = io.BytesIO()
            np.savez(buf, coordinates=arr)
            z.writestr(f"squat_sq/sq_30001_D2_000_y/{i:08d}.npz", buf.getvalue())
    sha_before = hashlib.sha256(zpath.read_bytes()).hexdigest()
    res = load_mmasd_romp2d_sequences(zpath, config=PreprocessConfig(min_raw_frames=10))
    sha_after = hashlib.sha256(zpath.read_bytes()).hexdigest()
    assert sha_before == sha_after
    assert len(res.records) == 1
    assert len(res.rejected) == 0
    assert res.records[0].subject_id == "30001"
    assert res.records[0].session_id == "D2"
    assert res.records[0].activity_label == "squat_sq"
