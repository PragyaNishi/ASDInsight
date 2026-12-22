"""Unit tests for training-fold-only pose-space augmentation."""

from __future__ import annotations

import pytest

from asdinsight.config import AugmentationConfig
from asdinsight.data.splits import DataLeakageError
from asdinsight.landmarks.skeleton import build_upper_body_skeleton
from asdinsight.models.augmentation import augment_training_records
from asdinsight.schemas import FrameLandmarks, LandmarkPoint, NormalizedSampleRecord


def _make_record(sample_id: str, subject_id: str, num_frames: int = 12) -> NormalizedSampleRecord:
    frames = []
    for i in range(num_frames):
        joints = {
            "head": LandmarkPoint(x=0.0, y=-0.5, visibility=0.95),
            "left_shoulder": LandmarkPoint(x=0.3, y=-0.3, visibility=0.95),
            "right_shoulder": LandmarkPoint(x=-0.3, y=-0.3, visibility=0.95),
            "left_elbow": LandmarkPoint(x=0.35, y=0.0, visibility=0.95),
            "right_elbow": LandmarkPoint(x=-0.35, y=0.0, visibility=0.95),
            "left_wrist": LandmarkPoint(x=0.40, y=0.2, visibility=0.95),
            "right_wrist": LandmarkPoint(x=-0.40, y=0.2, visibility=0.95),
            "left_hip": LandmarkPoint(x=0.2, y=0.4, visibility=0.95),
            "right_hip": LandmarkPoint(x=-0.2, y=0.4, visibility=0.95),
        }
        frames.append(
            FrameLandmarks(
                frame_index=i,
                timestamp_sec=i / 15.0,
                subject_detected=True,
                pose_detected=True,
                upper_body=build_upper_body_skeleton(joints),
                normalized=True,
            )
        )
    return NormalizedSampleRecord(
        sample_id=sample_id,
        dataset_source="MMASD",
        subject_id=subject_id,
        label=1,
        frames=frames,
    )


def test_augmentation_training_only_determinism_and_crop() -> None:
    records = [_make_record("s1_c1", "subj_1"), _make_record("s2_c1", "subj_2")]
    cfg = AugmentationConfig(
        enabled=True,
        copies_per_sample=2,
        jitter_std=0.01,
        scale_min=0.9,
        scale_max=1.1,
        max_rotation_deg=8.0,
        temporal_crop_min_ratio=0.75,
    )

    aug_a = augment_training_records(
        records, train_indices=[0], eval_indices=[1], config=cfg, random_seed=42
    )
    aug_b = augment_training_records(
        records, train_indices=[0], eval_indices=[1], config=cfg, random_seed=42
    )

    assert len(aug_a) == 3  # 1 original + 2 augmented copies
    assert all(r.subject_id == "subj_1" for r in aug_a)
    assert aug_a == aug_b  # Exact seed reproducibility
    assert len(aug_a[1].frames) <= len(records[0].frames)
    assert aug_a[1].frames[0].timestamp_sec == pytest.approx(0.0)


def test_augmentation_rejects_subject_leakage_between_train_and_eval() -> None:
    records = [_make_record("s1_c1", "subj_1"), _make_record("s1_c2", "subj_1")]
    cfg = AugmentationConfig(enabled=True, copies_per_sample=1)
    with pytest.raises(DataLeakageError):
        augment_training_records(records, train_indices=[0], eval_indices=[1], config=cfg)


def test_augmentation_updates_scale_invalidates_stale_euler_and_preserves_missing() -> None:
    """Task 2 regression: geometric transform invalidates stale head_pose_euler & updates torso_scale."""
    rec = _make_record("s1_c1", "subj_1", num_frames=8)
    frames_with_meta = []
    for f in rec.frames:
        joints = dict(f.upper_body.joints)  # type: ignore[union-attr]
        joints["left_wrist"] = None  # missing joint must stay None
        frames_with_meta.append(
            f.model_copy(
                update={
                    "head_pose_euler": {"yaw": 15.0, "pitch": 5.0, "roll": 0.0},
                    "torso_scale": 1.0,
                    "normalization_method": "torso_length",
                    "upper_body": build_upper_body_skeleton(joints),
                }
            )
        )
    rec_meta = rec.model_copy(update={"frames": frames_with_meta})

    # Rotation + jitter must invalidate stale head_pose_euler
    cfg_rot = AugmentationConfig(
        enabled=True, copies_per_sample=1, jitter_std=0.01, scale_min=1.2, scale_max=1.2, max_rotation_deg=10.0, temporal_crop_min_ratio=1.0
    )
    aug_rot = augment_training_records([rec_meta], train_indices=[0], config=cfg_rot, random_seed=7)[1]
    assert aug_rot.subject_id == "subj_1"
    assert aug_rot.dataset_source == "MMASD"
    assert aug_rot.metadata["parent_sample_id"] == "s1_c1"
    assert aug_rot.metadata["parent_subject_id"] == "subj_1"
    assert aug_rot.frames[0].head_pose_euler is None
    assert aug_rot.frames[0].upper_body is not None
    assert aug_rot.frames[0].upper_body.joints["left_wrist"] is None
    assert aug_rot.frames[0].torso_scale == pytest.approx(aug_rot.frames[0].upper_body.torso_length)
    assert aug_rot.frames[0].normalization_method == "torso_length+augmented"

    # Pure isotropic scale (zero rotation, zero jitter) keeps head_pose_euler intact
    cfg_scale_only = AugmentationConfig(
        enabled=True, copies_per_sample=1, jitter_std=0.0, scale_min=1.1, scale_max=1.1, max_rotation_deg=0.0, temporal_crop_min_ratio=1.0
    )
    aug_scale = augment_training_records([rec_meta], train_indices=[0], config=cfg_scale_only, random_seed=7)[1]
    assert aug_scale.frames[0].head_pose_euler == {"yaw": 15.0, "pitch": 5.0, "roll": 0.0}
    assert aug_scale.frames[0].torso_scale == pytest.approx(0.77, abs=1e-4)  # 0.70 * 1.1
