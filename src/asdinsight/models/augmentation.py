"""Training-fold-only pose-space augmentation (jitter, scale, 2D rotation, temporal crop)."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from asdinsight.config import AugmentationConfig
from asdinsight.data.splits import assert_no_subject_leakage
from asdinsight.landmarks.skeleton import build_upper_body_skeleton
from asdinsight.schemas import (
    FrameLandmarks,
    LandmarkPoint,
    NormalizedSampleRecord,
    UpperBodyJointName,
)


def _transform_point(
    pt: LandmarkPoint,
    *,
    scale: float,
    cos_t: float,
    sin_t: float,
    jitter_xyz: np.ndarray,
) -> LandmarkPoint:
    rx = scale * (cos_t * pt.x - sin_t * pt.y) + float(jitter_xyz[0])
    ry = scale * (sin_t * pt.x + cos_t * pt.y) + float(jitter_xyz[1])
    rz = scale * pt.z + float(jitter_xyz[2])
    return LandmarkPoint(
        x=rx,
        y=ry,
        z=rz,
        visibility=pt.visibility,
        presence=pt.presence,
    )


def _transform_point_list(
    points: Sequence[LandmarkPoint],
    *,
    scale: float,
    cos_t: float,
    sin_t: float,
    jitter_std: float,
    rng: np.random.Generator,
) -> list[LandmarkPoint]:
    if not points:
        return []
    noise = (
        rng.normal(0.0, jitter_std, size=(len(points), 3))
        if jitter_std > 0.0
        else np.zeros((len(points), 3), dtype=np.float64)
    )
    return [
        _transform_point(
            pt,
            scale=scale,
            cos_t=cos_t,
            sin_t=sin_t,
            jitter_xyz=noise[idx],
        )
        for idx, pt in enumerate(points)
    ]


def augment_frame_sequence(
    frames: Sequence[FrameLandmarks],
    config: AugmentationConfig,
    rng: np.random.Generator,
) -> list[FrameLandmarks]:
    """Apply stochastic jitter, isotropic scale, 2D rotation, and temporal crop to a frame list."""
    if not frames:
        return []

    n = len(frames)
    # 1. Temporal contiguous crop
    if n >= 5 and config.temporal_crop_min_ratio < 1.0:
        crop_len = max(4, int(round(n * rng.uniform(config.temporal_crop_min_ratio, 1.0))))
        crop_len = min(n, crop_len)
        max_start = n - crop_len
        start_idx = int(rng.integers(0, max_start + 1)) if max_start > 0 else 0
        cropped = frames[start_idx : start_idx + crop_len]
    else:
        cropped = list(frames)

    # 2. Sample spatial transform once per clip to preserve temporal coherence
    scale = float(rng.uniform(config.scale_min, config.scale_max))
    angle_deg = float(rng.uniform(-config.max_rotation_deg, config.max_rotation_deg))
    angle_rad = math.radians(angle_deg)
    cos_t = math.cos(angle_rad)
    sin_t = math.sin(angle_rad)

    t0 = cropped[0].timestamp_sec
    augmented: list[FrameLandmarks] = []

    for new_idx, frame in enumerate(cropped):
        new_upper = None
        new_torso_scale = frame.torso_scale
        new_norm_method = frame.normalization_method
        if frame.upper_body is not None:
            new_joints: dict[UpperBodyJointName, LandmarkPoint | None] = {}
            for j_name, pt in frame.upper_body.joints.items():
                if pt is None:
                    new_joints[j_name] = None
                else:
                    jitter = (
                        rng.normal(0.0, config.jitter_std, size=3)
                        if config.jitter_std > 0.0
                        else np.zeros(3, dtype=np.float64)
                    )
                    new_joints[j_name] = _transform_point(
                        pt,
                        scale=scale,
                        cos_t=cos_t,
                        sin_t=sin_t,
                        jitter_xyz=jitter,
                    )
            new_upper = build_upper_body_skeleton(
                new_joints, source_format=frame.upper_body.source_format
            )
            if new_upper.torso_length is not None and new_upper.torso_length > 1e-6:
                new_torso_scale = float(new_upper.torso_length)
                new_norm_method = (
                    f"{frame.normalization_method}+augmented"
                    if frame.normalization_method
                    else "augmented"
                )
        elif frame.torso_scale is not None:
            new_torso_scale = float(frame.torso_scale * scale)

        # Keep head_pose_euler geometrically consistent:
        # - In-plane 2D rotation changes roll by +angle_deg, while yaw/pitch are NOT preserved
        #   if face landmarks were jittered or rotated out of alignment; invalidate stale Euler
        #   angles when 2D rotation or jitter is applied to avoid contradictory features.
        new_head_pose_euler = frame.head_pose_euler
        if frame.head_pose_euler is not None:
            if config.jitter_std > 0.0 or abs(angle_deg) > 1e-6:
                new_head_pose_euler = None
            else:
                new_head_pose_euler = dict(frame.head_pose_euler)

        augmented.append(
            frame.model_copy(
                update={
                    "frame_index": new_idx,
                    "timestamp_sec": max(0.0, frame.timestamp_sec - t0),
                    "face_landmarks": _transform_point_list(
                        frame.face_landmarks,
                        scale=scale,
                        cos_t=cos_t,
                        sin_t=sin_t,
                        jitter_std=config.jitter_std,
                        rng=rng,
                    ),
                    "iris_left_landmarks": _transform_point_list(
                        frame.iris_left_landmarks,
                        scale=scale,
                        cos_t=cos_t,
                        sin_t=sin_t,
                        jitter_std=config.jitter_std,
                        rng=rng,
                    ),
                    "iris_right_landmarks": _transform_point_list(
                        frame.iris_right_landmarks,
                        scale=scale,
                        cos_t=cos_t,
                        sin_t=sin_t,
                        jitter_std=config.jitter_std,
                        rng=rng,
                    ),
                    "pose_landmarks": _transform_point_list(
                        frame.pose_landmarks,
                        scale=scale,
                        cos_t=cos_t,
                        sin_t=sin_t,
                        jitter_std=config.jitter_std,
                        rng=rng,
                    ),
                    "left_hand_landmarks": _transform_point_list(
                        frame.left_hand_landmarks,
                        scale=scale,
                        cos_t=cos_t,
                        sin_t=sin_t,
                        jitter_std=config.jitter_std,
                        rng=rng,
                    ),
                    "right_hand_landmarks": _transform_point_list(
                        frame.right_hand_landmarks,
                        scale=scale,
                        cos_t=cos_t,
                        sin_t=sin_t,
                        jitter_std=config.jitter_std,
                        rng=rng,
                    ),
                    "upper_body": new_upper,
                    "head_pose_euler": new_head_pose_euler,
                    "torso_scale": new_torso_scale,
                    "normalization_method": new_norm_method,
                }
            )
        )

    return augmented


def augment_training_records(
    records: Sequence[NormalizedSampleRecord],
    train_indices: Sequence[int],
    config: AugmentationConfig,
    *,
    eval_indices: Sequence[int] | None = None,
    random_seed: int = 42,
) -> list[NormalizedSampleRecord]:
    """Generate augmented training records strictly on train_indices (never val/test)."""
    if eval_indices is not None:
        tr_subjs = {records[i].subject_id for i in train_indices}
        ev_subjs = {records[i].subject_id for i in eval_indices}
        assert_no_subject_leakage(tr_subjs, ev_subjs, set())

    train_records = [records[i] for i in train_indices]
    if not config.enabled or config.copies_per_sample <= 0:
        return train_records

    rng = np.random.default_rng(random_seed)
    augmented_out: list[NormalizedSampleRecord] = list(train_records)

    for rec in train_records:
        if not rec.frames:
            continue
        for copy_idx in range(config.copies_per_sample):
            aug_frames = augment_frame_sequence(rec.frames, config=config, rng=rng)
            augmented_out.append(
                rec.model_copy(
                    update={
                        "sample_id": f"{rec.sample_id}__aug{copy_idx + 1}",
                        "frames": aug_frames,
                        "metadata": {
                            **rec.metadata,
                            "is_augmented": 1,
                            "parent_sample_id": rec.sample_id,
                            "parent_subject_id": rec.subject_id,
                        },
                    }
                )
            )

    return augmented_out
