"""Coordinate/torso-length normalization, missing-landmark interpolation, and temporal smoothing."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np

from asdinsight.landmarks.skeleton import (
    UPPER_BODY_JOINT_NAMES,
    build_upper_body_skeleton,
    compute_shoulder_geometry,
    euclidean_distance_2d,
)

NormalizationStrategy = Literal["auto", "torso_length", "shoulder_width"]
from asdinsight.schemas import FrameLandmarks, LandmarkPoint, UpperBodyJointName

# Canonical MediaPipe FaceMesh outer eye corner landmarks for inter-ocular fallback scale.
_RIGHT_EYE_OUTER_IDX = 33
_LEFT_EYE_OUTER_IDX = 263


def _shift_and_scale_point(
    point: LandmarkPoint,
    origin: LandmarkPoint,
    scale: float,
) -> LandmarkPoint:
    return LandmarkPoint(
        x=(point.x - origin.x) / scale,
        y=(point.y - origin.y) / scale,
        z=(point.z - origin.z) / scale,
        visibility=point.visibility,
        presence=point.presence,
    )


def _shift_and_scale_list(
    points: Sequence[LandmarkPoint],
    origin: LandmarkPoint,
    scale: float,
) -> list[LandmarkPoint]:
    return [_shift_and_scale_point(pt, origin, scale) for pt in points]


def _resolve_normalization_reference(
    frame: FrameLandmarks,
    eps: float,
    fallback_origin: LandmarkPoint | None = None,
    fallback_scale: float | None = None,
    min_valid_scale: float | None = None,
    strategy: NormalizationStrategy = "auto",
) -> tuple[LandmarkPoint | None, float, str]:
    """Resolve translation origin, scale factor, and explicit method provenance.

    - ``auto``: uses mid-shoulder-to-mid-hip ``torso_length`` when hips exist, falling back to
      ``shoulder_width_fallback`` when hips are missing (e.g., Kinect v2 / tabletop framing).
    - ``shoulder_width``: always centers on mid-shoulder and scales by inter-shoulder width,
      producing identical normalized upper-body coordinates with or without hip landmarks
      for cross-dataset comparisons (e.g., MMASD vs. DREAM).
    - ``torso_length``: strictly requires hip landmarks (never substitutes shoulder width).
    """
    default_scale = fallback_scale if (fallback_scale is not None and fallback_scale > eps) else 1.0
    scale_floor = max(eps, min_valid_scale) if min_valid_scale is not None else eps

    if frame.upper_body is not None:
        if strategy == "shoulder_width":
            sh_mid, sh_width = compute_shoulder_geometry(frame.upper_body.joints)
            if sh_mid is not None and sh_width is not None and sh_width > eps:
                return sh_mid, max(sh_width, scale_floor), "shoulder_width"
            if fallback_origin is not None:
                return fallback_origin, default_scale, "clip_fallback"
            if sh_mid is not None:
                return sh_mid, default_scale, "shoulder_origin_clip_scale"
            return None, default_scale, "unavailable_no_shoulders"

        if strategy == "torso_length":
            if (
                frame.upper_body.reference_scale_type == "torso_length"
                and frame.upper_body.torso_center is not None
                and frame.upper_body.torso_length is not None
                and frame.upper_body.torso_length > eps
            ):
                return (
                    frame.upper_body.torso_center,
                    max(frame.upper_body.torso_length, scale_floor),
                    "torso_length",
                )
            if fallback_origin is not None and fallback_scale is not None:
                return fallback_origin, default_scale, "clip_fallback"
            return None, default_scale, "unavailable_no_hips"

        # Default "auto" strategy (preserves existing single-dataset behavior with explicit labeling).
        if frame.upper_body.torso_center is not None:
            origin = frame.upper_body.torso_center
            raw_scale = frame.upper_body.torso_length
            ref_type = frame.upper_body.reference_scale_type
            method = (
                "torso_length"
                if ref_type == "torso_length"
                else ("shoulder_width_fallback" if ref_type == "shoulder_width" else "clip_fallback")
            )
            if raw_scale is not None and raw_scale > eps:
                return origin, max(raw_scale, scale_floor), method
            return origin, default_scale, method

    if fallback_origin is not None:
        return fallback_origin, default_scale, "clip_fallback"

    # Fallback for face-only frames: inter-ocular center & distance.
    if len(frame.face_landmarks) > max(_RIGHT_EYE_OUTER_IDX, _LEFT_EYE_OUTER_IDX):
        p_r = frame.face_landmarks[_RIGHT_EYE_OUTER_IDX]
        p_l = frame.face_landmarks[_LEFT_EYE_OUTER_IDX]
        origin = LandmarkPoint(
            x=(p_r.x + p_l.x) / 2.0,
            y=(p_r.y + p_l.y) / 2.0,
            z=(p_r.z + p_l.z) / 2.0,
        )
        iod = euclidean_distance_2d(p_r, p_l)
        return origin, (iod if iod > eps else default_scale), "interocular_fallback"

    # Last fallback: centroid of any detected landmarks using clip fallback scale if available.
    all_pts = (
        list(frame.pose_landmarks)
        + list(frame.face_landmarks)
        + list(frame.left_hand_landmarks)
        + list(frame.right_hand_landmarks)
    )
    if all_pts:
        n = float(len(all_pts))
        origin = LandmarkPoint(
            x=sum(p.x for p in all_pts) / n,
            y=sum(p.y for p in all_pts) / n,
            z=sum(p.z for p in all_pts) / n,
        )
        return origin, default_scale, "centroid_fallback"

    return None, default_scale, "unavailable"


def normalize_frame_landmarks(
    frame: FrameLandmarks,
    eps: float = 1e-4,
    fallback_origin: LandmarkPoint | None = None,
    fallback_scale: float | None = None,
    min_valid_scale: float | None = None,
    strategy: NormalizationStrategy = "auto",
) -> FrameLandmarks:
    """Apply translation + reference-scale normalization to a single frame without fabricating missing joints."""
    if not frame.subject_detected:
        return frame

    origin, scale, method = _resolve_normalization_reference(
        frame,
        eps=eps,
        fallback_origin=fallback_origin,
        fallback_scale=fallback_scale,
        min_valid_scale=min_valid_scale,
        strategy=strategy,
    )
    if origin is None:
        return frame.model_copy(update={"normalization_method": method, "normalized": False})

    norm_scale = max(scale, eps)

    norm_upper = None
    if frame.upper_body is not None:
        norm_joints: dict[UpperBodyJointName, LandmarkPoint | None] = {
            name: (
                _shift_and_scale_point(pt, origin, norm_scale) if pt is not None else None
            )
            for name, pt in frame.upper_body.joints.items()
        }
        norm_upper = build_upper_body_skeleton(
            norm_joints,
            source_format=frame.upper_body.source_format,
        )

    return frame.model_copy(
        update={
            "face_landmarks": _shift_and_scale_list(frame.face_landmarks, origin, norm_scale),
            "iris_left_landmarks": _shift_and_scale_list(
                frame.iris_left_landmarks, origin, norm_scale
            ),
            "iris_right_landmarks": _shift_and_scale_list(
                frame.iris_right_landmarks, origin, norm_scale
            ),
            "pose_landmarks": _shift_and_scale_list(frame.pose_landmarks, origin, norm_scale),
            "left_hand_landmarks": _shift_and_scale_list(
                frame.left_hand_landmarks, origin, norm_scale
            ),
            "right_hand_landmarks": _shift_and_scale_list(
                frame.right_hand_landmarks, origin, norm_scale
            ),
            "upper_body": norm_upper,
            "torso_scale": norm_scale,
            "normalization_method": method,
            "normalized": True,
        }
    )


def normalize_landmark_sequence(
    frames: Sequence[FrameLandmarks],
    eps: float = 1e-4,
    strategy: NormalizationStrategy = "auto",
) -> list[FrameLandmarks]:
    """Normalize a frame sequence using clip-median scale matching the selected strategy."""
    if strategy == "shoulder_width":
        valid_scales = [
            f.upper_body.shoulder_width
            for f in frames
            if f.upper_body is not None
            and f.upper_body.shoulder_width is not None
            and f.upper_body.shoulder_width > eps
        ]
        last_origin: LandmarkPoint | None = next(
            (
                compute_shoulder_geometry(f.upper_body.joints)[0]
                for f in frames
                if f.upper_body is not None
                and compute_shoulder_geometry(f.upper_body.joints)[0] is not None
            ),
            None,
        )
    elif strategy == "torso_length":
        valid_scales = [
            f.upper_body.torso_length
            for f in frames
            if f.upper_body is not None
            and f.upper_body.reference_scale_type == "torso_length"
            and f.upper_body.torso_length is not None
            and f.upper_body.torso_length > eps
        ]
        last_origin = next(
            (
                f.upper_body.torso_center
                for f in frames
                if f.upper_body is not None
                and f.upper_body.reference_scale_type == "torso_length"
                and f.upper_body.torso_center is not None
            ),
            None,
        )
    else:
        valid_scales = [
            f.upper_body.torso_length
            for f in frames
            if f.upper_body is not None
            and f.upper_body.torso_length is not None
            and f.upper_body.torso_length > eps
        ]
        last_origin = next(
            (
                f.upper_body.torso_center
                for f in frames
                if f.upper_body is not None and f.upper_body.torso_center is not None
            ),
            None,
        )

    median_scale = float(np.median(valid_scales)) if valid_scales else None
    min_valid_scale = 0.25 * median_scale if median_scale is not None else None

    out: list[FrameLandmarks] = []
    for frame in frames:
        if frame.upper_body is not None:
            if strategy == "shoulder_width":
                sh_mid, _ = compute_shoulder_geometry(frame.upper_body.joints)
                if sh_mid is not None:
                    last_origin = sh_mid
            elif strategy == "torso_length":
                if (
                    frame.upper_body.reference_scale_type == "torso_length"
                    and frame.upper_body.torso_center is not None
                ):
                    last_origin = frame.upper_body.torso_center
            elif frame.upper_body.torso_center is not None:
                last_origin = frame.upper_body.torso_center
        out.append(
            normalize_frame_landmarks(
                frame,
                eps=eps,
                fallback_origin=last_origin,
                fallback_scale=median_scale,
                min_valid_scale=min_valid_scale,
                strategy=strategy,
            )
        )
    return out


def _lerp_point(a: LandmarkPoint, b: LandmarkPoint, t: float) -> LandmarkPoint:
    """Linearly interpolate coordinates and confidence scores between two landmarks."""
    vis = (
        (1.0 - t) * a.visibility + t * b.visibility
        if a.visibility is not None and b.visibility is not None
        else None
    )
    pres = (
        (1.0 - t) * a.presence + t * b.presence
        if a.presence is not None and b.presence is not None
        else None
    )
    return LandmarkPoint(
        x=(1.0 - t) * a.x + t * b.x,
        y=(1.0 - t) * a.y + t * b.y,
        z=(1.0 - t) * a.z + t * b.z,
        visibility=vis,
        presence=pres,
    )


def _lerp_point_list(
    a_list: Sequence[LandmarkPoint],
    b_list: Sequence[LandmarkPoint],
    t: float,
) -> list[LandmarkPoint]:
    return [_lerp_point(pa, pb, t) for pa, pb in zip(a_list, b_list)]


def _find_short_gap_bounds(
    present_flags: Sequence[bool],
    idx: int,
    max_gap_frames: int,
) -> tuple[int, int] | None:
    """Locate surrounding valid indices if missing run length <= max_gap_frames."""
    prev_idx = next((i for i in range(idx - 1, -1, -1) if present_flags[i]), None)
    next_idx = next(
        (i for i in range(idx + 1, len(present_flags)) if present_flags[i]), None
    )
    if prev_idx is None or next_idx is None:
        return None
    gap_length = next_idx - prev_idx - 1
    if gap_length <= max_gap_frames:
        return prev_idx, next_idx
    return None


def interpolate_missing_landmarks(
    frames: Sequence[FrameLandmarks],
    max_gap_frames: int = 5,
) -> list[FrameLandmarks]:
    """Linearly interpolate missing landmarks across short gaps without fabricating long runs."""
    if max_gap_frames <= 0 or len(frames) < 3:
        return list(frames)

    result = [f.model_copy(deep=True) for f in frames]

    # 1. Interpolate canonical upper-body joints independently per joint.
    for joint_name in UPPER_BODY_JOINT_NAMES:
        present = [
            f.upper_body is not None and f.upper_body.joints.get(joint_name) is not None
            for f in result
        ]
        for idx in range(len(result)):
            if present[idx]:
                continue
            bounds = _find_short_gap_bounds(present, idx, max_gap_frames)
            if bounds is None:
                continue
            prev_i, next_i = bounds
            t = (idx - prev_i) / float(next_i - prev_i)
            pt_a = result[prev_i].upper_body.joints[joint_name]  # type: ignore[union-attr]
            pt_b = result[next_i].upper_body.joints[joint_name]  # type: ignore[union-attr]
            if pt_a is None or pt_b is None:
                continue

            existing_joints = (
                dict(result[idx].upper_body.joints)
                if result[idx].upper_body is not None
                else {name: None for name in UPPER_BODY_JOINT_NAMES}
            )
            existing_joints[joint_name] = _lerp_point(pt_a, pt_b, t)
            src_fmt = (
                result[idx].upper_body.source_format
                if result[idx].upper_body is not None
                else result[prev_i].upper_body.source_format  # type: ignore[union-attr]
            )
            result[idx] = result[idx].model_copy(
                update={
                    "upper_body": build_upper_body_skeleton(
                        existing_joints, source_format=src_fmt
                    ),
                    "subject_detected": True,
                    "is_interpolated": True,
                }
            )

    # 2. Interpolate full modality arrays across short dropouts when both neighbors have same length.
    modality_fields = (
        ("face_landmarks", "face_detected"),
        ("iris_left_landmarks", None),
        ("iris_right_landmarks", None),
        ("pose_landmarks", "pose_detected"),
        ("left_hand_landmarks", "left_hand_detected"),
        ("right_hand_landmarks", "right_hand_detected"),
    )
    for field_name, detected_flag in modality_fields:
        present = [len(getattr(f, field_name)) > 0 for f in result]
        for idx in range(len(result)):
            if present[idx]:
                continue
            bounds = _find_short_gap_bounds(present, idx, max_gap_frames)
            if bounds is None:
                continue
            prev_i, next_i = bounds
            arr_a = getattr(result[prev_i], field_name)
            arr_b = getattr(result[next_i], field_name)
            if len(arr_a) != len(arr_b) or not arr_a:
                continue
            t = (idx - prev_i) / float(next_i - prev_i)
            updates: dict[str, object] = {
                field_name: _lerp_point_list(arr_a, arr_b, t),
                "subject_detected": True,
                "is_interpolated": True,
            }
            if detected_flag is not None:
                updates[detected_flag] = True
            result[idx] = result[idx].model_copy(update=updates)

    return result


def _smooth_point_series(
    series: Sequence[LandmarkPoint | None],
    method: Literal["ema", "moving_average", "none"],
    alpha: float,
    window: int,
) -> list[LandmarkPoint | None]:
    """Smooth a 1D temporal sequence of optional LandmarkPoints without leaking across None."""
    if method == "none" or len(series) < 2:
        return list(series)

    out: list[LandmarkPoint | None] = [None] * len(series)

    if method == "ema":
        prev_pt: LandmarkPoint | None = None
        for idx, pt in enumerate(series):
            if pt is None:
                prev_pt = None
                continue
            if prev_pt is None:
                smoothed = pt
            else:
                smoothed = LandmarkPoint(
                    x=alpha * pt.x + (1.0 - alpha) * prev_pt.x,
                    y=alpha * pt.y + (1.0 - alpha) * prev_pt.y,
                    z=alpha * pt.z + (1.0 - alpha) * prev_pt.z,
                    visibility=pt.visibility,
                    presence=pt.presence,
                )
            out[idx] = smoothed
            prev_pt = smoothed
        return out

    # Moving average over valid neighbors in symmetric window.
    half = max(0, window // 2)
    for idx, pt in enumerate(series):
        if pt is None:
            continue
        start = max(0, idx - half)
        end = min(len(series), idx + half + 1)
        neighbors = [p for p in series[start:end] if p is not None]
        n = float(len(neighbors))
        out[idx] = LandmarkPoint(
            x=sum(p.x for p in neighbors) / n,
            y=sum(p.y for p in neighbors) / n,
            z=sum(p.z for p in neighbors) / n,
            visibility=pt.visibility,
            presence=pt.presence,
        )
    return out


def smooth_landmark_sequence(
    frames: Sequence[FrameLandmarks],
    method: Literal["ema", "moving_average", "none"] = "ema",
    alpha: float = 0.60,
    window: int = 5,
) -> list[FrameLandmarks]:
    """Apply temporal smoothing to normalized landmark trajectories, preserving timestamps."""
    if method == "none" or len(frames) < 2:
        return list(frames)

    result = [f.model_copy(deep=True) for f in frames]

    # Smooth canonical upper-body joints
    smoothed_joints_per_frame: list[dict[UpperBodyJointName, LandmarkPoint | None]] = [
        (
            dict(f.upper_body.joints)
            if f.upper_body is not None
            else {name: None for name in UPPER_BODY_JOINT_NAMES}
        )
        for f in result
    ]
    for joint_name in UPPER_BODY_JOINT_NAMES:
        raw_series = [
            f.upper_body.joints.get(joint_name) if f.upper_body is not None else None
            for f in result
        ]
        smoothed_series = _smooth_point_series(raw_series, method=method, alpha=alpha, window=window)
        for idx, pt in enumerate(smoothed_series):
            smoothed_joints_per_frame[idx][joint_name] = pt

    for idx, frame in enumerate(result):
        if frame.upper_body is not None:
            result[idx] = frame.model_copy(
                update={
                    "upper_body": build_upper_body_skeleton(
                        smoothed_joints_per_frame[idx],
                        source_format=frame.upper_body.source_format,
                    ),
                    "is_smoothed": True,
                }
            )

    # Smooth vector landmark arrays where length is consistent across frames
    for field_name in (
        "face_landmarks",
        "iris_left_landmarks",
        "iris_right_landmarks",
        "pose_landmarks",
        "left_hand_landmarks",
        "right_hand_landmarks",
    ):
        lengths = {len(getattr(f, field_name)) for f in result if len(getattr(f, field_name)) > 0}
        if len(lengths) != 1:
            continue
        point_count = next(iter(lengths))
        smoothed_columns: list[list[LandmarkPoint | None]] = []
        for pt_idx in range(point_count):
            col = [
                getattr(f, field_name)[pt_idx] if len(getattr(f, field_name)) == point_count else None
                for f in result
            ]
            smoothed_columns.append(
                _smooth_point_series(col, method=method, alpha=alpha, window=window)
            )
        for frame_idx, frame in enumerate(result):
            if len(getattr(frame, field_name)) == point_count:
                new_arr = [
                    smoothed_columns[pt_idx][frame_idx]
                    for pt_idx in range(point_count)
                ]
                result[frame_idx] = result[frame_idx].model_copy(
                    update={field_name: new_arr, "is_smoothed": True}
                )

    return result
