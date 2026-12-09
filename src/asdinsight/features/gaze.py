"""Eye contact proxy and head-pose orientation indicators."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from asdinsight.config import FeatureConfig
from asdinsight.features.common import landmark_distance_2d, safe_mean, safe_std
from asdinsight.schemas import FrameLandmarks

# MediaPipe canonical 468-point FaceMesh indices
_NOSE_TIP = 1
_FOREHEAD = 10
_CHIN = 152
_RIGHT_EYE_OUTER = 33
_RIGHT_EYE_INNER = 133
_RIGHT_EYE_TOP = 159
_RIGHT_EYE_BOTTOM = 145
_LEFT_EYE_INNER = 362
_LEFT_EYE_OUTER = 263
_LEFT_EYE_TOP = 386
_LEFT_EYE_BOTTOM = 374


def estimate_head_pose_deg(frame: FrameLandmarks) -> tuple[float, float] | None:
    """Estimate coarse head (yaw_deg, pitch_deg) from precomputed Euler or FaceMesh."""
    if frame.head_pose_euler is not None:
        yaw = frame.head_pose_euler.get("yaw")
        pitch = frame.head_pose_euler.get("pitch")
        if yaw is not None and pitch is not None and math.isfinite(yaw) and math.isfinite(pitch):
            return float(yaw), float(pitch)

    face = frame.face_landmarks
    if len(face) <= max(_LEFT_EYE_OUTER, _CHIN):
        return None

    nose = face[_NOSE_TIP]
    p_r = face[_RIGHT_EYE_OUTER]
    p_l = face[_LEFT_EYE_OUTER]
    forehead = face[_FOREHEAD]
    chin = face[_CHIN]

    eye_mid_x = 0.5 * (p_r.x + p_l.x)
    eye_mid_y = 0.5 * (p_r.y + p_l.y)
    iod = landmark_distance_2d(p_r, p_l)
    if iod < 1e-6:
        return None

    # Horizontal nose displacement relative to inter-ocular midpoint -> approximate yaw.
    yaw_ratio = (nose.x - eye_mid_x) / (0.5 * iod)
    yaw_deg = float(np.clip(yaw_ratio * 45.0, -90.0, 90.0))

    # Vertical nose displacement relative to neutral eye-to-chin anchor -> approximate pitch.
    eye_to_chin = abs(chin.y - eye_mid_y)
    face_span = max(eye_to_chin, abs(chin.y - forehead.y) * 0.65, 1e-6)
    neutral_nose_y = 0.65 * eye_mid_y + 0.35 * chin.y
    pitch_ratio = (nose.y - neutral_nose_y) / (0.5 * face_span)
    pitch_deg = float(np.clip(pitch_ratio * 45.0, -90.0, 90.0))

    return yaw_deg, pitch_deg


def estimate_iris_offset_ratio(frame: FrameLandmarks) -> float | None:
    """Compute mean normalized iris-to-eye-center offset ratio across visible eyes."""
    face = frame.face_landmarks
    if len(face) <= _LEFT_EYE_BOTTOM:
        return None

    offsets: list[float] = []
    eye_specs = (
        (
            frame.iris_right_landmarks,
            _RIGHT_EYE_OUTER,
            _RIGHT_EYE_INNER,
            _RIGHT_EYE_TOP,
            _RIGHT_EYE_BOTTOM,
        ),
        (
            frame.iris_left_landmarks,
            _LEFT_EYE_INNER,
            _LEFT_EYE_OUTER,
            _LEFT_EYE_TOP,
            _LEFT_EYE_BOTTOM,
        ),
    )

    for iris_pts, outer_idx, inner_idx, top_idx, bot_idx in eye_specs:
        if not iris_pts:
            continue
        iris_center = iris_pts[0]
        p_out = face[outer_idx]
        p_in = face[inner_idx]
        p_top = face[top_idx]
        p_bot = face[bot_idx]

        eye_w = landmark_distance_2d(p_out, p_in)
        eye_h = max(landmark_distance_2d(p_top, p_bot), eye_w * 0.30)
        if eye_w < 1e-6:
            continue

        eye_cx = 0.5 * (p_out.x + p_in.x)
        eye_cy = 0.5 * (p_top.y + p_bot.y)
        dx = abs(iris_center.x - eye_cx) / eye_w
        dy = abs(iris_center.y - eye_cy) / eye_h
        offsets.append(math.hypot(dx, dy))

    return safe_mean(offsets)


def extract_gaze_indicators(
    frames: Sequence[FrameLandmarks],
    config: FeatureConfig,
) -> dict[str, float | None]:
    """Compute eye-contact/gaze-cone ratio and head orientation summary indicators."""
    total_frames = len(frames)
    if total_frames == 0:
        return {
            "gaze_cone_ratio": None,
            "head_yaw_mean_abs_deg": None,
            "head_yaw_std_deg": None,
            "head_pitch_mean_abs_deg": None,
            "head_pitch_std_deg": None,
            "iris_offset_mean": None,
            "iris_available_ratio": 0.0,
            "gaze_shift_rate_hz": None,
            "valid_face_frame_ratio": 0.0,
        }

    yaws: list[float] = []
    pitches: list[float] = []
    iris_offsets: list[float] = []
    in_cone_sequence: list[tuple[float, bool]] = []

    for frame in frames:
        pose_deg = estimate_head_pose_deg(frame)
        if pose_deg is None:
            continue
        yaw_deg, pitch_deg = pose_deg
        yaws.append(yaw_deg)
        pitches.append(pitch_deg)

        iris_offset = estimate_iris_offset_ratio(frame)
        if iris_offset is not None:
            iris_offsets.append(iris_offset)

        head_in_cone = (
            abs(yaw_deg) <= config.gaze_max_yaw_deg
            and abs(pitch_deg) <= config.gaze_max_pitch_deg
        )
        iris_in_cone = (
            True if iris_offset is None else (iris_offset <= config.gaze_max_iris_offset_ratio)
        )
        in_cone_sequence.append((frame.timestamp_sec, head_in_cone and iris_in_cone))

    valid_face_count = len(in_cone_sequence)
    valid_face_ratio = valid_face_count / float(total_frames)
    iris_available_ratio = len(iris_offsets) / float(total_frames)

    if valid_face_count == 0:
        return {
            "gaze_cone_ratio": None,
            "head_yaw_mean_abs_deg": None,
            "head_yaw_std_deg": None,
            "head_pitch_mean_abs_deg": None,
            "head_pitch_std_deg": None,
            "iris_offset_mean": None,
            "iris_available_ratio": 0.0,
            "gaze_shift_rate_hz": None,
            "valid_face_frame_ratio": 0.0,
        }

    in_cone_count = sum(1 for _, flag in in_cone_sequence if flag)
    gaze_cone_ratio = in_cone_count / float(valid_face_count)

    # Gaze shifts across consecutive valid frames within max_consecutive_gap_sec.
    shift_rate: float | None = None
    if valid_face_count >= 2:
        shifts = 0
        observed_duration = 0.0
        for idx in range(1, valid_face_count):
            t_prev, flag_prev = in_cone_sequence[idx - 1]
            t_cur, flag_cur = in_cone_sequence[idx]
            dt = t_cur - t_prev
            if 0.0 < dt <= config.max_consecutive_gap_sec:
                observed_duration += dt
                if flag_cur != flag_prev:
                    shifts += 1
        if observed_duration > 1e-6:
            shift_rate = shifts / observed_duration

    return {
        "gaze_cone_ratio": float(gaze_cone_ratio),
        "head_yaw_mean_abs_deg": safe_mean([abs(y) for y in yaws]),
        "head_yaw_std_deg": safe_std(yaws),
        "head_pitch_mean_abs_deg": safe_mean([abs(p) for p in pitches]),
        "head_pitch_std_deg": safe_std(pitches),
        "iris_offset_mean": safe_mean(iris_offsets),
        "iris_available_ratio": float(iris_available_ratio),
        "gaze_shift_rate_hz": shift_rate,
        "valid_face_frame_ratio": float(valid_face_ratio),
    }
