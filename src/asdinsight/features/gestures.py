"""Gesture and posture indicators: pointing, waving, showing, and sway."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

from asdinsight.config import FeatureConfig
from asdinsight.features.common import landmark_distance_2d, safe_std
from asdinsight.schemas import FrameLandmarks, LandmarkPoint

# MediaPipe 21-point hand landmark indices
_HAND_WRIST = 0
_INDEX_PIP = 6
_INDEX_TIP = 8
_MIDDLE_PIP = 10
_MIDDLE_TIP = 12
_RING_PIP = 14
_RING_TIP = 16
_PINKY_PIP = 18
_PINKY_TIP = 20


def _is_index_pointing_hand(hand_pts: Sequence[LandmarkPoint]) -> bool:
    """Return True when index finger is extended and other fingers are relatively curled."""
    if len(hand_pts) < 21:
        return True  # Hand unavailable/occluded -> do not veto arm-based proxy
    wrist = hand_pts[_HAND_WRIST]
    idx_tip = landmark_distance_2d(wrist, hand_pts[_INDEX_TIP])
    idx_pip = landmark_distance_2d(wrist, hand_pts[_INDEX_PIP])
    if idx_tip <= idx_pip * 1.15:
        return False

    other_tips = max(
        landmark_distance_2d(wrist, hand_pts[_MIDDLE_TIP]),
        landmark_distance_2d(wrist, hand_pts[_RING_TIP]),
        landmark_distance_2d(wrist, hand_pts[_PINKY_TIP]),
    )
    return idx_tip > other_tips * 1.05


def _is_open_hand(hand_pts: Sequence[LandmarkPoint]) -> bool:
    """Return True when at least two fingers are extended (or hand unavailable)."""
    if len(hand_pts) < 21:
        return True
    wrist = hand_pts[_HAND_WRIST]
    extended = 0
    for pip_idx, tip_idx in (
        (_INDEX_PIP, _INDEX_TIP),
        (_MIDDLE_PIP, _MIDDLE_TIP),
        (_RING_PIP, _RING_TIP),
        (_PINKY_PIP, _PINKY_TIP),
    ):
        if landmark_distance_2d(wrist, hand_pts[tip_idx]) > landmark_distance_2d(
            wrist, hand_pts[pip_idx]
        ) * 1.05:
            extended += 1
    return extended >= 2


def _count_held_events(
    timestamps: Sequence[float],
    flags: Sequence[bool],
    min_hold_sec: float,
    cooldown_sec: float,
) -> tuple[int, float]:
    """Group contiguous boolean flags into debounced gesture events and return (count, active_duration)."""
    if not timestamps or len(timestamps) != len(flags):
        return 0, 0.0

    # Estimate nominal frame step for single-frame/boundary durations.
    dts = [
        timestamps[i] - timestamps[i - 1]
        for i in range(1, len(timestamps))
        if timestamps[i] > timestamps[i - 1]
    ]
    nominal_dt = float(np.median(dts)) if dts else 0.0

    events: list[tuple[float, float]] = []
    start_t: float | None = None
    last_true_t: float | None = None

    for t, active in zip(timestamps, flags):
        if active:
            if start_t is None:
                start_t = t
            last_true_t = t
        elif start_t is not None and last_true_t is not None:
            if (t - last_true_t) > cooldown_sec:
                events.append((start_t, last_true_t + nominal_dt))
                start_t = None
                last_true_t = None

    if start_t is not None and last_true_t is not None:
        events.append((start_t, last_true_t + nominal_dt))

    valid_events = [(s, e) for s, e in events if (e - s) >= min_hold_sec]
    active_dur = sum(e - s for s, e in valid_events)
    return len(valid_events), float(active_dur)


def _detect_arm_pointing_flags(
    frames: Sequence[FrameLandmarks],
    side: str,
    config: FeatureConfig,
) -> list[bool]:
    shoulder_key = f"{side}_shoulder"
    elbow_key = f"{side}_elbow"
    wrist_key = f"{side}_wrist"
    hand_attr = f"{side}_hand_landmarks"

    flags: list[bool] = []
    for frame in frames:
        ub = frame.upper_body
        if ub is None:
            flags.append(False)
            continue
        shoulder = ub.joints.get(shoulder_key)  # type: ignore[arg-type]
        elbow = ub.joints.get(elbow_key)        # type: ignore[arg-type]
        wrist = ub.joints.get(wrist_key)        # type: ignore[arg-type]
        if shoulder is None or wrist is None:
            flags.append(False)
            continue

        sw_dist = landmark_distance_2d(shoulder, wrist)
        arm_extended = sw_dist >= config.pointing_min_arm_extension_ratio
        if elbow is not None:
            seg_sum = landmark_distance_2d(shoulder, elbow) + landmark_distance_2d(elbow, wrist)
            straightness = sw_dist / max(seg_sum, 1e-6)
            arm_extended = arm_extended and (straightness >= 0.85)

        hand_pts = getattr(frame, hand_attr)
        flags.append(arm_extended and _is_index_pointing_hand(hand_pts))
    return flags


def wrist_elevation_above_shoulder(
    wrist: LandmarkPoint, shoulder: LandmarkPoint
) -> float:
    """Return vertical wrist elevation above shoulder in image y-down coordinates.

    Positive values mean the wrist is ABOVE the shoulder (smaller y); negative values
    mean the wrist is BELOW the shoulder (larger y).
    """
    return float(shoulder.y - wrist.y)


def _is_wrist_elevated_above_shoulder(
    wrist: LandmarkPoint,
    shoulder: LandmarkPoint,
    min_elevation_ratio: float,
) -> bool:
    """Return True only when wrist sits at least min_elevation_ratio above the shoulder."""
    return wrist_elevation_above_shoulder(wrist, shoulder) >= min_elevation_ratio


def _detect_arm_waving(
    frames: Sequence[FrameLandmarks],
    side: str,
    config: FeatureConfig,
) -> tuple[int, list[bool]]:
    """Detect lateral oscillatory waving events while wrist is elevated."""
    shoulder_key = f"{side}_shoulder"
    wrist_key = f"{side}_wrist"
    hand_attr = f"{side}_hand_landmarks"

    elevated_flags: list[bool] = []
    wrist_xs: list[float | None] = []
    timestamps = [f.timestamp_sec for f in frames]

    for frame in frames:
        ub = frame.upper_body
        if ub is None:
            elevated_flags.append(False)
            wrist_xs.append(None)
            continue
        shoulder = ub.joints.get(shoulder_key)  # type: ignore[arg-type]
        wrist = ub.joints.get(wrist_key)        # type: ignore[arg-type]
        if shoulder is None or wrist is None:
            elevated_flags.append(False)
            wrist_xs.append(None)
            continue

        # In image y-down coordinates, smaller y means higher elevation above the shoulder.
        is_elevated = _is_wrist_elevated_above_shoulder(
            wrist, shoulder, config.showing_min_wrist_elevation_ratio
        )
        hand_ok = _is_open_hand(getattr(frame, hand_attr))
        elevated_flags.append(is_elevated and hand_ok)
        wrist_xs.append(wrist.x if (is_elevated and hand_ok) else None)

    wave_flags = [False] * len(frames)
    wave_count = 0

    # Analyze contiguous elevated segments
    idx = 0
    n = len(frames)
    while idx < n:
        if not elevated_flags[idx] or wrist_xs[idx] is None:
            idx += 1
            continue
        seg_start = idx
        while (
            idx + 1 < n
            and elevated_flags[idx + 1]
            and wrist_xs[idx + 1] is not None
            and 0.0 < (timestamps[idx + 1] - timestamps[idx]) <= config.max_consecutive_gap_sec
        ):
            idx += 1
        seg_end = idx

        seg_xs = [wrist_xs[k] for k in range(seg_start, seg_end + 1) if wrist_xs[k] is not None]
        seg_ts = timestamps[seg_start : seg_end + 1]
        duration = seg_ts[-1] - seg_ts[0]
        if len(seg_xs) >= 4 and duration > 0.2:
            diffs = np.diff(np.asarray(seg_xs, dtype=np.float64))
            # Ignore micro-jitter smaller than 0.015 normalized units
            filtered_signs = [int(np.sign(d)) for d in diffs if abs(d) >= 0.015]
            reversals = sum(
                1
                for k in range(1, len(filtered_signs))
                if filtered_signs[k] != 0 and filtered_signs[k] != filtered_signs[k - 1]
            )
            est_cycles = reversals / 2.0
            est_freq = est_cycles / duration
            if (
                est_cycles >= config.wave_min_cycles
                and config.wave_min_freq_hz <= est_freq <= config.wave_max_freq_hz
            ):
                wave_count += 1
                for k in range(seg_start, seg_end + 1):
                    wave_flags[k] = True

        idx = seg_end + 1

    return wave_count, wave_flags


def _detect_arm_showing_flags(
    frames: Sequence[FrameLandmarks],
    side: str,
    pointing_flags: Sequence[bool],
    waving_flags: Sequence[bool],
    config: FeatureConfig,
) -> list[bool]:
    """Detect steady forward/elevated wrist hold near midline (not pointing or waving)."""
    shoulder_key = f"{side}_shoulder"
    wrist_key = f"{side}_wrist"

    flags: list[bool] = []
    prev_wrist: tuple[float, float, float] | None = None

    for idx, frame in enumerate(frames):
        ub = frame.upper_body
        if ub is None or pointing_flags[idx] or waving_flags[idx]:
            flags.append(False)
            prev_wrist = None
            continue

        shoulder = ub.joints.get(shoulder_key)  # type: ignore[arg-type]
        wrist = ub.joints.get(wrist_key)        # type: ignore[arg-type]
        if shoulder is None or wrist is None:
            flags.append(False)
            prev_wrist = None
            continue

        elevated = _is_wrist_elevated_above_shoulder(
            wrist, shoulder, config.showing_min_wrist_elevation_ratio
        )
        # Near horizontal midline in normalized torso frame
        midline_x = ub.torso_center.x if ub.torso_center is not None else shoulder.x
        near_midline = abs(wrist.x - midline_x) <= 0.75

        steady = True
        if prev_wrist is not None:
            px, py, pt = prev_wrist
            dt = frame.timestamp_sec - pt
            if 0.0 < dt <= config.max_consecutive_gap_sec:
                speed = math.hypot(wrist.x - px, wrist.y - py) / dt
                steady = speed <= 0.80

        flags.append(elevated and near_midline and steady)
        prev_wrist = (wrist.x, wrist.y, frame.timestamp_sec)

    return flags


def extract_gesture_and_posture_indicators(
    frames: Sequence[FrameLandmarks],
    config: FeatureConfig,
) -> dict[str, float | None]:
    """Compute pointing, waving, showing gesture counts and posture sway indicators."""
    total_frames = len(frames)
    if total_frames == 0:
        return {
            "pointing_count": None,
            "waving_count": None,
            "showing_count": None,
            "total_gesture_count": None,
            "gesture_rate_per_min": None,
            "pointing_duration_ratio": None,
            "head_sway_rms": None,
            "valid_gesture_frame_ratio": 0.0,
        }

    timestamps = [f.timestamp_sec for f in frames]
    duration_sec = max(timestamps[-1] - timestamps[0], 0.0) if len(timestamps) >= 2 else 0.0

    valid_upper_frames = sum(1 for f in frames if f.upper_body is not None)
    valid_ratio = valid_upper_frames / float(total_frames)
    if valid_upper_frames == 0:
        return {
            "pointing_count": None,
            "waving_count": None,
            "showing_count": None,
            "total_gesture_count": None,
            "gesture_rate_per_min": None,
            "pointing_duration_ratio": None,
            "head_sway_rms": None,
            "valid_gesture_frame_ratio": 0.0,
        }

    total_pointing = 0
    total_pointing_dur = 0.0
    total_waving = 0
    total_showing = 0

    for side in ("left", "right"):
        p_flags = _detect_arm_pointing_flags(frames, side=side, config=config)
        p_count, p_dur = _count_held_events(
            timestamps,
            p_flags,
            min_hold_sec=config.pointing_min_hold_sec,
            cooldown_sec=config.gesture_cooldown_sec,
        )
        total_pointing += p_count
        total_pointing_dur += p_dur

        w_count, w_flags = _detect_arm_waving(frames, side=side, config=config)
        total_waving += w_count

        s_flags = _detect_arm_showing_flags(
            frames,
            side=side,
            pointing_flags=p_flags,
            waving_flags=w_flags,
            config=config,
        )
        s_count, _ = _count_held_events(
            timestamps,
            s_flags,
            min_hold_sec=config.showing_min_hold_sec,
            cooldown_sec=config.gesture_cooldown_sec,
        )
        total_showing += s_count

    total_gestures = total_pointing + total_waving + total_showing
    duration_min = duration_sec / 60.0
    gesture_rate = float(total_gestures / duration_min) if duration_min > 1e-6 else None
    pointing_dur_ratio = (
        float(min(1.0, total_pointing_dur / duration_sec)) if duration_sec > 1e-6 else None
    )

    # Head lateral/vertical sway RMS across normalized upper-body head coordinates.
    head_xs = [
        f.upper_body.joints["head"].x
        for f in frames
        if f.upper_body is not None and f.upper_body.joints.get("head") is not None
    ]
    head_ys = [
        f.upper_body.joints["head"].y
        for f in frames
        if f.upper_body is not None and f.upper_body.joints.get("head") is not None
    ]
    sx = safe_std(head_xs)
    sy = safe_std(head_ys)
    head_sway_rms = float(math.hypot(sx, sy)) if sx is not None and sy is not None else None

    return {
        "pointing_count": float(total_pointing),
        "waving_count": float(total_waving),
        "showing_count": float(total_showing),
        "total_gesture_count": float(total_gestures),
        "gesture_rate_per_min": gesture_rate,
        "pointing_duration_ratio": pointing_dur_ratio,
        "head_sway_rms": head_sway_rms,
        "valid_gesture_frame_ratio": float(valid_ratio),
    }
