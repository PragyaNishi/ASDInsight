"""Conditional response-to-name indicators from optional audio-onset cues."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from asdinsight.config import FeatureConfig
from asdinsight.features.common import landmark_distance_2d, safe_mean
from asdinsight.features.gaze import estimate_head_pose_deg
from asdinsight.schemas import AudioCueEvent, FrameLandmarks


def _estimate_lateral_head_shift_ratio(frame: FrameLandmarks) -> float | None:
    """Measure lateral head translation relative to shoulder midpoint (NOT rotational head yaw)."""
    ub = frame.upper_body
    if ub is None:
        return None
    head = ub.joints.get("head")
    ls = ub.joints.get("left_shoulder")
    rs = ub.joints.get("right_shoulder")
    if head is None or ls is None or rs is None:
        return None

    shoulder_w = landmark_distance_2d(ls, rs)
    if shoulder_w < 1e-6:
        return None
    mid_x = 0.5 * (ls.x + rs.x)
    return float((head.x - mid_x) / (0.5 * shoulder_w))


# Minimum lateral head-shift delta ratio used solely as an auxiliary translation indicator.
_MIN_LATERAL_SHIFT_DELTA_RATIO = 0.25


def extract_response_to_name_indicators(
    frames: Sequence[FrameLandmarks],
    config: FeatureConfig,
    audio_cues: Sequence[AudioCueEvent] | None = None,
) -> dict[str, float | None]:
    """Compute latency from explicit audio-onset cues to measurable head-yaw orienting.

    Pose-only horizontal head offset relative to shoulders measures lateral translation/lean,
    not head rotation. It is reported separately under ``lateral_head_shift_*`` and never
    inferred as a head-yaw response-to-name event.
    """
    if not audio_cues:
        return {
            "cue_available": 0.0,
            "cues_evaluated": 0.0,
            "yaw_source_available": 0.0,
            "head_yaw_frames_in_cue_window": 0.0,
            "response_flag": None,
            "response_rate": None,
            "mean_response_latency_sec": None,
            "min_response_latency_sec": None,
            "lateral_head_shift_detected": None,
            "lateral_head_shift_max_ratio": None,
        }

    # Strictly use actual measurable head pose (FaceMesh or explicit Euler), NEVER lateral lean.
    yaw_samples: list[tuple[float, float]] = []
    shift_samples: list[tuple[float, float]] = []
    for frame in frames:
        pose_deg = estimate_head_pose_deg(frame)
        if pose_deg is not None:
            yaw_samples.append((frame.timestamp_sec, pose_deg[0]))
        shift_ratio = _estimate_lateral_head_shift_ratio(frame)
        if shift_ratio is not None:
            shift_samples.append((frame.timestamp_sec, shift_ratio))

    yaw_source_available = 1.0 if yaw_samples else 0.0

    # Auxiliary lateral translation tracking inside cue windows (does not trigger response_flag).
    max_shift_delta: float | None = None
    shift_detected_any = False
    for cue in audio_cues:
        t0 = cue.onset_sec
        base_shifts = [
            s for t, s in shift_samples if (t0 - config.response_baseline_window_sec) <= t <= t0
        ]
        post_shifts = [
            s for t, s in shift_samples if t0 < t <= (t0 + config.response_window_sec)
        ]
        if base_shifts and post_shifts:
            baseline_s = float(np.mean(base_shifts))
            cue_max_delta = max(abs(s - baseline_s) for s in post_shifts)
            max_shift_delta = (
                cue_max_delta if max_shift_delta is None else max(max_shift_delta, cue_max_delta)
            )
            if cue_max_delta >= _MIN_LATERAL_SHIFT_DELTA_RATIO:
                shift_detected_any = True

    lateral_shift_flag: float | None = (
        (1.0 if shift_detected_any else 0.0) if max_shift_delta is not None else None
    )

    if not yaw_samples:
        return {
            "cue_available": 1.0,
            "cues_evaluated": 0.0,
            "yaw_source_available": 0.0,
            "head_yaw_frames_in_cue_window": 0.0,
            "response_flag": None,
            "response_rate": None,
            "mean_response_latency_sec": None,
            "min_response_latency_sec": None,
            "lateral_head_shift_detected": lateral_shift_flag,
            "lateral_head_shift_max_ratio": max_shift_delta,
        }

    cues_evaluated = 0
    yaw_frames_in_window = 0
    responses: list[bool] = []
    latencies: list[float] = []

    for cue in audio_cues:
        t0 = cue.onset_sec
        baseline_yaws = [
            y
            for t, y in yaw_samples
            if (t0 - config.response_baseline_window_sec) <= t <= t0
        ]
        if not baseline_yaws:
            continue

        post_samples = [
            (t, y)
            for t, y in yaw_samples
            if t0 < t <= (t0 + config.response_window_sec)
        ]
        if not post_samples:
            continue

        cues_evaluated += 1
        yaw_frames_in_window += len(baseline_yaws) + len(post_samples)
        baseline_yaw = float(np.mean(baseline_yaws))
        matched_latency: float | None = None
        for t, y in post_samples:
            if abs(y - baseline_yaw) >= config.response_min_yaw_delta_deg:
                matched_latency = float(t - t0)
                break

        if matched_latency is not None:
            responses.append(True)
            latencies.append(matched_latency)
        else:
            responses.append(False)

    if cues_evaluated == 0:
        return {
            "cue_available": 1.0,
            "cues_evaluated": 0.0,
            "yaw_source_available": yaw_source_available,
            "head_yaw_frames_in_cue_window": 0.0,
            "response_flag": None,
            "response_rate": None,
            "mean_response_latency_sec": None,
            "min_response_latency_sec": None,
            "lateral_head_shift_detected": lateral_shift_flag,
            "lateral_head_shift_max_ratio": max_shift_delta,
        }

    response_rate = sum(1 for r in responses if r) / float(cues_evaluated)
    return {
        "cue_available": 1.0,
        "cues_evaluated": float(cues_evaluated),
        "yaw_source_available": yaw_source_available,
        "head_yaw_frames_in_cue_window": float(yaw_frames_in_window),
        "response_flag": 1.0 if any(responses) else 0.0,
        "response_rate": float(response_rate),
        "mean_response_latency_sec": safe_mean(latencies),
        "min_response_latency_sec": float(min(latencies)) if latencies else None,
        "lateral_head_shift_detected": lateral_shift_flag,
        "lateral_head_shift_max_ratio": max_shift_delta,
    }
