"""Conditional response-to-name indicators from optional audio-onset cues."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from asdinsight.config import FeatureConfig
from asdinsight.features.common import landmark_distance_2d, safe_mean
from asdinsight.features.gaze import estimate_head_pose_deg
from asdinsight.schemas import AudioCueEvent, FrameLandmarks


def _estimate_head_yaw_with_pose_fallback(frame: FrameLandmarks) -> float | None:
    """Estimate head yaw from FaceMesh/Euler, falling back to upper-body head-shoulder offset."""
    pose_deg = estimate_head_pose_deg(frame)
    if pose_deg is not None:
        return pose_deg[0]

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
    yaw_ratio = (head.x - mid_x) / (0.5 * shoulder_w)
    return float(np.clip(yaw_ratio * 45.0, -90.0, 90.0))


def extract_response_to_name_indicators(
    frames: Sequence[FrameLandmarks],
    config: FeatureConfig,
    audio_cues: Sequence[AudioCueEvent] | None = None,
) -> dict[str, float | None]:
    """Compute latency from audio-onset cues to head-yaw orienting and response flags."""
    if not audio_cues:
        return {
            "cue_available": 0.0,
            "cues_evaluated": 0.0,
            "response_flag": None,
            "response_rate": None,
            "mean_response_latency_sec": None,
            "min_response_latency_sec": None,
        }

    yaw_samples: list[tuple[float, float]] = []
    for frame in frames:
        yaw = _estimate_head_yaw_with_pose_fallback(frame)
        if yaw is not None:
            yaw_samples.append((frame.timestamp_sec, yaw))

    if not yaw_samples:
        return {
            "cue_available": 1.0,
            "cues_evaluated": 0.0,
            "response_flag": None,
            "response_rate": None,
            "mean_response_latency_sec": None,
            "min_response_latency_sec": None,
        }

    cues_evaluated = 0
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
            "response_flag": None,
            "response_rate": None,
            "mean_response_latency_sec": None,
            "min_response_latency_sec": None,
        }

    response_rate = sum(1 for r in responses if r) / float(cues_evaluated)
    return {
        "cue_available": 1.0,
        "cues_evaluated": float(cues_evaluated),
        "response_flag": 1.0 if any(responses) else 0.0,
        "response_rate": float(response_rate),
        "mean_response_latency_sec": safe_mean(latencies),
        "min_response_latency_sec": float(min(latencies)) if latencies else None,
    }
