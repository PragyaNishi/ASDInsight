"""Unit tests for conditional response-to-name indicators."""

from __future__ import annotations

import pytest

from asdinsight.config import FeatureConfig
from asdinsight.features.response_to_name import extract_response_to_name_indicators
from asdinsight.landmarks.skeleton import build_upper_body_skeleton
from asdinsight.schemas import AudioCueEvent, FrameLandmarks, LandmarkPoint


def _make_yaw_frames(yaw_schedule: list[tuple[float, float]]) -> list[FrameLandmarks]:
    return [
        FrameLandmarks(
            frame_index=i,
            timestamp_sec=t,
            subject_detected=True,
            face_detected=True,
            head_pose_euler={"yaw": yaw, "pitch": 0.0, "roll": 0.0},
        )
        for i, (t, yaw) in enumerate(yaw_schedule)
    ]


def test_response_to_name_conditional_when_cues_absent() -> None:
    cfg = FeatureConfig()
    frames = _make_yaw_frames([(0.0, 0.0), (0.5, 2.0), (1.0, 1.0)])
    res = extract_response_to_name_indicators(frames, cfg, audio_cues=None)

    assert res["cue_available"] == 0.0
    assert res["cues_evaluated"] == 0.0
    assert res["response_flag"] is None
    assert res["mean_response_latency_sec"] is None


def test_response_to_name_detects_orienting_latency_and_non_response() -> None:
    cfg = FeatureConfig(
        response_window_sec=3.0,
        response_baseline_window_sec=0.5,
        response_min_yaw_delta_deg=12.0,
    )
    # Cue 1 at t=2.0s: head turns +25 deg at t=2.8s -> latency = 0.8s
    # Cue 2 at t=7.0s: head stays near 0 deg through t=10.5s -> no response
    schedule = [
        (1.6, 0.0),
        (1.8, 0.0),
        (2.0, 0.0),
        (2.4, 5.0),
        (2.8, 25.0),
        (6.6, 1.0),
        (7.0, 1.0),
        (8.0, 3.0),
        (9.5, 4.0),
        (10.5, 2.0),
    ]
    frames = _make_yaw_frames(schedule)
    cues = [
        AudioCueEvent(onset_sec=2.0, cue_label="name_call", source="synthetic_test"),
        AudioCueEvent(onset_sec=7.0, cue_label="name_call", source="synthetic_test"),
    ]
    res = extract_response_to_name_indicators(frames, cfg, audio_cues=cues)

    assert res["cue_available"] == 1.0
    assert res["cues_evaluated"] == pytest.approx(2.0)
    assert res["response_flag"] == pytest.approx(1.0)
    assert res["response_rate"] == pytest.approx(0.5)
    assert res["mean_response_latency_sec"] == pytest.approx(0.8)
    assert res["min_response_latency_sec"] == pytest.approx(0.8)


def test_response_to_name_pose_fallback_when_face_absent() -> None:
    cfg = FeatureConfig(response_min_yaw_delta_deg=12.0)
    frames = []
    for i, (t, hx) in enumerate([(0.8, 0.0), (1.0, 0.0), (1.5, 0.25)]):
        joints = {
            "head": LandmarkPoint(x=hx, y=-0.5, visibility=0.9),
            "left_shoulder": LandmarkPoint(x=0.3, y=-0.3, visibility=0.9),
            "right_shoulder": LandmarkPoint(x=-0.3, y=-0.3, visibility=0.9),
        }
        frames.append(
            FrameLandmarks(
                frame_index=i,
                timestamp_sec=t,
                subject_detected=True,
                pose_detected=True,
                upper_body=build_upper_body_skeleton(joints),
            )
        )
    cue = [AudioCueEvent(onset_sec=1.0, source="synthetic_test")]
    res = extract_response_to_name_indicators(frames, cfg, audio_cues=cue)
    assert res["response_flag"] == pytest.approx(1.0)
    assert res["mean_response_latency_sec"] == pytest.approx(0.5)
