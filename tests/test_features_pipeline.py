"""Integration tests for Phase 3 behavioral indicator feature pipeline."""

from __future__ import annotations

import pytest

from asdinsight.config import load_app_config
from asdinsight.features.pipeline import (
    extract_behavioral_features,
    extract_behavioral_features_from_frames,
)
from asdinsight.landmarks.skeleton import build_upper_body_skeleton
from asdinsight.schemas import (
    AudioCueEvent,
    FrameLandmarks,
    LandmarkExtractionResult,
    LandmarkPoint,
)


def _make_complete_frame(idx: int, t: float, yaw: float = 0.0) -> FrameLandmarks:
    face = [LandmarkPoint(x=0.0, y=0.0) for _ in range(468)]
    face[33] = LandmarkPoint(x=-0.2, y=-0.2)
    face[133] = LandmarkPoint(x=-0.06, y=-0.2)
    face[159] = LandmarkPoint(x=-0.13, y=-0.22)
    face[145] = LandmarkPoint(x=-0.13, y=-0.18)
    face[362] = LandmarkPoint(x=0.06, y=-0.2)
    face[263] = LandmarkPoint(x=0.2, y=-0.2)
    face[386] = LandmarkPoint(x=0.13, y=-0.22)
    face[374] = LandmarkPoint(x=0.13, y=-0.18)
    face[10] = LandmarkPoint(x=0.0, y=-0.45)
    face[152] = LandmarkPoint(x=0.0, y=0.3)
    face[1] = LandmarkPoint(x=0.0, y=-0.025)
    face[61] = LandmarkPoint(x=-0.1, y=0.15)
    face[291] = LandmarkPoint(x=0.1, y=0.15)
    face[13] = LandmarkPoint(x=0.0, y=0.14)
    face[14] = LandmarkPoint(x=0.0, y=0.16)
    face[55] = LandmarkPoint(x=-0.13, y=-0.28)
    face[285] = LandmarkPoint(x=0.13, y=-0.28)

    joints = {
        "head": LandmarkPoint(x=0.0, y=-0.5, visibility=0.9),
        "left_shoulder": LandmarkPoint(x=0.3, y=-0.3, visibility=0.9),
        "right_shoulder": LandmarkPoint(x=-0.3, y=-0.3, visibility=0.9),
        "left_elbow": LandmarkPoint(x=0.35, y=0.0, visibility=0.9),
        "right_elbow": LandmarkPoint(x=-0.35, y=0.0, visibility=0.9),
        "left_wrist": LandmarkPoint(x=0.35, y=0.3, visibility=0.9),
        "right_wrist": LandmarkPoint(x=-0.35, y=0.3, visibility=0.9),
        "left_hip": LandmarkPoint(x=0.2, y=0.4, visibility=0.9),
        "right_hip": LandmarkPoint(x=-0.2, y=0.4, visibility=0.9),
    }
    return FrameLandmarks(
        frame_index=idx,
        timestamp_sec=t,
        subject_detected=True,
        face_detected=True,
        pose_detected=True,
        face_landmarks=face,
        iris_left_landmarks=[LandmarkPoint(x=0.13, y=-0.2) for _ in range(5)],
        iris_right_landmarks=[LandmarkPoint(x=-0.13, y=-0.2) for _ in range(5)],
        upper_body=build_upper_body_skeleton(joints),
        head_pose_euler={"yaw": yaw, "pitch": 0.0, "roll": 0.0},
        normalized=True,
    )


def test_pipeline_excludes_exploratory_affect_from_model_features() -> None:
    cfg = load_app_config()
    frames = [_make_complete_frame(i, i / 15.0, yaw=0.0 if i < 15 else 25.0) for i in range(30)]
    extraction = LandmarkExtractionResult(
        video_id="feat-pipe-1",
        schema_version=cfg.landmarks.schema_version,
        success=True,
        total_frames=30,
        frames_with_subject=30,
        frames_with_face=30,
        frames_with_pose=30,
        frames_with_left_hand=0,
        frames_with_right_hand=0,
        subject_coverage_ratio=1.0,
        face_coverage_ratio=1.0,
        pose_coverage_ratio=1.0,
        max_consecutive_missing_frames=0,
        frames=frames,
    )

    cues = [AudioCueEvent(onset_sec=0.8, source="synthetic_test")]
    res_a = extract_behavioral_features(extraction, config=cfg, audio_cues=cues)
    res_b = extract_behavioral_features(extraction, config=cfg, audio_cues=cues)

    assert res_a.success is True
    assert res_a == res_b  # Exact determinism
    assert "facial_affect" in res_a.features.exploratory_domains
    assert "facial_affect" in res_a.features.excluded_from_risk_score

    all_flat = res_a.features.to_flat_dict(include_exploratory=True)
    model_flat = res_a.features.to_model_feature_dict()
    assert any(k.startswith("facial_affect__") for k in all_flat)
    assert not any(k.startswith("facial_affect__") for k in model_flat)
    assert res_a.features.response_to_name["response_flag"] == pytest.approx(1.0)


def test_pipeline_handles_empty_all_missing_and_low_coverage() -> None:
    cfg = load_app_config()

    empty_res = extract_behavioral_features_from_frames([], video_id="empty", config=cfg)
    assert empty_res.success is False
    assert empty_res.error_code == "empty_landmark_sequence"

    undetected_frames = [
        FrameLandmarks(frame_index=i, timestamp_sec=i * 0.1, subject_detected=False)
        for i in range(10)
    ]
    no_sub_res = extract_behavioral_features_from_frames(
        undetected_frames, video_id="no-sub", config=cfg
    )
    assert no_sub_res.success is False
    assert no_sub_res.error_code == "no_valid_subject_frames"

    # 3 valid out of 10 frames -> valid_frame_ratio=0.3 < 0.55 triggers low-ratio warning
    partial = [_make_complete_frame(i, i * 0.1) for i in range(3)] + undetected_frames[3:]
    low_cov_res = extract_behavioral_features_from_frames(
        partial, video_id="low-cov", config=cfg
    )
    assert low_cov_res.success is True
    assert any("below configured threshold" in w.lower() for w in low_cov_res.warnings)
    assert any("no audio-onset cues" in w.lower() for w in low_cov_res.warnings)


def test_missingness_distinguishes_core_optional_periodicity_and_conditional_features() -> None:
    """Task 1 regressions: absent audio/iris/periodicity must not fail core quality gating."""
    cfg = load_app_config()

    # 1. Valid clip without audio cues (and without iris landmarks)
    no_audio_frames = []
    for i in range(60):
        fr = _make_complete_frame(i, i / 15.0, yaw=4.0 + (2.0 if i % 5 == 0 else 0.0))
        no_audio_frames.append(fr.model_copy(update={"iris_left_landmarks": [], "iris_right_landmarks": []}))
    res_no_audio = extract_behavioral_features_from_frames(
        no_audio_frames, video_id="valid-no-audio", config=cfg, audio_cues=None
    )
    assert res_no_audio.success is True
    assert res_no_audio.features.missing_feature_ratio == pytest.approx(0.0)
    assert res_no_audio.features.missing_core_feature_count == 0
    assert res_no_audio.features.missing_core_features == []
    assert "gaze_head__iris_offset_mean" in res_no_audio.features.optional_unavailable_features
    assert "response_to_name__mean_response_latency_sec" in res_no_audio.features.conditional_unavailable_features
    # Original None values are preserved honestly (never fabricated)
    assert res_no_audio.features.response_to_name["mean_response_latency_sec"] is None
    assert res_no_audio.features.gaze_head["iris_offset_mean"] is None
    assert res_no_audio.features.overall_missing_feature_ratio is not None
    assert res_no_audio.features.overall_missing_feature_ratio > 0.10

    # 2. Valid clip with static / non-periodic wrists (no autocorrelation peaks, no bilateral speed corr)
    non_periodic_frames = []
    for i in range(90):
        fr = _make_complete_frame(i, i / 15.0, yaw=3.0 + (1.0 if i < 45 else -1.0))
        non_periodic_frames.append(
            fr.model_copy(
                update={
                    "iris_left_landmarks": [],
                    "iris_right_landmarks": [],
                }
            )
        )
    res_non_per = extract_behavioral_features_from_frames(
        non_periodic_frames, video_id="valid-non-periodic", config=cfg, audio_cues=None
    )
    assert res_non_per.success is True
    assert res_non_per.features.missing_feature_ratio <= cfg.inference.max_missing_feature_ratio
    assert res_non_per.features.missing_core_feature_count == 0
    assert res_non_per.features.overall_missing_feature_ratio is not None
    # Worst-case non-periodic clip has >0.25 overall missingness (11/36) yet 0.0 core missingness
    assert res_non_per.features.overall_missing_feature_ratio > cfg.inference.max_missing_feature_ratio
    assert res_non_per.features.motor_repetitive["wrist_autocorr_period_sec"] is None
    assert res_non_per.features.motor_repetitive["head_autocorr_period_sec"] is None
    assert "motor_repetitive__wrist_autocorr_period_sec" in res_non_per.features.periodicity_unavailable_features
    assert "motor_repetitive__head_autocorr_period_sec" in res_non_per.features.periodicity_unavailable_features

    # 3. Video with genuinely insufficient core landmarks (pose-only; no face/head pose)
    pose_only = [
        _make_complete_frame(i, i / 15.0).model_copy(
            update={
                "face_detected": False,
                "face_landmarks": [],
                "iris_left_landmarks": [],
                "iris_right_landmarks": [],
                "head_pose_euler": None,
            }
        )
        for i in range(30)
    ]
    res_pose_only = extract_behavioral_features_from_frames(
        pose_only, video_id="pose-only-missing-face", config=cfg
    )
    assert res_pose_only.features.missing_core_feature_count >= 6
    assert res_pose_only.features.missing_feature_ratio > cfg.inference.max_missing_feature_ratio
    assert "gaze_head__gaze_cone_ratio" in res_pose_only.features.missing_core_features

    # 4. Video with excessive missing core features (face-only; no upper-body pose)
    face_only = [
        _make_complete_frame(i, i / 15.0).model_copy(
            update={
                "pose_detected": False,
                "upper_body": None,
            }
        )
        for i in range(30)
    ]
    res_face_only = extract_behavioral_features_from_frames(
        face_only, video_id="face-only-missing-pose", config=cfg
    )
    assert res_face_only.features.missing_core_feature_count >= 12
    assert res_face_only.features.missing_feature_ratio > cfg.inference.max_missing_feature_ratio
    assert "motor_repetitive__wrist_movement_energy" in res_face_only.features.missing_core_features
    assert "posture_gesture__pointing_count" in res_face_only.features.missing_core_features
