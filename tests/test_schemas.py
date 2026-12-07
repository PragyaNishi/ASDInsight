"""Unit tests for ASDInsight Pydantic data contracts."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from asdinsight.schemas import (
    BehavioralFeatures,
    ExplanationReport,
    FeatureContribution,
    FrameLandmarks,
    LandmarkPoint,
    Prediction,
    QACheckResult,
    QAReport,
    VideoMetadata,
)


def test_video_metadata_contract_and_roundtrip() -> None:
    meta = VideoMetadata(
        video_id="vid-001",
        filename="sample.mp4",
        file_size_bytes=102400,
        extension="MP4",
        width=640,
        height=480,
        fps=30.0,
        frame_count=300,
        duration_sec=10.0,
        sampled_frame_count=150,
        sample_fps=15.0,
        codec="h264",
    )
    assert meta.extension == ".mp4"
    restored = VideoMetadata.model_validate_json(meta.model_dump_json())
    assert restored == meta

    with pytest.raises(ValidationError, match="extension"):
        VideoMetadata(
            video_id="vid-001",
            filename="sample.mp4",
            file_size_bytes=102400,
            extension=".",
            width=640,
            height=480,
            fps=30.0,
            frame_count=300,
            duration_sec=10.0,
            sampled_frame_count=150,
            sample_fps=15.0,
        )


def test_qa_report_status_consistency() -> None:
    check = QACheckResult(
        name="min_resolution",
        passed=True,
        severity="info",
        measured_value="640x480",
        threshold=">=320x240",
        message="Resolution meets minimum requirement.",
    )
    report = QAReport(
        video_id="vid-001",
        passed=True,
        status="passed",
        checks=[check],
        brightness_mean=120.0,
        blur_score=85.5,
        subject_coverage_ratio=0.9,
        face_coverage_ratio=0.85,
        pose_coverage_ratio=0.88,
    )
    assert report.passed is True

    with pytest.raises(ValidationError, match="status='failed'"):
        QAReport(
            video_id="vid-001",
            passed=True,
            status="failed",
            subject_coverage_ratio=0.2,
            face_coverage_ratio=0.1,
            pose_coverage_ratio=0.2,
        )

    with pytest.raises(ValidationError, match="passed=False"):
        QAReport(
            video_id="vid-001",
            passed=False,
            status="warning",
            subject_coverage_ratio=0.5,
            face_coverage_ratio=0.5,
            pose_coverage_ratio=0.5,
        )


def test_frame_landmarks_rejects_non_finite_coordinates() -> None:
    pt = LandmarkPoint(x=0.5, y=0.25, z=-0.1, visibility=0.95, presence=0.98)
    frame = FrameLandmarks(
        frame_index=0,
        timestamp_sec=0.0,
        subject_detected=True,
        subject_track_id=1,
        face_landmarks=[pt],
        normalized=True,
    )
    assert len(frame.face_landmarks) == 1

    with pytest.raises(ValidationError, match="finite"):
        LandmarkPoint(x=math.nan, y=0.1, z=0.0)


def test_behavioral_features_flatten_and_finite_validation() -> None:
    feats = BehavioralFeatures(
        video_id="vid-001",
        schema_version="1.0.0",
        num_frames_analyzed=150,
        valid_frame_ratio=0.92,
        gaze_head={"frontal_ratio": 0.75, "yaw_std_deg": 8.2},
        facial_affect={"smile_ratio": None},
        motor_repetitive={"wrist_dominant_freq_hz": 1.5},
        posture_gesture={"torso_sway_rms": 0.04},
        missing_feature_ratio=0.2,
    )
    flat = feats.to_flat_dict()
    assert flat["gaze_head__frontal_ratio"] == 0.75
    assert flat["facial_affect__smile_ratio"] is None

    with pytest.raises(ValidationError, match="finite"):
        BehavioralFeatures(
            video_id="vid-001",
            schema_version="1.0.0",
            num_frames_analyzed=10,
            valid_frame_ratio=0.5,
            motor_repetitive={"wrist_dominant_freq_hz": float("inf")},
            missing_feature_ratio=0.0,
        )


def test_prediction_tier_and_score_invariants() -> None:
    insufficient = Prediction(
        video_id="vid-001",
        model_version="untrained-schema-test",
        feature_schema_version="1.0.0",
        screening_score=None,
        indicator_tier="insufficient_quality",
        confidence=0.0,
        is_calibrated=False,
        ood_warnings=["Video failed minimum face coverage QA check."],
    )
    assert insufficient.screening_score is None
    assert "not a medical or clinical diagnosis" in insufficient.disclaimer.lower()

    with pytest.raises(ValidationError, match="screening_score must be None"):
        Prediction(
            video_id="vid-001",
            model_version="schema-test",
            feature_schema_version="1.0.0",
            screening_score=0.5,
            indicator_tier="insufficient_quality",
            confidence=0.5,
        )

    with pytest.raises(ValidationError, match="screening_score is required"):
        Prediction(
            video_id="vid-001",
            model_version="schema-test",
            feature_schema_version="1.0.0",
            screening_score=None,
            indicator_tier="inconclusive",
            confidence=0.4,
        )


def test_explanation_report_contract_and_shap_validation() -> None:
    contrib = FeatureContribution(
        feature_name="motor_repetitive__wrist_dominant_freq_hz",
        domain="motor_repetitive",
        feature_value=2.4,
        shap_value=0.08,
        direction="increases_indicator",
        human_readable_summary="Elevated periodic wrist motion relative to reference.",
    )
    report = ExplanationReport(
        video_id="vid-001",
        model_version="schema-test",
        base_value=0.30,
        predicted_score=0.38,
        shap_sum_check_delta=1e-6,
        top_positive_factors=[contrib],
        top_negative_factors=[],
        domain_attributions={"motor_repetitive": 0.08},
        narrative_summary="Schema contract verification payload.",
    )
    assert report.shap_sum_check_delta < 1e-4

    with pytest.raises(ValidationError, match="finite"):
        FeatureContribution(
            feature_name="gaze_head__frontal_ratio",
            domain="gaze_head",
            feature_value=0.5,
            shap_value=math.nan,
            direction="neutral",
            human_readable_summary="Invalid NaN test.",
        )
