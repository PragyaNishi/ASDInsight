"""Unit tests for SHAP explanations and sequence saliency perturbation checks."""

from __future__ import annotations

import math

import numpy as np
import pytest

from asdinsight.landmarks.skeleton import build_upper_body_skeleton
from asdinsight.models.baselines import build_baseline_estimator, extract_feature_matrix
from asdinsight.models.explainability import (
    explain_sequence_prediction,
    explain_tabular_prediction,
)
from asdinsight.models.temporal import (
    TemporalCnnGruClassifier,
    TemporalStGcnAttentionClassifier,
    frames_to_pose_tensor,
)
from asdinsight.schemas import BehavioralFeatures, FrameLandmarks, LandmarkPoint


def test_shap_explanations_for_random_forest_and_svm_rbf() -> None:
    dicts = [
        {
            "gaze_head__gaze_cone_ratio": 0.90 - 0.03 * i,
            "motor_repetitive__wrist_movement_energy": 0.10 + 0.05 * i,
            "posture_gesture__pointing_count": 2.0,
        }
        for i in range(6)
    ] + [
        {
            "gaze_head__gaze_cone_ratio": 0.25 - 0.02 * i,
            "motor_repetitive__wrist_movement_energy": 1.80 + 0.10 * i,
            "posture_gesture__pointing_count": 0.0,
        }
        for i in range(6)
    ]
    y = np.array([0] * 6 + [1] * 6)
    X, names = extract_feature_matrix(dicts)

    sample = BehavioralFeatures(
        video_id="vid-shap-1",
        schema_version="1.0.0",
        num_frames_analyzed=30,
        valid_frame_ratio=1.0,
        gaze_head={"gaze_cone_ratio": 0.20},
        motor_repetitive={"wrist_movement_energy": 2.0},
        posture_gesture={"pointing_count": 0.0},
        missing_feature_ratio=0.0,
    )

    for model_name in ("random_forest", "svm_rbf"):
        est = build_baseline_estimator(model_name, random_seed=42)
        est.fit(X, y)
        report, sanity_ok = explain_tabular_prediction(
            est,
            sample,
            names,
            background_X=X,
            video_id="vid-shap-1",
            model_version="test-v1",
            top_k=3,
        )
        assert sanity_ok is True
        assert report.shap_sum_check_delta < 0.05
        assert "not a medical or clinical diagnosis" in report.disclaimer.lower()
        assert len(report.top_positive_factors) + len(report.top_negative_factors) >= 1


def test_sequence_saliency_and_perturbation_check() -> None:
    def _seq(amp: float) -> np.ndarray:
        frames = []
        for i in range(20):
            t = i / 15.0
            dy = amp * math.sin(2.0 * math.pi * 2.0 * t)
            joints = {
                "head": LandmarkPoint(x=0.0, y=-0.5, visibility=0.95),
                "left_shoulder": LandmarkPoint(x=0.3, y=-0.3, visibility=0.95),
                "right_shoulder": LandmarkPoint(x=-0.3, y=-0.3, visibility=0.95),
                "left_elbow": LandmarkPoint(x=0.35, y=0.0, visibility=0.95),
                "right_elbow": LandmarkPoint(x=-0.35, y=0.0, visibility=0.95),
                "left_wrist": LandmarkPoint(x=0.40, y=0.1 + dy, visibility=0.95),
                "right_wrist": LandmarkPoint(x=-0.40, y=0.1 + dy, visibility=0.95),
                "left_hip": LandmarkPoint(x=0.2, y=0.4, visibility=0.95),
                "right_hip": LandmarkPoint(x=-0.2, y=0.4, visibility=0.95),
            }
            frames.append(
                FrameLandmarks(
                    frame_index=i,
                    timestamp_sec=t,
                    subject_detected=True,
                    pose_detected=True,
                    upper_body=build_upper_body_skeleton(joints),
                    normalized=True,
                )
            )
        return frames_to_pose_tensor(frames, max_seq_len=24)

    X_seq = np.stack([_seq(0.01) for _ in range(5)] + [_seq(0.25) for _ in range(5)], axis=0)
    y = np.array([0] * 5 + [1] * 5)

    for clf, name in (
        (TemporalCnnGruClassifier(random_seed=42), "temporal_cnn_gru"),
        (TemporalStGcnAttentionClassifier(random_seed=42), "temporal_stgcn_attention"),
    ):
        clf.fit(X_seq, y)
        summary = explain_sequence_prediction(
            clf, X_seq[-1], video_id="vid-seq-1", model_name=name
        )
        assert summary.sanity_check_passed is True
        assert len(summary.temporal_saliency) == 24
        assert set(summary.top_joints.keys()) >= {"left_wrist", "right_wrist"}


def test_shap_calibrated_model_response_to_name_domain_and_unavailable_status() -> None:
    """Task 8 regressions: calibrated SHAP, response_to_name domain, perturbation delta, unavailable status."""
    from asdinsight.models.baselines import ParticipantGroupedCalibratedClassifier

    dicts = [
        {
            "gaze_head__gaze_cone_ratio": 0.90 - 0.03 * i,
            "motor_repetitive__wrist_movement_energy": 0.10 + 0.05 * i,
            "response_to_name__response_rate": 1.0,
        }
        for i in range(6)
    ] + [
        {
            "gaze_head__gaze_cone_ratio": 0.20 + 0.02 * i,
            "motor_repetitive__wrist_movement_energy": 1.80 + 0.10 * i,
            "response_to_name__response_rate": 0.0,
        }
        for i in range(6)
    ]
    y = np.array([0] * 6 + [1] * 6)
    groups = [f"s_{i}" for i in range(12)]
    X, names = extract_feature_matrix(dicts)

    sample = BehavioralFeatures(
        video_id="vid-cal-shap",
        schema_version="1.0.0",
        num_frames_analyzed=30,
        valid_frame_ratio=1.0,
        gaze_head={"gaze_cone_ratio": 0.20},
        motor_repetitive={"wrist_movement_energy": 2.0},
        response_to_name={"response_rate": 0.0},
        missing_feature_ratio=0.0,
    )

    base = build_baseline_estimator("random_forest", calibrate=False, random_seed=42)
    cal = ParticipantGroupedCalibratedClassifier(base, method="sigmoid", cv=3, random_seed=42)
    cal.fit(X, y, groups=groups)

    report, sanity_ok = explain_tabular_prediction(
        cal,
        sample,
        names,
        background_X=X,
        video_id="vid-cal-shap",
        model_version="cal-v1",
        model_name="random_forest",
        feature_schema_version="1.0.0",
        top_k=3,
    )
    assert sanity_ok is True
    assert report.explanation_status == "available"
    assert report.feature_schema_version == "1.0.0"
    assert report.model_name == "random_forest"
    assert report.perturbation_delta is not None
    assert "response_to_name" in report.domain_attributions
    assert "other" not in report.domain_attributions

    # Unsupported estimator returns explicit unavailable status instead of crashing
    class _NoProba:
        pass

    unavail, ok = explain_tabular_prediction(
        _NoProba(),
        sample,
        names,
        background_X=X,
        video_id="vid-unavail",
        model_version="bad-v1",
    )
    assert ok is False
    assert unavail.explanation_status == "unavailable"
    assert unavail.unavailable_reason is not None
