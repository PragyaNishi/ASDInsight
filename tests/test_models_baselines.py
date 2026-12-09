"""Unit tests for feature-based baselines (Random Forest and SVM RBF)."""

from __future__ import annotations

import numpy as np
import pytest

from asdinsight.models.baselines import (
    build_baseline_estimator,
    extract_feature_matrix,
    predict_positive_proba,
)
from asdinsight.schemas import BehavioralFeatures


def _make_feature_obj(vid: str, energy: float, gaze: float, missing_energy: bool = False) -> BehavioralFeatures:
    return BehavioralFeatures(
        video_id=vid,
        schema_version="1.0.0",
        num_frames_analyzed=30,
        valid_frame_ratio=1.0,
        gaze_head={"gaze_cone_ratio": gaze},
        facial_affect={"mouth_aspect_range": 0.99},  # Exploratory -> must be excluded
        motor_repetitive={"wrist_movement_energy": None if missing_energy else energy},
        posture_gesture={"pointing_count": 1.0 if gaze > 0.5 else 0.0},
        response_to_name={"cue_available": 0.0},
        missing_feature_ratio=0.0,
    )


def test_extract_feature_matrix_excludes_exploratory_facial_affect() -> None:
    feats = [
        _make_feature_obj("v1", 0.1, 0.9),
        _make_feature_obj("v2", 1.5, 0.2, missing_energy=True),
    ]
    mat, names = extract_feature_matrix(feats)
    assert not any(n.startswith("facial_affect__") for n in names)
    assert mat.shape == (2, len(names))
    energy_col = names.index("motor_repetitive__wrist_movement_energy")
    assert np.isnan(mat[1, energy_col])


def test_random_forest_and_svm_rbf_fit_and_predict_deterministically() -> None:
    feats = [
        _make_feature_obj(f"neg_{i}", 0.1 + 0.02 * i, 0.85 - 0.02 * i)
        for i in range(6)
    ] + [
        _make_feature_obj(f"pos_{i}", 1.5 + 0.1 * i, 0.25 - 0.02 * i, missing_energy=(i == 0))
        for i in range(6)
    ]
    y = np.array([0] * 6 + [1] * 6)
    X, _ = extract_feature_matrix(feats)

    for model_name in ("random_forest", "svm_rbf"):
        est_a = build_baseline_estimator(model_name, random_seed=42)
        est_b = build_baseline_estimator(model_name, random_seed=42)
        est_a.fit(X, y)
        est_b.fit(X, y)

        probs_a = predict_positive_proba(est_a, X)
        probs_b = predict_positive_proba(est_b, X)
        assert probs_a.shape == (12,)
        assert np.all((probs_a >= 0.0) & (probs_a <= 1.0))
        assert np.allclose(probs_a, probs_b)
        assert float(np.mean(probs_a[6:])) > float(np.mean(probs_a[:6]))
