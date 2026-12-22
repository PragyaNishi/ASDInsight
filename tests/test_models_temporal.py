"""Unit tests for temporal sequence models (CNN+GRU-style & ST-GCN/Attention)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from asdinsight.landmarks.skeleton import build_upper_body_skeleton
from asdinsight.models.temporal import (
    OptionalDependencyError,
    TemporalCnnGruClassifier,
    TemporalStGcnAttentionClassifier,
    is_torch_available,
    records_to_pose_sequences,
)
from asdinsight.schemas import FrameLandmarks, LandmarkPoint, NormalizedSampleRecord


def _make_seq_record(sample_id: str, subject_id: str, label: int, amp: float) -> NormalizedSampleRecord:
    frames = []
    for i in range(24):
        t = i / 15.0
        dy = amp * math.sin(2.0 * math.pi * 2.0 * t)
        joints = {
            "head": LandmarkPoint(x=0.0, y=-0.5, visibility=0.95),
            "left_shoulder": LandmarkPoint(x=0.3, y=-0.3, visibility=0.95),
            "right_shoulder": LandmarkPoint(x=-0.3, y=-0.3, visibility=0.95),
            "left_elbow": LandmarkPoint(x=0.35, y=0.0, visibility=0.95),
            "right_elbow": LandmarkPoint(x=-0.35, y=0.0, visibility=0.95),
            "left_wrist": LandmarkPoint(x=0.40, y=0.15 + dy, visibility=0.95),
            "right_wrist": LandmarkPoint(x=-0.40, y=0.15 + dy, visibility=0.95),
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
    return NormalizedSampleRecord(
        sample_id=sample_id,
        dataset_source="MMASD",
        subject_id=subject_id,
        label=label,
        frames=frames,
    )


def test_temporal_sequence_models_fit_predict_and_saliency() -> None:
    records = [
        _make_seq_record(f"neg_{i}", f"sn_{i}", 0, amp=0.01) for i in range(6)
    ] + [
        _make_seq_record(f"pos_{i}", f"sp_{i}", 1, amp=0.20) for i in range(6)
    ]
    y = np.array([int(r.label) for r in records])
    X_seq = records_to_pose_sequences(records, max_seq_len=32)
    assert X_seq.shape == (12, 32, 9, 3)

    for clf in (
        TemporalCnnGruClassifier(backend="numpy_sklearn", random_seed=42),
        TemporalStGcnAttentionClassifier(backend="numpy_sklearn", random_seed=42),
    ):
        clf.fit(X_seq, y)
        probs = clf.predict_proba(X_seq)
        assert probs.shape == (12, 2)
        assert np.all((probs >= 0.0) & (probs <= 1.0))
        assert float(np.mean(probs[6:, 1])) > float(np.mean(probs[:6, 1]))

        j_scores, t_scores = clf.compute_saliency(X_seq[-1])
        assert j_scores.shape == (9,)
        assert t_scores.shape == (32,)
        assert np.isclose(np.sum(j_scores), 1.0, atol=1e-6)


def test_torch_backend_guard_raises_cleanly_when_missing() -> None:
    if not is_torch_available():
        X_dummy = np.zeros((4, 16, 9, 3), dtype=np.float64)
        y_dummy = np.array([0, 1, 0, 1])
        with pytest.raises(OptionalDependencyError, match="PyTorch"):
            TemporalCnnGruClassifier(backend="torch").fit(X_dummy, y_dummy)
        with pytest.raises(OptionalDependencyError, match="PyTorch"):
            TemporalStGcnAttentionClassifier(backend="torch").fit(X_dummy, y_dummy)


def test_honest_temporal_model_naming_and_non_dl_metadata() -> None:
    """Task 7 regression: handcrafted proxies are clearly labeled and NOT claimed as deep learning."""
    from asdinsight.models.temporal import (
        HandcraftedGraphSummaryClassifier,
        HandcraftedTemporalSummaryClassifier,
    )

    assert TemporalCnnGruClassifier is HandcraftedTemporalSummaryClassifier
    assert TemporalStGcnAttentionClassifier is HandcraftedGraphSummaryClassifier
    assert HandcraftedTemporalSummaryClassifier.is_deep_learning is False
    assert HandcraftedGraphSummaryClassifier.is_deep_learning is False
    assert "NOT a trainable CNN+GRU" in HandcraftedTemporalSummaryClassifier.architecture_description
    assert "NOT a trainable ST-GCN" in HandcraftedGraphSummaryClassifier.architecture_description
