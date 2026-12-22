"""Unit tests for evaluation metrics, validation threshold tuning, subgroups, and 1-SE selection."""

from __future__ import annotations

import numpy as np
import pytest

from asdinsight.models.evaluation import (
    compute_evaluation_metrics,
    compute_subgroup_metrics,
    select_model_by_one_se_rule,
    tune_sensitivity_threshold,
)
from asdinsight.schemas import ModelCandidateResult, NormalizedSampleRecord


def test_evaluation_metrics_and_bootstrap_cis() -> None:
    y_true = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    y_prob = np.array([0.10, 0.20, 0.30, 0.60, 0.45, 0.70, 0.85, 0.90])

    metrics = compute_evaluation_metrics(
        y_true, y_prob, threshold=0.40, bootstrap_samples=100, random_seed=42
    )
    assert metrics.sensitivity == pytest.approx(1.0)
    assert metrics.specificity == pytest.approx(0.75)
    assert metrics.roc_auc is not None and metrics.roc_auc > 0.85
    assert 0.0 <= metrics.brier_score <= 1.0
    assert 0.0 <= metrics.ece <= 1.0
    assert "sensitivity" in metrics.bootstrap_cis
    ci = metrics.bootstrap_cis["sensitivity"]
    assert 0.0 <= ci.lower <= ci.upper <= 1.0


def test_validation_threshold_tuning_targets_sensitivity() -> None:
    y_val = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    # All positives lie between 0.35 and 0.65 -> default 0.50 misses two positives!
    y_prob_val = np.array([0.05, 0.15, 0.20, 0.30, 0.35, 0.40, 0.55, 0.65])

    thr = tune_sensitivity_threshold(y_val, y_prob_val, target_sensitivity=1.0, min_specificity=0.50)
    assert thr <= 0.35
    metrics = compute_evaluation_metrics(y_val, y_prob_val, threshold=thr, bootstrap_samples=0)
    assert metrics.sensitivity == pytest.approx(1.0)
    assert metrics.specificity >= 0.50


def test_subgroup_metrics_and_one_se_parsimony_selection() -> None:
    records = [
        NormalizedSampleRecord(
            sample_id=f"r_{i}",
            dataset_source="MMASD" if i < 4 else "DREAM",
            subject_id=f"s_{i}",
            label=i % 2,
        )
        for i in range(8)
    ]
    y_true = np.array([r.label for r in records], dtype=int)
    y_prob = np.array([0.1, 0.8, 0.2, 0.9, 0.2, 0.7, 0.3, 0.85])
    subgroups = compute_subgroup_metrics(
        records, list(range(8)), y_true, y_prob, threshold=0.5, subgroup_column="dataset_source"
    )
    assert {s.subgroup_value for s in subgroups} == {"DREAM", "MMASD"}

    dummy_metrics = compute_evaluation_metrics(y_true, y_prob, threshold=0.5, bootstrap_samples=0)
    simple = ModelCandidateResult(
        model_name="logistic_regression",
        complexity_rank=1,
        cv_primary_scores=[0.84, 0.86, 0.85],
        mean_cv_score=0.85,
        se_cv_score=0.006,
        tuned_threshold=0.45,
        oof_metrics=dummy_metrics,
    )
    complex_best = ModelCandidateResult(
        model_name="temporal_stgcn_attention",
        complexity_rank=5,
        cv_primary_scores=[0.81, 0.93, 0.87],
        mean_cv_score=0.87,
        se_cv_score=0.035,  # 1-SE threshold = 0.87 - 0.035 = 0.835 -> simple (0.85) qualifies!
        tuned_threshold=0.45,
        oof_metrics=dummy_metrics,
    )
    report = select_model_by_one_se_rule([complex_best, simple], selection_rule="1_se_parsimony")
    assert report.best_model_name == "temporal_stgcn_attention"
    assert report.selected_model_name == "logistic_regression"


def test_average_precision_missing_class_fold_and_regression_metrics() -> None:
    """Task 3 regressions: AP, confusion matrix, no metric mixing on single-class folds, regression metrics."""
    from asdinsight.models.evaluation import compute_regression_metrics
    from asdinsight.models.trainer import _score_primary_metric

    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.4, 0.6, 0.8, 0.9])
    m = compute_evaluation_metrics(
        y_true, y_prob, threshold=0.5, bootstrap_samples=0, evaluation_scope="held_out_participants"
    )
    assert m.average_precision == pytest.approx(1.0)
    assert m.recall == pytest.approx(1.0)
    assert m.macro_f1 == pytest.approx(1.0)
    assert m.confusion_matrix_values == {"tn": 3, "fp": 0, "fn": 0, "tp": 3}
    assert m.evaluation_scope == "held_out_participants"

    # Single-class fold must return (None, reason), never substitute balanced_accuracy
    single_m = compute_evaluation_metrics(
        np.array([1, 1, 1]), np.array([0.8, 0.7, 0.9]), threshold=0.5, bootstrap_samples=0
    )
    assert single_m.roc_auc is None
    assert single_m.average_precision is None
    auc_score, auc_err = _score_primary_metric(single_m, "roc_auc")
    ap_score, ap_err = _score_primary_metric(single_m, "average_precision")
    assert auc_score is None and auc_err is not None
    assert ap_score is None and ap_err is not None

    reg_m = compute_regression_metrics(
        [10.0, 12.0, 15.0, 18.0],
        [10.5, 11.5, 14.5, 18.5],
        subject_ids=["u1", "u2", "u3", "u4"],
        evaluation_scope="validation_cv",
    )
    assert reg_m.mae == pytest.approx(0.5)
    assert reg_m.rmse == pytest.approx(0.5)
    assert reg_m.r2 is not None and reg_m.r2 > 0.95
    assert reg_m.pearson_r is not None and reg_m.pearson_r > 0.98
    assert reg_m.spearman_r == pytest.approx(1.0)
    assert reg_m.num_subjects == 4
