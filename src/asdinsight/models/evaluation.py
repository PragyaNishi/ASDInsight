"""Evaluation metrics, calibration error, bootstrap CIs, validation threshold tuning, and 1-SE selection."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Literal

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from asdinsight.schemas import (
    ConfidenceInterval,
    EvaluationMetrics,
    ModelCandidateResult,
    ModelSelectionReport,
    NormalizedSampleRecord,
    RegressionMetrics,
    SubgroupMetrics,
)


def compute_expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error (ECE) over probability bins in [0, 1]."""
    if len(y_true) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y_true))

    for i in range(n_bins):
        low, high = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= low) & (y_prob <= high)
        else:
            mask = (y_prob >= low) & (y_prob < high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        acc = float(np.mean(y_true[mask]))
        conf = float(np.mean(y_prob[mask]))
        ece += (count / n) * abs(acc - conf)
    return float(np.clip(ece, 0.0, 1.0))


def _compute_core_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> dict[str, float | None]:
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    sensitivity = float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    precision = float(precision_score(y_true, y_pred, zero_division=0))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    if (tp + fn) > 0 and (tn + fp) > 0:
        bal_acc = 0.5 * (sensitivity + specificity)
    elif (tp + fn) > 0:
        bal_acc = sensitivity
    else:
        bal_acc = specificity
    brier = float(brier_score_loss(y_true, np.clip(y_prob, 0.0, 1.0)))
    ece = compute_expected_calibration_error(y_true, y_prob)

    roc_auc: float | None = None
    avg_precision: float | None = None
    if len(np.unique(y_true)) >= 2:
        roc_auc = float(roc_auc_score(y_true, y_prob))
        avg_precision = float(average_precision_score(y_true, y_prob))

    return {
        "sensitivity": sensitivity,
        "recall": sensitivity,
        "specificity": specificity,
        "precision": precision,
        "f1_score": f1,
        "macro_f1": macro_f1,
        "roc_auc": roc_auc,
        "average_precision": avg_precision,
        "balanced_accuracy": bal_acc,
        "brier_score": brier,
        "ece": ece,
        "cm_tn": tn,
        "cm_fp": fp,
        "cm_fn": fn,
        "cm_tp": tp,
    }


def compute_evaluation_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    *,
    threshold: float = 0.50,
    bootstrap_samples: int = 200,
    confidence_level: float = 0.95,
    random_seed: int = 42,
    evaluation_scope: Literal[
        "training",
        "validation_cv",
        "held_out_participants",
        "cross_dataset_lodo",
    ] = "validation_cv",
) -> EvaluationMetrics:
    """Compute screening metrics, calibration scores, confusion counts, and bootstrap CIs."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    if len(y_t) != len(y_p) or len(y_t) == 0:
        raise ValueError("y_true and y_prob must have identical non-zero lengths.")

    core = _compute_core_metrics(y_t, y_p, threshold)

    bootstrap_cis: dict[str, ConfidenceInterval] = {}
    if bootstrap_samples >= 20 and len(y_t) >= 4:
        rng = np.random.default_rng(random_seed)
        alpha = (1.0 - confidence_level) / 2.0
        low_q = 100.0 * alpha
        high_q = 100.0 * (1.0 - alpha)
        boot_vals: dict[str, list[float]] = defaultdict(list)

        n = len(y_t)
        for _ in range(bootstrap_samples):
            idx = rng.integers(0, n, size=n)
            m = _compute_core_metrics(y_t[idx], y_p[idx], threshold)
            for k in ("sensitivity", "specificity", "f1_score", "roc_auc", "average_precision"):
                val = m[k]
                if val is not None:
                    boot_vals[k].append(float(val))

        for k, vals in boot_vals.items():
            if len(vals) >= 10:
                arr = np.asarray(vals, dtype=np.float64)
                bootstrap_cis[k] = ConfidenceInterval(
                    lower=float(np.percentile(arr, low_q)),
                    upper=float(np.percentile(arr, high_q)),
                    confidence_level=confidence_level,
                )

    return EvaluationMetrics(
        sensitivity=float(core["sensitivity"] or 0.0),
        recall=float(core["recall"] or 0.0),
        specificity=float(core["specificity"] or 0.0),
        precision=float(core["precision"] or 0.0),
        f1_score=float(core["f1_score"] or 0.0),
        macro_f1=float(core["macro_f1"] or 0.0),
        roc_auc=core["roc_auc"],
        average_precision=core["average_precision"],
        balanced_accuracy=float(core["balanced_accuracy"] or 0.0),
        brier_score=float(core["brier_score"] or 0.0),
        ece=float(core["ece"] or 0.0),
        threshold_used=float(threshold),
        confusion_matrix_values={
            "tn": int(core["cm_tn"] or 0),
            "fp": int(core["cm_fp"] or 0),
            "fn": int(core["cm_fn"] or 0),
            "tp": int(core["cm_tp"] or 0),
        },
        num_samples=int(len(y_t)),
        positive_count=int(np.sum(y_t == 1)),
        negative_count=int(np.sum(y_t == 0)),
        evaluation_scope=evaluation_scope,
        bootstrap_cis=bootstrap_cis,
    )


def compute_regression_metrics(
    y_true: Sequence[float] | np.ndarray,
    y_pred: Sequence[float] | np.ndarray,
    *,
    subject_ids: Sequence[str] | None = None,
    evaluation_scope: Literal[
        "training",
        "validation_cv",
        "held_out_participants",
        "cross_dataset_lodo",
    ] = "validation_cv",
) -> RegressionMetrics:
    """Compute MAE, RMSE, R^2, Pearson r, and Spearman rho for continuous-target tasks."""
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.asarray(y_pred, dtype=np.float64)
    if len(y_t) != len(y_p) or len(y_t) == 0:
        raise ValueError("y_true and y_pred must have identical non-zero lengths.")

    mae = float(mean_absolute_error(y_t, y_p))
    rmse = float(np.sqrt(mean_squared_error(y_t, y_p)))
    r2: float | None = None
    pearson: float | None = None
    spearman: float | None = None

    if len(y_t) >= 2 and float(np.std(y_t)) > 1e-12:
        r2 = float(r2_score(y_t, y_p))
        if float(np.std(y_p)) > 1e-12:
            p_val = float(pearsonr(y_t, y_p).statistic)
            s_val = float(spearmanr(y_t, y_p).statistic)
            pearson = p_val if np.isfinite(p_val) else None
            spearman = s_val if np.isfinite(s_val) else None

    num_subjects = len(set(subject_ids)) if subject_ids is not None else len(y_t)
    return RegressionMetrics(
        mae=mae,
        rmse=rmse,
        r2=r2,
        pearson_r=pearson,
        spearman_r=spearman,
        num_samples=int(len(y_t)),
        num_subjects=int(num_subjects),
        evaluation_scope=evaluation_scope,
    )


def tune_sensitivity_threshold(
    y_true_val: Sequence[int] | np.ndarray,
    y_prob_val: Sequence[float] | np.ndarray,
    *,
    target_sensitivity: float = 0.80,
    min_specificity: float = 0.30,
) -> float:
    """Tune decision threshold strictly on validation folds toward screening sensitivity."""
    y_t = np.asarray(y_true_val, dtype=int)
    y_p = np.asarray(y_prob_val, dtype=np.float64)
    if len(y_t) == 0 or len(np.unique(y_t)) < 2:
        return 0.50

    candidate_thresholds = np.unique(
        np.concatenate([np.linspace(0.05, 0.95, 91), np.clip(y_p, 0.01, 0.99)])
    )
    passing_target: list[tuple[float, float]] = []
    passing_min_spec: list[tuple[float, float, float]] = []

    for thr in candidate_thresholds:
        y_pred = (y_p >= thr).astype(int)
        sens = float(recall_score(y_t, y_pred, pos_label=1, zero_division=0))
        spec = float(recall_score(y_t, y_pred, pos_label=0, zero_division=0))
        if sens >= target_sensitivity and spec >= min_specificity:
            passing_target.append((spec, float(thr)))
        if spec >= min_specificity:
            passing_min_spec.append((sens + spec, sens, float(thr)))

    if passing_target:
        # Maximize specificity (and prefer higher threshold on ties) while maintaining target sensitivity.
        best_spec, best_thr = max(passing_target, key=lambda x: (x[0], x[1]))
        _ = best_spec
        return float(np.clip(best_thr, 0.05, 0.95))

    if passing_min_spec:
        _, _, best_thr = max(passing_min_spec, key=lambda x: (x[1], x[0], x[2]))
        return float(np.clip(best_thr, 0.05, 0.95))

    return 0.35


def compute_subgroup_metrics(
    records: Sequence[NormalizedSampleRecord],
    indices: Sequence[int],
    y_true: Sequence[int] | np.ndarray,
    y_prob: Sequence[float] | np.ndarray,
    *,
    threshold: float,
    subgroup_column: str = "dataset_source",
    bootstrap_samples: int = 100,
) -> list[SubgroupMetrics]:
    """Summarize metrics across subgroups (e.g., dataset_source or metadata fields)."""
    y_t = np.asarray(y_true, dtype=int)
    y_p = np.asarray(y_prob, dtype=np.float64)

    grouped: dict[str, list[int]] = defaultdict(list)
    for pos, rec_idx in enumerate(indices):
        rec = records[rec_idx]
        if subgroup_column == "dataset_source":
            val = rec.dataset_source
        else:
            raw_val = rec.metadata.get(subgroup_column)
            val = str(raw_val) if raw_val is not None else "unknown"
        grouped[str(val)].append(pos)

    out: list[SubgroupMetrics] = []
    for sub_val in sorted(grouped.keys()):
        positions = grouped[sub_val]
        if len(positions) < 2:
            continue
        m = compute_evaluation_metrics(
            y_t[positions],
            y_p[positions],
            threshold=threshold,
            bootstrap_samples=bootstrap_samples,
        )
        out.append(
            SubgroupMetrics(
                subgroup_column=subgroup_column,
                subgroup_value=sub_val,
                metrics=m,
            )
        )
    return out


def select_model_by_one_se_rule(
    candidates: Sequence[ModelCandidateResult],
    *,
    primary_metric: str = "roc_auc",
    selection_rule: Literal["1_se_parsimony", "best_score"] = "1_se_parsimony",
) -> ModelSelectionReport:
    """Select the simplest model within 1 standard error of the highest CV score."""
    if not candidates:
        raise ValueError("Cannot select a model from an empty candidate list.")

    best_cand = max(candidates, key=lambda c: (c.mean_cv_score, -c.complexity_rank))
    one_se_threshold = best_cand.mean_cv_score - best_cand.se_cv_score

    if selection_rule == "best_score":
        selected = best_cand
    else:
        eligible = [c for c in candidates if c.mean_cv_score >= (one_se_threshold - 1e-12)]
        selected = min(eligible, key=lambda c: (c.complexity_rank, -c.mean_cv_score))

    return ModelSelectionReport(
        primary_metric=primary_metric,
        best_model_name=best_cand.model_name,
        best_mean_score=best_cand.mean_cv_score,
        best_se_score=best_cand.se_cv_score,
        one_se_threshold=one_se_threshold,
        selected_model_name=selected.model_name,
        selection_rule=selection_rule,
        candidates=list(candidates),
    )
