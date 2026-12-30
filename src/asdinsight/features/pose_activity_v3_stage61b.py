"""Isolated Stage 6.1B controlled v2 vs v3 training and evaluation runner.

STRICT PRESERVATION & RESEARCH BOUNDARIES:
- Offline, exploratory, NON-DIAGNOSTIC 11-class motor activity recognition ONLY.
- Never modifies v0.4.0, v1, v2 artifacts/manifests/code, or Stage 6.1A outputs.
- Writes ALL outputs strictly under artifacts/models/research_mmasd_activity_romp2d_v3/stage61b/.
- Refuses to overwrite existing non-empty stage61b/ outputs.
- Keeps SVC(probability=False) and labels all other model probabilities UNCALIBRATED.
- Fits ALL preprocessing (imputation, scaling, collinearity pruning, feature selection, tuning)
  strictly inside each outer training fold with grouped inner CV (`groups=subject_id`).
- Treats lr_asym strictly as an informational warning (NOT a strict quality exclusion).
- Labels Cohort C_excl_lr explicitly as a geometry-warning sensitivity cohort (NOT clean/unbiased).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from asdinsight.features.pose_activity_v2 import POSE_ACTIVITY_V2_FEATURE_NAMES
from asdinsight.features.pose_activity_v2_experiment import (
    DEFAULT_RANDOM_SEED,
    FPS_SCENARIOS,
    MMASD_11_CLASSES,
    V2_ARTIFACT_ROOT,
    V2_PREP_DIR,
    CvSplitPlan,
    FpsScenarioName,
    ScenarioClipRecord,
    ScenarioManifest,
    build_and_validate_cv_splits,
    collect_package_versions,
    sha256_file,
    validate_inner_grouped_splits,
    verify_v1_artifact_integrity,
)
from asdinsight.features.pose_activity_v3 import (
    POSE_ACTIVITY_V3_FEATURE_NAMES,
    POSE_ACTIVITY_V3_SCHEMA_VERSION,
)

V2_STAGE52_DIR = V2_ARTIFACT_ROOT / "stage52_runs"
V3_STAGE61A_DIR = Path("artifacts/models/research_mmasd_activity_romp2d_v3/stage61a")
V3_STAGE61B_DIR = Path("artifacts/models/research_mmasd_activity_romp2d_v3/stage61b")
BOOTSTRAP_SEED = 20261227
BOOTSTRAP_DRAWS = 2000


class FoldLocalCollinearityPruner(BaseEstimator, TransformerMixin):
    """Prune collinear features (`|r| >= threshold`) strictly using outer training data.

    Tie-break is deterministic: keeps the feature with higher ANOVA F-score on `X_train`
    (then smaller column index). Never sees validation data.
    """

    def __init__(self, threshold: float = 0.85, feature_names: tuple[str, ...] = ()) -> None:
        self.threshold = threshold
        self.feature_names = feature_names

    def fit(self, X: np.ndarray, y: Any = None) -> FoldLocalCollinearityPruner:
        X_arr = np.asarray(X, dtype=np.float64)
        n_feat = X_arr.shape[1]
        if y is not None:
            scores, _ = f_classif(X_arr, np.asarray(y))
            scores = np.where(np.isfinite(scores), scores, 0.0)
        else:
            scores = np.var(X_arr, axis=0)
        # Order features highest-score first (tie-break: lower index)
        order = sorted(range(n_feat), key=lambda i: (-float(scores[i]), i))
        with np.errstate(invalid="ignore"):
            corr = np.corrcoef(X_arr, rowvar=False)
        corr = np.where(np.isfinite(corr), corr, 0.0)
        kept: list[int] = []
        for idx in order:
            if all(abs(float(corr[idx, k])) < self.threshold for k in kept):
                kept.append(idx)
        kept.sort()
        self.kept_indices_ = np.asarray(kept, dtype=int)
        dropped = [i for i in range(n_feat) if i not in set(kept)]
        self.dropped_indices_ = np.asarray(dropped, dtype=int)
        if self.feature_names and len(self.feature_names) == n_feat:
            self.kept_names_ = [self.feature_names[i] for i in kept]
            self.dropped_names_ = [self.feature_names[i] for i in dropped]
        else:
            self.kept_names_ = [str(i) for i in kept]
            self.dropped_names_ = [str(i) for i in dropped]
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, dtype=np.float64)[:, self.kept_indices_]


def _get_model_configs(seed: int = DEFAULT_RANDOM_SEED) -> dict[str, dict[str, Any]]:
    return {
        "dummy_most_frequent": {
            "estimator": "DummyClassifier",
            "needs_scaling": False,
            "fixed_params": {"strategy": "most_frequent"},
            "param_grid": {},
            "has_proba": True,
        },
        "dummy_stratified": {
            "estimator": "DummyClassifier",
            "needs_scaling": False,
            "fixed_params": {"strategy": "stratified", "random_state": seed},
            "param_grid": {},
            "has_proba": True,
        },
        "logistic_regression": {
            "estimator": "LogisticRegression",
            "needs_scaling": True,
            "fixed_params": {"class_weight": "balanced", "max_iter": 2000, "random_state": seed},
            "param_grid": {"clf__C": [0.1, 1.0, 10.0]},
            "has_proba": True,
        },
        "svm_rbf": {
            "estimator": "SVC",
            "needs_scaling": True,
            "fixed_params": {
                "kernel": "rbf",
                "class_weight": "balanced",
                "probability": False,
                "random_state": seed,
            },
            "param_grid": {"clf__C": [0.5, 1.0, 5.0], "clf__gamma": ["scale", "auto"]},
            "has_proba": False,
        },
        "random_forest": {
            "estimator": "RandomForestClassifier",
            "needs_scaling": False,
            "fixed_params": {
                "class_weight": "balanced_subsample",
                "n_estimators": 200,
                "random_state": seed,
                "n_jobs": 1,
            },
            "param_grid": {"clf__max_depth": [8, 12, None], "clf__min_samples_leaf": [1, 3]},
            "has_proba": True,
        },
        "hist_gradient_boosting": {
            "estimator": "HistGradientBoostingClassifier",
            "needs_scaling": False,
            "fixed_params": {
                "class_weight": "balanced",
                "max_iter": 150,
                "random_state": seed,
            },
            "param_grid": {
                "clf__max_depth": [3, 5],
                "clf__learning_rate": [0.05, 0.1],
                "clf__min_samples_leaf": [15],
            },
            "has_proba": True,
        },
    }


def _make_estimator(cfg: dict[str, Any]) -> Any:
    est = cfg["estimator"]
    p = cfg["fixed_params"]
    if est == "DummyClassifier":
        return DummyClassifier(**p)
    if est == "LogisticRegression":
        return LogisticRegression(**p)
    if est == "SVC":
        return SVC(**p)
    if est == "RandomForestClassifier":
        return RandomForestClassifier(**p)
    if est == "HistGradientBoostingClassifier":
        return HistGradientBoostingClassifier(**p)
    raise ValueError(f"Unsupported estimator: {est}")


def _build_pipeline(
    cfg: dict[str, Any],
    feature_names: tuple[str, ...],
    fs_mode: str = "none",
) -> Pipeline:
    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if fs_mode == "collinearity_085":
        steps.append(("fs", FoldLocalCollinearityPruner(threshold=0.85, feature_names=feature_names)))
    elif fs_mode == "selectk_18":
        steps.append(("fs", SelectKBest(score_func=f_classif, k=min(18, len(feature_names)))))
    elif fs_mode != "none":
        raise ValueError(f"Unknown fs_mode: {fs_mode}")
    if cfg["needs_scaling"]:
        steps.append(("scaler", StandardScaler()))
    steps.append(("clf", _make_estimator(cfg)))
    return Pipeline(steps=steps)


def _align_cols(mat: np.ndarray, model_classes: list[str], target_classes: list[str]) -> np.ndarray:
    if model_classes == target_classes:
        return mat
    idx = {c: i for i, c in enumerate(model_classes)}
    return mat[:, [idx[c] for c in target_classes]]


def _verify_v2_checksums() -> tuple[bool, int, list[str]]:
    cs_path = V2_STAGE52_DIR / "checksums_sha256.json"
    cs_map = json.loads(cs_path.read_text(encoding="utf-8"))
    bad: list[str] = []
    for rel, expected in cs_map.items():
        p = V2_STAGE52_DIR / rel
        if not p.exists() or sha256_file(p).lower() != expected.lower():
            bad.append(rel)
    return len(bad) == 0, len(cs_map), bad


def _cm_metrics(cm: np.ndarray) -> tuple[float, float, float]:
    """Exact (macro_f1, balanced_accuracy, accuracy) from an (K, K) confusion matrix."""
    tp = np.diag(cm).astype(np.float64)
    row = cm.sum(axis=1).astype(np.float64)
    col = cm.sum(axis=0).astype(np.float64)
    denom = row + col
    f1 = np.where(denom > 0.0, 2.0 * tp / np.where(denom > 0.0, denom, 1.0), 0.0).mean()
    present = row > 0.0
    bal = float((tp[present] / row[present]).mean()) if np.any(present) else 0.0
    tot = float(row.sum())
    acc = float(tp.sum() / tot) if tot > 0.0 else 0.0
    return float(f1), bal, acc


def _per_participant_cms(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subjects: np.ndarray,
    labels: list[str],
) -> tuple[list[str], np.ndarray]:
    k = len(labels)
    lbl_idx = {c: i for i, c in enumerate(labels)}
    yt = np.asarray([lbl_idx[str(c)] for c in y_true], dtype=np.int64)
    yp = np.asarray([lbl_idx[str(c)] for c in y_pred], dtype=np.int64)
    uniq_s = sorted(set(subjects.tolist()))
    cms = np.zeros((len(uniq_s), k, k), dtype=np.int64)
    for si, s in enumerate(uniq_s):
        mask = subjects == s
        cms[si] = np.bincount(yt[mask] * k + yp[mask], minlength=k * k).reshape(k, k)
    return uniq_s, cms


def _participant_cluster_bootstrap(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subjects: np.ndarray,
    labels: list[str],
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    uniq_s, p_cms = _per_participant_cms(y_true, y_pred, subjects, labels)
    n_s = len(uniq_s)
    macros = np.empty(n_boot, dtype=np.float64)
    bals = np.empty(n_boot, dtype=np.float64)
    accs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, n_s, size=n_s)
        counts = np.bincount(draw, minlength=n_s)
        cm = np.tensordot(counts, p_cms, axes=1)
        macros[b], bals[b], accs[b] = _cm_metrics(cm)
    return {
        "macro_f1": {
            "mean": round(float(macros.mean()), 4),
            "ci95_low": round(float(np.percentile(macros, 2.5)), 4),
            "ci95_high": round(float(np.percentile(macros, 97.5)), 4),
        },
        "balanced_accuracy": {
            "mean": round(float(bals.mean()), 4),
            "ci95_low": round(float(np.percentile(bals, 2.5)), 4),
            "ci95_high": round(float(np.percentile(bals, 97.5)), 4),
        },
        "accuracy": {
            "mean": round(float(accs.mean()), 4),
            "ci95_low": round(float(np.percentile(accs, 2.5)), 4),
            "ci95_high": round(float(np.percentile(accs, 97.5)), 4),
        },
    }


def _paired_participant_bootstrap(
    y_true: np.ndarray,
    pred_a: np.ndarray,  # e.g., v2
    pred_b: np.ndarray,  # e.g., v3
    subjects: np.ndarray,
    labels: list[str],
    n_boot: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Paired delta (B - A) using IDENTICAL participant draws."""
    rng = np.random.default_rng(seed)
    uniq_a, cms_a = _per_participant_cms(y_true, pred_a, subjects, labels)
    uniq_b, cms_b = _per_participant_cms(y_true, pred_b, subjects, labels)
    if uniq_a != uniq_b:
        raise RuntimeError("Participant set mismatch in paired bootstrap.")
    n_s = len(uniq_a)
    d_macro = np.empty(n_boot, dtype=np.float64)
    d_bal = np.empty(n_boot, dtype=np.float64)
    d_acc = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        draw = rng.integers(0, n_s, size=n_s)
        counts = np.bincount(draw, minlength=n_s)
        ma, ba, aa = _cm_metrics(np.tensordot(counts, cms_a, axes=1))
        mb, bb, ab = _cm_metrics(np.tensordot(counts, cms_b, axes=1))
        d_macro[b] = mb - ma
        d_bal[b] = bb - ba
        d_acc[b] = ab - aa

    oma, oba, oaa = _cm_metrics(cms_a.sum(axis=0))
    omb, obb, oab = _cm_metrics(cms_b.sum(axis=0))

    def _pack(obs: float, dist: np.ndarray) -> dict[str, Any]:
        lo, hi = float(np.percentile(dist, 2.5)), float(np.percentile(dist, 97.5))
        return {
            "delta_b_minus_a": round(obs, 4),
            "ci95_low": round(lo, 4),
            "ci95_high": round(hi, 4),
            "ci_excludes_zero": bool(lo > 0.0 or hi < 0.0),
            "p_b_gt_a": round(float(np.mean(dist > 0.0)), 4),
        }

    return {
        "n_participants": n_s,
        "n_clips": int(len(y_true)),
        "n_boot": n_boot,
        "seed": seed,
        "macro_f1": _pack(omb - oma, d_macro),
        "balanced_accuracy": _pack(obb - oba, d_bal),
        "accuracy": _pack(oab - oaa, d_acc),
    }


def _compute_participant_accuracy(y_true: list[str], y_pred: list[str], subjs: list[str]) -> dict[str, Any]:
    by_s: dict[str, list[bool]] = defaultdict(list)
    for yt, yp, s in zip(y_true, y_pred, subjs):
        by_s[s].append(yt == yp)
    accs = [sum(v) / len(v) for _, v in sorted(by_s.items())]
    return {
        "n_participants": len(accs),
        "mean": round(float(np.mean(accs)), 4),
        "std": round(float(np.std(accs)), 4),
        "median": round(float(np.median(accs)), 4),
        "min": round(float(np.min(accs)), 4),
        "max": round(float(np.max(accs)), 4),
        "per_participant": {s: round(sum(v) / len(v), 4) for s, v in sorted(by_s.items())},
    }


def _run_cv_experiment(
    *,
    exp_tag: str,
    model_name: str,
    cfg: dict[str, Any],
    feature_names: tuple[str, ...],
    fmap: dict[str, dict[str, Any]],
    folds: list[dict[str, Any]],
    out_dir: Path,
    fs_mode: str = "none",
    target_classes: list[str],
    run_bootstrap: bool = True,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_path = out_dir / "oof_predictions.json"
    rep_path = out_dir / "evaluation_report.json"
    if oof_path.exists() and rep_path.exists():
        saved_rep = json.loads(rep_path.read_text(encoding="utf-8"))
        saved_oof = json.loads(oof_path.read_text(encoding="utf-8"))
        if saved_rep.get("exp_tag") == exp_tag and saved_rep.get("model_name") == model_name:
            return {"report": saved_rep, "oof": saved_oof}
    oof_clip_ids: list[str] = []
    oof_subjs: list[str] = []
    oof_folds: list[int] = []
    oof_true: list[str] = []
    oof_pred: list[str] = []
    oof_probas: list[np.ndarray] = []
    oof_decs: list[np.ndarray] = []
    train_macros: list[float] = []
    fold_metrics: list[dict[str, Any]] = []
    fold_fs_info: list[dict[str, Any]] = []
    best_params_list: list[dict[str, Any]] = []

    for f in folds:
        tr_ids: list[str] = list(f["train_clip_ids"])
        va_ids: list[str] = list(f["val_clip_ids"])
        # Strict leakage guard on EVERY fold
        if set(tr_ids) & set(va_ids):
            raise RuntimeError(f"Clip leakage in {exp_tag}/{model_name} fold {f['fold_index']}")
        tr_subjs = {fmap[c]["subject_id"] for c in tr_ids}
        va_subjs = {fmap[c]["subject_id"] for c in va_ids}
        if tr_subjs & va_subjs:
            raise RuntimeError(f"Participant leakage in {exp_tag}/{model_name} fold {f['fold_index']}")
        tr_sess = {(fmap[c]["subject_id"], fmap[c]["session_id"]) for c in tr_ids}
        va_sess = {(fmap[c]["subject_id"], fmap[c]["session_id"]) for c in va_ids}
        if tr_sess & va_sess:
            raise RuntimeError(f"Session leakage in {exp_tag}/{model_name} fold {f['fold_index']}")
        if {fmap[c]["activity_label"] for c in tr_ids} != set(target_classes):
            raise RuntimeError(f"Missing train class in {exp_tag}/{model_name} fold {f['fold_index']}")
        if {fmap[c]["activity_label"] for c in va_ids} != set(target_classes):
            raise RuntimeError(f"Missing val class in {exp_tag}/{model_name} fold {f['fold_index']}")

        X_tr = np.asarray([fmap[c]["features"] for c in tr_ids], dtype=np.float64)
        y_tr = [fmap[c]["activity_label"] for c in tr_ids]
        g_tr = [fmap[c]["subject_id"] for c in tr_ids]
        X_va = np.asarray([fmap[c]["features"] for c in va_ids], dtype=np.float64)
        y_va = [fmap[c]["activity_label"] for c in va_ids]
        g_va = [fmap[c]["subject_id"] for c in va_ids]

        pipe = _build_pipeline(cfg, feature_names, fs_mode=fs_mode)
        if cfg["param_grid"]:
            inner_splits = validate_inner_grouped_splits(y_tr, g_tr, n_splits=3)
            gs = GridSearchCV(
                estimator=pipe,
                param_grid=cfg["param_grid"],
                scoring="f1_macro",
                cv=inner_splits,
                refit=True,
                n_jobs=1,
            )
            gs.fit(X_tr, y_tr, groups=g_tr)
            best_pipe = gs.best_estimator_
            bp = dict(gs.best_params_)
        else:
            pipe.fit(X_tr, y_tr)
            best_pipe = pipe
            bp = dict(cfg["fixed_params"])

        best_params_list.append(bp)
        if fs_mode == "collinearity_085":
            fs = best_pipe.named_steps["fs"]
            fold_fs_info.append(
                {
                    "fold_index": f["fold_index"],
                    "kept_features": list(fs.kept_names_),
                    "dropped_features": list(fs.dropped_names_),
                }
            )
        elif fs_mode == "selectk_18":
            fs = best_pipe.named_steps["fs"]
            mask = fs.get_support()
            kept = [fn for fn, m in zip(feature_names, mask) if m]
            dropped = [fn for fn, m in zip(feature_names, mask) if not m]
            fold_fs_info.append(
                {"fold_index": f["fold_index"], "kept_features": kept, "dropped_features": dropped}
            )

        tr_pred = list(best_pipe.predict(X_tr))
        va_pred = list(best_pipe.predict(X_va))
        tr_mf1 = float(f1_score(y_tr, tr_pred, labels=target_classes, average="macro", zero_division=0))
        va_mf1 = float(f1_score(y_va, va_pred, labels=target_classes, average="macro", zero_division=0))
        va_bal = float(balanced_accuracy_score(y_va, va_pred))
        va_acc = float(accuracy_score(y_va, va_pred))
        train_macros.append(tr_mf1)
        fold_metrics.append(
            {
                "fold_index": int(f["fold_index"]),
                "train_clips": len(tr_ids),
                "val_clips": len(va_ids),
                "train_macro_f1": round(tr_mf1, 4),
                "val_macro_f1": round(va_mf1, 4),
                "val_balanced_accuracy": round(va_bal, 4),
                "val_accuracy": round(va_acc, 4),
                "best_params": bp,
            }
        )

        clf = best_pipe.named_steps["clf"]
        m_cls = [str(c) for c in clf.classes_]
        if cfg["has_proba"]:
            oof_probas.append(_align_cols(best_pipe.predict_proba(X_va), m_cls, target_classes))
        elif hasattr(clf, "decision_function"):
            oof_decs.append(_align_cols(best_pipe.decision_function(X_va), m_cls, target_classes))

        oof_clip_ids.extend(va_ids)
        oof_subjs.extend(g_va)
        oof_folds.extend([int(f["fold_index"])] * len(va_ids))
        oof_true.extend(y_va)
        oof_pred.extend(va_pred)

    # Sort deterministically by clip_id for exact pairing across v2/v3
    order = np.argsort(np.asarray(oof_clip_ids, dtype=object))
    oof_clip_ids = [oof_clip_ids[i] for i in order]
    oof_subjs = [oof_subjs[i] for i in order]
    oof_folds = [oof_folds[i] for i in order]
    oof_true = [oof_true[i] for i in order]
    oof_pred = [oof_pred[i] for i in order]
    if len(set(oof_clip_ids)) != len(oof_clip_ids):
        raise RuntimeError(f"Duplicate OOF clip_id in {exp_tag}/{model_name}")

    macro_f1 = float(f1_score(oof_true, oof_pred, labels=target_classes, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(oof_true, oof_pred, labels=target_classes, average="weighted", zero_division=0))
    bal_acc = float(balanced_accuracy_score(oof_true, oof_pred))
    acc = float(accuracy_score(oof_true, oof_pred))
    tr_mean = float(np.mean(train_macros))
    gap = tr_mean - macro_f1
    p_arr, r_arr, f_arr, s_arr = precision_recall_fscore_support(
        oof_true, oof_pred, labels=target_classes, zero_division=0
    )
    per_class = {
        c: {
            "precision": round(float(p_arr[i]), 4),
            "recall": round(float(r_arr[i]), 4),
            "f1": round(float(f_arr[i]), 4),
            "support": int(s_arr[i]),
        }
        for i, c in enumerate(target_classes)
    }
    cm = confusion_matrix(oof_true, oof_pred, labels=target_classes).tolist()
    f_macros = [fm["val_macro_f1"] for fm in fold_metrics]
    part_acc = _compute_participant_accuracy(oof_true, oof_pred, oof_subjs)
    boot = (
        _participant_cluster_bootstrap(
            np.asarray(oof_true, dtype=object),
            np.asarray(oof_pred, dtype=object),
            np.asarray(oof_subjs, dtype=object),
            target_classes,
        )
        if run_bootstrap
        else None
    )

    oof_payload: dict[str, Any] = {
        "exp_tag": exp_tag,
        "model_name": model_name,
        "fs_mode": fs_mode,
        "classes": target_classes,
        "probabilities_calibrated": False,
        "clip_ids": oof_clip_ids,
        "subject_ids": oof_subjs,
        "fold_ids": oof_folds,
        "y_true": oof_true,
        "y_pred": oof_pred,
    }
    if oof_probas:
        mat = np.vstack(oof_probas)[order]
        oof_payload["uncalibrated_probabilities"] = np.round(mat, 6).tolist()
    if oof_decs:
        mat = np.vstack(oof_decs)[order]
        oof_payload["decision_scores"] = np.round(mat, 6).tolist()
    (out_dir / "oof_predictions.json").write_text(json.dumps(oof_payload), encoding="utf-8")

    report: dict[str, Any] = {
        "exp_tag": exp_tag,
        "model_name": model_name,
        "fs_mode": fs_mode,
        "n_features": len(feature_names),
        "n_clips": len(oof_clip_ids),
        "n_participants": len(set(oof_subjs)),
        "non_diagnostic": True,
        "probabilities_calibrated": False,
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "accuracy": round(acc, 4),
        "train_macro_f1_mean": round(tr_mean, 4),
        "train_to_oof_macro_f1_gap": round(gap, 4),
        "fold_macro_f1_mean": round(float(np.mean(f_macros)), 4),
        "fold_macro_f1_std": round(float(np.std(f_macros)), 4),
        "fold_metrics": fold_metrics,
        "feature_selection_by_fold": fold_fs_info,
        "per_class_metrics": per_class,
        "confusion_matrix": cm,
        "classes": target_classes,
        "participant_accuracy": part_acc,
        "cluster_bootstrap_95ci": boot,
    }
    (out_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {"report": report, "oof": oof_payload}


def _build_split_plan_dicts(
    records_list: list[dict[str, Any]],
    n_splits: int,
    target_classes: list[str],
) -> tuple[bool, CvSplitPlan | None, str]:
    sc_recs = [
        ScenarioClipRecord(
            clip_id=r["clip_id"],
            subject_id=r["subject_id"],
            session_id=r["session_id"],
            activity_label=r["activity_label"],
            n_frames=int(r["n_frames"]),
            source_fps_hz=float(r["source_fps_hz"]),
            fps_source=str(r["fps_source"]),
            duration_sec=float(r["n_frames"]) / float(r["source_fps_hz"]),
            status="ok",
            complete_19=True,
        )
        for r in records_list
    ]
    try:
        plan = build_and_validate_cv_splits(sc_recs, n_splits=n_splits, expected_classes=target_classes)
        return True, plan, "ok"
    except ValueError as exc:
        return False, None, str(exc)


def _special_investigations(
    *,
    v2_oof: dict[str, Any],
    v3_oof: dict[str, Any],
    v2_rep: dict[str, Any],
    v3_rep: dict[str, Any],
    v3_expb_rep: dict[str, Any],
    v3_expb_oof: dict[str, Any],
    v3_rec_map: dict[str, dict[str, Any]],
    q_per_clip: dict[str, dict[str, Any]],
    classes: list[str],
) -> dict[str, Any]:
    target_focus = ["frog_pose_fg", "twist_pose_tw", "tree_pose_tr", "squat_sq", "chest_expansion_ce", "body_swing_bs", "sing_and_clap_sac", "drumming_dr"]
    focus_table: dict[str, Any] = {}
    for c in target_focus:
        m2 = v2_rep["per_class_metrics"][c]
        m3 = v3_rep["per_class_metrics"][c]
        mb = v3_expb_rep["per_class_metrics"][c]
        focus_table[c] = {
            "v2_matched_recall": m2["recall"],
            "v3_matched_recall": m3["recall"],
            "delta_recall_matched": round(m3["recall"] - m2["recall"], 4),
            "v2_matched_f1": m2["f1"],
            "v3_matched_f1": m3["f1"],
            "delta_f1_matched": round(m3["f1"] - m2["f1"], 4),
            "v3_expb_recall": mb["recall"],
            "v3_expb_f1": mb["f1"],
        }

    def _pair_conf(rep: dict[str, Any], a: str, b: str) -> dict[str, int]:
        ia, ib = classes.index(a), classes.index(b)
        cm = rep["confusion_matrix"]
        return {f"{a}_as_{b}": cm[ia][ib], f"{b}_as_{a}": cm[ib][ia]}

    confusions = {
        "ce_vs_bs": {
            "v2_matched": _pair_conf(v2_rep, "chest_expansion_ce", "body_swing_bs"),
            "v3_matched": _pair_conf(v3_rep, "chest_expansion_ce", "body_swing_bs"),
            "v3_expb": _pair_conf(v3_expb_rep, "chest_expansion_ce", "body_swing_bs"),
        },
        "sac_vs_dr": {
            "v2_matched": _pair_conf(v2_rep, "sing_and_clap_sac", "drumming_dr"),
            "v3_matched": _pair_conf(v3_rep, "sing_and_clap_sac", "drumming_dr"),
            "v3_expb": _pair_conf(v3_expb_rep, "sing_and_clap_sac", "drumming_dr"),
        },
    }

    # Subgroup accuracy on Exp B v3 (oblique, offscreen>=5%, implausible_bone>=5%, sudden_jump>=5%, lr_asym>=5% info)
    def _subgroup(oof: dict[str, Any], pred_fn: Any) -> dict[str, Any]:
        hits = [t == p for c, t, p in zip(oof["clip_ids"], oof["y_true"], oof["y_pred"]) if pred_fn(c)]
        n = len(hits)
        return {"n_clips": n, "accuracy": round(sum(hits) / n, 4) if n else None}

    def _geom_rate(cid: str, key: str) -> float:
        q = q_per_clip[cid]
        return q[key] / max(q["n_frames"], 1)

    subgroups_expb = {
        "oblique_true": _subgroup(v3_expb_oof, lambda c: v3_rec_map[c]["is_oblique_view"]),
        "oblique_false": _subgroup(v3_expb_oof, lambda c: not v3_rec_map[c]["is_oblique_view"]),
        "offscreen_neg_ge5pct": _subgroup(v3_expb_oof, lambda c: _geom_rate(c, "offscreen_neg_frames") >= 0.05),
        "offscreen_neg_lt5pct": _subgroup(v3_expb_oof, lambda c: _geom_rate(c, "offscreen_neg_frames") < 0.05),
        "implausible_bone_ge5pct": _subgroup(v3_expb_oof, lambda c: _geom_rate(c, "implausible_bone_frames") >= 0.05),
        "sudden_jump_ge5pct": _subgroup(v3_expb_oof, lambda c: _geom_rate(c, "sudden_jump_frames") >= 0.05),
        "lr_asym_info_ge5pct": _subgroup(v3_expb_oof, lambda c: _geom_rate(c, "lr_asym_frames") >= 0.05),
        "any_geom_excl_lr_ge5pct": _subgroup(
            v3_expb_oof,
            lambda c: any(_geom_rate(c, k) >= 0.05 for k in ("offscreen_neg_frames", "implausible_bone_frames", "sudden_jump_frames")),
        ),
        "no_geom_excl_lr_ge5pct": _subgroup(
            v3_expb_oof,
            lambda c: not any(_geom_rate(c, k) >= 0.05 for k in ("offscreen_neg_frames", "implausible_bone_frames", "sudden_jump_frames")),
        ),
    }

    return {
        "focus_classes": focus_table,
        "key_confusion_pairs": confusions,
        "subgroups_expb_v3": subgroups_expb,
    }


def run_stage61b(out_root: Path = V3_STAGE61B_DIR, *, resume_completed: bool = False) -> dict[str, Any]:
    t0 = time.time()
    v1_ok, v1_sha = verify_v1_artifact_integrity()
    if not v1_ok:
        raise RuntimeError(f"ABORT: v1 SHA-256 mismatch: {v1_sha}")
    v2_ok, v2_cnt, v2_bad = _verify_v2_checksums()
    if not v2_ok:
        raise RuntimeError(f"ABORT: v2 Stage 5.2 checksum mismatch: {v2_bad}")
    if out_root.exists() and any(out_root.iterdir()) and not resume_completed:
        raise RuntimeError(f"ABORT: Refusing to overwrite non-empty {out_root}")
    out_root.mkdir(parents=True, exist_ok=True)

    target_classes = list(MMASD_11_CLASSES)
    model_cfgs = _get_model_configs(DEFAULT_RANDOM_SEED)
    cohorts = json.loads((V3_STAGE61A_DIR / "cohorts_manifest.json").read_text(encoding="utf-8"))
    qrep = json.loads((V3_STAGE61A_DIR / "skeleton_quality_report.json").read_text(encoding="utf-8"))
    q_per_clip: dict[str, dict[str, Any]] = qrep["per_clip"]

    # Load v2 & v3 features strictly read-only
    v2_feats: dict[FpsScenarioName, dict[str, dict[str, Any]]] = {}
    v3_recs: dict[FpsScenarioName, dict[str, dict[str, Any]]] = {}
    v3_feats: dict[FpsScenarioName, dict[str, dict[str, Any]]] = {}
    v2_manifests: dict[FpsScenarioName, ScenarioManifest] = {}
    input_hashes: dict[str, str] = {}

    for sc in FPS_SCENARIOS:
        p_m = V2_PREP_DIR / f"scenario_{sc}.json"
        p_v2f = V2_STAGE52_DIR / sc / "extracted_features_complete19.json"
        p_v3f = V3_STAGE61A_DIR / f"v3_features_{sc}.json"
        input_hashes[str(p_m).replace("\\", "/")] = sha256_file(p_m)
        input_hashes[str(p_v2f).replace("\\", "/")] = sha256_file(p_v2f)
        input_hashes[str(p_v3f).replace("\\", "/")] = sha256_file(p_v3f)

        v2_manifests[sc] = ScenarioManifest.model_validate_json(p_m.read_text(encoding="utf-8"))
        d2 = json.loads(p_v2f.read_text(encoding="utf-8"))
        v2_feats[sc] = {r["clip_id"]: r for r in d2["records"]}

        d3 = json.loads(p_v3f.read_text(encoding="utf-8"))
        v3_recs[sc] = {r["clip_id"]: r for r in d3["records"]}
        v3_feats[sc] = {
            r["clip_id"]: {
                "clip_id": r["clip_id"],
                "subject_id": r["subject_id"],
                "session_id": r["session_id"],
                "activity_label": r["activity_label"],
                "n_frames": r["n_frames"],
                "source_fps_hz": r["source_fps_hz"],
                "fps_source": r["fps_source"],
                "features": [float(r["features"][k]) for k in POSE_ACTIVITY_V3_FEATURE_NAMES],
            }
            for r in d3["records"]
            if r["complete_24"]
        }

    # --- EXPERIMENT A: Matched v2 vs v3 on exact Stage 5.1.1 shared IDs & splits ---
    print("[Stage 6.1B] Running Experiment A (matched v2 vs v3)...")
    expA_results: dict[str, Any] = {}
    expA_paired: dict[str, Any] = {}
    expA_oofs: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    expA_reps: dict[tuple[str, str, str, str], dict[str, Any]] = {}

    for sc in FPS_SCENARIOS:
        shared_ids = set(cohorts[sc]["cohort_b_shared_v2_v3_ids"])
        v2_map = v2_feats[sc]
        v3_map = v3_feats[sc]
        if set(v2_map.keys()) != shared_ids or not (shared_ids <= set(v3_map.keys())):
            raise RuntimeError(f"Matched cohort mismatch in {sc}")
        for cid in shared_ids:
            if (
                v2_map[cid]["subject_id"] != v3_map[cid]["subject_id"]
                or v2_map[cid]["activity_label"] != v3_map[cid]["activity_label"]
            ):
                raise RuntimeError(f"Label/participant mismatch in {sc}/{cid}")

        m = v2_manifests[sc]
        for cv_tag, plan in (("3fold", m.cv_primary_3fold), ("4fold", m.cv_secondary_4fold)):
            fold_dicts = [f.model_dump() for f in plan.folds]
            for mname, cfg in model_cfgs.items():
                r2 = _run_cv_experiment(
                    exp_tag=f"expA_v2_{sc}_{cv_tag}",
                    model_name=mname,
                    cfg=cfg,
                    feature_names=POSE_ACTIVITY_V2_FEATURE_NAMES,
                    fmap=v2_map,
                    folds=fold_dicts,
                    out_dir=out_root / "expA_matched" / sc / cv_tag / "v2" / mname,
                    target_classes=target_classes,
                )
                r3 = _run_cv_experiment(
                    exp_tag=f"expA_v3_{sc}_{cv_tag}",
                    model_name=mname,
                    cfg=cfg,
                    feature_names=POSE_ACTIVITY_V3_FEATURE_NAMES,
                    fmap=v3_map,
                    folds=fold_dicts,
                    out_dir=out_root / "expA_matched" / sc / cv_tag / "v3" / mname,
                    target_classes=target_classes,
                )
                expA_oofs[(sc, cv_tag, "v2", mname)] = r2["oof"]
                expA_oofs[(sc, cv_tag, "v3", mname)] = r3["oof"]
                expA_reps[(sc, cv_tag, "v2", mname)] = r2["report"]
                expA_reps[(sc, cv_tag, "v3", mname)] = r3["report"]

                key = f"{sc}/{cv_tag}/{mname}"
                expA_results[key] = {
                    "n_clips": len(shared_ids),
                    "v2_macro_f1": r2["report"]["macro_f1"],
                    "v3_macro_f1": r3["report"]["macro_f1"],
                    "v2_bal_acc": r2["report"]["balanced_accuracy"],
                    "v3_bal_acc": r3["report"]["balanced_accuracy"],
                    "v2_weighted_f1": r2["report"]["weighted_f1"],
                    "v3_weighted_f1": r3["report"]["weighted_f1"],
                    "v2_acc": r2["report"]["accuracy"],
                    "v3_acc": r3["report"]["accuracy"],
                    "v2_gap": r2["report"]["train_to_oof_macro_f1_gap"],
                    "v3_gap": r3["report"]["train_to_oof_macro_f1_gap"],
                    "v2_fold_std": r2["report"]["fold_macro_f1_std"],
                    "v3_fold_std": r3["report"]["fold_macro_f1_std"],
                    "v2_part_acc": r2["report"]["participant_accuracy"]["mean"],
                    "v3_part_acc": r3["report"]["participant_accuracy"]["mean"],
                }
                if r2["oof"]["clip_ids"] != r3["oof"]["clip_ids"]:
                    raise RuntimeError(f"OOF clip ordering mismatch for paired test: {key}")
                expA_paired[key] = _paired_participant_bootstrap(
                    np.asarray(r2["oof"]["y_true"], dtype=object),
                    np.asarray(r2["oof"]["y_pred"], dtype=object),
                    np.asarray(r3["oof"]["y_pred"], dtype=object),
                    np.asarray(r2["oof"]["subject_ids"], dtype=object),
                    target_classes,
                )
        print(f"  Exp A {sc} done ({time.time()-t0:.1f}s)")

    # --- Fold-local collinearity & feature-selection comparison (SESSION_INFERRED 3fold Exp A) ---
    print("[Stage 6.1B] Running fold-local collinearity & SelectKBest comparison...")
    fs_results: dict[str, Any] = {}
    sc0: FpsScenarioName = "SESSION_INFERRED"
    f0 = [f.model_dump() for f in v2_manifests[sc0].cv_primary_3fold.folds]
    for mname in ("logistic_regression", "svm_rbf", "random_forest", "hist_gradient_boosting"):
        base_r = expA_reps[(sc0, "3fold", "v3", mname)]
        base_o = expA_oofs[(sc0, "3fold", "v3", mname)]
        for fs_mode in ("collinearity_085", "selectk_18"):
            rf = _run_cv_experiment(
                exp_tag=f"expA_v3_fs_{fs_mode}_{sc0}_3fold",
                model_name=mname,
                cfg=model_cfgs[mname],
                feature_names=POSE_ACTIVITY_V3_FEATURE_NAMES,
                fmap=v3_feats[sc0],
                folds=f0,
                out_dir=out_root / "expA_feature_selection" / fs_mode / mname,
                fs_mode=fs_mode,
                target_classes=target_classes,
            )
            paired = _paired_participant_bootstrap(
                np.asarray(base_o["y_true"], dtype=object),
                np.asarray(base_o["y_pred"], dtype=object),
                np.asarray(rf["oof"]["y_pred"], dtype=object),
                np.asarray(base_o["subject_ids"], dtype=object),
                target_classes,
            )
            fs_results[f"{fs_mode}/{mname}"] = {
                "base_all24_macro_f1": base_r["macro_f1"],
                "fs_macro_f1": rf["report"]["macro_f1"],
                "delta_vs_all24": paired["macro_f1"],
                "dropped_by_fold": [x["dropped_features"] for x in rf["report"]["feature_selection_by_fold"]],
            }

    # --- EXPERIMENT B: Expanded v3 Cohort A (new persisted participant-grouped splits) ---
    print("[Stage 6.1B] Running Experiment B (expanded v3 Cohort A)...")
    expB_results: dict[str, Any] = {}
    expB_splits: dict[str, Any] = {}
    expB_reps: dict[tuple[str, str, str], dict[str, Any]] = {}
    expB_oofs: dict[tuple[str, str, str], dict[str, Any]] = {}

    for sc in FPS_SCENARIOS:
        recs_a = [v3_feats[sc][cid] for cid in cohorts[sc]["cohort_a_full_v3_ids"]]
        expB_splits[sc] = {}
        for k in (3, 4):
            ok_k, plan, msg = _build_split_plan_dicts(recs_a, k, target_classes)
            if not ok_k or plan is None:
                expB_splits[sc][f"{k}fold"] = {"feasible": False, "reason": msg}
                continue
            expB_splits[sc][f"{k}fold"] = {"feasible": True, "plan": plan.model_dump()}
            fold_dicts = [f.model_dump() for f in plan.folds]
            for mname, cfg in model_cfgs.items():
                rb = _run_cv_experiment(
                    exp_tag=f"expB_v3_{sc}_{k}fold",
                    model_name=mname,
                    cfg=cfg,
                    feature_names=POSE_ACTIVITY_V3_FEATURE_NAMES,
                    fmap=v3_feats[sc],
                    folds=fold_dicts,
                    out_dir=out_root / "expB_expanded_v3" / sc / f"{k}fold" / mname,
                    target_classes=target_classes,
                )
                expB_reps[(sc, f"{k}fold", mname)] = rb["report"]
                expB_oofs[(sc, f"{k}fold", mname)] = rb["oof"]
                expB_results[f"{sc}/{k}fold/{mname}"] = {
                    "n_clips": len(recs_a),
                    "macro_f1": rb["report"]["macro_f1"],
                    "balanced_accuracy": rb["report"]["balanced_accuracy"],
                    "weighted_f1": rb["report"]["weighted_f1"],
                    "accuracy": rb["report"]["accuracy"],
                    "gap": rb["report"]["train_to_oof_macro_f1_gap"],
                    "fold_std": rb["report"]["fold_macro_f1_std"],
                    "part_acc": rb["report"]["participant_accuracy"]["mean"],
                    "ci95_macro": rb["report"]["cluster_bootstrap_95ci"]["macro_f1"],
                }
        print(f"  Exp B {sc} done ({time.time()-t0:.1f}s)")

    (out_root / "expB_expanded_v3" / "split_manifests.json").write_text(
        json.dumps(expB_splits, indent=2), encoding="utf-8"
    )

    # --- EXPERIMENT C: Geometry-warning sensitivity cohort C_excl_lr (NOT clean/unbiased!) ---
    print("[Stage 6.1B] Running Experiment C (Cohort C_excl_lr sensitivity)...")
    expC_results: dict[str, Any] = {}
    expC_meta: dict[str, Any] = {}
    expC_splits: dict[str, Any] = {}

    for sc in FPS_SCENARIOS:
        recs_c = [
            v3_feats[sc][cid]
            for cid in cohorts[sc]["cohort_a_full_v3_ids"]
            if not any(
                q_per_clip[cid][k] / max(q_per_clip[cid]["n_frames"], 1) >= 0.05
                for k in ("offscreen_neg_frames", "implausible_bone_frames", "sudden_jump_frames")
            )
        ]
        cls_cnt = dict(sorted(Counter(r["activity_label"] for r in recs_c).items()))
        cls_p = {
            c: len({r["subject_id"] for r in recs_c if r["activity_label"] == c})
            for c in target_classes
        }
        expC_meta[sc] = {
            "cohort_label": "geometry_warning_sensitivity_cohort_C_excl_lr_NOT_guaranteed_clean",
            "excluded_flags": ["offscreen_neg>=5%", "implausible_bone>=5%", "sudden_jump>=5%"],
            "informational_only_flags": ["lr_asym>=5%"],
            "n_clips": len(recs_c),
            "attrition_from_full_v3": len(cohorts[sc]["cohort_a_full_v3_ids"]) - len(recs_c),
            "per_class_clips": cls_cnt,
            "per_class_participants": cls_p,
        }
        ok3, p3, m3 = _build_split_plan_dicts(recs_c, 3, target_classes)
        ok4, p4, m4 = _build_split_plan_dicts(recs_c, 4, target_classes)
        expC_splits[sc] = {
            "3fold": {"feasible": ok3, "reason": m3, "plan": p3.model_dump() if p3 else None},
            "4fold": {"feasible": ok4, "reason": m4, "plan": p4.model_dump() if p4 else None},
        }
        if ok3 and p3 is not None:
            f3 = [f.model_dump() for f in p3.folds]
            for mname in ("dummy_most_frequent", "logistic_regression", "svm_rbf", "random_forest", "hist_gradient_boosting"):
                rc = _run_cv_experiment(
                    exp_tag=f"expC_C_excl_lr_{sc}_3fold",
                    model_name=mname,
                    cfg=model_cfgs[mname],
                    feature_names=POSE_ACTIVITY_V3_FEATURE_NAMES,
                    fmap=v3_feats[sc],
                    folds=f3,
                    out_dir=out_root / "expC_geometry_sensitivity" / sc / "3fold" / mname,
                    target_classes=target_classes,
                )
                expC_results[f"{sc}/3fold/{mname}"] = {
                    "n_clips": len(recs_c),
                    "macro_f1": rc["report"]["macro_f1"],
                    "balanced_accuracy": rc["report"]["balanced_accuracy"],
                    "weighted_f1": rc["report"]["weighted_f1"],
                    "accuracy": rc["report"]["accuracy"],
                    "gap": rc["report"]["train_to_oof_macro_f1_gap"],
                    "fold_std": rc["report"]["fold_macro_f1_std"],
                    "part_acc": rc["report"]["participant_accuracy"]["mean"],
                    "ci95_macro": rc["report"]["cluster_bootstrap_95ci"]["macro_f1"],
                }
        print(f"  Exp C {sc} done ({time.time()-t0:.1f}s)")

    (out_root / "expC_geometry_sensitivity" / "cohort_c_excl_lr_meta.json").write_text(
        json.dumps(expC_meta, indent=2), encoding="utf-8"
    )
    (out_root / "expC_geometry_sensitivity" / "split_manifests.json").write_text(
        json.dumps(expC_splits, indent=2), encoding="utf-8"
    )

    # --- Special investigations (SESSION_INFERRED 3fold across core models) ---
    special: dict[str, Any] = {}
    for mname in ("logistic_regression", "svm_rbf", "random_forest", "hist_gradient_boosting"):
        special[mname] = _special_investigations(
            v2_oof=expA_oofs[("SESSION_INFERRED", "3fold", "v2", mname)],
            v3_oof=expA_oofs[("SESSION_INFERRED", "3fold", "v3", mname)],
            v2_rep=expA_reps[("SESSION_INFERRED", "3fold", "v2", mname)],
            v3_rep=expA_reps[("SESSION_INFERRED", "3fold", "v3", mname)],
            v3_expb_rep=expB_reps[("SESSION_INFERRED", "3fold", mname)],
            v3_expb_oof=expB_oofs[("SESSION_INFERRED", "3fold", mname)],
            v3_rec_map=v3_recs["SESSION_INFERRED"],
            q_per_clip=q_per_clip,
            classes=target_classes,
        )

    # Remaining 26 scale_unreliable clips summary
    rej_26 = [
        {
            "clip_id": r["clip_id"],
            "activity_label": r["activity_label"],
            "subject_id": r["subject_id"],
            "iqr_over_median": r["iqr_over_median"],
            "is_oblique_view": r["is_oblique_view"],
        }
        for r in v3_recs["SESSION_INFERRED"].values()
        if r["status"] != "ok"
    ]

    # Verify v2 Stage 5.2 parity for reproduced matched v2 runs
    v2_parity: dict[str, Any] = {}
    for sc in FPS_SCENARIOS:
        for mname in ("logistic_regression", "svm_rbf", "random_forest"):
            saved_rep = json.loads(
                (V2_STAGE52_DIR / sc / "3fold" / mname / "evaluation_report.json").read_text(encoding="utf-8")
            )
            repro = expA_reps[(sc, "3fold", "v2", mname)]
            v2_parity[f"{sc}/3fold/{mname}"] = {
                "stage52_macro_f1": round(saved_rep["macro_f1"], 4),
                "stage61b_repro_macro_f1": repro["macro_f1"],
                "abs_diff": round(abs(saved_rep["macro_f1"] - repro["macro_f1"]), 6),
            }

    # Final integrity verification
    v1_ok_end, v1_sha_end = verify_v1_artifact_integrity()
    v2_ok_end, v2_cnt_end, v2_bad_end = _verify_v2_checksums()

    summary = {
        "stage": "6.1B",
        "elapsed_sec": round(time.time() - t0, 2),
        "schema_version_v3": POSE_ACTIVITY_V3_SCHEMA_VERSION,
        "non_diagnostic": True,
        "application_integrated": False,
        "probabilities_calibrated": False,
        "package_versions": collect_package_versions(),
        "input_sha256": input_hashes,
        "protected_v1_intact": v1_ok_end,
        "protected_v1_sha256": v1_sha_end,
        "protected_v2_checksums_intact": v2_ok_end,
        "protected_v2_checksums_count": v2_cnt_end,
        "v2_stage52_repro_parity": v2_parity,
        "expA_matched": expA_results,
        "expA_paired_v3_minus_v2": expA_paired,
        "expA_feature_selection_comparison": fs_results,
        "expB_expanded_v3": expB_results,
        "expC_geometry_sensitivity_meta": expC_meta,
        "expC_geometry_sensitivity": expC_results,
        "special_investigations": special,
        "remaining_26_scale_unreliable": rej_26,
    }
    (out_root / "stage61b_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Write output checksums
    out_cs = {
        str(p.relative_to(out_root)).replace("\\", "/"): sha256_file(p)
        for p in sorted(out_root.rglob("*"))
        if p.is_file() and p.name != "checksums_sha256.json"
    }
    (out_root / "checksums_sha256.json").write_text(json.dumps(out_cs, indent=2), encoding="utf-8")

    print(
        f"[Stage 6.1B] DONE in {time.time()-t0:.1f}s | v1 intact={v1_ok_end} | "
        f"v2 intact={v2_ok_end} ({v2_cnt_end}) | outputs hashed={len(out_cs)}"
    )
    return summary


if __name__ == "__main__":
    import sys

    run_stage61b(resume_completed=("--resume" in sys.argv[1:]))
