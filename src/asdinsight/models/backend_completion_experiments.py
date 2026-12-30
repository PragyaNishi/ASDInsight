"""Isolated, leak-free ML completion experiments for ASDInsight (Stages 14A–14D).

Scope:
- Strictly offline, non-diagnostic 11-class motor activity recognition on MMASD ROMP2D.
- Uses ONLY pre-extracted local dataset `artifacts/datasets/mmasd_romp2d_temporal_v1/`.
- Writes ALL outputs strictly to `artifacts/models/research_mmasd_backend_completion_v1/`.
- NEVER touches `v1`, `v2`, `v3`, Task 4 artifacts, datasets, or web diagnostic endpoints.
- Enforces strict participant-grouped validation (`groups=subject_id`) with zero leakage:
  scaling, dimensionality reduction, feature selection, resampling, hyperparameter tuning,
  calibration, and abstention thresholds are ALL fitted strictly inside outer training folds.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, VarianceThreshold, f_classif
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.utils.class_weight import compute_sample_weight

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATASET_DIR = PROJECT_ROOT / "artifacts" / "datasets" / "mmasd_romp2d_temporal_v1"
TASK4_DIR = PROJECT_ROOT / "artifacts" / "models" / "research_mmasd_temporal_task4_v1"
OUT_DIR = PROJECT_ROOT / "artifacts" / "models" / "research_mmasd_backend_completion_v1"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_data() -> dict[str, Any]:
    summary_path = DATASET_DIR / "dataset_classical_summary.npz"
    t64_path = DATASET_DIR / "dataset_resampled_T64.npz"
    s = np.load(summary_path, allow_pickle=False)
    t = np.load(t64_path, allow_pickle=False)

    clip_ids = [str(x) for x in s["clip_ids"]]
    t_clip_ids = [str(x) for x in t["clip_ids"]]
    assert clip_ids == t_clip_ids, "Clip ordering mismatch between summary and T64 NPZ files."

    splits_raw = json.loads((TASK4_DIR / "cv_splits.json").read_text(encoding="utf-8"))
    id_to_idx = {cid: i for i, cid in enumerate(clip_ids)}
    task4_folds: list[tuple[np.ndarray, np.ndarray]] = []
    for f in splits_raw:
        tr = np.array([id_to_idx[cid] for cid in f["train_clip_ids"]], dtype=np.int64)
        va = np.array([id_to_idx[cid] for cid in f["val_clip_ids"]], dtype=np.int64)
        task4_folds.append((tr, va))

    return {
        "X_summary": np.asarray(s["X_summary"], dtype=np.float64),
        "coords_xy": np.asarray(t["coords_xy"], dtype=np.float64),
        "valid_mask": np.asarray(t["valid_mask"], dtype=np.float64),
        "velocity_xy": np.asarray(t["velocity_xy"], dtype=np.float64),
        "angles_norm": np.asarray(t["angles_norm"], dtype=np.float64),
        "y": np.asarray(s["label_indices"], dtype=np.int64),
        "subjects": np.asarray([str(x) for x in s["subject_ids"]]),
        "sessions": np.asarray([f"{a}__{b}" for a, b in zip(s["subject_ids"], s["session_ids"])]),
        "clip_ids": np.asarray(clip_ids),
        "class_names": [str(x) for x in s["class_names"]],
        "is_oblique": np.asarray(s["is_oblique_view"], dtype=bool),
        "raw_lengths": np.asarray(s["raw_lengths"], dtype=np.int32),
        "task4_folds": task4_folds,
        "summary_sha256": _sha256_file(summary_path),
        "t64_sha256": _sha256_file(t64_path),
    }


def extract_coordination_rhythm_features(data: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    """Derive 28 compact bilateral coordination, spatial-layout & rhythm features from real ROMP2D joints.

    Joint indices (verified from dataset_resampled_T64.npz):
      0=head, 1=L_sh, 2=R_sh, 3=L_el, 4=R_el, 5=L_wr, 6=R_wr,
      7=L_hip, 8=R_hip, 9=L_knee, 10=R_knee, 11=L_ankle, 12=R_ankle.
    No hand/finger/face/audio landmarks are fabricated.
    """
    coords = data["coords_xy"]       # (N, 64, 15, 2)
    vel = data["velocity_xy"]        # (N, 64, 15, 2)
    mask = data["valid_mask"]        # (N, 64, 15)
    angles = data["angles_norm"]     # (N, 64, 8)
    n_samples = coords.shape[0]
    eps = 1e-6

    names = [
        "inter_wrist_dist_mean", "inter_wrist_dist_std", "inter_wrist_dist_min",
        "inter_wrist_dist_p10", "inter_wrist_dist_p90", "inter_wrist_close_frac_035",
        "inter_wrist_close_frac_055", "wrist_mid_y_rel_sh_mean", "wrist_mid_y_rel_sh_std",
        "wrist_mid_y_rel_sh_p10", "wrist_mid_y_rel_sh_p90", "wrist_diff_y_abs_mean",
        "wrist_diff_y_abs_std", "wrist_vx_corr", "wrist_vy_corr",
        "wrist_vy_diff_rms", "wrist_vx_diff_rms", "wrist_horz_vert_speed_ratio",
        "inter_wrist_dist_dom_freq", "inter_wrist_dist_peak_ratio",
        "wrist_y_diff_dom_freq", "wrist_y_diff_peak_ratio",
        "elbow_dist_mean", "elbow_dist_std",
        "wrist_speed_asym_mean", "wrist_speed_asym_std",
        "lower_body_motion_rms", "knee_angle_std_mean",
    ]
    feats = np.zeros((n_samples, len(names)), dtype=np.float64)

    def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
        sa, sb = float(np.std(a)), float(np.std(b))
        if sa < eps or sb < eps:
            return 0.0
        c = float(np.corrcoef(a, b)[0, 1])
        return 0.0 if not math.isfinite(c) else float(np.clip(c, -1.0, 1.0))

    def _spec_stats(sig: np.ndarray) -> tuple[float, float]:
        sig = sig - float(np.mean(sig))
        if float(np.std(sig)) < eps:
            return 0.0, 0.0
        spec = np.abs(np.fft.rfft(sig))[1:] ** 2
        total = float(np.sum(spec))
        if total < eps or len(spec) == 0:
            return 0.0, 0.0
        peak_idx = int(np.argmax(spec))
        return float(peak_idx + 1) / float(len(sig)), float(spec[peak_idx] / total)

    for i in range(n_samples):
        c = coords[i]   # (64, 15, 2)
        v = vel[i]      # (64, 15, 2)
        m = mask[i]     # (64, 15)
        lw, rw = c[:, 5, :], c[:, 6, :]
        le, re = c[:, 3, :], c[:, 4, :]
        sh_mid = 0.5 * (c[:, 1, :] + c[:, 2, :])
        vlw, vrw = v[:, 5, :], v[:, 6, :]

        both_w = (m[:, 5] > 0.5) & (m[:, 6] > 0.5)
        if np.sum(both_w) >= 4:
            iw_dist = np.linalg.norm(lw - rw, axis=1)
            iw_valid = iw_dist[both_w]
            w_mid_y = 0.5 * (lw[:, 1] + rw[:, 1]) - sh_mid[:, 1]
            wy_valid = w_mid_y[both_w]
            w_dy = lw[:, 1] - rw[:, 1]
            w_dx = lw[:, 0] - rw[:, 0]
            sp_l = np.linalg.norm(vlw, axis=1)
            sp_r = np.linalg.norm(vrw, axis=1)
            vx_abs = np.abs(vlw[:, 0]) + np.abs(vrw[:, 0])
            vy_abs = np.abs(vlw[:, 1]) + np.abs(vrw[:, 1])
            hv_ratio = float(np.mean(vx_abs[both_w]) / (np.mean(vy_abs[both_w]) + eps))
            iw_df, iw_pr = _spec_stats(iw_dist)
            wd_df, wd_pr = _spec_stats(w_dy)
            asym = np.abs(sp_l - sp_r) / (sp_l + sp_r + eps)

            el_dist = np.linalg.norm(le - re, axis=1)
            low_sp = np.linalg.norm(v[:, 9:13, :], axis=2)  # knees + ankles
            knee_std = 0.5 * (float(np.std(angles[i, :, 0])) + float(np.std(angles[i, :, 1])))

            feats[i] = [
                float(np.mean(iw_valid)),
                float(np.std(iw_valid)),
                float(np.min(iw_valid)),
                float(np.percentile(iw_valid, 10)),
                float(np.percentile(iw_valid, 90)),
                float(np.mean(iw_valid < 0.35)),
                float(np.mean(iw_valid < 0.55)),
                float(np.mean(wy_valid)),
                float(np.std(wy_valid)),
                float(np.percentile(wy_valid, 10)),
                float(np.percentile(wy_valid, 90)),
                float(np.mean(np.abs(w_dy[both_w]))),
                float(np.std(np.abs(w_dy[both_w]))),
                _safe_corr(vlw[both_w, 0], vrw[both_w, 0]),
                _safe_corr(vlw[both_w, 1], vrw[both_w, 1]),
                float(np.sqrt(np.mean((vlw[both_w, 1] - vrw[both_w, 1]) ** 2))),
                float(np.sqrt(np.mean((vlw[both_w, 0] - vrw[both_w, 0]) ** 2))),
                hv_ratio,
                iw_df,
                iw_pr,
                wd_df,
                wd_pr,
                float(np.mean(el_dist)),
                float(np.std(el_dist)),
                float(np.mean(asym[both_w])),
                float(np.std(asym[both_w])),
                float(np.sqrt(np.mean(low_sp ** 2))),
                knee_std,
            ]
    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
    return feats, names


def _sanitize(X: np.ndarray) -> np.ndarray:
    return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)


def _compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subjects: np.ndarray,
    class_names: list[str],
    train_f1s: list[float],
    fold_f1s: list[float],
) -> dict[str, Any]:
    mf1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    wf1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    bacc = float(balanced_accuracy_score(y_true, y_pred))
    acc = float(accuracy_score(y_true, y_pred))
    tr_mean = float(np.mean(train_f1s))
    prec, rec, f1c, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(len(class_names))), zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    sac_i = class_names.index("sing_and_clap_sac")
    dr_i = class_names.index("drumming_dr")

    uniq_subjs = sorted(set(subjects.tolist()))
    p_accs = [float(np.mean(y_pred[subjects == s] == y_true[subjects == s])) for s in uniq_subjs]

    return {
        "macro_f1": round(mf1, 4),
        "balanced_accuracy": round(bacc, 4),
        "weighted_f1": round(wf1, 4),
        "accuracy": round(acc, 4),
        "train_macro_f1_mean": round(tr_mean, 4),
        "gap": round(tr_mean - mf1, 4),
        "fold_macro_f1_std": round(float(np.std(fold_f1s, ddof=0)), 4),
        "fold_macro_f1s": [round(float(x), 4) for x in fold_f1s],
        "part_acc_mean": round(float(np.mean(p_accs)), 4),
        "part_acc_std": round(float(np.std(p_accs, ddof=0)), 4),
        "part_acc_min": round(float(np.min(p_accs)), 4),
        "part_acc_max": round(float(np.max(p_accs)), 4),
        "sac_f1": round(float(f1c[sac_i]), 4),
        "sac_precision": round(float(prec[sac_i]), 4),
        "sac_recall": round(float(rec[sac_i]), 4),
        "sac_as_dr": int(cm[sac_i, dr_i]),
        "dr_as_sac": int(cm[dr_i, sac_i]),
        "per_class_f1": {c: round(float(f1c[i]), 4) for i, c in enumerate(class_names)},
        "confusion_matrix": cm.tolist(),
    }


def _nested_cv_eval(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    class_names: list[str],
    folds: list[tuple[np.ndarray, np.ndarray]],
    make_estimator_fn,
    param_grid: list[dict[str, Any]],
    *,
    resample_mode: str | None = None,
    use_sample_weight: bool = False,
    seed: int = 42,
) -> tuple[dict[str, Any], np.ndarray, list[dict[str, Any]]]:
    """Run strict outer participant-grouped CV with inner 3-fold StratifiedGroupKFold tuning."""
    t0 = time.perf_counter()
    y_oof = np.full_like(y, -1)
    train_f1s: list[float] = []
    fold_f1s: list[float] = []
    best_params_list: list[dict[str, Any]] = []

    for fi, (tr_idx, va_idx) in enumerate(folds):
        X_tr, y_tr, g_tr = X[tr_idx], y[tr_idx], subjects[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]
        assert len(set(g_tr.tolist()) & set(subjects[va_idx].tolist())) == 0, "Participant leakage!"

        best_score = -1.0
        best_params = param_grid[0]
        if len(param_grid) > 1:
            inner_cv = StratifiedGroupKFold(n_splits=3)
            inner_splits = list(inner_cv.split(X_tr, y_tr, groups=g_tr))
            for params in param_grid:
                scores = []
                for itr, iva in inner_splits:
                    X_i_tr, y_i_tr = X_tr[itr], y_tr[itr]
                    if resample_mode is not None:
                        X_i_tr, y_i_tr = _apply_train_resample(X_i_tr, y_i_tr, resample_mode, seed + fi)
                    est = make_estimator_fn(params)
                    if use_sample_weight:
                        sw = compute_sample_weight("balanced", y_i_tr)
                        est.fit(X_i_tr, y_i_tr, clf__sample_weight=sw)
                    else:
                        est.fit(X_i_tr, y_i_tr)
                    p_i = est.predict(X_tr[iva])
                    scores.append(float(f1_score(y_tr[iva], p_i, average="macro", zero_division=0)))
                mean_s = float(np.mean(scores))
                if mean_s > best_score:
                    best_score = mean_s
                    best_params = params

        best_params_list.append(best_params)
        X_fit, y_fit = X_tr, y_tr
        if resample_mode is not None:
            X_fit, y_fit = _apply_train_resample(X_fit, y_fit, resample_mode, seed + fi)
        est = make_estimator_fn(best_params)
        if use_sample_weight:
            sw = compute_sample_weight("balanced", y_fit)
            est.fit(X_fit, y_fit, clf__sample_weight=sw)
        else:
            est.fit(X_fit, y_fit)

        pred_tr = est.predict(X_tr)
        pred_va = est.predict(X_va)
        y_oof[va_idx] = pred_va
        train_f1s.append(float(f1_score(y_tr, pred_tr, average="macro", zero_division=0)))
        fold_f1s.append(float(f1_score(y_va, pred_va, average="macro", zero_division=0)))

    assert np.all(y_oof >= 0)
    metrics = _compute_metrics(y, y_oof, subjects, class_names, train_f1s, fold_f1s)
    metrics["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    metrics["best_params_by_fold"] = best_params_list
    return metrics, y_oof, best_params_list


def _apply_train_resample(X: np.ndarray, y: np.ndarray, mode: str, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Train-fold-ONLY resampling (never applied before splitting participants)."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    counts = {int(c): int(np.sum(y == c)) for c in classes}
    idxs: list[np.ndarray] = []

    if mode == "cap_drumming_200":
        for c in classes:
            ci = np.where(y == c)[0]
            if len(ci) > 200:
                ci = rng.choice(ci, size=200, replace=False)
            idxs.append(ci)
    elif mode == "oversample_sac_2x":
        # Class 7 = sing_and_clap_sac (mild jittered copy strictly inside train fold)
        for c in classes:
            ci = np.where(y == c)[0]
            idxs.append(ci)
            if int(c) == 7:
                idxs.append(ci.copy())
    elif mode == "cap_drumming_180_and_bal_min":
        med_cnt = int(np.median(list(counts.values())))
        target_min = max(med_cnt, 100)
        for c in classes:
            ci = np.where(y == c)[0]
            if len(ci) > 180:
                ci = rng.choice(ci, size=180, replace=False)
            elif len(ci) < target_min:
                extra = rng.choice(ci, size=target_min - len(ci), replace=True)
                ci = np.concatenate([ci, extra])
            idxs.append(ci)
    else:
        return X, y

    sel = np.concatenate(idxs)
    rng.shuffle(sel)
    return X[sel], y[sel]


def _feature_audit(X: np.ndarray, y: np.ndarray, folds: list[tuple[np.ndarray, np.ndarray]]) -> dict[str, Any]:
    tr0, _ = folds[0]
    X_tr = X[tr0]
    stds = np.std(X_tr, axis=0)
    near_const = int(np.sum(stds < 1e-8))
    active = X_tr[:, stds >= 1e-8]
    corr = np.corrcoef(active, rowvar=False)
    corr = np.nan_to_num(corr, nan=0.0)
    high_pairs = int(np.sum(np.abs(np.triu(corr, k=1)) > 0.95))
    return {
        "n_samples": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_over_p_ratio": round(float(X.shape[0] / X.shape[1]), 2),
        "train_fold0_n_over_p": round(float(X_tr.shape[0] / X_tr.shape[1]), 2),
        "near_constant_features_fold0": near_const,
        "high_corr_pairs_gt_095_fold0": high_pairs,
        "nan_count": int(np.sum(~np.isfinite(X))),
        "class_support": {str(int(c)): int(np.sum(y == c)) for c in sorted(np.unique(y))},
    }


def _ece_and_reliability(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 10) -> tuple[float, list[dict[str, Any]]]:
    conf = np.max(probs, axis=1)
    pred = np.argmax(probs, axis=1)
    correct = (pred == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    rel = []
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        in_bin = (conf >= lo) & (conf <= hi if b == n_bins - 1 else conf < hi)
        cnt = int(np.sum(in_bin))
        if cnt > 0:
            mc = float(np.mean(conf[in_bin]))
            ma = float(np.mean(correct[in_bin]))
            ece += (cnt / n) * abs(ma - mc)
            rel.append({"bin": f"{lo:.1f}-{hi:.1f}", "count": cnt, "mean_conf": round(mc, 4), "accuracy": round(ma, 4)})
    return float(ece), rel


def _multiclass_brier(probs: np.ndarray, y_true: np.ndarray, n_classes: int) -> float:
    onehot = np.eye(n_classes)[y_true]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def _fit_temp_scaler(logits: np.ndarray, y_true: np.ndarray) -> float:
    def nll(log_t: float) -> float:
        t = math.exp(log_t)
        p = softmax(logits / t, axis=1)
        p = np.clip(p, 1e-12, 1.0)
        return float(-np.mean(np.log(p[np.arange(len(y_true)), y_true])))

    res = minimize_scalar(nll, bounds=(-2.0, 2.5), method="bounded")
    return float(math.exp(float(res.x)))


def _calibration_experiment(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    folds: list[tuple[np.ndarray, np.ndarray]],
    model_key: str,
    best_params_by_fold: list[dict[str, Any]],
    make_estimator_fn,
    *,
    is_svm: bool = False,
) -> dict[str, Any]:
    """Strictly leak-free participant-grouped inner-OOF calibration (sigmoid, temp, isotonic)."""
    n_classes = int(len(np.unique(y)))
    n = len(y)
    oof_raw = np.zeros((n, n_classes), dtype=np.float64)
    oof_sig = np.zeros((n, n_classes), dtype=np.float64)
    oof_tmp = np.zeros((n, n_classes), dtype=np.float64)
    oof_iso = np.zeros((n, n_classes), dtype=np.float64)
    abstain_results: list[dict[str, Any]] = []
    temps: list[float] = []

    for fi, (tr_idx, va_idx) in enumerate(folds):
        X_tr, y_tr, g_tr = X[tr_idx], y[tr_idx], subjects[tr_idx]
        X_va, y_va = X[va_idx], y[va_idx]
        params = best_params_by_fold[fi]

        inner_cv = StratifiedGroupKFold(n_splits=4)
        inner_scores = np.zeros((len(tr_idx), n_classes), dtype=np.float64)
        for itr, iva in inner_cv.split(X_tr, y_tr, groups=g_tr):
            est_i = make_estimator_fn(params)
            est_i.fit(X_tr[itr], y_tr[itr])
            if is_svm:
                inner_scores[iva] = est_i.decision_function(X_tr[iva])
            else:
                inner_scores[iva] = est_i.predict_proba(X_tr[iva])

        # Fit outer-train estimator
        est = make_estimator_fn(params)
        est.fit(X_tr, y_tr)
        if is_svm:
            va_scores = est.decision_function(X_va)
            va_raw = softmax(va_scores, axis=1)
            in_logits = inner_scores
            va_logits = va_scores
        else:
            va_raw = est.predict_proba(X_va)
            in_logits = np.log(np.clip(inner_scores, 1e-6, 1.0))
            va_logits = np.log(np.clip(va_raw, 1e-6, 1.0))
        oof_raw[va_idx] = va_raw

        # 1. Temperature scaling (single low-variance scalar T)
        t_opt = _fit_temp_scaler(in_logits, y_tr)
        temps.append(round(t_opt, 4))
        oof_tmp[va_idx] = softmax(va_logits / t_opt, axis=1)

        # 2. Per-class sigmoid / Platt scaling on inner-OOF scores
        in_sig = np.zeros_like(inner_scores)
        va_sig = np.zeros_like(va_logits)
        for c in range(n_classes):
            yc = (y_tr == c).astype(np.int64)
            lr_c = LogisticRegression(C=1.0, solver="lbfgs")
            lr_c.fit(inner_scores[:, c:c + 1], yc)
            in_sig[:, c] = lr_c.predict_proba(inner_scores[:, c:c + 1])[:, 1]
            va_sig[:, c] = lr_c.predict_proba(va_logits[:, c:c + 1])[:, 1]
        oof_sig[va_idx] = va_sig / np.clip(va_sig.sum(axis=1, keepdims=True), 1e-12, None)

        # 3. Per-class isotonic scaling (caveat: small per-class support)
        va_iso = np.zeros_like(va_logits)
        for c in range(n_classes):
            yc = (y_tr == c).astype(np.int64)
            iso_c = IsotonicRegression(out_of_bounds="clip", y_min=1e-4, y_max=1.0 - 1e-4)
            iso_c.fit(inner_scores[:, c], yc)
            va_iso[:, c] = iso_c.predict(va_logits[:, c])
        oof_iso[va_idx] = va_iso / np.clip(va_iso.sum(axis=1, keepdims=True), 1e-12, None)

        # Selective abstention threshold picked strictly on inner-OOF temp-scaled confidence (target ~85% coverage)
        in_tmp_p = softmax(in_logits / t_opt, axis=1)
        thr = float(np.quantile(np.max(in_tmp_p, axis=1), 0.15))
        va_tmp_p = oof_tmp[va_idx]
        va_conf = np.max(va_tmp_p, axis=1)
        va_pred = np.argmax(va_tmp_p, axis=1)
        keep = va_conf >= thr
        abstain_results.append({
            "fold": fi,
            "threshold_from_inner_oof": round(thr, 4),
            "coverage": round(float(np.mean(keep)), 4),
            "selective_accuracy": round(float(np.mean(va_pred[keep] == y_va[keep])), 4) if np.any(keep) else None,
            "unfiltered_accuracy": round(float(np.mean(va_pred == y_va)), 4),
        })

    def _summarize(probs: np.ndarray) -> dict[str, Any]:
        probs_c = np.clip(probs, 1e-12, 1.0)
        probs_c = probs_c / probs_c.sum(axis=1, keepdims=True)
        ece, rel = _ece_and_reliability(probs_c, y)
        pred = np.argmax(probs_c, axis=1)
        return {
            "macro_f1": round(float(f1_score(y, pred, average="macro", zero_division=0)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(y, pred)), 4),
            "brier": round(_multiclass_brier(probs_c, y, n_classes), 4),
            "nll": round(float(log_loss(y, probs_c, labels=list(range(n_classes)))), 4),
            "ece_10bin": round(ece, 4),
            "reliability_bins": rel,
        }

    return {
        "model_key": model_key,
        "temperatures_by_fold": temps,
        "uncalibrated_raw_softmax_or_proba": _summarize(oof_raw),
        "temperature_scaling": _summarize(oof_tmp),
        "platt_sigmoid_ovr": _summarize(oof_sig),
        "isotonic_ovr_caveat_small_n": _summarize(oof_iso),
        "selective_abstention_temp_85pct_target": abstain_results,
    }


def _participant_bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subjects: np.ndarray,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(subjects.tolist())))
    subj_to_idx = {s: np.where(subjects == s)[0] for s in uniq}
    f1s = []
    baccs = []
    for _ in range(n_boot):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([subj_to_idx[s] for s in draw])
        f1s.append(float(f1_score(y_true[idx], y_pred[idx], average="macro", zero_division=0)))
        baccs.append(float(balanced_accuracy_score(y_true[idx], y_pred[idx])))
    return {
        "macro_f1_95ci": [round(float(np.percentile(f1s, 2.5)), 4), round(float(np.percentile(f1s, 97.5)), 4)],
        "balanced_acc_95ci": [round(float(np.percentile(baccs, 2.5)), 4), round(float(np.percentile(baccs, 97.5)), 4)],
        "n_boot": n_boot,
        "unit": "participant_cluster",
    }


def main() -> None:
    t_all = time.perf_counter()
    print("Loading Task 3 MMASD ROMP2D temporal dataset...")
    data = _load_data()
    X_base = _sanitize(data["X_summary"])
    X_cr, cr_names = extract_coordination_rhythm_features(data)
    X_ext = np.hstack([X_base, X_cr])
    y = data["y"]
    subjects = data["subjects"]
    sessions = data["sessions"]
    class_names = data["class_names"]
    task4_folds = data["task4_folds"]

    # Leakage verification on Task 4 splits
    for fi, (tr, va) in enumerate(task4_folds):
        assert len(set(subjects[tr]) & set(subjects[va])) == 0
        assert len(set(sessions[tr]) & set(sessions[va])) == 0

    feat_audit = _feature_audit(X_base, y, task4_folds)
    print(f"Feature audit (X_summary): {feat_audit}")

    # =========================================================================
    # STAGE 14A — OVERFITTING REDUCTION (exact Task 4 3-fold splits)
    # =========================================================================
    print("\n--- STAGE 14A: Overfitting Reduction ---")
    stage14a: dict[str, Any] = {"feature_audit": feat_audit, "experiments": {}}

    def mk_lr(p):
        steps = [("scaler", StandardScaler())]
        if p.get("pca"):
            steps.append(("pca", PCA(n_components=p["pca"], random_state=42)))
        steps.append(("clf", LogisticRegression(C=p["C"], class_weight="balanced", max_iter=1000, random_state=42)))
        return Pipeline(steps)

    def mk_svm(p):
        steps = [("vt", VarianceThreshold(0.0)), ("scaler", StandardScaler())]
        if p.get("pca"):
            steps.append(("pca", PCA(n_components=p["pca"], random_state=42)))
        if p.get("k"):
            steps.append(("sel", SelectKBest(f_classif, k=p["k"])))
        steps.append(("clf", SVC(C=p["C"], gamma=p["gamma"], kernel="rbf", class_weight="balanced", probability=False, random_state=42)))
        return Pipeline(steps)

    def mk_rf(p):
        return Pipeline([
            ("clf", RandomForestClassifier(
                n_estimators=150,
                max_depth=p["max_depth"],
                min_samples_leaf=p["min_samples_leaf"],
                max_features=p["max_features"],
                class_weight=p.get("class_weight", "balanced_subsample"),
                random_state=42,
                n_jobs=4,
            ))
        ])

    def mk_hgb(p):
        return Pipeline([
            ("clf", HistGradientBoostingClassifier(
                max_iter=100,
                max_depth=p["max_depth"],
                min_samples_leaf=p["min_samples_leaf"],
                l2_regularization=p["l2_regularization"],
                learning_rate=0.07,
                random_state=42,
            ))
        ])

    exp14a_specs = [
        ("logreg_baseline_C1", mk_lr, [{"C": 1.0}], False),
        ("logreg_l2_nested", mk_lr, [{"C": c} for c in (0.01, 0.05, 0.1, 0.3)], False),
        ("logreg_pca90_nested", mk_lr, [{"C": c, "pca": 0.90} for c in (0.05, 0.1, 0.5)], False),
        ("svm_rbf_baseline_ref", mk_svm, [{"C": 5.0, "gamma": "scale"}], False),
        ("svm_rbf_reg_nested", mk_svm, [{"C": c, "gamma": g} for c in (0.5, 1.0, 2.0, 3.0) for g in ("scale", 0.002, 0.005)], False),
        ("svm_rbf_pca92_nested", mk_svm, [{"C": c, "gamma": g, "pca": 0.92} for c in (0.5, 1.0, 2.0) for g in ("scale", 0.005)], False),
        ("svm_rbf_k120_nested", mk_svm, [{"C": c, "gamma": g, "k": 120} for c in (0.5, 1.0, 2.0) for g in ("scale", 0.005)], False),
        ("rf_reg_nested", mk_rf, [{"max_depth": d, "min_samples_leaf": l, "max_features": "sqrt"} for d in (8, 12) for l in (3, 6)], False),
        ("hgb_reg_nested", mk_hgb, [{"max_depth": d, "min_samples_leaf": l, "l2_regularization": r} for d, l, r in [(3, 30, 1.0), (3, 45, 5.0), (4, 30, 2.0), (4, 45, 5.0)]], True),
    ]

    bp_14a: dict[str, list[dict[str, Any]]] = {}
    for name, mk, grid, sw in exp14a_specs:
        m, _, bp = _nested_cv_eval(X_base, y, subjects, class_names, task4_folds, mk, grid, use_sample_weight=sw)
        stage14a["experiments"][name] = m
        bp_14a[name] = bp
        print(f"  {name:24s} | F1={m['macro_f1']:.4f} | Bal={m['balanced_accuracy']:.4f} | Tr={m['train_macro_f1_mean']:.4f} | Gap={m['gap']:.4f} | sac={m['sac_f1']:.4f} | {m['elapsed_sec']}s", flush=True)

    # =========================================================================
    # STAGE 14B — CLASS IMBALANCE & WEAK sing_and_clap_sac RECOGNITION
    # =========================================================================
    print("\n--- STAGE 14B: Class Imbalance & Weak Activity Recognition ---")
    sac_i = class_names.index("sing_and_clap_sac")
    dr_i = class_names.index("drumming_dr")
    diag_14b = {
        "class_support": {c: int(np.sum(y == i)) for i, c in enumerate(class_names)},
        "sac_oblique_rate": round(float(np.mean(data["is_oblique"][y == sac_i])), 4),
        "dr_oblique_rate": round(float(np.mean(data["is_oblique"][y == dr_i])), 4),
        "sac_raw_len_median": float(np.median(data["raw_lengths"][y == sac_i])),
        "dr_raw_len_median": float(np.median(data["raw_lengths"][y == dr_i])),
        "coord_rhythm_features_added": cr_names,
        "inter_wrist_dist_sac_mean": round(float(np.mean(X_cr[y == sac_i, 0])), 4),
        "inter_wrist_dist_dr_mean": round(float(np.mean(X_cr[y == dr_i, 0])), 4),
        "wrist_vx_corr_sac_mean": round(float(np.mean(X_cr[y == sac_i, 13])), 4),
        "wrist_vx_corr_dr_mean": round(float(np.mean(X_cr[y == dr_i, 13])), 4),
        "wrist_vy_corr_sac_mean": round(float(np.mean(X_cr[y == sac_i, 14])), 4),
        "wrist_vy_corr_dr_mean": round(float(np.mean(X_cr[y == dr_i, 14])), 4),
        "wrist_horz_vert_sac_mean": round(float(np.mean(X_cr[y == sac_i, 17])), 4),
        "wrist_horz_vert_dr_mean": round(float(np.mean(X_cr[y == dr_i, 17])), 4),
    }
    stage14b: dict[str, Any] = {"diagnostics": diag_14b, "experiments": {}}

    exp14b_specs = [
        ("svm_reg_ext243_bal", X_ext, mk_svm, [{"C": c, "gamma": g} for c in (0.5, 1.0, 2.0, 3.0) for g in ("scale", 0.002, 0.005)], None, False),
        ("svm_reg_base215_cap200", X_base, mk_svm, [{"C": c, "gamma": g} for c in (0.5, 1.0, 2.0, 3.0) for g in ("scale", 0.002)], "cap_drumming_200", False),
        ("svm_reg_ext243_cap200", X_ext, mk_svm, [{"C": c, "gamma": g} for c in (0.5, 1.0, 2.0, 3.0) for g in ("scale", 0.002)], "cap_drumming_200", False),
        ("svm_reg_ext243_os_sac", X_ext, mk_svm, [{"C": c, "gamma": g} for c in (0.5, 1.0, 2.0, 3.0) for g in ("scale", 0.002)], "oversample_sac_2x", False),
        ("svm_unweighted_ext243", X_ext, lambda p: Pipeline([("scaler", StandardScaler()), ("clf", SVC(C=p["C"], gamma=p["gamma"], kernel="rbf", class_weight=None, probability=False, random_state=42))]), [{"C": c, "gamma": g} for c in (1.0, 2.0, 3.0) for g in ("scale", 0.002)], None, False),
        ("logreg_l2_ext243", X_ext, mk_lr, [{"C": c} for c in (0.01, 0.05, 0.1, 0.3)], None, False),
        ("rf_reg_ext243", X_ext, mk_rf, [{"max_depth": d, "min_samples_leaf": l, "max_features": "sqrt"} for d in (8, 12) for l in (3, 6)], None, False),
        ("hgb_reg_ext243_bal", X_ext, mk_hgb, [{"max_depth": d, "min_samples_leaf": l, "l2_regularization": r} for d, l, r in [(3, 30, 1.0), (3, 45, 5.0), (4, 30, 2.0), (4, 45, 5.0)]], None, True),
        ("hgb_reg_ext243_unw", X_ext, mk_hgb, [{"max_depth": d, "min_samples_leaf": l, "l2_regularization": r} for d, l, r in [(3, 30, 1.0), (3, 45, 5.0), (4, 30, 2.0), (4, 45, 5.0)]], None, False),
    ]

    bp_14b: dict[str, list[dict[str, Any]]] = {}
    for name, Xmat, mk, grid, rmode, sw in exp14b_specs:
        m, _, bp = _nested_cv_eval(Xmat, y, subjects, class_names, task4_folds, mk, grid, resample_mode=rmode, use_sample_weight=sw)
        stage14b["experiments"][name] = m
        bp_14b[name] = bp
        print(f"  {name:24s} | F1={m['macro_f1']:.4f} | Bal={m['balanced_accuracy']:.4f} | Gap={m['gap']:.4f} | sac={m['sac_f1']:.4f} (s→d={m['sac_as_dr']}, d→s={m['dr_as_sac']}) | {m['elapsed_sec']}s", flush=True)

    # =========================================================================
    # STAGE 14C — PROBABILITY CALIBRATION & UNCERTAINTY (INNER-OOF ONLY)
    # =========================================================================
    print("\n--- STAGE 14C: Participant-Grouped Probability Calibration ---")
    stage14c: dict[str, Any] = {
        "svm_reg_ext243_bal": _calibration_experiment(
            X_ext, y, subjects, task4_folds, "svm_reg_ext243_bal", bp_14b["svm_reg_ext243_bal"], mk_svm, is_svm=True
        ),
        "logreg_l2_ext243": _calibration_experiment(
            X_ext, y, subjects, task4_folds, "logreg_l2_ext243", bp_14b["logreg_l2_ext243"], mk_lr, is_svm=False
        ),
        "rf_reg_ext243": _calibration_experiment(
            X_ext, y, subjects, task4_folds, "rf_reg_ext243", bp_14b["rf_reg_ext243"], mk_rf, is_svm=False
        ),
    }
    for k, cal in stage14c.items():
        print(f"  {k:22s} | raw Brier={cal['uncalibrated_raw_softmax_or_proba']['brier']:.4f} ECE={cal['uncalibrated_raw_softmax_or_proba']['ece_10bin']:.4f} | "
              f"temp Brier={cal['temperature_scaling']['brier']:.4f} NLL={cal['temperature_scaling']['nll']:.4f} ECE={cal['temperature_scaling']['ece_10bin']:.4f} | "
              f"platt Brier={cal['platt_sigmoid_ovr']['brier']:.4f} ECE={cal['platt_sigmoid_ovr']['ece_10bin']:.4f}")

    # =========================================================================
    # STAGE 14D — REPEATED PARTICIPANT-GROUPED STABILITY (5 SEEDS) & AUDIT
    # =========================================================================
    print("\n--- STAGE 14D: Repeated Grouped Stability (5 seeds) & Leakage Audit ---")
    seeds = [42, 101, 202, 303, 404]
    frozen_candidates = [
        ("svm_rbf_baseline_ref_215", X_base, mk_svm, [{"C": 5.0, "gamma": "scale"}]),
        ("svm_reg_ext243_bal", X_ext, mk_svm, [{"C": c, "gamma": g} for c in (1.0, 2.0, 3.0) for g in ("scale", 0.002)]),
        ("logreg_l2_ext243", X_ext, mk_lr, [{"C": c} for c in (0.05, 0.1, 0.3)]),
        ("rf_reg_ext243", X_ext, mk_rf, [{"max_depth": 12, "min_samples_leaf": 3, "max_features": "sqrt"}]),
    ]

    # Build 5 distinct participant-grouped 3-fold splits by permuting subject order before StratifiedGroupKFold
    uniq_subjs = sorted(set(subjects.tolist()))
    repeated_splits: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    leakage_audit = {"subject_overlap_count": 0, "session_overlap_count": 0, "duplicate_clip_id_overlap": 0, "splits_checked": 0}
    for sd in seeds:
        rng = np.random.default_rng(sd)
        perm_subjs = rng.permutation(uniq_subjs)
        rank = {s: i for i, s in enumerate(perm_subjs)}
        # Remap order deterministically so StratifiedGroupKFold sees permuted participant order
        order = np.argsort([rank[s] for s in subjects], kind="mergesort")
        sgkf = StratifiedGroupKFold(n_splits=3)
        rfolds = []
        for itr, iva in sgkf.split(order, y[order], groups=subjects[order]):
            tr_idx = order[itr]
            va_idx = order[iva]
            leakage_audit["subject_overlap_count"] += len(set(subjects[tr_idx]) & set(subjects[va_idx]))
            leakage_audit["session_overlap_count"] += len(set(sessions[tr_idx]) & set(sessions[va_idx]))
            leakage_audit["duplicate_clip_id_overlap"] += len(set(data["clip_ids"][tr_idx]) & set(data["clip_ids"][va_idx]))
            leakage_audit["splits_checked"] += 1
            rfolds.append((tr_idx, va_idx))
        repeated_splits[sd] = rfolds

    # Exact duplicate feature-row audit across Task 4 folds
    dup_feature_rows = int(X_base.shape[0] - len(np.unique(np.round(X_base, 6), axis=0)))
    leakage_audit["exact_duplicate_summary_rows"] = dup_feature_rows

    stage14d: dict[str, Any] = {"seeds": seeds, "leakage_audit": leakage_audit, "candidates": {}}
    for cname, Xmat, mk, grid in frozen_candidates:
        runs = []
        all_f1, all_bacc, all_gap, all_sac = [], [], [], []
        ci_seed42 = None
        for sd in seeds:
            m, y_oof_sd, _ = _nested_cv_eval(Xmat, y, subjects, class_names, repeated_splits[sd], mk, grid, seed=sd)
            runs.append({"seed": sd, "macro_f1": m["macro_f1"], "balanced_accuracy": m["balanced_accuracy"], "gap": m["gap"], "sac_f1": m["sac_f1"], "part_acc_mean": m["part_acc_mean"]})
            all_f1.append(m["macro_f1"])
            all_bacc.append(m["balanced_accuracy"])
            all_gap.append(m["gap"])
            all_sac.append(m["sac_f1"])
            if sd == 42:
                ci_seed42 = _participant_bootstrap_ci(y, y_oof_sd, subjects, n_boot=1000, seed=42)
        stage14d["candidates"][cname] = {
            "runs": runs,
            "macro_f1_mean": round(float(np.mean(all_f1)), 4),
            "macro_f1_std": round(float(np.std(all_f1, ddof=0)), 4),
            "balanced_acc_mean": round(float(np.mean(all_bacc)), 4),
            "balanced_acc_std": round(float(np.std(all_bacc, ddof=0)), 4),
            "gap_mean": round(float(np.mean(all_gap)), 4),
            "sac_f1_mean": round(float(np.mean(all_sac)), 4),
            "participant_cluster_bootstrap_seed42": ci_seed42,
        }
        cinfo = stage14d["candidates"][cname]
        print(f"  {cname:26s} | F1={cinfo['macro_f1_mean']:.4f}±{cinfo['macro_f1_std']:.4f} | Bal={cinfo['balanced_acc_mean']:.4f} | Gap={cinfo['gap_mean']:.4f} | sac={cinfo['sac_f1_mean']:.4f} | 95%CI={ci_seed42['macro_f1_95ci']}", flush=True)

    # Save versioned summary JSON + checksums
    report = {
        "program": "ASDInsight Backend & ML Completion Program (Stages 14A-14D)",
        "non_diagnostic": True,
        "exploratory_reused_dataset": True,
        "external_validation_status": "BLOCKED_NO_EXTERNAL_COHORT",
        "mediapipe_compatibility_status": "INCOMPATIBLE_ROMP2D_ONLY",
        "dataset_dir": "artifacts/datasets/mmasd_romp2d_temporal_v1",
        "dataset_summary_sha256": data["summary_sha256"],
        "dataset_t64_sha256": data["t64_sha256"],
        "n_clips": int(len(y)),
        "n_participants": int(len(uniq_subjs)),
        "n_classes": int(len(class_names)),
        "class_names": class_names,
        "total_elapsed_sec": round(time.perf_counter() - t_all, 2),
        "stage_14a_overfitting": stage14a,
        "stage_14b_imbalance_weak_class": stage14b,
        "stage_14c_calibration": stage14c,
        "stage_14d_stability_and_audit": stage14d,
    }
    out_json = OUT_DIR / "stages_14abcd_results.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Save candidate artifact only if best 14A/14B candidate strictly improves Macro-F1 OR reduces gap significantly without hurting F1
    best_name = max(stage14d["candidates"], key=lambda k: stage14d["candidates"][k]["macro_f1_mean"])
    if best_name == "svm_reg_ext243_bal":
        est_final = mk_svm(bp_14b["svm_reg_ext243_bal"][0])
        est_final.fit(X_ext, y)
        model_path = OUT_DIR / "candidate_svm_reg_ext243_romp2d_ONLY.joblib"
        joblib.dump(
            {
                "estimator": est_final,
                "feature_schema": "mmasd_romp2d_summary215_plus_coordrhythm28_v1",
                "coord_rhythm_feature_names": cr_names,
                "classes": class_names,
                "non_diagnostic": True,
                "romp2d_offline_only": True,
                "mediapipe_compatible": False,
                "selected_from": "Stage 14D repeated grouped CV (exploratory reused MMASD dataset)",
            },
            model_path,
        )
        print(f"Saved candidate offline ROMP2D artifact: {model_path.name} (SHA-256: {_sha256_file(model_path)})")

    print(f"\nDONE in {report['total_elapsed_sec']}s -> {out_json}")


if __name__ == "__main__":
    main()
