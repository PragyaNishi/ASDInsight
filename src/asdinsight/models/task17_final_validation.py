"""Task 17 — Final ML Stability, Generalization & Candidate Validation (MMASD ROMP2D Only).

Key rigor guarantees:
- Five genuinely DISTINCT 3-fold participant-grouped partitions using
  `StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)` with predeclared seeds
  `[11, 29, 47, 73, 101]` (never selected post-hoc).
- Verifies pairwise partition distinctness via SHA-256 fingerprints of sorted `val_subjects`.
- Verifies zero participant, session, and clip overlap across every fold, and all 11 classes
  represented in every train and validation fold.
- Evaluates the 5 frozen candidates using identical outer splits; all preprocessing,
  resampling, hyperparameter selection, and calibration fit strictly inside outer training folds.
- Computes paired participant-clustered bootstrap 95% CIs (B=1,000) across repeated partitions.
- Stores ZERO raw participant IDs in `final_validation_report.json` (API-safe anonymization).
- Saves isolated artifacts strictly under `artifacts/models/research_mmasd_final_validation_v1/`.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import softmax
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import VarianceThreshold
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

from asdinsight.models.backend_completion_experiments import (
    _apply_train_resample,
    _ece_and_reliability,
    _fit_temp_scaler,
    _load_data,
    _multiclass_brier,
    _sanitize,
    _sha256_file,
    extract_coordination_rhythm_features,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = PROJECT_ROOT / "artifacts" / "models" / "research_mmasd_final_validation_v1"
PREDECLARED_SEEDS = [11, 29, 47, 73, 101]


def _make_distinct_partitions(
    y: np.ndarray,
    subjects: np.ndarray,
    sessions: np.ndarray,
    clip_ids: np.ndarray,
    n_classes: int,
    seeds: list[int],
) -> tuple[dict[int, list[tuple[np.ndarray, np.ndarray]]], list[dict[str, Any]]]:
    """Build and verify genuinely distinct 3-fold StratifiedGroupKFold partitions."""
    partitions: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    meta: list[dict[str, Any]] = []
    seen_fps: set[str] = set()
    indices = np.arange(len(y))

    for sd in seeds:
        sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=sd)
        folds: list[tuple[np.ndarray, np.ndarray]] = []
        fold_fps: list[str] = []
        fold_summaries: list[dict[str, Any]] = []
        for fi, (tr, va) in enumerate(sgkf.split(indices, y, groups=subjects)):
            tr_s = set(subjects[tr].tolist())
            va_s = set(subjects[va].tolist())
            assert len(tr_s & va_s) == 0, f"Participant leak on seed={sd}, fold={fi}"
            assert len(set(sessions[tr].tolist()) & set(sessions[va].tolist())) == 0, "Session leak!"
            assert len(set(clip_ids[tr].tolist()) & set(clip_ids[va].tolist())) == 0, "Clip leak!"
            tr_cls = len(np.unique(y[tr]))
            va_cls = len(np.unique(y[va]))
            assert tr_cls == n_classes and va_cls == n_classes, f"Missing class in seed={sd}, fold={fi}: tr={tr_cls}, va={va_cls}"
            fp = hashlib.sha256(",".join(sorted(va_s)).encode("utf-8")).hexdigest()[:16]
            fold_fps.append(fp)
            fold_summaries.append({
                "fold_index": fi,
                "train_clips": int(len(tr)),
                "val_clips": int(len(va)),
                "train_participants": len(tr_s),
                "val_participants": len(va_s),
                "train_classes": tr_cls,
                "val_classes": va_cls,
                "val_subjects_fingerprint": fp,
            })
            folds.append((tr, va))
        # Canonical order-independent partition fingerprint
        part_fp = hashlib.sha256("|".join(sorted(fold_fps)).encode("utf-8")).hexdigest()[:20]
        assert part_fp not in seen_fps, f"Duplicate partition generated for seed={sd}!"
        seen_fps.add(part_fp)
        partitions[sd] = folds
        meta.append({
            "seed": sd,
            "partition_fingerprint": part_fp,
            "folds": fold_summaries,
        })

    # Compute pairwise participant-pair co-assignment disagreement to prove genuine distinctness
    jaccard_diffs = []
    for i in range(len(seeds)):
        sets_i = [frozenset(subjects[va].tolist()) for _, va in partitions[seeds[i]]]
        for j in range(i + 1, len(seeds)):
            sets_j = [frozenset(subjects[va].tolist()) for _, va in partitions[seeds[j]]]
            best_ov = []
            for si in sets_i:
                ov = max(len(si & sj) / len(si | sj) for sj in sets_j)
                best_ov.append(ov)
            jaccard_diffs.append(round(1.0 - float(np.mean(best_ov)), 4))

    for m in meta:
        m["pairwise_mean_jaccard_distance_across_all_pairs"] = round(float(np.mean(jaccard_diffs)), 4)
        m["pairwise_min_jaccard_distance"] = round(float(np.min(jaccard_diffs)), 4)

    return partitions, meta


def _mk_svm(p: dict[str, Any]) -> Pipeline:
    return Pipeline([
        ("vt", VarianceThreshold(0.0)),
        ("scaler", StandardScaler()),
        ("clf", SVC(C=p["C"], gamma=p["gamma"], kernel="rbf", class_weight="balanced", probability=False, random_state=42)),
    ])


def _mk_lr(p: dict[str, Any]) -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=p["C"], class_weight="balanced", max_iter=1000, random_state=42)),
    ])


def _mk_rf(p: dict[str, Any]) -> Pipeline:
    return Pipeline([
        ("clf", RandomForestClassifier(
            n_estimators=150,
            max_depth=p["max_depth"],
            min_samples_leaf=p["min_samples_leaf"],
            max_features="sqrt",
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=4,
        )),
    ])


def _run_candidate_on_partition(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    class_names: list[str],
    folds: list[tuple[np.ndarray, np.ndarray]],
    make_fn,
    grid: list[dict[str, Any]],
    *,
    resample_mode: str | None = None,
    seed: int = 11,
    collect_probs: bool = False,
    temp_scale_rf: bool = False,
) -> dict[str, Any]:
    n_classes = len(class_names)
    n = len(y)
    y_oof = np.full(n, -1, dtype=np.int64)
    oof_raw_p = np.zeros((n, n_classes), dtype=np.float64) if collect_probs else None
    oof_tmp_p = np.zeros((n, n_classes), dtype=np.float64) if (collect_probs and temp_scale_rf) else None
    train_f1s: list[float] = []
    fold_f1s: list[float] = []
    fit_secs = 0.0
    infer_secs = 0.0
    temps: list[float] = []
    abst_folds: list[dict[str, Any]] = []
    best_params_by_fold: list[dict[str, Any]] = []

    for fi, (tr, va) in enumerate(folds):
        X_tr, y_tr, g_tr = X[tr], y[tr], subjects[tr]
        X_va, y_va = X[va], y[va]

        best_p = grid[0]
        if len(grid) > 1:
            inner_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed + 1000 + fi)
            inner_splits = list(inner_cv.split(X_tr, y_tr, groups=g_tr))
            best_s = -1.0
            for params in grid:
                sc = []
                for itr, iva in inner_splits:
                    xi, yi = X_tr[itr], y_tr[itr]
                    if resample_mode:
                        xi, yi = _apply_train_resample(xi, yi, resample_mode, seed + fi)
                    est_i = make_fn(params)
                    est_i.fit(xi, yi)
                    sc.append(float(f1_score(y_tr[iva], est_i.predict(X_tr[iva]), average="macro", zero_division=0)))
                ms = float(np.mean(sc))
                if ms > best_s:
                    best_s = ms
                    best_p = params
        best_params_by_fold.append(best_p)

        t_fit = time.perf_counter()
        X_fit, y_fit = X_tr, y_tr
        if resample_mode:
            X_fit, y_fit = _apply_train_resample(X_fit, y_fit, resample_mode, seed + fi)
        est = make_fn(best_p)
        est.fit(X_fit, y_fit)
        fit_secs += time.perf_counter() - t_fit

        t_inf = time.perf_counter()
        pred_va = est.predict(X_va)
        if collect_probs:
            p_va = est.predict_proba(X_va)
            assert oof_raw_p is not None
            oof_raw_p[va] = p_va
        infer_secs += time.perf_counter() - t_inf

        y_oof[va] = pred_va
        train_f1s.append(float(f1_score(y_tr, est.predict(X_tr), average="macro", zero_division=0)))
        fold_f1s.append(float(f1_score(y_va, pred_va, average="macro", zero_division=0)))

        if collect_probs and temp_scale_rf:
            assert oof_tmp_p is not None
            in_cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed + 2000 + fi)
            in_probs = np.zeros((len(tr), n_classes), dtype=np.float64)
            for itr, iva in in_cv.split(X_tr, y_tr, groups=g_tr):
                ec = make_fn(best_p)
                ec.fit(X_tr[itr], y_tr[itr])
                in_probs[iva] = ec.predict_proba(X_tr[iva])
            in_logits = np.log(np.clip(in_probs, 1e-6, 1.0))
            t_opt = _fit_temp_scaler(in_logits, y_tr)
            temps.append(round(t_opt, 4))
            va_logits = np.log(np.clip(p_va, 1e-6, 1.0))
            va_t = softmax(va_logits / t_opt, axis=1)
            oof_tmp_p[va] = va_t

            in_t = softmax(in_logits / t_opt, axis=1)
            thr = float(np.quantile(np.max(in_t, axis=1), 0.15))
            vc = np.max(va_t, axis=1)
            vp = np.argmax(va_t, axis=1)
            keep = vc >= thr
            abst_folds.append({
                "fold": fi,
                "threshold": round(thr, 4),
                "coverage": round(float(np.mean(keep)), 4),
                "selective_acc": round(float(np.mean(vp[keep] == y_va[keep])), 4) if np.any(keep) else 0.0,
                "unfiltered_acc": round(float(np.mean(vp == y_va)), 4),
            })

    assert np.all(y_oof >= 0)
    mf1 = float(f1_score(y, y_oof, average="macro", zero_division=0))
    wf1 = float(f1_score(y, y_oof, average="weighted", zero_division=0))
    bacc = float(balanced_accuracy_score(y, y_oof))
    acc = float(accuracy_score(y, y_oof))
    tr_m = float(np.mean(train_f1s))
    prec, rec, f1c, _ = precision_recall_fscore_support(y, y_oof, labels=list(range(n_classes)), zero_division=0)
    cm = confusion_matrix(y, y_oof, labels=list(range(n_classes)))
    sac_i = class_names.index("sing_and_clap_sac")
    dr_i = class_names.index("drumming_dr")

    return {
        "seed": seed,
        "macro_f1": mf1,
        "balanced_accuracy": bacc,
        "weighted_f1": wf1,
        "accuracy": acc,
        "train_macro_f1": tr_m,
        "gap": tr_m - mf1,
        "fold_macro_f1s": fold_f1s,
        "sac_f1": float(f1c[sac_i]),
        "sac_precision": float(prec[sac_i]),
        "sac_recall": float(rec[sac_i]),
        "dr_f1": float(f1c[dr_i]),
        "sac_as_dr": int(cm[sac_i, dr_i]),
        "dr_as_sac": int(cm[dr_i, sac_i]),
        "per_class_precision": prec.tolist(),
        "per_class_recall": rec.tolist(),
        "per_class_f1": f1c.tolist(),
        "confusion_matrix": cm.tolist(),
        "fit_sec": fit_secs,
        "infer_sec": infer_secs,
        "y_oof": y_oof,
        "oof_raw_p": oof_raw_p,
        "oof_tmp_p": oof_tmp_p,
        "temps": temps,
        "abst_folds": abst_folds,
        "best_params_by_fold": best_params_by_fold,
    }


def _participant_cluster_bootstrap_paired(
    y: np.ndarray,
    subjects: np.ndarray,
    oof_list_cand: list[np.ndarray],
    oof_list_base: list[np.ndarray],
    sac_idx: int,
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired participant-clustered bootstrap accounting for repeated predictions per subject.

    Each bootstrap replicate draws 32 participants with replacement; ALL 5 partition OOF
    predictions belonging to the sampled participants move together as one cluster.
    """
    rng = np.random.default_rng(seed)
    uniq = np.array(sorted(set(subjects.tolist())))
    subj_idx = {s: np.where(subjects == s)[0] for s in uniq}

    d_f1, d_bal, d_sac = [], [], []
    c_f1, c_bal = [], []
    for _ in range(n_boot):
        draw = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([subj_idx[s] for s in draw])
        y_b = y[idx]
        # Average metric across the 5 distinct partitions on the exact same participant draw
        f1_c_r, f1_b_r, bal_c_r, bal_b_r, sac_c_r, sac_b_r = [], [], [], [], [], []
        for oc, ob in zip(oof_list_cand, oof_list_base):
            yc_b, yb_b = oc[idx], ob[idx]
            f1_c_r.append(float(f1_score(y_b, yc_b, average="macro", zero_division=0)))
            f1_b_r.append(float(f1_score(y_b, yb_b, average="macro", zero_division=0)))
            bal_c_r.append(float(balanced_accuracy_score(y_b, yc_b)))
            bal_b_r.append(float(balanced_accuracy_score(y_b, yb_b)))
            # Binary sac F1 inside replicate
            tp_c = float(np.sum((y_b == sac_idx) & (yc_b == sac_idx)))
            fp_c = float(np.sum((y_b != sac_idx) & (yc_b == sac_idx)))
            fn_c = float(np.sum((y_b == sac_idx) & (yc_b != sac_idx)))
            sac_c_r.append((2 * tp_c / (2 * tp_c + fp_c + fn_c)) if (2 * tp_c + fp_c + fn_c) > 0 else 0.0)
            tp_b = float(np.sum((y_b == sac_idx) & (yb_b == sac_idx)))
            fp_b = float(np.sum((y_b != sac_idx) & (yb_b == sac_idx)))
            fn_b = float(np.sum((y_b == sac_idx) & (yb_b != sac_idx)))
            sac_b_r.append((2 * tp_b / (2 * tp_b + fp_b + fn_b)) if (2 * tp_b + fp_b + fn_b) > 0 else 0.0)
        mc, mb = float(np.mean(f1_c_r)), float(np.mean(f1_b_r))
        bc, bb = float(np.mean(bal_c_r)), float(np.mean(bal_b_r))
        c_f1.append(mc)
        c_bal.append(bc)
        d_f1.append(mc - mb)
        d_bal.append(bc - bb)
        d_sac.append(float(np.mean(sac_c_r)) - float(np.mean(sac_b_r)))

    return {
        "n_boot": n_boot,
        "macro_f1_95ci": [round(float(np.percentile(c_f1, 2.5)), 4), round(float(np.percentile(c_f1, 97.5)), 4)],
        "balanced_acc_95ci": [round(float(np.percentile(c_bal, 2.5)), 4), round(float(np.percentile(c_bal, 97.5)), 4)],
        "delta_macro_f1_mean": round(float(np.mean(d_f1)), 4),
        "delta_macro_f1_95ci": [round(float(np.percentile(d_f1, 2.5)), 4), round(float(np.percentile(d_f1, 97.5)), 4)],
        "delta_macro_f1_prob_gt_0": round(float(np.mean(np.array(d_f1) > 0.0)), 4),
        "delta_balanced_acc_mean": round(float(np.mean(d_bal)), 4),
        "delta_balanced_acc_95ci": [round(float(np.percentile(d_bal, 2.5)), 4), round(float(np.percentile(d_bal, 97.5)), 4)],
        "delta_sac_f1_mean": round(float(np.mean(d_sac)), 4),
        "delta_sac_f1_95ci": [round(float(np.percentile(d_sac, 2.5)), 4), round(float(np.percentile(d_sac, 97.5)), 4)],
    }


def _summarize_calibration_runs(
    y: np.ndarray,
    probs_list: list[np.ndarray],
    n_classes: int,
) -> dict[str, Any]:
    briers, nlls, eces = [], [], []
    pooled_p = np.vstack(probs_list)
    pooled_y = np.tile(y, len(probs_list))
    for p in probs_list:
        pc = np.clip(p, 1e-12, 1.0)
        pc = pc / pc.sum(axis=1, keepdims=True)
        briers.append(_multiclass_brier(pc, y, n_classes))
        nlls.append(float(log_loss(y, pc, labels=list(range(n_classes)))))
        ece, _ = _ece_and_reliability(pc, y)
        eces.append(ece)
    _, rel_pooled = _ece_and_reliability(np.clip(pooled_p, 1e-12, 1.0) / np.clip(pooled_p, 1e-12, 1.0).sum(axis=1, keepdims=True), pooled_y)
    return {
        "brier_mean": round(float(np.mean(briers)), 4),
        "brier_std": round(float(np.std(briers, ddof=0)), 4),
        "nll_mean": round(float(np.mean(nlls)), 4),
        "nll_std": round(float(np.std(nlls, ddof=0)), 4),
        "ece_10bin_mean": round(float(np.mean(eces)), 4),
        "ece_10bin_std": round(float(np.std(eces, ddof=0)), 4),
        "reliability_bins_pooled_5parts": rel_pooled,
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = _load_data()
    X_base = _sanitize(data["X_summary"])
    X_cr, cr_names = extract_coordination_rhythm_features(data)
    X_ext = np.hstack([X_base, X_cr])
    y = data["y"]
    subjects = data["subjects"]
    sessions = data["sessions"]
    clip_ids = data["clip_ids"]
    class_names = data["class_names"]
    n_classes = len(class_names)
    sac_i = class_names.index("sing_and_clap_sac")
    uniq_subjs = sorted(set(subjects.tolist()))

    print("Building 5 genuinely distinct 3-fold StratifiedGroupKFold partitions...", flush=True)
    partitions, part_meta = _make_distinct_partitions(y, subjects, sessions, clip_ids, n_classes, PREDECLARED_SEEDS)
    print(f"VERIFIED: {len(part_meta)} distinct partitions | mean Jaccard distance={part_meta[0]['pairwise_mean_jaccard_distance_across_all_pairs']} (min={part_meta[0]['pairwise_min_jaccard_distance']})", flush=True)

    candidates = [
        ("task4_svm_rbf_baseline", "SVM (RBF) Baseline (215)", X_base, _mk_svm, [{"C": 5.0, "gamma": "scale"}], None, False, False),
        ("svm_reg_ext243_bal", "SVM (RBF) Reg + CoordRhythm (243)", X_ext, _mk_svm, [{"C": c, "gamma": g} for c in (0.5, 1.0, 2.0, 3.0) for g in ("scale", 0.002, 0.005)], None, False, False),
        ("svm_reg_ext243_os_sac", "SVM (RBF) Reg + OS sac (243)", X_ext, _mk_svm, [{"C": c, "gamma": g} for c in (0.5, 1.0, 2.0, 3.0) for g in ("scale", 0.002, 0.005)], "oversample_sac_2x", False, False),
        ("logreg_l2_ext243", "Logistic Reg. L2 (243)", X_ext, _mk_lr, [{"C": c} for c in (0.01, 0.05, 0.1, 0.3)], None, True, False),
        ("rf_reg_ext243", "Random Forest Reg + Temp (243)", X_ext, _mk_rf, [{"max_depth": d, "min_samples_leaf": l} for d in (8, 12) for l in (3, 6)], None, True, True),
    ]

    raw_runs: dict[str, list[dict[str, Any]]] = {}
    candidate_summaries: dict[str, Any] = {}
    calibration_report: dict[str, Any] = {}

    for key, label, Xmat, mk, grid, rmode, col_p, tmp_rf in candidates:
        print(f"\nRunning {key} across 5 distinct partitions...", flush=True)
        runs = []
        for sd in PREDECLARED_SEEDS:
            r = _run_candidate_on_partition(
                Xmat, y, subjects, class_names, partitions[sd], mk, grid,
                resample_mode=rmode, seed=sd, collect_probs=col_p, temp_scale_rf=tmp_rf,
            )
            runs.append(r)
            print(f"  seed={sd} | F1={r['macro_f1']:.4f} | Bal={r['balanced_accuracy']:.4f} | Gap={r['gap']:.4f} | sac={r['sac_f1']:.4f} (s→d={r['sac_as_dr']}, d→s={r['dr_as_sac']}) | fit={r['fit_sec']:.1f}s", flush=True)
        raw_runs[key] = runs

        mf1s = [r["macro_f1"] for r in runs]
        baccs = [r["balanced_accuracy"] for r in runs]
        wf1s = [r["weighted_f1"] for r in runs]
        accs = [r["accuracy"] for r in runs]
        trs = [r["train_macro_f1"] for r in runs]
        gaps = [r["gap"] for r in runs]
        sacs = [r["sac_f1"] for r in runs]
        drs = [r["dr_f1"] for r in runs]
        fits = [r["fit_sec"] for r in runs]
        infs = [r["infer_sec"] for r in runs]

        # Anonymized per-participant mean accuracy across all 5 partitions (NO raw IDs saved!)
        p_accs = sorted([
            round(float(np.mean([np.mean(r["y_oof"][subjects == s] == y[subjects == s]) for r in runs])), 4)
            for s in uniq_subjs
        ])

        mean_cm = np.mean([r["confusion_matrix"] for r in runs], axis=0)
        mean_pc_f1 = np.mean([r["per_class_f1"] for r in runs], axis=0)
        mean_pc_p = np.mean([r["per_class_precision"] for r in runs], axis=0)
        mean_pc_r = np.mean([r["per_class_recall"] for r in runs], axis=0)

        candidate_summaries[key] = {
            "model_key": key,
            "display_label": label,
            "n_features": int(Xmat.shape[1]),
            "probabilities_calibrated": bool(tmp_rf or key == "logreg_l2_ext243"),
            "calibration_note": (
                "Temperature-scaled via strictly inner-OOF 4-fold grouped CV" if tmp_rf
                else ("Raw multinomial Logistic Regression probabilities" if key == "logreg_l2_ext243"
                      else "Not calibrated (SVM decision scores; do NOT treat as calibrated probabilities)")
            ),
            "macro_f1_mean": round(float(np.mean(mf1s)), 4),
            "macro_f1_std": round(float(np.std(mf1s, ddof=0)), 4),
            "macro_f1_min": round(float(np.min(mf1s)), 4),
            "macro_f1_max": round(float(np.max(mf1s)), 4),
            "balanced_acc_mean": round(float(np.mean(baccs)), 4),
            "balanced_acc_std": round(float(np.std(baccs, ddof=0)), 4),
            "weighted_f1_mean": round(float(np.mean(wf1s)), 4),
            "accuracy_mean": round(float(np.mean(accs)), 4),
            "train_macro_f1_mean": round(float(np.mean(trs)), 4),
            "gap_mean": round(float(np.mean(gaps)), 4),
            "gap_std": round(float(np.std(gaps, ddof=0)), 4),
            "sac_f1_mean": round(float(np.mean(sacs)), 4),
            "sac_f1_std": round(float(np.std(sacs, ddof=0)), 4),
            "dr_f1_mean": round(float(np.mean(drs)), 4),
            "sac_as_dr_mean": round(float(np.mean([r["sac_as_dr"] for r in runs])), 2),
            "dr_as_sac_mean": round(float(np.mean([r["dr_as_sac"] for r in runs])), 2),
            "fit_sec_mean": round(float(np.mean(fits)), 2),
            "infer_sec_mean": round(float(np.mean(infs)), 4),
            "per_partition_metrics": [
                {
                    "seed": r["seed"],
                    "macro_f1": round(r["macro_f1"], 4),
                    "balanced_accuracy": round(r["balanced_accuracy"], 4),
                    "gap": round(r["gap"], 4),
                    "sac_f1": round(r["sac_f1"], 4),
                    "sac_as_dr": r["sac_as_dr"],
                    "dr_as_sac": r["dr_as_sac"],
                }
                for r in runs
            ],
            "per_class_mean": {
                c: {
                    "precision": round(float(mean_pc_p[i]), 4),
                    "recall": round(float(mean_pc_r[i]), 4),
                    "f1": round(float(mean_pc_f1[i]), 4),
                    "support": int(np.sum(y == i)),
                }
                for i, c in enumerate(class_names)
            },
            "mean_confusion_matrix": [[round(float(x), 2) for x in row] for row in mean_cm.tolist()],
            "anonymized_participant_summary": {
                "n_participants": len(p_accs),
                "mean": round(float(np.mean(p_accs)), 4),
                "std": round(float(np.std(p_accs, ddof=0)), 4),
                "median": round(float(np.median(p_accs)), 4),
                "min": p_accs[0],
                "max": p_accs[-1],
                "sorted_accuracies_anonymized": p_accs,
            },
        }

        if key == "rf_reg_ext243":
            calibration_report["rf_raw"] = _summarize_calibration_runs(y, [r["oof_raw_p"] for r in runs], n_classes)
            calibration_report["rf_temperature_scaled"] = _summarize_calibration_runs(y, [r["oof_tmp_p"] for r in runs], n_classes)
            all_temps = [t for r in runs for t in r["temps"]]
            all_abst = [a for r in runs for a in r["abst_folds"]]
            calibration_report["rf_temperatures_all_folds"] = all_temps
            calibration_report["rf_temperature_median"] = round(float(np.median(all_temps)), 4)
            calibration_report["rf_selective_abstention_summary"] = {
                "target_coverage": 0.85,
                "mean_coverage": round(float(np.mean([a["coverage"] for a in all_abst])), 4),
                "mean_selective_acc": round(float(np.mean([a["selective_acc"] for a in all_abst])), 4),
                "mean_unfiltered_acc": round(float(np.mean([a["unfiltered_acc"] for a in all_abst])), 4),
                "mean_acc_gain": round(float(np.mean([a["selective_acc"] - a["unfiltered_acc"] for a in all_abst])), 4),
            }
        elif key == "logreg_l2_ext243":
            calibration_report["logreg_raw"] = _summarize_calibration_runs(y, [r["oof_raw_p"] for r in runs], n_classes)

    # Paired participant-clustered bootstrap vs baseline
    print("\nComputing paired participant-clustered bootstrap 95% CIs (B=1,000)...", flush=True)
    base_oofs = [r["y_oof"] for r in raw_runs["task4_svm_rbf_baseline"]]
    for key in candidate_summaries:
        cand_oofs = [r["y_oof"] for r in raw_runs[key]]
        if key == "task4_svm_rbf_baseline":
            # Self-CI only
            ci = _participant_cluster_bootstrap_paired(y, subjects, base_oofs, base_oofs, sac_i, n_boot=1000, seed=42)
            candidate_summaries[key]["bootstrap_vs_baseline"] = {
                "macro_f1_95ci": ci["macro_f1_95ci"],
                "balanced_acc_95ci": ci["balanced_acc_95ci"],
                "delta_macro_f1_mean": 0.0,
                "delta_macro_f1_95ci": [0.0, 0.0],
                "delta_macro_f1_prob_gt_0": None,
                "delta_sac_f1_mean": 0.0,
                "delta_sac_f1_95ci": [0.0, 0.0],
            }
        else:
            ci = _participant_cluster_bootstrap_paired(y, subjects, cand_oofs, base_oofs, sac_i, n_boot=1000, seed=42)
            candidate_summaries[key]["bootstrap_vs_baseline"] = ci

        # Weak-class participant concentration audit: how many of 32 participants improved/worsened on sac
        sac_subjs = sorted(set(subjects[y == sac_i].tolist()))
        imp_cnt, eq_cnt, wor_cnt = 0, 0, 0
        for s in sac_subjs:
            idx_s = np.where((subjects == s) & (y == sac_i))[0]
            sc = float(np.mean([np.mean(r["y_oof"][idx_s] == sac_i) for r in raw_runs[key]]))
            sb = float(np.mean([np.mean(r["y_oof"][idx_s] == sac_i) for r in raw_runs["task4_svm_rbf_baseline"]]))
            if sc > sb + 1e-6:
                imp_cnt += 1
            elif sc < sb - 1e-6:
                wor_cnt += 1
            else:
                eq_cnt += 1
        candidate_summaries[key]["sac_participant_concentration"] = {
            "n_participants_with_sac": len(sac_subjs),
            "improved": imp_cnt,
            "unchanged": eq_cnt,
            "worsened": wor_cnt,
        }

    # Pick recommendation summary strictly from multi-partition evidence
    best_cls_key = max(candidate_summaries, key=lambda k: candidate_summaries[k]["macro_f1_mean"])
    best_gap_key = min(candidate_summaries, key=lambda k: candidate_summaries[k]["gap_mean"])
    best_cal_key = "rf_reg_ext243" if calibration_report["rf_temperature_scaled"]["brier_mean"] <= calibration_report["logreg_raw"]["brier_mean"] else "logreg_l2_ext243"

    recommendations = {
        "best_classification_candidate": best_cls_key,
        "best_calibrated_candidate": best_cal_key,
        "best_generalization_gap_candidate": best_gap_key,
        "recommended_overall_offline_research_candidate": best_cls_key,
        "rationale": (
            f"{best_cls_key} leads mean Macro-F1 ({candidate_summaries[best_cls_key]['macro_f1_mean']:.4f} "
            f"± {candidate_summaries[best_cls_key]['macro_f1_std']:.4f}) and Balanced Accuracy "
            f"({candidate_summaries[best_cls_key]['balanced_acc_mean']:.4f}) across 5 genuinely distinct "
            f"participant-grouped partitions. Note: SVM decision scores are NOT calibrated; for workflows "
            f"requiring calibrated offline probabilities or selective abstention, {best_cal_key} "
            f"(temperature-scaled RF Brier={calibration_report['rf_temperature_scaled']['brier_mean']:.4f}, "
            f"ECE={calibration_report['rf_temperature_scaled']['ece_10bin_mean']:.4f}) is preferred."
        ),
    }

    # Save full-cohort fitted final offline artifacts (clearly marked NOT evaluation-fold models)
    svm_params = {"C": 2.0, "gamma": "scale"}
    svm_full = _mk_svm(svm_params).fit(X_ext, y)
    svm_path = OUT_DIR / "final_fullcohort_svm_reg_ext243_bal_romp2d_ONLY.joblib"
    joblib.dump({
        "estimator": svm_full,
        "artifact_role": "full_cohort_fitted_offline_research_model_NOT_eval_fold",
        "feature_schema": "mmasd_romp2d_summary215_plus_coordrhythm28_v1",
        "coord_rhythm_feature_names": cr_names,
        "classes": class_names,
        "hyperparameters": svm_params,
        "calibrated": False,
        "non_diagnostic": True,
        "romp2d_offline_only": True,
        "mediapipe_compatible": False,
    }, svm_path)

    rf_params = {"max_depth": 12, "min_samples_leaf": 3}
    rf_full = _mk_rf(rf_params).fit(X_ext, y)
    rf_path = OUT_DIR / "final_fullcohort_rf_reg_ext243_tempscaled_romp2d_ONLY.joblib"
    joblib.dump({
        "estimator": rf_full,
        "artifact_role": "full_cohort_fitted_offline_research_model_NOT_eval_fold",
        "feature_schema": "mmasd_romp2d_summary215_plus_coordrhythm28_v1",
        "coord_rhythm_feature_names": cr_names,
        "classes": class_names,
        "hyperparameters": rf_params,
        "calibrated": True,
        "calibration_method": "temperature_scaling_inner_oof_median",
        "temperature_T": calibration_report["rf_temperature_median"],
        "non_diagnostic": True,
        "romp2d_offline_only": True,
        "mediapipe_compatible": False,
    }, rf_path)

    report = {
        "task": "Task 17 — Final ML Stability, Generalization & Candidate Validation",
        "schema_version": "task17_final_validation_v1",
        "non_diagnostic": True,
        "romp2d_offline_only": True,
        "mediapipe_compatible": False,
        "exploratory_reused_dataset": True,
        "external_validation_status": "BLOCKED_NO_EXTERNAL_COHORT",
        "clinical_validity_claimed": False,
        "dataset_name": "MMASD",
        "n_clips": int(len(y)),
        "n_participants": int(len(uniq_subjs)),
        "n_classes": n_classes,
        "classes": class_names,
        "predeclared_seeds": PREDECLARED_SEEDS,
        "n_distinct_partitions": len(part_meta),
        "partitions": part_meta,
        "candidates": candidate_summaries,
        "calibration_comparison": calibration_report,
        "recommendations": recommendations,
        "coord_rhythm_feature_names": cr_names,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
        "limitations": [
            "Same 32-participant MMASD cohort was previously used in exploratory development — repeated grouped CV is NOT independent external validation.",
            "Native MMASD recording FPS remains unverified (25-30 fps upstream range).",
            "ROMP2D (SMPL-24) is NOT compatible with live MediaPipe Pose 33 video uploads.",
            "SVM decision scores are NOT calibrated probabilities; use temperature-scaled RF or Logistic Regression for calibrated offline probabilities.",
            "No ASD-vs-TD diagnostic labels exist locally; strictly non-diagnostic motor activity recognition only.",
        ],
    }

    rep_path = OUT_DIR / "final_validation_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    manifest = {
        "schema_version": "task17_final_validation_v1",
        "non_diagnostic": True,
        "romp2d_offline_only": True,
        "mediapipe_compatible": False,
        "intended_use": "Offline exploratory MMASD 11-class motor activity research only.",
        "prohibited_use": "Autism diagnosis, clinical screening, or live MediaPipe video prediction.",
        "dataset_summary_sha256": data["summary_sha256"],
        "dataset_t64_sha256": data["t64_sha256"],
        "artifacts": {
            "final_validation_report.json": _sha256_file(rep_path),
            svm_path.name: _sha256_file(svm_path),
            rf_path.name: _sha256_file(rf_path),
        },
        "recommendations": recommendations,
    }
    man_path = OUT_DIR / "manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    checksums = {
        "final_validation_report.json": _sha256_file(rep_path),
        "manifest.json": _sha256_file(man_path),
        svm_path.name: _sha256_file(svm_path),
        rf_path.name: _sha256_file(rf_path),
    }
    (OUT_DIR / "checksums_sha256.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")

    print(f"\n=== TASK 17 COMPLETE in {report['total_elapsed_sec']}s ===")
    print(f"RECOMMENDED: {recommendations}")
    print(f"REPORT: {rep_path}")


if __name__ == "__main__":
    main()
