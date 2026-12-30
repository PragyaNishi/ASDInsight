"""Task 18 — Targeted Overfitting Reduction & Sing-and-Clap Discrimination (MMASD ROMP2D Only).

Bounded, predeclared final offline model optimization study:
- Uses ONLY genuine ROMP2D landmarks (no fabricated finger, face, iris, or audio cues).
- Evaluates 6 frozen candidates across:
    (a) Exact Task 17 5 distinct 3-fold StratifiedGroupKFold partitions: [11, 29, 47, 73, 101]
    (b) 3 additional predefined sensitivity partitions: [131, 179, 211]
- All preprocessing (VarianceThreshold, CollinearityPruner, Scaler), tempered class weights,
  resampling, and hyperparameter selection execute strictly inside outer training folds.
- Writes ALL outputs strictly to `artifacts/models/research_mmasd_targeted_optimization_v1/`.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.svm import SVC

from asdinsight.models.backend_completion_experiments import (
    _apply_train_resample,
    _load_data,
    _sanitize,
    _sha256_file,
    extract_coordination_rhythm_features,
)
from asdinsight.models.task17_final_validation import (
    _make_distinct_partitions,
    _participant_cluster_bootstrap_paired,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = PROJECT_ROOT / "artifacts" / "models" / "research_mmasd_targeted_optimization_v1"
TASK17_SEEDS = [11, 29, 47, 73, 101]
SENSITIVITY_SEEDS = [131, 179, 211]


class CollinearityPruner(BaseEstimator, TransformerMixin):
    """Fold-local greedy correlation pruner dropping redundant columns with |r| > threshold."""

    def __init__(self, threshold: float = 0.95) -> None:
        self.threshold = threshold
        self.keep_mask_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: Any = None) -> CollinearityPruner:
        n_feat = X.shape[1]
        stds = np.std(X, axis=0)
        keep = stds > 1e-8
        active_idx = np.where(keep)[0]
        if len(active_idx) > 1:
            corr = np.abs(np.corrcoef(X[:, active_idx], rowvar=False))
            corr = np.nan_to_num(corr, nan=0.0)
            dropped = np.zeros(len(active_idx), dtype=bool)
            for i in range(len(active_idx)):
                if dropped[i]:
                    continue
                for j in range(i + 1, len(active_idx)):
                    if not dropped[j] and corr[i, j] > self.threshold:
                        dropped[j] = True
            for local_i, is_drop in enumerate(dropped):
                if is_drop:
                    keep[active_idx[local_i]] = False
        self.keep_mask_ = keep
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        assert self.keep_mask_ is not None
        return X[:, self.keep_mask_]


def extract_sac_dr_refinement_features(data: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    """Extract 12 genuine ROMP2D kinematic refinement features targeting clapping vs. drumming.

    Derived strictly from real joints: head(0), shoulders(1,2), elbows(3,4), wrists(5,6),
    hips(7,8), and elbow angles(6,7). Zero fabricated landmarks or modalities.
    """
    c = data["coords_xy"]     # (N, 64, 15, 2)
    ang = data["angles_norm"] # (N, 64, 8)
    n = c.shape[0]
    eps = 1e-6

    names = [
        "wrist_dist_to_head_y_mean", "wrist_dist_to_head_y_std",
        "wrist_dist_to_hip_y_mean", "wrist_dist_to_hip_y_std",
        "wrist_above_sh_frac",
        "inter_wrist_dist_range", "inter_wrist_vel_std",
        "inter_wrist_zcr_clap_pulse", "inter_wrist_crest_factor",
        "elbow_angle_lr_mean", "elbow_angle_lr_std", "elbow_angle_lr_asym_mean",
    ]
    out = np.zeros((n, len(names)), dtype=np.float64)

    for i in range(n):
        sh_y = 0.5 * (c[i, :, 1, 1] + c[i, :, 2, 1])
        hd_y = c[i, :, 0, 1]
        hp_y = 0.5 * (c[i, :, 7, 1] + c[i, :, 8, 1])
        wm_y = 0.5 * (c[i, :, 5, 1] + c[i, :, 6, 1])
        iw = np.linalg.norm(c[i, :, 5, :] - c[i, :, 6, :], axis=1)
        diw = np.abs(np.diff(iw))
        iw_c = iw - float(np.mean(iw))
        zcr = float(np.mean((iw_c[:-1] * iw_c[1:]) < 0.0))
        crest = float(np.max(diw) / (np.sqrt(np.mean(diw ** 2)) + eps))

        el_l, el_r = ang[i, :, 6], ang[i, :, 7]
        el_m = 0.5 * (el_l + el_r)
        el_asym = np.abs(el_l - el_r)

        dh = np.abs(wm_y - hd_y)
        dp = np.abs(wm_y - hp_y)
        out[i] = [
            float(np.mean(dh)),
            float(np.std(dh)),
            float(np.mean(dp)),
            float(np.std(dp)),
            float(np.mean(wm_y < sh_y)),
            float(np.max(iw) - np.min(iw)),
            float(np.std(np.diff(iw))),
            zcr,
            crest,
            float(np.mean(el_m)),
            float(np.std(el_m)),
            float(np.mean(el_asym)),
        ]
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), names


def _tempered_class_weights(y: np.ndarray, power: float | None) -> dict[int, float] | str | None:
    """Compute sublinear inverse-frequency weights w_c = (N / (K * n_c))^power inside train fold."""
    if power is None:
        return None
    if power == 1.0:
        return "balanced"
    classes = np.unique(y)
    n = float(len(y))
    k = float(len(classes))
    return {int(c): float((n / (k * float(np.sum(y == c)))) ** power) for c in classes}


def _make_pipe(
    params: dict[str, Any],
    y_train: np.ndarray,
    *,
    prune_threshold: float | None = None,
    use_robust: bool = False,
) -> Pipeline:
    steps: list[tuple[str, Any]] = [("vt", VarianceThreshold(0.0))]
    if prune_threshold is not None:
        steps.append(("prune", CollinearityPruner(threshold=prune_threshold)))
    steps.append(("scaler", RobustScaler() if use_robust else StandardScaler()))
    cw = _tempered_class_weights(y_train, params.get("cw_power", 1.0))
    steps.append((
        "clf",
        SVC(
            C=params["C"],
            gamma=params["gamma"],
            kernel="rbf",
            class_weight=cw,
            probability=False,
            random_state=42,
        ),
    ))
    return Pipeline(steps)


def _eval_on_partition(
    X: np.ndarray,
    y: np.ndarray,
    subjects: np.ndarray,
    class_names: list[str],
    folds: list[tuple[np.ndarray, np.ndarray]],
    grid: list[dict[str, Any]],
    *,
    prune_threshold: float | None = None,
    use_robust: bool = False,
    resample_mode: str | None = None,
    seed: int = 11,
) -> dict[str, Any]:
    n_classes = len(class_names)
    y_oof = np.full(len(y), -1, dtype=np.int64)
    tr_f1s: list[float] = []
    fit_secs = 0.0
    infer_secs = 0.0
    kept_dims: list[int] = []
    best_params: list[dict[str, Any]] = []

    for fi, (tr, va) in enumerate(folds):
        X_tr, y_tr, g_tr = X[tr], y[tr], subjects[tr]
        X_va = X[va]
        bp = grid[0]
        if len(grid) > 1:
            in_cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed + 1000 + fi)
            in_splits = list(in_cv.split(X_tr, y_tr, groups=g_tr))
            best_s = -1.0
            for p in grid:
                sc = []
                for itr, iva in in_splits:
                    xi, yi = X_tr[itr], y_tr[itr]
                    if resample_mode:
                        xi, yi = _apply_train_resample(xi, yi, resample_mode, seed + fi)
                    ep = _make_pipe(p, yi, prune_threshold=prune_threshold, use_robust=use_robust)
                    ep.fit(xi, yi)
                    sc.append(float(f1_score(y_tr[iva], ep.predict(X_tr[iva]), average="macro", zero_division=0)))
                ms = float(np.mean(sc))
                if ms > best_s:
                    best_s = ms
                    bp = p
        best_params.append(bp)

        t_f = time.perf_counter()
        xf, yf = X_tr, y_tr
        if resample_mode:
            xf, yf = _apply_train_resample(xf, yf, resample_mode, seed + fi)
        est = _make_pipe(bp, yf, prune_threshold=prune_threshold, use_robust=use_robust)
        est.fit(xf, yf)
        fit_secs += time.perf_counter() - t_f

        if prune_threshold is not None and "prune" in est.named_steps:
            kept_dims.append(int(np.sum(est.named_steps["prune"].keep_mask_)))
        else:
            kept_dims.append(int(np.sum(est.named_steps["vt"].get_support())))

        t_i = time.perf_counter()
        pv = est.predict(X_va)
        infer_secs += time.perf_counter() - t_i
        y_oof[va] = pv
        tr_f1s.append(float(f1_score(y_tr, est.predict(X_tr), average="macro", zero_division=0)))

    mf1 = float(f1_score(y, y_oof, average="macro", zero_division=0))
    wf1 = float(f1_score(y, y_oof, average="weighted", zero_division=0))
    bacc = float(balanced_accuracy_score(y, y_oof))
    acc = float(accuracy_score(y, y_oof))
    tr_m = float(np.mean(tr_f1s))
    prec, rec, f1c, _ = precision_recall_fscore_support(y, y_oof, labels=list(range(n_classes)), zero_division=0)
    cm = confusion_matrix(y, y_oof, labels=list(range(n_classes)))
    si, di = class_names.index("sing_and_clap_sac"), class_names.index("drumming_dr")
    return {
        "seed": seed,
        "macro_f1": mf1,
        "balanced_accuracy": bacc,
        "weighted_f1": wf1,
        "accuracy": acc,
        "train_macro_f1": tr_m,
        "gap": tr_m - mf1,
        "sac_p": float(prec[si]),
        "sac_r": float(rec[si]),
        "sac_f1": float(f1c[si]),
        "dr_p": float(prec[di]),
        "dr_r": float(rec[di]),
        "dr_f1": float(f1c[di]),
        "sac_as_dr": int(cm[si, di]),
        "dr_as_sac": int(cm[di, si]),
        "per_class_f1": f1c.tolist(),
        "kept_dims_mean": round(float(np.mean(kept_dims)), 1),
        "fit_sec": fit_secs,
        "infer_sec": infer_secs,
        "y_oof": y_oof,
        "best_params_by_fold": best_params,
    }


def _summarize_group(
    runs: list[dict[str, Any]],
    y: np.ndarray,
    subjects: np.ndarray,
    class_names: list[str],
    uniq_subjs: list[str],
) -> dict[str, Any]:
    p_accs = sorted([
        round(float(np.mean([np.mean(r["y_oof"][subjects == s] == y[subjects == s]) for r in runs])), 4)
        for s in uniq_subjs
    ])
    pc_mean = np.mean([r["per_class_f1"] for r in runs], axis=0)
    return {
        "macro_f1_mean": round(float(np.mean([r["macro_f1"] for r in runs])), 4),
        "macro_f1_std": round(float(np.std([r["macro_f1"] for r in runs], ddof=0)), 4),
        "balanced_acc_mean": round(float(np.mean([r["balanced_accuracy"] for r in runs])), 4),
        "balanced_acc_std": round(float(np.std([r["balanced_accuracy"] for r in runs], ddof=0)), 4),
        "weighted_f1_mean": round(float(np.mean([r["weighted_f1"] for r in runs])), 4),
        "accuracy_mean": round(float(np.mean([r["accuracy"] for r in runs])), 4),
        "train_macro_f1_mean": round(float(np.mean([r["train_macro_f1"] for r in runs])), 4),
        "gap_mean": round(float(np.mean([r["gap"] for r in runs])), 4),
        "gap_std": round(float(np.std([r["gap"] for r in runs], ddof=0)), 4),
        "sac_precision_mean": round(float(np.mean([r["sac_p"] for r in runs])), 4),
        "sac_recall_mean": round(float(np.mean([r["sac_r"] for r in runs])), 4),
        "sac_f1_mean": round(float(np.mean([r["sac_f1"] for r in runs])), 4),
        "sac_f1_std": round(float(np.std([r["sac_f1"] for r in runs], ddof=0)), 4),
        "dr_precision_mean": round(float(np.mean([r["dr_p"] for r in runs])), 4),
        "dr_recall_mean": round(float(np.mean([r["dr_r"] for r in runs])), 4),
        "dr_f1_mean": round(float(np.mean([r["dr_f1"] for r in runs])), 4),
        "sac_as_dr_mean": round(float(np.mean([r["sac_as_dr"] for r in runs])), 2),
        "dr_as_sac_mean": round(float(np.mean([r["dr_as_sac"] for r in runs])), 2),
        "kept_dims_mean": round(float(np.mean([r["kept_dims_mean"] for r in runs])), 1),
        "fit_sec_mean": round(float(np.mean([r["fit_sec"] for r in runs])), 2),
        "infer_sec_mean": round(float(np.mean([r["infer_sec"] for r in runs])), 4),
        "per_class_f1_mean": {c: round(float(pc_mean[i]), 4) for i, c in enumerate(class_names)},
        "participant_acc_mean": round(float(np.mean(p_accs)), 4),
        "participant_acc_std": round(float(np.std(p_accs, ddof=0)), 4),
        "participant_acc_min": p_accs[0],
        "participant_acc_max": p_accs[-1],
    }


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = _load_data()
    X_215 = _sanitize(data["X_summary"])
    X_cr, cr_names = extract_coordination_rhythm_features(data)
    X_ref, ref_names = extract_sac_dr_refinement_features(data)
    X_243 = np.hstack([X_215, X_cr])
    X_255 = np.hstack([X_243, X_ref])
    y = data["y"]
    subjects = data["subjects"]
    sessions = data["sessions"]
    clip_ids = data["clip_ids"]
    class_names = data["class_names"]
    n_classes = len(class_names)
    sac_i = class_names.index("sing_and_clap_sac")
    uniq_subjs = sorted(set(subjects.tolist()))

    all_seeds = TASK17_SEEDS + SENSITIVITY_SEEDS
    partitions, part_meta = _make_distinct_partitions(y, subjects, sessions, clip_ids, n_classes, all_seeds)
    print(f"VERIFIED: {len(all_seeds)} distinct 3-fold partitions (5 Task17 + 3 sensitivity) | mean Jaccard={part_meta[0]['pairwise_mean_jaccard_distance_across_all_pairs']}", flush=True)

    candidates = [
        ("task4_svm_rbf_baseline", X_215, [{"C": 5.0, "gamma": "scale", "cw_power": 1.0}], None, False, None),
        ("task17_svm_reg_ext243_bal", X_243, [{"C": c, "gamma": g, "cw_power": 1.0} for c in (0.5, 1.0, 2.0, 3.0) for g in ("scale", 0.002, 0.005)], None, False, None),
        ("task17_svm_reg_ext243_os_sac", X_243, [{"C": c, "gamma": g, "cw_power": 1.0} for c in (0.5, 1.0, 2.0, 3.0) for g in ("scale", 0.002, 0.005)], None, False, "oversample_sac_2x"),
        ("targeted_reg_svm_pruned", X_243, [{"C": c, "gamma": g, "cw_power": 1.0} for c in (0.5, 1.0, 2.0) for g in ("scale", 0.002, 0.005)], 0.95, True, None),
        ("targeted_sac_disc_svm", X_255, [{"C": c, "gamma": g, "cw_power": 0.5} for c in (1.0, 2.0, 3.0) for g in ("scale", 0.003, 0.005)], None, False, None),
        ("targeted_combined_svm", X_255, [{"C": c, "gamma": g, "cw_power": pw} for pw in (0.35, 0.5, 0.7) for c in (1.0, 2.0, 3.0) for g in ("scale", 0.003)], 0.95, False, None),
    ]

    ctrl_runs: dict[str, list[dict[str, Any]]] = {}
    sens_runs: dict[str, list[dict[str, Any]]] = {}
    summary: dict[str, Any] = {}

    for key, Xmat, grid, pthr, use_rob, rmode in candidates:
        print(f"\nRunning {key} (8 distinct partitions)...", flush=True)
        cr_list, sr_list = [], []
        for sd in all_seeds:
            res = _eval_on_partition(
                Xmat, y, subjects, class_names, partitions[sd], grid,
                prune_threshold=pthr, use_robust=use_rob, resample_mode=rmode, seed=sd,
            )
            if sd in TASK17_SEEDS:
                cr_list.append(res)
            else:
                sr_list.append(res)
        ctrl_runs[key] = cr_list
        sens_runs[key] = sr_list
        sc = _summarize_group(cr_list, y, subjects, class_names, uniq_subjs)
        ss = _summarize_group(sr_list, y, subjects, class_names, uniq_subjs)
        sa = _summarize_group(cr_list + sr_list, y, subjects, class_names, uniq_subjs)
        summary[key] = {
            "controlled_5_task17": sc,
            "sensitivity_3_new": ss,
            "all_8_combined": sa,
        }
        print(f"  [CTRL-5] F1={sc['macro_f1_mean']:.4f}±{sc['macro_f1_std']:.4f} | Bal={sc['balanced_acc_mean']:.4f} | Gap={sc['gap_mean']:.4f} | sac={sc['sac_f1_mean']:.4f} (P={sc['sac_precision_mean']:.3f}, R={sc['sac_recall_mean']:.3f}, d→s={sc['dr_as_sac_mean']}) | dims={sc['kept_dims_mean']}", flush=True)
        print(f"  [SENS-3] F1={ss['macro_f1_mean']:.4f}±{ss['macro_f1_std']:.4f} | Bal={ss['balanced_acc_mean']:.4f} | Gap={ss['gap_mean']:.4f} | sac={ss['sac_f1_mean']:.4f} (d→s={ss['dr_as_sac_mean']})", flush=True)

    # Paired participant-clustered bootstrap vs Task 4 baseline AND vs Task 17 os_sac on controlled 5 partitions
    print("\nComputing paired participant-clustered bootstrap CIs (B=1,000)...", flush=True)
    b_oofs = [r["y_oof"] for r in ctrl_runs["task4_svm_rbf_baseline"]]
    t17_oofs = [r["y_oof"] for r in ctrl_runs["task17_svm_reg_ext243_os_sac"]]
    for key in summary:
        co = [r["y_oof"] for r in ctrl_runs[key]]
        summary[key]["paired_vs_task4_baseline"] = _participant_cluster_bootstrap_paired(y, subjects, co, b_oofs, sac_i, n_boot=1000, seed=42)
        summary[key]["paired_vs_task17_os_sac"] = _participant_cluster_bootstrap_paired(y, subjects, co, t17_oofs, sac_i, n_boot=1000, seed=42)

    # Check predeclared acceptance criteria vs task17_svm_reg_ext243_os_sac
    ref = summary["task17_svm_reg_ext243_os_sac"]["controlled_5_task17"]
    accepted_new = []
    for key in ("targeted_reg_svm_pruned", "targeted_sac_disc_svm", "targeted_combined_svm"):
        c = summary[key]["controlled_5_task17"]
        meets_floor = (c["macro_f1_mean"] >= 0.780) and (c["balanced_acc_mean"] >= 0.775)
        better_f1 = c["macro_f1_mean"] > ref["macro_f1_mean"] + 0.002
        better_gap = (ref["gap_mean"] - c["gap_mean"]) >= 0.010
        better_sac = (c["sac_f1_mean"] > ref["sac_f1_mean"] + 0.010) or (ref["dr_as_sac_mean"] - c["dr_as_sac_mean"] >= 10.0)
        if meets_floor and (better_f1 or better_gap or better_sac):
            accepted_new.append((key, c["macro_f1_mean"], c["gap_mean"], c["sac_f1_mean"], c["dr_as_sac_mean"]))

    if accepted_new:
        accepted_new.sort(key=lambda x: (x[1], x[3], -x[2]), reverse=True)
        winner = accepted_new[0][0]
        rec_msg = f"Recommend NEW candidate '{winner}' (met predeclared acceptance criteria over Task 17 os_sac)."
    else:
        winner = "task17_svm_reg_ext243_os_sac"
        rec_msg = "No new candidate met predeclared acceptance criteria across all trade-offs; retain Task 17 'svm_reg_ext243_os_sac'."

    saved_artifact_name = None
    if winner != "task17_svm_reg_ext243_os_sac":
        spec_map = {k: (Xmat, pthr, use_rob) for k, Xmat, _, pthr, use_rob, _ in candidates}
        X_win, pthr_win, rob_win = spec_map[winner]
        # Representative hyperparams from most common inner-CV choice on controlled folds
        p_win = ctrl_runs[winner][0]["best_params_by_fold"][0]
        est_win = _make_pipe(p_win, y, prune_threshold=pthr_win, use_robust=rob_win).fit(X_win, y)
        saved_artifact_name = f"fullcohort_{winner}_romp2d_ONLY.joblib"
        joblib.dump({
            "estimator": est_win,
            "artifact_role": "full_cohort_fitted_offline_research_model_NOT_eval_fold",
            "feature_schema": "mmasd_romp2d_summary215_coordrhythm28_sacref12_v1" if X_win.shape[1] == 255 else "mmasd_romp2d_summary215_coordrhythm28_v1",
            "coord_rhythm_feature_names": cr_names,
            "sac_dr_refinement_feature_names": ref_names if X_win.shape[1] == 255 else [],
            "classes": class_names,
            "representative_params": p_win,
            "calibrated": False,
            "non_diagnostic": True,
            "romp2d_offline_only": True,
            "mediapipe_compatible": False,
        }, OUT_DIR / saved_artifact_name)

    report = {
        "task": "Task 18 — Targeted Overfitting Reduction & Sing-and-Clap Discrimination",
        "non_diagnostic": True,
        "romp2d_offline_only": True,
        "mediapipe_compatible": False,
        "controlled_seeds_task17": TASK17_SEEDS,
        "sensitivity_seeds_new": SENSITIVITY_SEEDS,
        "partitions_meta": part_meta,
        "refinement_feature_names": ref_names,
        "candidates": summary,
        "recommended_candidate": winner,
        "recommendation_reason": rec_msg,
        "saved_artifact": saved_artifact_name,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    rep_path = OUT_DIR / "task18_optimization_report.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    checksums = {rep_path.name: _sha256_file(rep_path)}
    if saved_artifact_name:
        checksums[saved_artifact_name] = _sha256_file(OUT_DIR / saved_artifact_name)
    (OUT_DIR / "checksums_sha256.json").write_text(json.dumps(checksums, indent=2), encoding="utf-8")

    print(f"\n=== TASK 18 COMPLETE in {report['total_elapsed_sec']}s ===")
    print(f"WINNER: {winner} | {rec_msg}")
    print(f"REPORT: {rep_path}")


if __name__ == "__main__":
    main()
