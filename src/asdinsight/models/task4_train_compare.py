"""Task 4: Train and compare 6 11-class motor activity recognition models on Task 3 MMASD tensors.

MODELS (all evaluated on identical 1,693 clips, 32 participants, and outer participant-grouped folds):
1. LogisticRegression (engineered Task 3 summary features, scaled, balanced)
2. SVC RBF, probability=False (engineered Task 3 summary features, scaled, balanced)
3. RandomForestClassifier (engineered Task 3 summary features, balanced_subsample)
4. HistGradientBoostingClassifier (engineered Task 3 summary features, balanced)
5. NumpyGRUClassifier (genuine trainable GRU with exact BPTT on (64, 83) sequences)
6. NumpyTemporalCNNClassifier (genuine trainable 2-layer dilated Conv1D on (64, 83) sequences)

STRICT RESEARCH & GOVERNANCE BOUNDARIES:
- Offline, exploratory, NON-DIAGNOSTIC research ONLY on reused MMASD ROMP2D data.
- Does NOT overwrite v1, v2, v3, or Task 3 dataset artifacts.
- Does NOT integrate into v0.4.0 or alter diagnostic model status.
- Fits ALL learned preprocessing, tuning, augmentation, and early stopping strictly inside outer training folds.
"""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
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

from asdinsight.data.temporal_mmasd import (
    DEFAULT_OUTPUT_DIR as TASK3_DATASET_DIR,
    apply_channel_scaler,
    fit_channel_scaler,
)
from asdinsight.features.pose_activity_v2_experiment import (
    MMASD_11_CLASSES,
    collect_package_versions,
    sha256_file,
    verify_v1_artifact_integrity,
)
from asdinsight.models.temporal_models import (
    NumpyGRUClassifier,
    NumpyTemporalCNNClassifier,
)

TASK4_OUT_DIR = Path("artifacts/models/research_mmasd_temporal_task4_v1")
RANDOM_SEED = 42
N_OUTER_FOLDS = 3


def _participant_accuracy(y_true: list[str], y_pred: list[str], subjects: list[str]) -> dict[str, Any]:
    by_s: dict[str, list[bool]] = defaultdict(list)
    for t, p, s in zip(y_true, y_pred, subjects):
        by_s[s].append(t == p)
    vals = [sum(v) / len(v) for _, v in sorted(by_s.items())]
    return {
        "n_participants": len(vals),
        "mean": round(float(np.mean(vals)), 4),
        "std": round(float(np.std(vals)), 4),
        "median": round(float(np.median(vals)), 4),
        "min": round(float(np.min(vals)), 4),
        "max": round(float(np.max(vals)), 4),
        "per_participant": {s: round(sum(v) / len(v), 4) for s, v in sorted(by_s.items())},
    }


def _verify_outer_splits(
    folds: list[tuple[np.ndarray, np.ndarray]],
    clip_ids: np.ndarray,
    subjects: np.ndarray,
    sessions: np.ndarray,
    labels: np.ndarray,
    num_classes: int,
) -> list[dict[str, Any]]:
    meta = []
    seen_val: list[int] = []
    for fi, (tr, va) in enumerate(folds):
        tr_s, va_s = set(subjects[tr].tolist()), set(subjects[va].tolist())
        assert not (tr_s & va_s), f"Participant leakage in outer fold {fi}"
        tr_ss = set(zip(subjects[tr].tolist(), sessions[tr].tolist()))
        va_ss = set(zip(subjects[va].tolist(), sessions[va].tolist()))
        assert not (tr_ss & va_ss), f"Session leakage in outer fold {fi}"
        assert len(set(labels[tr].tolist())) == num_classes, f"Missing train class in fold {fi}"
        assert len(set(labels[va].tolist())) == num_classes, f"Missing val class in fold {fi}"
        seen_val.extend(va.tolist())
        meta.append(
            {
                "fold_index": fi,
                "train_clips": int(len(tr)),
                "val_clips": int(len(va)),
                "train_participants": sorted(tr_s),
                "val_participants": sorted(va_s),
                "train_clip_ids": sorted(clip_ids[tr].tolist()),
                "val_clip_ids": sorted(clip_ids[va].tolist()),
            }
        )
    assert len(seen_val) == len(set(seen_val)) == len(clip_ids)
    return meta


def _summarize_model_results(
    *,
    model_name: str,
    model_family: str,
    input_schema: str,
    classes: list[str],
    clip_ids: np.ndarray,
    subjects: np.ndarray,
    oof_folds: np.ndarray,
    y_true_idx: np.ndarray,
    y_pred_idx: np.ndarray,
    train_macros: list[float],
    fold_metrics: list[dict[str, Any]],
    model_dir: Path,
    extra_meta: dict[str, Any],
) -> dict[str, Any]:
    yt = [classes[int(i)] for i in y_true_idx]
    yp = [classes[int(i)] for i in y_pred_idx]
    subjs = [str(s) for s in subjects]
    macro_f1 = float(f1_score(yt, yp, labels=classes, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(yt, yp, labels=classes, average="weighted", zero_division=0))
    bal_acc = float(balanced_accuracy_score(yt, yp))
    acc = float(accuracy_score(yt, yp))
    tr_mean = float(np.mean(train_macros))
    gap = tr_mean - macro_f1
    p_a, r_a, f_a, s_a = precision_recall_fscore_support(yt, yp, labels=classes, zero_division=0)
    per_class = {
        c: {
            "precision": round(float(p_a[i]), 4),
            "recall": round(float(r_a[i]), 4),
            "f1": round(float(f_a[i]), 4),
            "support": int(s_a[i]),
        }
        for i, c in enumerate(classes)
    }
    cm = confusion_matrix(yt, yp, labels=classes)
    isa, idr = classes.index("sing_and_clap_sac"), classes.index("drumming_dr")
    sac_dr = {
        "sac_f1": per_class["sing_and_clap_sac"]["f1"],
        "sac_recall": per_class["sing_and_clap_sac"]["recall"],
        "dr_f1": per_class["drumming_dr"]["f1"],
        "sac_predicted_as_dr": int(cm[isa, idr]),
        "dr_predicted_as_sac": int(cm[idr, isa]),
        "sac_support": int(s_a[isa]),
        "dr_support": int(s_a[idr]),
    }
    fm_vals = [fm["val_macro_f1"] for fm in fold_metrics]
    part_acc = _participant_accuracy(yt, yp, subjs)

    report = {
        "model_name": model_name,
        "model_family": model_family,
        "input_schema": input_schema,
        "non_diagnostic": True,
        "exploratory_reused_dataset": True,
        "external_generalization_claimed": False,
        "clinical_validity_claimed": False,
        "application_integrated": False,
        "probabilities_calibrated": False,
        "n_clips": int(len(yt)),
        "n_participants": int(len(set(subjs))),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "accuracy": round(acc, 4),
        "train_macro_f1_mean": round(tr_mean, 4),
        "train_to_oof_macro_f1_gap": round(gap, 4),
        "fold_macro_f1_mean": round(float(np.mean(fm_vals)), 4),
        "fold_macro_f1_std": round(float(np.std(fm_vals)), 4),
        "fold_metrics": fold_metrics,
        "per_class_metrics": per_class,
        "confusion_matrix": cm.tolist(),
        "classes": classes,
        "sac_vs_dr_analysis": sac_dr,
        "participant_accuracy": part_acc,
        "reproducibility": extra_meta,
    }
    (model_dir / "evaluation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (model_dir / "oof_predictions.json").write_text(
        json.dumps(
            {
                "model_name": model_name,
                "classes": classes,
                "clip_ids": [str(c) for c in clip_ids],
                "subject_ids": subjs,
                "fold_ids": [int(x) for x in oof_folds],
                "y_true": yt,
                "y_pred": yp,
            }
        ),
        encoding="utf-8",
    )
    return report


def run_task4(out_dir: Path = TASK4_OUT_DIR) -> dict[str, Any]:
    t0 = time.time()
    v1_ok, v1_sha = verify_v1_artifact_integrity()
    if not v1_ok:
        raise RuntimeError(f"ABORT: Protected v1 SHA-256 mismatch: {v1_sha}")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(f"ABORT: Refusing to overwrite non-empty {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    p_seq = TASK3_DATASET_DIR / "dataset_resampled_T64.npz"
    p_cls = TASK3_DATASET_DIR / "dataset_classical_summary.npz"
    with np.load(p_seq, allow_pickle=False) as d_seq:
        X_seq = np.asarray(d_seq["features_seq"], dtype=np.float32)  # (1693, 64, 83)
        clip_ids = np.asarray(d_seq["clip_ids"])
        subjects = np.asarray(d_seq["subject_ids"])
        sessions = np.asarray(d_seq["session_ids"])
        y_idx = np.asarray(d_seq["label_indices"], dtype=np.int64)
        classes = [str(c) for c in d_seq["class_names"]]
    with np.load(p_cls, allow_pickle=False) as d_cls:
        X_sum = np.asarray(d_cls["X_summary"], dtype=np.float32)  # (1693, 215)
        assert np.array_equal(clip_ids, d_cls["clip_ids"]), "Clip ID mismatch between T64 and classical summary!"
        assert np.array_equal(y_idx, d_cls["label_indices"]), "Label mismatch!"

    assert classes == list(MMASD_11_CLASSES)
    num_classes = len(classes)

    outer_cv = StratifiedGroupKFold(n_splits=N_OUTER_FOLDS)
    outer_folds = list(outer_cv.split(np.zeros(len(y_idx)), y_idx, subjects))
    split_meta = _verify_outer_splits(outer_folds, clip_ids, subjects, sessions, y_idx, num_classes)
    (out_dir / "cv_splits.json").write_text(json.dumps(split_meta, indent=2), encoding="utf-8")
    (out_dir / "class_mapping.json").write_text(
        json.dumps({"index_to_class": {i: c for i, c in enumerate(classes)}, "class_to_index": {c: i for i, c in enumerate(classes)}}, indent=2),
        encoding="utf-8",
    )

    repro_base = {
        "random_seed": RANDOM_SEED,
        "n_outer_folds": N_OUTER_FOLDS,
        "package_versions": collect_package_versions(),
        "dataset_dir": str(TASK3_DATASET_DIR).replace("\\", "/"),
        "dataset_T64_sha256": sha256_file(p_seq),
        "dataset_classical_sha256": sha256_file(p_cls),
    }
    summaries: list[dict[str, Any]] = []

    # ---- 1–4: Classical baselines on Task 3 engineered summary features (215 dims) ----
    classical_specs: list[tuple[str, bool, Any, dict[str, Any]]] = [
        (
            "logistic_regression",
            True,
            LogisticRegression(class_weight="balanced", max_iter=2000, random_state=RANDOM_SEED),
            {"clf__C": [0.05, 0.1, 1.0, 10.0]},
        ),
        (
            "svm_rbf",
            True,
            SVC(kernel="rbf", class_weight="balanced", probability=False, random_state=RANDOM_SEED),
            {"clf__C": [0.5, 1.0, 5.0], "clf__gamma": ["scale", "auto"]},
        ),
        (
            "random_forest",
            False,
            RandomForestClassifier(class_weight="balanced_subsample", n_estimators=200, random_state=RANDOM_SEED, n_jobs=1),
            {"clf__max_depth": [10, 16, None], "clf__min_samples_leaf": [1, 3]},
        ),
        (
            "hist_gradient_boosting",
            False,
            HistGradientBoostingClassifier(class_weight="balanced", max_iter=150, random_state=RANDOM_SEED),
            {"clf__max_depth": [3, 5], "clf__learning_rate": [0.05, 0.1], "clf__min_samples_leaf": [15]},
        ),
    ]

    for mname, needs_scale, est, grid in classical_specs:
        mt0 = time.time()
        mdir = out_dir / mname
        mdir.mkdir(parents=True, exist_ok=True)
        oof_pred = np.full(len(y_idx), -1, dtype=np.int64)
        oof_fold = np.full(len(y_idx), -1, dtype=np.int64)
        train_macros: list[float] = []
        fold_metrics: list[dict[str, Any]] = []
        best_params_list: list[dict[str, Any]] = []

        for fi, (tr, va) in enumerate(outer_folds):
            X_tr, y_tr, g_tr = X_sum[tr], y_idx[tr], subjects[tr]
            X_va, y_va = X_sum[va], y_idx[va]
            steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
            if needs_scale:
                steps.append(("scaler", StandardScaler()))
            steps.append(("clf", est))
            pipe = Pipeline(steps)

            inner_cv = StratifiedGroupKFold(n_splits=3)
            inner_splits = list(inner_cv.split(np.zeros(len(y_tr)), y_tr, g_tr))
            for itr, iva in inner_splits:
                assert not (set(g_tr[itr]) & set(g_tr[iva]))

            gs = GridSearchCV(pipe, param_grid=grid, scoring="f1_macro", cv=inner_splits, refit=True, n_jobs=1)
            gs.fit(X_tr, y_tr, groups=g_tr)
            best = gs.best_estimator_
            bp = dict(gs.best_params_)
            best_params_list.append(bp)

            tr_p = best.predict(X_tr)
            va_p = best.predict(X_va)
            tr_f1 = float(f1_score(y_tr, tr_p, labels=list(range(num_classes)), average="macro", zero_division=0))
            va_f1 = float(f1_score(y_va, va_p, labels=list(range(num_classes)), average="macro", zero_division=0))
            train_macros.append(tr_f1)
            oof_pred[va] = va_p
            oof_fold[va] = fi
            fold_metrics.append(
                {
                    "fold_index": fi,
                    "train_clips": int(len(tr)),
                    "val_clips": int(len(va)),
                    "train_macro_f1": round(tr_f1, 4),
                    "val_macro_f1": round(va_f1, 4),
                    "val_balanced_accuracy": round(float(balanced_accuracy_score(y_va, va_p)), 4),
                    "val_accuracy": round(float(accuracy_score(y_va, va_p)), 4),
                    "best_params": bp,
                }
            )
            joblib.dump(best, mdir / f"fold{fi}_model.joblib")

        rep = _summarize_model_results(
            model_name=mname,
            model_family="classical_sklearn",
            input_schema="dataset_classical_summary_215d",
            classes=classes,
            clip_ids=clip_ids,
            subjects=subjects,
            oof_folds=oof_fold,
            y_true_idx=y_idx,
            y_pred_idx=oof_pred,
            train_macros=train_macros,
            fold_metrics=fold_metrics,
            model_dir=mdir,
            extra_meta={**repro_base, "best_params_by_fold": best_params_list, "elapsed_sec": round(time.time() - mt0, 2)},
        )
        summaries.append(rep)
        print(f"[Task 4] {mname:24s} | F1={rep['macro_f1']:.4f} Bal={rep['balanced_accuracy']:.4f} gap={rep['train_to_oof_macro_f1_gap']:.4f} ({time.time()-mt0:.1f}s)", flush=True)

    # ---- 5 & 6: Genuine trainable neural sequence models (GRU & Temporal CNN) on (64, 83) ----
    neural_specs: list[tuple[str, Any, dict[str, Any]]] = [
        (
            "gru_sequence",
            NumpyGRUClassifier,
            {
                "input_dim": int(X_seq.shape[2]),
                "num_classes": num_classes,
                "hidden_dim": 32,
                "dropout": 0.25,
                "lr": 3e-3,
                "weight_decay": 1e-2,
                "batch_size": 32,
                "max_epochs": 60,
                "patience": 12,
                "augment": True,
            },
        ),
        (
            "temporal_cnn",
            NumpyTemporalCNNClassifier,
            {
                "input_dim": int(X_seq.shape[2]),
                "num_classes": num_classes,
                "channels": 32,
                "kernel_size": 5,
                "dropout": 0.25,
                "lr": 3e-3,
                "weight_decay": 1e-2,
                "batch_size": 32,
                "max_epochs": 60,
                "patience": 12,
                "augment": True,
            },
        ),
    ]

    for mname, cls_ctor, hp in neural_specs:
        mt0 = time.time()
        mdir = out_dir / mname
        mdir.mkdir(parents=True, exist_ok=True)
        oof_pred = np.full(len(y_idx), -1, dtype=np.int64)
        oof_fold = np.full(len(y_idx), -1, dtype=np.int64)
        train_macros = []
        fold_metrics = []
        param_count = 0

        for fi, (tr, va) in enumerate(outer_folds):
            # Inner participant-grouped early-stopping split STRICTLY inside outer train!
            inner_sgkf = StratifiedGroupKFold(n_splits=4)
            itr_rel, iva_rel = next(inner_sgkf.split(np.zeros(len(tr)), y_idx[tr], subjects[tr]))
            itr = tr[itr_rel]
            iva = tr[iva_rel]
            assert not (set(subjects[itr]) & set(subjects[iva]))
            assert not (set(subjects[tr]) & set(subjects[va]))

            # Fit channel scaler STRICTLY on inner training participants only!
            mu, sd = fit_channel_scaler(X_seq, itr)
            X_itr = apply_channel_scaler(X_seq[itr], mu, sd)
            X_iva = apply_channel_scaler(X_seq[iva], mu, sd)
            X_va = apply_channel_scaler(X_seq[va], mu, sd)

            model = cls_ctor(**hp, seed=RANDOM_SEED + fi * 101)
            param_count = model.parameter_count()
            model.fit(X_itr, y_idx[itr], X_iva, y_idx[iva])
            model.save(mdir / f"fold{fi}_weights.npz")
            np.savez_compressed(mdir / f"fold{fi}_scaler.npz", mean=mu, std=sd)

            assert model.history_ is not None
            (mdir / f"fold{fi}_training_log.json").write_text(
                json.dumps(model.history_.to_dict(), indent=2), encoding="utf-8"
            )

            tr_p = model.predict(X_itr)
            va_p = model.predict(X_va)
            tr_f1 = float(f1_score(y_idx[itr], tr_p, labels=list(range(num_classes)), average="macro", zero_division=0))
            va_f1 = float(f1_score(y_idx[va], va_p, labels=list(range(num_classes)), average="macro", zero_division=0))
            train_macros.append(tr_f1)
            oof_pred[va] = va_p
            oof_fold[va] = fi
            fold_metrics.append(
                {
                    "fold_index": fi,
                    "inner_train_clips": int(len(itr)),
                    "inner_earlystop_val_clips": int(len(iva)),
                    "val_clips": int(len(va)),
                    "best_epoch": model.history_.best_epoch,
                    "epochs_run": model.history_.epochs_run,
                    "inner_val_best_macro_f1": round(model.history_.best_val_macro_f1, 4),
                    "train_macro_f1": round(tr_f1, 4),
                    "val_macro_f1": round(va_f1, 4),
                    "val_balanced_accuracy": round(float(balanced_accuracy_score(y_idx[va], va_p)), 4),
                    "val_accuracy": round(float(accuracy_score(y_idx[va], va_p)), 4),
                }
            )

        rep = _summarize_model_results(
            model_name=mname,
            model_family="numpy_neural_sequence_exact_backprop",
            input_schema="dataset_resampled_T64_features_seq_64x83",
            classes=classes,
            clip_ids=clip_ids,
            subjects=subjects,
            oof_folds=oof_fold,
            y_true_idx=y_idx,
            y_pred_idx=oof_pred,
            train_macros=train_macros,
            fold_metrics=fold_metrics,
            model_dir=mdir,
            extra_meta={
                **repro_base,
                "hyperparameters": hp,
                "parameter_count": param_count,
                "early_stopping_protocol": "inner_participant_grouped_4fold_split_0_never_touches_outer_val",
                "augmentation_policy": "training_batches_only_gaussian_scale_shift",
                "elapsed_sec": round(time.time() - mt0, 2),
            },
        )
        summaries.append(rep)
        print(f"[Task 4] {mname:24s} | F1={rep['macro_f1']:.4f} Bal={rep['balanced_accuracy']:.4f} gap={rep['train_to_oof_macro_f1_gap']:.4f} params={param_count} ({time.time()-mt0:.1f}s)", flush=True)

    comparison = [
        {
            "model_name": r["model_name"],
            "model_family": r["model_family"],
            "macro_f1": r["macro_f1"],
            "balanced_accuracy": r["balanced_accuracy"],
            "weighted_f1": r["weighted_f1"],
            "accuracy": r["accuracy"],
            "train_macro_f1_mean": r["train_macro_f1_mean"],
            "gap": r["train_to_oof_macro_f1_gap"],
            "fold_std": r["fold_macro_f1_std"],
            "part_acc_mean": r["participant_accuracy"]["mean"],
            "sac_f1": r["sac_vs_dr_analysis"]["sac_f1"],
            "sac_as_dr": r["sac_vs_dr_analysis"]["sac_predicted_as_dr"],
            "dr_as_sac": r["sac_vs_dr_analysis"]["dr_predicted_as_sac"],
        }
        for r in summaries
    ]
    v1_ok_end, v1_sha_end = verify_v1_artifact_integrity()
    top_summary = {
        "task": "Task 4 — Temporal Motor Activity Recognition Model Comparison",
        "non_diagnostic": True,
        "exploratory_reused_dataset": True,
        "external_generalization_claimed": False,
        "clinical_validity_claimed": False,
        "application_integrated": False,
        "elapsed_sec": round(time.time() - t0, 2),
        "n_clips": int(len(y_idx)),
        "n_participants": int(len(set(subjects.tolist()))),
        "comparison_table": comparison,
        "v1_artifact_intact": v1_ok_end,
        "v1_artifact_sha256": v1_sha_end,
    }
    (out_dir / "task4_comparison_summary.json").write_text(json.dumps(top_summary, indent=2), encoding="utf-8")

    cs = {
        str(p.relative_to(out_dir)).replace("\\", "/"): sha256_file(p)
        for p in sorted(out_dir.rglob("*"))
        if p.is_file() and p.name != "checksums_sha256.json"
    }
    (out_dir / "checksums_sha256.json").write_text(json.dumps(cs, indent=2), encoding="utf-8")
    print(f"[Task 4] DONE in {time.time()-t0:.1f}s | v1 intact={v1_ok_end} | files hashed={len(cs)}", flush=True)
    return top_summary


if __name__ == "__main__":
    run_task4()
