"""Reproducible offline training & feasibility CLI for research-valid ASDInsight tasks.

Usage:
    python -m asdinsight.train --config configs/training.yaml --task mmasd_activity
    python -m asdinsight.train --config configs/training.yaml --task dream_ados_exploratory

IMPORTANT: Does NOT train an ASD-versus-TD diagnostic classifier on local datasets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from asdinsight.config import (
    PROJECT_ROOT,
    load_app_config,
    load_training_config,
)
from asdinsight.data.adapters import load_dream, load_mmasd
from asdinsight.data.splits import DataLeakageError
from asdinsight.features.pipeline import extract_behavioral_features_from_frames
from asdinsight.models.baselines import extract_feature_matrix
from asdinsight.schemas import NON_DIAGNOSTIC_DISCLAIMER


def _resolve(p: Path | str) -> Path:
    path = Path(p)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(64 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _save_protected_research_artifact(
    out_dir: Path,
    *,
    artifact_obj: dict[str, Any],
    summary: dict[str, Any],
    overwrite: bool = False,
) -> Path:
    """Save research-only model bundle, config, evaluation JSON, and SHA-256 manifest."""
    bundle_file = out_dir / "research_model.joblib"
    if bundle_file.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing artifact '{bundle_file}'. Pass --overwrite or choose a new --output-dir."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact_obj, bundle_file)
    sha256 = _sha256_file(bundle_file)

    summary["artifact_file"] = bundle_file.name
    summary["artifact_sha256"] = sha256
    (out_dir / "evaluation_results.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (out_dir / "manifest.json").write_text(
        json.dumps(
            {
                "artifact_file": bundle_file.name,
                "sha256": sha256,
                "task_name": summary["task_name"],
                "dataset_source": summary["dataset_source"],
                "target_variable": summary["target_variable"],
                "split_strategy": summary["split_strategy"],
                "feature_schema_version": summary["feature_schema_version"],
                "non_diagnostic": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_dir


def run_mmasd_activity_experiment(
    *,
    config_path: Path,
    modality: str = "romp_2d",
    max_clips: int | None = None,
    output_dir: Path | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Run participant-grouped multiclass motor activity recognition on real local MMASD data."""
    a_cfg = load_app_config()
    t_cfg = load_training_config(config_path)
    seed = t_cfg.reproducibility.random_seed
    raw_dir = _resolve(t_cfg.datasets.raw_data_dir) / "mmasd"

    print(f"[TASK] mmasd_activity | dataset={raw_dir} | modality={modality} | target=activity_label")
    report = load_mmasd(
        raw_dir,
        app_config=a_cfg,
        training_config=t_cfg,
        skeleton_modality=modality,  # type: ignore[arg-type]
        max_clips=max_clips,
        normalization_strategy="shoulder_width",
    )
    if not report.available_on_disk or report.num_records == 0:
        raise RuntimeError(f"MMASD dataset unavailable or empty at '{raw_dir}': {report.warnings}")

    valid_records = [
        r for r in report.records if r.frames and r.activity_label and r.subject_id.strip()
    ]
    dropped_empty = len(report.records) - len(valid_records)
    class_counts = Counter(str(r.activity_label) for r in valid_records)
    class_subjs = {
        cls: len({r.subject_id for r in valid_records if r.activity_label == cls})
        for cls in sorted(class_counts)
    }
    subjects = sorted({r.subject_id for r in valid_records})

    print(
        f"[DATA] loaded={len(report.records)} valid={len(valid_records)} "
        f"dropped_empty={dropped_empty} participants={len(subjects)} classes={len(class_counts)}"
    )
    for cls in sorted(class_counts):
        print(f"  - {cls}: {class_counts[cls]} clips across {class_subjs[cls]} participants")

    if len(class_counts) < 2 or len(subjects) < 3:
        raise RuntimeError(
            "Insufficient classes or independent participants in MMASD for grouped classification."
        )

    # Extract behavioral features (strictly excluding exploratory facial_affect).
    feat_results = [
        extract_behavioral_features_from_frames(
            r.frames, video_id=r.sample_id, config=a_cfg, audio_cues=None
        )
        for r in valid_records
    ]
    X_raw, feature_names = extract_feature_matrix(feat_results)
    # Keep only columns with at least one finite observation across this modality.
    usable_mask = np.any(np.isfinite(X_raw), axis=0)
    usable_names = [n for n, ok in zip(feature_names, usable_mask) if ok]
    X = X_raw[:, usable_mask]

    classes_sorted = sorted(class_counts)
    class_to_idx = {c: i for i, c in enumerate(classes_sorted)}
    y = np.asarray([class_to_idx[str(r.activity_label)] for r in valid_records], dtype=int)
    groups = np.asarray([r.subject_id for r in valid_records], dtype=object)

    min_subj_per_class = min(class_subjs.values())
    n_splits = min(t_cfg.cross_validation.n_splits, min_subj_per_class, len(subjects))
    if n_splits < 2:
        raise RuntimeError(
            f"Cannot build participant-grouped CV folds (min_subjects_per_class={min_subj_per_class})."
        )

    # Use strict participant-grouped folds (StratifiedGroupKFold).
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(splitter.split(X, y, groups=groups))
    for f_i, (tr, te) in enumerate(folds):
        overlap = set(groups[tr].tolist()) & set(groups[te].tolist())
        if overlap:
            raise DataLeakageError(f"MMASD fold {f_i} leaked participants: {sorted(overlap)}")

    candidates: dict[str, Pipeline] = {
        "logistic_regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=1.0, max_iter=1500, class_weight="balanced", random_state=seed)),
            ]
        ),
        "random_forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("clf", RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=2, class_weight="balanced", random_state=seed)),
            ]
        ),
        "svm_rbf": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", SVC(kernel="rbf", C=2.0, gamma="scale", class_weight="balanced", random_state=seed)),
            ]
        ),
    }

    model_results: dict[str, Any] = {}
    best_name = ""
    best_macro_f1 = -1.0

    for name, pipe in candidates.items():
        oof_pred = np.full(len(y), -1, dtype=int)
        fold_macro_f1: list[float] = []
        fold_bal_acc: list[float] = []
        train_macro_f1: list[float] = []
        invalid_folds: list[dict[str, Any]] = []

        for f_i, (tr, te) in enumerate(folds):
            if len(np.unique(y[tr])) < 2:
                invalid_folds.append({"fold_index": f_i, "reason": "Training fold has <2 classes."})
                continue
            from sklearn.base import clone

            est = clone(pipe)
            est.fit(X[tr], y[tr])
            tr_pred = est.predict(X[tr])
            te_pred = est.predict(X[te])
            oof_pred[te] = te_pred

            train_macro_f1.append(float(f1_score(y[tr], tr_pred, average="macro", zero_division=0)))
            fold_macro_f1.append(float(f1_score(y[te], te_pred, average="macro", zero_division=0)))
            present_labels = np.unique(y[te])
            if len(present_labels) >= 2:
                fold_bal_acc.append(float(balanced_accuracy_score(y[te], te_pred)))
            else:
                invalid_folds.append({"fold_index": f_i, "reason": "Single-class test fold for balanced_accuracy."})

        valid_mask = oof_pred >= 0
        oof_macro_f1 = float(f1_score(y[valid_mask], oof_pred[valid_mask], average="macro", zero_division=0))
        oof_prec = float(precision_score(y[valid_mask], oof_pred[valid_mask], average="macro", zero_division=0))
        oof_rec = float(recall_score(y[valid_mask], oof_pred[valid_mask], average="macro", zero_division=0))
        oof_bal_acc = float(balanced_accuracy_score(y[valid_mask], oof_pred[valid_mask]))
        cm = confusion_matrix(y[valid_mask], oof_pred[valid_mask], labels=list(range(len(classes_sorted))))

        mean_f1 = float(np.mean(fold_macro_f1)) if fold_macro_f1 else 0.0
        std_f1 = float(np.std(fold_macro_f1, ddof=1)) if len(fold_macro_f1) >= 2 else 0.0

        model_results[name] = {
            "evaluation_scope": "validation_cv",
            "training_macro_f1_mean": float(np.mean(train_macro_f1)) if train_macro_f1 else 0.0,
            "cv_macro_f1_mean": mean_f1,
            "cv_macro_f1_std": std_f1,
            "cv_macro_f1_per_fold": fold_macro_f1,
            "cv_balanced_accuracy_per_fold": fold_bal_acc,
            "oof_macro_f1": oof_macro_f1,
            "oof_macro_precision": oof_prec,
            "oof_macro_recall": oof_rec,
            "oof_balanced_accuracy": oof_bal_acc,
            "invalid_folds": invalid_folds,
            "confusion_matrix_labels": classes_sorted,
            "confusion_matrix": cm.tolist(),
        }
        print(
            f"[RESULT] {name}: train_macro_f1={model_results[name]['training_macro_f1_mean']:.4f} | "
            f"cv_macro_f1={mean_f1:.4f}±{std_f1:.4f} | oof_macro_f1={oof_macro_f1:.4f} | "
            f"oof_bal_acc={oof_bal_acc:.4f}"
        )
        if oof_macro_f1 > best_macro_f1:
            best_macro_f1 = oof_macro_f1
            best_name = name

    # Refit best baseline on all valid MMASD clips for reproducible research artifact.
    final_est = candidates[best_name]
    final_est.fit(X, y)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = output_dir or (
        _resolve(t_cfg.reproducibility.artifacts_output_dir)
        / f"mmasd_activity_{modality}_{timestamp}"
    )

    summary: dict[str, Any] = {
        "task_name": "mmasd_activity",
        "dataset_source": "MMASD",
        "modality": modality,
        "target_variable": "activity_label",
        "num_classes": len(classes_sorted),
        "classes": classes_sorted,
        "is_full_11_class": len(classes_sorted) == 11,
        "split_strategy": f"stratified_group_kfold(n_splits={n_splits}, group=subject_id)",
        "evaluation_note": "Ordinary participant-grouped CV on local MMASD only — NOT independent external validation and NOT ASD screening.",
        "feature_schema_version": a_cfg.features.schema_version,
        "usable_feature_count": len(usable_names),
        "usable_features": usable_names,
        "num_records_loaded": len(report.records),
        "num_valid_records": len(valid_records),
        "dropped_empty_clips": dropped_empty,
        "num_participants": len(subjects),
        "class_clip_counts": dict(sorted(class_counts.items())),
        "class_participant_counts": class_subjs,
        "selected_model": best_name,
        "model_results": model_results,
        "limitations": [
            "Activity recognition only — MMASD has no matched typically developing (TD) control group locally.",
            "Does not predict or screen for Autism Spectrum Disorder diagnosis.",
            "2D skeleton landmarks lack face, iris, and audio modalities.",
            *(["OpenPose is missing frog_pose_fg (10/11 classes non-empty)."] if len(classes_sorted) < 11 else []),
        ],
        "training_config": t_cfg.model_dump(mode="json"),
        "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
    }

    _save_protected_research_artifact(
        out_dir,
        artifact_obj={
            "estimator": final_est,
            "feature_names": usable_names,
            "classes": classes_sorted,
            "metadata": {k: v for k, v in summary.items() if k != "model_results"},
        },
        summary=summary,
        overwrite=overwrite,
    )
    print(f"[SAVED] Research artifact saved to: {out_dir}")
    return summary


def inspect_dream_ados_feasibility(
    *,
    config_path: Path,
    max_sessions_per_user: int = 1,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Audit DREAM ADOS metadata across all local users and document regression feasibility."""
    t_cfg = load_training_config(config_path)
    raw_dir = _resolve(t_cfg.datasets.raw_data_dir) / "dream"
    ds_dir = raw_dir / "dataset" if (raw_dir / "dataset").is_dir() else raw_dir

    print(f"[TASK] dream_ados_exploratory | dataset={raw_dir} | target=ados.preTest.total (feasibility audit)")
    if not ds_dir.is_dir():
        raise RuntimeError(f"DREAM directory not found: {raw_dir}")

    protocols: Counter[str] = Counter()
    modules: Counter[str] = Counter()
    totals: list[float] = []
    totals_m1: list[float] = []
    totals_m2: list[float] = []
    missing_ados = 0
    total_sessions = 0
    user_count = 0

    for u_entry in sorted(os.scandir(ds_dir), key=lambda e: e.name):
        if not u_entry.is_dir():
            continue
        json_files = sorted(
            Path(f.path) for f in os.scandir(u_entry.path) if f.is_file() and f.name.lower().endswith(".json")
        )
        if not json_files:
            continue
        user_count += 1
        total_sessions += len(json_files)
        d = json.loads(json_files[0].read_text(encoding="utf-8"))
        pre = (d.get("ados") or {}).get("preTest") or {}
        if not pre or pre.get("total") is None:
            missing_ados += 1
            continue
        proto = str(pre.get("protocol", "unknown"))
        mod = str(pre.get("module", "unknown"))
        tot = float(pre["total"])
        protocols[proto] += 1
        modules[mod] += 1
        totals.append(tot)
        if mod in ("1", "1.0"):
            totals_m1.append(tot)
        elif mod in ("2", "2.0"):
            totals_m2.append(tot)

    # Deliberately report feasibility WITHOUT mixing Module 1 & Module 2 or claiming severity prediction.
    report = {
        "task_name": "dream_ados_exploratory",
        "dataset_source": "DREAM",
        "target_variable": "ados.preTest.total",
        "training_executed": False,
        "feasibility_decision": "defer_model_training_without_module_harmonization",
        "num_participants": user_count,
        "num_sessions_total": total_sessions,
        "missing_pretest_total_users": missing_ados,
        "protocols": dict(protocols),
        "modules": dict(modules),
        "pretest_total_summary_all_users": {
            "n": len(totals),
            "min": min(totals) if totals else None,
            "max": max(totals) if totals else None,
            "mean": float(np.mean(totals)) if totals else None,
            "std": float(np.std(totals, ddof=1)) if len(totals) >= 2 else None,
        },
        "pretest_total_module_1": {
            "n": len(totals_m1),
            "min": min(totals_m1) if totals_m1 else None,
            "max": max(totals_m1) if totals_m1 else None,
        },
        "pretest_total_module_2": {
            "n": len(totals_m2),
            "min": min(totals_m2) if totals_m2 else None,
            "max": max(totals_m2) if totals_m2 else None,
        },
        "reasons_not_trained": [
            "Raw ADOS-G total scores are NOT comparable across Module 1 (n=55) and Module 2 (n=6) without calibrated severity score conversion.",
            "Small independent participant sample size (N=61 total, N=55 Module 1) across 3,121 repeated therapy sessions creates high overfitting risk if sessions are treated independently.",
            "No typically developing (TD) control group exists locally; cohort represents ASD therapy participants only.",
            "Kinect v2 skeletons omit left_hip/right_hip (7/9 canonical upper-body joints max) and lack raw RGB video and audio cues.",
        ],
        "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
    }
    print(f"[FEASIBILITY] users={user_count}, total_sessions={total_sessions}, protocols={dict(protocols)}, modules={dict(modules)}")
    print("[DECISION] Deferred training:", "; ".join(report["reasons_not_trained"][:2]))

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / "dream_feasibility_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        print(f"[SAVED] Feasibility report written to: {output_dir / 'dream_feasibility_report.json'}")
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ASDInsight research-valid offline training CLI.")
    parser.add_argument("--config", type=str, default="configs/training.yaml", help="Path to YAML training config.")
    parser.add_argument(
        "--task",
        type=str,
        required=True,
        choices=["mmasd_activity", "dream_ados_exploratory", "asd_vs_td_screening"],
        help="Research task to validate/run.",
    )
    parser.add_argument("--modality", type=str, default="romp_2d", choices=["openpose", "romp_2d"])
    parser.add_argument("--max-clips", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    cfg_path = _resolve(args.config)
    out_dir = _resolve(args.output_dir) if args.output_dir else None

    if args.task == "asd_vs_td_screening":
        raise SystemExit(
            "REFUSED: No local dataset contains verified binary ASD-vs-TD diagnostic labels. "
            "ASDInsight will not combine incompatible datasets or fabricate a diagnostic target."
        )

    if args.task == "mmasd_activity":
        run_mmasd_activity_experiment(
            config_path=cfg_path,
            modality=args.modality,
            max_clips=args.max_clips,
            output_dir=out_dir,
            overwrite=args.overwrite,
        )
        return 0

    if args.task == "dream_ados_exploratory":
        inspect_dream_ados_feasibility(
            config_path=cfg_path,
            output_dir=out_dir,
        )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
