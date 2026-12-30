"""Isolated Stage 5.2 controlled MMASD research training and evaluation runner.

STRICT PROTECTION NOTICE:
- Offline, exploratory, NON-DIAGNOSTIC 11-class motor activity recognition ONLY.
- Never modifies v1 (`research_model.joblib`), v0.4.0 app, API, frontend, database, or Stage 5.1.1 prep manifests.
- Keeps frozen provisional pose_activity_v2.0.0 feature parameters untouched.
- Never silently assumes FPS; consumes exact Stage 5.1.1 persisted manifests & CV splits.
- Keeps `SVC(probability=False)` and marks all other model probabilities as UNCALIBRATED estimates.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.metrics import f1_score, recall_score
from sklearn.svm import SVC

from asdinsight.data.adapters import _select_tracked_candidate
from asdinsight.features.pose_activity_v2 import (
    POSE_ACTIVITY_V2_FEATURE_NAMES,
    POSE_ACTIVITY_V2_SCHEMA_VERSION,
    PreprocessingSpecV2,
    extract_pose_activity_v2_features,
)
from asdinsight.features.pose_activity_v2_experiment import (
    DEFAULT_RANDOM_SEED,
    FPS_SCENARIOS,
    MMASD_11_CLASSES,
    MMASD_ZIP_PATH,
    V1_EXPECTED_SHA256,
    V2_ARTIFACT_ROOT,
    V2_PREP_DIR,
    BaselineModelSpec,
    CvSplitPlan,
    FpsScenarioName,
    ScenarioManifest,
    build_baseline_model_specs,
    build_frames_with_explicit_fps,
    build_unfitted_model_pipeline,
    collect_package_versions,
    compute_oof_evaluation_report,
    fit_outer_fold_grouped,
    get_frozen_provisional_params,
    sha256_file,
    validate_inner_grouped_splits,
    verify_v1_artifact_integrity,
)
from asdinsight.landmarks.skeleton import harmonize_upper_body

STAGE52_OUT_DIR = V2_ARTIFACT_ROOT / "stage52_runs"


def _align_matrix_to_classes(
    matrix: np.ndarray,
    model_classes: list[str],
    target_classes: list[str],
) -> np.ndarray:
    """Reorder columns of probability/decision matrix to exact `target_classes` order."""
    if model_classes == target_classes:
        return matrix
    idx_map = {c: i for i, c in enumerate(model_classes)}
    missing = [c for c in target_classes if c not in idx_map]
    if missing:
        raise ValueError(f"Model missing expected classes: {missing}.")
    return matrix[:, [idx_map[c] for c in target_classes]]


def _extract_features_for_all_scenarios(
    manifests: dict[FpsScenarioName, ScenarioManifest],
    zip_path: Path = MMASD_ZIP_PATH,
) -> dict[FpsScenarioName, dict[str, dict[str, Any]]]:
    """Extract frozen v2 features for 25.0 and 30.0 FPS once per clip and verify against manifests."""
    # Map (scenario, clip_id) -> expected (source_fps_hz, status, complete_19)
    exp_map: dict[FpsScenarioName, dict[str, Any]] = {
        sc: {r.clip_id: r for r in m.cohort_records}
        for sc, m in manifests.items()
    }

    zip_clips: dict[tuple[str, str], list[str]] = defaultdict(list)
    with zipfile.ZipFile(zip_path, "r") as z:
        for zn in z.namelist():
            if not zn.endswith(".npz"):
                continue
            ps = zn.split("/")
            if len(ps) < 3:
                continue
            zip_clips[(ps[-3], ps[-2])].append(zn)

        extracted: dict[FpsScenarioName, dict[str, dict[str, Any]]] = {sc: {} for sc in FPS_SCENARIOS}
        for cls, cname in sorted(zip_clips.keys()):
            names = sorted(zip_clips[(cls, cname)])
            fnums: list[int] = []
            ubs: list[Any] = []
            prev_c: tuple[float, float] | None = None
            for zn in names:
                fnum = int(Path(zn).stem)
                with np.load(io.BytesIO(z.read(zn)), allow_pickle=True) as d:
                    coords = np.asarray(d["coordinates"], dtype=np.float64)
                if coords.ndim == 2:
                    coords = coords[None, ...]
                cands = []
                for pi in range(coords.shape[0]):
                    pts = []
                    for ji in range(coords.shape[1]):
                        x, y = float(coords[pi, ji, 0]), float(coords[pi, ji, 1])
                        ok = math.isfinite(x) and math.isfinite(y) and not (x == 0.0 and y == 0.0)
                        from asdinsight.schemas import LandmarkPoint
                        pts.append(
                            LandmarkPoint(
                                x=x if math.isfinite(x) else 0.0,
                                y=y if math.isfinite(y) else 0.0,
                                z=0.0,
                                visibility=1.0 if ok else 0.0,
                            )
                        )
                    cands.append(pts)
                chosen, prev_c = _select_tracked_candidate(cands, prev_c)
                ubs.append(harmonize_upper_body(chosen, source_format="romp_smpl24") if chosen else None)
                fnums.append(fnum)

            res_by_fps: dict[float, Any] = {}
            for fps in (25.0, 30.0):
                frames = build_frames_with_explicit_fps(fnums, ubs, fps)
                res_by_fps[fps] = extract_pose_activity_v2_features(
                    frames, PreprocessingSpecV2(source_fps_hz=fps)
                )

            for sc in FPS_SCENARIOS:
                rec = exp_map[sc][cname]
                res = res_by_fps[float(rec.source_fps_hz)]
                if res.status != rec.status:
                    raise RuntimeError(
                        f"Manifest drift in {sc}/{cname}: got status={res.status}, expected={rec.status}."
                    )
                if res.status == "ok":
                    fd = res.features.to_ordered_dict()
                    is_comp = all(v is not None for v in fd.values())
                    if is_comp != rec.complete_19:
                        raise RuntimeError(
                            f"Manifest drift in {sc}/{cname}: complete_19={is_comp} vs {rec.complete_19}."
                        )
                    if is_comp:
                        extracted[sc][cname] = {
                            "clip_id": cname,
                            "subject_id": rec.subject_id,
                            "session_id": rec.session_id,
                            "activity_label": rec.activity_label,
                            "source_fps_hz": float(rec.source_fps_hz),
                            "fps_source": rec.fps_source,
                            "features": [float(fd[k]) for k in POSE_ACTIVITY_V2_FEATURE_NAMES],
                        }

    for sc in FPS_SCENARIOS:
        exp_ids = set(manifests[sc].cv_primary_3fold.clip_to_fold.keys())
        got_ids = set(extracted[sc].keys())
        if got_ids != exp_ids:
            raise RuntimeError(
                f"Extracted cohort mismatch for {sc}: got={len(got_ids)}, expected={len(exp_ids)}."
            )
    return extracted


def _verify_fold_against_manifest(
    fold: Any,
    feat_map: dict[str, dict[str, Any]],
    expected_classes: list[str],
) -> None:
    tr_ids = list(fold.train_clip_ids)
    va_ids = list(fold.val_clip_ids)
    if set(tr_ids) & set(va_ids):
        raise RuntimeError(f"Clip leakage in fold {fold.fold_index}.")
    tr_subjs = {feat_map[c]["subject_id"] for c in tr_ids}
    va_subjs = {feat_map[c]["subject_id"] for c in va_ids}
    if tr_subjs != set(fold.train_participant_ids) or va_subjs != set(fold.val_participant_ids):
        raise RuntimeError(f"Participant mismatch vs manifest in fold {fold.fold_index}.")
    if tr_subjs & va_subjs:
        raise RuntimeError(f"Participant leakage in fold {fold.fold_index}.")
    tr_sess = {(feat_map[c]["subject_id"], feat_map[c]["session_id"]) for c in tr_ids}
    va_sess = {(feat_map[c]["subject_id"], feat_map[c]["session_id"]) for c in va_ids}
    if tr_sess & va_sess:
        raise RuntimeError(f"Session leakage in fold {fold.fold_index}.")
    tr_cls = {feat_map[c]["activity_label"] for c in tr_ids}
    va_cls = {feat_map[c]["activity_label"] for c in va_ids}
    if tr_cls != set(expected_classes) or va_cls != set(expected_classes):
        raise RuntimeError(f"Missing class in fold {fold.fold_index}.")


def _pick_consensus_params(spec: BaselineModelSpec, best_params_list: list[dict[str, Any]]) -> dict[str, Any]:
    if not spec.param_grid or not best_params_list:
        return dict(spec.fixed_params)
    serialized = Counter(json.dumps(p, sort_keys=True) for p in best_params_list)
    # Deterministic tie-break: highest count, then lexicographically smallest JSON
    winner = sorted(serialized.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
    chosen = json.loads(winner)
    return chosen


def run_stage52_experiments(out_root: Path = STAGE52_OUT_DIR) -> dict[str, Any]:
    t0 = time.time()
    v1_ok, v1_sha = verify_v1_artifact_integrity()
    if not v1_ok:
        raise RuntimeError(f"ABORT: Protected v1 artifact SHA-256 mismatch: {v1_sha}")

    audit_path = V2_PREP_DIR / "preparation_audit.json"
    audit_json = json.loads(audit_path.read_text(encoding="utf-8"))
    if not audit_json.get("passed") or not all(audit_json.get("checks", {}).values()):
        raise RuntimeError("ABORT: Stage 5.1.1 preparation_audit.json did not pass all checks.")

    if out_root.exists() and any(out_root.iterdir()):
        raise RuntimeError(f"ABORT: Refusing to overwrite existing output directory: {out_root}")
    out_root.mkdir(parents=True, exist_ok=True)

    manifests: dict[FpsScenarioName, ScenarioManifest] = {
        sc: ScenarioManifest.model_validate_json(
            (V2_PREP_DIR / f"scenario_{sc}.json").read_text(encoding="utf-8")
        )
        for sc in FPS_SCENARIOS
    }
    comp_json = json.loads((V2_PREP_DIR / "cross_scenario_comparison.json").read_text(encoding="utf-8"))
    flip_38_ids = set(comp_json["cohort_diffs"]["SESSION_INFERRED_vs_GLOBAL_30_only_in_inf"])

    print(f"[Stage 5.2] Extracting frozen pose_activity_v2.0.0 features across 3 FPS scenarios...")
    feat_maps = _extract_features_for_all_scenarios(manifests)
    print(f"[Stage 5.2] Feature extraction & manifest parity verified in {time.time()-t0:.1f}s.")

    specs = build_baseline_model_specs(seed=DEFAULT_RANDOM_SEED)
    target_classes = list(MMASD_11_CLASSES)
    frozen_pre, frozen_th = get_frozen_provisional_params()
    pkg_versions = collect_package_versions()

    all_summaries: list[dict[str, Any]] = []
    flip_analysis: dict[str, Any] = {}
    checksums: dict[str, str] = {}

    for sc in FPS_SCENARIOS:
        m = manifests[sc]
        fmap = feat_maps[sc]
        sc_dir = out_root / sc
        sc_dir.mkdir(parents=True, exist_ok=True)

        # Persist isolated extracted feature table (provenance intact!)
        feat_table_path = sc_dir / "extracted_features_complete19.json"
        feat_table_payload = {
            "scenario_name": sc,
            "fps_source_label": m.fps_source_label,
            "feature_schema_version": POSE_ACTIVITY_V2_SCHEMA_VERSION,
            "feature_names": list(POSE_ACTIVITY_V2_FEATURE_NAMES),
            "threshold_policy": "frozen_provisional_uncalibrated",
            "frozen_preprocessing_params": frozen_pre,
            "frozen_event_thresholds": frozen_th,
            "manifest_sha256": m.manifest_sha256,
            "n_clips": len(fmap),
            "records": [fmap[k] for k in sorted(fmap.keys())],
        }
        feat_table_path.write_text(json.dumps(feat_table_payload, indent=2), encoding="utf-8")

        cv_plans: dict[str, CvSplitPlan] = {
            "3fold": m.cv_primary_3fold,
            "4fold": m.cv_secondary_4fold,
        }
        for cv_tag, plan in cv_plans.items():
            expected_ids = sorted(plan.clip_to_fold.keys())
            for spec in specs:
                exp_dir = sc_dir / cv_tag / spec.name
                exp_dir.mkdir(parents=True, exist_ok=True)

                oof_clip_ids: list[str] = []
                oof_subj_ids: list[str] = []
                oof_fold_ids: list[int] = []
                oof_true: list[str] = []
                oof_pred: list[str] = []
                oof_proba_rows: list[np.ndarray] = []
                oof_dec_rows: list[np.ndarray] = []
                train_macros: list[float] = []
                best_params_by_fold: list[dict[str, Any]] = []
                fold_meta: list[dict[str, Any]] = []

                for fold in plan.folds:
                    _verify_fold_against_manifest(fold, fmap, target_classes)
                    X_tr = np.asarray([fmap[c]["features"] for c in fold.train_clip_ids], dtype=np.float64)
                    y_tr = [fmap[c]["activity_label"] for c in fold.train_clip_ids]
                    g_tr = [fmap[c]["subject_id"] for c in fold.train_clip_ids]
                    X_va = np.asarray([fmap[c]["features"] for c in fold.val_clip_ids], dtype=np.float64)
                    y_va = [fmap[c]["activity_label"] for c in fold.val_clip_ids]
                    g_va = [fmap[c]["subject_id"] for c in fold.val_clip_ids]

                    out = fit_outer_fold_grouped(
                        spec,
                        X_tr,
                        y_tr,
                        g_tr,
                        X_va,
                        groups_val=g_va,
                        use_inner_grid_search=bool(spec.param_grid),
                    )
                    best_params_by_fold.append(out["best_params"])
                    tr_macro = float(
                        f1_score(y_tr, out["train_pred"], labels=target_classes, average="macro", zero_division=0)
                    )
                    train_macros.append(tr_macro)

                    m_cls = out["model_classes"]
                    if out["val_proba"] is not None:
                        oof_proba_rows.append(
                            _align_matrix_to_classes(out["val_proba"], m_cls, target_classes)
                        )
                    if out["val_decision"] is not None:
                        oof_dec_rows.append(
                            _align_matrix_to_classes(out["val_decision"], m_cls, target_classes)
                        )

                    oof_clip_ids.extend(fold.val_clip_ids)
                    oof_subj_ids.extend(g_va)
                    oof_fold_ids.extend([fold.fold_index] * len(fold.val_clip_ids))
                    oof_true.extend(y_va)
                    oof_pred.extend(out["val_pred"])
                    fold_meta.append(
                        {
                            "fold_index": fold.fold_index,
                            "train_clip_count": len(fold.train_clip_ids),
                            "val_clip_count": len(fold.val_clip_ids),
                            "train_participant_count": len(fold.train_participant_ids),
                            "val_participant_count": len(fold.val_participant_ids),
                            "inner_splits_verified": out["inner_splits_verified"],
                            "train_macro_f1": round(tr_macro, 6),
                            "best_params": out["best_params"],
                        }
                    )

                y_proba_arr = np.vstack(oof_proba_rows) if oof_proba_rows else None
                y_dec_arr = np.vstack(oof_dec_rows) if oof_dec_rows else None
                train_macro_mean = (
                    float(np.mean(train_macros)) if not spec.name.startswith("dummy_") else None
                )

                # OOF integrity + strict completeness via compute_oof_evaluation_report
                rep = compute_oof_evaluation_report(
                    scenario_name=sc,
                    model_name=spec.name,
                    model_config_snapshot=spec.model_dump(),
                    n_splits=plan.n_splits,
                    random_seed=DEFAULT_RANDOM_SEED,
                    clip_ids=oof_clip_ids,
                    participant_ids=oof_subj_ids,
                    expected_clip_ids=expected_ids,
                    y_true=oof_true,
                    y_pred=oof_pred,
                    fold_assignments=oof_fold_ids,
                    y_proba=y_proba_arr,
                    decision_scores=y_dec_arr,
                    probabilities_calibrated=False,
                    hyperparameters_by_fold=best_params_by_fold,
                    train_macro_f1_mean=train_macro_mean,
                    classes=target_classes,
                    manifest_sha256=m.manifest_sha256,
                )

                # Participant-level accuracy & macro-recall variation across the 32 held-out subjects
                subj_accs = []
                for sid in sorted(set(oof_subj_ids)):
                    idxs = [i for i, s in enumerate(oof_subj_ids) if s == sid]
                    corr = sum(1 for i in idxs if oof_true[i] == oof_pred[i])
                    subj_accs.append(corr / len(idxs))
                subj_var = {
                    "n_participants": len(subj_accs),
                    "participant_accuracy_mean": round(float(np.mean(subj_accs)), 6),
                    "participant_accuracy_std": round(float(np.std(subj_accs)), 6),
                    "participant_accuracy_min": round(float(np.min(subj_accs)), 6),
                    "participant_accuracy_max": round(float(np.max(subj_accs)), 6),
                }

                # Check accuracy on the 38 eligibility-flip clips (where present in cohort)
                flip_idxs = [i for i, c in enumerate(oof_clip_ids) if c in flip_38_ids]
                if flip_idxs:
                    flip_acc = sum(1 for i in flip_idxs if oof_true[i] == oof_pred[i]) / len(flip_idxs)
                    flip_analysis[f"{sc}__{cv_tag}__{spec.name}"] = {
                        "n_flip_clips_in_cohort": len(flip_idxs),
                        "accuracy_on_38_flip_clips": round(flip_acc, 6),
                    }

                # Save exploratory full-cohort refit model artifact ONLY inside isolated v2 folder
                consensus_grid_params = _pick_consensus_params(spec, best_params_by_fold)
                refit_pipe = build_unfitted_model_pipeline(spec, with_inner_grid_search=False)
                if spec.param_grid:
                    refit_pipe.set_params(**consensus_grid_params)
                X_all = np.asarray([fmap[c]["features"] for c in expected_ids], dtype=np.float64)
                y_all = [fmap[c]["activity_label"] for c in expected_ids]
                refit_pipe.fit(X_all, y_all)
                model_path = exp_dir / "exploratory_refit_model.joblib"
                joblib.dump(refit_pipe, model_path)
                model_sha = sha256_file(model_path)

                (exp_dir / "evaluation_report.json").write_text(
                    rep.model_dump_json(indent=2), encoding="utf-8"
                )
                meta_payload = {
                    "scenario_name": sc,
                    "fps_source_label": m.fps_source_label,
                    "cv_tag": cv_tag,
                    "n_splits": plan.n_splits,
                    "model_name": spec.name,
                    "model_config": spec.model_dump(),
                    "probabilities_note": (
                        "SVC probability=False: decision_scores saved, NO probabilities."
                        if spec.name == "svm_rbf"
                        else "Uncalibrated probability estimates (formal grouped calibration NOT performed)."
                    ),
                    "exploratory_refit_note": (
                        "exploratory_refit_model.joblib was refit on the full scenario cohort with "
                        "consensus outer-fold params for archival inspection ONLY; NOT used for evaluation."
                    ),
                    "exploratory_refit_params": consensus_grid_params,
                    "model_sha256": model_sha,
                    "feature_schema_version": POSE_ACTIVITY_V2_SCHEMA_VERSION,
                    "feature_names": list(POSE_ACTIVITY_V2_FEATURE_NAMES),
                    "threshold_policy": "frozen_provisional_uncalibrated",
                    "frozen_preprocessing_params": frozen_pre,
                    "frozen_event_thresholds": frozen_th,
                    "classes": target_classes,
                    "source_archive_sha256": m.source_archive_sha256,
                    "manifest_sha256": m.manifest_sha256,
                    "random_seed": DEFAULT_RANDOM_SEED,
                    "package_versions": pkg_versions,
                    "fold_metadata": fold_meta,
                    "participant_variation": subj_var,
                    "non_diagnostic": True,
                }
                (exp_dir / "metadata.json").write_text(
                    json.dumps(meta_payload, indent=2), encoding="utf-8"
                )

                all_summaries.append(
                    {
                        "scenario": sc,
                        "cv": cv_tag,
                        "model": spec.name,
                        "n_clips": len(expected_ids),
                        "oof_macro_f1": rep.macro_f1,
                        "oof_weighted_f1": rep.weighted_f1,
                        "oof_balanced_accuracy": rep.balanced_accuracy,
                        "oof_accuracy": rep.accuracy,
                        "fold_macro_f1_mean": rep.fold_macro_f1_mean,
                        "fold_macro_f1_std": rep.fold_macro_f1_std,
                        "train_macro_f1_mean": rep.train_macro_f1_mean,
                        "train_to_oof_gap": rep.train_to_oof_macro_f1_gap,
                        "participant_acc_mean": subj_var["participant_accuracy_mean"],
                        "participant_acc_std": subj_var["participant_accuracy_std"],
                        "oof_complete": len(rep.oof_clip_ids) == len(expected_ids),
                        "model_sha256": model_sha,
                    }
                )
                print(
                    f"  [{sc:16s} | {cv_tag} | {spec.name:20s}] "
                    f"OOF Macro-F1={rep.macro_f1:.4f} (fold {rep.fold_macro_f1_mean:.4f}±{rep.fold_macro_f1_std:.4f}) "
                    f"BalAcc={rep.balanced_accuracy:.4f} Train={rep.train_macro_f1_mean} Gap={rep.train_to_oof_macro_f1_gap}"
                )

    # Record SHA-256 of every generated file under out_root
    for f in sorted(out_root.rglob("*")):
        if f.is_file():
            rel = str(f.relative_to(out_root)).replace("\\", "/")
            checksums[rel] = sha256_file(f)

    # Final v1 protection check
    v1_ok_after, v1_sha_after = verify_v1_artifact_integrity()
    if not v1_ok_after:
        raise RuntimeError(f"CRITICAL: v1 artifact changed! {v1_sha_after}")

    summary_payload = {
        "stage": "5.2",
        "elapsed_sec": round(time.time() - t0, 2),
        "non_diagnostic": True,
        "mm_asd_native_fps_verified": False,
        "threshold_policy": "frozen_provisional_uncalibrated",
        "v1_artifact_intact": v1_ok_after,
        "v1_artifact_sha256": v1_sha_after,
        "package_versions": pkg_versions,
        "results": all_summaries,
        "flip_38_clips_analysis": flip_analysis,
    }
    (out_root / "stage52_summary.json").write_text(
        json.dumps(summary_payload, indent=2), encoding="utf-8"
    )
    (out_root / "checksums_sha256.json").write_text(
        json.dumps(checksums, indent=2), encoding="utf-8"
    )
    print(f"[Stage 5.2] ALL {len(all_summaries)}/30 experiments COMPLETED in {time.time()-t0:.1f}s | v1 intact={v1_ok_after}")
    return summary_payload


if __name__ == "__main__":
    run_stage52_experiments()
