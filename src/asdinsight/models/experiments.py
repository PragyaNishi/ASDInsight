"""Participant-grouped E3/E4/E5 experiment, domain ablation, robustness, and SHAP cohort helpers."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Sequence
from typing import Any

import numpy as np

from asdinsight.config import AppConfig, TrainingConfig, load_app_config, load_training_config
from asdinsight.features.pipeline import extract_behavioral_features_from_frames
from asdinsight.landmarks.skeleton import UPPER_BODY_JOINT_NAMES, build_upper_body_skeleton
from asdinsight.models.baselines import extract_feature_matrix, predict_positive_proba
from asdinsight.models.evaluation import compute_evaluation_metrics
from asdinsight.models.explainability import (
    explain_sequence_prediction,
    explain_tabular_prediction,
)
from asdinsight.models.temporal import frames_to_pose_tensor, records_to_pose_sequences
from asdinsight.models.trainer import (
    ModelBundle,
    predict_screening_indicator,
    run_participant_cv_training,
)
from asdinsight.schemas import (
    NON_DIAGNOSTIC_DISCLAIMER,
    FeatureExtractionResult,
    FrameLandmarks,
    LandmarkPoint,
    NormalizedSampleRecord,
    UpperBodyJointName,
)

CORE_BEHAVIORAL_DOMAINS: tuple[str, ...] = (
    "gaze_head",
    "motor_repetitive",
    "posture_gesture",
    "response_to_name",
)

DEFAULT_ABLATION_SCENARIOS: dict[str, dict[str, Any]] = {
    "all_domains": {"included_domains": list(CORE_BEHAVIORAL_DOMAINS), "use_augmentation": True},
    "no_gaze_head": {
        "included_domains": ["motor_repetitive", "posture_gesture", "response_to_name"],
        "use_augmentation": True,
    },
    "no_motor_repetitive": {
        "included_domains": ["gaze_head", "posture_gesture", "response_to_name"],
        "use_augmentation": True,
    },
    "no_posture_gesture": {
        "included_domains": ["gaze_head", "motor_repetitive", "response_to_name"],
        "use_augmentation": True,
    },
    "gaze_head_only": {"included_domains": ["gaze_head"], "use_augmentation": True},
    "motor_repetitive_only": {"included_domains": ["motor_repetitive"], "use_augmentation": True},
    "without_augmentation": {
        "included_domains": list(CORE_BEHAVIORAL_DOMAINS),
        "use_augmentation": False,
    },
}

DEFAULT_ROBUSTNESS_GRID: tuple[tuple[str, float, float], ...] = (
    ("clean", 0.0, 0.0),
    ("dropout_10pct", 0.10, 0.0),
    ("dropout_25pct", 0.25, 0.0),
    ("noise_0.02", 0.0, 0.02),
    ("noise_0.05", 0.0, 0.05),
    ("dropout_15pct_noise_0.03", 0.15, 0.03),
)


def _extract_labeled_subset(
    records: Sequence[NormalizedSampleRecord],
    feature_results: Sequence[FeatureExtractionResult] | None,
    app_config: AppConfig,
) -> tuple[list[NormalizedSampleRecord], np.ndarray, list[FeatureExtractionResult]]:
    labeled_recs: list[NormalizedSampleRecord] = []
    labeled_feats: list[FeatureExtractionResult] = []
    labels: list[int] = []

    for idx, rec in enumerate(records):
        if rec.label is None:
            continue
        try:
            lbl = int(rec.label)
        except (TypeError, ValueError):
            continue
        if lbl not in (0, 1):
            continue
        labeled_recs.append(rec)
        labels.append(lbl)
        if feature_results is not None:
            labeled_feats.append(feature_results[idx])
        else:
            labeled_feats.append(
                extract_behavioral_features_from_frames(
                    frames=rec.frames,
                    video_id=rec.sample_id,
                    config=app_config,
                    audio_cues=rec.audio_cues or None,
                )
            )
    return labeled_recs, np.asarray(labels, dtype=int), labeled_feats


def evaluate_bundle_on_held_out(
    bundle: ModelBundle,
    held_out_records: Sequence[NormalizedSampleRecord],
    *,
    feature_results: Sequence[FeatureExtractionResult] | None = None,
    app_config: AppConfig | None = None,
    bootstrap_samples: int = 200,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Evaluate a trained ModelBundle once on untouched held-out participant records."""
    a_cfg = app_config or load_app_config()
    recs, y_true, feats = _extract_labeled_subset(held_out_records, feature_results, a_cfg)
    if len(recs) < 2 or len(np.unique(y_true)) < 2:
        raise ValueError("Held-out evaluation requires at least 2 binary-labeled samples across both classes.")

    if bundle.is_sequence_model:
        x_eval = records_to_pose_sequences(recs, max_seq_len=bundle.max_sequence_frames)
        probs = np.clip(predict_positive_proba(bundle.estimator, x_eval), 0.0, 1.0)
        preds = [predict_screening_indicator(bundle, r, app_config=a_cfg) for r in recs]
    else:
        x_eval, _ = extract_feature_matrix(feats, feature_names=bundle.metadata.feature_names)
        probs = np.clip(predict_positive_proba(bundle.estimator, x_eval), 0.0, 1.0)
        preds = [predict_screening_indicator(bundle, f, app_config=a_cfg) for f in feats]

    tuned_metrics = compute_evaluation_metrics(
        y_true,
        probs,
        threshold=bundle.metadata.decision_threshold,
        bootstrap_samples=bootstrap_samples,
        random_seed=random_seed,
    )
    default_metrics = compute_evaluation_metrics(
        y_true,
        probs,
        threshold=0.50,
        bootstrap_samples=0,
        random_seed=random_seed,
    )
    tier_counts = dict(Counter(p.indicator_tier for p in preds))
    ood_flagged_count = sum(1 for p in preds if p.ood_warnings)

    return {
        "num_samples": len(recs),
        "num_subjects": len({r.subject_id for r in recs}),
        "probabilities": probs.tolist(),
        "tiers": [p.indicator_tier for p in preds],
        "tier_counts": tier_counts,
        "ood_flagged_count": ood_flagged_count,
        "tuned_threshold_metrics": tuned_metrics.model_dump(),
        "default_050_metrics": default_metrics.model_dump(),
    }


def perturb_pose_records(
    records: Sequence[NormalizedSampleRecord],
    *,
    joint_dropout_rate: float = 0.0,
    coordinate_noise_std: float = 0.0,
    random_seed: int = 42,
) -> list[NormalizedSampleRecord]:
    """Deterministically apply joint occlusion dropout and coordinate noise to pose records."""
    if not (0.0 <= joint_dropout_rate < 1.0):
        raise ValueError("joint_dropout_rate must lie in [0.0, 1.0).")
    if coordinate_noise_std < 0.0:
        raise ValueError("coordinate_noise_std must be >= 0.0.")

    rng = np.random.default_rng(random_seed)
    perturbed_records: list[NormalizedSampleRecord] = []

    for rec in records:
        new_frames: list[FrameLandmarks] = []
        for frame in rec.frames:
            new_upper = frame.upper_body
            if frame.upper_body is not None:
                new_joints: dict[UpperBodyJointName, LandmarkPoint | None] = {}
                for j_name in UPPER_BODY_JOINT_NAMES:
                    pt = frame.upper_body.joints.get(j_name)
                    if pt is None:
                        new_joints[j_name] = None
                        continue
                    if joint_dropout_rate > 0.0 and rng.random() < joint_dropout_rate:
                        new_joints[j_name] = None
                        continue
                    if coordinate_noise_std > 0.0:
                        noise = rng.normal(0.0, coordinate_noise_std, size=3)
                        new_joints[j_name] = LandmarkPoint(
                            x=pt.x + float(noise[0]),
                            y=pt.y + float(noise[1]),
                            z=pt.z + float(noise[2]),
                            visibility=pt.visibility,
                            presence=pt.presence,
                        )
                    else:
                        new_joints[j_name] = pt
                new_upper = build_upper_body_skeleton(
                    new_joints, source_format=frame.upper_body.source_format
                )

            new_pose_detected = (
                new_upper is not None and new_upper.valid_joint_ratio > 0.0
            )
            new_frames.append(
                frame.model_copy(
                    update={
                        "upper_body": new_upper,
                        "pose_detected": new_pose_detected,
                        "subject_detected": new_pose_detected or frame.face_detected,
                    }
                )
            )
        perturbed_records.append(rec.model_copy(update={"frames": new_frames}))

    return perturbed_records


def run_ablation_suite(
    train_val_records: Sequence[NormalizedSampleRecord],
    held_out_records: Sequence[NormalizedSampleRecord] | None = None,
    *,
    train_val_features: Sequence[FeatureExtractionResult] | None = None,
    held_out_features: Sequence[FeatureExtractionResult] | None = None,
    ablation_configs: dict[str, dict[str, Any]] | None = None,
    base_training_config: TrainingConfig | None = None,
    app_config: AppConfig | None = None,
) -> list[dict[str, Any]]:
    """Run E4 domain and augmentation ablations using participant-grouped CV."""
    t_base = base_training_config or load_training_config()
    a_cfg = app_config or load_app_config()
    scenarios = ablation_configs or DEFAULT_ABLATION_SCENARIOS

    results: list[dict[str, Any]] = []
    for name, spec in scenarios.items():
        t_cfg = t_base.model_copy(deep=True)
        t_cfg.modeling.augmentation.enabled = bool(spec.get("use_augmentation", True))
        included_domains = spec.get("included_domains")

        bundle = run_participant_cv_training(
            train_val_records,
            feature_results=train_val_features,
            training_config=t_cfg,
            app_config=a_cfg,
            model_version=f"ablation-{name}",
            included_domains=included_domains,
        )
        sel = bundle.metadata.selection_report
        sel_cand = next(c for c in sel.candidates if c.model_name == sel.selected_model_name)

        entry: dict[str, Any] = {
            "scenario": name,
            "included_domains": list(included_domains) if included_domains else [],
            "excluded_domains": list(bundle.metadata.excluded_domains),
            "use_augmentation": t_cfg.modeling.augmentation.enabled,
            "num_features": len(bundle.metadata.feature_names),
            "selected_model": sel.selected_model_name,
            "best_cv_model": sel.best_model_name,
            "cv_mean_score": sel_cand.mean_cv_score,
            "cv_se_score": sel_cand.se_cv_score,
            "oof_roc_auc": sel_cand.oof_metrics.roc_auc,
            "oof_sensitivity": sel_cand.oof_metrics.sensitivity,
            "oof_specificity": sel_cand.oof_metrics.specificity,
            "oof_balanced_accuracy": sel_cand.oof_metrics.balanced_accuracy,
            "oof_brier_score": sel_cand.oof_metrics.brier_score,
            "tuned_threshold": bundle.metadata.decision_threshold,
        }

        if held_out_records:
            held_eval = evaluate_bundle_on_held_out(
                bundle,
                held_out_records,
                feature_results=held_out_features,
                app_config=a_cfg,
                bootstrap_samples=t_cfg.modeling.selection.bootstrap_samples,
                random_seed=t_cfg.reproducibility.random_seed,
            )
            tm = held_eval["tuned_threshold_metrics"]
            dm = held_eval["default_050_metrics"]
            entry["held_out"] = {
                "roc_auc": tm["roc_auc"],
                "sensitivity": tm["sensitivity"],
                "specificity": tm["specificity"],
                "f1_score": tm["f1_score"],
                "balanced_accuracy": tm["balanced_accuracy"],
                "brier_score": tm["brier_score"],
                "ece": tm["ece"],
                "default_050_sensitivity": dm["sensitivity"],
                "default_050_specificity": dm["specificity"],
                "tier_counts": held_eval["tier_counts"],
            }

        results.append(entry)

    return results


def run_robustness_suite(
    bundle: ModelBundle,
    held_out_records: Sequence[NormalizedSampleRecord],
    *,
    perturbation_grid: Sequence[tuple[str, float, float]] = DEFAULT_ROBUSTNESS_GRID,
    app_config: AppConfig | None = None,
    random_seed: int = 42,
) -> list[dict[str, Any]]:
    """Evaluate E4 held-out robustness across synthetic joint dropout and pose jitter."""
    a_cfg = app_config or load_app_config()
    baseline_eval = evaluate_bundle_on_held_out(
        bundle,
        held_out_records,
        app_config=a_cfg,
        bootstrap_samples=0,
        random_seed=random_seed,
    )
    base_probs = np.asarray(baseline_eval["probabilities"], dtype=np.float64)
    base_tiers = list(baseline_eval["tiers"])

    out: list[dict[str, Any]] = []
    for cond_name, dropout_rate, noise_std in perturbation_grid:
        if dropout_rate == 0.0 and noise_std == 0.0:
            cur_eval = baseline_eval
        else:
            perturbed = perturb_pose_records(
                held_out_records,
                joint_dropout_rate=dropout_rate,
                coordinate_noise_std=noise_std,
                random_seed=random_seed,
            )
            cur_eval = evaluate_bundle_on_held_out(
                bundle,
                perturbed,
                app_config=a_cfg,
                bootstrap_samples=0,
                random_seed=random_seed,
            )

        cur_probs = np.asarray(cur_eval["probabilities"], dtype=np.float64)
        cur_tiers = list(cur_eval["tiers"])
        mean_abs_shift = float(np.mean(np.abs(cur_probs - base_probs)))
        flip_rate = float(np.mean([a != b for a, b in zip(base_tiers, cur_tiers)]))
        tm = cur_eval["tuned_threshold_metrics"]

        out.append(
            {
                "condition": cond_name,
                "joint_dropout_rate": dropout_rate,
                "coordinate_noise_std": noise_std,
                "roc_auc": tm["roc_auc"],
                "sensitivity": tm["sensitivity"],
                "specificity": tm["specificity"],
                "balanced_accuracy": tm["balanced_accuracy"],
                "brier_score": tm["brier_score"],
                "mean_abs_prob_shift": mean_abs_shift,
                "tier_flip_rate": flip_rate,
                "insufficient_quality_count": cur_eval["tier_counts"].get("insufficient_quality", 0),
                "tier_counts": cur_eval["tier_counts"],
            }
        )
    return out


def summarize_cohort_explanations(
    bundle: ModelBundle,
    records: Sequence[NormalizedSampleRecord],
    *,
    feature_results: Sequence[FeatureExtractionResult] | None = None,
    app_config: AppConfig | None = None,
    top_k: int = 8,
    max_samples: int = 25,
) -> dict[str, Any]:
    """Aggregate E5 local SHAP or sequence-saliency explanations and sanity checks."""
    a_cfg = app_config or load_app_config()
    selected = list(records[:max_samples])
    if not selected:
        raise ValueError("Cannot summarize explanations for an empty record list.")

    if bundle.is_sequence_model:
        joint_totals: dict[str, float] = defaultdict(float)
        sanity_passes = 0
        for rec in selected:
            seq = frames_to_pose_tensor(rec.frames, max_seq_len=bundle.max_sequence_frames)
            summary = explain_sequence_prediction(
                bundle.estimator,
                seq,
                video_id=rec.sample_id,
                model_name=bundle.metadata.model_name,
            )
            for jname, score in summary.top_joints.items():
                joint_totals[jname] += float(score)
            if summary.sanity_check_passed:
                sanity_passes += 1

        n = float(len(selected))
        ranked_joints = sorted(
            ((j, val / n) for j, val in joint_totals.items()),
            key=lambda item: item[1],
            reverse=True,
        )
        return {
            "explanation_type": "sequence_saliency",
            "model_name": bundle.metadata.model_name,
            "num_evaluated": len(selected),
            "sanity_check_pass_rate": sanity_passes / n,
            "top_joints": [{"joint": j, "mean_saliency": v} for j, v in ranked_joints[:top_k]],
            "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
        }

    abs_shap_by_feat: dict[str, list[float]] = defaultdict(list)
    signed_shap_by_feat: dict[str, list[float]] = defaultdict(list)
    domain_abs_totals: dict[str, float] = defaultdict(float)
    deltas: list[float] = []
    sanity_passes = 0
    first_narrative = ""

    for idx, rec in enumerate(selected):
        feat_res = (
            feature_results[idx]
            if feature_results is not None
            else extract_behavioral_features_from_frames(
                rec.frames,
                video_id=rec.sample_id,
                config=a_cfg,
                audio_cues=rec.audio_cues or None,
            )
        )
        report, sanity_ok = explain_tabular_prediction(
            bundle.estimator,
            feat_res,
            bundle.metadata.feature_names,
            bundle.background_X,
            video_id=rec.sample_id,
            model_version=bundle.metadata.model_version,
            top_k=len(bundle.metadata.feature_names),
            run_sanity_check=True,
        )
        if not first_narrative:
            first_narrative = report.narrative_summary
        if sanity_ok:
            sanity_passes += 1
        deltas.append(float(report.shap_sum_check_delta))

        all_factors = list(report.top_positive_factors) + list(report.top_negative_factors)
        for factor in all_factors:
            abs_shap_by_feat[factor.feature_name].append(abs(float(factor.shap_value)))
            signed_shap_by_feat[factor.feature_name].append(float(factor.shap_value))
            domain_abs_totals[factor.domain] += abs(float(factor.shap_value))

    n = float(len(selected))
    ranked = sorted(
        (
            {
                "feature_name": fname,
                "mean_abs_shap": float(np.sum(vals) / n),
                "mean_signed_shap": float(np.sum(signed_shap_by_feat[fname]) / n),
            }
            for fname, vals in abs_shap_by_feat.items()
        ),
        key=lambda item: item["mean_abs_shap"],
        reverse=True,
    )

    return {
        "explanation_type": "tabular_shap",
        "model_name": bundle.metadata.model_name,
        "is_calibrated": bundle.metadata.is_calibrated,
        "num_evaluated": len(selected),
        "sanity_check_pass_rate": sanity_passes / n,
        "mean_additivity_delta": float(np.mean(deltas)),
        "max_additivity_delta": float(np.max(deltas)),
        "top_global_features": ranked[:top_k],
        "domain_mean_abs_attribution": {
            dom: float(tot / n)
            for dom, tot in sorted(domain_abs_totals.items(), key=lambda x: x[1], reverse=True)
        },
        "sample_narrative": first_narrative,
        "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
    }
