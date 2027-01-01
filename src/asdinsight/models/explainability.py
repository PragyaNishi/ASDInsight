"""SHAP explanations for tabular baselines and saliency/perturbation checks for sequence models."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline

from asdinsight.landmarks.skeleton import UPPER_BODY_JOINT_NAMES
from asdinsight.models.baselines import (
    ParticipantGroupedCalibratedClassifier,
    extract_feature_matrix,
    predict_positive_proba,
)
from asdinsight.models.temporal import (
    TemporalCnnGruClassifier,
    TemporalStGcnAttentionClassifier,
)
from asdinsight.schemas import (
    NON_DIAGNOSTIC_DISCLAIMER,
    BehavioralFeatures,
    ExplanationReport,
    FeatureContribution,
    FeatureExtractionResult,
    SequenceAttributionSummary,
)

_TREE_MODEL_TYPES = ("RandomForestClassifier", "ExtraTreesClassifier", "HistGradientBoostingClassifier")


def _feature_domain(feature_name: str) -> str:
    prefix = feature_name.split("__", 1)[0]
    if prefix in (
        "gaze_head",
        "facial_affect",
        "motor_repetitive",
        "posture_gesture",
        "response_to_name",
    ):
        return prefix
    return "other"


def _format_summary(feature_name: str, feature_val: float | None, shap_val: float) -> str:
    clean_name = feature_name.replace("__", " ").replace("_", " ")
    direction = "increased" if shap_val > 0 else ("decreased" if shap_val < 0 else "did not shift")
    val_str = f"{feature_val:.3f}" if feature_val is not None else "missing (imputed)"
    return (
        f"Indicator '{clean_name}' (value={val_str}) {direction} the screening score "
        f"by {shap_val:+.4f}."
    )


def _extract_positive_shap(
    shap_values: object,
    expected_value: object,
) -> tuple[np.ndarray, float]:
    """Normalize SHAP outputs across TreeExplainer / KernelExplainer / LinearExplainer shapes."""
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0], dtype=np.float64)
    else:
        raw = np.asarray(shap_values, dtype=np.float64)
        if raw.ndim == 3:
            arr = raw[:, :, 1] if raw.shape[2] > 1 else raw[:, :, 0]
        else:
            arr = raw

    sv = arr[0] if arr.ndim == 2 else arr

    ev_arr = np.asarray(expected_value, dtype=np.float64).ravel()
    base = float(ev_arr[1] if ev_arr.size > 1 else ev_arr[0])
    return sv, base


def explain_tabular_prediction(
    estimator: object,
    sample_features: BehavioralFeatures | FeatureExtractionResult | dict[str, float | None],
    feature_names: Sequence[str],
    background_X: np.ndarray,
    *,
    video_id: str,
    model_version: str,
    model_name: str | None = None,
    feature_schema_version: str | None = None,
    top_k: int = 6,
    kernel_background_samples: int = 50,
    run_sanity_check: bool = True,
) -> tuple[ExplanationReport, bool]:
    """Compute local SHAP attributions for a feature-based model (calibrated or uncalibrated)."""
    if not hasattr(estimator, "predict_proba"):
        reason = f"Estimator '{type(estimator).__name__}' does not expose predict_proba() for SHAP."
        report = ExplanationReport(
            video_id=video_id,
            model_version=model_version,
            model_name=model_name or type(estimator).__name__,
            feature_schema_version=feature_schema_version,
            explanation_status="unavailable",
            unavailable_reason=reason,
            base_value=0.0,
            predicted_score=0.0,
            shap_sum_check_delta=0.0,
            perturbation_delta=None,
            narrative_summary=f"Explanation unavailable: {reason}",
            disclaimer=NON_DIAGNOSTIC_DISCLAIMER,
        )
        return report, False

    x_sample, _ = extract_feature_matrix([sample_features], feature_names=feature_names)
    raw_dict = (
        sample_features.features.to_model_feature_dict()
        if isinstance(sample_features, FeatureExtractionResult)
        else (
            sample_features.to_model_feature_dict()
            if isinstance(sample_features, BehavioralFeatures)
            else sample_features
        )
    )

    if len(background_X) == 0:
        raise ValueError("background_X must contain at least one reference sample for SHAP.")

    # Subsample background deterministically for KernelExplainer latency control.
    bg = background_X[:kernel_background_samples]
    predicted_prob = float(np.clip(predict_positive_proba(estimator, x_sample)[0], 0.0, 1.0))

    use_tree_explainer = False
    tree_clf = None
    x_for_tree = x_sample
    bg_for_tree = bg

    is_calibrated_wrapper = isinstance(
        estimator, (CalibratedClassifierCV, ParticipantGroupedCalibratedClassifier)
    )
    if isinstance(estimator, Pipeline) and not is_calibrated_wrapper:
        clf = estimator.named_steps.get("clf")
        if clf is not None and type(clf).__name__ in _TREE_MODEL_TYPES:
            use_tree_explainer = True
            tree_clf = clf
            if len(estimator.steps) > 1:
                prep = estimator[:-1]
                x_for_tree = prep.transform(x_sample)
                bg_for_tree = prep.transform(bg)

    import shap

    if use_tree_explainer and tree_clf is not None:
        explainer = shap.TreeExplainer(tree_clf, data=bg_for_tree)
        shap_vals_raw = explainer.shap_values(x_for_tree, check_additivity=False)
        sv, base_value = _extract_positive_shap(shap_vals_raw, explainer.expected_value)
        raw_model_prob = float(tree_clf.predict_proba(x_for_tree)[0, 1])
        additivity_delta = abs((base_value + float(np.sum(sv))) - raw_model_prob)
    else:
        # Preserve estimator-native NaN handling across KernelExplainer coalitions via a
        # collision-free sentinel; explains calibrated probability output directly for wrappers.
        finite_bg = bg[np.isfinite(bg)]
        finite_x = x_sample[np.isfinite(x_sample)]
        if finite_bg.size > 0 or finite_x.size > 0:
            min_val = min(
                float(np.min(finite_bg)) if finite_bg.size > 0 else 0.0,
                float(np.min(finite_x)) if finite_x.size > 0 else 0.0,
            )
            missing_sentinel = min_val - 1e9
        else:
            missing_sentinel = -1e9

        bg_clean = np.where(np.isfinite(bg), bg, missing_sentinel)
        x_clean = np.where(np.isfinite(x_sample), x_sample, missing_sentinel)

        explainer = shap.KernelExplainer(
            lambda arr: predict_positive_proba(
                estimator, np.where(arr == missing_sentinel, np.nan, arr)
            ),
            bg_clean,
        )
        shap_vals_raw = explainer.shap_values(
            x_clean,
            nsamples=min(256, max(64, 4 * len(feature_names))),
            l1_reg=False,
            silent=True,
        )
        sv, base_value = _extract_positive_shap(shap_vals_raw, explainer.expected_value)
        additivity_delta = abs((base_value + float(np.sum(sv))) - predicted_prob)

    contributions: list[FeatureContribution] = []
    for fname, s_val in zip(feature_names, sv):
        s_float = float(s_val)
        raw_val = raw_dict.get(fname)
        if s_float > 1e-9:
            direction = "increases_indicator"
        elif s_float < -1e-9:
            direction = "decreases_indicator"
        else:
            direction = "neutral"

        contributions.append(
            FeatureContribution(
                feature_name=fname,
                domain=_feature_domain(fname),  # type: ignore[arg-type]
                feature_value=float(raw_val) if raw_val is not None else None,
                shap_value=s_float,
                direction=direction,
                human_readable_summary=_format_summary(fname, raw_val, s_float),
            )
        )

    pos_factors = sorted(
        [c for c in contributions if c.shap_value > 0],
        key=lambda c: c.shap_value,
        reverse=True,
    )[:top_k]
    neg_factors = sorted(
        [c for c in contributions if c.shap_value < 0],
        key=lambda c: c.shap_value,
    )[:top_k]

    domain_totals: dict[str, float] = {}
    for c in contributions:
        domain_totals[c.domain] = domain_totals.get(c.domain, 0.0) + c.shap_value

    sanity_ok = True
    perturbation_delta: float | None = None
    if run_sanity_check:
        # Check numerical finiteness, additivity tolerance, and real perturbation sensitivity.
        sanity_ok = bool(np.all(np.isfinite(sv))) and (additivity_delta <= 0.15)
        if sanity_ok and len(contributions) > 0:
            top_idx = int(np.argmax(np.abs(sv)))
            top_abs_shap = abs(float(sv[top_idx]))
            col_vals = bg[:, top_idx]
            finite_col = col_vals[np.isfinite(col_vals)]
            if finite_col.size > 0 and float(np.std(finite_col)) > 1e-8:
                bg_med = float(np.median(finite_col))
                orig_val = x_sample[0, top_idx]
                x_perturbed = x_sample.copy()
                x_perturbed[0, top_idx] = bg_med
                pert_prob = float(np.clip(predict_positive_proba(estimator, x_perturbed)[0], 0.0, 1.0))
                perturbation_delta = abs(predicted_prob - pert_prob)
                if not np.isfinite(pert_prob):
                    sanity_ok = False
                elif (
                    np.isfinite(orig_val)
                    and abs(float(orig_val) - bg_med) > float(np.std(finite_col)) * 0.25
                    and top_abs_shap >= 0.05
                    and perturbation_delta < 1e-6
                ):
                    sanity_ok = False

    top_desc = (
        pos_factors[0].human_readable_summary
        if pos_factors
        else (
            neg_factors[0].human_readable_summary
            if neg_factors
            else "No dominant single indicator shifted the score."
        )
    )
    narrative = (
        f"Estimated behavioral indicator score is {predicted_prob:.2f} "
        f"(baseline {base_value:.2f}). Primary factor: {top_desc}"
    )

    report = ExplanationReport(
        video_id=video_id,
        model_version=model_version,
        model_name=model_name or type(estimator).__name__,
        feature_schema_version=feature_schema_version,
        explanation_status="available" if sanity_ok else "unavailable",
        unavailable_reason=(
            None
            if sanity_ok
            else f"SHAP sanity check failed (additivity_delta={additivity_delta:.4f}, perturbation_delta={perturbation_delta})."
        ),
        base_value=base_value,
        predicted_score=predicted_prob,
        shap_sum_check_delta=float(additivity_delta),
        perturbation_delta=perturbation_delta,
        top_positive_factors=pos_factors,
        top_negative_factors=neg_factors,
        domain_attributions=domain_totals,
        narrative_summary=narrative,
        disclaimer=NON_DIAGNOSTIC_DISCLAIMER,
    )
    return report, sanity_ok


def explain_sequence_prediction(
    model: TemporalCnnGruClassifier | TemporalStGcnAttentionClassifier,
    sequence: np.ndarray,
    *,
    video_id: str,
    model_name: str,
) -> SequenceAttributionSummary:
    """Extract joint/temporal saliency and verify joint-occlusion perturbation sensitivity."""
    if sequence.ndim != 3 or sequence.shape[1] != len(UPPER_BODY_JOINT_NAMES):
        raise ValueError(
            f"Expected sequence shape (T, {len(UPPER_BODY_JOINT_NAMES)}, 3), got {sequence.shape}"
        )

    joint_scores, temporal_scores = model.compute_saliency(sequence)
    joint_map = {
        joint_name: float(score)
        for joint_name, score in sorted(
            zip(UPPER_BODY_JOINT_NAMES, joint_scores),
            key=lambda item: float(item[1]),
            reverse=True,
        )
    }

    # Perturbation sanity check: mask out highest-importance joint and verify finite + sensitive response.
    orig_prob = float(model.predict_proba(sequence[None, ...])[0, 1])
    top_joint_idx = int(np.argmax(joint_scores))
    perturbed = sequence.copy()
    perturbed[:, top_joint_idx, :] = 0.0
    masked_prob = float(model.predict_proba(perturbed[None, ...])[0, 1])
    delta = abs(orig_prob - masked_prob)

    finite_ok = bool(
        np.all(np.isfinite(joint_scores))
        and np.all(np.isfinite(temporal_scores))
        and np.isfinite(orig_prob)
        and np.isfinite(masked_prob)
    )
    top_joint_energy = float(joint_scores[top_joint_idx])
    sensitivity_ok = (delta > 0.0) or (top_joint_energy <= 1e-8)
    sanity_passed = finite_ok and sensitivity_ok
    details = (
        f"Top attributed joint '{UPPER_BODY_JOINT_NAMES[top_joint_idx]}' occlusion shifted "
        f"probability by {delta:.4f} ({orig_prob:.4f} -> {masked_prob:.4f}; "
        f"sensitivity_ok={sensitivity_ok})."
    )

    return SequenceAttributionSummary(
        video_id=video_id,
        model_name=model_name,
        top_joints=joint_map,
        temporal_saliency=[float(v) for v in temporal_scores],
        sanity_check_passed=sanity_passed,
        sanity_check_details=details,
    )
