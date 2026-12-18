"""Experiment validation helpers for E1 (skeleton stability) and E2 (indicator sanity & train-only refs)."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Sequence

import numpy as np

from asdinsight.config import AppConfig, load_app_config
from asdinsight.data.splits import assert_no_subject_leakage
from asdinsight.features.pipeline import extract_behavioral_features_from_frames
from asdinsight.landmarks.skeleton import UPPER_BODY_JOINT_NAMES
from asdinsight.schemas import (
    E1FormatStabilityReport,
    E2IndicatorValidationReport,
    FeatureExtractionResult,
    FormatStabilityMetrics,
    NormalizedSampleRecord,
    SkeletonSourceFormat,
    UpperBodyJointName,
)

# Indicators constrained to [0.0, 1.0]
_UNIT_BOUNDED_INDICATORS: tuple[str, ...] = (
    "gaze_head__gaze_cone_ratio",
    "gaze_head__iris_available_ratio",
    "gaze_head__valid_face_frame_ratio",
    "motor_repetitive__wrist_spectral_peak_ratio",
    "motor_repetitive__elbow_spectral_peak_ratio",
    "motor_repetitive__head_spectral_peak_ratio",
    "motor_repetitive__valid_motion_frame_ratio",
    "posture_gesture__pointing_duration_ratio",
    "posture_gesture__valid_gesture_frame_ratio",
    "response_to_name__response_rate",
)

# Indicators strictly >= 0.0
_NON_NEGATIVE_INDICATORS: tuple[str, ...] = (
    "gaze_head__head_yaw_mean_abs_deg",
    "gaze_head__head_yaw_std_deg",
    "gaze_head__head_pitch_mean_abs_deg",
    "gaze_head__head_pitch_std_deg",
    "gaze_head__gaze_shift_rate_hz",
    "motor_repetitive__wrist_movement_energy",
    "motor_repetitive__elbow_movement_energy",
    "motor_repetitive__head_movement_energy",
    "motor_repetitive__wrist_autocorr_period_sec",
    "posture_gesture__pointing_count",
    "posture_gesture__waving_count",
    "posture_gesture__showing_count",
    "posture_gesture__total_gesture_count",
    "posture_gesture__gesture_rate_per_min",
    "posture_gesture__head_sway_rms",
    "response_to_name__mean_response_latency_sec",
    "response_to_name__min_response_latency_sec",
)


def evaluate_e1_skeleton_stability(
    records: Sequence[NormalizedSampleRecord],
    *,
    min_joint_availability: float = 0.50,
) -> E1FormatStabilityReport:
    """E1: Compare upper-body keypoint availability and temporal torso stability across formats."""
    by_format: dict[SkeletonSourceFormat, list[NormalizedSampleRecord]] = defaultdict(list)
    for rec in records:
        by_format[rec.source_format].append(rec)

    format_metrics: dict[SkeletonSourceFormat, FormatStabilityMetrics] = {}
    warnings: list[str] = []
    all_ok = True

    if not records:
        return E1FormatStabilityReport(
            total_samples=0,
            min_joint_availability_threshold=min_joint_availability,
            formats={},
            passed=False,
            warnings=["No dataset records supplied for E1 skeleton stability evaluation."],
        )

    for fmt, fmt_records in by_format.items():
        total_frames = 0
        interpolated_frames = 0
        joint_present_counts: dict[UpperBodyJointName, int] = {
            j: 0 for j in UPPER_BODY_JOINT_NAMES
        }
        sample_availabilities: list[float] = []
        low_avail_samples: list[str] = []
        torso_scales: list[float] = []

        for rec in fmt_records:
            rec_frame_ratios: list[float] = []
            for frame in rec.frames:
                total_frames += 1
                if frame.is_interpolated:
                    interpolated_frames += 1
                if frame.torso_scale is not None and math.isfinite(frame.torso_scale):
                    torso_scales.append(float(frame.torso_scale))
                if frame.upper_body is not None:
                    rec_frame_ratios.append(frame.upper_body.valid_joint_ratio)
                    for j_name in UPPER_BODY_JOINT_NAMES:
                        if frame.upper_body.joints.get(j_name) is not None:
                            joint_present_counts[j_name] += 1
                else:
                    rec_frame_ratios.append(0.0)

            sample_mean = float(np.mean(rec_frame_ratios)) if rec_frame_ratios else 0.0
            sample_availabilities.append(sample_mean)
            if sample_mean < min_joint_availability:
                low_avail_samples.append(rec.sample_id)

        mean_avail = float(np.mean(sample_availabilities)) if sample_availabilities else 0.0
        min_avail = float(min(sample_availabilities)) if sample_availabilities else 0.0
        interp_ratio = (interpolated_frames / float(total_frames)) if total_frames > 0 else 0.0
        per_joint_avail = {
            j_name: (count / float(total_frames) if total_frames > 0 else 0.0)
            for j_name, count in joint_present_counts.items()
        }

        torso_cv: float | None = None
        if len(torso_scales) >= 2:
            mean_scale = float(np.mean(torso_scales))
            if mean_scale > 1e-9:
                torso_cv = float(np.std(torso_scales, ddof=0) / mean_scale)

        if mean_avail < min_joint_availability:
            all_ok = False
            warnings.append(
                f"Format '{fmt}' mean joint availability ({mean_avail:.2f}) is below "
                f"threshold ({min_joint_availability:.2f})."
            )
        if low_avail_samples:
            warnings.append(
                f"Format '{fmt}' has {len(low_avail_samples)} sample(s) below "
                f"{min_joint_availability:.2f} availability."
            )

        format_metrics[fmt] = FormatStabilityMetrics(
            source_format=fmt,
            num_samples=len(fmt_records),
            num_frames=total_frames,
            mean_joint_availability=mean_avail,
            min_sample_joint_availability=min_avail,
            interpolated_frame_ratio=interp_ratio,
            torso_length_cv=torso_cv,
            per_joint_availability=per_joint_avail,
            low_availability_samples=low_avail_samples,
        )

    return E1FormatStabilityReport(
        total_samples=len(records),
        min_joint_availability_threshold=min_joint_availability,
        formats=format_metrics,
        passed=all_ok,
        warnings=warnings,
    )


def fit_train_only_indicator_references(
    train_results: Sequence[FeatureExtractionResult],
) -> dict[str, dict[str, float]]:
    """Compute reference quantiles strictly from training-participant feature results."""
    collected: dict[str, list[float]] = defaultdict(list)
    for res in train_results:
        if not res.success:
            continue
        for key, val in res.features.to_model_feature_dict().items():
            if val is not None and math.isfinite(val):
                collected[key].append(float(val))

    quantiles: dict[str, dict[str, float]] = {}
    for key, vals in sorted(collected.items()):
        arr = np.asarray(vals, dtype=np.float64)
        quantiles[key] = {
            "count": float(len(vals)),
            "q25": float(np.percentile(arr, 25)),
            "q50": float(np.percentile(arr, 50)),
            "q75": float(np.percentile(arr, 75)),
            "q90": float(np.percentile(arr, 90)),
        }
    return quantiles


def evaluate_e2_indicators(
    records: Sequence[NormalizedSampleRecord],
    *,
    train_indices: Sequence[int] | None = None,
    held_out_indices: Sequence[int] | None = None,
    app_config: AppConfig | None = None,
) -> tuple[list[FeatureExtractionResult], E2IndicatorValidationReport]:
    """E2: Compute behavioral indicators, verify sanity invariants, and fit train-only references."""
    cfg = app_config or load_app_config()

    # Guard against participant leakage whenever split indices are provided.
    if train_indices is not None and held_out_indices is not None:
        tr_subjs = {records[i].subject_id for i in train_indices}
        ho_subjs = {records[i].subject_id for i in held_out_indices}
        assert_no_subject_leakage(tr_subjs, ho_subjs, set())

    results: list[FeatureExtractionResult] = []
    sanity_failures: list[str] = []
    warnings: list[str] = []

    for rec in records:
        res = extract_behavioral_features_from_frames(
            frames=rec.frames,
            video_id=rec.sample_id,
            config=cfg,
            audio_cues=rec.audio_cues or None,
        )
        results.append(res)

        model_dict = res.features.to_model_feature_dict()
        if any(k.startswith("facial_affect__") for k in model_dict):
            sanity_failures.append(
                f"Sample '{rec.sample_id}': exploratory facial_affect leaked into model features."
            )

        all_flat = res.features.to_flat_dict(include_exploratory=True)
        for key, val in all_flat.items():
            if val is None:
                continue
            if not math.isfinite(val):
                sanity_failures.append(f"Sample '{rec.sample_id}': non-finite value in '{key}'.")
                continue
            if key in _UNIT_BOUNDED_INDICATORS and not (0.0 <= val <= 1.0 + 1e-9):
                sanity_failures.append(
                    f"Sample '{rec.sample_id}': unit-bounded '{key}' out of [0, 1] ({val})."
                )
            if key in _NON_NEGATIVE_INDICATORS and val < -1e-9:
                sanity_failures.append(
                    f"Sample '{rec.sample_id}': non-negative '{key}' is negative ({val})."
                )

    num_samples = len(records)
    num_success = sum(1 for r in results if r.success)

    # Compute missingness and domain summary statistics across extracted results
    all_keys: list[str] = sorted(
        {k for r in results for k in r.features.to_model_feature_dict().keys()}
    )
    missing_rates: dict[str, float] = {}
    domain_stats: dict[str, dict[str, float | None]] = {}

    for key in all_keys:
        vals = [r.features.to_model_feature_dict().get(key) for r in results]
        present = [float(v) for v in vals if v is not None]
        missing_rates[key] = (len(vals) - len(present)) / float(len(vals)) if vals else 1.0
        domain_stats[key] = {
            "mean": float(np.mean(present)) if present else None,
            "std": float(np.std(present, ddof=0)) if len(present) >= 2 else None,
            "min": float(min(present)) if present else None,
            "max": float(max(present)) if present else None,
        }

    # Fit threshold/reference quantiles strictly from training participants only.
    train_refs: dict[str, dict[str, float]] = {}
    train_subject_count = 0
    if train_indices is not None:
        train_results = [results[i] for i in train_indices]
        train_subject_count = len({records[i].subject_id for i in train_indices})
        train_refs = fit_train_only_indicator_references(train_results)
    else:
        warnings.append(
            "train_indices not provided; skipping train-only reference quantile fitting to prevent leakage."
        )

    if num_samples == 0:
        warnings.append("No records provided for E2 indicator validation.")

    report = E2IndicatorValidationReport(
        num_samples=num_samples,
        num_successful_extractions=num_success,
        missing_indicator_rates=missing_rates,
        domain_summary_stats=domain_stats,
        sanity_checks_passed=len(sanity_failures) == 0 and num_samples > 0,
        sanity_failures=sanity_failures,
        train_only_reference_quantiles=train_refs,
        train_subject_count=train_subject_count,
        warnings=warnings,
    )
    return results, report
