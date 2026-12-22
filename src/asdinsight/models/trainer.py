"""Participant-level CV training, 1-SE model selection, bundle serialization, and screening prediction."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from asdinsight.config import (
    AppConfig,
    TrainingConfig,
    load_app_config,
    load_training_config,
)
from asdinsight.data.splits import (
    generate_group_kfold_splits,
    generate_loso_splits,
    make_participant_train_val_test_split,
)
from asdinsight.features.pipeline import extract_behavioral_features_from_frames
from asdinsight.models.augmentation import augment_training_records
from asdinsight.models.baselines import (
    MODEL_COMPLEXITY_RANKS,
    CalibrationSplitError,
    ParticipantGroupedCalibratedClassifier,
    build_baseline_estimator,
    extract_feature_matrix,
    predict_positive_proba,
)
from asdinsight.models.evaluation import (
    compute_evaluation_metrics,
    compute_subgroup_metrics,
    select_model_by_one_se_rule,
    tune_sensitivity_threshold,
)
from asdinsight.models.temporal import (
    TemporalCnnGruClassifier,
    TemporalStGcnAttentionClassifier,
    records_to_pose_sequences,
)
from asdinsight.schemas import (
    NON_DIAGNOSTIC_DISCLAIMER,
    BehavioralFeatures,
    FeatureExtractionResult,
    ModelCandidateResult,
    ModelSelectionReport,
    NormalizedSampleRecord,
    Prediction,
    TrainedModelMetadata,
)


class ArtifactIntegrityError(RuntimeError):
    """Raised when a model bundle fails SHA-256 integrity verification."""


class ArtifactCompatibilityError(ValueError):
    """Raised when a model bundle feature schema does not match runtime config."""


def _compute_file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(64 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass
class ModelBundle:
    """In-memory and serializable trained screening model bundle."""

    estimator: Any
    metadata: TrainedModelMetadata
    background_X: np.ndarray
    is_sequence_model: bool = False
    max_sequence_frames: int = 64


def _parse_binary_labels(records: Sequence[NormalizedSampleRecord]) -> tuple[list[int], np.ndarray]:
    valid_indices: list[int] = []
    labels: list[int] = []
    for idx, rec in enumerate(records):
        if rec.label is None:
            continue
        try:
            lbl = int(rec.label)
        except (TypeError, ValueError):
            continue
        if lbl in (0, 1):
            valid_indices.append(idx)
            labels.append(lbl)
    return valid_indices, np.asarray(labels, dtype=int)


def _extract_features_for_records(
    records: Sequence[NormalizedSampleRecord],
    app_config: AppConfig,
) -> list[FeatureExtractionResult]:
    return [
        extract_behavioral_features_from_frames(
            frames=rec.frames,
            video_id=rec.sample_id,
            config=app_config,
            audio_cues=rec.audio_cues or None,
        )
        for rec in records
    ]


def _build_candidate(
    model_name: str,
    training_cfg: TrainingConfig,
    *,
    calibrate: bool,
    calibration_cv: int,
) -> tuple[Any, bool]:
    """Instantiate either a tabular baseline or a temporal sequence candidate."""
    m_cfg = training_cfg.modeling
    seed = training_cfg.reproducibility.random_seed

    if model_name in (
        "logistic_regression",
        "random_forest",
        "svm_rbf",
        "extra_trees",
        "hist_gradient_boosting",
    ):
        base_pipe = build_baseline_estimator(
            model_name,  # type: ignore[arg-type]
            class_weight=m_cfg.class_weight,
            imputation_strategy=m_cfg.imputation_strategy,
            random_seed=seed,
            calibrate=False,
        )
        if calibrate:
            return (
                ParticipantGroupedCalibratedClassifier(
                    estimator=base_pipe,
                    method=m_cfg.calibration_method,
                    cv=calibration_cv,
                    random_seed=seed,
                ),
                False,
            )
        return base_pipe, False

    if model_name == "temporal_cnn_gru":
        return (
            TemporalCnnGruClassifier(
                backend=m_cfg.temporal_backend,
                random_seed=seed,
            ),
            True,
        )

    if model_name == "temporal_stgcn_attention":
        return (
            TemporalStGcnAttentionClassifier(
                backend=m_cfg.temporal_backend,
                random_seed=seed,
            ),
            True,
        )

    raise ValueError(f"Unsupported candidate model: {model_name}")


def _can_calibrate(y_train: np.ndarray, requested_cv: int) -> tuple[bool, int]:
    classes, counts = np.unique(y_train, return_counts=True)
    if len(classes) < 2:
        return False, 2
    min_count = int(np.min(counts))
    if min_count < 2:
        return False, 2
    return True, min(requested_cv, min_count)


def _score_primary_metric(metrics: Any, primary_metric: str) -> tuple[float | None, str | None]:
    """Return (score, invalid_reason) without mixing incomparable metrics across folds."""
    if primary_metric == "roc_auc":
        if metrics.roc_auc is None:
            return None, "Single-class validation fold; ROC AUC is undefined."
        return float(metrics.roc_auc), None
    if primary_metric == "average_precision":
        if metrics.average_precision is None:
            return None, "Single-class validation fold; average precision is undefined."
        return float(metrics.average_precision), None
    if primary_metric == "balanced_accuracy":
        return float(metrics.balanced_accuracy), None
    if primary_metric == "f1_score":
        return float(metrics.f1_score), None
    raise ValueError(f"Unsupported primary_metric: '{primary_metric}'")


def run_participant_cv_training(
    records: Sequence[NormalizedSampleRecord],
    *,
    feature_results: Sequence[FeatureExtractionResult] | None = None,
    training_config: TrainingConfig | None = None,
    app_config: AppConfig | None = None,
    model_version: str = "0.1.0-cv",
    included_domains: Sequence[str] | None = None,
    task_name: str = "unspecified_binary_research",
    dataset_source: str = "unspecified",
    target_variable: str = "label",
) -> ModelBundle:
    """Run participant-level CV training, validation threshold tuning, and 1-SE model selection."""
    t_cfg = training_config or load_training_config()
    a_cfg = app_config or load_app_config()
    m_cfg = t_cfg.modeling
    seed = t_cfg.reproducibility.random_seed

    valid_idx, y_all = _parse_binary_labels(records)
    if len(valid_idx) < 4 or len(np.unique(y_all)) < 2:
        raise ValueError(
            "Participant-level training requires at least 4 binary-labeled samples across both classes."
        )

    labeled_records = [records[i] for i in valid_idx]
    if feature_results is not None:
        labeled_features = [feature_results[i] for i in valid_idx]
    else:
        labeled_features = _extract_features_for_records(labeled_records, a_cfg)

    _, all_feature_names = extract_feature_matrix(labeled_features)
    excluded_domains = ["facial_affect"]
    if included_domains is not None:
        allowed_domains = set(included_domains) - {"facial_affect"}
        feature_names = [
            name for name in all_feature_names if name.split("__", 1)[0] in allowed_domains
        ]
        dropped_domains = sorted(
            {
                name.split("__", 1)[0]
                for name in all_feature_names
                if name.split("__", 1)[0] not in allowed_domains
            }
        )
        excluded_domains.extend(d for d in dropped_domains if d not in excluded_domains)
    else:
        feature_names = all_feature_names
    if not feature_names:
        raise ValueError("No usable non-exploratory behavioral features available for training.")

    if t_cfg.cross_validation.strategy == "leave_one_group_out":
        outer_splits = generate_loso_splits(labeled_records, group_by="subject_id")
    else:
        outer_splits = generate_group_kfold_splits(
            labeled_records,
            n_splits=t_cfg.cross_validation.n_splits,
            stratified=(t_cfg.cross_validation.strategy == "stratified_group_kfold"),
            random_seed=seed,
        )

    candidate_names = list(m_cfg.candidate_models)
    if m_cfg.enable_temporal_models:
        for seq_name in ("temporal_cnn_gru", "temporal_stgcn_attention"):
            if seq_name not in candidate_names:
                candidate_names.append(seq_name)

    candidate_results: list[ModelCandidateResult] = []

    for model_name in candidate_names:
        oof_probs = np.zeros(len(labeled_records), dtype=np.float64)
        oof_true = np.zeros(len(labeled_records), dtype=int)
        oof_filled = np.zeros(len(labeled_records), dtype=bool)
        fold_scores: list[float] = []
        invalid_folds: list[dict[str, str | int]] = []
        fold_thresholds: list[float] = []

        for fold_idx, split in enumerate(outer_splits):
            tr_idx = split.train_indices
            te_idx = split.test_indices
            tr_records = [labeled_records[i] for i in tr_idx]
            te_records = [labeled_records[i] for i in te_idx]
            y_te = y_all[te_idx]

            # Inner participant-level validation split for sensitivity threshold tuning ONLY.
            unique_tr_subjs = len({r.subject_id for r in tr_records})
            if unique_tr_subjs >= 2:
                inner_split = make_participant_train_val_test_split(
                    tr_records,
                    train_fraction=0.75,
                    val_fraction=0.0,
                    test_fraction=0.25,
                    random_seed=seed + fold_idx,
                )
                in_tr_local = inner_split.train_indices
                in_val_local = inner_split.test_indices
            else:
                in_tr_local = list(range(len(tr_records)))
                in_val_local = list(range(len(tr_records)))

            # Apply training-only pose-space augmentation strictly to inner-train records.
            aug_in_tr_records = augment_training_records(
                tr_records,
                in_tr_local,
                m_cfg.augmentation,
                eval_indices=(in_val_local if unique_tr_subjs >= 2 else None),
                random_seed=seed + fold_idx,
            )
            y_in_tr = np.asarray([int(r.label) for r in aug_in_tr_records], dtype=int)
            g_in_tr = [r.subject_id for r in aug_in_tr_records]
            aug_flags_in_tr = [bool(r.metadata.get("is_augmented")) for r in aug_in_tr_records]
            y_in_val = np.asarray([int(tr_records[i].label) for i in in_val_local], dtype=int)

            use_cal = m_cfg.calibrate_probabilities and not model_name.startswith("temporal_")
            if use_cal:
                subj_per_cls = {
                    int(c): len({g_in_tr[k] for k, yv in enumerate(y_in_tr) if yv == c})
                    for c in np.unique(y_in_tr)
                }
                if len(subj_per_cls) < 2 or min(subj_per_cls.values()) < 2:
                    raise CalibrationSplitError(
                        f"Fold {fold_idx} for '{model_name}' has insufficient independent training "
                        f"participants per class for participant-grouped calibration: {subj_per_cls}."
                    )
                cal_cv = min(m_cfg.calibration_cv, min(subj_per_cls.values()))
            else:
                cal_cv = m_cfg.calibration_cv

            est, is_seq = _build_candidate(
                model_name,
                t_cfg,
                calibrate=use_cal,
                calibration_cv=cal_cv,
            )

            if is_seq:
                x_in_tr = records_to_pose_sequences(
                    aug_in_tr_records, max_seq_len=m_cfg.max_sequence_frames
                )
                x_in_val = records_to_pose_sequences(
                    [tr_records[i] for i in in_val_local], max_seq_len=m_cfg.max_sequence_frames
                )
                x_te = records_to_pose_sequences(
                    te_records, max_seq_len=m_cfg.max_sequence_frames
                )
            else:
                if not m_cfg.augmentation.enabled or m_cfg.augmentation.copies_per_sample <= 0:
                    aug_feats = [labeled_features[tr_idx[i]] for i in in_tr_local]
                else:
                    aug_feats = _extract_features_for_records(aug_in_tr_records, a_cfg)
                x_in_tr, _ = extract_feature_matrix(aug_feats, feature_names=feature_names)
                x_in_val, _ = extract_feature_matrix(
                    [labeled_features[tr_idx[i]] for i in in_val_local],
                    feature_names=feature_names,
                )
                x_te, _ = extract_feature_matrix(
                    [labeled_features[i] for i in te_idx],
                    feature_names=feature_names,
                )

            if isinstance(est, ParticipantGroupedCalibratedClassifier):
                est.fit(x_in_tr, y_in_tr, groups=g_in_tr, is_augmented=aug_flags_in_tr)
            else:
                est.fit(x_in_tr, y_in_tr)
            val_probs = predict_positive_proba(est, x_in_val)
            tuned_thr = tune_sensitivity_threshold(
                y_in_val,
                val_probs,
                target_sensitivity=m_cfg.threshold_tuning.target_sensitivity,
                min_specificity=m_cfg.threshold_tuning.min_specificity,
            )
            fold_thresholds.append(tuned_thr)

            # Evaluate on untouched outer test fold
            te_probs = predict_positive_proba(est, x_te)
            oof_probs[te_idx] = te_probs
            oof_true[te_idx] = y_te
            oof_filled[te_idx] = True

            fold_metrics = compute_evaluation_metrics(
                y_te,
                te_probs,
                threshold=tuned_thr,
                bootstrap_samples=0,
                random_seed=seed,
                evaluation_scope="validation_cv",
            )
            f_score, invalid_reason = _score_primary_metric(fold_metrics, m_cfg.primary_metric)
            if f_score is None:
                invalid_folds.append(
                    {"fold_index": fold_idx, "reason": invalid_reason or "invalid_fold"}
                )
            else:
                fold_scores.append(f_score)

        if not fold_scores:
            raise ValueError(
                f"Model '{model_name}' had zero valid CV folds for metric '{m_cfg.primary_metric}': {invalid_folds}"
            )

        median_thr = float(np.median(fold_thresholds)) if fold_thresholds else 0.50
        eval_mask = oof_filled
        oof_metrics = compute_evaluation_metrics(
            oof_true[eval_mask],
            oof_probs[eval_mask],
            threshold=median_thr,
            bootstrap_samples=m_cfg.selection.bootstrap_samples,
            confidence_level=m_cfg.selection.bootstrap_confidence_level,
            random_seed=seed,
            evaluation_scope="validation_cv",
        )
        subgroup_list = compute_subgroup_metrics(
            labeled_records,
            list(np.flatnonzero(eval_mask)),
            oof_true[eval_mask],
            oof_probs[eval_mask],
            threshold=median_thr,
            subgroup_column="dataset_source",
            bootstrap_samples=0,
        )

        mean_cv = float(np.mean(fold_scores))
        std_cv = float(np.std(fold_scores, ddof=1)) if len(fold_scores) >= 2 else 0.0
        se_cv = (
            float(std_cv / np.sqrt(len(fold_scores)))
            if len(fold_scores) >= 2
            else 0.0
        )

        candidate_results.append(
            ModelCandidateResult(
                model_name=model_name,
                complexity_rank=MODEL_COMPLEXITY_RANKS.get(model_name, 5),
                cv_primary_scores=[float(s) for s in fold_scores],
                invalid_folds=invalid_folds,
                mean_cv_score=mean_cv,
                std_cv_score=std_cv,
                se_cv_score=se_cv,
                tuned_threshold=median_thr,
                oof_metrics=oof_metrics,
                subgroup_metrics=subgroup_list,
            )
        )

    selection_report = select_model_by_one_se_rule(
        candidate_results,
        primary_metric=m_cfg.primary_metric,
        selection_rule=m_cfg.selection.rule,
    )

    # Final refit of selected parsimonious model on full training records + held-out inner val threshold
    selected_name = selection_report.selected_model_name
    selected_candidate = next(c for c in candidate_results if c.model_name == selected_name)

    full_aug_records = augment_training_records(
        labeled_records,
        list(range(len(labeled_records))),
        m_cfg.augmentation,
        random_seed=seed,
    )
    y_full = np.asarray([int(r.label) for r in full_aug_records], dtype=int)
    g_full = [r.subject_id for r in full_aug_records]
    aug_flags_full = [bool(r.metadata.get("is_augmented")) for r in full_aug_records]
    cal_ok, cal_cv = _can_calibrate(y_full, m_cfg.calibration_cv)
    final_use_cal = m_cfg.calibrate_probabilities and cal_ok and not selected_name.startswith("temporal_")
    final_est, final_is_seq = _build_candidate(
        selected_name,
        t_cfg,
        calibrate=final_use_cal,
        calibration_cv=cal_cv,
    )

    bg_X, _ = extract_feature_matrix(labeled_features, feature_names=feature_names)
    if final_is_seq:
        x_full = records_to_pose_sequences(
            full_aug_records, max_seq_len=m_cfg.max_sequence_frames
        )
    else:
        if not m_cfg.augmentation.enabled or m_cfg.augmentation.copies_per_sample <= 0:
            full_feats = labeled_features
        else:
            full_feats = _extract_features_for_records(full_aug_records, a_cfg)
        x_full, _ = extract_feature_matrix(full_feats, feature_names=feature_names)

    if isinstance(final_est, ParticipantGroupedCalibratedClassifier):
        final_est.fit(x_full, y_full, groups=g_full, is_augmented=aug_flags_full)
    else:
        final_est.fit(x_full, y_full)

    metadata = TrainedModelMetadata(
        model_version=model_version,
        model_name=selected_name,
        feature_schema_version=a_cfg.features.schema_version,
        feature_names=feature_names,
        excluded_domains=excluded_domains,
        decision_threshold=selected_candidate.tuned_threshold,
        is_calibrated=isinstance(final_est, ParticipantGroupedCalibratedClassifier),
        task_name=task_name,
        dataset_source=dataset_source,
        target_variable=target_variable,
        split_strategy=t_cfg.cross_validation.strategy,
        training_config_snapshot=t_cfg.model_dump(mode="json"),
        evaluation_summary={
            "evaluation_scope": "validation_cv",
            "primary_metric": m_cfg.primary_metric,
            "mean_cv_score": selected_candidate.mean_cv_score,
            "std_cv_score": selected_candidate.std_cv_score,
            "se_cv_score": selected_candidate.se_cv_score,
            "invalid_folds": selected_candidate.invalid_folds,
        },
        selection_report=selection_report,
        disclaimer=NON_DIAGNOSTIC_DISCLAIMER,
    )
    return ModelBundle(
        estimator=final_est,
        metadata=metadata,
        background_X=bg_X[: m_cfg.explainability.kernel_background_samples],
        is_sequence_model=final_is_seq,
        max_sequence_frames=m_cfg.max_sequence_frames,
    )


def save_model_bundle(
    bundle: ModelBundle,
    output_dir: Path | str,
    *,
    overwrite: bool = False,
) -> Path:
    """Persist a trained ModelBundle, SHA-256 manifest, and metadata JSON with overwrite protection."""
    out_path = Path(output_dir)
    bundle_file = out_path / "model_bundle.joblib"
    if bundle_file.exists() and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite existing model artifact '{bundle_file}'. "
            "Pass overwrite=True or choose a new versioned output directory."
        )
    out_path.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, bundle_file)
    sha256 = _compute_file_sha256(bundle_file)

    updated_meta = bundle.metadata.model_copy(update={"artifact_sha256": sha256})
    bundle.metadata = updated_meta
    (out_path / "metadata.json").write_text(
        updated_meta.model_dump_json(indent=2),
        encoding="utf-8",
    )
    (out_path / "manifest.json").write_text(
        json.dumps(
            {
                "artifact_file": bundle_file.name,
                "sha256": sha256,
                "model_version": updated_meta.model_version,
                "model_name": updated_meta.model_name,
                "task_name": updated_meta.task_name,
                "dataset_source": updated_meta.dataset_source,
                "target_variable": updated_meta.target_variable,
                "split_strategy": updated_meta.split_strategy,
                "feature_schema_version": updated_meta.feature_schema_version,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out_path


def load_model_bundle(
    bundle_dir: Path | str,
    *,
    expected_feature_schema_version: str | None = None,
    verify_checksum: bool = True,
    allow_untrusted_no_checksum: bool = False,
) -> ModelBundle:
    """Verify SHA-256 integrity BEFORE unpickling and validate feature_schema_version."""
    b_dir = Path(bundle_dir)
    bundle_file = b_dir / "model_bundle.joblib"
    if not bundle_file.exists():
        raise FileNotFoundError(f"Model bundle not found: {bundle_file}")

    manifest_file = b_dir / "manifest.json"
    if verify_checksum:
        if manifest_file.exists():
            try:
                manifest = json.loads(manifest_file.read_text(encoding="utf-8"))
                expected_sha = str(manifest["sha256"])
            except (json.JSONDecodeError, KeyError, TypeError) as exc:
                raise ArtifactIntegrityError(
                    f"Invalid manifest.json for artifact '{b_dir}': {exc}"
                ) from exc
            actual_sha = _compute_file_sha256(bundle_file)
            if actual_sha != expected_sha:
                raise ArtifactIntegrityError(
                    f"Artifact integrity check failed for '{bundle_file}': "
                    f"expected SHA-256 {expected_sha}, got {actual_sha}."
                )
        elif not allow_untrusted_no_checksum:
            raise ArtifactIntegrityError(
                f"Refusing to load untrusted joblib artifact '{bundle_file}' without manifest.json SHA-256 checksum."
            )

    bundle = joblib.load(bundle_file)
    if not isinstance(bundle, ModelBundle):
        raise TypeError("Loaded artifact is not a valid ModelBundle instance.")

    if (
        expected_feature_schema_version is not None
        and bundle.metadata.feature_schema_version != expected_feature_schema_version
    ):
        raise ArtifactCompatibilityError(
            f"Model feature_schema_version '{bundle.metadata.feature_schema_version}' is "
            f"incompatible with runtime schema '{expected_feature_schema_version}'."
        )
    return bundle


def predict_screening_indicator(
    bundle: ModelBundle,
    sample: BehavioralFeatures | FeatureExtractionResult | NormalizedSampleRecord,
    *,
    app_config: AppConfig | None = None,
) -> Prediction:
    """Produce a calibrated non-diagnostic screening Prediction with missingness/OOD gating."""
    cfg = app_config or load_app_config()
    inf_cfg = cfg.inference

    if isinstance(sample, NormalizedSampleRecord):
        video_id = sample.sample_id
        if bundle.is_sequence_model:
            if not sample.frames:
                return Prediction(
                    video_id=video_id,
                    model_version=bundle.metadata.model_version,
                    feature_schema_version=bundle.metadata.feature_schema_version,
                    screening_score=None,
                    indicator_tier="insufficient_quality",
                    confidence=0.0,
                    is_calibrated=bundle.metadata.is_calibrated,
                    ood_warnings=["No landmark frames available for sequence prediction."],
                    disclaimer=NON_DIAGNOSTIC_DISCLAIMER,
                )
            x_seq = records_to_pose_sequences([sample], max_seq_len=bundle.max_sequence_frames)
            score = float(np.clip(predict_positive_proba(bundle.estimator, x_seq)[0], 0.0, 1.0))
            ood_warnings: list[str] = []
        else:
            feat_res = extract_behavioral_features_from_frames(
                sample.frames, video_id=video_id, config=cfg, audio_cues=sample.audio_cues or None
            )
            return predict_screening_indicator(bundle, feat_res, app_config=cfg)
    else:
        feats = sample.features if isinstance(sample, FeatureExtractionResult) else sample
        feat_ok = sample.success if isinstance(sample, FeatureExtractionResult) else True
        video_id = feats.video_id

        if not feat_ok or feats.missing_feature_ratio > inf_cfg.max_missing_feature_ratio:
            return Prediction(
                video_id=video_id,
                model_version=bundle.metadata.model_version,
                feature_schema_version=bundle.metadata.feature_schema_version,
                screening_score=None,
                indicator_tier="insufficient_quality",
                confidence=0.0,
                is_calibrated=bundle.metadata.is_calibrated,
                ood_warnings=[
                    f"Missing feature ratio ({feats.missing_feature_ratio:.2f}) exceeds "
                    f"threshold ({inf_cfg.max_missing_feature_ratio:.2f}) or extraction failed."
                ],
                disclaimer=NON_DIAGNOSTIC_DISCLAIMER,
            )

        x_mat, _ = extract_feature_matrix([feats], feature_names=bundle.metadata.feature_names)
        score = float(np.clip(predict_positive_proba(bundle.estimator, x_mat)[0], 0.0, 1.0))
        ood_warnings = []
        if len(bundle.background_X) >= 3:
            for col_idx, fname in enumerate(bundle.metadata.feature_names):
                val = x_mat[0, col_idx]
                col = bundle.background_X[:, col_idx]
                finite = col[np.isfinite(col)]
                if np.isfinite(val) and finite.size >= 3:
                    std = float(np.std(finite))
                    mean = float(np.mean(finite))
                    if std > 1e-8 and abs(val - mean) > 4.0 * std:
                        ood_warnings.append(
                            f"Feature '{fname}' ({val:.2f}) lies >4 SD outside reference range."
                        )

    # Map screening score into non-diagnostic indicator tiers around inconclusive band & threshold.
    thr = bundle.metadata.decision_threshold
    low_b = min(inf_cfg.inconclusive_low_threshold, thr)
    high_b = max(inf_cfg.inconclusive_high_threshold, thr)
    if low_b <= score <= high_b and abs(score - thr) <= 0.10:
        tier = "inconclusive"
    elif score < low_b:
        tier = "low"
    elif score < thr:
        tier = "moderate"
    else:
        tier = "elevated"

    confidence = float(np.clip(abs(score - thr) / max(thr, 1.0 - thr, 1e-6), 0.0, 1.0))

    return Prediction(
        video_id=video_id,
        model_version=bundle.metadata.model_version,
        feature_schema_version=bundle.metadata.feature_schema_version,
        screening_score=score,
        indicator_tier=tier,  # type: ignore[arg-type]
        confidence=confidence,
        is_calibrated=bundle.metadata.is_calibrated,
        ood_warnings=ood_warnings,
        disclaimer=NON_DIAGNOSTIC_DISCLAIMER,
    )
