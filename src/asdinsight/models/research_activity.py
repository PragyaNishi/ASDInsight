"""Isolated, strictly non-diagnostic loader and predictor for the MMASD research activity model.

This module is intentionally decoupled from the ASD screening ModelBundle pipeline:
- It loads ONLY the approved MMASD 11-class motor activity-recognition artifact.
- It NEVER alters `model_loaded` or claims ASD screening/diagnostic capability.
- It validates manifest metadata, SHA-256 integrity, `non_diagnostic: true`, and feature schema
  strictly before deserializing the joblib file.
- It never exposes server filesystem paths in API responses.
"""

from __future__ import annotations

import hmac
import json
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from asdinsight.config import PROJECT_ROOT
from asdinsight.models.trainer import (
    ArtifactCompatibilityError,
    ArtifactIntegrityError,
    _compute_file_sha256,
)
from asdinsight.schemas import (
    BehavioralFeatures,
    ResearchActivityClassProbability,
    ResearchActivityEvaluationSummary,
    ResearchActivityInputQuality,
    ResearchActivityPredictionResponse,
    ResearchActivityProvenance,
    ResearchActivityStatusResponse,
    ResearchEvaluationClassMetric,
    ResearchEvaluationConfusionMatrix,
    ResearchEvaluationModelReport,
    ResearchEvaluationResponse,
)

APPROVED_RESEARCH_ACTIVITY_ARTIFACT_DIR = (
    PROJECT_ROOT / "artifacts" / "models" / "research_mmasd_activity_romp2d_110"
)
APPROVED_ARTIFACT_FILE = "research_model.joblib"
APPROVED_TASK_NAME = "mmasd_activity"
APPROVED_DATASET_SOURCE = "MMASD"
APPROVED_TARGET_VARIABLE = "activity_label"
APPROVED_MODALITY = "romp_2d"
APPROVED_MODEL_VERSION = "research-mmasd-romp2d-110-v1"
MIN_FINITE_FEATURE_RATIO = 0.50
SUPPORTED_SAVED_ANALYSIS_INPUT_TYPES: frozenset[str] = frozenset({"skeleton_json"})

INCOMPATIBLE_DOMAIN_VIDEO_UPLOAD_REASON = (
    "Incompatible domain: live 'video_upload' analyses use MediaPipe "
    "(auto torso-length normalization, 15 FPS subsampling, Pose 33 landmarks, and active face/iris modalities), "
    "which are NOT compatible with the MMASD ROMP 2D training distribution "
    "(shoulder_width normalization, assumed 30 FPS, SMPL-24 joints, zero face/iris/audio). "
    "Predictions are blocked until a compatible MediaPipe-native model is trained and validated."
)
AMBIGUOUS_PROVENANCE_REASON = (
    "Incompatible or unverified provenance: saved analysis input_type is missing or unrecognized; "
    "refusing to run the MMASD ROMP 2D research model without established input-domain compatibility."
)

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")

RESEARCH_ACTIVITY_DISCLAIMER = (
    "EXPERIMENTAL RESEARCH MODEL (NON-DIAGNOSTIC): This workflow runs an 11-class "
    "motor activity-recognition model trained on a small subset of MMASD (110 clips, "
    "31 participants, ROMP 2D skeletons). It does NOT detect, screen for, or diagnose "
    "Autism Spectrum Disorder (ASD), and an activity class must never be interpreted "
    "as evidence of autism."
)

RESEARCH_ACTIVITY_LIMITATIONS: list[str] = [
    "Trained on a small selected subset of MMASD (110 balanced clips across 31 participants, 10 clips per class).",
    "11-class motor activity recognition only; does NOT distinguish ASD from typically developing (TD) individuals.",
    "Observed out-of-fold Macro-F1 was 0.5122 vs. training Macro-F1 0.9956 (substantial overfitting gap of 0.4834).",
    "Preliminary ordinary participant-grouped CV only — NOT independently externally validated.",
    "2D skeleton landmarks omit face, iris, and audio modalities; cannot screen for or diagnose autism.",
]


class ActivityInputValidationError(ValueError):
    """Raised when input features for research activity recognition are invalid or incomplete."""


class ActivityArtifactMetadataError(ValueError):
    """Raised when manifest or serialized metadata fails research governance checks."""


@dataclass(frozen=True)
class ResearchActivityBundle:
    """In-memory validated MMASD experimental motor activity-recognition artifact."""

    estimator: Any
    feature_names: tuple[str, ...]
    classes: tuple[str, ...]
    provenance: ResearchActivityProvenance
    limitations: tuple[str, ...]


def format_activity_label(class_name: str) -> str:
    """Format an MMASD activity class token (e.g., 'arm_swing_as') for human display."""
    tokens = class_name.split("_")
    # Strip short trailing activity code suffix (e.g., _as, _mfs, _sac) when present.
    if len(tokens) > 1 and len(tokens[-1]) <= 3 and tokens[-1].isalpha():
        tokens = tokens[:-1]
    return " ".join(t.capitalize() for t in tokens) if tokens else class_name


def _validate_manifest(
    manifest: Any,
    *,
    expected_feature_schema_version: str,
) -> dict[str, Any]:
    if not isinstance(manifest, dict):
        raise ActivityArtifactMetadataError("Manifest JSON root must be an object.")

    required = {
        "artifact_file",
        "sha256",
        "task_name",
        "dataset_source",
        "target_variable",
        "split_strategy",
        "feature_schema_version",
        "non_diagnostic",
    }
    missing = sorted(required - set(manifest.keys()))
    if missing:
        raise ActivityArtifactMetadataError(f"Manifest missing required field(s): {missing}.")

    artifact_file = manifest["artifact_file"]
    if (
        not isinstance(artifact_file, str)
        or artifact_file != APPROVED_ARTIFACT_FILE
        or "/" in artifact_file
        or "\\" in artifact_file
        or ".." in artifact_file
    ):
        raise ActivityArtifactMetadataError(
            "Manifest artifact_file does not match the approved research artifact filename."
        )

    if manifest["non_diagnostic"] is not True:
        raise ActivityArtifactMetadataError(
            "Manifest must explicitly declare non_diagnostic=true."
        )

    if manifest["task_name"] != APPROVED_TASK_NAME:
        raise ActivityArtifactMetadataError(
            f"Unsupported research task '{manifest['task_name']}' (expected '{APPROVED_TASK_NAME}')."
        )

    if manifest["dataset_source"] != APPROVED_DATASET_SOURCE:
        raise ActivityArtifactMetadataError(
            f"Unsupported dataset_source '{manifest['dataset_source']}' (expected '{APPROVED_DATASET_SOURCE}')."
        )

    if manifest["target_variable"] != APPROVED_TARGET_VARIABLE:
        raise ActivityArtifactMetadataError(
            f"Unsupported target_variable '{manifest['target_variable']}' (expected '{APPROVED_TARGET_VARIABLE}')."
        )

    schema_ver = manifest["feature_schema_version"]
    if schema_ver != expected_feature_schema_version:
        raise ArtifactCompatibilityError(
            f"Feature schema mismatch: artifact={schema_ver}, runtime={expected_feature_schema_version}."
        )

    expected_sha = manifest["sha256"]
    if not isinstance(expected_sha, str) or not _SHA256_HEX_RE.match(expected_sha.lower()):
        raise ArtifactIntegrityError("Manifest SHA-256 checksum is missing or malformed.")

    return manifest


def _load_evaluation_summary(artifact_dir: Path, selected_model_fallback: str | None) -> ResearchActivityEvaluationSummary | None:
    eval_path = artifact_dir / "evaluation_results.json"
    if not eval_path.is_file():
        return None
    try:
        raw = json.loads(eval_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, dict):
        return None

    selected = raw.get("selected_model") or selected_model_fallback
    model_metrics = (raw.get("model_results") or {}).get(selected) if isinstance(raw.get("model_results"), dict) else None
    train_f1 = None
    cv_mean = None
    cv_std = None
    oof_f1 = None
    oof_bal_acc = None
    gap = None
    if isinstance(model_metrics, dict):
        train_f1 = float(model_metrics["training_macro_f1_mean"]) if model_metrics.get("training_macro_f1_mean") is not None else None
        cv_mean = float(model_metrics["cv_macro_f1_mean"]) if model_metrics.get("cv_macro_f1_mean") is not None else None
        cv_std = float(model_metrics["cv_macro_f1_std"]) if model_metrics.get("cv_macro_f1_std") is not None else None
        oof_f1 = float(model_metrics["oof_macro_f1"]) if model_metrics.get("oof_macro_f1") is not None else None
        oof_bal_acc = float(model_metrics["oof_balanced_accuracy"]) if model_metrics.get("oof_balanced_accuracy") is not None else None
        if train_f1 is not None and oof_f1 is not None:
            gap = round(train_f1 - oof_f1, 4)

    return ResearchActivityEvaluationSummary(
        selected_model=str(selected) if selected else None,
        num_valid_records=int(raw["num_valid_records"]) if raw.get("num_valid_records") is not None else None,
        num_participants=int(raw["num_participants"]) if raw.get("num_participants") is not None else None,
        num_classes=int(raw["num_classes"]) if raw.get("num_classes") is not None else None,
        training_macro_f1_mean=train_f1,
        cv_macro_f1_mean=cv_mean,
        cv_macro_f1_std=cv_std,
        oof_macro_f1=oof_f1,
        oof_balanced_accuracy=oof_bal_acc,
        overfitting_gap_macro_f1=gap,
        evaluation_note=str(raw["evaluation_note"]) if raw.get("evaluation_note") else None,
    )


def load_research_activity_bundle(
    artifact_dir: Path | None = None,
    *,
    expected_feature_schema_version: str = "1.0.0",
    _allow_custom_dir_for_testing: bool = False,
) -> ResearchActivityBundle:
    """Validate manifest, SHA-256, non_diagnostic flag, and schema before loading joblib."""
    approved_resolved = APPROVED_RESEARCH_ACTIVITY_ARTIFACT_DIR.resolve()
    target_dir = approved_resolved if artifact_dir is None else Path(artifact_dir).resolve()
    if not _allow_custom_dir_for_testing and target_dir != approved_resolved:
        raise ActivityArtifactMetadataError(
            "Refusing to load an unapproved research model artifact directory."
        )

    manifest_path = target_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError("Approved MMASD research manifest is not available.")

    try:
        manifest_raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ActivityArtifactMetadataError("Manifest JSON could not be parsed.") from exc

    manifest = _validate_manifest(
        manifest_raw,
        expected_feature_schema_version=expected_feature_schema_version,
    )
    model_path = (target_dir / APPROVED_ARTIFACT_FILE).resolve()
    if model_path.parent != target_dir or not model_path.is_file():
        raise FileNotFoundError("Approved MMASD research model artifact file is missing.")

    actual_sha = _compute_file_sha256(model_path).lower()
    expected_sha = str(manifest["sha256"]).lower()
    if not hmac.compare_digest(actual_sha, expected_sha):
        raise ArtifactIntegrityError(
            "SHA-256 integrity verification failed for MMASD research model artifact."
        )

    payload = joblib.load(model_path)
    if not isinstance(payload, dict):
        raise ActivityArtifactMetadataError("Loaded research artifact payload must be a dict.")
    for key in ("estimator", "feature_names", "classes", "metadata"):
        if key not in payload:
            raise ActivityArtifactMetadataError(f"Loaded research artifact missing key '{key}'.")

    estimator = payload["estimator"]
    if not (hasattr(estimator, "predict") and hasattr(estimator, "predict_proba")):
        raise ActivityArtifactMetadataError(
            "Loaded research estimator must implement predict() and predict_proba()."
        )

    feature_names = payload["feature_names"]
    classes = payload["classes"]
    metadata = payload["metadata"]
    if (
        not isinstance(feature_names, list)
        or not feature_names
        or not all(isinstance(n, str) and n for n in feature_names)
    ):
        raise ActivityArtifactMetadataError("Artifact feature_names must be a non-empty list of strings.")
    if (
        not isinstance(classes, list)
        or len(classes) != 11
        or not all(isinstance(c, str) and c for c in classes)
    ):
        raise ActivityArtifactMetadataError("Artifact classes must contain all 11 MMASD activity labels.")
    if not isinstance(metadata, dict):
        raise ActivityArtifactMetadataError("Artifact metadata must be a dictionary.")
    if metadata.get("task_name") != APPROVED_TASK_NAME or metadata.get("dataset_source") != APPROVED_DATASET_SOURCE:
        raise ActivityArtifactMetadataError("Artifact embedded metadata does not match manifest task/dataset.")
    if metadata.get("feature_schema_version") != expected_feature_schema_version:
        raise ArtifactCompatibilityError(
            "Artifact embedded feature_schema_version does not match runtime configuration."
        )
    if hasattr(estimator, "classes_") and len(estimator.classes_) != len(classes):
        raise ActivityArtifactMetadataError("Estimator class count does not match artifact class list.")
    if hasattr(estimator, "n_features_in_") and int(estimator.n_features_in_) != len(feature_names):
        raise ActivityArtifactMetadataError("Estimator expected feature count does not match feature_names.")

    selected_model = str(metadata.get("selected_model") or "random_forest")
    eval_summary = _load_evaluation_summary(target_dir, selected_model)
    modality = str(metadata.get("modality") or APPROVED_MODALITY)

    limitations = list(RESEARCH_ACTIVITY_LIMITATIONS)
    if isinstance(metadata.get("limitations"), list):
        for item in metadata["limitations"]:
            text = str(item).strip()
            if text and text not in limitations:
                limitations.append(text)

    provenance = ResearchActivityProvenance(
        task_name=APPROVED_TASK_NAME,
        dataset_source=APPROVED_DATASET_SOURCE,
        modality=modality,
        target_variable=APPROVED_TARGET_VARIABLE,
        model_name=selected_model,
        model_version=APPROVED_MODEL_VERSION,
        feature_schema_version=str(manifest["feature_schema_version"]),
        split_strategy=str(manifest["split_strategy"]),
        artifact_id=f"mmasd-act-{actual_sha[:12]}",
        artifact_sha256=actual_sha,
        non_diagnostic=True,
        experimental=True,
        evaluation_summary=eval_summary,
    )
    return ResearchActivityBundle(
        estimator=estimator,
        feature_names=tuple(feature_names),
        classes=tuple(classes),
        provenance=provenance,
        limitations=tuple(limitations),
    )


def try_load_research_activity_bundle(
    artifact_dir: Path | None = None,
    *,
    expected_feature_schema_version: str = "1.0.0",
    _allow_custom_dir_for_testing: bool = False,
) -> tuple[ResearchActivityBundle | None, ResearchActivityStatusResponse]:
    """Load the approved research bundle safely, returning an honest status object on failure."""
    try:
        bundle = load_research_activity_bundle(
            artifact_dir,
            expected_feature_schema_version=expected_feature_schema_version,
            _allow_custom_dir_for_testing=_allow_custom_dir_for_testing,
        )
        status = ResearchActivityStatusResponse(
            available=True,
            status="experimental_ready",
            status_message=(
                "MMASD experimental 11-class motor activity-recognition artifact verified "
                "(SHA-256 & schema checked). Strictly non-diagnostic research use only."
            ),
            asd_diagnostic_model_status="unavailable",
            classes=list(bundle.classes),
            expected_feature_names=list(bundle.feature_names),
            expected_feature_count=len(bundle.feature_names),
            provenance=bundle.provenance,
            limitations=list(bundle.limitations),
            disclaimer=RESEARCH_ACTIVITY_DISCLAIMER,
        )
        return bundle, status
    except FileNotFoundError:
        code, msg = (
            "artifact_missing",
            "Approved MMASD experimental activity-recognition artifact is not present locally.",
        )
    except ArtifactIntegrityError:
        code, msg = (
            "integrity_failed",
            "MMASD research artifact failed SHA-256 integrity verification and was refused.",
        )
    except ArtifactCompatibilityError:
        code, msg = (
            "incompatible_schema",
            "MMASD research artifact feature schema is incompatible with runtime configuration.",
        )
    except (ActivityArtifactMetadataError, Exception):
        code, msg = (
            "invalid_metadata",
            "MMASD research artifact failed governance metadata validation and was refused.",
        )

    return None, ResearchActivityStatusResponse(
        available=False,
        status=code,  # type: ignore[arg-type]
        status_message=msg,
        asd_diagnostic_model_status="unavailable",
        limitations=list(RESEARCH_ACTIVITY_LIMITATIONS),
        disclaimer=RESEARCH_ACTIVITY_DISCLAIMER,
    )


def validate_research_activity_domain_compatibility(
    input_type: str | None,
) -> tuple[bool, str | None]:
    """Validate trusted server-side analysis provenance against the MMASD ROMP 2D research model.

    Fail-closed policy:
    - ``"video_upload"`` is ALWAYS rejected because live MediaPipe video processing differs from
      MMASD ROMP 2D training in normalization, temporal sampling/FPS, landmark topology, and
      face/iris/audio availability.
    - ``"skeleton_json"`` is permitted for the pre-extracted skeleton research workflow.
    - Missing, empty, or unknown provenance values fail closed.
    """
    if input_type is None or not isinstance(input_type, str):
        return False, AMBIGUOUS_PROVENANCE_REASON
    cleaned = input_type.strip().lower()
    if cleaned == "video_upload":
        return False, INCOMPATIBLE_DOMAIN_VIDEO_UPLOAD_REASON
    if cleaned in SUPPORTED_SAVED_ANALYSIS_INPUT_TYPES:
        return True, None
    return False, AMBIGUOUS_PROVENANCE_REASON


def inspect_research_activity_features(
    bundle: ResearchActivityBundle,
    features: Mapping[str, float | None] | BehavioralFeatures | None,
    *,
    min_finite_ratio: float = MIN_FINITE_FEATURE_RATIO,
) -> dict[str, Any]:
    """Inspect a feature mapping against the approved MMASD 27-feature schema without fabricating values."""
    expected = bundle.feature_names
    if features is None:
        return {
            "row": np.full((1, len(expected)), np.nan, dtype=np.float64),
            "provided_count": 0,
            "finite_count": 0,
            "missing_names": list(expected),
            "invalid_keys": [],
            "exploratory_keys": [],
            "extra_keys": [],
            "kinematic_finite": 0,
            "finite_ratio": 0.0,
            "available_features": {name: None for name in expected},
            "eligible": False,
            "eligibility_reason": "No behavioral features were extracted for this analysis.",
        }

    if isinstance(features, BehavioralFeatures):
        raw_map: dict[str, float | None] = features.to_model_feature_dict()
    elif isinstance(features, Mapping):
        raw_map = dict(features)
    else:
        raise ActivityInputValidationError("Input features must be a mapping or BehavioralFeatures object.")

    exploratory_keys = sorted(k for k in raw_map if str(k).startswith("facial_affect__"))
    filtered = {k: v for k, v in raw_map.items() if not str(k).startswith("facial_affect__")}
    expected_set = set(expected)
    extra_keys = sorted(k for k in filtered if k not in expected_set)

    row = np.full((1, len(expected)), np.nan, dtype=np.float64)
    provided_count = 0
    finite_count = 0
    missing_names: list[str] = []
    invalid_keys: list[str] = []
    available_features: dict[str, float | None] = {}

    for idx, name in enumerate(expected):
        if name not in filtered:
            missing_names.append(name)
            available_features[name] = None
            continue
        provided_count += 1
        val = filtered[name]
        if val is None:
            missing_names.append(name)
            available_features[name] = None
            continue
        if isinstance(val, bool):
            invalid_keys.append(name)
            available_features[name] = None
            continue
        try:
            num = float(val)
        except (TypeError, ValueError):
            invalid_keys.append(name)
            available_features[name] = None
            continue
        if not math.isfinite(num):
            invalid_keys.append(name)
            available_features[name] = None
            continue
        row[0, idx] = num
        available_features[name] = round(num, 6)
        finite_count += 1

    finite_ratio = finite_count / float(len(expected)) if expected else 0.0
    kinematic_finite = sum(
        1
        for idx, name in enumerate(expected)
        if np.isfinite(row[0, idx])
        and (name.startswith("motor_repetitive__") or name.startswith("posture_gesture__"))
    )

    if invalid_keys:
        eligible = False
        reason = f"Non-finite or non-numeric value(s) in: {invalid_keys[:5]}."
    elif finite_count == 0:
        eligible = False
        reason = "No valid finite features matched the MMASD 27-feature schema."
    elif finite_ratio < min_finite_ratio:
        eligible = False
        reason = (
            f"Only {finite_count}/{len(expected)} ({finite_ratio:.2f}) finite features; "
            f"minimum required is {min_finite_ratio:.2f}."
        )
    elif kinematic_finite < 2:
        eligible = False
        reason = (
            f"Only {kinematic_finite} finite motor/gesture kinematic feature(s); "
            "minimum 2 required."
        )
    else:
        eligible = True
        imputed = len(expected) - finite_count
        if imputed == 0:
            reason = f"Eligible: all {len(expected)} expected features are finite."
        else:
            reason = (
                f"Eligible with caution: {finite_count}/{len(expected)} finite features "
                f"({imputed} missing will use training-set median imputation)."
            )

    return {
        "row": row,
        "provided_count": provided_count,
        "finite_count": finite_count,
        "missing_names": missing_names,
        "invalid_keys": invalid_keys,
        "exploratory_keys": exploratory_keys,
        "extra_keys": extra_keys,
        "kinematic_finite": kinematic_finite,
        "finite_ratio": finite_ratio,
        "available_features": available_features,
        "eligible": eligible,
        "eligibility_reason": reason,
    }


def predict_research_activity(
    bundle: ResearchActivityBundle,
    features: Mapping[str, float | None] | BehavioralFeatures,
    *,
    min_finite_ratio: float = MIN_FINITE_FEATURE_RATIO,
    source_input_type: str | None = None,
    require_verified_source_provenance: bool = False,
) -> ResearchActivityPredictionResponse:
    """Validate provenance + structured features and run the exact training sklearn Pipeline."""
    if require_verified_source_provenance or source_input_type is not None:
        domain_ok, domain_reason = validate_research_activity_domain_compatibility(source_input_type)
        if not domain_ok:
            raise ActivityInputValidationError(domain_reason or AMBIGUOUS_PROVENANCE_REASON)

    if isinstance(features, Mapping) and not features:
        raise ActivityInputValidationError("Feature payload is empty; no activity features provided.")

    info = inspect_research_activity_features(bundle, features, min_finite_ratio=min_finite_ratio)
    expected = bundle.feature_names
    warnings: list[str] = []
    if info["exploratory_keys"]:
        warnings.append(
            f"Excluded {len(info['exploratory_keys'])} exploratory facial_affect feature(s); "
            "they are not part of the MMASD model schema."
        )
    if info["extra_keys"]:
        warnings.append(
            f"Ignored {len(info['extra_keys'])} unrecognized feature key(s) outside the MMASD schema."
        )
    if info["invalid_keys"]:
        raise ActivityInputValidationError(
            f"Non-finite or non-numeric value(s) provided for feature(s): {info['invalid_keys'][:8]}."
        )
    if info["finite_count"] == 0:
        raise ActivityInputValidationError(
            "No valid finite features matched the MMASD 27-feature schema."
        )
    if info["finite_ratio"] < min_finite_ratio:
        raise ActivityInputValidationError(
            f"Insufficient feature coverage for activity prediction: "
            f"{info['finite_count']}/{len(expected)} ({info['finite_ratio']:.2f}) finite features; "
            f"minimum required is {min_finite_ratio:.2f}."
        )
    if info["kinematic_finite"] < 2:
        raise ActivityInputValidationError(
            "Insufficient motor/gesture kinematic features (minimum 2 finite "
            "motor_repetitive__* or posture_gesture__* features required)."
        )

    row = info["row"]
    provided_count = info["provided_count"]
    finite_count = info["finite_count"]
    missing_names = info["missing_names"]
    finite_ratio = info["finite_ratio"]

    # Run the exact saved sklearn Pipeline (median SimpleImputer -> RandomForestClassifier).
    proba = np.asarray(bundle.estimator.predict_proba(row)[0], dtype=float)
    raw_pred_idx = int(bundle.estimator.predict(row)[0])
    if raw_pred_idx < 0 or raw_pred_idx >= len(bundle.classes):
        raise ActivityArtifactMetadataError("Model returned an out-of-range class index.")
    if len(proba) != len(bundle.classes):
        raise ActivityArtifactMetadataError("Model probability vector length does not match class list.")

    # Sort probabilities descending while guaranteeing exact values from the estimator.
    class_probs = sorted(
        [
            ResearchActivityClassProbability(
                class_name=cls_name,
                display_label=format_activity_label(cls_name),
                probability=round(float(prob), 6),
            )
            for cls_name, prob in zip(bundle.classes, proba)
        ],
        key=lambda item: item.probability,
        reverse=True,
    )
    pred_class = bundle.classes[raw_pred_idx]
    pred_prob = float(proba[raw_pred_idx])
    imputed_count = len(expected) - finite_count

    if imputed_count > 0:
        warnings.append(
            f"{imputed_count} missing feature(s) were imputed using training-set medians; "
            "results are sensitive to missingness."
        )
    if source_input_type is None:
        warnings.append(
            "Direct feature submission has no server-verified ROMP 2D extraction provenance; "
            "do not submit features exported from live MediaPipe video uploads."
        )
    avail = info["available_features"]
    if (
        (avail.get("gaze_head__valid_face_frame_ratio") or 0.0) > 0.0
        or (avail.get("gaze_head__iris_available_ratio") or 0.0) > 0.0
    ):
        warnings.append(
            "Domain caution: input contains non-zero face/iris availability ratios, whereas "
            "all 110 MMASD ROMP 2D training clips had 0.0 for face, iris, and audio features."
        )
    warnings.append(
        "Preliminary experimental result: MMASD OOF Macro-F1 was 0.5122 vs. training "
        "Macro-F1 0.9956 (substantial overfitting gap). Not externally validated."
    )
    warnings.append(
        "Non-diagnostic output: activity classes represent structured motor tasks only "
        "and are NOT evidence of Autism Spectrum Disorder."
    )

    quality_status = "sufficient" if imputed_count == 0 else "partial_imputed"
    quality_note = (
        f"All {len(expected)} expected MMASD features supplied as finite values."
        if imputed_count == 0
        else (
            f"{finite_count}/{len(expected)} expected features finite; "
            f"{imputed_count} imputed via saved training-set SimpleImputer(strategy='median')."
        )
    )

    return ResearchActivityPredictionResponse(
        task="mmasd_experimental_motor_activity_recognition",
        non_diagnostic=True,
        experimental=True,
        asd_diagnostic_model_status="unavailable",
        predicted_class=pred_class,
        predicted_class_label=format_activity_label(pred_class),
        top_probability=round(pred_prob, 6),
        class_probabilities=class_probs,
        input_quality=ResearchActivityInputQuality(
            expected_feature_count=len(expected),
            provided_feature_count=provided_count,
            finite_feature_count=finite_count,
            missing_feature_count=len(missing_names),
            imputed_feature_count=imputed_count,
            finite_feature_ratio=round(finite_ratio, 4),
            missing_feature_names=missing_names,
            quality_status=quality_status,
            quality_note=quality_note,
        ),
        provenance=bundle.provenance,
        warnings=warnings,
        disclaimer=RESEARCH_ACTIVITY_DISCLAIMER,
    )


UNAVAILABLE_EVALUATION_ARTIFACTS: list[str] = [
    "Per-clip / per-participant out-of-fold prediction rows (required to audit individual misclassifications or subject-level error rates).",
    "Out-of-fold predicted class probabilities (required to compute multi-class ROC-AUC, PR-AUC / average precision, log-loss, Brier score, and calibration curves).",
    "Per-fold confusion matrices (only the aggregated 5-fold out-of-fold confusion matrix is saved).",
    "Independent external validation results on a separate cohort or recording environment.",
    "ASD-versus-typically-developing diagnostic evaluation metrics (no verified diagnostic labels exist locally).",
]


def _validate_and_derive_confusion_matrix(
    labels: Any,
    matrix: Any,
) -> tuple[ResearchEvaluationConfusionMatrix, list[ResearchEvaluationClassMetric], str]:
    """Validate a saved confusion matrix and mathematically derive exact per-class metrics."""
    if not isinstance(labels, list) or not isinstance(matrix, list) or not labels or not matrix:
        return (
            ResearchEvaluationConfusionMatrix(
                available=False,
                note=(
                    "Out-of-fold confusion matrix data is unavailable in evaluation_results.json. "
                    "To generate it, save out-of-fold y_true, y_pred, and class ordering during CV."
                ),
            ),
            [],
            "Unavailable: per-class precision, recall, and F1 require a saved out-of-fold confusion matrix or per-clip prediction file.",
        )

    n = len(labels)
    if (
        not all(isinstance(lbl, str) and lbl for lbl in labels)
        or len(matrix) != n
        or not all(isinstance(row, list) and len(row) == n for row in matrix)
    ):
        return (
            ResearchEvaluationConfusionMatrix(
                available=False,
                note="Saved confusion matrix dimensions do not match class labels; refused to display.",
            ),
            [],
            "Unavailable: saved confusion matrix failed shape validation.",
        )

    int_matrix: list[list[int]] = []
    total = 0
    for row in matrix:
        clean_row: list[int] = []
        for val in row:
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                return (
                    ResearchEvaluationConfusionMatrix(
                        available=False,
                        note="Saved confusion matrix contains non-integer or negative counts; refused to display.",
                    ),
                    [],
                    "Unavailable: saved confusion matrix failed count validation.",
                )
            clean_row.append(val)
            total += val
        int_matrix.append(clean_row)

    if total == 0:
        return (
            ResearchEvaluationConfusionMatrix(
                available=False,
                note="Saved confusion matrix sums to 0 samples; refused to display.",
            ),
            [],
            "Unavailable: confusion matrix contains zero evaluated samples.",
        )

    per_class: list[ResearchEvaluationClassMetric] = []
    for i, cls_name in enumerate(labels):
        tp = int_matrix[i][i]
        support = sum(int_matrix[i])
        pred_total = sum(int_matrix[k][i] for k in range(n))
        prec = (tp / pred_total) if pred_total > 0 else 0.0
        rec = (tp / support) if support > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class.append(
            ResearchEvaluationClassMetric(
                class_name=cls_name,
                display_label=format_activity_label(cls_name),
                support=support,
                predicted_count=pred_total,
                true_positives=tp,
                precision=round(prec, 6),
                recall=round(rec, 6),
                f1_score=round(f1, 6),
            )
        )

    cm_obj = ResearchEvaluationConfusionMatrix(
        available=True,
        labels=list(labels),
        display_labels=[format_activity_label(c) for c in labels],
        matrix=int_matrix,
        total_samples=total,
        note=(
            f"Genuine aggregated out-of-fold confusion matrix across {total} evaluated clips "
            "(rows = true activity label, columns = predicted activity label)."
        ),
    )
    source_note = (
        "Derived mathematically (zero_division=0) from the genuine saved out-of-fold confusion matrix "
        "in evaluation_results.json."
    )
    return cm_obj, per_class, source_note


def load_research_evaluation_report(
    artifact_dir: Path | None = None,
    *,
    expected_feature_schema_version: str = "1.0.0",
    _allow_custom_dir_for_testing: bool = False,
) -> ResearchEvaluationResponse:
    """Load verified offline evaluation data from the approved MMASD artifact without touching joblib."""
    approved_resolved = APPROVED_RESEARCH_ACTIVITY_ARTIFACT_DIR.resolve()
    target_dir = approved_resolved if artifact_dir is None else Path(artifact_dir).resolve()
    if not _allow_custom_dir_for_testing and target_dir != approved_resolved:
        return ResearchEvaluationResponse(
            available=False,
            status="invalid_metadata",
            status_message="Refusing to read evaluation data from an unapproved artifact directory.",
            unavailable_artifacts=list(UNAVAILABLE_EVALUATION_ARTIFACTS),
            limitations=list(RESEARCH_ACTIVITY_LIMITATIONS),
            disclaimer=RESEARCH_ACTIVITY_DISCLAIMER,
        )

    manifest_path = target_dir / "manifest.json"
    eval_path = target_dir / "evaluation_results.json"
    if not manifest_path.is_file() or not eval_path.is_file():
        return ResearchEvaluationResponse(
            available=False,
            status="evaluation_missing",
            status_message="Approved MMASD research evaluation results are not present locally.",
            unavailable_artifacts=list(UNAVAILABLE_EVALUATION_ARTIFACTS),
            limitations=list(RESEARCH_ACTIVITY_LIMITATIONS),
            disclaimer=RESEARCH_ACTIVITY_DISCLAIMER,
        )

    try:
        manifest_raw = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest = _validate_manifest(
            manifest_raw,
            expected_feature_schema_version=expected_feature_schema_version,
        )
    except ArtifactCompatibilityError:
        return ResearchEvaluationResponse(
            available=False,
            status="incompatible_schema",
            status_message="MMASD research evaluation schema version is incompatible with runtime config.",
            unavailable_artifacts=list(UNAVAILABLE_EVALUATION_ARTIFACTS),
            limitations=list(RESEARCH_ACTIVITY_LIMITATIONS),
            disclaimer=RESEARCH_ACTIVITY_DISCLAIMER,
        )
    except (OSError, json.JSONDecodeError, ActivityArtifactMetadataError, ArtifactIntegrityError):
        return ResearchEvaluationResponse(
            available=False,
            status="invalid_metadata",
            status_message="MMASD research manifest failed governance validation.",
            unavailable_artifacts=list(UNAVAILABLE_EVALUATION_ARTIFACTS),
            limitations=list(RESEARCH_ACTIVITY_LIMITATIONS),
            disclaimer=RESEARCH_ACTIVITY_DISCLAIMER,
        )

    try:
        ev = json.loads(eval_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ResearchEvaluationResponse(
            available=False,
            status="invalid_metadata",
            status_message="MMASD evaluation_results.json could not be parsed.",
            unavailable_artifacts=list(UNAVAILABLE_EVALUATION_ARTIFACTS),
            limitations=list(RESEARCH_ACTIVITY_LIMITATIONS),
            disclaimer=RESEARCH_ACTIVITY_DISCLAIMER,
        )

    if not isinstance(ev, dict):
        return ResearchEvaluationResponse(
            available=False,
            status="invalid_metadata",
            status_message="MMASD evaluation_results.json root must be a JSON object.",
            unavailable_artifacts=list(UNAVAILABLE_EVALUATION_ARTIFACTS),
            limitations=list(RESEARCH_ACTIVITY_LIMITATIONS),
            disclaimer=RESEARCH_ACTIVITY_DISCLAIMER,
        )

    selected_model = str(ev["selected_model"]) if ev.get("selected_model") else None
    raw_models = ev.get("model_results")
    models_list: list[ResearchEvaluationModelReport] = []
    if isinstance(raw_models, dict):
        for model_name, mr in raw_models.items():
            if not isinstance(mr, dict):
                continue
            train_f1 = float(mr["training_macro_f1_mean"]) if mr.get("training_macro_f1_mean") is not None else None
            cv_mean = float(mr["cv_macro_f1_mean"]) if mr.get("cv_macro_f1_mean") is not None else None
            cv_std = float(mr["cv_macro_f1_std"]) if mr.get("cv_macro_f1_std") is not None else None
            oof_f1 = float(mr["oof_macro_f1"]) if mr.get("oof_macro_f1") is not None else None
            oof_prec = float(mr["oof_macro_precision"]) if mr.get("oof_macro_precision") is not None else None
            oof_rec = float(mr["oof_macro_recall"]) if mr.get("oof_macro_recall") is not None else None
            oof_bal = float(mr["oof_balanced_accuracy"]) if mr.get("oof_balanced_accuracy") is not None else None
            gap = round(train_f1 - oof_f1, 4) if (train_f1 is not None and oof_f1 is not None) else None

            cm_obj, per_class, pc_source = _validate_and_derive_confusion_matrix(
                mr.get("confusion_matrix_labels"),
                mr.get("confusion_matrix"),
            )
            cv_f1_folds = [
                float(v) for v in (mr.get("cv_macro_f1_per_fold") or []) if isinstance(v, (int, float)) and not isinstance(v, bool)
            ]
            cv_bal_folds = [
                float(v) for v in (mr.get("cv_balanced_accuracy_per_fold") or []) if isinstance(v, (int, float)) and not isinstance(v, bool)
            ]
            invalid_folds = mr.get("invalid_folds")
            invalid_count = len(invalid_folds) if isinstance(invalid_folds, list) else 0

            models_list.append(
                ResearchEvaluationModelReport(
                    model_name=str(model_name),
                    is_selected=(str(model_name) == selected_model),
                    evaluation_scope=str(mr.get("evaluation_scope") or "validation_cv"),
                    training_macro_f1_mean=train_f1,
                    cv_macro_f1_mean=cv_mean,
                    cv_macro_f1_std=cv_std,
                    cv_macro_f1_per_fold=cv_f1_folds,
                    cv_balanced_accuracy_per_fold=cv_bal_folds,
                    oof_macro_f1=oof_f1,
                    oof_macro_precision=oof_prec,
                    oof_macro_recall=oof_rec,
                    oof_balanced_accuracy=oof_bal,
                    overfitting_gap_macro_f1=gap,
                    invalid_folds_count=invalid_count,
                    confusion_matrix=cm_obj,
                    per_class_metrics=per_class,
                    per_class_metrics_source=pc_source,
                )
            )

    # Sort with selected baseline first for convenient display.
    models_list.sort(key=lambda m: (not m.is_selected, -(m.oof_macro_f1 or 0.0), m.model_name))

    split_strategy = str(ev.get("split_strategy") or manifest["split_strategy"])
    grouping_var = "subject_id"
    if "group=" in split_strategy:
        parsed_grp = split_strategy.split("group=", 1)[1].split(")", 1)[0].strip()
        if re.match(r"^[A-Za-z0-9_]+$", parsed_grp):
            grouping_var = parsed_grp

    sha = str(manifest["sha256"]).lower()
    classes = [str(c) for c in (ev.get("classes") or [])]
    raw_clip_counts = ev.get("class_clip_counts")
    raw_part_counts = ev.get("class_participant_counts")
    limitations = list(RESEARCH_ACTIVITY_LIMITATIONS)
    if isinstance(ev.get("limitations"), list):
        for item in ev["limitations"]:
            text = str(item).strip()
            if text and text not in limitations:
                limitations.append(text)

    return ResearchEvaluationResponse(
        available=True,
        status="evaluation_ready",
        status_message=(
            "Loaded verified offline MMASD evaluation results from evaluation_results.json "
            "(ordinary participant-grouped CV; non-diagnostic)."
        ),
        asd_diagnostic_model_status="unavailable",
        task_name=APPROVED_TASK_NAME,
        dataset_source=APPROVED_DATASET_SOURCE,
        modality=str(ev.get("modality") or APPROVED_MODALITY),
        target_variable=APPROVED_TARGET_VARIABLE,
        num_clips=int(ev["num_valid_records"]) if ev.get("num_valid_records") is not None else None,
        num_participants=int(ev["num_participants"]) if ev.get("num_participants") is not None else None,
        num_classes=int(ev["num_classes"]) if ev.get("num_classes") is not None else (len(classes) or None),
        classes=classes,
        class_clip_counts={
            str(k): int(v) for k, v in raw_clip_counts.items() if isinstance(v, int) and not isinstance(v, bool)
        } if isinstance(raw_clip_counts, dict) else {},
        class_participant_counts={
            str(k): int(v) for k, v in raw_part_counts.items() if isinstance(v, int) and not isinstance(v, bool)
        } if isinstance(raw_part_counts, dict) else {},
        usable_feature_count=int(ev["usable_feature_count"]) if ev.get("usable_feature_count") is not None else None,
        split_strategy=split_strategy,
        grouping_variable=grouping_var,
        evaluation_note=str(ev["evaluation_note"]) if ev.get("evaluation_note") else None,
        feature_schema_version=str(ev.get("feature_schema_version") or manifest["feature_schema_version"]),
        artifact_id=f"mmasd-act-{sha[:12]}",
        artifact_sha256=sha,
        selected_model=selected_model,
        models=models_list,
        unavailable_artifacts=list(UNAVAILABLE_EVALUATION_ARTIFACTS),
        limitations=limitations,
        disclaimer=RESEARCH_ACTIVITY_DISCLAIMER,
    )
