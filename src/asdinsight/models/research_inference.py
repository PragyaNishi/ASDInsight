"""Isolated, checksum-verified offline research-model registry & inference service (Task 21).

STRICT ARCHITECTURE & GOVERNANCE BOUNDARIES:
- Workflow A (Offline Motor Activity Research):
    Compatible ROMP2D skeleton input -> exact training preprocessing -> verified local model ->
    non-diagnostic 11-class motor activity prediction (calibrated RF vs. raw SVM decision margins).
- Workflow B (Live / Uploaded Video Analysis):
    MediaPipe Pose 33 extraction -> QA & measurements ONLY. Live MediaPipe activity classification
    remains UNAVAILABLE until a compatible target-domain model is trained and validated.
- ZERO modifications to `/api/v1/health` (`model_loaded: false`, `model_version: null`).
- ZERO arbitrary user-supplied model paths; loads ONLY hardcoded, SHA-256-verified artifacts.
- ZERO raw participant IDs, clip filenames, session IDs, or server filesystem paths in responses.
- Fresh-clone safe: gracefully reports `artifact_missing` / `dataset_unavailable` if optional
  git-ignored files are absent, never crashing application startup.
"""

from __future__ import annotations

import hashlib
import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
from pydantic import BaseModel, ConfigDict, Field
from scipy.special import softmax

from asdinsight.config import PROJECT_ROOT
from asdinsight.data.temporal_mmasd import (
    CANONICAL_JOINT_NAMES,
    PreprocessConfig,
    TemporalSequenceRecord,
    preprocess_temporal_sequence,
    summarize_for_classical_baseline,
)
from asdinsight.features.pose_activity_v2_experiment import MMASD_11_CLASSES
from asdinsight.models.backend_completion_experiments import (
    _sanitize,
    extract_coordination_rhythm_features,
)
from asdinsight.models.research_activity import (
    APPROVED_RESEARCH_ACTIVITY_ARTIFACT_DIR,
    format_activity_label,
)
from asdinsight.models.task18_targeted_optimization import extract_sac_dr_refinement_features
from asdinsight.models.trainer import ArtifactIntegrityError, _compute_file_sha256

TEMPORAL_DATASET_DIR = PROJECT_ROOT / "artifacts" / "datasets" / "mmasd_romp2d_temporal_v1"
DEFAULT_ABSTENTION_THRESHOLD = 0.55

SUPPORTED_OFFLINE_MODELS_SCHEMA = "offline_research_inference_v1"
NON_DIAGNOSTIC_ACTIVITY_DISCLAIMER = (
    "RESEARCH MODEL ONLY (NON-DIAGNOSTIC): Offline 11-class motor activity recognition trained on "
    "MMASD ROMP2D (SMPL-24) skeletons. Does NOT screen for or diagnose Autism Spectrum Disorder "
    "(ASD), and is NOT validated or compatible with live MediaPipe video uploads."
)
EXPECTED_V1_SHA256 = "855c67cf5dc2457fd3d8cacecbfa8dd068798a9caa47458f933b2143f782f4b5"
EXPECTED_STAGE14D_SHA256 = "e8a202c6d123bf7fe4033229200990d0359fd28507199f4e0ba11be4c790efb7"


class ResearchModelError(ValueError):
    """Domain, schema, or input validation error (maps to HTTP 422)."""


class ResearchModelUnavailableError(RuntimeError):
    """Trusted model artifact or offline dataset unavailable/corrupted (maps to HTTP 503)."""


@dataclass(frozen=True)
class ResearchModelSpec:
    model_id: str
    display_name: str
    version: str
    role: Literal[
        "leading_offline_classifier",
        "calibrated_offline_candidate",
        "historical_benchmark",
        "legacy_v1_workflow",
        "cross_domain_representation",
        "live_mediapipe_reserved",
    ]
    input_domain: Literal["romp2d_smpl24", "romp2d_legacy_27", "common12_cross_domain", "mediapipe_pose33_video"]
    feature_schema: str
    feature_count: int
    required_preprocessing: str
    artifact_rel_path: str | None
    checksum_manifest_rel_path: str | None
    expected_sha256: str | None
    supports_offline_predict: bool
    calibrated: bool
    calibration_method: str | None
    mediapipe_compatible: bool
    romp2d_offline_only: bool
    evaluation_metrics: dict[str, Any]
    limitations: tuple[str, ...]


RESEARCH_MODEL_SPECS: tuple[ResearchModelSpec, ...] = (
    ResearchModelSpec(
        model_id="task18_targeted_sac_disc_svm",
        display_name="Task 18 Optimized RBF-SVM (255 features)",
        version="task18-romp2d-svm255-v1",
        role="leading_offline_classifier",
        input_domain="romp2d_smpl24",
        feature_schema="mmasd_romp2d_summary215_coordrhythm28_sacref12_v1",
        feature_count=255,
        required_preprocessing="pelvis_center + P75_2D_torso_scale + resample_T64 + summary215 + coordrhythm28 + sacref12 + VarianceThreshold + StandardScaler",
        artifact_rel_path="artifacts/models/research_mmasd_targeted_optimization_v1/fullcohort_targeted_sac_disc_svm_romp2d_ONLY.joblib",
        checksum_manifest_rel_path="artifacts/models/research_mmasd_targeted_optimization_v1/checksums_sha256.json",
        expected_sha256=None,
        supports_offline_predict=True,
        calibrated=False,
        calibration_method=None,
        mediapipe_compatible=False,
        romp2d_offline_only=True,
        evaluation_metrics={
            "partition_scheme": "8 distinct 3-fold StratifiedGroupKFold (CTRL-5 + SENS-3)",
            "ctrl5_macro_f1": 0.7957,
            "ctrl5_macro_f1_std": 0.0076,
            "ctrl5_balanced_acc": 0.7812,
            "ctrl5_gap": 0.1808,
            "ctrl5_sac_f1": 0.5502,
            "all8_macro_f1": 0.7969,
            "all8_dr_to_sac_fp": 35.12,
        },
        limitations=(
            "Offline MMASD ROMP2D only — NOT compatible with live MediaPipe video uploads.",
            "SVM decision scores are NOT calibrated probabilities; use calibrated RF for probability/abstention estimates.",
            "Same 32-participant MMASD cohort — NOT independent external validation.",
            "Sing-and-clap F1 (0.5502) remains below aspirational 0.65 without hand-shape/audio cues.",
        ),
    ),
    ResearchModelSpec(
        model_id="task17_rf_reg_ext243_tempscaled",
        display_name="Task 17 Calibrated Random Forest (243 features)",
        version="task17-romp2d-rf243-ts-v1",
        role="calibrated_offline_candidate",
        input_domain="romp2d_smpl24",
        feature_schema="mmasd_romp2d_summary215_plus_coordrhythm28_v1",
        feature_count=243,
        required_preprocessing="pelvis_center + P75_2D_torso_scale + resample_T64 + summary215 + coordrhythm28 + TempScale(T=0.6387)",
        artifact_rel_path="artifacts/models/research_mmasd_final_validation_v1/final_fullcohort_rf_reg_ext243_tempscaled_romp2d_ONLY.joblib",
        checksum_manifest_rel_path="artifacts/models/research_mmasd_final_validation_v1/checksums_sha256.json",
        expected_sha256=None,
        supports_offline_predict=True,
        calibrated=True,
        calibration_method="temperature_scaling_inner_oof_median",
        mediapipe_compatible=False,
        romp2d_offline_only=True,
        evaluation_metrics={
            "partition_scheme": "5 distinct 3-fold StratifiedGroupKFold (CTRL-5)",
            "brier_score": 0.3076,
            "nll": 0.7485,
            "ece_10bin": 0.0419,
            "temperature_T_median": 0.6387,
            "selective_acc_at_85pct_cov": 0.8593,
            "baseline_acc_100pct_cov": 0.8010,
        },
        limitations=(
            "Offline MMASD ROMP2D only — calibration metrics apply ONLY to this RF on ROMP2D, never to MediaPipe or SVM.",
            "Same 32-participant MMASD cohort — NOT independent external validation.",
        ),
    ),
    ResearchModelSpec(
        model_id="task17_svm_reg_ext243_bal",
        display_name="Task 17 Balanced RBF-SVM (243 features)",
        version="task17-romp2d-svm243-bal-v1",
        role="historical_benchmark",
        input_domain="romp2d_smpl24",
        feature_schema="mmasd_romp2d_summary215_plus_coordrhythm28_v1",
        feature_count=243,
        required_preprocessing="pelvis_center + P75_2D_torso_scale + resample_T64 + summary215 + coordrhythm28 + VarianceThreshold + StandardScaler",
        artifact_rel_path="artifacts/models/research_mmasd_final_validation_v1/final_fullcohort_svm_reg_ext243_bal_romp2d_ONLY.joblib",
        checksum_manifest_rel_path="artifacts/models/research_mmasd_final_validation_v1/checksums_sha256.json",
        expected_sha256=None,
        supports_offline_predict=True,
        calibrated=False,
        calibration_method=None,
        mediapipe_compatible=False,
        romp2d_offline_only=True,
        evaluation_metrics={
            "partition_scheme": "5 distinct 3-fold StratifiedGroupKFold (CTRL-5)",
            "ctrl5_macro_f1": 0.7860,
            "ctrl5_balanced_acc": 0.7839,
            "ctrl5_gap": 0.1834,
            "ctrl5_dr_to_sac_fp": 71.4,
        },
        limitations=(
            "Historical benchmark superseded by Task 18 for lower dr->sac false positives (71.4 -> 36.6).",
            "Uncalibrated SVM decision margins; offline MMASD ROMP2D only.",
        ),
    ),
    ResearchModelSpec(
        model_id="stage14d_svm_reg_ext243",
        display_name="Stage 14D Candidate RBF-SVM (243 features)",
        version="stage14d-romp2d-svm243-v1",
        role="historical_benchmark",
        input_domain="romp2d_smpl24",
        feature_schema="mmasd_romp2d_summary215_plus_coordrhythm28_v1",
        feature_count=243,
        required_preprocessing="pelvis_center + P75_2D_torso_scale + resample_T64 + summary215 + coordrhythm28 + VarianceThreshold + StandardScaler",
        artifact_rel_path="artifacts/models/research_mmasd_backend_completion_v1/candidate_svm_reg_ext243_romp2d_ONLY.joblib",
        checksum_manifest_rel_path=None,
        expected_sha256=EXPECTED_STAGE14D_SHA256,
        supports_offline_predict=True,
        calibrated=False,
        calibration_method=None,
        mediapipe_compatible=False,
        romp2d_offline_only=True,
        evaluation_metrics={
            "partition_scheme": "Task 4 single 3-fold split (historical)",
            "note": "Superseded by Task 17/18 distinct multi-partition validation.",
        },
        limitations=(
            "Historical candidate; uncalibrated SVM decision margins; offline MMASD ROMP2D only.",
        ),
    ),
    ResearchModelSpec(
        model_id="v1_mmasd_activity_romp2d_110",
        display_name="Legacy v1 Research Activity Model (27 features)",
        version="research-mmasd-romp2d-110-v1",
        role="legacy_v1_workflow",
        input_domain="romp2d_legacy_27",
        feature_schema="1.0.0",
        feature_count=27,
        required_preprocessing="Legacy 27-feature ROMP2D workflow (/api/v1/research/activity/predict)",
        artifact_rel_path=str(
            (APPROVED_RESEARCH_ACTIVITY_ARTIFACT_DIR / "research_model.joblib").relative_to(PROJECT_ROOT)
        ).replace("\\", "/"),
        checksum_manifest_rel_path=None,
        expected_sha256=EXPECTED_V1_SHA256,
        supports_offline_predict=False,  # Served by dedicated legacy /api/v1/research/activity/predict
        calibrated=False,
        calibration_method=None,
        mediapipe_compatible=False,
        romp2d_offline_only=True,
        evaluation_metrics={
            "n_clips": 110,
            "n_participants": 31,
            "oof_macro_f1": 0.5122,
            "overfitting_gap": 0.4834,
        },
        limitations=(
            "Legacy 110-clip balanced prototype with large overfitting gap (0.4834).",
            "Use dedicated /api/v1/research/activity/predict endpoint; NOT compatible with MediaPipe.",
        ),
    ),
    ResearchModelSpec(
        model_id="task19_common102_representation",
        display_name="Task 19 Cross-Domain Common-102 Representation",
        version="common_pose_features_v1",
        role="cross_domain_representation",
        input_domain="common12_cross_domain",
        feature_schema="common_pose_features_v1",
        feature_count=102,
        required_preprocessing="12 shared joints + pelvis_center + P75_torso_scale + resample_T64 + dimensionless FPS-free features",
        artifact_rel_path=None,
        checksum_manifest_rel_path=None,
        expected_sha256=None,
        supports_offline_predict=False,
        calibrated=False,
        calibration_method=None,
        mediapipe_compatible=False,  # Experimental parity only — NOT target-domain validated!
        romp2d_offline_only=False,
        evaluation_metrics={
            "source_domain_only": True,
            "ctrl5_romp2d_macro_f1": 0.7943,
            "ctrl5_romp2d_balanced_acc": 0.7848,
            "ctrl5_romp2d_gap": 0.1585,
            "ctrl5_romp2d_dr_to_sac_fp": 33.2,
        },
        limitations=(
            "Feature representation benchmark only (no standalone .joblib artifact serialized).",
            "Source-domain (MMASD ROMP2D) retention does NOT prove real-world MediaPipe generalization.",
        ),
    ),
    ResearchModelSpec(
        model_id="mediapipe_live_video_classifier",
        display_name="Live / Uploaded Video Activity Classifier (MediaPipe Pose 33)",
        version="untrained-blocked",
        role="live_mediapipe_reserved",
        input_domain="mediapipe_pose33_video",
        feature_schema="mediapipe_pose33_activity_v1",
        feature_count=83,
        required_preprocessing="Isotropic (W,H) scaling + MediaPipe Pose 33 15-joint subset + pelvis_center + P75_torso_scale",
        artifact_rel_path=None,
        checksum_manifest_rel_path=None,
        expected_sha256=None,
        supports_offline_predict=False,
        calibrated=False,
        calibration_method=None,
        mediapipe_compatible=True,
        romp2d_offline_only=False,
        evaluation_metrics={},
        limitations=(
            "UNAVAILABLE — Blocked on authorized target-domain data (Enhanced-MMASD license/schema check & D-01–D-10 adult-volunteer pilot).",
            "Live video uploads remain limited to QA checks, landmark extraction, and movement metrics only.",
        ),
    ),
)

_SPEC_BY_ID: dict[str, ResearchModelSpec] = {s.model_id: s for s in RESEARCH_MODEL_SPECS}


# ---------------- Pydantic API Schemas ----------------

class ResearchModelRegistryItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model_id: str
    display_name: str
    version: str
    role: str
    input_domain: str
    feature_schema: str
    feature_count: int
    required_preprocessing: str
    availability: Literal["ready", "artifact_missing", "integrity_failed", "benchmark_only", "unavailable"]
    availability_reason: str
    supports_offline_predict: bool
    calibrated: bool
    calibration_method: str | None = None
    mediapipe_compatible: bool
    romp2d_offline_only: bool
    checksum_verified: bool
    artifact_sha256_prefix: str | None = None
    classes: list[str] = Field(default_factory=lambda: list(MMASD_11_CLASSES))
    evaluation_metrics: dict[str, Any] = Field(default_factory=dict)
    limitations: list[str] = Field(default_factory=list)


class ResearchModelsRegistryResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    schema_version: str = SUPPORTED_OFFLINE_MODELS_SCHEMA
    non_diagnostic: Literal[True] = True
    asd_diagnostic_model_status: str = "unavailable"
    workflow_a_offline_romp2d_status: Literal["ready", "unavailable"]
    workflow_b_live_mediapipe_classification_status: Literal["unavailable"] = "unavailable"
    workflow_b_note: str = (
        "Live/uploaded video analysis supports MediaPipe landmark extraction, QA checks, and "
        "quantitative movement measurements ONLY. Activity-class prediction for uploaded videos "
        "remains blocked (HTTP 422) until target-domain data and validation are complete."
    )
    models: list[ResearchModelRegistryItem]
    disclaimer: str = NON_DIAGNOSTIC_ACTIVITY_DISCLAIMER


class OfflineSampleItem(BaseModel):
    model_config = ConfigDict(extra="ignore")

    sample_token: str
    dataset_reference_label: str
    display_label: str
    raw_num_frames: int
    is_oblique_view: bool
    valid_joint_ratio: float
    compatible_model_ids: list[str]
    source_domain: Literal["romp2d_smpl24"] = "romp2d_smpl24"


class OfflineSampleListResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    available: bool
    status: Literal["ready", "dataset_unavailable", "malformed"]
    status_message: str
    non_diagnostic: Literal[True] = True
    romp2d_offline_only: Literal[True] = True
    mediapipe_compatible: Literal[False] = False
    total_dataset_clips: int = 0
    returned_count: int = 0
    note: str = (
        "Opaque server-generated sample tokens only — raw participant IDs, session IDs, "
        "clip filenames, and local filesystem paths are never exposed."
    )
    samples: list[OfflineSampleItem] = Field(default_factory=list)


class OfflineResearchPredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str = Field(default="task18_targeted_sac_disc_svm", min_length=1, max_length=64)
    sample_token: str | None = Field(default=None, min_length=4, max_length=64)
    analysis_id: str | None = Field(default=None, min_length=1, max_length=64)
    source_domain: Literal["romp2d_smpl24", "mediapipe_pose33", "video_upload"] | None = None
    romp2d_coords_15x2: list[list[list[float | None]]] | None = None
    romp2d_valid_mask_15: list[list[float]] | None = None
    abstention_threshold: float = Field(default=DEFAULT_ABSTENTION_THRESHOLD, ge=0.0, le=1.0)


class OfflineClassScore(BaseModel):
    model_config = ConfigDict(extra="ignore")

    class_name: str
    display_label: str
    score: float


class OfflinePredictionInputQuality(BaseModel):
    model_config = ConfigDict(extra="ignore")

    raw_num_frames: int
    valid_joint_ratio: float
    is_oblique_view: bool
    feature_count_expected: int
    feature_count_finite: int
    warnings: list[str] = Field(default_factory=list)


class OfflinePredictionProvenance(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model_id: str
    model_version: str
    feature_schema: str
    input_domain: str
    input_source: Literal["authorized_local_romp2d_sample", "validated_romp2d_json"]
    artifact_sha256_prefix: str
    checksum_verified: Literal[True] = True
    non_diagnostic: Literal[True] = True
    romp2d_offline_only: Literal[True] = True
    mediapipe_compatible: Literal[False] = False
    dataset_source: str = "MMASD ROMP2D"


class OfflineResearchPredictionResponse(BaseModel):
    model_config = ConfigDict(extra="ignore")

    predicted_class: str
    predicted_label: str
    score_type: Literal["svm_decision_margin_uncalibrated", "temperature_scaled_probability"]
    calibrated: bool
    temperature_T: float | None = None
    top_probability: float | None = None
    top_margin_gap: float | None = None
    abstained: bool
    abstention_threshold: float | None = None
    uncertainty_status: str
    class_scores: list[OfflineClassScore]
    dataset_reference_label: str | None = None
    input_quality: OfflinePredictionInputQuality
    provenance: OfflinePredictionProvenance
    limitations: list[str]
    disclaimer: str = NON_DIAGNOSTIC_ACTIVITY_DISCLAIMER


# ---------------- Checksum & Safe Cached Loader ----------------

def _resolve_expected_sha256(spec: ResearchModelSpec, root: Path) -> str | None:
    if spec.expected_sha256:
        return spec.expected_sha256.lower()
    if spec.checksum_manifest_rel_path and spec.artifact_rel_path:
        mp = root / spec.checksum_manifest_rel_path
        if not mp.is_file():
            return None
        manifest = json.loads(mp.read_text(encoding="utf-8"))
        fname = Path(spec.artifact_rel_path).name
        val = manifest.get(fname)
        if isinstance(val, str) and len(val) == 64:
            return val.lower()
    return None


@dataclass
class _CachedBundle:
    mtime_ns: int
    size: int
    sha256: str
    payload: dict[str, Any]


class OfflineResearchService:
    """Thread-safe cached loader and offline inference service for approved ROMP2D models."""

    def __init__(self, project_root: Path | None = None, dataset_dir: Path | None = None) -> None:
        self._root = PROJECT_ROOT if project_root is None else Path(project_root)
        self._dataset_dir = TEMPORAL_DATASET_DIR if dataset_dir is None else Path(dataset_dir)
        self._lock = threading.Lock()
        self._model_cache: dict[str, _CachedBundle] = {}
        self._dataset_cache: dict[str, Any] | None = None
        self._dataset_sig: tuple[int, int, int, int] | None = None

    def _inspect_artifact(self, spec: ResearchModelSpec) -> tuple[str, str, bool, str | None]:
        """Return (availability, reason, checksum_verified, sha256_prefix) WITHOUT calling joblib.load."""
        if spec.role == "cross_domain_representation":
            return "benchmark_only", "Feature representation benchmark only (no standalone serialized model).", False, None
        if spec.role == "live_mediapipe_reserved":
            return "unavailable", "Blocked pending authorized target-domain MediaPipe dataset and validation.", False, None
        if not spec.artifact_rel_path:
            return "unavailable", "No artifact path configured.", False, None
        apath = self._root / spec.artifact_rel_path
        if not apath.is_file():
            return (
                "artifact_missing",
                "Optional local model artifact is absent (expected on fresh clone until generated/placed locally).",
                False,
                None,
            )
        try:
            expected = _resolve_expected_sha256(spec, self._root)
            actual = _compute_file_sha256(apath).lower()
            if expected is None:
                return "integrity_failed", "Expected SHA-256 manifest entry missing.", False, actual[:12]
            if actual != expected:
                return "integrity_failed", "Artifact SHA-256 checksum mismatch.", False, actual[:12]
            return "ready", "Trusted local artifact verified via SHA-256.", True, actual[:12]
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            return "integrity_failed", f"Checksum verification failed: {exc}", False, None

    def list_models(self, *, asd_diagnostic_model_status: str = "unavailable") -> ResearchModelsRegistryResponse:
        items: list[ResearchModelRegistryItem] = []
        any_offline_ready = False
        for spec in RESEARCH_MODEL_SPECS:
            avail, reason, cs_ok, sha_prefix = self._inspect_artifact(spec)
            if spec.supports_offline_predict and avail == "ready":
                any_offline_ready = True
            items.append(
                ResearchModelRegistryItem(
                    model_id=spec.model_id,
                    display_name=spec.display_name,
                    version=spec.version,
                    role=spec.role,
                    input_domain=spec.input_domain,
                    feature_schema=spec.feature_schema,
                    feature_count=spec.feature_count,
                    required_preprocessing=spec.required_preprocessing,
                    availability=avail,  # type: ignore[arg-type]
                    availability_reason=reason,
                    supports_offline_predict=spec.supports_offline_predict,
                    calibrated=spec.calibrated,
                    calibration_method=spec.calibration_method,
                    mediapipe_compatible=spec.mediapipe_compatible,
                    romp2d_offline_only=spec.romp2d_offline_only,
                    checksum_verified=cs_ok,
                    artifact_sha256_prefix=sha_prefix,
                    evaluation_metrics=dict(spec.evaluation_metrics),
                    limitations=list(spec.limitations),
                )
            )
        return ResearchModelsRegistryResponse(
            asd_diagnostic_model_status=asd_diagnostic_model_status,
            workflow_a_offline_romp2d_status="ready" if any_offline_ready else "unavailable",
            models=items,
        )

    def _load_verified_bundle(self, spec: ResearchModelSpec) -> tuple[dict[str, Any], str]:
        if not spec.artifact_rel_path:
            raise ResearchModelUnavailableError(f"Model '{spec.model_id}' has no serialized artifact.")
        apath = (self._root / spec.artifact_rel_path).resolve()
        root_res = self._root.resolve()
        if root_res not in apath.parents:
            raise ResearchModelUnavailableError("Refusing to load artifact outside project root.")
        if not apath.is_file():
            raise ResearchModelUnavailableError(
                f"Model artifact for '{spec.model_id}' is not present locally."
            )
        stat = apath.stat()
        with self._lock:
            cached = self._model_cache.get(spec.model_id)
            if cached is not None and cached.mtime_ns == stat.st_mtime_ns and cached.size == stat.st_size:
                return cached.payload, cached.sha256

        expected = _resolve_expected_sha256(spec, self._root)
        actual = _compute_file_sha256(apath).lower()
        if expected is None or actual != expected:
            raise ArtifactIntegrityError(
                f"SHA-256 verification failed for model '{spec.model_id}'."
            )
        payload = joblib.load(apath)
        if not isinstance(payload, dict) or "estimator" not in payload:
            raise ResearchModelUnavailableError(f"Malformed model payload for '{spec.model_id}'.")
        if payload.get("non_diagnostic") is not True:
            raise ResearchModelUnavailableError(f"Model '{spec.model_id}' missing non_diagnostic=True.")
        if payload.get("romp2d_offline_only") is not True or payload.get("mediapipe_compatible") is not False:
            raise ResearchModelUnavailableError(f"Model '{spec.model_id}' failed domain metadata guard.")
        if payload.get("feature_schema") != spec.feature_schema:
            raise ResearchModelUnavailableError(
                f"Feature schema mismatch for '{spec.model_id}'."
            )
        classes = list(payload.get("classes") or [])
        if classes != list(MMASD_11_CLASSES):
            raise ResearchModelUnavailableError(f"Class ordering mismatch for '{spec.model_id}'.")

        with self._lock:
            self._model_cache[spec.model_id] = _CachedBundle(
                mtime_ns=stat.st_mtime_ns,
                size=stat.st_size,
                sha256=actual,
                payload=payload,
            )
        return payload, actual

    def _load_dataset_cached(self) -> dict[str, Any] | None:
        sp = self._dataset_dir / "dataset_classical_summary.npz"
        tp = self._dataset_dir / "dataset_resampled_T64.npz"
        if not (sp.is_file() and tp.is_file()):
            return None
        sig = (sp.stat().st_mtime_ns, sp.stat().st_size, tp.stat().st_mtime_ns, tp.stat().st_size)
        with self._lock:
            if self._dataset_cache is not None and self._dataset_sig == sig:
                return self._dataset_cache

        s = np.load(sp, allow_pickle=False)
        t = np.load(tp, allow_pickle=False)
        clip_ids = [str(x) for x in s["clip_ids"]]
        tokens: list[str] = []
        idx_by_token: dict[str, int] = {}
        for i, cid in enumerate(clip_ids):
            tok = "smp_" + hashlib.sha256(f"asdinsight-romp2d-v1:{i}:{cid}".encode("utf-8")).hexdigest()[:12]
            tokens.append(tok)
            idx_by_token[tok] = i

        loaded = {
            "X_summary": np.asarray(s["X_summary"], dtype=np.float64),
            "coords_xy": np.asarray(t["coords_xy"], dtype=np.float64),
            "valid_mask": np.asarray(t["valid_mask"], dtype=np.float64),
            "velocity_xy": np.asarray(t["velocity_xy"], dtype=np.float64),
            "angles_norm": np.asarray(t["angles_norm"], dtype=np.float64),
            "labels": [str(x) for x in s["activity_labels"]],
            "raw_lengths": np.asarray(s["raw_lengths"], dtype=np.int32),
            "is_oblique": np.asarray(s["is_oblique_view"], dtype=bool),
            "tokens": tokens,
            "idx_by_token": idx_by_token,
        }
        with self._lock:
            self._dataset_cache = loaded
            self._dataset_sig = sig
        return loaded

    def _ready_predict_model_ids(self) -> list[str]:
        return [
            s.model_id
            for s in RESEARCH_MODEL_SPECS
            if s.supports_offline_predict and self._inspect_artifact(s)[0] == "ready"
        ]

    def list_offline_samples(self, *, per_class: int = 2) -> OfflineSampleListResponse:
        per_class = max(1, min(int(per_class), 10))
        try:
            ds = self._load_dataset_cached()
        except (OSError, ValueError, KeyError) as exc:
            return OfflineSampleListResponse(
                available=False,
                status="malformed",
                status_message=f"Local ROMP2D dataset could not be read: {exc}",
            )
        if ds is None:
            return OfflineSampleListResponse(
                available=False,
                status="dataset_unavailable",
                status_message=(
                    "Optional local MMASD ROMP2D dataset is not present in this environment. "
                    "Fresh clones still start cleanly; generate artifacts/datasets/mmasd_romp2d_temporal_v1/ "
                    "locally to browse offline samples."
                ),
            )

        compat = self._ready_predict_model_ids()
        seen_per_class: dict[str, int] = {}
        items: list[OfflineSampleItem] = []
        # Pick clean representative clips (prefer frontal / non-oblique, high joint validity)
        order = sorted(
            range(len(ds["tokens"])),
            key=lambda i: (bool(ds["is_oblique"][i]), -float(np.mean(ds["valid_mask"][i])), i),
        )
        for i in order:
            lbl = ds["labels"][i]
            if seen_per_class.get(lbl, 0) >= per_class:
                continue
            seen_per_class[lbl] = seen_per_class.get(lbl, 0) + 1
            items.append(
                OfflineSampleItem(
                    sample_token=ds["tokens"][i],
                    dataset_reference_label=lbl,
                    display_label=format_activity_label(lbl),
                    raw_num_frames=int(ds["raw_lengths"][i]),
                    is_oblique_view=bool(ds["is_oblique"][i]),
                    valid_joint_ratio=round(float(np.mean(ds["valid_mask"][i])), 4),
                    compatible_model_ids=compat,
                )
            )
            if len(items) >= per_class * len(MMASD_11_CLASSES):
                break
        items.sort(key=lambda x: (x.dataset_reference_label, x.sample_token))
        return OfflineSampleListResponse(
            available=True,
            status="ready",
            status_message=f"Loaded {len(items)} opaque balanced samples from local MMASD ROMP2D dataset.",
            total_dataset_clips=len(ds["tokens"]),
            returned_count=len(items),
            samples=items,
        )

    def _build_feature_vector(
        self,
        *,
        x215: np.ndarray,
        coords_xy: np.ndarray,
        valid_mask: np.ndarray,
        velocity_xy: np.ndarray,
        angles_norm: np.ndarray,
        feature_count: int,
    ) -> np.ndarray:
        single_data = {
            "coords_xy": coords_xy[None, ...],
            "valid_mask": valid_mask[None, ...],
            "velocity_xy": velocity_xy[None, ...],
            "angles_norm": angles_norm[None, ...],
        }
        x_s = _sanitize(x215[None, ...])
        x_cr, _ = extract_coordination_rhythm_features(single_data)
        if feature_count == 243:
            return np.hstack([x_s, x_cr])
        if feature_count == 255:
            x_ref, _ = extract_sac_dr_refinement_features(single_data)
            return np.hstack([x_s, x_cr, x_ref])
        raise ResearchModelError(f"Unsupported offline ROMP2D feature width: {feature_count}.")

    def _preprocess_raw_romp2d_json(
        self,
        coords_list: list[list[list[float | None]]],
        mask_list: list[list[float]] | None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, bool]:
        if len(coords_list) < 10:
            raise ResearchModelError("ROMP2D sequence must contain at least 10 frames.")
        if len(coords_list) > 1200:
            raise ResearchModelError("ROMP2D sequence exceeds maximum supported length (1200 frames).")
        t_len = len(coords_list)
        c_arr = np.full((t_len, 15, 2), np.nan, dtype=np.float32)
        m_arr = np.zeros((t_len, 15), dtype=np.float32)
        for t, frame in enumerate(coords_list):
            if len(frame) != 15:
                raise ResearchModelError(f"Frame {t} must contain exactly 15 canonical ROMP2D joints.")
            for j, pt in enumerate(frame):
                if len(pt) != 2:
                    raise ResearchModelError(f"Joint ({t}, {j}) must have exactly 2 coordinates [x, y].")
                xv, yv = pt[0], pt[1]
                if xv is None or yv is None:
                    continue
                xf, yf = float(xv), float(yv)
                if not (math.isfinite(xf) and math.isfinite(yf)):
                    continue
                if mask_list is not None:
                    if len(mask_list) != t_len or len(mask_list[t]) != 15:
                        raise ResearchModelError("romp2d_valid_mask_15 shape must match (T, 15).")
                    if float(mask_list[t][j]) <= 0.5:
                        continue
                c_arr[t, j, 0] = xf
                c_arr[t, j, 1] = yf
                m_arr[t, j] = 1.0

        rec = TemporalSequenceRecord(
            clip_id="validated_json_input",
            subject_id="external_json",
            session_id="S0",
            activity_label=MMASD_11_CLASSES[0],
            label_index=0,
            frame_indices=np.arange(t_len, dtype=np.int32),
            coords_xy=c_arr,
            valid_mask=m_arr,
            raw_num_frames=t_len,
            missing_frame_count=int(np.sum(m_arr.sum(axis=1) == 0.0)),
            missing_joint_ratio=round(1.0 - float(np.mean(m_arr)), 6),
        )
        seq, rej = preprocess_temporal_sequence(rec, config=PreprocessConfig())
        if rej is not None or seq is None:
            reason = rej.reason if rej is not None else "preprocess_failed"
            detail = rej.detail if rej is not None else "Preprocessing failed."
            raise ResearchModelError(f"ROMP2D input rejected ({reason}): {detail}")
        x215 = summarize_for_classical_baseline(seq).astype(np.float64)
        assert seq.velocity_xy is not None and seq.angles_norm is not None
        return (
            x215,
            seq.coords_xy.astype(np.float64),
            seq.valid_mask.astype(np.float64),
            seq.velocity_xy.astype(np.float64),
            seq.angles_norm.astype(np.float64),
            seq.raw_length,
            seq.is_oblique_view,
        )

    def predict(
        self,
        payload: OfflineResearchPredictionRequest,
        *,
        analysis_input_type: str | None = None,
    ) -> OfflineResearchPredictionResponse:
        # 1. Explicit domain compatibility guard (cannot be bypassed by client labels!)
        if payload.analysis_id is not None:
            if analysis_input_type == "video_upload":
                raise ResearchModelError(
                    "Incompatible domain: live 'video_upload' analyses use MediaPipe Pose 33 "
                    "and CANNOT be submitted to offline MMASD ROMP2D models. Live video activity "
                    "prediction stays blocked until target-domain validation is complete."
                )
            raise ResearchModelError(
                "Saved web analyses do not store raw 15-joint ROMP2D temporal sequences; submit "
                "either an opaque 'sample_token' from /api/v1/research/offline/samples or a "
                "validated 'romp2d_coords_15x2' sequence."
            )
        if payload.source_domain in {"mediapipe_pose33", "video_upload"}:
            raise ResearchModelError(
                f"Incompatible source_domain='{payload.source_domain}': offline research models "
                "accept strictly ROMP2D (SMPL-24) inputs."
            )

        spec = _SPEC_BY_ID.get(payload.model_id)
        if spec is None:
            raise KeyError(f"Unknown research model_id '{payload.model_id}'.")
        if spec.role == "live_mediapipe_reserved":
            raise ResearchModelError(
                "Live MediaPipe video classifier is UNAVAILABLE pending authorized target-domain data."
            )
        if spec.role == "cross_domain_representation":
            raise ResearchModelError(
                "Task 19 COMMON-102 is a feature-representation benchmark only with no deployed model artifact."
            )
        if spec.role == "legacy_v1_workflow":
            raise ResearchModelError(
                "Legacy v1 (27-feature) model is served by POST /api/v1/research/activity/predict."
            )

        # 2. Load & SHA-256 verify artifact
        try:
            bundle, actual_sha = self._load_verified_bundle(spec)
        except ArtifactIntegrityError as exc:
            raise ResearchModelUnavailableError(str(exc)) from exc

        # 3. Validate & preprocess input
        ref_label: str | None = None
        input_source: Literal["authorized_local_romp2d_sample", "validated_romp2d_json"]
        if payload.sample_token and payload.romp2d_coords_15x2 is not None:
            raise ResearchModelError("Provide either 'sample_token' OR 'romp2d_coords_15x2', not both.")
        if payload.sample_token:
            ds = self._load_dataset_cached()
            if ds is None:
                raise ResearchModelUnavailableError(
                    "Local MMASD ROMP2D dataset is not available in this environment."
                )
            idx = ds["idx_by_token"].get(payload.sample_token)
            if idx is None:
                raise KeyError(f"Unknown offline sample_token '{payload.sample_token}'.")
            x215 = ds["X_summary"][idx]
            coords_xy = ds["coords_xy"][idx]
            valid_mask = ds["valid_mask"][idx]
            velocity_xy = ds["velocity_xy"][idx]
            angles_norm = ds["angles_norm"][idx]
            raw_len = int(ds["raw_lengths"][idx])
            is_oblique = bool(ds["is_oblique"][idx])
            ref_label = ds["labels"][idx]
            input_source = "authorized_local_romp2d_sample"
        elif payload.romp2d_coords_15x2 is not None:
            x215, coords_xy, valid_mask, velocity_xy, angles_norm, raw_len, is_oblique = (
                self._preprocess_raw_romp2d_json(
                    payload.romp2d_coords_15x2, payload.romp2d_valid_mask_15
                )
            )
            input_source = "validated_romp2d_json"
        else:
            raise ResearchModelError("Either 'sample_token' or 'romp2d_coords_15x2' is required.")

        X = self._build_feature_vector(
            x215=x215,
            coords_xy=coords_xy,
            valid_mask=valid_mask,
            velocity_xy=velocity_xy,
            angles_norm=angles_norm,
            feature_count=spec.feature_count,
        )
        finite_count = int(np.sum(np.isfinite(X)))
        vjr = round(float(np.mean(valid_mask)), 4)

        warnings: list[str] = []
        if is_oblique:
            warnings.append("Oblique camera viewpoint detected (torso-to-shoulder ratio elevated).")
        if vjr < 0.90:
            warnings.append(f"Partial joint missingness observed (valid_joint_ratio={vjr:.2f}).")
        if raw_len < 30:
            warnings.append(f"Short clip duration ({raw_len} raw frames); periodicity features may be noisy.")

        # 4. Run genuine trained-model inference
        est = bundle["estimator"]
        classes = [str(c) for c in bundle["classes"]]
        pred_idx = int(est.predict(X)[0])
        pred_cls = classes[pred_idx]

        if bundle.get("calibrated") is True and bundle.get("temperature_T"):
            t_val = float(bundle["temperature_T"])
            raw_p = np.asarray(est.predict_proba(X), dtype=np.float64)
            logits = np.log(np.clip(raw_p, 1e-6, 1.0))
            cal_p = softmax(logits / t_val, axis=1)[0]
            top_p = float(cal_p[int(np.argmax(cal_p))])
            pred_idx = int(np.argmax(cal_p))
            pred_cls = classes[pred_idx]
            abstained = top_p < payload.abstention_threshold
            scores = sorted(
                [
                    OfflineClassScore(
                        class_name=classes[i],
                        display_label=format_activity_label(classes[i]),
                        score=round(float(cal_p[i]), 6),
                    )
                    for i in range(len(classes))
                ],
                key=lambda s: s.score,
                reverse=True,
            )
            score_type: Literal["svm_decision_margin_uncalibrated", "temperature_scaled_probability"] = (
                "temperature_scaled_probability"
            )
            unc_status = (
                f"low_confidence_abstain_below_{payload.abstention_threshold:.2f}"
                if abstained
                else "calibrated_offline_probability"
            )
            top_margin: float | None = None
            cal_flag = True
            temp_out: float | None = round(t_val, 4)
            top_p_out: float | None = round(top_p, 6)
            abst_thr_out: float | None = payload.abstention_threshold
        else:
            df = np.asarray(est.decision_function(X), dtype=np.float64)[0]
            sorted_df = np.sort(df)[::-1]
            top_margin = round(float(sorted_df[0] - sorted_df[1]), 6) if df.size >= 2 else None
            scores = sorted(
                [
                    OfflineClassScore(
                        class_name=classes[i],
                        display_label=format_activity_label(classes[i]),
                        score=round(float(df[i]), 6),
                    )
                    for i in range(len(classes))
                ],
                key=lambda s: s.score,
                reverse=True,
            )
            score_type = "svm_decision_margin_uncalibrated"
            unc_status = "uncalibrated_svm_margin_do_not_treat_as_probability"
            cal_flag = False
            temp_out = None
            top_p_out = None
            abstained = False
            abst_thr_out = None

        return OfflineResearchPredictionResponse(
            predicted_class=pred_cls,
            predicted_label=format_activity_label(pred_cls),
            score_type=score_type,
            calibrated=cal_flag,
            temperature_T=temp_out,
            top_probability=top_p_out,
            top_margin_gap=top_margin,
            abstained=abstained,
            abstention_threshold=abst_thr_out,
            uncertainty_status=unc_status,
            class_scores=scores,
            dataset_reference_label=ref_label,
            input_quality=OfflinePredictionInputQuality(
                raw_num_frames=raw_len,
                valid_joint_ratio=vjr,
                is_oblique_view=is_oblique,
                feature_count_expected=spec.feature_count,
                feature_count_finite=finite_count,
                warnings=warnings,
            ),
            provenance=OfflinePredictionProvenance(
                model_id=spec.model_id,
                model_version=spec.version,
                feature_schema=spec.feature_schema,
                input_domain=spec.input_domain,
                input_source=input_source,
                artifact_sha256_prefix=actual_sha[:12],
            ),
            limitations=list(spec.limitations),
        )


def list_canonical_romp2d_joints() -> tuple[str, ...]:
    return CANONICAL_JOINT_NAMES
