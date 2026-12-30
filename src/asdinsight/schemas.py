"""Typed Pydantic data contracts shared across all ASDInsight modules."""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

NON_DIAGNOSTIC_DISCLAIMER = (
    "ASDInsight provides quantitative behavioral indicator observations for early "
    "screening support and research only. It is not a medical or clinical diagnosis. "
    "Consult a qualified pediatric specialist or clinician for formal evaluation."
)


class _StrictSchema(BaseModel):
    """Base schema prohibiting unexpected fields to catch interface drift early."""

    model_config = ConfigDict(extra="forbid")


class VideoMetadata(_StrictSchema):
    """Technical metadata describing an ingested video and its sampling plan."""

    video_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    file_size_bytes: int = Field(gt=0)
    extension: str = Field(min_length=2)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: float = Field(gt=0.0)
    frame_count: int = Field(gt=0)
    duration_sec: float = Field(gt=0.0)
    sampled_frame_count: int = Field(ge=0)
    sample_fps: float = Field(gt=0.0)
    codec: str | None = None

    @field_validator("extension")
    @classmethod
    def _validate_extension(cls, value: str) -> str:
        cleaned = value.strip().lower()
        if not cleaned or cleaned == "." or any(ch.isspace() for ch in cleaned):
            raise ValueError("extension must be a valid non-empty file extension")
        if not cleaned.startswith("."):
            cleaned = f".{cleaned}"
        return cleaned


class QACheckResult(_StrictSchema):
    """Outcome of a single automated video quality check."""

    name: str = Field(min_length=1)
    passed: bool
    severity: Literal["info", "warning", "error"]
    measured_value: float | str | None = None
    threshold: str | None = None
    message: str = Field(min_length=1)


class QAReport(_StrictSchema):
    """Aggregated video quality assurance result gating downstream inference."""

    video_id: str = Field(min_length=1)
    passed: bool
    status: Literal["passed", "warning", "failed"]
    checks: list[QACheckResult] = Field(default_factory=list)
    brightness_mean: float | None = Field(default=None, ge=0.0, le=255.0)
    blur_score: float | None = Field(default=None, ge=0.0)
    subject_coverage_ratio: float = Field(ge=0.0, le=1.0)
    face_coverage_ratio: float = Field(ge=0.0, le=1.0)
    pose_coverage_ratio: float = Field(ge=0.0, le=1.0)
    warnings: list[str] = Field(default_factory=list)
    failure_reasons: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_status_consistency(self) -> QAReport:
        if self.status == "failed" and self.passed:
            raise ValueError("QAReport cannot have passed=True when status='failed'")
        if not self.passed and self.status != "failed":
            raise ValueError("QAReport must have status='failed' when passed=False")
        return self


class LandmarkPoint(_StrictSchema):
    """Single 3D landmark coordinate with optional visibility/presence confidence."""

    x: float
    y: float
    z: float = 0.0
    visibility: float | None = Field(default=None, ge=0.0, le=1.0)
    presence: float | None = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_finite_coordinates(self) -> LandmarkPoint:
        if not (math.isfinite(self.x) and math.isfinite(self.y) and math.isfinite(self.z)):
            raise ValueError("LandmarkPoint coordinates must be finite numbers")
        return self


UpperBodyJointName = Literal[
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
]

SkeletonSourceFormat = Literal[
    "mediapipe_pose",
    "openpose_body25",
    "openpose_coco18",
    "romp_smpl24",
    "kinect_v2",
    "canonical",
]

DatasetSourceName = Literal[
    "MMASD",
    "SSBD",
    "ChildPlay_Gaze",
    "DREAM",
    "MMDB_RTN",
]

DatasetAvailabilityStatus = Literal[
    "available_usable",
    "missing_annotations",
    "metadata_only",
    "empty_directory",
    "not_available_locally",
    "requires_external_authorisation",
]


class UpperBodySkeleton(_StrictSchema):
    """Canonical upper-body joint representation harmonized across pose backends."""

    source_format: SkeletonSourceFormat = "mediapipe_pose"
    joints: dict[UpperBodyJointName, LandmarkPoint | None] = Field(default_factory=dict)
    torso_center: LandmarkPoint | None = None
    torso_length: float | None = Field(default=None, ge=0.0)
    shoulder_width: float | None = Field(default=None, ge=0.0)
    reference_scale_type: Literal["torso_length", "shoulder_width", "none"] = "none"
    valid_joint_ratio: float = Field(default=0.0, ge=0.0, le=1.0)


class FrameLandmarks(_StrictSchema):
    """Multimodal MediaPipe landmarks extracted for one sampled frame."""

    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0.0)
    subject_detected: bool
    subject_track_id: int | None = Field(default=None, ge=0)
    face_detected: bool = False
    pose_detected: bool = False
    left_hand_detected: bool = False
    right_hand_detected: bool = False
    face_landmarks: list[LandmarkPoint] = Field(default_factory=list)
    iris_left_landmarks: list[LandmarkPoint] = Field(default_factory=list)
    iris_right_landmarks: list[LandmarkPoint] = Field(default_factory=list)
    pose_landmarks: list[LandmarkPoint] = Field(default_factory=list)
    left_hand_landmarks: list[LandmarkPoint] = Field(default_factory=list)
    right_hand_landmarks: list[LandmarkPoint] = Field(default_factory=list)
    upper_body: UpperBodySkeleton | None = None
    head_pose_euler: dict[str, float] | None = None
    facial_blendshapes: dict[str, float] = Field(default_factory=dict)
    mean_pose_visibility: float | None = Field(default=None, ge=0.0, le=1.0)
    torso_scale: float | None = Field(default=None, gt=0.0)
    normalization_method: str | None = None
    normalized: bool = False
    is_interpolated: bool = False
    is_smoothed: bool = False


class LandmarkExtractionResult(_StrictSchema):
    """Aggregated landmark sequence, coverage summary, and diagnostics for a video."""

    video_id: str = Field(min_length=1)
    schema_version: str = Field(min_length=1)
    success: bool
    total_frames: int = Field(ge=0)
    frames_with_subject: int = Field(ge=0)
    frames_with_face: int = Field(ge=0)
    frames_with_pose: int = Field(ge=0)
    frames_with_left_hand: int = Field(ge=0)
    frames_with_right_hand: int = Field(ge=0)
    subject_coverage_ratio: float = Field(ge=0.0, le=1.0)
    face_coverage_ratio: float = Field(ge=0.0, le=1.0)
    pose_coverage_ratio: float = Field(ge=0.0, le=1.0)
    max_consecutive_missing_frames: int = Field(ge=0)
    mean_pose_visibility: float | None = Field(default=None, ge=0.0, le=1.0)
    frames: list[FrameLandmarks] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None

    @model_validator(mode="after")
    def _validate_counts(self) -> LandmarkExtractionResult:
        if self.frames_with_subject > self.total_frames:
            raise ValueError("frames_with_subject cannot exceed total_frames")
        if self.frames_with_face > self.total_frames:
            raise ValueError("frames_with_face cannot exceed total_frames")
        if self.frames_with_pose > self.total_frames:
            raise ValueError("frames_with_pose cannot exceed total_frames")
        return self


class AudioCueEvent(_StrictSchema):
    """Optional audio-onset cue metadata (e.g., name call) for response-to-name analysis."""

    onset_sec: float = Field(ge=0.0)
    cue_label: str = Field(default="name_call", min_length=1)
    source: Literal["explicit", "mmdb_rtn", "synthetic_test"] = "explicit"


class BehavioralFeatures(_StrictSchema):
    """Interpretable behavioral indicators grouped by clinical-behavioral domain."""

    video_id: str = Field(min_length=1)
    schema_version: str = Field(min_length=1)
    num_frames_analyzed: int = Field(ge=0)
    valid_frame_ratio: float = Field(ge=0.0, le=1.0)
    gaze_head: dict[str, float | None] = Field(default_factory=dict)
    facial_affect: dict[str, float | None] = Field(default_factory=dict)
    motor_repetitive: dict[str, float | None] = Field(default_factory=dict)
    posture_gesture: dict[str, float | None] = Field(default_factory=dict)
    response_to_name: dict[str, float | None] = Field(default_factory=dict)
    missing_feature_ratio: float = Field(ge=0.0, le=1.0)
    overall_missing_feature_ratio: float | None = Field(default=None, ge=0.0, le=1.0)
    core_feature_count: int = Field(default=0, ge=0)
    missing_core_feature_count: int = Field(default=0, ge=0)
    missing_core_features: list[str] = Field(default_factory=list)
    optional_unavailable_features: list[str] = Field(default_factory=list)
    conditional_unavailable_features: list[str] = Field(default_factory=list)
    periodicity_unavailable_features: list[str] = Field(default_factory=list)
    exploratory_domains: list[str] = Field(default_factory=lambda: ["facial_affect"])
    excluded_from_risk_score: list[str] = Field(default_factory=lambda: ["facial_affect"])
    warnings: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_finite_features(self) -> BehavioralFeatures:
        for domain_name in (
            "gaze_head",
            "facial_affect",
            "motor_repetitive",
            "posture_gesture",
            "response_to_name",
        ):
            mapping = getattr(self, domain_name)
            for key, val in mapping.items():
                if val is not None and not math.isfinite(val):
                    raise ValueError(
                        f"Feature '{domain_name}.{key}' must be finite or None, got {val}"
                    )
        return self

    def to_flat_dict(self, include_exploratory: bool = True) -> dict[str, float | None]:
        """Return a flat domain-prefixed dictionary of engineered behavioral indicators."""
        excluded = set() if include_exploratory else set(self.excluded_from_risk_score)
        flat: dict[str, float | None] = {}
        for domain_name in (
            "gaze_head",
            "facial_affect",
            "motor_repetitive",
            "posture_gesture",
            "response_to_name",
        ):
            if domain_name in excluded:
                continue
            mapping = getattr(self, domain_name)
            for key, val in mapping.items():
                flat[f"{domain_name}__{key}"] = val
        return flat

    def to_model_feature_dict(self) -> dict[str, float | None]:
        """Return flat indicators excluding exploratory domains reserved out of risk scoring."""
        return self.to_flat_dict(include_exploratory=False)


class FeatureExtractionResult(_StrictSchema):
    """End-to-end Phase 3 behavioral indicator extraction outcome."""

    video_id: str = Field(min_length=1)
    schema_version: str = Field(min_length=1)
    success: bool
    features: BehavioralFeatures
    warnings: list[str] = Field(default_factory=list)
    error_code: str | None = None
    error_message: str | None = None


class Prediction(_StrictSchema):
    """Calibrated behavioral screening indicator output (strictly non-diagnostic)."""

    video_id: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    feature_schema_version: str = Field(min_length=1)
    screening_score: float | None = Field(default=None, ge=0.0, le=1.0)
    indicator_tier: Literal[
        "low",
        "moderate",
        "elevated",
        "inconclusive",
        "insufficient_quality",
    ]
    confidence: float = Field(ge=0.0, le=1.0)
    is_calibrated: bool = False
    ood_warnings: list[str] = Field(default_factory=list)
    disclaimer: str = Field(default=NON_DIAGNOSTIC_DISCLAIMER, min_length=10)

    @model_validator(mode="after")
    def _validate_score_and_tier(self) -> Prediction:
        if self.indicator_tier == "insufficient_quality" and self.screening_score is not None:
            raise ValueError(
                "screening_score must be None when indicator_tier='insufficient_quality'"
            )
        if self.indicator_tier != "insufficient_quality" and self.screening_score is None:
            raise ValueError(
                f"screening_score is required when indicator_tier='{self.indicator_tier}'"
            )
        return self


class FeatureContribution(_StrictSchema):
    """Single SHAP feature attribution mapped to an interpretable behavioral domain."""

    feature_name: str = Field(min_length=1)
    domain: Literal[
        "gaze_head",
        "facial_affect",
        "motor_repetitive",
        "posture_gesture",
        "response_to_name",
        "other",
    ]
    feature_value: float | None = None
    shap_value: float
    direction: Literal["increases_indicator", "decreases_indicator", "neutral"]
    human_readable_summary: str = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_finite_shap(self) -> FeatureContribution:
        if not math.isfinite(self.shap_value):
            raise ValueError("shap_value must be finite")
        if self.feature_value is not None and not math.isfinite(self.feature_value):
            raise ValueError("feature_value must be finite or None")
        return self


class ExplanationReport(_StrictSchema):
    """SHAP-based local explainability summary for a single screening prediction."""

    video_id: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    model_name: str | None = None
    feature_schema_version: str | None = None
    explanation_status: Literal["available", "unavailable"] = "available"
    unavailable_reason: str | None = None
    base_value: float
    predicted_score: float = Field(ge=0.0, le=1.0)
    shap_sum_check_delta: float = Field(ge=0.0)
    perturbation_delta: float | None = Field(default=None, ge=0.0)
    top_positive_factors: list[FeatureContribution] = Field(default_factory=list)
    top_negative_factors: list[FeatureContribution] = Field(default_factory=list)
    domain_attributions: dict[str, float] = Field(default_factory=dict)
    narrative_summary: str = Field(min_length=1)
    disclaimer: str = Field(default=NON_DIAGNOSTIC_DISCLAIMER, min_length=10)


class DatasetLimitMetadata(_StrictSchema):
    """Documents cohort scope, diagnostic limitations, and recording biases per dataset."""

    source: DatasetSourceName
    cohort_scope: str = Field(min_length=1)
    diagnosis_label_scope: str = Field(min_length=1)
    age_range_notes: str = Field(min_length=1)
    recording_notes: str = Field(min_length=1)
    known_limitations: list[str] = Field(default_factory=list)
    requires_dua: bool = True


class NormalizedSampleRecord(_StrictSchema):
    """Harmonized dataset sample linking participant identity, normalized frames, and annotations."""

    sample_id: str = Field(min_length=1)
    dataset_source: DatasetSourceName
    subject_id: str = Field(min_length=1)
    session_id: str | None = None
    source_format: SkeletonSourceFormat = "canonical"
    label: int | str | None = None
    activity_label: str | None = None
    ados_scores: dict[str, float] = Field(default_factory=dict)
    video_path: str | None = None
    frames: list[FrameLandmarks] = Field(default_factory=list)
    gaze_annotations: list[dict[str, float | str | None]] = Field(default_factory=list)
    audio_cues: list[AudioCueEvent] = Field(default_factory=list)
    metadata: dict[str, str | float | int | None] = Field(default_factory=dict)


class DatasetLoadReport(_StrictSchema):
    """Summary of loading a permitted dataset from local disk."""

    dataset_source: DatasetSourceName
    root_dir: str = Field(min_length=1)
    available_on_disk: bool
    availability_status: DatasetAvailabilityStatus = "not_available_locally"
    num_records: int = Field(ge=0)
    num_subjects: int = Field(ge=0)
    file_count: int = Field(default=0, ge=0)
    session_count: int = Field(default=0, ge=0)
    clip_count: int = Field(default=0, ge=0)
    has_diagnostic_labels: bool = False
    has_media_or_skeletons: bool = False
    records: list[NormalizedSampleRecord] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    limit_metadata: DatasetLimitMetadata


class ParticipantSplit(_StrictSchema):
    """Participant-grouped split indices guaranteeing zero subject overlap."""

    fold_index: int = Field(ge=0)
    split_name: str = Field(min_length=1)
    strategy: str = Field(min_length=1)
    train_indices: list[int] = Field(default_factory=list)
    val_indices: list[int] = Field(default_factory=list)
    test_indices: list[int] = Field(default_factory=list)
    train_subjects: list[str] = Field(default_factory=list)
    val_subjects: list[str] = Field(default_factory=list)
    test_subjects: list[str] = Field(default_factory=list)


class FormatStabilityMetrics(_StrictSchema):
    """E1 per-format keypoint availability and temporal torso stability metrics."""

    source_format: SkeletonSourceFormat
    num_samples: int = Field(ge=0)
    num_frames: int = Field(ge=0)
    mean_joint_availability: float = Field(ge=0.0, le=1.0)
    min_sample_joint_availability: float = Field(ge=0.0, le=1.0)
    interpolated_frame_ratio: float = Field(ge=0.0, le=1.0)
    torso_length_cv: float | None = Field(default=None, ge=0.0)
    per_joint_availability: dict[UpperBodyJointName, float] = Field(default_factory=dict)
    low_availability_samples: list[str] = Field(default_factory=list)


class E1FormatStabilityReport(_StrictSchema):
    """E1 evaluation summary comparing keypoint availability and stability across formats."""

    total_samples: int = Field(ge=0)
    min_joint_availability_threshold: float = Field(ge=0.0, le=1.0)
    formats: dict[SkeletonSourceFormat, FormatStabilityMetrics] = Field(default_factory=dict)
    passed: bool
    warnings: list[str] = Field(default_factory=list)


class E2IndicatorValidationReport(_StrictSchema):
    """E2 indicator extraction sanity checks and train-only reference statistics."""

    num_samples: int = Field(ge=0)
    num_successful_extractions: int = Field(ge=0)
    missing_indicator_rates: dict[str, float] = Field(default_factory=dict)
    domain_summary_stats: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    sanity_checks_passed: bool
    sanity_failures: list[str] = Field(default_factory=list)
    train_only_reference_quantiles: dict[str, dict[str, float]] = Field(default_factory=dict)
    train_subject_count: int = Field(default=0, ge=0)
    warnings: list[str] = Field(default_factory=list)


class ConfidenceInterval(_StrictSchema):
    """Bootstrap percentile confidence interval for an evaluation metric."""

    lower: float
    upper: float
    confidence_level: float = Field(default=0.95, gt=0.0, lt=1.0)


class EvaluationMetrics(_StrictSchema):
    """Screening classification and calibration metrics on out-of-fold or held-out predictions."""

    sensitivity: float = Field(ge=0.0, le=1.0)
    recall: float = Field(default=0.0, ge=0.0, le=1.0)
    specificity: float = Field(ge=0.0, le=1.0)
    precision: float = Field(ge=0.0, le=1.0)
    f1_score: float = Field(ge=0.0, le=1.0)
    macro_f1: float = Field(default=0.0, ge=0.0, le=1.0)
    roc_auc: float | None = Field(default=None, ge=0.0, le=1.0)
    average_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    balanced_accuracy: float = Field(ge=0.0, le=1.0)
    brier_score: float = Field(ge=0.0, le=1.0)
    ece: float = Field(ge=0.0, le=1.0)
    threshold_used: float = Field(ge=0.0, le=1.0)
    confusion_matrix_values: dict[str, int] = Field(default_factory=dict)
    num_samples: int = Field(ge=0)
    positive_count: int = Field(ge=0)
    negative_count: int = Field(ge=0)
    evaluation_scope: Literal[
        "training",
        "validation_cv",
        "held_out_participants",
        "cross_dataset_lodo",
    ] = "validation_cv"
    bootstrap_cis: dict[str, ConfidenceInterval] = Field(default_factory=dict)


class RegressionMetrics(_StrictSchema):
    """Evaluation metrics for exploratory continuous-target regression tasks."""

    mae: float = Field(ge=0.0)
    rmse: float = Field(ge=0.0)
    r2: float | None = None
    pearson_r: float | None = None
    spearman_r: float | None = None
    num_samples: int = Field(ge=0)
    num_subjects: int = Field(ge=0)
    evaluation_scope: Literal[
        "training",
        "validation_cv",
        "held_out_participants",
        "cross_dataset_lodo",
    ] = "validation_cv"


class SubgroupMetrics(_StrictSchema):
    """Subgroup evaluation breakdown across dataset source or participant metadata."""

    subgroup_column: str = Field(min_length=1)
    subgroup_value: str = Field(min_length=1)
    metrics: EvaluationMetrics


class ModelCandidateResult(_StrictSchema):
    """Participant-level CV evaluation summary for a single candidate model family."""

    model_name: str = Field(min_length=1)
    complexity_rank: int = Field(ge=1)
    cv_primary_scores: list[float] = Field(default_factory=list)
    invalid_folds: list[dict[str, str | int]] = Field(default_factory=list)
    mean_cv_score: float
    std_cv_score: float = Field(default=0.0, ge=0.0)
    se_cv_score: float = Field(ge=0.0)
    tuned_threshold: float = Field(ge=0.0, le=1.0)
    oof_metrics: EvaluationMetrics
    subgroup_metrics: list[SubgroupMetrics] = Field(default_factory=list)


class ModelSelectionReport(_StrictSchema):
    """Model comparison and 1-SE parsimony rule selection summary."""

    primary_metric: str = Field(min_length=1)
    best_model_name: str = Field(min_length=1)
    best_mean_score: float
    best_se_score: float = Field(ge=0.0)
    one_se_threshold: float
    selected_model_name: str = Field(min_length=1)
    selection_rule: Literal["1_se_parsimony", "best_score"] = "1_se_parsimony"
    candidates: list[ModelCandidateResult] = Field(default_factory=list)


class SequenceAttributionSummary(_StrictSchema):
    """Spatial joint and temporal saliency attribution summary for sequence models."""

    video_id: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    top_joints: dict[str, float] = Field(default_factory=dict)
    temporal_saliency: list[float] = Field(default_factory=list)
    sanity_check_passed: bool
    sanity_check_details: str = Field(min_length=1)


class TrainedModelMetadata(_StrictSchema):
    """Serialized artifact provenance, feature schema, and non-diagnostic framing."""

    model_version: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    feature_schema_version: str = Field(min_length=1)
    feature_names: list[str] = Field(default_factory=list)
    excluded_domains: list[str] = Field(default_factory=lambda: ["facial_affect"])
    decision_threshold: float = Field(ge=0.0, le=1.0)
    is_calibrated: bool = False
    task_name: str = "unspecified"
    dataset_source: str = "unspecified"
    target_variable: str = "unspecified"
    split_strategy: str = "subject_grouped_cv"
    training_config_snapshot: dict[str, object] = Field(default_factory=dict)
    evaluation_summary: dict[str, object] = Field(default_factory=dict)
    artifact_sha256: str | None = None
    selection_report: ModelSelectionReport
    disclaimer: str = Field(default=NON_DIAGNOSTIC_DISCLAIMER, min_length=10)


class ModalityAvailability(_StrictSchema):
    """Explicit reporting of observed vs missing input modalities for screening transparency."""

    video_metadata_available: bool = False
    face_landmarks_available: bool = False
    iris_landmarks_available: bool = False
    pose_landmarks_available: bool = False
    hand_landmarks_available: bool = False
    audio_cues_available: bool = False
    missing_modalities: list[str] = Field(default_factory=list)


class PrivacyAudit(_StrictSchema):
    """Verification metadata confirming ephemeral, zero-retention media processing."""

    ephemeral_processing_only: bool = True
    raw_media_deleted: bool = True
    persistent_media_stored: bool = False
    note: str = Field(
        default=(
            "Uploaded video bytes and temporary decoding directories are deleted "
            "immediately after behavioral feature extraction."
        ),
        min_length=10,
    )


class SkeletonAnalysisRequest(_StrictSchema):
    """JSON request payload for analyzing a pre-extracted landmark/skeleton sequence."""

    sample_id: str | None = None
    source_format: SkeletonSourceFormat = "canonical"
    frames: list[FrameLandmarks] = Field(min_length=1)
    audio_cues: list[AudioCueEvent] = Field(default_factory=list)
    normalize_input: bool = True


class ProcessingStageStatus(_StrictSchema):
    """Observed timing and outcome of one backend processing pipeline stage."""

    stage: str = Field(min_length=1)
    label: str = Field(min_length=1)
    status: Literal["completed", "skipped", "failed"]
    duration_ms: float = Field(ge=0.0)
    detail: str | None = None


class ScreeningAnalysisResult(_StrictSchema):
    """Unified Phase 5 screening-support response and report payload (non-diagnostic)."""

    analysis_id: str = Field(min_length=1)
    created_at_utc: str = Field(min_length=1)
    input_type: Literal["video_upload", "skeleton_json"]
    source_filename: str | None = None
    report_provenance: Literal["server_verified", "client_supplied_unverified"] = "server_verified"
    model_loaded: bool
    model_version: str | None = None
    model_status_message: str = Field(min_length=1)
    video_metadata: VideoMetadata | None = None
    qa_report: QAReport | None = None
    modality_availability: ModalityAvailability
    behavioral_features: BehavioralFeatures | None = None
    prediction: Prediction | None = None
    explanation: ExplanationReport | None = None
    sequence_attribution: SequenceAttributionSummary | None = None
    processing_stages: list[ProcessingStageStatus] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    privacy: PrivacyAudit = Field(default_factory=PrivacyAudit)
    disclaimer: str = Field(default=NON_DIAGNOSTIC_DISCLAIMER, min_length=10)


class HealthResponse(_StrictSchema):
    """API health and capability metadata."""

    status: Literal["ok"] = "ok"
    app_name: str = Field(min_length=1)
    environment: str = Field(min_length=1)
    model_loaded: bool
    model_version: str | None = None
    ephemeral_only: bool = True
    disclaimer: str = Field(default=NON_DIAGNOSTIC_DISCLAIMER, min_length=10)


class AuthRegisterRequest(_StrictSchema):
    """Account registration payload (passwords hashed with scrypt server-side)."""

    full_name: str = Field(min_length=2, max_length=80)
    email: str = Field(min_length=5, max_length=120)
    password: str = Field(min_length=8, max_length=128)


class AuthLoginRequest(_StrictSchema):
    """Sign-in credentials payload."""

    email: str = Field(min_length=5, max_length=120)
    password: str = Field(min_length=1, max_length=128)


class ProfileUpdateRequest(_StrictSchema):
    """Authenticated user preference update payload."""

    full_name: str = Field(min_length=2, max_length=80)
    preferred_export: Literal["pdf", "html", "json"] = "pdf"


class UserSessionResponse(_StrictSchema):
    """Authenticated user identity and local session provenance (never exposes hashes)."""

    user_id: str = Field(min_length=1)
    full_name: str = Field(min_length=1)
    email: str = Field(min_length=1)
    is_demo: bool = False
    auth_mode: Literal["local_scrypt_session", "demo_session"] = "local_scrypt_session"
    preferred_export: Literal["pdf", "html", "json"] = "pdf"
    created_at_utc: str = Field(min_length=1)


class VideoQualityCheckResponse(_StrictSchema):
    """Pre-analysis video QA report generated before full feature/ML processing."""

    video_id: str = Field(min_length=1)
    source_filename: str | None = None
    passed: bool
    video_metadata: VideoMetadata | None = None
    qa_report: QAReport
    warnings: list[str] = Field(default_factory=list)
    privacy: PrivacyAudit = Field(default_factory=PrivacyAudit)


class ReportHistoryItem(_StrictSchema):
    """Metadata row for a user-scoped derived analysis stored in local SQLite."""

    analysis_id: str = Field(min_length=1)
    created_at_utc: str = Field(min_length=1)
    input_type: Literal["video_upload", "skeleton_json"]
    source_filename: str | None = None
    qa_status: str = Field(min_length=1)
    indicator_tier: str = Field(min_length=1)
    model_loaded: bool
    raw_media_deleted: bool = True


class DatasetInfoSummary(_StrictSchema):
    """Live local availability and research metadata for an ASDInsight dataset source."""

    source: DatasetSourceName
    display_name: str = Field(min_length=1)
    available_on_disk: bool
    availability_status: DatasetAvailabilityStatus = "not_available_locally"
    local_item_count: int = Field(ge=0)
    local_file_count: int = Field(default=0, ge=0)
    local_record_count: int | None = Field(default=None, ge=0)
    local_session_count: int | None = Field(default=None, ge=0)
    local_clip_count: int | None = Field(default=None, ge=0)
    local_participant_count: int | None = Field(default=None, ge=0)
    count_notes: str = Field(default="", max_length=400)
    has_diagnostic_labels: bool = False
    requires_external_authorisation: bool = True
    integration_status: Literal["integrated", "partial_metadata_only", "not_present_locally"]
    purpose: str = Field(min_length=1)
    modalities: str = Field(min_length=1)
    annotations_scope: str = Field(min_length=1)
    cohort_scope: str = Field(min_length=1)
    diagnosis_label_scope: str = Field(min_length=1)
    known_limitations: list[str] = Field(default_factory=list)


class DashboardSummaryResponse(_StrictSchema):
    """Real application statistics and environment capabilities for the authenticated dashboard."""

    user: UserSessionResponse
    total_analyses: int = Field(ge=0)
    recent_reports: list[ReportHistoryItem] = Field(default_factory=list)
    behavioral_domains_core: int = 4
    behavioral_domains_exploratory: int = 1
    model_loaded: bool
    model_version: str | None = None
    model_status_detail: str = Field(min_length=1)
    available_local_datasets: int = Field(ge=0)
    total_registered_datasets: int = Field(ge=0)
    disclaimer: str = Field(default=NON_DIAGNOSTIC_DISCLAIMER, min_length=10)


class ResearchActivityEvaluationSummary(_StrictSchema):
    """Verified offline CV/OOF evaluation metrics read from evaluation_results.json."""

    selected_model: str | None = None
    num_valid_records: int | None = Field(default=None, ge=0)
    num_participants: int | None = Field(default=None, ge=0)
    num_classes: int | None = Field(default=None, ge=0)
    training_macro_f1_mean: float | None = Field(default=None, ge=0.0, le=1.0)
    cv_macro_f1_mean: float | None = Field(default=None, ge=0.0, le=1.0)
    cv_macro_f1_std: float | None = Field(default=None, ge=0.0, le=1.0)
    oof_macro_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    oof_balanced_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    overfitting_gap_macro_f1: float | None = None
    evaluation_note: str | None = None


class ResearchActivityProvenance(_StrictSchema):
    """Non-diagnostic provenance metadata for the approved MMASD research artifact (no server paths)."""

    task_name: str = Field(min_length=1)
    dataset_source: str = Field(min_length=1)
    modality: str = Field(min_length=1)
    target_variable: str = Field(min_length=1)
    model_name: str = Field(min_length=1)
    model_version: str = Field(min_length=1)
    feature_schema_version: str = Field(min_length=1)
    split_strategy: str = Field(min_length=1)
    artifact_id: str = Field(min_length=1)
    artifact_sha256: str = Field(min_length=64, max_length=64)
    non_diagnostic: Literal[True] = True
    experimental: Literal[True] = True
    evaluation_summary: ResearchActivityEvaluationSummary | None = None


class ResearchActivityStatusResponse(_StrictSchema):
    """Availability and governance status for the isolated MMASD activity-recognition model."""

    available: bool
    status: Literal[
        "experimental_ready",
        "artifact_missing",
        "integrity_failed",
        "incompatible_schema",
        "invalid_metadata",
    ]
    status_message: str = Field(min_length=1)
    asd_diagnostic_model_status: str = Field(default="unavailable", min_length=1)
    display_name: str = Field(default="MMASD experimental motor activity recognition", min_length=1)
    task_description: str = Field(default="11-class motor activity recognition (non-diagnostic)", min_length=1)
    classes: list[str] = Field(default_factory=list)
    expected_feature_names: list[str] = Field(default_factory=list)
    expected_feature_count: int = Field(default=0, ge=0)
    provenance: ResearchActivityProvenance | None = None
    limitations: list[str] = Field(default_factory=list)
    disclaimer: str = Field(min_length=10)


class ResearchActivityInputQuality(_StrictSchema):
    """Transparency report on feature completeness and median imputation for one prediction."""

    expected_feature_count: int = Field(ge=0)
    provided_feature_count: int = Field(ge=0)
    finite_feature_count: int = Field(ge=0)
    missing_feature_count: int = Field(ge=0)
    imputed_feature_count: int = Field(ge=0)
    finite_feature_ratio: float = Field(ge=0.0, le=1.0)
    missing_feature_names: list[str] = Field(default_factory=list)
    quality_status: Literal["sufficient", "partial_imputed"] = "sufficient"
    quality_note: str = Field(min_length=1)


class ResearchActivityClassProbability(_StrictSchema):
    """Probability assigned to one MMASD activity class by the RandomForest pipeline."""

    class_name: str = Field(min_length=1)
    display_label: str = Field(min_length=1)
    probability: float = Field(ge=0.0, le=1.0)


class ResearchActivityPredictionRequest(_StrictSchema):
    """Input payload for experimental MMASD 11-class motor activity recognition."""

    features: dict[str, float | None] | None = None
    analysis_id: str | None = Field(default=None, min_length=1, max_length=64)

    @model_validator(mode="after")
    def _require_single_source(self) -> ResearchActivityPredictionRequest:
        has_features = self.features is not None
        has_analysis_id = bool(self.analysis_id and self.analysis_id.strip())
        if has_features == has_analysis_id:
            raise ValueError("Provide exactly one of 'features' or 'analysis_id'.")
        return self


class ResearchActivityEligibleAnalysisItem(_StrictSchema):
    """Owner-scoped saved analysis summary with MMASD 27-feature eligibility inspection."""

    analysis_id: str = Field(min_length=1)
    created_at_utc: str = Field(min_length=1)
    input_type: Literal["video_upload", "skeleton_json"]
    source_filename: str | None = None
    qa_status: str = Field(min_length=1)
    eligible: bool
    eligibility_reason: str = Field(min_length=1)
    domain_compatible: bool = True
    domain_compatibility_reason: str | None = None
    expected_feature_count: int = Field(ge=0)
    finite_feature_count: int = Field(ge=0)
    missing_feature_count: int = Field(ge=0)
    kinematic_finite_count: int = Field(ge=0)
    finite_feature_ratio: float = Field(ge=0.0, le=1.0)
    will_use_median_imputation: bool
    missing_feature_names: list[str] = Field(default_factory=list)
    available_features: dict[str, float | None] = Field(default_factory=dict)
    has_ground_truth_label: Literal[False] = False
    ground_truth_note: str = Field(
        default="No verified MMASD activity ground-truth label is attached to this account analysis.",
        min_length=1,
    )


class ResearchActivityPredictionResponse(_StrictSchema):
    """Response from the isolated MMASD experimental motor activity-recognition workflow."""

    task: Literal["mmasd_experimental_motor_activity_recognition"] = (
        "mmasd_experimental_motor_activity_recognition"
    )
    non_diagnostic: Literal[True] = True
    experimental: Literal[True] = True
    asd_diagnostic_model_status: str = Field(default="unavailable", min_length=1)
    predicted_class: str = Field(min_length=1)
    predicted_class_label: str = Field(min_length=1)
    top_probability: float = Field(ge=0.0, le=1.0)
    class_probabilities: list[ResearchActivityClassProbability] = Field(default_factory=list)
    input_quality: ResearchActivityInputQuality
    provenance: ResearchActivityProvenance
    warnings: list[str] = Field(default_factory=list)
    disclaimer: str = Field(min_length=10)


class ResearchEvaluationClassMetric(_StrictSchema):
    """Per-class out-of-fold metric derived strictly from a saved confusion matrix."""

    class_name: str = Field(min_length=1)
    display_label: str = Field(min_length=1)
    support: int = Field(ge=0)
    predicted_count: int = Field(ge=0)
    true_positives: int = Field(ge=0)
    precision: float = Field(ge=0.0, le=1.0)
    recall: float = Field(ge=0.0, le=1.0)
    f1_score: float = Field(ge=0.0, le=1.0)


class ResearchEvaluationConfusionMatrix(_StrictSchema):
    """Genuine saved out-of-fold confusion matrix (never synthesized when absent)."""

    available: bool
    labels: list[str] = Field(default_factory=list)
    display_labels: list[str] = Field(default_factory=list)
    matrix: list[list[int]] = Field(default_factory=list)
    total_samples: int = Field(default=0, ge=0)
    note: str = Field(min_length=1)


class ResearchEvaluationModelReport(_StrictSchema):
    """Saved offline evaluation results for one candidate baseline model."""

    model_name: str = Field(min_length=1)
    is_selected: bool = False
    evaluation_scope: str = Field(default="validation_cv", min_length=1)
    training_macro_f1_mean: float | None = Field(default=None, ge=0.0, le=1.0)
    cv_macro_f1_mean: float | None = Field(default=None, ge=0.0, le=1.0)
    cv_macro_f1_std: float | None = Field(default=None, ge=0.0, le=1.0)
    cv_macro_f1_per_fold: list[float] = Field(default_factory=list)
    cv_balanced_accuracy_per_fold: list[float] = Field(default_factory=list)
    oof_macro_f1: float | None = Field(default=None, ge=0.0, le=1.0)
    oof_macro_precision: float | None = Field(default=None, ge=0.0, le=1.0)
    oof_macro_recall: float | None = Field(default=None, ge=0.0, le=1.0)
    oof_balanced_accuracy: float | None = Field(default=None, ge=0.0, le=1.0)
    overfitting_gap_macro_f1: float | None = None
    invalid_folds_count: int = Field(default=0, ge=0)
    confusion_matrix: ResearchEvaluationConfusionMatrix
    per_class_metrics: list[ResearchEvaluationClassMetric] = Field(default_factory=list)
    per_class_metrics_source: str = Field(min_length=1)


class ResearchEvaluationResponse(_StrictSchema):
    """Structured offline evaluation payload for the MMASD Research Evaluation Dashboard."""

    available: bool
    status: Literal[
        "evaluation_ready",
        "evaluation_missing",
        "invalid_metadata",
        "incompatible_schema",
    ]
    status_message: str = Field(min_length=1)
    non_diagnostic: Literal[True] = True
    experimental: Literal[True] = True
    asd_diagnostic_model_status: str = Field(default="unavailable", min_length=1)
    task_name: str = Field(default="mmasd_activity", min_length=1)
    dataset_source: str = Field(default="MMASD", min_length=1)
    modality: str = Field(default="romp_2d", min_length=1)
    target_variable: str = Field(default="activity_label", min_length=1)
    num_clips: int | None = Field(default=None, ge=0)
    num_participants: int | None = Field(default=None, ge=0)
    num_classes: int | None = Field(default=None, ge=0)
    classes: list[str] = Field(default_factory=list)
    class_clip_counts: dict[str, int] = Field(default_factory=dict)
    class_participant_counts: dict[str, int] = Field(default_factory=dict)
    usable_feature_count: int | None = Field(default=None, ge=0)
    split_strategy: str | None = None
    grouping_variable: str = Field(default="subject_id", min_length=1)
    evaluation_note: str | None = None
    feature_schema_version: str | None = None
    artifact_id: str | None = None
    artifact_sha256: str | None = None
    selected_model: str | None = None
    models: list[ResearchEvaluationModelReport] = Field(default_factory=list)
    unavailable_artifacts: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    disclaimer: str = Field(min_length=10)
