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
    "kinect_v2",
    "canonical",
]


class UpperBodySkeleton(_StrictSchema):
    """Canonical upper-body joint representation harmonized across pose backends."""

    source_format: SkeletonSourceFormat = "mediapipe_pose"
    joints: dict[UpperBodyJointName, LandmarkPoint | None] = Field(default_factory=dict)
    torso_center: LandmarkPoint | None = None
    torso_length: float | None = Field(default=None, ge=0.0)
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
    base_value: float
    predicted_score: float = Field(ge=0.0, le=1.0)
    shap_sum_check_delta: float = Field(ge=0.0)
    top_positive_factors: list[FeatureContribution] = Field(default_factory=list)
    top_negative_factors: list[FeatureContribution] = Field(default_factory=list)
    domain_attributions: dict[str, float] = Field(default_factory=dict)
    narrative_summary: str = Field(min_length=1)
    disclaimer: str = Field(default=NON_DIAGNOSTIC_DISCLAIMER, min_length=10)
