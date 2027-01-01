"""Validated configuration loading for ASDInsight runtime and training pipelines."""

from __future__ import annotations

from contextvars import ContextVar
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    InitSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_APP_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"
DEFAULT_TRAINING_CONFIG_PATH = PROJECT_ROOT / "configs" / "training.yaml"
_YAML_DATA_CTX: ContextVar[dict[str, Any] | None] = ContextVar("_YAML_DATA_CTX", default=None)


class _YamlBaseSettings(BaseSettings):
    """Base settings class ensuring environment variables override YAML defaults."""

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        yaml_data = _YAML_DATA_CTX.get()
        sources: list[PydanticBaseSettingsSource] = [
            init_settings,
            env_settings,
            dotenv_settings,
            file_secret_settings,
        ]
        if yaml_data:
            sources.append(InitSettingsSource(settings_cls, init_kwargs=yaml_data))
        return tuple(sources)


def _load_yaml_dict(path: Path) -> dict[str, Any]:
    """Read a YAML file and return a top-level mapping."""
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Configuration root must be a YAML mapping in {path}")
    return data


class AppMetaConfig(BaseModel):
    """General runtime application settings."""

    name: str = "ASDInsight"
    environment: Literal["local", "dev", "staging", "prod"] = "local"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    temp_dir: Path = Path("tmp")
    reports_dir: Path = Path("reports")
    database_path: Path = Path("data/state/asdinsight_state.sqlite3")
    temp_file_ttl_hours: int = Field(default=2, ge=1, le=168)
    allow_public_demo_analysis: bool = False
    session_cookie_secure: bool = False
    csrf_enabled: bool = True
    auth_rate_limit_max_attempts: int = Field(default=10, ge=1, le=500)
    auth_rate_limit_window_sec: int = Field(default=60, ge=5, le=3600)
    demo_user_ttl_hours: int = Field(default=24, ge=1, le=720)
    session_cleanup_interval_sec: int = Field(default=300, ge=10, le=86400)
    portfolio_mode: bool = False
    allowed_hosts: str | list[str] = Field(
        default_factory=lambda: ["localhost", "127.0.0.1", "testserver", "::1"],
    )
    max_request_body_kb: int = Field(default=1024, ge=64, le=204800)
    portfolio_guest_session_ttl_hours: int = Field(default=2, ge=1, le=2)
    max_active_demo_users: int = Field(default=200, ge=1, le=10000)
    max_reports_per_demo_user: int = Field(default=15, ge=1, le=200)

    @field_validator("allowed_hosts", mode="after")
    @classmethod
    def _parse_allowed_hosts(cls, value: Any) -> list[str]:
        if isinstance(value, str):
            hosts = [h.strip() for h in value.split(",") if h.strip()]
            return hosts or ["localhost"]
        return [str(h).strip() for h in value if str(h).strip()] or ["localhost"]


class VideoConfig(BaseModel):
    """Video ingestion and frame-sampling limits."""

    allowed_extensions: list[str] = Field(
        default_factory=lambda: [".mp4", ".mov", ".avi", ".webm"],
        min_length=1,
    )
    max_file_size_mb: int = Field(default=150, ge=1, le=2048)
    min_duration_sec: float = Field(default=10.0, gt=0.0)
    max_duration_sec: float = Field(default=180.0, gt=0.0)
    target_sample_fps: float = Field(default=15.0, gt=0.0, le=60.0)
    max_sampled_frames: int = Field(default=2700, ge=1)
    resize_max_width: int = Field(default=960, ge=160)
    resize_max_height: int = Field(default=720, ge=120)

    @field_validator("allowed_extensions")
    @classmethod
    def _normalize_extensions(cls, value: list[str]) -> list[str]:
        normalized = []
        for ext in value:
            cleaned = ext.strip().lower()
            if not cleaned.startswith("."):
                cleaned = f".{cleaned}"
            normalized.append(cleaned)
        return normalized

    @model_validator(mode="after")
    def _validate_duration_bounds(self) -> VideoConfig:
        if self.min_duration_sec >= self.max_duration_sec:
            raise ValueError("video.min_duration_sec must be less than video.max_duration_sec")
        return self


class QualityConfig(BaseModel):
    """Automated video quality assurance thresholds."""

    min_width: int = Field(default=320, ge=64)
    min_height: int = Field(default=240, ge=64)
    min_fps: float = Field(default=10.0, gt=0.0)
    min_brightness: float = Field(default=35.0, ge=0.0, le=255.0)
    max_brightness: float = Field(default=230.0, ge=0.0, le=255.0)
    min_blur_variance: float = Field(default=40.0, ge=0.0)
    min_subject_coverage_ratio: float = Field(default=0.60, ge=0.0, le=1.0)
    min_face_coverage_ratio: float = Field(default=0.45, ge=0.0, le=1.0)
    min_pose_coverage_ratio: float = Field(default=0.55, ge=0.0, le=1.0)
    max_consecutive_missing_frames: int = Field(default=30, ge=0)

    @model_validator(mode="after")
    def _validate_brightness_bounds(self) -> QualityConfig:
        if self.min_brightness >= self.max_brightness:
            raise ValueError("quality.min_brightness must be less than quality.max_brightness")
        return self


class LandmarkConfig(BaseModel):
    """MediaPipe landmark extraction, harmonization, and normalization configuration."""

    schema_version: str = Field(default="1.0.0", min_length=1)
    static_image_mode: bool = False
    pose_model_complexity: Literal[0, 1, 2] = 1
    refine_face_landmarks: bool = True
    max_num_faces: int = Field(default=2, ge=1, le=5)
    max_num_hands: int = Field(default=2, ge=1, le=4)
    min_face_detection_confidence: float = Field(default=0.50, ge=0.0, le=1.0)
    min_face_presence_confidence: float = Field(default=0.50, ge=0.0, le=1.0)
    min_pose_detection_confidence: float = Field(default=0.50, ge=0.0, le=1.0)
    min_pose_presence_confidence: float = Field(default=0.50, ge=0.0, le=1.0)
    min_hand_detection_confidence: float = Field(default=0.50, ge=0.0, le=1.0)
    min_hand_presence_confidence: float = Field(default=0.50, ge=0.0, le=1.0)
    min_landmark_visibility: float = Field(default=0.50, ge=0.0, le=1.0)
    max_interpolation_gap_frames: int = Field(default=5, ge=0, le=60)
    smoothing_method: Literal["ema", "moving_average", "none"] = "ema"
    smoothing_alpha: float = Field(default=0.60, gt=0.0, le=1.0)
    smoothing_window_frames: int = Field(default=5, ge=1, le=31)
    normalization_eps: float = Field(default=1e-4, gt=0.0, le=0.1)
    enable_primary_subject_tracking: bool = True


class FeatureConfig(BaseModel):
    """Behavioral indicator feature engineering configuration."""

    schema_version: str = Field(default="1.0.0", min_length=1)
    smoothing_window_frames: int = Field(default=5, ge=1, le=61)
    min_valid_frame_ratio: float = Field(default=0.55, ge=0.0, le=1.0)
    fft_min_freq_hz: float = Field(default=0.5, gt=0.0)
    fft_max_freq_hz: float = Field(default=7.0, gt=0.0)
    max_consecutive_gap_sec: float = Field(default=0.5, gt=0.0, le=10.0)
    min_segment_frames: int = Field(default=8, ge=3, le=300)

    # Eye contact / gaze cone thresholds
    gaze_max_yaw_deg: float = Field(default=20.0, gt=0.0, le=90.0)
    gaze_max_pitch_deg: float = Field(default=18.0, gt=0.0, le=90.0)
    gaze_max_iris_offset_ratio: float = Field(default=0.25, gt=0.0, le=1.0)

    # Repetitive movement autocorrelation bounds
    autocorr_min_lag_sec: float = Field(default=0.15, gt=0.0)
    autocorr_max_lag_sec: float = Field(default=2.0, gt=0.0)
    autocorr_min_peak: float = Field(default=0.30, ge=0.0, le=1.0)

    # Gesture detection thresholds
    pointing_min_arm_extension_ratio: float = Field(default=0.70, gt=0.0, le=3.0)
    pointing_min_hold_sec: float = Field(default=0.40, gt=0.0, le=10.0)
    wave_min_cycles: int = Field(default=2, ge=1, le=20)
    wave_min_freq_hz: float = Field(default=0.8, gt=0.0)
    wave_max_freq_hz: float = Field(default=5.0, gt=0.0)
    showing_min_wrist_elevation_ratio: float = Field(default=0.15, ge=-1.0, le=2.0)
    showing_min_hold_sec: float = Field(default=0.50, gt=0.0, le=10.0)
    gesture_cooldown_sec: float = Field(default=0.50, ge=0.0, le=10.0)

    # Conditional response-to-name orienting thresholds
    response_window_sec: float = Field(default=4.0, gt=0.0, le=30.0)
    response_baseline_window_sec: float = Field(default=0.5, gt=0.0, le=5.0)
    response_min_yaw_delta_deg: float = Field(default=12.0, gt=0.0, le=90.0)

    # Exploratory domains (explicitly excluded from ML risk scoring)
    include_exploratory_facial_affect: bool = True

    @model_validator(mode="after")
    def _validate_feature_bounds(self) -> FeatureConfig:
        if self.fft_min_freq_hz >= self.fft_max_freq_hz:
            raise ValueError("features.fft_min_freq_hz must be less than features.fft_max_freq_hz")
        if self.autocorr_min_lag_sec >= self.autocorr_max_lag_sec:
            raise ValueError(
                "features.autocorr_min_lag_sec must be less than features.autocorr_max_lag_sec"
            )
        if self.wave_min_freq_hz >= self.wave_max_freq_hz:
            raise ValueError("features.wave_min_freq_hz must be less than features.wave_max_freq_hz")
        return self


class InferenceConfig(BaseModel):
    """Model bundle loading and screening tier thresholds."""

    model_bundle_dir: Path = Path("artifacts/models/latest")
    inconclusive_low_threshold: float = Field(default=0.35, ge=0.0, le=1.0)
    inconclusive_high_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    max_missing_feature_ratio: float = Field(default=0.25, ge=0.0, le=1.0)
    disclaimer: str = Field(
        default=(
            "ASDInsight provides quantitative behavioral indicator observations for "
            "early screening support and research only. It is not a medical or "
            "clinical diagnosis. Consult a qualified pediatric specialist or "
            "clinician for formal evaluation."
        ),
        min_length=10,
    )

    @model_validator(mode="after")
    def _validate_inconclusive_band(self) -> InferenceConfig:
        if self.inconclusive_low_threshold >= self.inconclusive_high_threshold:
            raise ValueError(
                "inference.inconclusive_low_threshold must be less than "
                "inference.inconclusive_high_threshold"
            )
        return self


class ReportingConfig(BaseModel):
    """PDF report and explanation chart settings."""

    chart_dpi: int = Field(default=150, ge=72, le=600)
    top_shap_factors: int = Field(default=6, ge=1, le=30)
    include_qa_details: bool = True


class AppConfig(_YamlBaseSettings):
    """Top-level validated runtime configuration for ASDInsight."""

    model_config = SettingsConfigDict(
        env_prefix="ASDINSIGHT_",
        env_nested_delimiter="__",
        extra="forbid",
    )

    app: AppMetaConfig = Field(default_factory=AppMetaConfig)
    video: VideoConfig = Field(default_factory=VideoConfig)
    quality: QualityConfig = Field(default_factory=QualityConfig)
    landmarks: LandmarkConfig = Field(default_factory=LandmarkConfig)
    features: FeatureConfig = Field(default_factory=FeatureConfig)
    inference: InferenceConfig = Field(default_factory=InferenceConfig)
    reporting: ReportingConfig = Field(default_factory=ReportingConfig)


class ReproducibilityConfig(BaseModel):
    """Deterministic training and artifact provenance settings."""

    random_seed: int = Field(default=42, ge=0)
    deterministic_algorithms: bool = True
    artifacts_output_dir: Path = Path("artifacts/models")
    save_cv_predictions: bool = True


class DatasetConfig(BaseModel):
    """Dataset paths and participant-ID enforcement settings."""

    raw_data_dir: Path = Path("data/raw")
    processed_data_dir: Path = Path("data/processed")
    supported_sources: list[str] = Field(
        default_factory=lambda: ["MMASD", "SSBD", "ChildPlay_Gaze", "DREAM", "MMDB_RTN"],
        min_length=1,
    )
    require_subject_id: bool = True
    min_samples_per_subject: int = Field(default=1, ge=1)
    drop_missing_target: bool = True
    train_fraction: float = Field(default=0.70, gt=0.0, lt=1.0)
    val_fraction: float = Field(default=0.15, ge=0.0, lt=1.0)
    test_fraction: float = Field(default=0.15, gt=0.0, lt=1.0)
    e1_min_joint_availability: float = Field(default=0.50, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _validate_split_fractions(self) -> DatasetConfig:
        total = self.train_fraction + self.val_fraction + self.test_fraction
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"datasets split fractions must sum to 1.0, got {total:.4f}"
            )
        return self


class CrossValidationConfig(BaseModel):
    """Participant-level (subject-grouped) cross-validation configuration."""

    strategy: Literal["stratified_group_kfold", "group_kfold", "leave_one_group_out"] = (
        "stratified_group_kfold"
    )
    n_splits: int = Field(default=5, ge=2, le=20)
    group_column: str = Field(default="subject_id", min_length=1)
    target_column: str = Field(default="label", min_length=1)
    source_column: str = Field(default="dataset_source", min_length=1)
    nested_cv: bool = True
    inner_n_splits: int = Field(default=3, ge=2, le=10)
    enable_leave_one_dataset_out: bool = True
    enable_source_leakage_audit: bool = True


class AugmentationConfig(BaseModel):
    """Training-fold-only pose-space augmentation settings."""

    enabled: bool = True
    copies_per_sample: int = Field(default=2, ge=0, le=20)
    jitter_std: float = Field(default=0.015, ge=0.0, le=0.2)
    scale_min: float = Field(default=0.90, gt=0.1, le=2.0)
    scale_max: float = Field(default=1.10, gt=0.1, le=3.0)
    max_rotation_deg: float = Field(default=10.0, ge=0.0, le=45.0)
    temporal_crop_min_ratio: float = Field(default=0.75, gt=0.1, le=1.0)

    @model_validator(mode="after")
    def _validate_scale_bounds(self) -> AugmentationConfig:
        if self.scale_min > self.scale_max:
            raise ValueError("augmentation.scale_min must be <= augmentation.scale_max")
        return self


class ThresholdTuningConfig(BaseModel):
    """Validation-fold-only sensitivity-oriented threshold tuning settings."""

    target_sensitivity: float = Field(default=0.80, gt=0.0, le=1.0)
    min_specificity: float = Field(default=0.30, ge=0.0, le=1.0)


class ModelSelectionConfig(BaseModel):
    """Parsimonious model selection and bootstrap CI evaluation settings."""

    rule: Literal["1_se_parsimony", "best_score"] = "1_se_parsimony"
    bootstrap_samples: int = Field(default=200, ge=20, le=5000)
    bootstrap_confidence_level: float = Field(default=0.95, gt=0.5, lt=1.0)


class ExplainabilityConfig(BaseModel):
    """SHAP and sequence saliency explanation settings."""

    top_k_features: int = Field(default=6, ge=1, le=30)
    kernel_background_samples: int = Field(default=50, ge=5, le=500)
    run_sanity_check: bool = True


class ModelTrainingConfig(BaseModel):
    """Candidate estimator, calibration, and evaluation metric settings."""

    candidate_models: list[
        Literal[
            "logistic_regression",
            "random_forest",
            "svm_rbf",
            "extra_trees",
            "hist_gradient_boosting",
            "temporal_cnn_gru",
            "temporal_stgcn_attention",
        ]
    ] = Field(
        default_factory=lambda: [
            "logistic_regression",
            "random_forest",
            "svm_rbf",
            "extra_trees",
            "hist_gradient_boosting",
        ],
        min_length=1,
    )
    enable_temporal_models: bool = False
    temporal_backend: Literal["numpy_sklearn", "torch"] = "numpy_sklearn"
    max_sequence_frames: int = Field(default=64, ge=8, le=512)
    class_weight: Literal["balanced"] | None = "balanced"
    imputation_strategy: Literal["median", "mean"] = "median"
    calibration_method: Literal["sigmoid", "isotonic"] = "sigmoid"
    calibration_cv: int = Field(default=3, ge=2, le=10)
    calibrate_probabilities: bool = True
    primary_metric: Literal["roc_auc", "average_precision", "balanced_accuracy"] = "roc_auc"
    secondary_metrics: list[str] = Field(
        default_factory=lambda: [
            "average_precision",
            "brier_score",
            "balanced_accuracy",
            "expected_calibration_error",
        ]
    )
    augmentation: AugmentationConfig = Field(default_factory=AugmentationConfig)
    threshold_tuning: ThresholdTuningConfig = Field(default_factory=ThresholdTuningConfig)
    selection: ModelSelectionConfig = Field(default_factory=ModelSelectionConfig)
    explainability: ExplainabilityConfig = Field(default_factory=ExplainabilityConfig)


class TrainingConfig(_YamlBaseSettings):
    """Top-level validated offline training and cross-validation configuration."""

    model_config = SettingsConfigDict(
        env_prefix="ASDINSIGHT_TRAIN_",
        env_nested_delimiter="__",
        extra="forbid",
    )

    reproducibility: ReproducibilityConfig = Field(default_factory=ReproducibilityConfig)
    datasets: DatasetConfig = Field(default_factory=DatasetConfig)
    cross_validation: CrossValidationConfig = Field(default_factory=CrossValidationConfig)
    modeling: ModelTrainingConfig = Field(default_factory=ModelTrainingConfig)


def _load_settings(
    settings_cls: type[_YamlBaseSettings],
    path: Path | str | None,
    default_path: Path,
) -> Any:
    """Load YAML defaults into context so env vars take precedence over YAML."""
    config_path = Path(path) if path is not None else default_path
    raw = _load_yaml_dict(config_path)
    token = _YAML_DATA_CTX.set(raw)
    try:
        return settings_cls()
    finally:
        _YAML_DATA_CTX.reset(token)


def load_app_config(path: Path | str | None = None) -> AppConfig:
    """Load and validate runtime configuration from YAML plus environment overrides."""
    return _load_settings(AppConfig, path, DEFAULT_APP_CONFIG_PATH)


def load_training_config(path: Path | str | None = None) -> TrainingConfig:
    """Load and validate training configuration from YAML plus environment overrides."""
    return _load_settings(TrainingConfig, path, DEFAULT_TRAINING_CONFIG_PATH)
