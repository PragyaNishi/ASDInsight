"""Phase 3 behavioral indicator feature-extraction pipeline orchestrator."""

from __future__ import annotations

from collections.abc import Sequence

from asdinsight.config import AppConfig, load_app_config
from asdinsight.features.facial_affect import extract_exploratory_facial_affect
from asdinsight.features.gaze import extract_gaze_indicators
from asdinsight.features.gestures import extract_gesture_and_posture_indicators
from asdinsight.features.repetitive_movement import extract_repetitive_movement_indicators
from asdinsight.features.response_to_name import extract_response_to_name_indicators
from asdinsight.schemas import (
    AudioCueEvent,
    BehavioralFeatures,
    FeatureExtractionResult,
    FrameLandmarks,
    LandmarkExtractionResult,
)


# Explicit feature classification so conditional/optional/non-periodic absences
# never masquerade as poor video quality or trigger false insufficient_quality gates.
OPTIONAL_SENSOR_FEATURES: frozenset[str] = frozenset(
    {
        "gaze_head__iris_offset_mean",
    }
)

PERIODICITY_DEPENDENT_FEATURES: frozenset[str] = frozenset(
    {
        "motor_repetitive__wrist_dominant_freq_hz",
        "motor_repetitive__wrist_autocorr_period_sec",
        "motor_repetitive__wrist_autocorr_peak_strength",
        "motor_repetitive__head_autocorr_period_sec",
        "motor_repetitive__head_autocorr_peak_strength",
        "motor_repetitive__bilateral_wrist_speed_corr",
    }
)

CONDITIONAL_FEATURE_PREFIXES: tuple[str, ...] = ("response_to_name__",)


def _classify_feature_missingness(
    non_exploratory_domains: Sequence[tuple[str, dict[str, float | None]]],
) -> dict[str, object]:
    """Partition non-exploratory features into core, optional, periodicity, and conditional groups."""
    core_total = 0
    missing_core: list[str] = []
    optional_unavailable: list[str] = []
    periodicity_unavailable: list[str] = []
    conditional_unavailable: list[str] = []
    all_total = 0
    all_missing = 0

    for domain_name, mapping in non_exploratory_domains:
        for key, val in mapping.items():
            full_key = f"{domain_name}__{key}"
            all_total += 1
            is_missing = val is None
            if is_missing:
                all_missing += 1

            if full_key.startswith(CONDITIONAL_FEATURE_PREFIXES):
                if is_missing:
                    conditional_unavailable.append(full_key)
                continue
            if full_key in OPTIONAL_SENSOR_FEATURES:
                if is_missing:
                    optional_unavailable.append(full_key)
                continue
            if full_key in PERIODICITY_DEPENDENT_FEATURES:
                if is_missing:
                    periodicity_unavailable.append(full_key)
                continue

            core_total += 1
            if is_missing:
                missing_core.append(full_key)

    core_missing_ratio = (len(missing_core) / float(core_total)) if core_total > 0 else 1.0
    overall_missing_ratio = (all_missing / float(all_total)) if all_total > 0 else 1.0
    return {
        "missing_feature_ratio": core_missing_ratio,
        "overall_missing_feature_ratio": overall_missing_ratio,
        "core_feature_count": core_total,
        "missing_core_feature_count": len(missing_core),
        "missing_core_features": sorted(missing_core),
        "optional_unavailable_features": sorted(optional_unavailable),
        "conditional_unavailable_features": sorted(conditional_unavailable),
        "periodicity_unavailable_features": sorted(periodicity_unavailable),
    }


def extract_behavioral_features_from_frames(
    frames: Sequence[FrameLandmarks],
    video_id: str,
    config: AppConfig | None = None,
    audio_cues: Sequence[AudioCueEvent] | None = None,
) -> FeatureExtractionResult:
    """Compute all behavioral indicator domains from a sequence of normalized FrameLandmarks."""
    cfg = config if config is not None else load_app_config()
    f_cfg = cfg.features
    warnings: list[str] = []

    num_frames = len(frames)
    valid_frames = sum(1 for f in frames if f.subject_detected)
    valid_frame_ratio = (valid_frames / float(num_frames)) if num_frames > 0 else 0.0

    gaze_head = extract_gaze_indicators(frames, f_cfg)
    motor_repetitive = extract_repetitive_movement_indicators(frames, f_cfg)
    posture_gesture = extract_gesture_and_posture_indicators(frames, f_cfg)
    response_to_name = extract_response_to_name_indicators(
        frames, f_cfg, audio_cues=audio_cues
    )
    facial_affect = extract_exploratory_facial_affect(frames, f_cfg)

    if num_frames == 0:
        warnings.append("Empty frame landmark sequence provided; all indicators are unavailable.")
    elif valid_frames == 0:
        warnings.append("No subject detections in landmark sequence; indicators could not be computed.")
    elif valid_frame_ratio < f_cfg.min_valid_frame_ratio:
        warnings.append(
            f"Valid subject frame ratio ({valid_frame_ratio:.2f}) is below configured threshold "
            f"({f_cfg.min_valid_frame_ratio:.2f})."
        )

    if not audio_cues:
        warnings.append(
            "No audio-onset cues provided; response-to-name indicators remain conditional/unmeasured."
        )
    elif response_to_name.get("cues_evaluated") == 0.0:
        warnings.append(
            "Audio cues were provided, but no valid head-yaw frames overlapped the cue windows."
        )

    if gaze_head.get("gaze_cone_ratio") is None and valid_frames > 0:
        warnings.append("Insufficient face landmarks for eye-contact/gaze-cone estimation.")

    # Compute quality-gate missingness strictly over always-expected core features.
    # Optional sensor-dependent, periodicity-dependent, and conditional response-to-name
    # features are tracked separately so valid clips without audio cues or periodic motion
    # are not falsely flagged as insufficient_quality.
    non_exploratory_domains = (
        ("gaze_head", gaze_head),
        ("motor_repetitive", motor_repetitive),
        ("posture_gesture", posture_gesture),
        ("response_to_name", response_to_name),
    )
    miss_stats = _classify_feature_missingness(non_exploratory_domains)

    features = BehavioralFeatures(
        video_id=video_id,
        schema_version=f_cfg.schema_version,
        num_frames_analyzed=num_frames,
        valid_frame_ratio=valid_frame_ratio,
        gaze_head=gaze_head,
        facial_affect=facial_affect,
        motor_repetitive=motor_repetitive,
        posture_gesture=posture_gesture,
        response_to_name=response_to_name,
        missing_feature_ratio=miss_stats["missing_feature_ratio"],  # type: ignore[arg-type]
        overall_missing_feature_ratio=miss_stats["overall_missing_feature_ratio"],  # type: ignore[arg-type]
        core_feature_count=miss_stats["core_feature_count"],  # type: ignore[arg-type]
        missing_core_feature_count=miss_stats["missing_core_feature_count"],  # type: ignore[arg-type]
        missing_core_features=miss_stats["missing_core_features"],  # type: ignore[arg-type]
        optional_unavailable_features=miss_stats["optional_unavailable_features"],  # type: ignore[arg-type]
        conditional_unavailable_features=miss_stats["conditional_unavailable_features"],  # type: ignore[arg-type]
        periodicity_unavailable_features=miss_stats["periodicity_unavailable_features"],  # type: ignore[arg-type]
        exploratory_domains=["facial_affect"],
        excluded_from_risk_score=["facial_affect"],
        warnings=warnings,
    )

    if num_frames == 0:
        return FeatureExtractionResult(
            video_id=video_id,
            schema_version=f_cfg.schema_version,
            success=False,
            features=features,
            warnings=warnings,
            error_code="empty_landmark_sequence",
            error_message="Cannot extract behavioral features from an empty landmark sequence.",
        )

    if valid_frames == 0:
        return FeatureExtractionResult(
            video_id=video_id,
            schema_version=f_cfg.schema_version,
            success=False,
            features=features,
            warnings=warnings,
            error_code="no_valid_subject_frames",
            error_message="No valid subject landmark frames were available for feature extraction.",
        )

    return FeatureExtractionResult(
        video_id=video_id,
        schema_version=f_cfg.schema_version,
        success=True,
        features=features,
        warnings=warnings,
    )


def extract_behavioral_features(
    extraction: LandmarkExtractionResult,
    config: AppConfig | None = None,
    audio_cues: Sequence[AudioCueEvent] | None = None,
) -> FeatureExtractionResult:
    """Compute behavioral indicators from a Phase 2 LandmarkExtractionResult."""
    cfg = config if config is not None else load_app_config()
    if not extraction.success and not extraction.frames:
        empty_res = extract_behavioral_features_from_frames(
            frames=[],
            video_id=extraction.video_id,
            config=cfg,
            audio_cues=audio_cues,
        )
        return empty_res.model_copy(
            update={
                "error_code": extraction.error_code or "landmark_extraction_failed",
                "error_message": extraction.error_message
                or "Upstream landmark extraction failed.",
            }
        )

    result = extract_behavioral_features_from_frames(
        frames=extraction.frames,
        video_id=extraction.video_id,
        config=cfg,
        audio_cues=audio_cues,
    )
    merged_warnings = list(dict.fromkeys([*extraction.warnings, *result.warnings]))
    updated_features = result.features.model_copy(update={"warnings": merged_warnings})
    return result.model_copy(update={"features": updated_features, "warnings": merged_warnings})
