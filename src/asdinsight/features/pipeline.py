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

    # Compute missingness strictly over model-scoring (non-exploratory) features.
    non_exploratory_domains = (
        gaze_head,
        motor_repetitive,
        posture_gesture,
        response_to_name,
    )
    total_vals = sum(len(d) for d in non_exploratory_domains)
    missing_vals = sum(1 for d in non_exploratory_domains for v in d.values() if v is None)
    missing_ratio = (missing_vals / float(total_vals)) if total_vals > 0 else 1.0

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
        missing_feature_ratio=missing_ratio,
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
