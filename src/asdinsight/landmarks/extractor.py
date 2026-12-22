"""End-to-end multimodal landmark extraction, harmonization, and QA integration."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

from asdinsight.config import AppConfig, load_app_config
from asdinsight.landmarks.backend import (
    LandmarkDetectorBackend,
    MediaPipeSolutionsBackend,
    is_valid_bgr_frame,
    select_primary_face,
)
from asdinsight.landmarks.normalizer import (
    interpolate_missing_landmarks,
    normalize_landmark_sequence,
    smooth_landmark_sequence,
)
from asdinsight.landmarks.skeleton import harmonize_upper_body
from asdinsight.schemas import FrameLandmarks, LandmarkExtractionResult, QAReport
from asdinsight.video.loader import (
    VideoLoadOutcome,
    finalize_stream_metadata,
    open_video_stream,
)
from asdinsight.video.quality import (
    IncrementalQualityAccumulator,
    LandmarkCoverageStats,
    build_failed_qa_report,
)
from asdinsight.video.sampler import SampledFrame


def _compute_max_consecutive_missing(detected_flags: Sequence[bool]) -> int:
    max_run = 0
    current = 0
    for detected in detected_flags:
        if not detected:
            current += 1
            if current > max_run:
                max_run = current
        else:
            current = 0
    return max_run


def _mean_pose_visibility(pose_landmarks: Sequence[object]) -> float | None:
    vis_vals = [
        pt.visibility  # type: ignore[attr-defined]
        for pt in pose_landmarks
        if getattr(pt, "visibility", None) is not None
    ]
    if not vis_vals:
        return None
    return float(sum(vis_vals) / len(vis_vals))


def extract_landmarks_from_frame_stream(
    frames: Iterable[SampledFrame],
    video_id: str,
    config: AppConfig | None = None,
    backend: LandmarkDetectorBackend | None = None,
    *,
    frame_observer: Callable[[SampledFrame], None] | None = None,
) -> LandmarkExtractionResult:
    """Extract, harmonize, normalize, and smooth landmarks from a lazy stream of frames."""
    cfg = config if config is not None else load_app_config()
    lm_cfg = cfg.landmarks

    owns_backend = backend is None
    detector: LandmarkDetectorBackend | None = None
    raw_frames: list[FrameLandmarks] = []
    warnings: list[str] = []
    invalid_frame_count = 0
    prev_face_center: tuple[float, float] | None = None
    saw_any_frame = False

    try:
        for sampled in frames:
            saw_any_frame = True
            if not is_valid_bgr_frame(sampled.image_bgr):
                invalid_frame_count += 1
                raw_frames.append(
                    FrameLandmarks(
                        frame_index=sampled.frame_index,
                        timestamp_sec=sampled.timestamp_sec,
                        subject_detected=False,
                    )
                )
                continue

            if frame_observer is not None:
                frame_observer(sampled)

            if detector is None:
                detector = backend if backend is not None else MediaPipeSolutionsBackend(lm_cfg)

            detections = detector.detect(sampled.image_bgr)
            face_pts, iris_left, iris_right, prev_face_center = select_primary_face(
                detections.face_candidates,
                previous_center=prev_face_center,
                enable_tracking=lm_cfg.enable_primary_subject_tracking,
            )

            pose_pts = detections.pose_landmarks
            left_hand = detections.left_hand_landmarks
            right_hand = detections.right_hand_landmarks

            upper_body = (
                harmonize_upper_body(
                    pose_pts,
                    source_format="mediapipe_pose",
                    min_visibility=lm_cfg.min_landmark_visibility,
                )
                if pose_pts
                else None
            )

            face_detected = len(face_pts) > 0
            pose_detected = len(pose_pts) > 0
            left_detected = len(left_hand) > 0
            right_detected = len(right_hand) > 0
            subject_detected = face_detected or pose_detected or left_detected or right_detected

            mean_vis = _mean_pose_visibility(pose_pts) if pose_detected else None

            raw_frames.append(
                FrameLandmarks(
                    frame_index=sampled.frame_index,
                    timestamp_sec=sampled.timestamp_sec,
                    subject_detected=subject_detected,
                    subject_track_id=0 if subject_detected else None,
                    face_detected=face_detected,
                    pose_detected=pose_detected,
                    left_hand_detected=left_detected,
                    right_hand_detected=right_detected,
                    face_landmarks=face_pts,
                    iris_left_landmarks=iris_left,
                    iris_right_landmarks=iris_right,
                    pose_landmarks=pose_pts,
                    left_hand_landmarks=left_hand,
                    right_hand_landmarks=right_hand,
                    upper_body=upper_body,
                    mean_pose_visibility=mean_vis,
                    normalized=False,
                )
            )
    finally:
        if owns_backend and detector is not None:
            detector.close()

    if not saw_any_frame:
        return LandmarkExtractionResult(
            video_id=video_id,
            schema_version=lm_cfg.schema_version,
            success=False,
            total_frames=0,
            frames_with_subject=0,
            frames_with_face=0,
            frames_with_pose=0,
            frames_with_left_hand=0,
            frames_with_right_hand=0,
            subject_coverage_ratio=0.0,
            face_coverage_ratio=0.0,
            pose_coverage_ratio=0.0,
            max_consecutive_missing_frames=0,
            mean_pose_visibility=None,
            frames=[],
            warnings=["No sampled frames were provided for landmark extraction."],
            error_code="empty_frames",
            error_message="Cannot extract landmarks from an empty frame sequence.",
        )

    # 1. Interpolate short missing gaps before coordinate normalization.
    interpolated_frames = interpolate_missing_landmarks(
        raw_frames,
        max_gap_frames=lm_cfg.max_interpolation_gap_frames,
    )

    # 2. Normalize each detected frame relative to torso center/length (with clip-median fallback).
    normalized_frames = normalize_landmark_sequence(
        interpolated_frames,
        eps=lm_cfg.normalization_eps,
    )

    # 3. Apply temporal smoothing while strictly preserving frame indices & timestamps.
    processed_frames = smooth_landmark_sequence(
        normalized_frames,
        method=lm_cfg.smoothing_method,
        alpha=lm_cfg.smoothing_alpha,
        window=lm_cfg.smoothing_window_frames,
    )

    total_frames = len(processed_frames)
    frames_with_subject = sum(1 for f in processed_frames if f.subject_detected)
    frames_with_face = sum(1 for f in processed_frames if f.face_detected)
    frames_with_pose = sum(1 for f in processed_frames if f.pose_detected)
    frames_with_left = sum(1 for f in processed_frames if f.left_hand_detected)
    frames_with_right = sum(1 for f in processed_frames if f.right_hand_detected)

    subject_cov = frames_with_subject / float(total_frames)
    face_cov = frames_with_face / float(total_frames)
    pose_cov = frames_with_pose / float(total_frames)
    max_missing_run = _compute_max_consecutive_missing(
        [f.subject_detected for f in processed_frames]
    )

    vis_samples = [
        f.mean_pose_visibility for f in processed_frames if f.mean_pose_visibility is not None
    ]
    overall_mean_vis = float(sum(vis_samples) / len(vis_samples)) if vis_samples else None

    if invalid_frame_count > 0:
        warnings.append(f"Skipped {invalid_frame_count} invalid or malformed image frame(s).")
    if frames_with_face == 0:
        warnings.append("No face landmarks were detected in any frame.")
    if frames_with_pose == 0:
        warnings.append("No pose landmarks were detected in any frame.")
    if frames_with_left == 0 and frames_with_right == 0:
        warnings.append("No hand landmarks were detected (hands occluded or out of frame).")
    if overall_mean_vis is not None and overall_mean_vis < lm_cfg.min_landmark_visibility:
        warnings.append(
            f"Mean pose landmark visibility ({overall_mean_vis:.2f}) is below threshold "
            f"({lm_cfg.min_landmark_visibility:.2f})."
        )

    success = frames_with_subject > 0
    error_code = None if success else "no_landmarks_detected"
    error_message = (
        None
        if success
        else "No face, pose, or hand landmarks were detected in any sampled frame."
    )

    return LandmarkExtractionResult(
        video_id=video_id,
        schema_version=lm_cfg.schema_version,
        success=success,
        total_frames=total_frames,
        frames_with_subject=frames_with_subject,
        frames_with_face=frames_with_face,
        frames_with_pose=frames_with_pose,
        frames_with_left_hand=frames_with_left,
        frames_with_right_hand=frames_with_right,
        subject_coverage_ratio=subject_cov,
        face_coverage_ratio=face_cov,
        pose_coverage_ratio=pose_cov,
        max_consecutive_missing_frames=max_missing_run,
        mean_pose_visibility=overall_mean_vis,
        frames=processed_frames,
        warnings=warnings,
        error_code=error_code,
        error_message=error_message,
    )


def to_landmark_coverage_stats(result: LandmarkExtractionResult) -> LandmarkCoverageStats:
    """Convert LandmarkExtractionResult into Phase 1 LandmarkCoverageStats for QAReport."""
    return LandmarkCoverageStats(
        subject_coverage_ratio=result.subject_coverage_ratio,
        face_coverage_ratio=result.face_coverage_ratio,
        pose_coverage_ratio=result.pose_coverage_ratio,
        max_consecutive_missing_frames=result.max_consecutive_missing_frames,
    )


def extract_landmarks_from_frames(
    frames: Sequence[SampledFrame],
    video_id: str,
    config: AppConfig | None = None,
    backend: LandmarkDetectorBackend | None = None,
) -> LandmarkExtractionResult:
    """Extract, harmonize, normalize, and smooth landmarks from sampled video frames."""
    return extract_landmarks_from_frame_stream(
        frames=frames,
        video_id=video_id,
        config=config,
        backend=backend,
    )


def extract_landmarks_from_video(
    path: Path | str,
    config: AppConfig | None = None,
    video_id: str | None = None,
    backend: LandmarkDetectorBackend | None = None,
) -> tuple[VideoLoadOutcome, QAReport, LandmarkExtractionResult]:
    """Run single-pass streaming video QA + landmark extraction without buffering raw frames."""
    cfg = config if config is not None else load_app_config()
    acc = IncrementalQualityAccumulator()

    with open_video_stream(path=path, config=cfg, video_id=video_id) as stream:
        if not stream.success or stream.metadata is None or stream.frame_iterator is None or stream.stats is None:
            outcome = VideoLoadOutcome(
                video_id=stream.video_id,
                path=stream.path,
                success=False,
                error_code=stream.error_code,
                error_message=stream.error_message,
            )
            failed_qa = build_failed_qa_report(
                video_id=stream.video_id,
                path=stream.path,
                error_code=stream.error_code,
                error_message=stream.error_message,
            )
            empty_result = LandmarkExtractionResult(
                video_id=stream.video_id,
                schema_version=cfg.landmarks.schema_version,
                success=False,
                total_frames=0,
                frames_with_subject=0,
                frames_with_face=0,
                frames_with_pose=0,
                frames_with_left_hand=0,
                frames_with_right_hand=0,
                subject_coverage_ratio=0.0,
                face_coverage_ratio=0.0,
                pose_coverage_ratio=0.0,
                max_consecutive_missing_frames=0,
                mean_pose_visibility=None,
                frames=[],
                warnings=[],
                error_code=stream.error_code or "video_ingestion_failed",
                error_message=stream.error_message
                or "Video could not be ingested for landmark extraction.",
            )
            return outcome, failed_qa, empty_result

        extraction = extract_landmarks_from_frame_stream(
            frames=stream.frame_iterator,
            video_id=stream.video_id,
            config=cfg,
            backend=backend,
            frame_observer=lambda sampled: acc.update(sampled.image_bgr),
        )
        metadata = finalize_stream_metadata(
            stream.metadata,
            stream.stats,
            has_known_frame_count=stream.has_known_frame_count,
        )
        qa_report = acc.finalize(
            video_id=stream.video_id,
            metadata=metadata,
            config=cfg,
            decode_failures=stream.stats.decode_failures,
            landmark_coverage=to_landmark_coverage_stats(extraction),
        )
        outcome = VideoLoadOutcome(
            video_id=stream.video_id,
            path=stream.path,
            success=True,
            metadata=metadata,
            sampling=None,
        )
        return outcome, qa_report, extraction
