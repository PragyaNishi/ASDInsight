"""Automated video quality assurance (brightness, blur, duration, resolution, integrity)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from asdinsight.config import AppConfig, load_app_config
from asdinsight.schemas import QACheckResult, QAReport, VideoMetadata
from asdinsight.video.loader import (
    VideoLoadOutcome,
    finalize_stream_metadata,
    open_video_stream,
)
from asdinsight.video.sampler import SampledFrame


class IncrementalQualityAccumulator:
    """O(1)-memory running accumulator for frame brightness and sharpness metrics."""

    def __init__(self) -> None:
        self.frame_count: int = 0
        self._brightness_sum: float = 0.0
        self._blur_sum: float = 0.0

    def update(self, frame_bgr: np.ndarray) -> None:
        import cv2

        gray = _to_grayscale(frame_bgr)
        self._brightness_sum += float(np.mean(gray))
        self._blur_sum += float(cv2.Laplacian(gray, cv2.CV_64F).var())
        self.frame_count += 1

    @property
    def brightness_mean(self) -> float | None:
        return (self._brightness_sum / self.frame_count) if self.frame_count > 0 else None

    @property
    def blur_score(self) -> float | None:
        return (self._blur_sum / self.frame_count) if self.frame_count > 0 else None

    def finalize(
        self,
        *,
        video_id: str,
        metadata: VideoMetadata,
        config: AppConfig | None = None,
        decode_failures: int = 0,
        landmark_coverage: LandmarkCoverageStats | None = None,
    ) -> QAReport:
        return _build_qa_report(
            video_id=video_id,
            metadata=metadata,
            frame_count=self.frame_count,
            brightness_mean=self.brightness_mean,
            blur_score=self.blur_score,
            config=config,
            decode_failures=decode_failures,
            landmark_coverage=landmark_coverage,
        )


@dataclass(frozen=True)
class LandmarkCoverageStats:
    """Optional subject/face/pose coverage metrics supplied by Phase 2 landmark extraction."""

    subject_coverage_ratio: float
    face_coverage_ratio: float
    pose_coverage_ratio: float
    max_consecutive_missing_frames: int


def _to_grayscale(frame_bgr: np.ndarray) -> np.ndarray:
    """Convert a BGR or single-channel image to 2D grayscale."""
    if frame_bgr.ndim == 2:
        return frame_bgr
    import cv2

    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)


def compute_frame_brightness(frame_bgr: np.ndarray) -> float:
    """Compute mean pixel luminance (0-255) for a single frame."""
    if frame_bgr.size == 0:
        raise ValueError("Cannot compute brightness of an empty frame")
    gray = _to_grayscale(frame_bgr)
    return float(np.mean(gray))


def compute_frame_blur(frame_bgr: np.ndarray) -> float:
    """Compute sharpness score via Laplacian variance (higher means sharper)."""
    if frame_bgr.size == 0:
        raise ValueError("Cannot compute blur of an empty frame")
    gray = _to_grayscale(frame_bgr)
    import cv2

    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _record_check(
    checks: list[QACheckResult],
    warnings: list[str],
    failure_reasons: list[str],
    *,
    name: str,
    passed: bool,
    severity: str,
    measured_value: float | str | None,
    threshold: str | None,
    message: str,
) -> None:
    """Append a QACheckResult and route failure/warning messages consistently."""
    checks.append(
        QACheckResult(
            name=name,
            passed=passed,
            severity=severity,  # type: ignore[arg-type]
            measured_value=measured_value,
            threshold=threshold,
            message=message,
        )
    )
    if not passed and severity == "error":
        failure_reasons.append(message)
    elif severity == "warning":
        warnings.append(message)


def _build_qa_report(
    video_id: str,
    metadata: VideoMetadata,
    *,
    frame_count: int,
    brightness_mean: float | None,
    blur_score: float | None,
    config: AppConfig | None = None,
    decode_failures: int = 0,
    landmark_coverage: LandmarkCoverageStats | None = None,
) -> QAReport:
    """Evaluate technical and visual quality metrics from pre-aggregated frame statistics."""
    cfg = config if config is not None else load_app_config()
    q_cfg = cfg.quality
    v_cfg = cfg.video

    checks: list[QACheckResult] = []
    warnings: list[str] = []
    failure_reasons: list[str] = []

    # 1. Duration bounds
    duration_ok = v_cfg.min_duration_sec <= metadata.duration_sec <= v_cfg.max_duration_sec
    _record_check(
        checks,
        warnings,
        failure_reasons,
        name="video_duration",
        passed=duration_ok,
        severity="info" if duration_ok else "error",
        measured_value=round(metadata.duration_sec, 3),
        threshold=f"[{v_cfg.min_duration_sec}, {v_cfg.max_duration_sec}] sec",
        message=(
            f"Video duration ({metadata.duration_sec:.2f}s) is within allowed bounds."
            if duration_ok
            else f"Video duration ({metadata.duration_sec:.2f}s) is outside allowed range "
            f"[{v_cfg.min_duration_sec:.1f}s, {v_cfg.max_duration_sec:.1f}s]."
        ),
    )

    # 2. Resolution check
    res_ok = metadata.width >= q_cfg.min_width and metadata.height >= q_cfg.min_height
    _record_check(
        checks,
        warnings,
        failure_reasons,
        name="min_resolution",
        passed=res_ok,
        severity="info" if res_ok else "error",
        measured_value=f"{metadata.width}x{metadata.height}",
        threshold=f">={q_cfg.min_width}x{q_cfg.min_height}",
        message=(
            f"Resolution {metadata.width}x{metadata.height} meets minimum requirement."
            if res_ok
            else f"Resolution {metadata.width}x{metadata.height} is below minimum "
            f"{q_cfg.min_width}x{q_cfg.min_height}."
        ),
    )

    # 3. Frame rate check
    fps_ok = metadata.fps >= q_cfg.min_fps
    _record_check(
        checks,
        warnings,
        failure_reasons,
        name="min_fps",
        passed=fps_ok,
        severity="info" if fps_ok else "error",
        measured_value=round(metadata.fps, 2),
        threshold=f">={q_cfg.min_fps}",
        message=(
            f"Frame rate ({metadata.fps:.2f} FPS) meets minimum requirement."
            if fps_ok
            else f"Frame rate ({metadata.fps:.2f} FPS) is below minimum {q_cfg.min_fps:.1f} FPS."
        ),
    )

    # 4. Frame decode integrity
    has_frames = frame_count > 0
    if not has_frames:
        _record_check(
            checks,
            warnings,
            failure_reasons,
            name="frame_decode_integrity",
            passed=False,
            severity="error",
            measured_value=0,
            threshold=">=1 sampled frame",
            message="No sampled frames are available for visual quality analysis.",
        )
    elif decode_failures > 0:
        _record_check(
            checks,
            warnings,
            failure_reasons,
            name="frame_decode_integrity",
            passed=True,
            severity="warning",
            measured_value=decode_failures,
            threshold="0 decode failures",
            message=f"Decoded {frame_count} frames with {decode_failures} frame read failure(s).",
        )
    else:
        _record_check(
            checks,
            warnings,
            failure_reasons,
            name="frame_decode_integrity",
            passed=True,
            severity="info",
            measured_value=frame_count,
            threshold=">=1 sampled frame",
            message=f"All {frame_count} sampled frames decoded cleanly.",
        )

    # 5. Brightness & 6. Blur (only when frames exist)
    if has_frames and brightness_mean is not None and blur_score is not None:
        brightness_ok = q_cfg.min_brightness <= brightness_mean <= q_cfg.max_brightness
        _record_check(
            checks,
            warnings,
            failure_reasons,
            name="brightness",
            passed=brightness_ok,
            severity="info" if brightness_ok else "error",
            measured_value=round(brightness_mean, 2),
            threshold=f"[{q_cfg.min_brightness}, {q_cfg.max_brightness}]",
            message=(
                f"Mean brightness ({brightness_mean:.1f}) is within acceptable range."
                if brightness_ok
                else f"Mean brightness ({brightness_mean:.1f}) is outside acceptable range "
                f"[{q_cfg.min_brightness:.1f}, {q_cfg.max_brightness:.1f}] "
                "(video is too dark or overexposed)."
            ),
        )

        blur_ok = blur_score >= q_cfg.min_blur_variance
        _record_check(
            checks,
            warnings,
            failure_reasons,
            name="sharpness_blur",
            passed=blur_ok,
            severity="info" if blur_ok else "error",
            measured_value=round(blur_score, 2),
            threshold=f">={q_cfg.min_blur_variance}",
            message=(
                f"Sharpness score ({blur_score:.1f}) meets minimum threshold."
                if blur_ok
                else f"Video appears overly blurry (Laplacian variance {blur_score:.1f} < "
                f"{q_cfg.min_blur_variance:.1f})."
            ),
        )

    # 7. Landmark / subject coverage (evaluated when Phase 2 coverage is supplied)
    if landmark_coverage is None:
        subject_cov = 0.0
        face_cov = 0.0
        pose_cov = 0.0
        _record_check(
            checks,
            warnings,
            failure_reasons,
            name="landmark_coverage",
            passed=True,
            severity="info",
            measured_value="not_evaluated",
            threshold=f"subject>={q_cfg.min_subject_coverage_ratio}",
            message="Subject/face/pose landmark coverage is deferred to landmark extraction.",
        )
    else:
        subject_cov = landmark_coverage.subject_coverage_ratio
        face_cov = landmark_coverage.face_coverage_ratio
        pose_cov = landmark_coverage.pose_coverage_ratio

        cov_checks = [
            (
                "subject_coverage",
                subject_cov >= q_cfg.min_subject_coverage_ratio,
                round(subject_cov, 3),
                f">={q_cfg.min_subject_coverage_ratio}",
                "Subject coverage ratio",
            ),
            (
                "face_coverage",
                face_cov >= q_cfg.min_face_coverage_ratio,
                round(face_cov, 3),
                f">={q_cfg.min_face_coverage_ratio}",
                "Face coverage ratio",
            ),
            (
                "pose_coverage",
                pose_cov >= q_cfg.min_pose_coverage_ratio,
                round(pose_cov, 3),
                f">={q_cfg.min_pose_coverage_ratio}",
                "Pose coverage ratio",
            ),
            (
                "consecutive_missing_frames",
                landmark_coverage.max_consecutive_missing_frames
                <= q_cfg.max_consecutive_missing_frames,
                landmark_coverage.max_consecutive_missing_frames,
                f"<={q_cfg.max_consecutive_missing_frames}",
                "Max consecutive missing frames",
            ),
        ]
        for cname, c_ok, c_val, c_thresh, label in cov_checks:
            _record_check(
                checks,
                warnings,
                failure_reasons,
                name=cname,
                passed=c_ok,
                severity="info" if c_ok else "error",
                measured_value=c_val,
                threshold=c_thresh,
                message=(
                    f"{label} ({c_val}) meets threshold ({c_thresh})."
                    if c_ok
                    else f"{label} ({c_val}) failed threshold ({c_thresh})."
                ),
            )

    passed = len(failure_reasons) == 0
    if not passed:
        status = "failed"
    elif warnings:
        status = "warning"
    else:
        status = "passed"

    return QAReport(
        video_id=video_id,
        passed=passed,
        status=status,
        checks=checks,
        brightness_mean=brightness_mean,
        blur_score=blur_score,
        subject_coverage_ratio=subject_cov,
        face_coverage_ratio=face_cov,
        pose_coverage_ratio=pose_cov,
        warnings=warnings,
        failure_reasons=failure_reasons,
    )


def assess_frames_quality(
    video_id: str,
    metadata: VideoMetadata,
    frames: Sequence[SampledFrame],
    config: AppConfig | None = None,
    decode_failures: int = 0,
    landmark_coverage: LandmarkCoverageStats | None = None,
) -> QAReport:
    """Evaluate technical and visual quality metrics across sampled frames."""
    acc = IncrementalQualityAccumulator()
    for f in frames:
        acc.update(f.image_bgr)
    return acc.finalize(
        video_id=video_id,
        metadata=metadata,
        config=config,
        decode_failures=decode_failures,
        landmark_coverage=landmark_coverage,
    )


def build_failed_qa_report(
    *,
    video_id: str,
    path: Path,
    error_code: str | None,
    error_message: str | None,
) -> QAReport:
    """Build a structured failed QAReport when video ingestion fails without re-opening disk."""
    err_msg = error_message or "Video ingestion failed."
    err_code = error_code or "video_ingestion_failed"
    return QAReport(
        video_id=video_id,
        passed=False,
        status="failed",
        checks=[
            QACheckResult(
                name=err_code,
                passed=False,
                severity="error",
                measured_value=str(path.name),
                threshold="valid readable video",
                message=err_msg,
            )
        ],
        brightness_mean=None,
        blur_score=None,
        subject_coverage_ratio=0.0,
        face_coverage_ratio=0.0,
        pose_coverage_ratio=0.0,
        warnings=[],
        failure_reasons=[err_msg],
    )


def assess_video_quality(
    path: Path | str,
    config: AppConfig | None = None,
    video_id: str | None = None,
    landmark_coverage: LandmarkCoverageStats | None = None,
) -> tuple[VideoLoadOutcome, QAReport]:
    """Stream a video once via a single VideoCapture to compute O(1)-memory QA metrics."""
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
            failed_report = build_failed_qa_report(
                video_id=stream.video_id,
                path=stream.path,
                error_code=stream.error_code,
                error_message=stream.error_message,
            )
            return outcome, failed_report

        for sampled in stream.frame_iterator:
            acc.update(sampled.image_bgr)

        metadata = finalize_stream_metadata(
            stream.metadata,
            stream.stats,
            has_known_frame_count=stream.has_known_frame_count,
        )
        if acc.frame_count == 0:
            err_msg = "No decodable frames could be sampled from the video."
            outcome = VideoLoadOutcome(
                video_id=stream.video_id,
                path=stream.path,
                success=False,
                metadata=metadata,
                error_code="empty_video",
                error_message=err_msg,
            )
            return outcome, build_failed_qa_report(
                video_id=stream.video_id,
                path=stream.path,
                error_code="empty_video",
                error_message=err_msg,
            )

        outcome = VideoLoadOutcome(
            video_id=stream.video_id,
            path=stream.path,
            success=True,
            metadata=metadata,
            sampling=None,  # Frames are intentionally not retained in RAM during streaming QA.
        )
        report = acc.finalize(
            video_id=stream.video_id,
            metadata=metadata,
            config=cfg,
            decode_failures=stream.stats.decode_failures,
            landmark_coverage=landmark_coverage,
        )
        return outcome, report
