"""Safe, crash-resistant video ingestion orchestrating validation and sampling."""

from __future__ import annotations

import math
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import cv2

from asdinsight.config import AppConfig, load_app_config
from asdinsight.schemas import VideoMetadata
from asdinsight.video.metadata import (
    CorruptedVideoError,
    EmptyVideoError,
    VideoProcessingError,
    compute_sampling_plan,
    decode_fourcc,
    validate_video_file,
)
from asdinsight.video.sampler import (
    SampledFrame,
    SamplingResult,
    SamplingStats,
    iter_capture_frames,
)


@dataclass
class VideoLoadOutcome:
    """Structured result of attempting to load and sample a video file."""

    video_id: str
    path: Path
    success: bool
    metadata: VideoMetadata | None = None
    sampling: SamplingResult | None = None
    error_code: str | None = None
    error_message: str | None = None


@dataclass
class VideoStreamHandle:
    """Single-VideoCapture streaming handle yielding sampled frames without buffering all frames."""

    video_id: str
    path: Path
    success: bool
    metadata: VideoMetadata | None = None
    frame_iterator: Iterator[SampledFrame] | None = None
    stats: SamplingStats | None = None
    has_known_frame_count: bool = True
    error_code: str | None = None
    error_message: str | None = None


@contextmanager
def open_video_stream(
    path: Path | str,
    config: AppConfig | None = None,
    video_id: str | None = None,
) -> Iterator[VideoStreamHandle]:
    """Validate and open a video using exactly ONE VideoCapture, always releasing on exit."""
    cfg = config if config is not None else load_app_config()
    resolved_id = video_id or uuid.uuid4().hex[:12]
    video_path = Path(path)
    import cv2

    cap: cv2.VideoCapture | None = None

    try:
        validated_path, extension, file_size_bytes = validate_video_file(video_path, cfg.video)
        cap = cv2.VideoCapture(str(validated_path))
        if not cap.isOpened():
            raise CorruptedVideoError(f"Unable to open video container: {validated_path.name}")

        width = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH)))
        height = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        raw_fps = float(cap.get(cv2.CAP_PROP_FPS))
        raw_frame_count = int(round(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        codec = decode_fourcc(cap.get(cv2.CAP_PROP_FOURCC))

        ok, first_frame = cap.read()
        if not ok or first_frame is None or first_frame.size == 0:
            raise CorruptedVideoError(
                f"Video container opened but no readable frames could be decoded: {validated_path.name}"
            )

        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]

        if not math.isfinite(raw_fps) or raw_fps <= 0.0:
            raise CorruptedVideoError(
                f"Video reported invalid FPS ({raw_fps}): {validated_path.name}"
            )

        has_known_count = raw_frame_count > 0
        frame_count = raw_frame_count if has_known_count else 1
        duration_sec = frame_count / raw_fps
        if not math.isfinite(duration_sec) or duration_sec <= 0.0:
            raise EmptyVideoError(f"Video duration is zero or invalid: {validated_path.name}")

        sample_fps, sampled_frame_count = compute_sampling_plan(
            frame_count=frame_count,
            source_fps=raw_fps,
            video_config=cfg.video,
        )
        metadata = VideoMetadata(
            video_id=resolved_id,
            filename=validated_path.name,
            file_size_bytes=file_size_bytes,
            extension=extension,
            width=width,
            height=height,
            fps=raw_fps,
            frame_count=frame_count,
            duration_sec=duration_sec,
            sampled_frame_count=sampled_frame_count,
            sample_fps=sample_fps,
            codec=codec,
        )
        stats = SamplingStats()
        frame_iter = iter_capture_frames(
            cap,
            metadata=metadata,
            video_config=cfg.video,
            first_frame_bgr=first_frame,
            stats=stats,
        )
        yield VideoStreamHandle(
            video_id=resolved_id,
            path=validated_path,
            success=True,
            metadata=metadata,
            frame_iterator=frame_iter,
            stats=stats,
            has_known_frame_count=has_known_count,
        )
    except VideoProcessingError as exc:
        yield VideoStreamHandle(
            video_id=resolved_id,
            path=video_path,
            success=False,
            error_code=exc.error_code,
            error_message=str(exc),
        )
    except (cv2.error, OSError, ValueError) as exc:
        yield VideoStreamHandle(
            video_id=resolved_id,
            path=video_path,
            success=False,
            error_code="unexpected_video_error",
            error_message=f"Unexpected video processing error: {exc}",
        )
    finally:
        if cap is not None:
            cap.release()


def finalize_stream_metadata(
    metadata: VideoMetadata,
    stats: SamplingStats,
    *,
    has_known_frame_count: bool,
) -> VideoMetadata:
    """Reconcile metadata counts and duration after streaming completes (single-pass)."""
    updates: dict[str, int | float] = {"sampled_frame_count": stats.sampled_frame_count}
    if not has_known_frame_count and stats.total_frames_read > 0:
        updates["frame_count"] = stats.total_frames_read
        updates["duration_sec"] = stats.total_frames_read / metadata.fps
    return metadata.model_copy(update=updates)


def load_video(
    path: Path | str,
    config: AppConfig | None = None,
    video_id: str | None = None,
    sample_frames: bool = True,
) -> VideoLoadOutcome:
    """Safely validate, inspect, and optionally sample a video via a single VideoCapture."""
    cfg = config if config is not None else load_app_config()
    with open_video_stream(path=path, config=cfg, video_id=video_id) as stream:
        if not stream.success or stream.metadata is None:
            return VideoLoadOutcome(
                video_id=stream.video_id,
                path=stream.path,
                success=False,
                error_code=stream.error_code,
                error_message=stream.error_message,
            )

        sampling: SamplingResult | None = None
        metadata = stream.metadata
        if sample_frames and stream.frame_iterator is not None and stream.stats is not None:
            frames = list(stream.frame_iterator)
            sampling = SamplingResult(
                frames=frames,
                total_frames_read=stream.stats.total_frames_read,
                decode_failures=stream.stats.decode_failures,
                sample_fps=stream.stats.sample_fps,
            )
            metadata = finalize_stream_metadata(
                metadata,
                stream.stats,
                has_known_frame_count=stream.has_known_frame_count,
            )
            if not frames:
                return VideoLoadOutcome(
                    video_id=stream.video_id,
                    path=stream.path,
                    success=False,
                    metadata=metadata,
                    sampling=sampling,
                    error_code="empty_video",
                    error_message="No decodable frames could be sampled from the video.",
                )

        return VideoLoadOutcome(
            video_id=stream.video_id,
            path=stream.path,
            success=True,
            metadata=metadata,
            sampling=sampling,
        )
