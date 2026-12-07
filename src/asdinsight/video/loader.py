"""Safe, crash-resistant video ingestion orchestrating validation and sampling."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path

import cv2

from asdinsight.config import AppConfig, load_app_config
from asdinsight.schemas import VideoMetadata
from asdinsight.video.metadata import (
    VideoProcessingError,
    extract_video_metadata,
)
from asdinsight.video.sampler import SamplingResult, sample_video_frames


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


def load_video(
    path: Path | str,
    config: AppConfig | None = None,
    video_id: str | None = None,
    sample_frames: bool = True,
) -> VideoLoadOutcome:
    """Safely validate, inspect, and optionally sample a video without raising."""
    cfg = config if config is not None else load_app_config()
    resolved_id = video_id or uuid.uuid4().hex[:12]
    video_path = Path(path)

    try:
        metadata = extract_video_metadata(
            path=video_path,
            video_id=resolved_id,
            video_config=cfg.video,
        )
        sampling: SamplingResult | None = None
        if sample_frames:
            sampling = sample_video_frames(
                path=video_path,
                metadata=metadata,
                video_config=cfg.video,
            )
            if not sampling.frames:
                return VideoLoadOutcome(
                    video_id=resolved_id,
                    path=video_path,
                    success=False,
                    metadata=metadata,
                    sampling=sampling,
                    error_code="empty_video",
                    error_message="No decodable frames could be sampled from the video.",
                )
            if metadata.sampled_frame_count != len(sampling.frames):
                metadata = metadata.model_copy(
                    update={"sampled_frame_count": len(sampling.frames)}
                )

        return VideoLoadOutcome(
            video_id=resolved_id,
            path=video_path,
            success=True,
            metadata=metadata,
            sampling=sampling,
        )
    except VideoProcessingError as exc:
        return VideoLoadOutcome(
            video_id=resolved_id,
            path=video_path,
            success=False,
            error_code=exc.error_code,
            error_message=str(exc),
        )
    except (cv2.error, OSError, ValueError) as exc:
        return VideoLoadOutcome(
            video_id=resolved_id,
            path=video_path,
            success=False,
            error_code="unexpected_video_error",
            error_message=f"Unexpected video processing error: {exc}",
        )
