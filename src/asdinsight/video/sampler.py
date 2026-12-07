"""Consistent, deterministic video frame sampling and optional resizing."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from asdinsight.config import VideoConfig
from asdinsight.schemas import VideoMetadata
from asdinsight.video.metadata import CorruptedVideoError


@dataclass(frozen=True)
class SampledFrame:
    """Single decoded video frame selected at a deterministic timestamp."""

    frame_index: int
    timestamp_sec: float
    image_bgr: np.ndarray


@dataclass
class SamplingResult:
    """Result of deterministic sequential frame sampling."""

    frames: list[SampledFrame] = field(default_factory=list)
    total_frames_read: int = 0
    decode_failures: int = 0
    sample_fps: float = 0.0


def resize_frame_preserve_aspect(
    frame_bgr: np.ndarray,
    max_width: int,
    max_height: int,
) -> np.ndarray:
    """Downscale frame proportionally if it exceeds max_width or max_height."""
    height, width = frame_bgr.shape[:2]
    if width <= max_width and height <= max_height:
        return frame_bgr

    scale = min(max_width / float(width), max_height / float(height))
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(frame_bgr, (new_width, new_height), interpolation=cv2.INTER_AREA)


def sample_video_frames(
    path: Path | str,
    metadata: VideoMetadata,
    video_config: VideoConfig,
) -> SamplingResult:
    """Sample frames sequentially at a consistent target FPS without keyframe-seek drift."""
    video_path = Path(path)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise CorruptedVideoError(f"Unable to open video for sampling: {video_path.name}")

    effective_sample_fps = min(metadata.fps, video_config.target_sample_fps)
    step = metadata.fps / effective_sample_fps

    frames: list[SampledFrame] = []
    total_frames_read = 0
    decode_failures = 0
    next_target = 0.0
    frame_index = 0

    try:
        while len(frames) < video_config.max_sampled_frames:
            grabbed = cap.grab()
            if not grabbed:
                break

            total_frames_read += 1
            if frame_index + 1e-9 >= next_target:
                ok, image_bgr = cap.retrieve()
                if not ok or image_bgr is None or image_bgr.size == 0:
                    decode_failures += 1
                else:
                    resized = resize_frame_preserve_aspect(
                        image_bgr,
                        max_width=video_config.resize_max_width,
                        max_height=video_config.resize_max_height,
                    )
                    timestamp_sec = frame_index / metadata.fps
                    frames.append(
                        SampledFrame(
                            frame_index=frame_index,
                            timestamp_sec=timestamp_sec,
                            image_bgr=resized,
                        )
                    )
                next_target += step

            frame_index += 1
    finally:
        cap.release()

    return SamplingResult(
        frames=frames,
        total_frames_read=total_frames_read,
        decode_failures=decode_failures,
        sample_fps=effective_sample_fps,
    )
