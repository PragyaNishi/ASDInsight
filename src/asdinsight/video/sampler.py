"""Consistent, deterministic video frame sampling and optional resizing."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import cv2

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
    import cv2

    return cv2.resize(frame_bgr, (new_width, new_height), interpolation=cv2.INTER_AREA)


@dataclass
class SamplingStats:
    """Mutable O(1)-memory counters populated while streaming frames from a VideoCapture."""

    total_frames_read: int = 0
    sampled_frame_count: int = 0
    decode_failures: int = 0
    sample_fps: float = 0.0


def iter_capture_frames(
    cap: cv2.VideoCapture,
    metadata: VideoMetadata,
    video_config: VideoConfig,
    *,
    first_frame_bgr: np.ndarray | None = None,
    stats: SamplingStats | None = None,
) -> Iterator[SampledFrame]:
    """Yield sampled, resized frames sequentially from an open VideoCapture without buffering."""
    effective_sample_fps = min(metadata.fps, video_config.target_sample_fps)
    step = metadata.fps / effective_sample_fps
    out_stats = stats if stats is not None else SamplingStats()
    out_stats.sample_fps = effective_sample_fps

    next_target = 0.0
    frame_index = 0

    if first_frame_bgr is not None and first_frame_bgr.size > 0:
        out_stats.total_frames_read += 1
        if out_stats.sampled_frame_count < video_config.max_sampled_frames:
            resized = resize_frame_preserve_aspect(
                first_frame_bgr,
                max_width=video_config.resize_max_width,
                max_height=video_config.resize_max_height,
            )
            out_stats.sampled_frame_count += 1
            next_target += step
            yield SampledFrame(
                frame_index=0,
                timestamp_sec=0.0,
                image_bgr=resized,
            )
        frame_index = 1

    while out_stats.sampled_frame_count < video_config.max_sampled_frames:
        grabbed = cap.grab()
        if not grabbed:
            break

        out_stats.total_frames_read += 1
        if frame_index + 1e-9 >= next_target:
            ok, image_bgr = cap.retrieve()
            if not ok or image_bgr is None or image_bgr.size == 0:
                out_stats.decode_failures += 1
                next_target += step
            else:
                resized = resize_frame_preserve_aspect(
                    image_bgr,
                    max_width=video_config.resize_max_width,
                    max_height=video_config.resize_max_height,
                )
                timestamp_sec = frame_index / metadata.fps
                out_stats.sampled_frame_count += 1
                next_target += step
                yield SampledFrame(
                    frame_index=frame_index,
                    timestamp_sec=timestamp_sec,
                    image_bgr=resized,
                )

        frame_index += 1


@contextmanager
def open_video_frame_iterator(
    path: Path | str,
    metadata: VideoMetadata,
    video_config: VideoConfig,
) -> Iterator[tuple[Iterator[SampledFrame], SamplingStats]]:
    """Open a single VideoCapture, stream sampled frames, and always release on exit."""
    video_path = Path(path)
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise CorruptedVideoError(f"Unable to open video for sampling: {video_path.name}")
    stats = SamplingStats()
    try:
        yield iter_capture_frames(cap, metadata=metadata, video_config=video_config, stats=stats), stats
    finally:
        cap.release()


def sample_video_frames(
    path: Path | str,
    metadata: VideoMetadata,
    video_config: VideoConfig,
) -> SamplingResult:
    """Sample frames sequentially at a consistent target FPS without keyframe-seek drift."""
    with open_video_frame_iterator(path, metadata=metadata, video_config=video_config) as (
        frame_iter,
        stats,
    ):
        frames = list(frame_iter)

    return SamplingResult(
        frames=frames,
        total_frames_read=stats.total_frames_read,
        decode_failures=stats.decode_failures,
        sample_fps=stats.sample_fps,
    )
