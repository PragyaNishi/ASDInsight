"""Unit tests for deterministic video frame sampling and resizing."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from asdinsight.config import VideoConfig
from asdinsight.video.metadata import CorruptedVideoError, extract_video_metadata
from asdinsight.video.sampler import resize_frame_preserve_aspect, sample_video_frames


def _write_test_clip(
    path: Path,
    *,
    width: int = 640,
    height: int = 480,
    fps: float = 30.0,
    num_frames: int = 60,
) -> Path:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    assert writer.isOpened()
    try:
        for i in range(num_frames):
            frame = np.full((height, width, 3), 100, dtype=np.uint8)
            cv2.putText(
                frame,
                f"F{i}",
                (40, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (230, 230, 230),
                2,
            )
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_consistent_frame_sampling_rate_and_timestamps(tmp_path: Path) -> None:
    clip = _write_test_clip(tmp_path / "sample_30fps.mp4", fps=30.0, num_frames=60)
    cfg = VideoConfig(target_sample_fps=15.0, max_sampled_frames=500)
    meta = extract_video_metadata(clip, video_id="v-samp-1", video_config=cfg)

    result = sample_video_frames(clip, metadata=meta, video_config=cfg)
    assert result.decode_failures == 0
    assert result.total_frames_read == 60
    assert result.sample_fps == pytest.approx(15.0)
    assert len(result.frames) == 30
    assert [f.frame_index for f in result.frames[:5]] == [0, 2, 4, 6, 8]
    assert result.frames[1].timestamp_sec == pytest.approx(2 / 30.0, abs=1e-4)


def test_sampling_respects_max_sampled_frames_cap(tmp_path: Path) -> None:
    clip = _write_test_clip(tmp_path / "capped.mp4", fps=30.0, num_frames=60)
    cfg = VideoConfig(target_sample_fps=15.0, max_sampled_frames=10)
    meta = extract_video_metadata(clip, video_id="v-cap", video_config=cfg)
    result = sample_video_frames(clip, metadata=meta, video_config=cfg)
    assert len(result.frames) == 10


def test_resize_frame_preserve_aspect() -> None:
    large = np.zeros((1080, 1920, 3), dtype=np.uint8)
    resized = resize_frame_preserve_aspect(large, max_width=960, max_height=720)
    assert resized.shape[1] == 960
    assert resized.shape[0] == 540

    small = np.zeros((240, 320, 3), dtype=np.uint8)
    unchanged = resize_frame_preserve_aspect(small, max_width=960, max_height=720)
    assert unchanged.shape == (240, 320, 3)


def test_sample_corrupt_path_raises(tmp_path: Path) -> None:
    clip = _write_test_clip(tmp_path / "ok.mp4", fps=20.0, num_frames=20)
    cfg = VideoConfig()
    meta = extract_video_metadata(clip, video_id="v-ok", video_config=cfg)

    bad_path = tmp_path / "missing.mp4"
    with pytest.raises(CorruptedVideoError):
        sample_video_frames(bad_path, metadata=meta, video_config=cfg)
