"""Unit tests for crash-safe video loading."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from asdinsight.config import load_app_config
from asdinsight.video.loader import load_video


def _write_valid_mp4(path: Path, fps: float = 15.0, num_frames: int = 30) -> Path:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (320, 240),
    )
    assert writer.isOpened()
    try:
        for idx in range(num_frames):
            frame = np.full((240, 320, 3), 110, dtype=np.uint8)
            cv2.circle(frame, (80 + idx * 3, 120), 25, (210, 210, 210), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_load_valid_video_succeeds(tmp_path: Path) -> None:
    clip = _write_valid_mp4(tmp_path / "valid.mp4", fps=15.0, num_frames=30)
    cfg = load_app_config()
    outcome = load_video(clip, config=cfg, video_id="vid-load-1")

    assert outcome.success is True
    assert outcome.error_code is None
    assert outcome.metadata is not None
    assert outcome.sampling is not None
    assert len(outcome.sampling.frames) == 30
    assert outcome.metadata.sampled_frame_count == 30


def test_load_errors_return_structured_outcome_without_crashing(tmp_path: Path) -> None:
    cfg = load_app_config()

    # Unsupported extension (.webm is allowed; .flv is unsupported)
    unsupported = tmp_path / "clip.flv"
    unsupported.write_bytes(b"fake-flv-data")
    res_ext = load_video(unsupported, config=cfg, video_id="vid-ext")
    assert res_ext.success is False
    assert res_ext.error_code == "unsupported_extension"

    # Empty 0-byte video
    empty = tmp_path / "empty.webm"
    empty.write_bytes(b"")
    res_empty = load_video(empty, config=cfg, video_id="vid-empty")
    assert res_empty.success is False
    assert res_empty.error_code == "empty_video"

    # Corrupted video bytes
    corrupt = tmp_path / "corrupt.mov"
    corrupt.write_bytes(b"corrupted-container-payload" * 100)
    res_corrupt = load_video(corrupt, config=cfg, video_id="vid-corrupt")
    assert res_corrupt.success is False
    assert res_corrupt.error_code == "corrupted_video"

    # Missing file
    res_missing = load_video(tmp_path / "does_not_exist.mp4", config=cfg, video_id="vid-miss")
    assert res_missing.success is False
    assert res_missing.error_code == "video_not_found"
