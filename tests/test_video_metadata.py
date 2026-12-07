"""Unit tests for video metadata extraction and file validation."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from asdinsight.config import VideoConfig
from asdinsight.video.metadata import (
    CorruptedVideoError,
    EmptyVideoError,
    FileSizeLimitError,
    UnsupportedExtensionError,
    VideoNotFoundError,
    compute_sampling_plan,
    decode_fourcc,
    extract_video_metadata,
)


def _create_synthetic_video(
    path: Path,
    *,
    width: int = 320,
    height: int = 240,
    fps: float = 20.0,
    num_frames: int = 40,
    fourcc_code: str = "mp4v",
) -> Path:
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*fourcc_code),
        fps,
        (width, height),
    )
    assert writer.isOpened(), f"Failed to open VideoWriter for {path}"
    try:
        for idx in range(num_frames):
            frame = np.full((height, width, 3), 120, dtype=np.uint8)
            cv2.rectangle(frame, (20 + idx % 40, 20), (100 + idx % 40, 100), (220, 220, 220), -1)
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_extract_metadata_valid_mp4(tmp_path: Path) -> None:
    video_path = _create_synthetic_video(tmp_path / "valid.mp4", fps=20.0, num_frames=40)
    cfg = VideoConfig()
    meta = extract_video_metadata(video_path, video_id="v-meta-1", video_config=cfg)

    assert meta.video_id == "v-meta-1"
    assert meta.extension == ".mp4"
    assert meta.width == 320
    assert meta.height == 240
    assert meta.fps == pytest.approx(20.0, abs=0.5)
    assert meta.frame_count == 40
    assert meta.duration_sec == pytest.approx(2.0, abs=0.2)
    assert meta.sample_fps == pytest.approx(15.0)
    assert meta.sampled_frame_count == 30
    assert meta.codec is not None


def test_supported_extensions_accepted(tmp_path: Path) -> None:
    cfg = VideoConfig()
    for ext, fourcc in [(".avi", "MJPG"), (".mov", "mp4v")]:
        vid = _create_synthetic_video(
            tmp_path / f"clip{ext}",
            fps=15.0,
            num_frames=30,
            fourcc_code=fourcc,
        )
        meta = extract_video_metadata(vid, video_id=f"id-{ext}", video_config=cfg)
        assert meta.extension == ext


def test_unsupported_extension_raises(tmp_path: Path) -> None:
    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("not a video", encoding="utf-8")
    with pytest.raises(UnsupportedExtensionError):
        extract_video_metadata(bad_file, video_id="v-bad-ext", video_config=VideoConfig())

    mkv_file = tmp_path / "clip.mkv"
    mkv_file.write_bytes(b"\x00\x01\x02\x03")
    with pytest.raises(UnsupportedExtensionError):
        extract_video_metadata(mkv_file, video_id="v-mkv", video_config=VideoConfig())


def test_missing_empty_and_corrupted_files_raise(tmp_path: Path) -> None:
    cfg = VideoConfig()

    with pytest.raises(VideoNotFoundError):
        extract_video_metadata(tmp_path / "missing.mp4", video_id="v-miss", video_config=cfg)

    empty_file = tmp_path / "empty.mp4"
    empty_file.write_bytes(b"")
    with pytest.raises(EmptyVideoError):
        extract_video_metadata(empty_file, video_id="v-empty", video_config=cfg)

    corrupt_file = tmp_path / "corrupt.mp4"
    corrupt_file.write_bytes(b"not-valid-mp4-header-bytes" * 64)
    with pytest.raises(CorruptedVideoError):
        extract_video_metadata(corrupt_file, video_id="v-corrupt", video_config=cfg)


def test_file_size_limit_enforced(tmp_path: Path) -> None:
    big_file = tmp_path / "oversized.mp4"
    big_file.write_bytes(b"\x00" * (2 * 1024 * 1024))
    cfg = VideoConfig(max_file_size_mb=1)
    with pytest.raises(FileSizeLimitError):
        extract_video_metadata(big_file, video_id="v-big", video_config=cfg)


def test_decode_fourcc_and_sampling_plan() -> None:
    mp4v_int = cv2.VideoWriter_fourcc(*"mp4v")
    assert decode_fourcc(mp4v_int) == "mp4v"
    assert decode_fourcc(0) is None

    cfg = VideoConfig(target_sample_fps=15.0, max_sampled_frames=20)
    sample_fps, count = compute_sampling_plan(frame_count=60, source_fps=30.0, video_config=cfg)
    assert sample_fps == pytest.approx(15.0)
    assert count == 20
