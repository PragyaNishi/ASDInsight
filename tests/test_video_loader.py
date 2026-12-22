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


def test_open_video_stream_uses_single_videocapture_and_releases_on_exception(
    tmp_path: Path, monkeypatch
) -> None:
    """Task 1 regression: exactly one VideoCapture opened and always released on early exit/error."""
    import pytest
    from asdinsight.video.loader import open_video_stream

    clip = _write_valid_mp4(tmp_path / "stream.mp4", fps=15.0, num_frames=20)
    cfg = load_app_config()

    events: list[str] = []
    real_vc = cv2.VideoCapture

    class _TrackedCapture:
        def __init__(self, *args, **kwargs) -> None:
            events.append("open")
            self._inner = real_vc(*args, **kwargs)

        def isOpened(self) -> bool:
            return self._inner.isOpened()

        def get(self, prop: int) -> float:
            return self._inner.get(prop)

        def read(self):
            return self._inner.read()

        def grab(self) -> bool:
            return self._inner.grab()

        def retrieve(self):
            return self._inner.retrieve()

        def release(self) -> None:
            events.append("release")
            self._inner.release()

    monkeypatch.setattr(cv2, "VideoCapture", _TrackedCapture)

    # Normal streaming pass
    seen = 0
    with open_video_stream(clip, config=cfg, video_id="s-1") as stream:
        assert stream.success is True
        assert stream.frame_iterator is not None
        for _frame in stream.frame_iterator:
            seen += 1
    assert seen == 20
    assert events == ["open", "release"]

    # Exception mid-stream must still release VideoCapture
    events.clear()
    with pytest.raises(RuntimeError, match="boom"):
        with open_video_stream(clip, config=cfg, video_id="s-2") as stream:
            assert stream.frame_iterator is not None
            next(stream.frame_iterator)
            raise RuntimeError("boom")
    assert events == ["open", "release"]


def test_container_signature_validation_and_filename_sanitization(tmp_path: Path) -> None:
    """Task 2 regression: spoofed extensions, truncated headers, and path traversal filenames."""
    from asdinsight.video.metadata import (
        InvalidContainerSignatureError,
        sanitize_filename,
        validate_container_signature,
    )
    import pytest

    # PNG bytes renamed to .mp4 must fail signature check
    fake_mp4 = tmp_path / "photo.mp4"
    fake_mp4.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 64)
    with pytest.raises(InvalidContainerSignatureError):
        validate_container_signature(fake_mp4, ".mp4")
    res_fake = load_video(fake_mp4, config=load_app_config(), video_id="fake-mp4")
    assert res_fake.success is False
    assert res_fake.error_code == "corrupted_video"

    # Valid MP4 bytes renamed to .avi must fail AVI RIFF/AVI signature check
    real_mp4 = _write_valid_mp4(tmp_path / "real.mp4", fps=15.0, num_frames=10)
    mismatched_avi = tmp_path / "renamed.avi"
    mismatched_avi.write_bytes(real_mp4.read_bytes())
    with pytest.raises(InvalidContainerSignatureError):
        validate_container_signature(mismatched_avi, ".avi")

    # Truncated WebM header
    short_webm = tmp_path / "trunc.webm"
    short_webm.write_bytes(b"\x1a\x45")
    with pytest.raises(InvalidContainerSignatureError):
        validate_container_signature(short_webm, ".webm")

    # Filename sanitization strips directories and null bytes
    assert sanitize_filename("../../evil\\dir/clip\x00.mp4") == "clip.mp4"
    assert sanitize_filename("") == "upload.mp4"
