"""Unit tests for automated video quality assurance checks."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from asdinsight.config import load_app_config
from asdinsight.video.quality import (
    LandmarkCoverageStats,
    assess_frames_quality,
    assess_video_quality,
    compute_frame_blur,
    compute_frame_brightness,
)


def _write_pattern_video(
    path: Path,
    *,
    width: int = 320,
    height: int = 240,
    fps: float = 15.0,
    duration_sec: float = 10.5,
    mode: str = "valid",
    fourcc_code: str = "mp4v",
) -> Path:
    num_frames = int(round(fps * duration_sec))
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*fourcc_code),
        fps,
        (width, height),
    )
    assert writer.isOpened()
    try:
        for idx in range(num_frames):
            if mode == "valid":
                # High-contrast checkerboard + moving circle: well-lit and sharp.
                frame = np.full((height, width, 3), 80, dtype=np.uint8)
                for y in range(0, height, 32):
                    for x in range(0, width, 32):
                        if ((x // 32) + (y // 32)) % 2 == 0:
                            frame[y : y + 16, x : x + 16] = 190
                cx = 40 + (idx * 3) % (width - 80)
                cv2.circle(frame, (cx, height // 2), 20, (230, 230, 230), -1)
            elif mode == "dark":
                frame = np.full((height, width, 3), 5, dtype=np.uint8)
                cv2.rectangle(frame, (20, 20), (60, 60), (15, 15, 15), 2)
            elif mode == "blurry":
                base = np.full((height, width, 3), 128, dtype=np.uint8)
                cv2.circle(base, (width // 2, height // 2), 40, (145, 145, 145), -1)
                frame = cv2.GaussianBlur(base, (51, 51), 15.0)
            else:
                raise ValueError(f"Unknown synthetic mode: {mode}")
            writer.write(frame)
    finally:
        writer.release()
    return path


def test_valid_video_passes_qa(tmp_path: Path) -> None:
    clip = _write_pattern_video(tmp_path / "valid.mp4", duration_sec=11.0, mode="valid")
    cfg = load_app_config()
    outcome, report = assess_video_quality(clip, config=cfg, video_id="qa-valid")

    assert outcome.success is True
    assert report.passed is True
    assert report.status == "passed"
    assert report.failure_reasons == []
    assert report.brightness_mean is not None
    assert cfg.quality.min_brightness <= report.brightness_mean <= cfg.quality.max_brightness
    assert report.blur_score is not None
    assert report.blur_score >= cfg.quality.min_blur_variance


def test_dark_video_fails_brightness_qa(tmp_path: Path) -> None:
    clip = _write_pattern_video(tmp_path / "dark.mp4", duration_sec=11.0, mode="dark")
    cfg = load_app_config()
    outcome, report = assess_video_quality(clip, config=cfg, video_id="qa-dark")

    assert outcome.success is True
    assert report.passed is False
    assert report.status == "failed"
    assert report.brightness_mean is not None
    assert report.brightness_mean < cfg.quality.min_brightness
    assert any("brightness" in reason.lower() for reason in report.failure_reasons)


def test_blurry_video_fails_blur_qa(tmp_path: Path) -> None:
    clip = _write_pattern_video(tmp_path / "blurry.mp4", duration_sec=11.0, mode="blurry")
    cfg = load_app_config()
    outcome, report = assess_video_quality(clip, config=cfg, video_id="qa-blur")

    assert outcome.success is True
    assert report.passed is False
    assert report.status == "failed"
    assert report.blur_score is not None
    assert report.blur_score < cfg.quality.min_blur_variance
    assert any("blurry" in reason.lower() for reason in report.failure_reasons)


def test_below_minimum_duration_fails_qa(tmp_path: Path) -> None:
    clip = _write_pattern_video(tmp_path / "short.mp4", duration_sec=2.0, mode="valid")
    cfg = load_app_config()
    outcome, report = assess_video_quality(clip, config=cfg, video_id="qa-short")

    assert outcome.success is True
    assert report.passed is False
    assert report.status == "failed"
    assert any("duration" in reason.lower() for reason in report.failure_reasons)


def test_corrupted_empty_and_unsupported_fail_qa_cleanly(tmp_path: Path) -> None:
    cfg = load_app_config()

    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"corrupted-video-bytes" * 50)
    _, rep_corrupt = assess_video_quality(corrupt, config=cfg, video_id="qa-corrupt")
    assert rep_corrupt.passed is False
    assert rep_corrupt.status == "failed"

    empty = tmp_path / "empty.avi"
    empty.write_bytes(b"")
    _, rep_empty = assess_video_quality(empty, config=cfg, video_id="qa-empty")
    assert rep_empty.passed is False
    assert rep_empty.status == "failed"

    unsupported = tmp_path / "bad.mkv"
    unsupported.write_bytes(b"12345")
    _, rep_ext = assess_video_quality(unsupported, config=cfg, video_id="qa-ext")
    assert rep_ext.passed is False
    assert rep_ext.status == "failed"
    assert any("unsupported" in reason.lower() for reason in rep_ext.failure_reasons)


def test_landmark_coverage_hook_and_frame_metric_helpers(tmp_path: Path) -> None:
    clip = _write_pattern_video(tmp_path / "hook.mp4", duration_sec=11.0, mode="valid")
    cfg = load_app_config()
    outcome, _ = assess_video_quality(clip, config=cfg, video_id="qa-hook")
    assert outcome.metadata is not None
    assert outcome.sampling is not None

    low_coverage = LandmarkCoverageStats(
        subject_coverage_ratio=0.30,
        face_coverage_ratio=0.25,
        pose_coverage_ratio=0.20,
        max_consecutive_missing_frames=45,
    )
    report = assess_frames_quality(
        video_id="qa-hook",
        metadata=outcome.metadata,
        frames=outcome.sampling.frames,
        config=cfg,
        landmark_coverage=low_coverage,
    )
    assert report.passed is False
    assert report.status == "failed"
    assert report.subject_coverage_ratio == pytest.approx(0.30)

    with pytest.raises(ValueError):
        compute_frame_brightness(np.array([], dtype=np.uint8))
    with pytest.raises(ValueError):
        compute_frame_blur(np.array([], dtype=np.uint8))
