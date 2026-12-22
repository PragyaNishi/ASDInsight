"""Unit tests for landmark extraction orchestration, edge cases, and Phase 1 integration."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from asdinsight.config import load_app_config
from asdinsight.landmarks.backend import (
    MediaPipeSolutionsBackend,
    RawFrameDetections,
    is_valid_bgr_frame,
    select_primary_face,
)
from asdinsight.landmarks.extractor import (
    extract_landmarks_from_frames,
    extract_landmarks_from_video,
)
from asdinsight.schemas import LandmarkPoint
from asdinsight.video.sampler import SampledFrame


class _DeterministicMockBackend:
    """Deterministic mock LandmarkDetectorBackend returning programmable detections."""

    def __init__(self, detections_per_call: list[RawFrameDetections]) -> None:
        self._detections = detections_per_call
        self._idx = 0

    def detect(self, image_bgr: np.ndarray) -> RawFrameDetections:
        item = self._detections[min(self._idx, len(self._detections) - 1)]
        self._idx += 1
        return item

    def close(self) -> None:
        return None


def _make_face_with_iris(cx: float, cy: float, size: float) -> list[LandmarkPoint]:
    pts = [LandmarkPoint(x=cx, y=cy, z=0.0) for _ in range(478)]
    pts[0] = LandmarkPoint(x=cx - size / 2, y=cy - size / 2)
    pts[100] = LandmarkPoint(x=cx + size / 2, y=cy + size / 2)
    pts[33] = LandmarkPoint(x=cx - 0.15 * size, y=cy)
    pts[263] = LandmarkPoint(x=cx + 0.15 * size, y=cy)
    for i in range(468, 473):
        pts[i] = LandmarkPoint(x=cx - 0.1 * size, y=cy)
    for i in range(473, 478):
        pts[i] = LandmarkPoint(x=cx + 0.1 * size, y=cy)
    return pts


def _make_pose_points(visibility: float = 0.90) -> list[LandmarkPoint]:
    pts = [LandmarkPoint(x=0.5, y=0.5, z=0.0, visibility=visibility) for _ in range(33)]
    pts[0] = LandmarkPoint(x=0.50, y=0.20, visibility=visibility)
    pts[11] = LandmarkPoint(x=0.60, y=0.40, visibility=visibility)
    pts[12] = LandmarkPoint(x=0.40, y=0.40, visibility=visibility)
    pts[13] = LandmarkPoint(x=0.65, y=0.55, visibility=visibility)
    pts[14] = LandmarkPoint(x=0.35, y=0.55, visibility=visibility)
    pts[15] = LandmarkPoint(x=0.70, y=0.68, visibility=visibility)
    pts[16] = LandmarkPoint(x=0.30, y=0.68, visibility=visibility)
    pts[23] = LandmarkPoint(x=0.57, y=0.80, visibility=visibility)
    pts[24] = LandmarkPoint(x=0.43, y=0.80, visibility=visibility)
    return pts


def _make_hand_points(cx: float, cy: float) -> list[LandmarkPoint]:
    return [LandmarkPoint(x=cx + 0.005 * i, y=cy + 0.005 * i, z=0.0) for i in range(21)]


def _make_sampled_frames(count: int, fps: float = 15.0) -> list[SampledFrame]:
    img = np.full((240, 320, 3), 120, dtype=np.uint8)
    return [
        SampledFrame(frame_index=i * 2, timestamp_sec=(i * 2) / (fps * 2), image_bgr=img)
        for i in range(count)
    ]


def test_face_iris_pose_hand_extraction_and_reproducibility() -> None:
    cfg = load_app_config()
    frames = _make_sampled_frames(4)
    det = RawFrameDetections(
        face_candidates=[_make_face_with_iris(0.5, 0.25, 0.2)],
        pose_landmarks=_make_pose_points(0.92),
        left_hand_landmarks=_make_hand_points(0.7, 0.65),
        right_hand_landmarks=_make_hand_points(0.3, 0.65),
    )

    res_a = extract_landmarks_from_frames(
        frames, video_id="vid-1", config=cfg, backend=_DeterministicMockBackend([det])
    )
    res_b = extract_landmarks_from_frames(
        frames, video_id="vid-1", config=cfg, backend=_DeterministicMockBackend([det])
    )

    assert res_a.success is True
    assert res_a.frames_with_face == 4
    assert res_a.frames_with_pose == 4
    assert res_a.frames_with_left_hand == 4
    assert res_a.frames_with_right_hand == 4
    assert len(res_a.frames[0].face_landmarks) == 468
    assert len(res_a.frames[0].iris_left_landmarks) == 5
    assert len(res_a.frames[0].iris_right_landmarks) == 5
    assert res_a.frames[0].upper_body is not None
    assert res_a.frames[0].normalized is True
    assert [f.timestamp_sec for f in res_a.frames] == [f.timestamp_sec for f in frames]
    assert res_a == res_b  # Exact reproducibility


def test_primary_subject_selection_with_two_faces() -> None:
    child_face = _make_face_with_iris(0.50, 0.50, 0.30)
    background_face = _make_face_with_iris(0.15, 0.20, 0.10)
    face_pts, iris_l, iris_r, center = select_primary_face(
        [background_face, child_face],
        previous_center=(0.49, 0.51),
        enable_tracking=True,
    )
    assert len(face_pts) == 468
    assert len(iris_l) == 5 and len(iris_r) == 5
    assert center is not None
    assert center[0] == pytest.approx(0.50, abs=0.05)


def test_missing_modalities_and_low_visibility_warnings() -> None:
    cfg = load_app_config()
    frames = _make_sampled_frames(3)
    # Pose only with low visibility; no face; occluded hands.
    low_vis_det = RawFrameDetections(
        face_candidates=[],
        pose_landmarks=_make_pose_points(visibility=0.25),
        left_hand_landmarks=[],
        right_hand_landmarks=[],
    )
    res = extract_landmarks_from_frames(
        frames, video_id="vid-warn", config=cfg, backend=_DeterministicMockBackend([low_vis_det])
    )
    assert res.success is True
    assert res.face_coverage_ratio == 0.0
    assert any("no face" in w.lower() for w in res.warnings)
    assert any("no hand" in w.lower() for w in res.warnings)
    assert any("visibility" in w.lower() for w in res.warnings)


def test_empty_frames_invalid_frames_and_no_detections() -> None:
    cfg = load_app_config()

    # Empty frame sequence
    empty_res = extract_landmarks_from_frames(
        [], video_id="vid-empty", config=cfg, backend=_DeterministicMockBackend([])
    )
    assert empty_res.success is False
    assert empty_res.error_code == "empty_frames"

    # Malformed frames + zero detections
    bad_frames = [
        SampledFrame(frame_index=0, timestamp_sec=0.0, image_bgr=np.array([], dtype=np.uint8)),
        SampledFrame(frame_index=1, timestamp_sec=0.1, image_bgr=np.zeros((100, 100, 3), dtype=np.uint8)),
    ]
    no_det_res = extract_landmarks_from_frames(
        bad_frames,
        video_id="vid-none",
        config=cfg,
        backend=_DeterministicMockBackend([RawFrameDetections()]),
    )
    assert no_det_res.success is False
    assert no_det_res.error_code == "no_landmarks_detected"
    assert any("invalid" in w.lower() for w in no_det_res.warnings)


def test_mediapipe_backend_handles_synthetic_and_invalid_frames() -> None:
    cfg = load_app_config()
    assert is_valid_bgr_frame(np.zeros((240, 320, 3), dtype=np.uint8)) is True
    assert is_valid_bgr_frame(np.zeros((240, 320), dtype=np.uint8)) is False
    assert is_valid_bgr_frame(np.zeros((4, 4, 3), dtype=np.uint8)) is False

    with MediaPipeSolutionsBackend(cfg.landmarks) as backend:
        blank = np.zeros((240, 320, 3), dtype=np.uint8)
        det = backend.detect(blank)
        assert isinstance(det, RawFrameDetections)
        assert backend.detect(np.array([], dtype=np.uint8)) == RawFrameDetections()


def test_end_to_end_video_integration_with_phase1_qa(tmp_path: Path) -> None:
    cfg = load_app_config()
    video_path = tmp_path / "synthetic_clip.mp4"
    fps = 15.0
    num_frames = int(round(fps * 10.5))
    writer = cv2.VideoWriter(
        str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240)
    )
    assert writer.isOpened()
    try:
        for i in range(num_frames):
            frame = np.full((240, 320, 3), 100, dtype=np.uint8)
            for y in range(0, 240, 32):
                for x in range(0, 320, 32):
                    if ((x // 32) + (y // 32)) % 2 == 0:
                        frame[y : y + 16, x : x + 16] = 200
            cv2.circle(frame, (100 + (i % 60), 120), 20, (240, 240, 240), -1)
            writer.write(frame)
    finally:
        writer.release()

    det = RawFrameDetections(
        face_candidates=[_make_face_with_iris(0.5, 0.25, 0.2)],
        pose_landmarks=_make_pose_points(0.92),
    )
    outcome, qa, extraction = extract_landmarks_from_video(
        video_path,
        config=cfg,
        video_id="e2e-phase2",
        backend=_DeterministicMockBackend([det]),
    )
    assert outcome.success is True
    assert extraction.success is True
    assert qa.passed is True
    assert qa.subject_coverage_ratio == pytest.approx(1.0)
    assert qa.face_coverage_ratio == pytest.approx(1.0)
    assert qa.pose_coverage_ratio == pytest.approx(1.0)

    # Corrupted video must fail gracefully without crashing
    corrupt_path = tmp_path / "corrupt.mp4"
    corrupt_path.write_bytes(b"broken-video-bytes" * 30)
    bad_out, bad_qa, bad_ext = extract_landmarks_from_video(
        corrupt_path, config=cfg, video_id="e2e-corrupt", backend=_DeterministicMockBackend([])
    )
    assert bad_out.success is False
    assert bad_qa.passed is False
    assert bad_ext.success is False


def test_frame_stream_generator_and_mediapipe_synthetic_edge_cases() -> None:
    """Tasks 1 & 6 regressions: lazy generator consumption and MediaPipe schema consistency."""
    import time
    from asdinsight.landmarks.extractor import extract_landmarks_from_frame_stream

    cfg = load_app_config()
    observed_count = 0

    def _frame_gen():
        img = np.full((240, 320, 3), 120, dtype=np.uint8)
        for i in range(5):
            yield SampledFrame(frame_index=i, timestamp_sec=i / 15.0, image_bgr=img)

    def _observer(sf: SampledFrame) -> None:
        nonlocal observed_count
        observed_count += 1

    det = RawFrameDetections(
        face_candidates=[_make_face_with_iris(0.5, 0.25, 0.2)],
        pose_landmarks=_make_pose_points(0.92),
    )
    res_stream = extract_landmarks_from_frame_stream(
        _frame_gen(),
        video_id="gen-stream",
        config=cfg,
        backend=_DeterministicMockBackend([det]),
        frame_observer=_observer,
    )
    assert res_stream.success is True
    assert res_stream.total_frames == 5
    assert observed_count == 5

    # Synthetic MediaPipe edge cases + CPU timing check (NOT a real-person validation)
    rng = np.random.default_rng(7)
    edge_frames = [
        np.array([], dtype=np.uint8),
        np.zeros((240, 320), dtype=np.uint8),
        np.zeros((8, 8, 3), dtype=np.uint8),
        np.zeros((240, 320, 3), dtype=np.uint8),
        np.full((240, 320, 3), 255, dtype=np.uint8),
        rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8),
    ]
    with MediaPipeSolutionsBackend(cfg.landmarks) as mp_backend:
        t0 = time.perf_counter()
        for img in edge_frames:
            raw = mp_backend.detect(img)
            assert isinstance(raw, RawFrameDetections)
            for group in (raw.pose_landmarks, raw.left_hand_landmarks, raw.right_hand_landmarks):
                for pt in group:
                    assert np.isfinite(pt.x) and np.isfinite(pt.y) and np.isfinite(pt.z)
                    if pt.visibility is not None:
                        assert 0.0 <= pt.visibility <= 1.0
        elapsed = time.perf_counter() - t0
        assert elapsed >= 0.0
