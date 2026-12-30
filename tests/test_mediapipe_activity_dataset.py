"""Synthetic unit tests for the Task 5A MediaPipe Pose 33 dataset pipeline.

NOTE: Uses SYNTHETIC landmarks & synthetic in-memory video frames ONLY — NEVER real dataset evidence.
"""

from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

from asdinsight.data.mediapipe_activity_dataset import (
    MEDIAPIPE_DATASET_SCHEMA_VERSION,
    MEDIAPIPE_POSE33_LANDMARK_NAMES,
    MEDIAPIPE_SUBSET_INDICES,
    MEDIAPIPE_SUBSET_NAMES,
    MediaPipePreprocessConfig,
    build_mediapipe_activity_dataset_from_manifest,
    preprocess_mediapipe_pose33_sequence,
    raw_landmarks_to_sequence,
)
from asdinsight.landmarks.backend import RawFrameDetections
from asdinsight.schemas import LandmarkPoint


def _synthetic_mp33(width: int, height: int, scale_px: float = 120.0, cx_px: float = 0.0, cy_px: float = 0.0) -> list[LandmarkPoint]:
    if cx_px == 0.0:
        cx_px = width / 2.0
    if cy_px == 0.0:
        cy_px = height / 2.0
    pts = [LandmarkPoint(x=0.5, y=0.5, z=0.0, visibility=0.95, presence=0.95) for _ in range(33)]
    layout_px = {
        0: (0.0, -1.35),    # nose
        11: (0.35, -1.0),   # left_shoulder
        12: (-0.35, -1.0),  # right_shoulder
        13: (0.42, -0.55),  # left_elbow
        14: (-0.42, -0.55), # right_elbow
        15: (0.45, -0.10),  # left_wrist
        16: (-0.45, -0.10), # right_wrist
        23: (0.18, 0.0),    # left_hip
        24: (-0.18, 0.0),   # right_hip
        25: (0.18, 0.75),   # left_knee
        26: (-0.18, 0.75),  # right_knee
        27: (0.18, 1.50),   # left_ankle
        28: (-0.18, 1.50),  # right_ankle
        31: (0.28, 1.65),   # left_foot_index
        32: (-0.28, 1.65),  # right_foot_index
    }
    for idx, (dx, dy) in layout_px.items():
        pts[idx] = LandmarkPoint(
            x=(cx_px + scale_px * dx) / float(width),
            y=(cy_px + scale_px * dy) / float(height),
            z=0.0,
            visibility=0.95,
            presence=0.95,
        )
    return pts


class _FakeMPBackend:
    """Deterministic fake MediaPipe detector for unit-testing video extraction mechanics."""

    def __init__(self, drop_frame_indices: set[int] | None = None) -> None:
        self._i = 0
        self._drop = drop_frame_indices or set()

    def detect(self, image_bgr: np.ndarray) -> RawFrameDetections:
        idx = self._i
        self._i += 1
        if idx in self._drop:
            return RawFrameDetections()
        h, w = image_bgr.shape[:2]
        return RawFrameDetections(pose_landmarks=_synthetic_mp33(w, h))

    def close(self) -> None:
        return None


def test_aspect_ratio_invariance_with_isotropic_pixel_scaling() -> None:
    cfg = MediaPipePreprocessConfig(target_length=24, min_raw_frames=10, min_torso_valid_frames=10)
    results = []
    for w, h in ((1920, 1080), (640, 480), (720, 1280), (512, 512)):
        frames = [_synthetic_mp33(w, h, scale_px=100.0) for _ in range(16)]
        raw, err = raw_landmarks_to_sequence(
            frames,
            frame_indices=list(range(16)),
            timestamps_sec=[i / 30.0 for i in range(16)],
            frame_width=w,
            frame_height=h,
            source_fps_hz=30.0,
            clip_id=f"sq_test_{w}x{h}",
            subject_id="S01",
            session_id="D1",
            activity_label="squat_sq",
            config=cfg,
        )
        assert err is None and raw is not None
        pre, perr = preprocess_mediapipe_pose33_sequence(raw, config=cfg)
        assert perr is None and pre is not None
        results.append(pre)

    # Identical 3D pose normalized under 16:9, 4:3, 9:16, 1:1 produces IDENTICAL features!
    for r in results[1:]:
        assert np.allclose(results[0].features_seq, r.features_seq, atol=1e-5)
    assert len(MEDIAPIPE_POSE33_LANDMARK_NAMES) == 33
    assert len(MEDIAPIPE_SUBSET_INDICES) == len(MEDIAPIPE_SUBSET_NAMES) == 15
    assert results[0].features_seq.shape == (24, 83)


def test_visibility_presence_filtering_and_failed_detections() -> None:
    cfg = MediaPipePreprocessConfig(target_length=16, min_raw_frames=10, min_torso_valid_frames=10, min_visibility=0.50)
    frames = [_synthetic_mp33(640, 480) for _ in range(14)]
    frames[5][15] = LandmarkPoint(x=0.6, y=0.5, z=0.0, visibility=0.10, presence=0.95)  # low vis wrist
    frames[6] = []  # failed detection
    raw, err = raw_landmarks_to_sequence(
        frames,
        frame_indices=list(range(14)),
        timestamps_sec=[i / 25.0 for i in range(14)],
        frame_width=640,
        frame_height=480,
        source_fps_hz=25.0,
        clip_id="as_vis",
        subject_id="S02",
        session_id="D1",
        activity_label="arm_swing_as",
        config=cfg,
    )
    assert err is None and raw is not None
    assert raw.failed_detection_count == 1
    assert raw.valid_mask_33[5, 15] == 0.0
    assert raw.missing_landmark_ratio > 0.0
    pre, perr = preprocess_mediapipe_pose33_sequence(raw, config=cfg)
    assert perr is None and pre is not None
    assert np.all(np.isfinite(pre.features_seq))


def test_manifest_builder_enforces_consent_and_extracts_synthetic_video(tmp_path: Path) -> None:
    vpath = tmp_path / "synth_ok.avi"
    writer = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (320, 240))
    blank = np.full((240, 320, 3), 128, dtype=np.uint8)
    for _ in range(15):
        writer.write(blank)
    writer.release()

    mcsv = tmp_path / "manifest.csv"
    with mcsv.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip_id", "subject_id", "session_id", "activity_label", "video_path", "consent_verified"])
        w.writerow(["c_ok", "P01", "D1", "tree_pose_tr", str(vpath), "true"])
        w.writerow(["c_no_consent", "P02", "D1", "tree_pose_tr", str(vpath), "false"])
        w.writerow(["c_bad_lbl", "P03", "D1", "bad_activity", str(vpath), "true"])

    out_dir = tmp_path / "mp_out"
    meta = build_mediapipe_activity_dataset_from_manifest(
        mcsv,
        out_dir,
        config=MediaPipePreprocessConfig(target_length=20, min_raw_frames=10, min_torso_valid_frames=10),
        backend=_FakeMPBackend(drop_frame_indices={3}),
    )
    assert meta["schema_version"] == MEDIAPIPE_DATASET_SCHEMA_VERSION
    assert meta["valid_sequences"] == 1
    assert meta["rejected_sequences"] == 2
    assert meta["rejection_reason_counts"] == {"consent_not_verified": 1, "unknown_activity_label": 1}
    assert meta["failed_detection_frames_total"] == 1
    assert meta["features_seq_shape"] == [1, 20, 83]
    assert (out_dir / "checksums_sha256.json").exists()
    with np.load(out_dir / "mediapipe_dataset_T20.npz", allow_pickle=False) as d:
        assert d["subject_ids"].tolist() == ["P01"]
        assert d["activity_labels"].tolist() == ["tree_pose_tr"]


def test_corrupted_missing_empty_and_invalid_video_handling(tmp_path: Path) -> None:
    from asdinsight.data.mediapipe_activity_dataset import extract_mediapipe_sequence_from_video

    cfg = MediaPipePreprocessConfig(target_length=16, min_raw_frames=10, min_torso_valid_frames=10)

    # 1. Missing file
    raw, err = extract_mediapipe_sequence_from_video(
        tmp_path / "does_not_exist.mp4",
        clip_id="m1", subject_id="P01", session_id="S01", activity_label="squat_sq",
        config=cfg, backend=_FakeMPBackend(),
    )
    assert raw is None and err is not None and err.reason == "missing_video_file"

    # 2. Corrupted / unsupported codec bytes disguised as .mp4
    bad_mp4 = tmp_path / "corrupt.mp4"
    bad_mp4.write_bytes(b"NOT_A_REAL_MP4_CONTAINER_HEADER_1234567890")
    raw, err = extract_mediapipe_sequence_from_video(
        bad_mp4,
        clip_id="m2", subject_id="P01", session_id="S01", activity_label="squat_sq",
        config=cfg, backend=_FakeMPBackend(),
    )
    assert raw is None and err is not None and err.reason == "unreadable_video"

    # 3. Empty 0-byte video file
    empty_avi = tmp_path / "empty.avi"
    empty_avi.write_bytes(b"")
    raw, err = extract_mediapipe_sequence_from_video(
        empty_avi,
        clip_id="m3", subject_id="P01", session_id="S01", activity_label="squat_sq",
        config=cfg, backend=_FakeMPBackend(),
    )
    assert raw is None and err is not None and err.reason == "unreadable_video"

    # 4. Valid short video (< min_raw_frames) and 100% failed detection video
    short_avi = tmp_path / "short.avi"
    w = cv2.VideoWriter(str(short_avi), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (320, 240))
    blank = np.full((240, 320, 3), 120, dtype=np.uint8)
    for _ in range(5):
        w.write(blank)
    w.release()
    raw, err = extract_mediapipe_sequence_from_video(
        short_avi,
        clip_id="m4", subject_id="P01", session_id="S01", activity_label="squat_sq",
        config=cfg, backend=_FakeMPBackend(),
    )
    assert raw is None and err is not None and err.reason == "too_few_frames"

    ok_avi = tmp_path / "ok15.avi"
    w2 = cv2.VideoWriter(str(ok_avi), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (320, 240))
    for _ in range(15):
        w2.write(blank)
    w2.release()
    raw, err = extract_mediapipe_sequence_from_video(
        ok_avi,
        clip_id="m5", subject_id="P01", session_id="S01", activity_label="squat_sq",
        config=cfg, backend=_FakeMPBackend(drop_frame_indices=set(range(15))),
    )
    assert raw is None and err is not None and err.reason == "no_valid_landmarks"


def test_invalid_fps_dimensions_timestamps_torso_and_long_recording() -> None:
    cfg = MediaPipePreprocessConfig(target_length=64, min_raw_frames=10, min_torso_valid_frames=10)
    frames_12 = [_synthetic_mp33(640, 480) for _ in range(12)]

    # Invalid FPS / dimensions
    for bad_w, bad_h, bad_fps in ((0, 480, 30.0), (640, -1, 30.0), (640, 480, 0.0), (640, 480, float("nan"))):
        r, e = raw_landmarks_to_sequence(
            frames_12, frame_indices=list(range(12)), timestamps_sec=[i / 30.0 for i in range(12)],
            frame_width=bad_w, frame_height=bad_h, source_fps_hz=bad_fps,
            clip_id="g1", subject_id="P01", session_id="S01", activity_label="squat_sq", config=cfg,
        )
        assert r is None and e is not None and e.reason == "invalid_video_geometry"

    # Non-monotonic timestamps
    bad_ts = [i / 30.0 for i in range(12)]
    bad_ts[5] = bad_ts[4]
    r, e = raw_landmarks_to_sequence(
        frames_12, frame_indices=list(range(12)), timestamps_sec=bad_ts,
        frame_width=640, frame_height=480, source_fps_hz=30.0,
        clip_id="g2", subject_id="P01", session_id="S01", activity_label="squat_sq", config=cfg,
    )
    assert r is None and e is not None and e.reason == "non_monotonic_timestamps"

    # Missing subject_id
    r, e = raw_landmarks_to_sequence(
        frames_12, frame_indices=list(range(12)), timestamps_sec=[i / 30.0 for i in range(12)],
        frame_width=640, frame_height=480, source_fps_hz=30.0,
        clip_id="g3", subject_id="   ", session_id="S01", activity_label="squat_sq", config=cfg,
    )
    assert r is None and e is not None and e.reason == "missing_subject_id"

    # Insufficient valid torso frames (occluded hips)
    no_hips = []
    for _ in range(12):
        f = _synthetic_mp33(640, 480)
        f[23] = LandmarkPoint(x=0.5, y=0.5, z=0.0, visibility=0.1, presence=0.1)
        f[24] = LandmarkPoint(x=0.5, y=0.5, z=0.0, visibility=0.1, presence=0.1)
        no_hips.append(f)
    r_nh, e_nh = raw_landmarks_to_sequence(
        no_hips, frame_indices=list(range(12)), timestamps_sec=[i / 30.0 for i in range(12)],
        frame_width=640, frame_height=480, source_fps_hz=30.0,
        clip_id="g4", subject_id="P01", session_id="S01", activity_label="squat_sq", config=cfg,
    )
    assert e_nh is None and r_nh is not None
    p_nh, pe_nh = preprocess_mediapipe_pose33_sequence(r_nh, config=cfg)
    assert p_nh is None and pe_nh is not None and pe_nh.reason == "too_few_valid_torso_frames"

    # Unusually long recording (300 frames) resamples cleanly to target_length=64
    frames_300 = [_synthetic_mp33(1280, 720) for _ in range(300)]
    r_l, e_l = raw_landmarks_to_sequence(
        frames_300, frame_indices=list(range(300)), timestamps_sec=[i / 30.0 for i in range(300)],
        frame_width=1280, frame_height=720, source_fps_hz=30.0,
        clip_id="g_long", subject_id="P01", session_id="S01", activity_label="body_swing_bs", config=cfg,
    )
    assert e_l is None and r_l is not None
    p_l, pe_l = preprocess_mediapipe_pose33_sequence(r_l, config=cfg)
    assert pe_l is None and p_l is not None
    assert p_l.raw_length == 300 and p_l.features_seq.shape == (64, 83)
    assert np.all(np.isfinite(p_l.features_seq))


def test_determinism_shared_parity_manifest_validation_and_no_raw_video_output(tmp_path: Path) -> None:
    import json
    import pytest
    from asdinsight.data.mediapipe_activity_dataset import extract_mediapipe_sequence_from_video

    cfg = MediaPipePreprocessConfig(target_length=32, min_raw_frames=10, min_torso_valid_frames=10)
    vpath = tmp_path / "pilot_clip.avi"
    w = cv2.VideoWriter(str(vpath), cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (640, 360))
    frame = np.full((360, 640, 3), 140, dtype=np.uint8)
    for _ in range(20):
        w.write(frame)
    w.release()

    # Missing required manifest column raises ValueError
    bad_csv = tmp_path / "bad_manifest.csv"
    bad_csv.write_text("clip_id,subject_id\nc1,P01\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required columns"):
        build_mediapipe_activity_dataset_from_manifest(bad_csv, tmp_path / "bad_out", config=cfg, backend=_FakeMPBackend())

    # Valid manifest + missing consent + missing subject_id
    mcsv = tmp_path / "manifest.csv"
    with mcsv.open("w", encoding="utf-8", newline="") as fh:
        cw = csv.writer(fh)
        cw.writerow(["clip_id", "subject_id", "session_id", "activity_label", "video_path", "consent_verified"])
        cw.writerow(["c_ok", "AP01", "S01", "arm_swing_as", str(vpath), "true"])
        cw.writerow(["c_empty_consent", "AP02", "S01", "arm_swing_as", str(vpath), ""])
        cw.writerow(["c_no_subj", "", "S01", "arm_swing_as", str(vpath), "true"])

    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    build_mediapipe_activity_dataset_from_manifest(mcsv, out1, config=cfg, backend=_FakeMPBackend())
    build_mediapipe_activity_dataset_from_manifest(mcsv, out2, config=cfg, backend=_FakeMPBackend())

    # 1. Exact determinism & identical checksums across repeated runs
    cs1 = json.loads((out1 / "checksums_sha256.json").read_text(encoding="utf-8"))
    cs2 = json.loads((out2 / "checksums_sha256.json").read_text(encoding="utf-8"))
    assert cs1 == cs2

    # 2. Exact parity with direct inference-path preprocessing call
    raw_inf, err_inf = extract_mediapipe_sequence_from_video(
        vpath, clip_id="c_ok", subject_id="AP01", session_id="S01", activity_label="arm_swing_as",
        config=cfg, backend=_FakeMPBackend(),
    )
    assert err_inf is None and raw_inf is not None
    pre_inf, perr_inf = preprocess_mediapipe_pose33_sequence(raw_inf, config=cfg)
    assert perr_inf is None and pre_inf is not None
    with np.load(out1 / "mediapipe_dataset_T32.npz", allow_pickle=False) as d:
        assert np.array_equal(d["features_seq"][0], pre_inf.features_seq)

    # 3. Zero raw videos copied into generated output artifacts
    video_exts = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
    assert all(p.suffix.lower() not in video_exts for p in out1.rglob("*"))
    meta1 = json.loads((out1 / "dataset_metadata.json").read_text(encoding="utf-8"))
    assert meta1["rejection_reason_counts"] == {"consent_not_verified": 1, "missing_subject_id": 1}


def test_task5e_hardening_session_predecode_safe_logs_and_fps(tmp_path: Path, monkeypatch) -> None:
    """Task 5E regressions: session_id, pre-decode metadata gate, safe paths, and non-finite/<=0 FPS."""
    import json
    import cv2 as _cv2
    from asdinsight.data import mediapipe_activity_dataset as mpad

    cfg = MediaPipePreprocessConfig(target_length=20, min_raw_frames=10, min_torso_valid_frames=10)
    vpath = tmp_path / "valid_pilot.avi"
    w = _cv2.VideoWriter(str(vpath), _cv2.VideoWriter_fourcc(*"MJPG"), 30.0, (320, 240))
    frame = np.full((240, 320, 3), 130, dtype=np.uint8)
    for _ in range(15):
        w.write(frame)
    w.release()

    # 1. Empty & whitespace-only session_id rejected cleanly (both direct & manifest)
    for bad_sess in ("", "   \t "):
        r, e = raw_landmarks_to_sequence(
            [_synthetic_mp33(320, 240) for _ in range(12)],
            frame_indices=list(range(12)),
            timestamps_sec=[i / 30.0 for i in range(12)],
            frame_width=320,
            frame_height=240,
            source_fps_hz=30.0,
            clip_id="s_bad",
            subject_id="AP01",
            session_id=bad_sess,
            activity_label="squat_sq",
            config=cfg,
        )
        assert r is None and e is not None and e.reason == "missing_session_id"

    # 2. Invalid metadata rejected BEFORE video decoding is ever called
    decode_calls: list[str] = []
    real_extract = mpad.extract_mediapipe_sequence_from_video

    def _spy_extract(*args, **kwargs):
        decode_calls.append(kwargs.get("clip_id", ""))
        return real_extract(*args, **kwargs)

    monkeypatch.setattr(mpad, "extract_mediapipe_sequence_from_video", _spy_extract)

    mcsv = tmp_path / "hardening_manifest.csv"
    with mcsv.open("w", encoding="utf-8", newline="") as fh:
        cw = csv.writer(fh)
        cw.writerow(["clip_id", "subject_id", "session_id", "activity_label", "video_path", "consent_verified"])
        cw.writerow(["c_valid", "AP01", "S01", "squat_sq", str(vpath), "true"])
        cw.writerow(["c_empty_sess", "AP02", "", "squat_sq", str(vpath), "true"])
        cw.writerow(["c_ws_sess", "AP03", "   ", "squat_sq", str(vpath), "true"])
        cw.writerow(["c_no_subj", "", "S01", "squat_sq", str(vpath), "true"])
        cw.writerow(["c_bad_lbl", "AP04", "S01", "invalid_cls", str(vpath), "true"])
        cw.writerow(["c_no_consent", "AP05", "S01", "squat_sq", str(vpath), "false"])
        cw.writerow(["c_missing_file", "AP06", "S01", "squat_sq", str(tmp_path / "secret_dir" / "gone.mp4"), "true"])

    out_dir = tmp_path / "hardening_out"
    meta = build_mediapipe_activity_dataset_from_manifest(
        mcsv, out_dir, config=cfg, backend=_FakeMPBackend()
    )
    # Only c_valid and c_missing_file reached extract_mediapipe_sequence_from_video!
    assert decode_calls == ["c_valid", "c_missing_file"]
    assert meta["valid_sequences"] == 1
    assert meta["rejection_reason_counts"] == {
        "missing_session_id": 2,
        "missing_subject_id": 1,
        "unknown_activity_label": 1,
        "consent_not_verified": 1,
        "missing_video_file": 1,
    }

    # 3. Absolute paths NEVER exposed in rejection logs or dataset_metadata.json
    meta_text = (out_dir / "dataset_metadata.json").read_text(encoding="utf-8")
    assert str(tmp_path) not in meta_text
    assert "secret_dir" not in meta_text
    assert "gone.mp4" in meta_text

    # 4. NaN, +Inf, -Inf, zero, and negative FPS rejected BEFORE frame decoding
    monkeypatch.setattr(mpad, "extract_mediapipe_sequence_from_video", real_extract)
    for bad_fps in (float("nan"), float("inf"), float("-inf"), 0.0, -30.0):
        read_called = False

        class _FakeCap:
            def isOpened(self) -> bool:
                return True

            def get(self, prop: int) -> float:
                if prop == _cv2.CAP_PROP_FPS:
                    return bad_fps
                if prop == _cv2.CAP_PROP_FRAME_WIDTH:
                    return 320.0
                if prop == _cv2.CAP_PROP_FRAME_HEIGHT:
                    return 240.0
                return 0.0

            def read(self):
                nonlocal read_called
                read_called = True
                return False, None

            def release(self) -> None:
                return None

        monkeypatch.setattr(_cv2, "VideoCapture", lambda _p: _FakeCap())
        r_f, e_f = real_extract(
            vpath,
            clip_id="fps_bad",
            subject_id="AP01",
            session_id="S01",
            activity_label="squat_sq",
            config=cfg,
            backend=_FakeMPBackend(),
        )
        assert r_f is None and e_f is not None and e_f.reason == "invalid_video_metadata"
        assert read_called is False
        assert str(tmp_path) not in e_f.detail

    # 5. Valid record produces identical output to direct extraction + preprocessing
    monkeypatch.undo()
    raw_ok, err_ok = real_extract(
        vpath, clip_id="c_valid", subject_id="AP01", session_id="S01", activity_label="squat_sq",
        config=cfg, backend=_FakeMPBackend(),
    )
    assert err_ok is None and raw_ok is not None
    pre_ok, perr_ok = preprocess_mediapipe_pose33_sequence(raw_ok, config=cfg)
    assert perr_ok is None and pre_ok is not None
    with np.load(out_dir / "mediapipe_dataset_T20.npz", allow_pickle=False) as d:
        assert np.array_equal(d["features_seq"][0], pre_ok.features_seq)
    meta_loaded = json.loads(meta_text)
    assert meta_loaded["schema_version"] == MEDIAPIPE_DATASET_SCHEMA_VERSION


