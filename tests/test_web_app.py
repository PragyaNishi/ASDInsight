"""Offline integration and privacy tests for the Phase 5 FastAPI application."""

from __future__ import annotations

import math
import os
import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from asdinsight.config import load_app_config, load_training_config
from asdinsight.landmarks.backend import RawFrameDetections
from asdinsight.landmarks.skeleton import build_upper_body_skeleton
from asdinsight.models.trainer import ModelBundle, run_participant_cv_training
from asdinsight.schemas import (
    AudioCueEvent,
    FrameLandmarks,
    LandmarkPoint,
    NormalizedSampleRecord,
)
from asdinsight.web.app import create_app
from asdinsight.web.service import ScreeningPipelineService


class _SyntheticLandmarkBackend:
    """Deterministic lightweight detector producing 478 face+iris, 33 pose, and 21 hand points."""

    def __init__(self, *, face_present: bool = True) -> None:
        self._step = 0
        self._face_present = face_present

    def detect(self, image_bgr: np.ndarray) -> RawFrameDetections:
        _ = image_bgr
        t = self._step / 15.0
        self._step += 1
        dy = 0.08 * math.sin(2.0 * math.pi * 2.0 * t)

        pose = [LandmarkPoint(x=0.5, y=0.5, z=0.0, visibility=0.95) for _ in range(33)]
        pose[0] = LandmarkPoint(x=0.50, y=0.25, z=0.0, visibility=0.98)   # nose/head
        pose[11] = LandmarkPoint(x=0.40, y=0.42, z=0.0, visibility=0.98)  # left shoulder
        pose[12] = LandmarkPoint(x=0.60, y=0.42, z=0.0, visibility=0.98)  # right shoulder
        pose[13] = LandmarkPoint(x=0.35, y=0.55, z=0.0, visibility=0.95)  # left elbow
        pose[14] = LandmarkPoint(x=0.65, y=0.55, z=0.0, visibility=0.95)  # right elbow
        pose[15] = LandmarkPoint(x=0.32, y=0.62 + dy, z=0.0, visibility=0.95)  # left wrist
        pose[16] = LandmarkPoint(x=0.68, y=0.62 + dy, z=0.0, visibility=0.95)  # right wrist
        pose[23] = LandmarkPoint(x=0.43, y=0.72, z=0.0, visibility=0.95)  # left hip
        pose[24] = LandmarkPoint(x=0.57, y=0.72, z=0.0, visibility=0.95)  # right hip

        face_candidates: list[list[LandmarkPoint]] = []
        if self._face_present:
            face = [LandmarkPoint(x=0.50, y=0.25, z=0.0, visibility=0.95) for _ in range(478)]
            # Pose landmarks / outer eyes / iris centers centered cleanly for front gaze
            face[1] = LandmarkPoint(x=0.50, y=0.26, z=-0.02, visibility=0.98)
            face[33] = LandmarkPoint(x=0.46, y=0.24, z=0.0, visibility=0.98)
            face[133] = LandmarkPoint(x=0.48, y=0.24, z=0.0, visibility=0.98)
            face[263] = LandmarkPoint(x=0.54, y=0.24, z=0.0, visibility=0.98)
            face[362] = LandmarkPoint(x=0.52, y=0.24, z=0.0, visibility=0.98)
            face[61] = LandmarkPoint(x=0.48, y=0.29, z=0.0, visibility=0.98)
            face[291] = LandmarkPoint(x=0.52, y=0.29, z=0.0, visibility=0.98)
            face[152] = LandmarkPoint(x=0.50, y=0.33, z=0.0, visibility=0.98)
            face[10] = LandmarkPoint(x=0.50, y=0.18, z=0.0, visibility=0.98)
            for idx in range(468, 473):
                face[idx] = LandmarkPoint(x=0.47, y=0.24, z=0.0, visibility=0.98)
            for idx in range(473, 478):
                face[idx] = LandmarkPoint(x=0.53, y=0.24, z=0.0, visibility=0.98)
            face_candidates.append(face)

        hand = [LandmarkPoint(x=0.32, y=0.60, z=0.0, visibility=0.95) for _ in range(21)]
        return RawFrameDetections(
            face_candidates=face_candidates,
            pose_landmarks=pose,
            left_hand_landmarks=hand,
            right_hand_landmarks=hand,
        )

    def close(self) -> None:
        return None


def _write_synthetic_video(path: Path, *, num_frames: int = 24, fps: float = 15.0, dark: bool = False) -> Path:
    width, height = 360, 260
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (width, height))
    assert writer.isOpened()
    for i in range(num_frames):
        if dark:
            frame = np.zeros((height, width, 3), dtype=np.uint8)
        else:
            frame = np.full((height, width, 3), 130, dtype=np.uint8)
            # Draw sharp high-contrast edges so Laplacian blur check passes cleanly
            cv2.rectangle(frame, (40 + (i % 5) * 4, 40), (300, 220), (240, 240, 240), 3)
            cv2.circle(frame, (180, 120), 35, (20, 40, 210), -1)
        writer.write(frame)
    writer.release()
    return path


def _make_multimodal_frames(
    *,
    num_frames: int = 24,
    amp: float = 0.08,
    yaw: float = 4.0,
    include_face_iris: bool = True,
) -> list[FrameLandmarks]:
    frames: list[FrameLandmarks] = []
    for i in range(num_frames):
        t = i / 15.0
        dy = amp * math.sin(2.0 * math.pi * 2.0 * t)
        joints = {
            "head": LandmarkPoint(x=0.0, y=-0.5, visibility=0.95),
            "left_shoulder": LandmarkPoint(x=0.3, y=-0.3, visibility=0.95),
            "right_shoulder": LandmarkPoint(x=-0.3, y=-0.3, visibility=0.95),
            "left_elbow": LandmarkPoint(x=0.35, y=0.0, visibility=0.95),
            "right_elbow": LandmarkPoint(x=-0.35, y=0.0, visibility=0.95),
            "left_wrist": LandmarkPoint(x=0.40, y=0.1 + dy, visibility=0.95),
            "right_wrist": LandmarkPoint(x=-0.40, y=0.1 + dy, visibility=0.95),
            "left_hip": LandmarkPoint(x=0.2, y=0.4, visibility=0.95),
            "right_hip": LandmarkPoint(x=-0.2, y=0.4, visibility=0.95),
        }
        face_pts: list[LandmarkPoint] = []
        iris_l: list[LandmarkPoint] = []
        iris_r: list[LandmarkPoint] = []
        if include_face_iris:
            face_pts = [LandmarkPoint(x=0.0, y=-0.5, visibility=0.95) for _ in range(468)]
            face_pts[33] = LandmarkPoint(x=-0.10, y=-0.52, visibility=0.95)
            face_pts[133] = LandmarkPoint(x=-0.02, y=-0.52, visibility=0.95)
            face_pts[362] = LandmarkPoint(x=0.02, y=-0.52, visibility=0.95)
            face_pts[263] = LandmarkPoint(x=0.10, y=-0.52, visibility=0.95)
            iris_r = [LandmarkPoint(x=-0.06, y=-0.52, visibility=0.95) for _ in range(5)]
            iris_l = [LandmarkPoint(x=0.06, y=-0.52, visibility=0.95) for _ in range(5)]

        cur_yaw = yaw + (18.0 if t >= 1.0 else 0.0)
        frames.append(
            FrameLandmarks(
                frame_index=i,
                timestamp_sec=t,
                subject_detected=True,
                face_detected=include_face_iris,
                pose_detected=True,
                face_landmarks=face_pts,
                iris_left_landmarks=iris_l,
                iris_right_landmarks=iris_r,
                head_pose_euler=(
                    {"yaw": cur_yaw, "pitch": 1.0, "roll": 0.0}
                    if include_face_iris
                    else None
                ),
                upper_body=build_upper_body_skeleton(joints),
                normalized=True,
            )
        )
    return frames


def _build_test_bundle(app_cfg) -> ModelBundle:
    t_cfg = load_training_config()
    t_cfg.cross_validation.n_splits = 3
    t_cfg.modeling.candidate_models = ["random_forest"]
    t_cfg.modeling.enable_temporal_models = False
    t_cfg.modeling.augmentation.enabled = False
    t_cfg.modeling.selection.bootstrap_samples = 20

    records: list[NormalizedSampleRecord] = []
    for p_idx in range(8):
        lbl = 1 if p_idx >= 4 else 0
        frames = _make_multimodal_frames(
            num_frames=24,
            amp=0.22 if lbl == 1 else 0.02,
            yaw=26.0 if lbl == 1 else 3.0,
            include_face_iris=True,
        )
        records.append(
            NormalizedSampleRecord(
                sample_id=f"synth_train_{p_idx}",
                dataset_source="MMASD",
                subject_id=f"synth_subj_{p_idx}",
                label=lbl,
                frames=frames,
                audio_cues=[AudioCueEvent(onset_sec=0.5, source="synthetic_test")],
            )
        )
    return run_participant_cv_training(
        records, training_config=t_cfg, app_config=app_cfg, model_version="0.5.0-test"
    )


def test_frontend_routes_health_and_ephemeral_video_cleanup(tmp_path: Path) -> None:
    cfg = load_app_config()
    cfg.app.temp_dir = tmp_path / "ephemeral_tmp"
    cfg.video.min_duration_sec = 1.0

    svc = ScreeningPipelineService(
        app_config=cfg,
        auto_load_bundle=False,
        backend_factory=lambda: _SyntheticLandmarkBackend(face_present=True),
        db_path=tmp_path / "test_state.sqlite3",
    )
    client = TestClient(create_app(service=svc))

    idx_resp = client.get("/")
    assert idx_resp.status_code == 200
    assert "not a medical or clinical" in idx_resp.text.lower()
    # Verify complete 8-page flow + login eye toggle + non-diagnostic disclaimers
    for marker in (
        "authPage",
        "tabSignIn",
        "tabCreateAccount",
        "togglePasswordBtn",
        "demoAuthBtn",
        "appShell",
        "dashboardView",
        "videoAnalysisView",
        "resultsView",
        "howItWorksView",
        "researchView",
        "reportsView",
        "aboutView",
        "settingsView",
        "logoutBtn",
        "quickQaBtn",
        "startAnalysisBtn",
    ):
        assert marker in idx_resp.text

    fav_resp = client.get("/favicon.ico")
    assert fav_resp.status_code == 200
    assert "image/svg+xml" in fav_resp.headers["content-type"]
    assert "<svg" in fav_resp.text
    assert "#164E56" in fav_resp.text
    assert "#F7F7F0" in fav_resp.text

    css_resp = client.get("/static/styles.css")
    assert css_resp.status_code == 200
    for token in (
        "--primary: #164E56",
        "--secondary: #8FAF9D",
        "--bg: #F7F7F0",
        "--card: #FFFFFF",
        "--accent: #DCEBE4",
        "--text: #263238",
    ):
        assert token in css_resp.text

    js_resp = client.get("/static/app.js")
    assert js_resp.status_code == 200
    assert "/api/v1/auth/register" in js_resp.text
    assert "/api/v1/auth/login" in js_resp.text
    assert "/api/v1/analyze/video/quality-check" in js_resp.text
    assert "renderAnalysisResult" in js_resp.text
    assert "#164E56" in js_resp.text
    assert "#8FAF9D" in js_resp.text

    health = client.get("/api/v1/health").json()
    assert health["status"] == "ok"
    assert health["model_loaded"] is False
    assert health["ephemeral_only"] is True

    # Valid video upload in indicators-only mode -> features extracted, temp video wiped!
    vid_path = _write_synthetic_video(tmp_path / "src.mp4", num_frames=24, fps=15.0, dark=False)
    with vid_path.open("rb") as fh:
        resp = client.post(
            "/api/v1/analyze/video",
            files={"file": ("clip.mp4", fh, "video/mp4")},
            data={"audio_cues_json": "0.5"},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_loaded"] is False
    assert body["prediction"] is None
    assert body["qa_report"]["passed"] is True
    assert body["privacy"]["raw_media_deleted"] is True
    assert body["privacy"]["persistent_media_stored"] is False
    assert list(cfg.app.temp_dir.iterdir()) == []

    # Invalid extension returns 400 cleanly; oversized returns 413 and wipes temp dir
    bad_ext = client.post(
        "/api/v1/analyze/video",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert bad_ext.status_code == 400

    cfg.video.max_file_size_mb = 1
    big_resp = client.post(
        "/api/v1/analyze/video",
        files={"file": ("too_big.mp4", b"0" * (1024 * 1024 + 100), "video/mp4")},
    )
    assert big_resp.status_code == 413
    assert list(cfg.app.temp_dir.iterdir()) == []


def test_dark_video_qa_gating_missing_modality_and_pdf_download(tmp_path: Path) -> None:
    cfg = load_app_config()
    cfg.app.temp_dir = tmp_path / "ephemeral_tmp"
    cfg.video.min_duration_sec = 1.0
    bundle = _build_test_bundle(cfg)

    svc = ScreeningPipelineService(
        app_config=cfg,
        model_bundle=bundle,
        auto_load_bundle=False,
        backend_factory=lambda: _SyntheticLandmarkBackend(face_present=True),
        db_path=tmp_path / "test_state.sqlite3",
    )
    client = TestClient(create_app(service=svc))

    # 1. Dark video fails QA -> gated as insufficient_quality and raw file deleted
    dark_vid = _write_synthetic_video(tmp_path / "dark.mp4", num_frames=24, fps=15.0, dark=True)
    with dark_vid.open("rb") as fh:
        dark_resp = client.post(
            "/api/v1/analyze/video",
            files={"file": ("dark.mp4", fh, "video/mp4")},
        )
    assert dark_resp.status_code == 200
    dark_body = dark_resp.json()
    assert dark_body["qa_report"]["passed"] is False
    assert dark_body["prediction"]["indicator_tier"] == "insufficient_quality"
    assert dark_body["prediction"]["screening_score"] is None
    assert dark_body["privacy"]["raw_media_deleted"] is True
    assert list(cfg.app.temp_dir.iterdir()) == []

    # 2. Pose-only skeleton missing face/iris/audio -> gated as insufficient_quality
    pose_only = _make_multimodal_frames(num_frames=24, amp=0.18, include_face_iris=False)
    sk_missing_resp = client.post(
        "/api/v1/analyze/skeleton",
        json={
            "sample_id": "pose-only-1",
            "source_format": "canonical",
            "frames": [f.model_dump(mode="json") for f in pose_only],
            "audio_cues": [],
            "normalize_input": False,
        },
    )
    assert sk_missing_resp.status_code == 200
    sk_miss = sk_missing_resp.json()
    assert sk_miss["prediction"]["indicator_tier"] == "insufficient_quality"
    assert sk_miss["prediction"]["screening_score"] is None
    assert "face_landmarks" in sk_miss["modality_availability"]["missing_modalities"]
    assert "audio_cues" in sk_miss["modality_availability"]["missing_modalities"]

    # 3. Valid multimodal skeleton + audio cue -> scored + SHAP explanation + downloadable reports
    full_frames = _make_multimodal_frames(num_frames=24, amp=0.22, yaw=26.0, include_face_iris=True)
    sk_ok_resp = client.post(
        "/api/v1/analyze/skeleton",
        json={
            "sample_id": "multimodal-ok-1",
            "source_format": "canonical",
            "frames": [f.model_dump(mode="json") for f in full_frames],
            "audio_cues": [{"onset_sec": 0.5, "source": "synthetic_test"}],
            "normalize_input": False,
        },
    )
    assert sk_ok_resp.status_code == 200
    sk_ok = sk_ok_resp.json()
    assert sk_ok["model_loaded"] is True
    assert sk_ok["prediction"]["indicator_tier"] != "insufficient_quality"
    assert sk_ok["prediction"]["screening_score"] is not None
    assert sk_ok["explanation"] is not None
    assert sk_ok["explanation"]["shap_sum_check_delta"] < 0.05

    aid = sk_ok["analysis_id"]
    pdf_resp = client.get(f"/api/v1/reports/{aid}/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"] == "application/pdf"
    assert pdf_resp.content.startswith(b"%PDF-")

    html_resp = client.get(f"/api/v1/reports/{aid}/html")
    assert html_resp.status_code == 200
    assert "multimodal-ok-1" in html_resp.text

    json_resp = client.get(f"/api/v1/reports/{aid}/json")
    assert json_resp.status_code == 200
    assert json_resp.json()["analysis_id"] == aid

    stateless_pdf = client.post("/api/v1/reports/pdf", json=sk_ok)
    assert stateless_pdf.status_code == 200
    assert stateless_pdf.content.startswith(b"%PDF-")


def test_purge_expired_temp_files(tmp_path: Path) -> None:
    cfg = load_app_config()
    cfg.app.temp_dir = tmp_path / "ephemeral_tmp"
    cfg.app.temp_file_ttl_hours = 1

    svc = ScreeningPipelineService(app_config=cfg, auto_load_bundle=False)
    stale_dir = cfg.app.temp_dir / "ephemeral_old"
    stale_dir.mkdir(parents=True)
    (stale_dir / "leftover.mp4").write_bytes(b"123")
    old_ts = time.time() - 7200.0
    os.utime(stale_dir, (old_ts, old_ts))

    fresh_dir = cfg.app.temp_dir / "ephemeral_new"
    fresh_dir.mkdir(parents=True)

    removed = svc.purge_expired_temp_files()
    assert removed == 1
    assert not stale_dir.exists()
    assert fresh_dir.exists()


def test_auth_scrypt_dashboard_qa_and_report_isolation(tmp_path: Path) -> None:
    import sqlite3

    cfg = load_app_config()
    cfg.app.temp_dir = tmp_path / "ephemeral_tmp"
    cfg.video.min_duration_sec = 1.0
    db_file = tmp_path / "auth_state.sqlite3"

    svc = ScreeningPipelineService(
        app_config=cfg,
        auto_load_bundle=False,
        backend_factory=lambda: _SyntheticLandmarkBackend(face_present=True),
        db_path=db_file,
    )
    app = create_app(service=svc)

    # Unauthenticated calls to protected endpoints must return 401
    anon_client = TestClient(app)
    assert anon_client.get("/api/v1/auth/me").status_code == 401
    assert anon_client.get("/api/v1/dashboard").status_code == 401
    assert anon_client.get("/api/v1/reports").status_code == 401

    # Register User A and confirm password is scrypt-hashed in SQLite (never plaintext)
    client_a = TestClient(app)
    reg_a = client_a.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Dr. Ananya Rao",
            "email": "ananya@example.org",
            "password": "StrongPass123!",
        },
    )
    assert reg_a.status_code == 200
    assert reg_a.json()["auth_mode"] == "local_scrypt_session"
    assert reg_a.json()["is_demo"] is False

    # Duplicate email returns 409; wrong password returns 401
    dup = client_a.post(
        "/api/v1/auth/register",
        json={"full_name": "Dup", "email": "ananya@example.org", "password": "OtherPass123!"},
    )
    assert dup.status_code == 409
    bad_login = anon_client.post(
        "/api/v1/auth/login",
        json={"email": "ananya@example.org", "password": "WrongPassword"},
    )
    assert bad_login.status_code == 401

    conn = sqlite3.connect(str(db_file))
    pw_hash = conn.execute(
        "SELECT password_hash FROM users WHERE email = ?", ("ananya@example.org",)
    ).fetchone()[0]
    conn.close()
    assert pw_hash.startswith("scrypt$")
    assert "StrongPass123!" not in pw_hash

    # Dashboard & live Dataset inventory
    dash = client_a.get("/api/v1/dashboard")
    assert dash.status_code == 200
    assert dash.json()["total_analyses"] == 0
    datasets = client_a.get("/api/v1/datasets")
    assert datasets.status_code == 200
    assert {d["source"] for d in datasets.json()} == {
        "MMASD", "DREAM", "ChildPlay_Gaze", "SSBD", "MMDB_RTN"
    }

    # Pre-flight quality check passes bright clip, fails dark clip, leaves temp_dir empty
    bright_vid = _write_synthetic_video(tmp_path / "bright.mp4", num_frames=24, fps=15.0, dark=False)
    dark_vid = _write_synthetic_video(tmp_path / "dark.mp4", num_frames=24, fps=15.0, dark=True)
    with bright_vid.open("rb") as fh:
        qa_ok = client_a.post("/api/v1/analyze/video/quality-check", files={"file": ("b.mp4", fh, "video/mp4")})
    assert qa_ok.status_code == 200 and qa_ok.json()["passed"] is True
    with dark_vid.open("rb") as fh:
        qa_bad = client_a.post("/api/v1/analyze/video/quality-check", files={"file": ("d.mp4", fh, "video/mp4")})
    assert qa_bad.status_code == 200 and qa_bad.json()["passed"] is False
    assert list(cfg.app.temp_dir.iterdir()) == []

    # User A uploads video -> saved in SQLite under User A, stages recorded, PDF works
    with bright_vid.open("rb") as fh:
        run_a = client_a.post(
            "/api/v1/analyze/video",
            files={"file": ("child_clip.mp4", fh, "video/mp4")},
        )
    assert run_a.status_code == 200
    res_a = run_a.json()
    aid = res_a["analysis_id"]
    assert res_a["source_filename"] == "child_clip.mp4"
    assert len(res_a["processing_stages"]) >= 5
    assert list(cfg.app.temp_dir.iterdir()) == []

    hist_a = client_a.get("/api/v1/reports")
    assert hist_a.status_code == 200
    assert len(hist_a.json()) == 1 and hist_a.json()[0]["analysis_id"] == aid
    assert client_a.get(f"/api/v1/reports/{aid}/pdf").status_code == 200

    # User isolation: anonymous (401) and User B (403) cannot access User A's saved report
    assert anon_client.get(f"/api/v1/reports/{aid}/pdf").status_code == 401
    client_b = TestClient(app)
    assert (
        client_b.post(
            "/api/v1/auth/register",
            json={"full_name": "User B", "email": "b@example.org", "password": "PasswordB99!"},
        ).status_code
        == 200
    )
    assert client_b.get(f"/api/v1/reports/{aid}").status_code == 403
    assert client_b.get(f"/api/v1/reports/{aid}/pdf").status_code == 403

    # Update profile + Demo mode + Logout check
    upd = client_a.patch(
        "/api/v1/auth/profile",
        json={"full_name": "Dr. A. Rao", "preferred_export": "html"},
    )
    assert upd.status_code == 200 and upd.json()["preferred_export"] == "html"
    assert client_a.post("/api/v1/auth/logout").status_code == 200
    assert client_a.get("/api/v1/auth/me").status_code == 401

    demo_client = TestClient(app)
    demo_res = demo_client.post("/api/v1/auth/demo")
    assert demo_res.status_code == 200
    assert demo_res.json()["is_demo"] is True
    assert demo_res.json()["auth_mode"] == "demo_session"
