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


def _csrf_headers(client: TestClient) -> dict[str, str]:
    token = client.cookies.get("asdinsight_csrf", "")
    return {"X-CSRF-Token": token} if token else {}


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
    for p_idx in range(16):
        lbl = 1 if p_idx >= 8 else 0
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

    # Authenticate before invoking analysis endpoints (fail-closed auth boundary).
    reg_resp = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "Test Researcher",
            "email": "cleanup@example.org",
            "password": "SafePassword123!",
        },
    )
    assert reg_resp.status_code == 200

    # Valid video upload in indicators-only mode -> features extracted, temp video wiped!
    csrf = _csrf_headers(client)
    vid_path = _write_synthetic_video(tmp_path / "src.mp4", num_frames=24, fps=15.0, dark=False)
    with vid_path.open("rb") as fh:
        resp = client.post(
            "/api/v1/analyze/video",
            files={"file": ("clip.mp4", fh, "video/mp4")},
            data={"audio_cues_json": "0.5"},
            headers=csrf,
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_loaded"] is False
    assert body["prediction"] is None
    assert body["qa_report"]["passed"] is True
    assert body["privacy"]["raw_media_deleted"] is True
    assert body["privacy"]["persistent_media_stored"] is False
    assert list(cfg.app.temp_dir.iterdir()) == []

    # Invalid extension returns 400 cleanly; spoofed container signature returns 400; oversized returns 413 and wipes temp dir
    bad_ext = client.post(
        "/api/v1/analyze/video",
        files={"file": ("notes.txt", b"hello", "text/plain")},
        headers=csrf,
    )
    assert bad_ext.status_code == 400

    spoof_mp4 = client.post(
        "/api/v1/analyze/video",
        files={"file": ("fake.mp4", b"\x89PNG\r\n\x1a\n" + b"\x00" * 64, "video/mp4")},
        headers=csrf,
    )
    assert spoof_mp4.status_code == 400
    assert list(cfg.app.temp_dir.iterdir()) == []

    cfg.video.max_file_size_mb = 1
    big_resp = client.post(
        "/api/v1/analyze/video",
        files={"file": ("too_big.mp4", b"0" * (1024 * 1024 + 100), "video/mp4")},
        headers=csrf,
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
    reg_resp = client.post(
        "/api/v1/auth/register",
        json={
            "full_name": "QA Researcher",
            "email": "qa@example.org",
            "password": "SafePassword123!",
        },
    )
    assert reg_resp.status_code == 200

    # 1. Dark video fails QA -> gated as insufficient_quality and raw file deleted
    csrf = _csrf_headers(client)
    dark_vid = _write_synthetic_video(tmp_path / "dark.mp4", num_frames=24, fps=15.0, dark=True)
    with dark_vid.open("rb") as fh:
        dark_resp = client.post(
            "/api/v1/analyze/video",
            files={"file": ("dark.mp4", fh, "video/mp4")},
            headers=csrf,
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
        headers=csrf,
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
        headers=csrf,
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
    assert pdf_resp.headers["x-report-provenance"] == "server_verified"
    assert pdf_resp.content.startswith(b"%PDF-")

    html_resp = client.get(f"/api/v1/reports/{aid}/html")
    assert html_resp.status_code == 200
    assert html_resp.headers["x-report-provenance"] == "server_verified"
    assert "multimodal-ok-1" in html_resp.text

    json_resp = client.get(f"/api/v1/reports/{aid}/json")
    assert json_resp.status_code == 200
    assert json_resp.headers["x-report-provenance"] == "server_verified"
    assert json_resp.json()["analysis_id"] == aid

    stateless_pdf = client.post("/api/v1/reports/pdf", json=sk_ok, headers=csrf)
    assert stateless_pdf.status_code == 200
    assert stateless_pdf.headers["x-report-provenance"] == "client_supplied_unverified"
    assert "unverified_client_report" in stateless_pdf.headers["content-disposition"]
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
    csrf_a = _csrf_headers(client_a)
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
        qa_ok = client_a.post(
            "/api/v1/analyze/video/quality-check",
            files={"file": ("b.mp4", fh, "video/mp4")},
            headers=csrf_a,
        )
    assert qa_ok.status_code == 200 and qa_ok.json()["passed"] is True
    with dark_vid.open("rb") as fh:
        qa_bad = client_a.post(
            "/api/v1/analyze/video/quality-check",
            files={"file": ("d.mp4", fh, "video/mp4")},
            headers=csrf_a,
        )
    assert qa_bad.status_code == 200 and qa_bad.json()["passed"] is False
    assert list(cfg.app.temp_dir.iterdir()) == []

    # User A uploads video -> saved in SQLite under User A, stages recorded, PDF works
    with bright_vid.open("rb") as fh:
        run_a = client_a.post(
            "/api/v1/analyze/video",
            files={"file": ("child_clip.mp4", fh, "video/mp4")},
            headers=csrf_a,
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
        headers=csrf_a,
    )
    assert upd.status_code == 200 and upd.json()["preferred_export"] == "html"
    assert client_a.post("/api/v1/auth/logout", headers=csrf_a).status_code == 200
    assert client_a.get("/api/v1/auth/me").status_code == 401

    demo_client = TestClient(app)
    demo_res = demo_client.post("/api/v1/auth/demo")
    assert demo_res.status_code == 200
    assert demo_res.json()["is_demo"] is True
    assert demo_res.json()["auth_mode"] == "demo_session"


def test_auth_boundaries_demo_isolation_pdf_provenance_and_public_demo_mode(
    tmp_path: Path,
) -> None:
    """Task 3 regressions: strict auth, demo isolation, no anonymous report lookup, PDF provenance."""
    cfg = load_app_config()
    cfg.app.temp_dir = tmp_path / "ephemeral_tmp"
    cfg.video.min_duration_sec = 1.0
    cfg.app.allow_public_demo_analysis = False

    svc = ScreeningPipelineService(
        app_config=cfg,
        auto_load_bundle=False,
        backend_factory=lambda: _SyntheticLandmarkBackend(face_present=True),
        db_path=tmp_path / "state" / "auth_boundary.sqlite3",
    )
    app = create_app(service=svc)
    anon = TestClient(app)

    vid_path = _write_synthetic_video(tmp_path / "sample.mp4", num_frames=24, fps=15.0, dark=False)
    sk_payload = {
        "sample_id": "auth-skel-1",
        "source_format": "canonical",
        "frames": [f.model_dump(mode="json") for f in _make_multimodal_frames(num_frames=24)],
        "audio_cues": [],
        "normalize_input": False,
    }

    # 1. Anonymous analysis & report generation must fail with 401 when allow_public_demo_analysis=False
    with vid_path.open("rb") as fh:
        assert (
            anon.post("/api/v1/analyze/video/quality-check", files={"file": ("v.mp4", fh, "video/mp4")}).status_code
            == 401
        )
    with vid_path.open("rb") as fh:
        assert (
            anon.post("/api/v1/analyze/video", files={"file": ("v.mp4", fh, "video/mp4")}).status_code
            == 401
        )
    assert anon.post("/api/v1/analyze/skeleton", json=sk_payload).status_code == 401
    assert anon.get("/api/v1/reports/does_not_exist").status_code == 401

    # 2. Demo-user isolation: Demo A cannot access Demo B's analysis or PDF
    demo_a = TestClient(app)
    demo_b = TestClient(app)
    assert demo_a.post("/api/v1/auth/demo").status_code == 200
    assert demo_b.post("/api/v1/auth/demo").status_code == 200

    res_demo_a = demo_a.post("/api/v1/analyze/skeleton", json=sk_payload, headers=_csrf_headers(demo_a))
    assert res_demo_a.status_code == 200
    aid_a = res_demo_a.json()["analysis_id"]
    assert res_demo_a.json()["report_provenance"] == "server_verified"

    assert demo_a.get(f"/api/v1/reports/{aid_a}").status_code == 200
    assert demo_a.get(f"/api/v1/reports/{aid_a}/pdf").status_code == 200
    assert demo_b.get(f"/api/v1/reports/{aid_a}").status_code == 403
    assert demo_b.get(f"/api/v1/reports/{aid_a}/pdf").status_code == 403
    assert demo_b.get(f"/api/v1/reports/{aid_a}/html").status_code == 403
    assert demo_b.get(f"/api/v1/reports/{aid_a}/json").status_code == 403
    assert anon.get(f"/api/v1/reports/{aid_a}").status_code == 401
    assert anon.post("/api/v1/reports/pdf", json=res_demo_a.json()).status_code == 401

    # 3. Client-supplied PDF payload cannot impersonate a server-verified report
    spoof_payload = dict(res_demo_a.json())
    spoof_payload["report_provenance"] = "server_verified"
    spoof_pdf = demo_b.post("/api/v1/reports/pdf", json=spoof_payload, headers=_csrf_headers(demo_b))
    assert spoof_pdf.status_code == 200
    assert spoof_pdf.headers["x-report-provenance"] == "client_supplied_unverified"
    assert "unverified_client_report" in spoof_pdf.headers["content-disposition"]

    from asdinsight.reporting.html import generate_screening_report_html
    from asdinsight.schemas import ScreeningAnalysisResult

    unverified_model = ScreeningAnalysisResult.model_validate(
        {**spoof_payload, "report_provenance": "client_supplied_unverified"}
    )
    unverified_html = generate_screening_report_html(unverified_model)
    assert "UNVERIFIED CLIENT-SUPPLIED REPORT" in unverified_html

    # 4. Explicit public-demo mode allows anonymous analyze response but never caches/exposes via GET /reports/{id}
    pub_cfg = load_app_config()
    pub_cfg.app.temp_dir = tmp_path / "pub_tmp"
    pub_cfg.app.allow_public_demo_analysis = True
    pub_svc = ScreeningPipelineService(
        app_config=pub_cfg,
        auto_load_bundle=False,
        db_path=tmp_path / "state" / "pub_state.sqlite3",
    )
    pub_anon = TestClient(create_app(service=pub_svc))
    pub_res = pub_anon.post("/api/v1/analyze/skeleton", json=sk_payload)
    assert pub_res.status_code == 200
    pub_id = pub_res.json()["analysis_id"]
    assert pub_svc.get_cached_result(pub_id) is None
    assert pub_anon.get(f"/api/v1/reports/{pub_id}").status_code == 401
    assert pub_anon.get(f"/api/v1/reports/{pub_id}/pdf").status_code == 401


def test_sqlite_persistent_db_survives_temp_purge_and_warns_on_legacy_db(
    tmp_path: Path, caplog
) -> None:
    """Task 4 regressions: DB stored outside tmp, temp purge preserves DB/sidecars, legacy DB preserved."""
    import logging

    # 1. Legacy DB inside tmp/ is NOT overwritten or deleted; warning is logged
    cfg = load_app_config()
    cfg.app.temp_dir = tmp_path / "tmp"
    cfg.app.database_path = tmp_path / "data" / "state" / "asdinsight_state.sqlite3"
    cfg.app.temp_dir.mkdir(parents=True)
    legacy_db = cfg.app.temp_dir / "asdinsight_state.sqlite3"
    legacy_db.write_bytes(b"legacy-sqlite-sentinel")

    with caplog.at_level(logging.WARNING, logger="asdinsight.web.service"):
        svc = ScreeningPipelineService(app_config=cfg, auto_load_bundle=False)

    assert cfg.app.database_path.exists()
    assert legacy_db.read_bytes() == b"legacy-sqlite-sentinel"
    assert any("Legacy SQLite database found" in rec.message for rec in caplog.records)

    # Aged legacy DB + sidecars inside tmp/ MUST survive temp purge even when active DB is elsewhere
    legacy_wal = cfg.app.temp_dir / "asdinsight_state.sqlite3-wal"
    legacy_wal.write_bytes(b"legacy-wal")
    old_ts = time.time() - 7200.0
    for target in (legacy_db, legacy_wal):
        os.utime(target, (old_ts, old_ts))
    assert svc.purge_expired_temp_files() == 0
    assert legacy_db.read_bytes() == b"legacy-sqlite-sentinel"
    assert legacy_wal.read_bytes() == b"legacy-wal"
    svc.store.close()

    # 2. Even if database_path is explicitly overridden inside temp_dir, purge preserves DB + sidecars
    in_tmp_cfg = load_app_config()
    in_tmp_cfg.app.temp_dir = tmp_path / "override_tmp"
    in_tmp_cfg.app.database_path = in_tmp_cfg.app.temp_dir / "custom.sqlite3"
    in_tmp_cfg.app.temp_file_ttl_hours = 1
    svc_override = ScreeningPipelineService(app_config=in_tmp_cfg, auto_load_bundle=False)
    wal_file = in_tmp_cfg.app.temp_dir / "custom.sqlite3-wal"
    shm_file = in_tmp_cfg.app.temp_dir / "custom.sqlite3-shm"
    stale_video_dir = in_tmp_cfg.app.temp_dir / "ephemeral_old_clip"
    wal_file.write_bytes(b"wal")
    shm_file.write_bytes(b"shm")
    stale_video_dir.mkdir()
    old_ts = time.time() - 7200.0
    for target in (in_tmp_cfg.app.database_path, wal_file, shm_file, stale_video_dir):
        os.utime(target, (old_ts, old_ts))

    removed = svc_override.purge_expired_temp_files()
    assert removed == 1
    assert not stale_video_dir.exists()
    assert in_tmp_cfg.app.database_path.exists()
    assert wal_file.exists()
    assert shm_file.exists()
    svc_override.store.close()


def test_phase4_rate_limiting_csrf_secure_cookies_and_security_headers(tmp_path: Path) -> None:
    """Phase 4 security regressions: rate limiting, CSRF enforcement, Secure cookies, headers."""
    cfg = load_app_config()
    cfg.app.temp_dir = tmp_path / "sec_tmp"
    cfg.app.auth_rate_limit_max_attempts = 2
    cfg.app.auth_rate_limit_window_sec = 60
    cfg.app.session_cookie_secure = True
    cfg.app.csrf_enabled = True

    svc = ScreeningPipelineService(
        app_config=cfg,
        auto_load_bundle=False,
        db_path=tmp_path / "state" / "sec.sqlite3",
    )
    app = create_app(service=svc)
    client = TestClient(app, base_url="https://testserver")

    # 1. Security headers present on responses
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.headers["x-content-type-options"] == "nosniff"
    assert health.headers["x-frame-options"] == "DENY"
    assert health.headers["referrer-policy"] == "same-origin"

    # 2. Register sets both session and CSRF cookies with Secure attribute when configured
    reg = client.post(
        "/api/v1/auth/register",
        json={"full_name": "Sec Tester", "email": "sec@example.org", "password": "StrongPassword99!"},
    )
    assert reg.status_code == 200
    set_cookies = reg.headers.get_list("set-cookie")
    assert any("asdinsight_session=" in c and "Secure" in c and "HttpOnly" in c for c in set_cookies)
    assert any("asdinsight_csrf=" in c and "Secure" in c for c in set_cookies)

    # 3. Missing or mismatched CSRF token on cookie-authenticated state change returns 403
    no_csrf = client.patch(
        "/api/v1/auth/profile",
        json={"full_name": "Tampered", "preferred_export": "json"},
    )
    assert no_csrf.status_code == 403
    bad_csrf = client.patch(
        "/api/v1/auth/profile",
        json={"full_name": "Tampered", "preferred_export": "json"},
        headers={"X-CSRF-Token": "wrong-token"},
    )
    assert bad_csrf.status_code == 403
    assert client.delete("/api/v1/reports").status_code == 403

    # Matching CSRF token succeeds
    ok_csrf = client.patch(
        "/api/v1/auth/profile",
        json={"full_name": "Verified Name", "preferred_export": "html"},
        headers=_csrf_headers(client),
    )
    assert ok_csrf.status_code == 200
    assert ok_csrf.json()["full_name"] == "Verified Name"

    # 4. Rate limiting returns 429 with Retry-After after max_attempts
    assert client.post("/api/v1/auth/login", json={"email": "sec@example.org", "password": "bad"}).status_code == 401
    assert client.post("/api/v1/auth/login", json={"email": "sec@example.org", "password": "bad"}).status_code == 401
    rl_login = client.post("/api/v1/auth/login", json={"email": "sec@example.org", "password": "bad"})
    assert rl_login.status_code == 429
    assert int(rl_login.headers["retry-after"]) >= 1

    assert client.post("/api/v1/auth/demo").status_code == 200
    assert client.post("/api/v1/auth/demo").status_code == 200
    assert client.post("/api/v1/auth/demo").status_code == 429
    svc.close()


def test_phase4_session_expiry_demo_cleanup_and_persistence(tmp_path: Path) -> None:
    """Phase 4 lifecycle regressions: expired sessions & stale demo accounts purged, registered preserved."""
    import sqlite3
    from datetime import datetime, timedelta, timezone

    from asdinsight.web.store import LocalStateStore

    db_file = tmp_path / "state" / "lifecycle.sqlite3"
    store = LocalStateStore(db_file)
    reg_user, reg_tok = store.register_user(
        full_name="Keep Me", email="keep@example.org", password="KeepPassword123!"
    )
    old_demo, old_demo_tok = store.create_demo_session()
    fresh_demo, fresh_demo_tok = store.create_demo_session()

    past_iso = (datetime.now(timezone.utc) - timedelta(hours=48)).isoformat()
    con = sqlite3.connect(str(db_file))
    con.execute("UPDATE users SET created_at_utc = ? WHERE user_id = ?", (past_iso, old_demo.user_id))
    con.execute("UPDATE users SET created_at_utc = ? WHERE user_id = ?", (past_iso, reg_user.user_id))
    con.execute("UPDATE sessions SET expires_at_utc = ? WHERE user_id = ?", (past_iso, old_demo.user_id))
    con.commit()
    con.close()

    stats = store.cleanup_expired_sessions_and_demo_users(demo_ttl_hours=24)
    assert stats["expired_sessions_deleted"] == 1
    assert stats["stale_demo_users_deleted"] == 1
    assert store.get_user_for_token(old_demo_tok) is None
    assert store.get_user_for_token(fresh_demo_tok) is not None
    assert store.get_user_for_token(reg_tok) is not None
    store.close()

    # Persistence across reopen
    reopened = LocalStateStore(db_file)
    assert reopened.get_user_for_token(reg_tok) is not None
    reopened.close()


def test_phase4_lazy_import_no_db_side_effect_and_frontend_reliability(tmp_path: Path) -> None:
    """Phase 4 regressions: import creates no DB, version sync, no fake ticker/alert(), full logout reset."""
    import os
    import subprocess
    import sys

    from asdinsight import __version__

    # 1. Importing asdinsight.web.app must NOT create the configured SQLite DB file
    isolated_db = tmp_path / "never_created" / "state.sqlite3"
    env = dict(os.environ)
    env["ASDINSIGHT_APP__DATABASE_PATH"] = str(isolated_db)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import importlib; m = importlib.import_module('asdinsight.web.app'); "
            "assert m.app._app is None; print(m.__name__)",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "asdinsight.web.app" in proc.stdout
    assert not isolated_db.exists()
    assert not isolated_db.parent.exists()

    # 2. Version synchronized across package, pyproject.toml, and FastAPI app
    pyproject_text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    assert f'version = "{__version__}"' in pyproject_text
    assert create_app(
        service=ScreeningPipelineService(
            auto_load_bundle=False, db_path=tmp_path / "ver.sqlite3"
        )
    ).version == __version__

    # 3. Frontend reliability: no timer-simulated stage ticker, no native alert(), CSRF + logout cleanup present
    static_dir = Path(__file__).resolve().parents[1] / "src" / "asdinsight" / "web" / "static"
    js_text = (static_dir / "app.js").read_text(encoding="utf-8")
    html_text = (static_dir / "index.html").read_text(encoding="utf-8")
    assert "setInterval" not in js_text
    assert "stageTicker" not in js_text
    assert "alert(" not in js_text
    assert "clearSensitiveClientState" in js_text
    assert "X-CSRF-Token" in js_text
    assert "asdinsight_csrf" in js_text
    assert "handleAuthExpired" in js_text
    assert "processingSpinnerRow" in html_text
    assert "reportsFeedback" in html_text
    assert "dashboardFeedback" in html_text


def test_phase4_prompt2_auth_precedes_validation_and_sanitizes_sample_id(tmp_path: Path) -> None:
    """Malformed unauthenticated analysis/report POSTs return 401 (not 422), and unsafe sample_id is sanitized."""
    cfg = load_app_config()
    cfg.app.temp_dir = tmp_path / "p4p2_tmp"
    cfg.app.allow_public_demo_analysis = False
    svc = ScreeningPipelineService(
        app_config=cfg,
        auto_load_bundle=False,
        db_path=tmp_path / "state" / "p4p2.sqlite3",
    )
    app = create_app(service=svc)
    client = TestClient(app)

    # 1. Anonymous malformed requests must return 401 BEFORE FastAPI 422 body validation
    assert client.post("/api/v1/analyze/skeleton", json={}).status_code == 401
    assert client.post("/api/v1/analyze/video", data={}).status_code == 401
    assert client.post("/api/v1/analyze/video/quality-check", data={}).status_code == 401
    assert client.post("/api/v1/reports/pdf", json={}).status_code == 401

    # 2. Authenticate and confirm malformed payload now returns 422 as expected
    reg = client.post(
        "/api/v1/auth/register",
        json={"full_name": "Audit User", "email": "audit@example.org", "password": "AuditPassword99!"},
    )
    assert reg.status_code == 200
    headers = _csrf_headers(client)
    assert client.post("/api/v1/analyze/skeleton", json={}, headers=headers).status_code == 422

    # 3. Unsafe sample_id does not become a broken/injectable analysis_id
    frames = _make_multimodal_frames(num_frames=24, amp=0.22, yaw=26.0, include_face_iris=True)
    skel = {
        "sample_id": "../evil/<script>alert(1)</script>",
        "source_format": "canonical",
        "frames": [f.model_dump(mode="json") for f in frames],
        "audio_cues": [{"onset_sec": 0.5, "source": "synthetic_test"}],
        "normalize_input": False,
    }
    resp = client.post("/api/v1/analyze/skeleton", json=skel, headers=headers)
    assert resp.status_code == 200
    aid = resp.json()["analysis_id"]
    assert "/" not in aid and "<" not in aid and ".." not in aid
    assert client.get(f"/api/v1/reports/{aid}/json").status_code == 200
    assert client.get(f"/api/v1/reports/{aid}/html").status_code == 200
    pdf_resp = client.get(f"/api/v1/reports/{aid}/pdf")
    assert pdf_resp.status_code == 200
    assert pdf_resp.content.startswith(b"%PDF-")
    assert pdf_resp.headers["x-report-provenance"] == "server_verified"

    # 4. Expired/revoked session returns 401 before 422 on malformed payload
    saved_session = client.cookies.get("asdinsight_session")
    assert saved_session
    assert client.post("/api/v1/auth/logout", headers=headers).status_code == 200
    stale_headers = {**headers, "Cookie": f"asdinsight_session={saved_session}; asdinsight_csrf={headers['X-CSRF-Token']}"}
    assert client.post("/api/v1/analyze/skeleton", json={}, headers=stale_headers).status_code == 401
    svc.close()


def test_task1_and_task2_upload_qa_download_and_reports_ux(tmp_path: Path) -> None:
    """Verify Task 1/2 QA breakdown, upload progress, download feedback, and reports filter UX wiring."""
    cfg = load_app_config()
    cfg.app.temp_dir = tmp_path / "t2_tmp"
    cfg.app.allow_public_demo_analysis = False
    svc = ScreeningPipelineService(
        app_config=cfg,
        auto_load_bundle=False,
        db_path=tmp_path / "state" / "t2.sqlite3",
    )
    app = create_app(service=svc)
    client = TestClient(app)

    # Health contract remains honest (diagnostic model disabled)
    health = client.get("/api/v1/health").json()
    assert health["model_loaded"] is False
    assert health["model_version"] is None

    # Served HTML & JS expose Task 1 + Task 2 workflow elements and handlers
    html_text = client.get("/").text
    for dom_id in (
        "preQaLoadingRow",
        "preQaSummaryText",
        "preQaChecksWrap",
        "resQaChecksCard",
        "resQaStatusPill",
        "resQaSummaryText",
        "resQaChecksWrap",
        "uploadProgressWrap",
        "uploadProgressBar",
        "processingActionsRow",
        "cancelUploadBtn",
        "retryAnalysisBtn",
        "replaceAfterErrorBtn",
        "resultsFeedback",
        "reportsToolbar",
        "reportsSearchInput",
        "reportsQaFilter",
        "reportsTypeFilter",
        "reportsCountText",
    ):
        assert f'id="{dom_id}"' in html_text, f"Missing DOM id {dom_id}"

    js_text = client.get("/static/app.js").text
    for token in (
        "renderQaChecksTable",
        "downloadReportWithFeedback",
        "activeUploadXhr",
        "isUploadInFlight",
        "isQaInFlight",
        "renderFilteredReports",
        "reportsRetryBtn",
        "reportsClearFiltersBtn",
        "reportsEmptyStartBtn",
    ):
        assert token in js_text, f"Missing JS symbol {token}"

    # Verify report download endpoints return structured JSON errors for 401 and 404
    for fmt in ("pdf", "html", "json"):
        r401 = client.get(f"/api/v1/reports/nonexistent-id/{fmt}")
        assert r401.status_code == 401
        assert "detail" in r401.json()

    reg = client.post(
        "/api/v1/auth/register",
        json={"full_name": "Task Two User", "email": "task2@example.org", "password": "TaskTwoPassword9!"},
    )
    assert reg.status_code == 200
    for fmt in ("pdf", "html", "json"):
        r404 = client.get(f"/api/v1/reports/nonexistent-id/{fmt}")
        assert r404.status_code == 404
        assert "detail" in r404.json()
    svc.close()
