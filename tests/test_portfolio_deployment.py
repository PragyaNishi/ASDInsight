"""Deployment readiness, portfolio-mode isolation, security header, and Docker/Render tests."""

from __future__ import annotations

from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from asdinsight.config import PROJECT_ROOT, load_app_config
from asdinsight.web.app import create_app


def _make_portfolio_client(tmp_path: Path, *, secure_cookie: bool = False) -> tuple[TestClient, object]:
    cfg = load_app_config()
    updated_app = cfg.app.model_copy(
        update={
            "environment": "prod",
            "portfolio_mode": True,
            "session_cookie_secure": secure_cookie,
            "csrf_enabled": True,
            "allow_public_demo_analysis": False,
            "allowed_hosts": ["testserver", "localhost", "127.0.0.1", ".onrender.com"],
            "temp_dir": tmp_path / "tmp",
            "reports_dir": tmp_path / "reports",
            "database_path": tmp_path / "portfolio_state.sqlite3",
            "demo_user_ttl_hours": 2,
            "max_request_body_kb": 128,
        }
    )
    app = create_app(app_config=cfg.model_copy(update={"app": updated_app}))
    return TestClient(app), app


def _csrf(client: TestClient) -> dict[str, str]:
    tok = client.cookies.get("asdinsight_csrf", "")
    return {"X-CSRF-Token": tok} if tok else {}


def test_portfolio_config_and_health_contract(tmp_path: Path) -> None:
    client, _ = _make_portfolio_client(tmp_path, secure_cookie=True)
    with client:
        r_cfg = client.get("/api/v1/portfolio/config")
        assert r_cfg.status_code == 200
        cfg_data = r_cfg.json()
        assert cfg_data["portfolio_mode"] is True
        assert cfg_data["registration_enabled"] is False
        assert cfg_data["live_video_upload_enabled"] is False
        assert cfg_data["raw_skeleton_upload_enabled"] is False
        assert cfg_data["offline_model_inference_enabled"] is False
        assert cfg_data["synthetic_demo_enabled"] is True

        r_hp = client.get("/api/v1/health")
        assert r_hp.status_code == 200
        hp = r_hp.json()
        assert hp["status"] == "ok"
        assert hp["model_loaded"] is False
        assert hp["model_version"] is None
        assert hp["ephemeral_only"] is True
        assert r_hp.headers.get("X-Content-Type-Options") == "nosniff"
        assert r_hp.headers.get("X-Frame-Options") == "DENY"
        assert r_hp.headers.get("Referrer-Policy") == "same-origin"
        assert "camera=()" in r_hp.headers.get("Permissions-Policy", "")
        assert "default-src 'self'" in r_hp.headers.get("Content-Security-Policy", "")
        assert "max-age=31536000" in r_hp.headers.get("Strict-Transport-Security", "")


def test_portfolio_blocks_personal_auth_uploads_and_restricted_inference(tmp_path: Path) -> None:
    client, _ = _make_portfolio_client(tmp_path)
    with client:
        # Guest session creation ("Get Started") succeeds cleanly without personal info.
        r_demo = client.post("/api/v1/auth/demo")
        assert r_demo.status_code == 200
        assert r_demo.json()["is_demo"] is True
        hdr = _csrf(client)

        # Personal registration & login blocked
        assert client.post("/api/v1/auth/register", json={"full_name": "Test", "email": "t@example.com", "password": "password123"}).status_code == 403
        assert client.post("/api/v1/auth/login", json={"email": "t@example.com", "password": "password123"}).status_code == 403

        # Personal video upload, image/TIFF upload & QA blocked
        assert client.post("/api/v1/analyze/video", headers=hdr, files={"file": ("clip.mp4", b"fake", "video/mp4")}).status_code == 403
        assert client.post("/api/v1/analyze/video", headers=hdr, files={"file": ("scan.tiff", b"II*\x00fake", "image/tiff")}).status_code == 403
        assert client.post("/api/v1/analyze/video/quality-check", headers=hdr, files={"file": ("clip.mp4", b"fake", "video/mp4")}).status_code == 403

        # Arbitrary skeleton upload & client-supplied PDF blocked
        assert client.post("/api/v1/analyze/skeleton", headers=hdr, json={"frames": []}).status_code == 403
        assert client.post("/api/v1/reports/pdf", headers=hdr, json={}).status_code == 403

        # Restricted offline samples / predictions blocked (zero MMASD binaries or samples)
        assert client.get("/api/v1/research/offline/samples").status_code == 403
        assert client.post("/api/v1/research/offline/predict", headers=hdr, json={}).status_code == 403
        assert client.post("/api/v1/research/activity/predict", headers=hdr, json={}).status_code == 403
        assert client.get("/api/v1/research/activity/analyses").status_code == 403


def test_portfolio_guest_synthetic_workflow_reports_and_isolation(tmp_path: Path) -> None:
    cfg = load_app_config()
    updated_app = cfg.app.model_copy(
        update={
            "portfolio_mode": True,
            "csrf_enabled": True,
            "allowed_hosts": ["testserver", "localhost", "127.0.0.1"],
            "temp_dir": tmp_path / "tmp",
            "reports_dir": tmp_path / "reports",
            "database_path": tmp_path / "portfolio_state.sqlite3",
        }
    )
    app = create_app(app_config=cfg.model_copy(update={"app": updated_app}))

    with TestClient(app) as guest_a, TestClient(app) as guest_b:
        assert guest_a.post("/api/v1/auth/demo").status_code == 200
        assert guest_b.post("/api/v1/auth/demo").status_code == 200

        # CSRF enforced on state-changing synthetic demo endpoint
        assert guest_a.post("/api/v1/portfolio/analyze-synthetic").status_code == 403

        r_run = guest_a.post("/api/v1/portfolio/analyze-synthetic", headers=_csrf(guest_a))
        assert r_run.status_code == 200
        res = r_run.json()
        aid = res["analysis_id"]
        assert res["input_type"] == "skeleton_json"
        assert res["model_loaded"] is False
        assert res["privacy"]["ephemeral_processing_only"] is True

        # Guest A can download server-verified PDF, HTML, and JSON reports
        r_pdf = guest_a.get(f"/api/v1/reports/{aid}/pdf")
        assert r_pdf.status_code == 200
        assert r_pdf.content.startswith(b"%PDF")
        assert r_pdf.headers.get("X-Report-Provenance") == "server_verified"

        r_html = guest_a.get(f"/api/v1/reports/{aid}/html")
        assert r_html.status_code == 200
        assert "ASDInsight" in r_html.text

        r_json = guest_a.get(f"/api/v1/reports/{aid}/json")
        assert r_json.status_code == 200
        assert r_json.json()["analysis_id"] == aid

        # Guest B MUST NOT see, download, or delete Guest A's report
        assert guest_b.get(f"/api/v1/reports/{aid}").status_code in (403, 404)
        assert guest_b.get(f"/api/v1/reports/{aid}/pdf").status_code in (403, 404)
        assert guest_b.delete(f"/api/v1/reports/{aid}", headers=_csrf(guest_b)).status_code in (403, 404)


def test_portfolio_research_summaries_honest_and_no_binaries(tmp_path: Path) -> None:
    client, _ = _make_portfolio_client(tmp_path)
    with client:
        assert client.post("/api/v1/auth/demo").status_code == 200

        reg = client.get("/api/v1/research/models").json()
        assert reg["workflow_a_offline_romp2d_status"] == "unavailable"
        assert reg["workflow_b_live_mediapipe_classification_status"] == "unavailable"
        for m in reg["models"]:
            assert m["supports_offline_predict"] is False
            assert m["mediapipe_compatible"] is False
            assert m["checksum_verified"] is False

        te = client.get("/api/v1/research/temporal-evaluation").json()
        assert te["available"] is True
        assert te["non_diagnostic"] is True
        assert te["mediapipe_compatible"] is False
        assert len(te["models"]) == 6
        # Ensure zero participant IDs / zero fabricated participant distributions
        assert all(m["participant_summary"] is None for m in te["models"])

        fv = client.get("/api/v1/research/final-validation").json()
        assert fv["available"] is True
        assert fv["calibration_comparison"]["rf_temperature_scaled"]["ece_10bin_mean"] == 0.0419

        ds = client.get("/api/v1/datasets").json()
        assert len(ds) == 5
        assert all(d["available_on_disk"] is False and d["local_file_count"] == 0 for d in ds)

        leg = client.get("/api/v1/research/activity/evaluation").json()
        assert leg["available"] is False
        assert leg["status"] == "evaluation_missing"


def test_trusted_host_body_limit_and_no_repo_file_exposure(tmp_path: Path) -> None:
    client, _ = _make_portfolio_client(tmp_path)
    with client:
        # Untrusted Host header rejected by TrustedHostMiddleware
        assert client.get("/api/v1/health", headers={"Host": "evil.example.com"}).status_code == 400

        # Repository / secret / artifact paths not served
        for path in ("/.env", "/pyproject.toml", "/src/asdinsight/web/app.py", "/artifacts/models/research_mmasd_activity_romp2d_110/research_model.joblib", "/data/raw/mmasd", "/static/../app.py"):
            assert client.get(path).status_code in (400, 404)

        # Oversized state-changing request rejected before buffering
        assert client.post(
            "/api/v1/auth/demo",
            content=b"x" * (140 * 1024),
            headers={"Content-Type": "application/json"},
        ).status_code == 413


def test_docker_and_render_configuration_invariants() -> None:
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM python:3.11-slim" in dockerfile
    assert "USER asdinsight" in dockerfile
    assert "0.0.0.0" in dockerfile
    assert "${PORT" in dockerfile
    assert "HEALTHCHECK" in dockerfile
    assert "requirements-portfolio.txt" in dockerfile
    assert "COPY artifacts" not in dockerfile
    assert "COPY data" not in dockerfile

    reqs = (PROJECT_ROOT / "requirements-portfolio.txt").read_text(encoding="utf-8")
    assert "pillow==13.0.0" in reqs

    dockerignore = (PROJECT_ROOT / ".dockerignore").read_text(encoding="utf-8")
    for blocked in ("artifacts", "data", "*.joblib", "*.npz", ".env"):
        assert blocked in dockerignore

    render_cfg = yaml.safe_load((PROJECT_ROOT / "render.yaml").read_text(encoding="utf-8"))
    svc = render_cfg["services"][0]
    assert svc["runtime"] == "docker"
    assert svc["branch"] == "deploy/portfolio-demo"
    assert svc["healthCheckPath"] == "/api/v1/health"
    env_map = {e["key"]: e["value"] for e in svc["envVars"]}
    assert env_map["ASDINSIGHT_APP__PORTFOLIO_MODE"] == "true"
    assert env_map["ASDINSIGHT_APP__SESSION_COOKIE_SECURE"] == "true"
    assert env_map["ASDINSIGHT_APP__CSRF_ENABLED"] == "true"
    assert env_map["ASDINSIGHT_APP__ALLOWED_HOSTS"] == "asdinsight-portfolio.onrender.com,localhost,127.0.0.1"


def test_env_csv_allowed_hosts_parsing(monkeypatch) -> None:
    monkeypatch.setenv("ASDINSIGHT_APP__PORTFOLIO_MODE", "true")
    monkeypatch.setenv(
        "ASDINSIGHT_APP__ALLOWED_HOSTS",
        "asdinsight-portfolio.onrender.com,localhost,127.0.0.1",
    )
    cfg = load_app_config()
    assert cfg.app.portfolio_mode is True
    assert cfg.app.allowed_hosts == [
        "asdinsight-portfolio.onrender.com",
        "localhost",
        "127.0.0.1",
    ]


def test_render_production_host_header_health_and_rejection(tmp_path: Path) -> None:
    """Confirm exact Render hostname passes TrustedHostMiddleware while .onrender.com and foreign hosts fail."""
    cfg = load_app_config()
    prod_app = create_app(
        app_config=cfg.model_copy(
            update={
                "app": cfg.app.model_copy(
                    update={
                        "environment": "prod",
                        "portfolio_mode": True,
                        "session_cookie_secure": True,
                        "csrf_enabled": True,
                        "allowed_hosts": [
                            "asdinsight-portfolio.onrender.com",
                            "localhost",
                            "127.0.0.1",
                        ],
                        "temp_dir": tmp_path / "tmp",
                        "reports_dir": tmp_path / "reports",
                        "database_path": tmp_path / "portfolio_state.sqlite3",
                    }
                )
            }
        )
    )
    with TestClient(prod_app) as c:
        # Health check works with no auth/CSRF for exact Render hostname (with/without port) and loopback
        for host in ("asdinsight-portfolio.onrender.com", "asdinsight-portfolio.onrender.com:10000", "127.0.0.1:10000", "localhost:10000"):
            r = c.get("/api/v1/health", headers={"Host": host})
            assert r.status_code == 200, f"Expected 200 for Host={host}, got {r.status_code}"
            assert r.json()["model_loaded"] is False
        # Unauthorized/spoofed hostnames rejected
        for bad_host in ("evil.example.com", "other-app.onrender.com", "10.0.0.5:10000"):
            r = c.get("/api/v1/health", headers={"Host": bad_host})
            assert r.status_code == 400, f"Expected 400 for Host={bad_host}, got {r.status_code}"

    # Documented root cause regression: Starlette does NOT match Django-style leading-dot '.onrender.com'
    legacy_bad_app = create_app(
        app_config=cfg.model_copy(
            update={
                "app": cfg.app.model_copy(
                    update={
                        "portfolio_mode": True,
                        "allowed_hosts": [".onrender.com", "localhost", "127.0.0.1"],
                        "temp_dir": tmp_path / "tmp2",
                        "reports_dir": tmp_path / "reports2",
                        "database_path": tmp_path / "portfolio_state2.sqlite3",
                    }
                )
            }
        )
    )
    with TestClient(legacy_bad_app) as c:
        assert c.get("/api/v1/health", headers={"Host": "asdinsight-portfolio.onrender.com"}).status_code == 400


def test_portfolio_guest_ttl_capacity_report_cap_unique_ids_and_cleanup(tmp_path: Path) -> None:
    from datetime import datetime, timedelta, timezone

    cfg = load_app_config()
    updated_app = cfg.app.model_copy(
        update={
            "portfolio_mode": True,
            "csrf_enabled": True,
            "allowed_hosts": ["testserver", "localhost", "127.0.0.1"],
            "temp_dir": tmp_path / "tmp",
            "reports_dir": tmp_path / "reports",
            "database_path": tmp_path / "portfolio_state.sqlite3",
            "portfolio_guest_session_ttl_hours": 2,
            "demo_user_ttl_hours": 2,
            "max_active_demo_users": 2,
            "max_reports_per_demo_user": 2,
        }
    )
    app = create_app(app_config=cfg.model_copy(update={"app": updated_app}))

    with TestClient(app) as ga, TestClient(app) as gb, TestClient(app) as gc:
        ra = ga.post("/api/v1/auth/demo")
        assert ra.status_code == 200
        set_cookie = " ".join(ra.headers.get_list("set-cookie"))
        assert "max-age=7200" in set_cookie.lower()
        assert "httponly" in set_cookie.lower()
        assert gb.post("/api/v1/auth/demo").status_code == 200

        # 3rd concurrent guest blocked when bounded capacity reached (503)
        r_cap = gc.post("/api/v1/auth/demo")
        assert r_cap.status_code == 503
        assert r_cap.headers.get("Retry-After") == "60"

        # Unique analysis_id per guest run — Guest B MUST NOT overwrite Guest A
        a1 = ga.post("/api/v1/portfolio/analyze-synthetic", headers=_csrf(ga)).json()["analysis_id"]
        b1 = gb.post("/api/v1/portfolio/analyze-synthetic", headers=_csrf(gb)).json()["analysis_id"]
        assert a1 != b1
        assert ga.get(f"/api/v1/reports/{a1}").status_code == 200
        assert gb.get(f"/api/v1/reports/{b1}").status_code == 200
        assert gb.get(f"/api/v1/reports/{a1}").status_code in (403, 404)

        # Per-guest report cap keeps at most 2 newest synthetic reports
        a2 = ga.post("/api/v1/portfolio/analyze-synthetic", headers=_csrf(ga)).json()["analysis_id"]
        a3 = ga.post("/api/v1/portfolio/analyze-synthetic", headers=_csrf(ga)).json()["analysis_id"]
        assert len({a1, a2, a3}) == 3
        a_reports = ga.get("/api/v1/reports").json()
        assert len(a_reports) == 2
        assert {r["analysis_id"] for r in a_reports} == {a2, a3}

        # Force Guest A's session past expiry -> cleanup deletes session, guest user, AND cascaded analyses
        expired_iso = (datetime.now(timezone.utc) - timedelta(hours=3)).isoformat()
        store = app.state.service.store
        with store._lock:
            store._conn.execute(
                "UPDATE sessions SET expires_at_utc = ? WHERE user_id = ?",
                (expired_iso, ra.json()["user_id"]),
            )
            store._conn.commit()
        stats = store.cleanup_expired_sessions_and_demo_users(demo_ttl_hours=2)
        assert stats["expired_sessions_deleted"] >= 1
        assert stats["stale_demo_users_deleted"] >= 1
        assert stats["demo_analyses_deleted"] >= 2
        assert ga.get("/api/v1/auth/me").status_code == 401


def test_streamed_chunked_body_without_content_length_returns_413(tmp_path: Path) -> None:
    import asyncio

    cfg = load_app_config()
    updated_app = cfg.app.model_copy(
        update={
            "portfolio_mode": True,
            "allowed_hosts": ["testserver", "localhost", "127.0.0.1"],
            "temp_dir": tmp_path / "tmp",
            "reports_dir": tmp_path / "reports",
            "database_path": tmp_path / "portfolio_state.sqlite3",
            "max_request_body_kb": 64,
        }
    )
    app = create_app(app_config=cfg.model_copy(update={"app": updated_app}))

    async def _run() -> int:
        chunks = [b"a" * 32768, b"b" * 32768, b"c" * 4096]  # 68 KB, NO Content-Length header
        idx = 0
        status_code = 0

        async def receive():
            nonlocal idx
            if idx < len(chunks):
                body = chunks[idx]
                idx += 1
                return {"type": "http.request", "body": body, "more_body": idx < len(chunks)}
            return {"type": "http.disconnect"}

        async def send(message):
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]

        scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/api/v1/auth/demo",
            "raw_path": b"/api/v1/auth/demo",
            "query_string": b"",
            "headers": [(b"host", b"testserver"), (b"transfer-encoding", b"chunked")],
            "client": ("127.0.0.1", 50000),
            "server": ("testserver", 80),
        }
        await app(scope, receive, send)
        return status_code

    assert asyncio.run(_run()) == 413
