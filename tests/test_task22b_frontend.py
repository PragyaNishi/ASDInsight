"""Focused regression tests for Task 22B interactive frontend integrations (portable / CI-safe)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from asdinsight.config import load_app_config
from asdinsight.web.app import create_app
from asdinsight.web.service import ScreeningPipelineService

STATIC_DIR = Path(__file__).resolve().parents[1] / "src" / "asdinsight" / "web" / "static"


def test_task22b_dom_and_js_contracts() -> None:
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    js = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")

    # 1. Research Inference Studio DOM & endpoints
    for dom_id in (
        "studioHeroCard",
        "studioModelsGrid",
        "studioRefreshBtn",
        "studioSampleSection",
        "studioClassFilter",
        "studioSampleSelect",
        "studioSampleMetaBox",
        "studioAbstainWrap",
        "studioAbstainSlider",
        "studioRunBtn",
        "studioResultCard",
        "studioAbstainBanner",
        "studioResultMetaGrid",
        "studioScoreBarsWrap",
        "studioProvenanceGrid",
        "raLegacyDetails",
    ):
        assert f'id="{dom_id}"' in html, f"Missing Studio DOM id: {dom_id}"

    for endpoint in (
        "/api/v1/research/models",
        "/api/v1/research/offline/samples",
        "/api/v1/research/offline/predict",
        "/api/v1/research/final-validation",
    ):
        assert endpoint in js, f"Missing API integration: {endpoint}"

    # 2. Model Evaluation interactive controls & calibration section
    for dom_id in (
        "teMetricTabs",
        "teMetricDesc",
        "teCmModeToggle",
        "teFinalValSection",
        "teFvStatusPill",
        "teFvTableWrap",
        "teReliabilitySvg",
        "teCalibrationMetricsGrid",
        "teAbstentionNote",
    ):
        assert f'id="{dom_id}"' in html, f"Missing Model Eval DOM id: {dom_id}"

    # 3. Dataset Explorer 6-source coverage + filters
    assert 'id="dsFilterPills"' in html
    assert "Enhanced-MMASD" in js
    assert "Not used in training" in js
    assert "Used in offline training" in js

    # 4. Calibrated vs uncalibrated semantics, abstention, stale-request guards
    assert "svm_decision_margin_uncalibrated" in js
    assert "temperature_scaled_probability" in js
    assert "SVM decision margin (not %)" in js
    assert "Abstained — Uncertain Prediction" in html
    assert "not confirmed" in js.lower()
    assert "studioRequestSeq" in js
    assert "isStudioPredicting" in js
    assert "sessionGeneration" in js

    # 5. Concise Video Analysis compatibility text & Task 22B styles
    assert "Movement measurements are available. Activity classification requires compatible research skeleton data." in html
    assert ".studio-model-card" in css
    assert ".reliability-svg" in css
    assert ".studio-abstain-banner" in css


def test_task22b_offline_api_auth_csrf_and_domain_guards(tmp_path: Path) -> None:
    cfg = load_app_config()
    cfg.app.temp_dir = tmp_path / "tmp"
    svc = ScreeningPipelineService(
        app_config=cfg,
        auto_load_bundle=False,
        auto_load_research_activity=False,
        db_path=tmp_path / "state" / "t22b.sqlite3",
    )
    client = TestClient(create_app(service=svc))

    # Public health invariant preserved
    health = client.get("/api/v1/health")
    assert health.status_code == 200
    assert health.json()["model_loaded"] is False
    assert health.json()["model_version"] is None

    # Unauthenticated calls fail closed (401)
    assert client.get("/api/v1/research/models").status_code == 401
    assert client.get("/api/v1/research/offline/samples").status_code == 401
    assert client.get("/api/v1/research/final-validation").status_code == 401
    assert (
        client.post(
            "/api/v1/research/offline/predict",
            json={"model_id": "task18_targeted_sac_disc_svm", "sample_token": "smp_missing"},
        ).status_code
        == 401
    )

    # Demo login + CSRF enforcement
    demo = client.post("/api/v1/auth/demo")
    assert demo.status_code == 200
    csrf = client.cookies.get("asdinsight_csrf", "")
    assert csrf

    # Missing CSRF rejected (403)
    no_csrf = client.post(
        "/api/v1/research/offline/predict",
        json={"model_id": "task18_targeted_sac_disc_svm", "sample_token": "smp_missing"},
    )
    assert no_csrf.status_code == 403

    # Incompatible domains & unsupported models rejected (422)
    hdr = {"X-CSRF-Token": csrf}
    bad_domain = client.post(
        "/api/v1/research/offline/predict",
        headers=hdr,
        json={"model_id": "task18_targeted_sac_disc_svm", "source_domain": "video_upload"},
    )
    assert bad_domain.status_code == 422

    bad_mp_model = client.post(
        "/api/v1/research/offline/predict",
        headers=hdr,
        json={"model_id": "mediapipe_live_video_classifier", "sample_token": "smp_missing"},
    )
    assert bad_mp_model.status_code == 422

    bad_common = client.post(
        "/api/v1/research/offline/predict",
        headers=hdr,
        json={"model_id": "task19_common102_representation", "sample_token": "smp_missing"},
    )
    assert bad_common.status_code == 422

    svc.close()
