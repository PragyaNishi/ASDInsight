"""Tests for the isolated, non-diagnostic MMASD research activity-recognition workflow."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from asdinsight.config import load_app_config
from asdinsight.models.research_activity import (
    APPROVED_RESEARCH_ACTIVITY_ARTIFACT_DIR,
    ActivityArtifactMetadataError,
    ActivityInputValidationError,
    load_research_activity_bundle,
    predict_research_activity,
    try_load_research_activity_bundle,
)
from asdinsight.models.trainer import ArtifactCompatibilityError, ArtifactIntegrityError
from asdinsight.web.app import create_app
from asdinsight.web.service import ScreeningPipelineService


def _copy_approved_artifact(dst: Path) -> Path:
    shutil.copytree(APPROVED_RESEARCH_ACTIVITY_ARTIFACT_DIR, dst)
    return dst


def _sample_feature_payload(feature_names: list[str] | tuple[str, ...]) -> dict[str, float | None]:
    """Deterministic numeric test fixture matching the MMASD 27-feature schema (NOT a clinical sample)."""
    payload: dict[str, float | None] = {}
    for name in feature_names:
        if "ratio" in name:
            payload[name] = 0.5
        elif "freq" in name:
            payload[name] = 1.5
        elif "period" in name:
            payload[name] = 0.65
        elif "count" in name or "cues_evaluated" in name or "frames_in_cue_window" in name:
            payload[name] = 0.0
        elif "available" in name:
            payload[name] = 0.0
        elif "corr" in name:
            payload[name] = 0.25
        else:
            payload[name] = 0.15
    return payload


def test_load_approved_artifact_and_verify_governance_metadata() -> None:
    bundle, status = try_load_research_activity_bundle(expected_feature_schema_version="1.0.0")
    assert bundle is not None
    assert status.available is True
    assert status.status == "experimental_ready"
    assert status.asd_diagnostic_model_status == "unavailable"
    assert len(bundle.classes) == 11
    assert len(bundle.feature_names) == 27
    assert bundle.provenance.task_name == "mmasd_activity"
    assert bundle.provenance.dataset_source == "MMASD"
    assert bundle.provenance.non_diagnostic is True
    assert bundle.provenance.experimental is True

    ev = bundle.provenance.evaluation_summary
    assert ev is not None
    assert ev.oof_macro_f1 is not None and math.isclose(ev.oof_macro_f1, 0.5122, abs_tol=1e-3)
    assert ev.training_macro_f1_mean is not None and math.isclose(ev.training_macro_f1_mean, 0.9956, abs_tol=1e-3)
    assert ev.overfitting_gap_macro_f1 is not None and ev.overfitting_gap_macro_f1 > 0.4

    # Never leak absolute filesystem paths in serialized status
    status_json = status.model_dump_json()
    assert str(APPROVED_RESEARCH_ACTIVITY_ARTIFACT_DIR) not in status_json
    assert "research_model.joblib" not in status_json
    assert "C:\\" not in status_json and "c:\\" not in status_json


def test_refuses_unapproved_arbitrary_artifact_path(tmp_path: Path) -> None:
    copied = _copy_approved_artifact(tmp_path / "arbitrary_dir")
    with pytest.raises(ActivityArtifactMetadataError, match="unapproved"):
        load_research_activity_bundle(copied, _allow_custom_dir_for_testing=False)


def test_rejects_missing_artifact(tmp_path: Path) -> None:
    missing_dir = tmp_path / "does_not_exist"
    bundle, status = try_load_research_activity_bundle(
        missing_dir, _allow_custom_dir_for_testing=True
    )
    assert bundle is None
    assert status.available is False
    assert status.status == "artifact_missing"
    assert status.asd_diagnostic_model_status == "unavailable"


def test_rejects_invalid_sha256(tmp_path: Path) -> None:
    bad_dir = _copy_approved_artifact(tmp_path / "bad_sha")
    manifest_path = bad_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["sha256"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ArtifactIntegrityError):
        load_research_activity_bundle(bad_dir, _allow_custom_dir_for_testing=True)

    bundle, status = try_load_research_activity_bundle(
        bad_dir, _allow_custom_dir_for_testing=True
    )
    assert bundle is None
    assert status.status == "integrity_failed"


def test_rejects_wrong_task_name(tmp_path: Path) -> None:
    bad_dir = _copy_approved_artifact(tmp_path / "bad_task")
    manifest_path = bad_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["task_name"] = "asd_vs_td_screening"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ActivityArtifactMetadataError, match="Unsupported research task"):
        load_research_activity_bundle(bad_dir, _allow_custom_dir_for_testing=True)

    bundle, status = try_load_research_activity_bundle(
        bad_dir, _allow_custom_dir_for_testing=True
    )
    assert bundle is None
    assert status.status == "invalid_metadata"


def test_rejects_non_diagnostic_false(tmp_path: Path) -> None:
    bad_dir = _copy_approved_artifact(tmp_path / "bad_nondiag")
    manifest_path = bad_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["non_diagnostic"] = False
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ActivityArtifactMetadataError, match="non_diagnostic=true"):
        load_research_activity_bundle(bad_dir, _allow_custom_dir_for_testing=True)

    bundle, status = try_load_research_activity_bundle(
        bad_dir, _allow_custom_dir_for_testing=True
    )
    assert bundle is None
    assert status.status == "invalid_metadata"


def test_rejects_feature_schema_mismatch(tmp_path: Path) -> None:
    valid_dir = _copy_approved_artifact(tmp_path / "schema_mismatch")
    with pytest.raises(ArtifactCompatibilityError):
        load_research_activity_bundle(
            valid_dir,
            expected_feature_schema_version="2.0.0",
            _allow_custom_dir_for_testing=True,
        )

    bundle, status = try_load_research_activity_bundle(
        valid_dir,
        expected_feature_schema_version="2.0.0",
        _allow_custom_dir_for_testing=True,
    )
    assert bundle is None
    assert status.status == "incompatible_schema"


def test_valid_and_partial_prediction_and_invalid_inputs() -> None:
    bundle = load_research_activity_bundle()
    full = _sample_feature_payload(bundle.feature_names)
    # Include an exploratory key to ensure it is excluded with an explicit warning.
    full["facial_affect__mean_smile_proxy"] = 0.8

    pred = predict_research_activity(bundle, full)
    assert pred.non_diagnostic is True
    assert pred.experimental is True
    assert pred.asd_diagnostic_model_status == "unavailable"
    assert pred.predicted_class in bundle.classes
    assert len(pred.class_probabilities) == 11
    prob_sum = sum(p.probability for p in pred.class_probabilities)
    assert math.isclose(prob_sum, 1.0, abs_tol=1e-3)
    assert pred.input_quality.finite_feature_count == 27
    assert pred.input_quality.imputed_feature_count == 0
    assert pred.input_quality.quality_status == "sufficient"
    assert any("facial_affect" in w for w in pred.warnings)
    assert any("0.5122" in w and "0.9956" in w for w in pred.warnings)

    # Partial payload (>= 50% finite + >= 2 kinematic) reports exact imputation count.
    partial = {k: v for i, (k, v) in enumerate(full.items()) if i < 20 and not k.startswith("facial_affect")}
    pred_partial = predict_research_activity(bundle, partial)
    assert pred_partial.input_quality.imputed_feature_count == 7
    assert pred_partial.input_quality.quality_status == "partial_imputed"
    assert any("imputed" in w.lower() for w in pred_partial.warnings)

    # Invalid/incomplete inputs rejected cleanly
    with pytest.raises(ActivityInputValidationError, match="empty"):
        predict_research_activity(bundle, {})
    with pytest.raises(ActivityInputValidationError, match="No valid finite"):
        predict_research_activity(bundle, {k: None for k in bundle.feature_names})
    with pytest.raises(ActivityInputValidationError, match="Insufficient feature coverage"):
        predict_research_activity(
            bundle,
            {bundle.feature_names[0]: 0.1, bundle.feature_names[1]: 0.2, bundle.feature_names[2]: 0.3},
        )
    with pytest.raises(ActivityInputValidationError, match="Non-finite"):
        bad = dict(full)
        bad[bundle.feature_names[2]] = float("inf")
        predict_research_activity(bundle, bad)


def test_api_auth_separation_cross_user_and_frontend_contract(tmp_path: Path) -> None:
    cfg = load_app_config()
    cfg.app.temp_dir = tmp_path / "ra_tmp"
    cfg.app.allow_public_demo_analysis = False
    svc = ScreeningPipelineService(
        app_config=cfg,
        auto_load_bundle=False,
        auto_load_research_activity=True,
        db_path=tmp_path / "state" / "ra.sqlite3",
    )
    app = create_app(service=svc)
    client = TestClient(app)

    # 1. Anonymous requests fail closed (401 before 422 on predict)
    assert client.get("/api/v1/research/activity/status").status_code == 401
    assert client.post("/api/v1/research/activity/predict", json={}).status_code == 401

    # 2. ASD diagnostic health remains model_loaded=false even while research artifact is ready
    health = client.get("/api/v1/health").json()
    assert health["model_loaded"] is False
    assert health["model_version"] is None

    # 3. Register user A and verify separation on dashboard + status endpoint
    reg_a = client.post(
        "/api/v1/auth/register",
        json={"full_name": "Researcher A", "email": "ra.a@example.org", "password": "StrongPasswordA1!"},
    )
    assert reg_a.status_code == 200
    csrf_a = {"X-CSRF-Token": client.cookies.get("asdinsight_csrf", "")}

    dash = client.get("/api/v1/dashboard").json()
    assert dash["model_loaded"] is False
    assert dash["model_version"] is None

    st = client.get("/api/v1/research/activity/status")
    assert st.status_code == 200
    st_json = st.json()
    assert st_json["available"] is True
    assert st_json["status"] == "experimental_ready"
    assert st_json["asd_diagnostic_model_status"] == "unavailable"
    assert "research_model.joblib" not in st.text

    # 4. CSRF enforced on predict POST
    payload = _sample_feature_payload(st_json["expected_feature_names"])
    assert client.post("/api/v1/research/activity/predict", json={"features": payload}).status_code == 403

    # 5. Valid authenticated prediction returns non-diagnostic response without filesystem paths
    pred = client.post(
        "/api/v1/research/activity/predict",
        json={"features": payload},
        headers=csrf_a,
    )
    assert pred.status_code == 200
    pred_json = pred.json()
    assert pred_json["task"] == "mmasd_experimental_motor_activity_recognition"
    assert pred_json["non_diagnostic"] is True
    assert pred_json["experimental"] is True
    assert pred_json["asd_diagnostic_model_status"] == "unavailable"
    assert pred_json["predicted_class"] in st_json["classes"]
    assert "C:\\" not in pred.text and "c:\\" not in pred.text

    # 6. Invalid input -> 422
    assert (
        client.post(
            "/api/v1/research/activity/predict",
            json={"features": {}},
            headers=csrf_a,
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/api/v1/research/activity/predict",
            json={},
            headers=csrf_a,
        ).status_code
        == 422
    )

    # 7. Save a skeleton analysis for user A, then confirm user B (demo) gets 403 referencing it
    from tests.test_web_app import _make_multimodal_frames

    frames = _make_multimodal_frames(num_frames=24, amp=0.22, yaw=26.0, include_face_iris=True)
    sk_res = client.post(
        "/api/v1/analyze/skeleton",
        json={
            "sample_id": "ra-owner-seq",
            "source_format": "canonical",
            "frames": [f.model_dump(mode="json") for f in frames],
            "audio_cues": [],
            "normalize_input": False,
        },
        headers=csrf_a,
    )
    assert sk_res.status_code == 200
    aid = sk_res.json()["analysis_id"]

    # User A can run activity prediction from their own saved report
    pred_from_rep = client.post(
        "/api/v1/research/activity/predict",
        json={"analysis_id": aid},
        headers=csrf_a,
    )
    assert pred_from_rep.status_code == 200

    # User B (separate client) gets 403 on User A's analysis_id
    client_b = TestClient(app)
    assert client_b.post("/api/v1/auth/demo").status_code == 200
    csrf_b = {"X-CSRF-Token": client_b.cookies.get("asdinsight_csrf", "")}
    assert (
        client_b.post(
            "/api/v1/research/activity/predict",
            json={"analysis_id": aid},
            headers=csrf_b,
        ).status_code
        == 403
    )

    # 8. Unavailable model service returns 503 honestly
    svc_off = ScreeningPipelineService(
        app_config=cfg,
        auto_load_bundle=False,
        auto_load_research_activity=False,
        db_path=tmp_path / "state" / "ra_off.sqlite3",
    )
    client_off = TestClient(create_app(service=svc_off))
    assert client_off.post("/api/v1/auth/demo").status_code == 200
    csrf_off = {"X-CSRF-Token": client_off.cookies.get("asdinsight_csrf", "")}
    st_off = client_off.get("/api/v1/research/activity/status").json()
    assert st_off["available"] is False
    assert (
        client_off.post(
            "/api/v1/research/activity/predict",
            json={"features": payload},
            headers=csrf_off,
        ).status_code
        == 503
    )

    # 9. Frontend static integration contract
    static_dir = Path(__file__).resolve().parents[1] / "src" / "asdinsight" / "web" / "static"
    html_text = (static_dir / "index.html").read_text(encoding="utf-8")
    js_text = (static_dir / "app.js").read_text(encoding="utf-8")
    assert "raAsdStatusPill" in html_text
    assert "raModelStatusPill" in html_text
    assert "Load Null Feature Template" in html_text
    assert "/api/v1/research/activity/status" in js_text
    assert "/api/v1/research/activity/predict" in js_text
    assert "researchActivityResultBox" in js_text

    svc.close()
    svc_off.close()
