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
    load_research_evaluation_report,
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
    assert "researchDemoView" in html_text
    assert "raAsdStatusPill" in html_text
    assert "raModelStatusPill" in html_text
    assert "raOverfitCallout" in html_text
    assert "raImputationWarningBox" in html_text
    assert "raFeatureInspectorBody" in html_text
    assert "Prediction vs. Ground Truth" in html_text
    assert "Load Null Feature Template" in html_text
    assert "/api/v1/research/activity/status" in js_text
    assert "/api/v1/research/activity/analyses" in js_text
    assert "/api/v1/research/activity/predict" in js_text
    assert "researchActivityResultBox" in js_text

    svc.close()
    svc_off.close()


def test_research_demo_eligibility_endpoint_isolation_and_metrics(tmp_path: Path) -> None:
    """Phase 5 Prompt 2: /analyses eligibility listing, cross-account isolation, exact metrics & 11 probs."""
    from tests.test_web_app import _make_multimodal_frames

    cfg = load_app_config()
    cfg.app.temp_dir = tmp_path / "demo_tmp"
    cfg.app.allow_public_demo_analysis = False
    svc = ScreeningPipelineService(
        app_config=cfg,
        auto_load_bundle=False,
        auto_load_research_activity=True,
        db_path=tmp_path / "state" / "demo.sqlite3",
    )
    app = create_app(service=svc)
    client_a = TestClient(app)
    client_b = TestClient(app)

    # 1. Anonymous rejected
    assert client_a.get("/api/v1/research/activity/analyses").status_code == 401

    # 2. Verify exact real MMASD experiment metrics via authenticated status endpoint
    assert (
        client_a.post(
            "/api/v1/auth/register",
            json={"full_name": "Demo User A", "email": "demo.a@example.org", "password": "DemoPasswordA1!"},
        ).status_code
        == 200
    )
    csrf_a = {"X-CSRF-Token": client_a.cookies.get("asdinsight_csrf", "")}
    st = client_a.get("/api/v1/research/activity/status").json()
    ev = st["provenance"]["evaluation_summary"]
    assert st["provenance"]["dataset_source"] == "MMASD"
    assert "StratifiedGroupKFold".lower() in st["provenance"]["split_strategy"].lower().replace("_", "")
    assert ev["num_valid_records"] == 110
    assert ev["num_participants"] == 31
    assert ev["num_classes"] == 11
    assert math.isclose(ev["oof_macro_f1"], 0.5122, abs_tol=1e-3)
    assert math.isclose(ev["oof_balanced_accuracy"], 0.5182, abs_tol=1e-3)
    assert math.isclose(ev["training_macro_f1_mean"], 0.9956, abs_tol=1e-3)
    assert math.isclose(ev["cv_macro_f1_mean"], 0.4725, abs_tol=1e-3)
    assert math.isclose(ev["cv_macro_f1_std"], 0.0567, abs_tol=1e-3)
    assert math.isclose(ev["overfitting_gap_macro_f1"], 0.4834, abs_tol=1e-3)

    # 3. Create one eligible analysis and one ineligible (pose-free/sparse) analysis for User A
    good_frames = _make_multimodal_frames(num_frames=24, amp=0.22, yaw=26.0, include_face_iris=True)
    r_good = client_a.post(
        "/api/v1/analyze/skeleton",
        json={
            "sample_id": "demo-good-seq",
            "source_format": "canonical",
            "frames": [f.model_dump(mode="json") for f in good_frames],
            "audio_cues": [],
            "normalize_input": False,
        },
        headers=csrf_a,
    )
    assert r_good.status_code == 200
    good_id = r_good.json()["analysis_id"]

    sparse_frame = {
        "frame_index": 0,
        "timestamp_sec": 0.0,
        "subject_detected": False,
        "face_detected": False,
        "pose_detected": False,
        "normalized": True,
    }
    r_bad = client_a.post(
        "/api/v1/analyze/skeleton",
        json={
            "sample_id": "demo-sparse-seq",
            "source_format": "canonical",
            "frames": [sparse_frame],
            "audio_cues": [],
            "normalize_input": False,
        },
        headers=csrf_a,
    )
    assert r_bad.status_code == 200
    bad_id = r_bad.json()["analysis_id"]

    items_a = client_a.get("/api/v1/research/activity/analyses").json()
    by_id = {x["analysis_id"]: x for x in items_a}
    assert set(by_id.keys()) == {good_id, bad_id}
    assert by_id[good_id]["eligible"] is True
    assert by_id[good_id]["has_ground_truth_label"] is False
    assert by_id[good_id]["expected_feature_count"] == 27
    assert len(by_id[good_id]["available_features"]) == 27
    assert by_id[bad_id]["eligible"] is False
    assert by_id[bad_id]["missing_feature_count"] > 0

    # Predicting from ineligible saved analysis returns 422 cleanly
    assert (
        client_a.post(
            "/api/v1/research/activity/predict",
            json={"analysis_id": bad_id},
            headers=csrf_a,
        ).status_code
        == 422
    )

    # Predicting from eligible saved analysis returns all 11 probabilities sorted descending
    pred = client_a.post(
        "/api/v1/research/activity/predict",
        json={"analysis_id": good_id},
        headers=csrf_a,
    )
    assert pred.status_code == 200
    pj = pred.json()
    probs = pj["class_probabilities"]
    assert len(probs) == 11
    assert {p["class_name"] for p in probs} == set(st["classes"])
    assert all(0.0 <= p["probability"] <= 1.0 for p in probs)
    assert probs == sorted(probs, key=lambda p: p["probability"], reverse=True)
    assert math.isclose(sum(p["probability"] for p in probs), 1.0, abs_tol=1e-3)
    assert pj["asd_diagnostic_model_status"] == "unavailable"

    # 4. Cross-account isolation: User B sees 0 analyses and cannot predict on User A's analysis
    assert client_b.post("/api/v1/auth/demo").status_code == 200
    csrf_b = {"X-CSRF-Token": client_b.cookies.get("asdinsight_csrf", "")}
    assert client_b.get("/api/v1/research/activity/analyses").json() == []
    assert (
        client_b.post(
            "/api/v1/research/activity/predict",
            json={"analysis_id": good_id},
            headers=csrf_b,
        ).status_code
        == 403
    )

    # 5. /api/v1/health diagnostic fields untouched
    health = client_a.get("/api/v1/health").json()
    assert health["model_loaded"] is False
    assert health["model_version"] is None

    # 6. Unavailable research model returns 503 on /analyses
    svc_off = ScreeningPipelineService(
        app_config=cfg,
        auto_load_bundle=False,
        auto_load_research_activity=False,
        db_path=tmp_path / "state" / "demo_off.sqlite3",
    )
    c_off = TestClient(create_app(service=svc_off))
    assert c_off.post("/api/v1/auth/demo").status_code == 200
    assert c_off.get("/api/v1/research/activity/analyses").status_code == 503

    svc.close()
    svc_off.close()


def test_research_evaluation_loader_metrics_cm_and_missing_cases(tmp_path: Path) -> None:
    """Phase 5 Prompt 3: genuine evaluation metrics, exact CM->per-class derivation, honest missing states."""
    ev = load_research_evaluation_report(expected_feature_schema_version="1.0.0")
    assert ev.available is True
    assert ev.status == "evaluation_ready"
    assert ev.non_diagnostic is True
    assert ev.experimental is True
    assert ev.asd_diagnostic_model_status == "unavailable"
    assert ev.dataset_source == "MMASD"
    assert ev.modality == "romp_2d"
    assert ev.num_clips == 110
    assert ev.num_participants == 31
    assert ev.num_classes == 11
    assert ev.grouping_variable == "subject_id"
    assert ev.selected_model == "random_forest"
    assert len(ev.models) == 3
    assert len(ev.unavailable_artifacts) >= 4

    # Never leak server paths or joblib filenames
    ev_json = ev.model_dump_json()
    assert "research_model.joblib" not in ev_json
    assert "C:\\" not in ev_json and "c:\\" not in ev_json

    # Cross-verify mathematically derived per-class metrics against saved OOF macro averages for ALL 3 models
    for m in ev.models:
        assert m.confusion_matrix.available is True
        assert m.confusion_matrix.total_samples == 110
        assert len(m.confusion_matrix.labels) == 11
        assert len(m.confusion_matrix.matrix) == 11
        assert all(len(r) == 11 for r in m.confusion_matrix.matrix)
        assert len(m.per_class_metrics) == 11
        assert m.per_class_metrics_source.startswith("Derived mathematically")
        assert sum(pc.support for pc in m.per_class_metrics) == 110

        derived_macro_p = sum(pc.precision for pc in m.per_class_metrics) / 11.0
        derived_macro_r = sum(pc.recall for pc in m.per_class_metrics) / 11.0
        derived_macro_f1 = sum(pc.f1_score for pc in m.per_class_metrics) / 11.0
        assert math.isclose(derived_macro_p, m.oof_macro_precision or 0.0, abs_tol=1e-5)
        assert math.isclose(derived_macro_r, m.oof_macro_recall or 0.0, abs_tol=1e-5)
        assert math.isclose(derived_macro_f1, m.oof_macro_f1 or 0.0, abs_tol=1e-5)
        assert math.isclose(derived_macro_r, m.oof_balanced_accuracy or 0.0, abs_tol=1e-5)

        if m.is_selected:
            assert m.model_name == "random_forest"
            assert math.isclose(m.oof_macro_f1 or 0.0, 0.5122, abs_tol=1e-3)
            assert math.isclose(m.oof_balanced_accuracy or 0.0, 0.5182, abs_tol=1e-3)
            assert math.isclose(m.training_macro_f1_mean or 0.0, 0.9956, abs_tol=1e-3)
            assert math.isclose(m.cv_macro_f1_mean or 0.0, 0.4725, abs_tol=1e-3)
            assert math.isclose(m.cv_macro_f1_std or 0.0, 0.0567, abs_tol=1e-3)
            assert math.isclose(m.overfitting_gap_macro_f1 or 0.0, 0.4834, abs_tol=1e-3)

    # Unapproved custom directory rejected
    copied = _copy_approved_artifact(tmp_path / "eval_unapproved")
    bad_dir_res = load_research_evaluation_report(copied, _allow_custom_dir_for_testing=False)
    assert bad_dir_res.available is False and bad_dir_res.status == "invalid_metadata"

    # Missing evaluation_results.json handled cleanly
    missing_dir = _copy_approved_artifact(tmp_path / "eval_missing")
    (missing_dir / "evaluation_results.json").unlink()
    miss_res = load_research_evaluation_report(missing_dir, _allow_custom_dir_for_testing=True)
    assert miss_res.available is False and miss_res.status == "evaluation_missing"

    # Schema mismatch handled cleanly
    schema_res = load_research_evaluation_report(
        copied, expected_feature_schema_version="9.9.9", _allow_custom_dir_for_testing=True
    )
    assert schema_res.available is False and schema_res.status == "incompatible_schema"

    # Missing/malformed confusion matrix never fabricates data
    no_cm_dir = _copy_approved_artifact(tmp_path / "eval_no_cm")
    ev_path = no_cm_dir / "evaluation_results.json"
    raw = json.loads(ev_path.read_text(encoding="utf-8"))
    raw["model_results"]["random_forest"].pop("confusion_matrix", None)
    raw["model_results"]["logistic_regression"]["confusion_matrix"] = [[1, 2], [3]]  # malformed shape
    ev_path.write_text(json.dumps(raw), encoding="utf-8")
    no_cm_res = load_research_evaluation_report(no_cm_dir, _allow_custom_dir_for_testing=True)
    assert no_cm_res.available is True
    rf_m = next(m for m in no_cm_res.models if m.model_name == "random_forest")
    lr_m = next(m for m in no_cm_res.models if m.model_name == "logistic_regression")
    assert rf_m.confusion_matrix.available is False and rf_m.per_class_metrics == []
    assert lr_m.confusion_matrix.available is False and lr_m.per_class_metrics == []


def test_research_evaluation_api_auth_separation_and_frontend_contract(tmp_path: Path) -> None:
    cfg = load_app_config()
    cfg.app.temp_dir = tmp_path / "eval_api_tmp"
    svc = ScreeningPipelineService(
        app_config=cfg,
        auto_load_bundle=False,
        auto_load_research_activity=True,
        db_path=tmp_path / "state" / "eval_api.sqlite3",
    )
    client = TestClient(create_app(service=svc))

    # Anonymous rejected with 401
    assert client.get("/api/v1/research/activity/evaluation").status_code == 401

    # /api/v1/health diagnostic fields unchanged
    health = client.get("/api/v1/health").json()
    assert health["model_loaded"] is False
    assert health["model_version"] is None

    # Authenticated succeeds with honest non-diagnostic evaluation payload
    assert client.post("/api/v1/auth/demo").status_code == 200
    resp = client.get("/api/v1/research/activity/evaluation")
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["available"] is True
    assert payload["asd_diagnostic_model_status"] == "unavailable"
    assert payload["non_diagnostic"] is True
    assert payload["selected_model"] == "random_forest"
    assert "research_model.joblib" not in resp.text

    # Frontend rendering contracts
    static_dir = Path(__file__).resolve().parents[1] / "src" / "asdinsight" / "web" / "static"
    html_text = (static_dir / "index.html").read_text(encoding="utf-8")
    js_text = (static_dir / "app.js").read_text(encoding="utf-8")
    assert "researchEvalView" in html_text
    assert "reMetricCardsGrid" in html_text
    assert "reComparisonChart" in html_text
    assert "reCmWrap" in html_text
    assert "rePerClassWrap" in html_text
    assert "reUnavailableList" in html_text
    assert "/api/v1/research/activity/evaluation" in js_text
    assert "loadResearchEvaluationPage" in js_text
    assert "researchEvalData = null" in js_text
    svc.close()


def test_romp2d_vs_mediapipe_compatibility_guard_and_uncalibrated_labels() -> None:
    """Ensure frontend explicitly blocks live MediaPipe video_upload predictions on ROMP 2D v1 and labels probabilities uncalibrated."""
    static_dir = Path(__file__).resolve().parents[1] / "src" / "asdinsight" / "web" / "static"
    html = (static_dir / "index.html").read_text(encoding="utf-8")
    js = (static_dir / "app.js").read_text(encoding="utf-8")

    # Explicit ROMP 2D vs MediaPipe compatibility boundary in HTML & JS
    assert "raCompatNoticeBox" in html
    assert "raSelectedCompatWarning" in html
    assert "shoulder_width" in html
    assert "15 FPS" in html
    assert "isAnalysisDomainCompatible" in js
    assert 'item.input_type !== "video_upload"' in js
    assert "Incompatible Domain (MediaPipe ≠ ROMP 2D)" in js
    assert "Research model unavailable" in js
    assert "non-diagnostic" in html.lower()

    # Uncalibrated probabilities must never be labeled as calibrated confidence
    assert "Uncalibrated Probability (Not Confidence)" in js
    assert "NOT</strong> calibrated confidence scores" in html
    assert "All 11 Activity Class Probabilities (Uncalibrated)" in html


def test_backend_enforces_romp2d_vs_mediapipe_domain_compatibility_and_isolation(
    tmp_path: Path,
) -> None:
    """Backend must block MediaPipe video_upload & ambiguous provenance even when bypassing the UI."""
    from asdinsight.models.research_activity import validate_research_activity_domain_compatibility
    from tests.test_web_app import (
        _SyntheticLandmarkBackend,
        _make_multimodal_frames,
        _write_synthetic_video,
    )

    # 1. Missing, empty, video_upload, or unknown provenance fails closed
    for bad_prov in (None, "", "   ", "video_upload", "VIDEO_UPLOAD", "mediapipe_live", "unknown"):
        ok, reason = validate_research_activity_domain_compatibility(bad_prov)
        assert ok is False
        assert reason and len(reason) > 20
    assert validate_research_activity_domain_compatibility("skeleton_json") == (True, None)

    # 2. Direct predict_research_activity() defense-in-depth enforcement
    bundle = load_research_activity_bundle()
    sample = _sample_feature_payload(bundle.feature_names)
    with pytest.raises(ActivityInputValidationError, match="Incompatible domain"):
        predict_research_activity(
            bundle,
            sample,
            source_input_type="video_upload",
            require_verified_source_provenance=True,
        )
    with pytest.raises(ActivityInputValidationError, match="unverified provenance"):
        predict_research_activity(
            bundle,
            sample,
            source_input_type=None,
            require_verified_source_provenance=True,
        )
    # Direct feature dict without stored provenance emits honesty warnings
    direct_pred = predict_research_activity(bundle, sample)
    assert any("no server-verified ROMP 2D" in w for w in direct_pred.warnings)
    assert any("non-zero face/iris" in w for w in direct_pred.warnings)

    # 3. End-to-end API enforcement via real video_upload vs skeleton_json
    cfg = load_app_config()
    cfg.app.temp_dir = tmp_path / "compat_tmp"
    cfg.app.allow_public_demo_analysis = False
    svc = ScreeningPipelineService(
        app_config=cfg,
        auto_load_bundle=False,
        auto_load_research_activity=True,
        backend_factory=lambda: _SyntheticLandmarkBackend(face_present=True),
        db_path=tmp_path / "state" / "compat.sqlite3",
    )
    app = create_app(service=svc)
    client_a = TestClient(app)
    client_b = TestClient(app)

    assert (
        client_a.post(
            "/api/v1/auth/register",
            json={"full_name": "Compat User A", "email": "compat.a@example.org", "password": "CompatPasswordA1!"},
        ).status_code
        == 200
    )
    csrf_a = {"X-CSRF-Token": client_a.cookies.get("asdinsight_csrf", "")}
    assert (
        client_b.post(
            "/api/v1/auth/register",
            json={"full_name": "Compat User B", "email": "compat.b@example.org", "password": "CompatPasswordB1!"},
        ).status_code
        == 200
    )
    csrf_b = {"X-CSRF-Token": client_b.cookies.get("asdinsight_csrf", "")}

    # Upload a synthetic video (saved server-side with input_type="video_upload")
    vid_path = _write_synthetic_video(tmp_path / "clip.mp4", num_frames=24, fps=15.0, dark=False)
    with vid_path.open("rb") as fh:
        r_vid = client_a.post(
            "/api/v1/analyze/video",
            files={"file": ("clip.mp4", fh, "video/mp4")},
            headers=csrf_a,
        )
    assert r_vid.status_code == 200
    vid_id = r_vid.json()["analysis_id"]
    assert r_vid.json()["input_type"] == "video_upload"

    # Also save a compatible skeleton_json analysis
    skel_frames = _make_multimodal_frames(num_frames=24, amp=0.22, yaw=26.0, include_face_iris=False)
    r_skel = client_a.post(
        "/api/v1/analyze/skeleton",
        json={
            "sample_id": "compat-skel-ok",
            "source_format": "canonical",
            "frames": [f.model_dump(mode="json") for f in skel_frames],
            "audio_cues": [],
            "normalize_input": False,
        },
        headers=csrf_a,
    )
    assert r_skel.status_code == 200
    skel_id = r_skel.json()["analysis_id"]

    # /analyses marks video_upload ineligible & domain_compatible=False, skeleton_json eligible & compatible
    listed = {x["analysis_id"]: x for x in client_a.get("/api/v1/research/activity/analyses").json()}
    assert listed[vid_id]["eligible"] is False
    assert listed[vid_id]["domain_compatible"] is False
    assert listed[vid_id]["will_use_median_imputation"] is False
    assert "ROMP 2D" in listed[vid_id]["eligibility_reason"]
    assert "MediaPipe" in listed[vid_id]["eligibility_reason"]
    assert listed[skel_id]["eligible"] is True
    assert listed[skel_id]["domain_compatible"] is True
    assert listed[skel_id]["domain_compatibility_reason"] is None

    # Direct API POST bypassing UI must be rejected with HTTP 422
    r_block = client_a.post(
        "/api/v1/research/activity/predict",
        json={"analysis_id": vid_id},
        headers=csrf_a,
    )
    assert r_block.status_code == 422
    assert "ROMP 2D" in r_block.json()["detail"]
    assert "MediaPipe" in r_block.json()["detail"]

    # Cross-user isolation: User B gets 403 (not 422) for User A's incompatible video_upload ID
    r_cross = client_b.post(
        "/api/v1/research/activity/predict",
        json={"analysis_id": vid_id},
        headers=csrf_b,
    )
    assert r_cross.status_code == 403

    # Compatible skeleton_json workflow still succeeds
    r_ok = client_a.post(
        "/api/v1/research/activity/predict",
        json={"analysis_id": skel_id},
        headers=csrf_a,
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["non_diagnostic"] is True
    svc.close()


