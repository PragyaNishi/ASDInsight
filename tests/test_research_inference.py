"""End-to-end tests for Task 21 offline research-model registry & inference API.

CI-safe tests use synthetic fixtures in `tmp_path` so fresh clones without optional
git-ignored artifacts pass cleanly. Real local artifact inference tests skip cleanly
if optional local binaries/datasets are absent.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from asdinsight.config import load_app_config
from asdinsight.features.pose_activity_v2_experiment import MMASD_11_CLASSES
from asdinsight.models.research_inference import (
    EXPECTED_STAGE14D_SHA256,
    EXPECTED_V1_SHA256,
    TEMPORAL_DATASET_DIR,
    OfflineResearchPredictionRequest,
    OfflineResearchService,
    ResearchModelError,
    ResearchModelUnavailableError,
)
from asdinsight.web.app import create_app
from asdinsight.web.service import ScreeningPipelineService


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _synth_romp2d_frames(t_len: int = 24) -> list[list[list[float]]]:
    """Deterministic synthetic (T, 15, 2) skeleton fixture (software test only)."""
    frames: list[list[list[float]]] = []
    for i in range(t_len):
        sw = 12.0 * np.sin(2.0 * np.pi * i / t_len)
        frames.append([
            [320.0 + sw, 100.0],  # 0 head
            [280.0 + sw, 150.0],  # 1 L_sh
            [360.0 + sw, 150.0],  # 2 R_sh
            [250.0 + sw, 210.0],  # 3 L_el
            [390.0 + sw, 210.0],  # 4 R_el
            [240.0 + sw, 170.0],  # 5 L_wr
            [400.0 + sw, 170.0],  # 6 R_wr
            [295.0, 270.0],       # 7 L_hip
            [345.0, 270.0],       # 8 R_hip
            [290.0, 360.0],       # 9 L_knee
            [350.0, 360.0],       # 10 R_knee
            [288.0, 440.0],       # 11 L_ankle
            [352.0, 440.0],       # 12 R_ankle
            [288.0, 465.0],       # 13 L_foot
            [352.0, 465.0],       # 14 R_foot
        ])
    return frames


def _build_synthetic_env(tmp_path: Path, *, tamper_sha: bool = False, bad_schema: bool = False) -> OfflineResearchService:
    rng = np.random.default_rng(42)
    X243 = rng.normal(size=(44, 243))
    X255 = rng.normal(size=(44, 255))
    y = np.tile(np.arange(11), 4)

    # Synthetic SVM 255 (uncalibrated)
    svm_dir = tmp_path / "artifacts" / "models" / "research_mmasd_targeted_optimization_v1"
    svm_dir.mkdir(parents=True)
    svm_pipe = Pipeline([("scaler", StandardScaler()), ("clf", SVC(kernel="rbf", probability=False, random_state=42))]).fit(X255, y)
    svm_file = svm_dir / "fullcohort_targeted_sac_disc_svm_romp2d_ONLY.joblib"
    joblib.dump({
        "estimator": svm_pipe,
        "feature_schema": "wrong_schema" if bad_schema else "mmasd_romp2d_summary215_coordrhythm28_sacref12_v1",
        "classes": list(MMASD_11_CLASSES),
        "calibrated": False,
        "non_diagnostic": True,
        "romp2d_offline_only": True,
        "mediapipe_compatible": False,
    }, svm_file)
    svm_sha = "0" * 64 if tamper_sha else _sha256(svm_file)
    (svm_dir / "checksums_sha256.json").write_text(json.dumps({svm_file.name: svm_sha}), encoding="utf-8")

    # Synthetic RF 243 (temperature-scaled)
    rf_dir = tmp_path / "artifacts" / "models" / "research_mmasd_final_validation_v1"
    rf_dir.mkdir(parents=True)
    rf_pipe = Pipeline([("clf", RandomForestClassifier(n_estimators=12, random_state=42))]).fit(X243, y)
    rf_file = rf_dir / "final_fullcohort_rf_reg_ext243_tempscaled_romp2d_ONLY.joblib"
    joblib.dump({
        "estimator": rf_pipe,
        "feature_schema": "mmasd_romp2d_summary215_plus_coordrhythm28_v1",
        "classes": list(MMASD_11_CLASSES),
        "calibrated": True,
        "temperature_T": 0.6387,
        "non_diagnostic": True,
        "romp2d_offline_only": True,
        "mediapipe_compatible": False,
    }, rf_file)
    (rf_dir / "checksums_sha256.json").write_text(json.dumps({rf_file.name: _sha256(rf_file)}), encoding="utf-8")

    # Synthetic opaque dataset
    ds_dir = tmp_path / "artifacts" / "datasets" / "mmasd_romp2d_temporal_v1"
    ds_dir.mkdir(parents=True)
    np.savez_compressed(
        ds_dir / "dataset_classical_summary.npz",
        X_summary=rng.normal(size=(11, 215)).astype(np.float32),
        clip_ids=np.asarray([f"as_9990{i}_D1_000_y" for i in range(11)]),
        activity_labels=np.asarray(list(MMASD_11_CLASSES)),
        raw_lengths=np.full((11,), 60, dtype=np.int32),
        is_oblique_view=np.zeros((11,), dtype=bool),
    )
    np.savez_compressed(
        ds_dir / "dataset_resampled_T64.npz",
        coords_xy=rng.normal(size=(11, 64, 15, 2)).astype(np.float32),
        valid_mask=np.ones((11, 64, 15), dtype=np.float32),
        velocity_xy=rng.normal(size=(11, 64, 15, 2)).astype(np.float32),
        angles_norm=rng.uniform(0.2, 0.8, size=(11, 64, 8)).astype(np.float32),
    )
    return OfflineResearchService(project_root=tmp_path, dataset_dir=ds_dir)


def _make_auth_client(tmp_path: Path) -> tuple[TestClient, dict[str, str]]:
    cfg = load_app_config()
    cfg.app.temp_dir = tmp_path / "tmp_media"
    cfg.app.allow_public_demo_analysis = False
    svc = ScreeningPipelineService(
        app_config=cfg,
        auto_load_bundle=False,
        auto_load_research_activity=False,
        db_path=tmp_path / "state" / "test_app.sqlite3",
    )
    app = create_app(service=svc)
    client = TestClient(app)
    r = client.post("/api/v1/auth/demo")
    assert r.status_code == 200
    csrf = client.cookies.get("asdinsight_csrf", "")
    return client, {"X-CSRF-Token": csrf}


def test_fresh_clone_missing_artifacts_and_health_contract(tmp_path: Path) -> None:
    empty_svc = OfflineResearchService(project_root=tmp_path, dataset_dir=tmp_path / "no_ds")
    reg = empty_svc.list_models()
    assert reg.workflow_a_offline_romp2d_status == "unavailable"
    assert reg.workflow_b_live_mediapipe_classification_status == "unavailable"
    assert all(m.availability in {"artifact_missing", "benchmark_only", "unavailable"} for m in reg.models)

    s_list = empty_svc.list_offline_samples()
    assert s_list.available is False and s_list.status == "dataset_unavailable"

    with pytest.raises(ResearchModelUnavailableError):
        empty_svc.predict(OfflineResearchPredictionRequest(
            model_id="task18_targeted_sac_disc_svm",
            romp2d_coords_15x2=_synth_romp2d_frames(),
        ))

    client, _ = _make_auth_client(tmp_path)
    h = client.get("/api/v1/health")
    assert h.status_code == 200
    assert h.json()["model_loaded"] is False
    assert h.json()["model_version"] is None
    assert h.json()["ephemeral_only"] is True


def test_checksum_tamper_and_schema_mismatch_rejected(tmp_path: Path) -> None:
    bad_sha = _build_synthetic_env(tmp_path / "tamper", tamper_sha=True)
    reg = bad_sha.list_models()
    t18 = next(m for m in reg.models if m.model_id == "task18_targeted_sac_disc_svm")
    assert t18.availability == "integrity_failed"
    with pytest.raises(ResearchModelUnavailableError, match="SHA-256"):
        bad_sha.predict(OfflineResearchPredictionRequest(
            model_id="task18_targeted_sac_disc_svm",
            romp2d_coords_15x2=_synth_romp2d_frames(),
        ))

    bad_sch = _build_synthetic_env(tmp_path / "schema", bad_schema=True)
    with pytest.raises(ResearchModelUnavailableError, match="schema mismatch"):
        bad_sch.predict(OfflineResearchPredictionRequest(
            model_id="task18_targeted_sac_disc_svm",
            romp2d_coords_15x2=_synth_romp2d_frames(),
        ))


def test_calibrated_rf_vs_uncalibrated_svm_and_opaque_samples(tmp_path: Path) -> None:
    svc = _build_synthetic_env(tmp_path)
    s_list = svc.list_offline_samples(per_class=1)
    assert s_list.available is True and s_list.returned_count == 11
    # Zero raw participant/clip IDs or absolute paths leaked!
    raw_json = s_list.model_dump_json()
    assert "9990" not in raw_json
    assert str(tmp_path) not in raw_json
    tok = s_list.samples[0].sample_token
    assert tok.startswith("smp_")

    # Uncalibrated SVM
    p_svm = svc.predict(OfflineResearchPredictionRequest(
        model_id="task18_targeted_sac_disc_svm", sample_token=tok
    ))
    assert p_svm.calibrated is False
    assert p_svm.score_type == "svm_decision_margin_uncalibrated"
    assert p_svm.top_probability is None
    assert p_svm.top_margin_gap is not None
    assert p_svm.abstained is False
    assert len(p_svm.class_scores) == 11

    # Calibrated RF
    p_rf = svc.predict(OfflineResearchPredictionRequest(
        model_id="task17_rf_reg_ext243_tempscaled", sample_token=tok, abstention_threshold=0.99
    ))
    assert p_rf.calibrated is True
    assert p_rf.score_type == "temperature_scaled_probability"
    assert p_rf.temperature_T == 0.6387
    assert np.isclose(sum(s.score for s in p_rf.class_scores), 1.0, atol=1e-3)
    assert p_rf.abstained is True

    # Validated JSON input path
    p_json = svc.predict(OfflineResearchPredictionRequest(
        model_id="task18_targeted_sac_disc_svm",
        source_domain="romp2d_smpl24",
        romp2d_coords_15x2=_synth_romp2d_frames(32),
    ))
    assert p_json.provenance.input_source == "validated_romp2d_json"
    assert p_json.predicted_class in MMASD_11_CLASSES

    # Domain & malformed guards
    with pytest.raises(ResearchModelError, match="Incompatible source_domain"):
        svc.predict(OfflineResearchPredictionRequest(
            model_id="task18_targeted_sac_disc_svm",
            source_domain="mediapipe_pose33",
            romp2d_coords_15x2=_synth_romp2d_frames(),
        ))
    with pytest.raises(ResearchModelError, match="at least 10 frames"):
        svc.predict(OfflineResearchPredictionRequest(
            model_id="task18_targeted_sac_disc_svm",
            romp2d_coords_15x2=_synth_romp2d_frames(4),
        ))
    with pytest.raises(ResearchModelError, match="UNAVAILABLE"):
        svc.predict(OfflineResearchPredictionRequest(
            model_id="mediapipe_live_video_classifier",
            sample_token=tok,
        ))
    with pytest.raises(KeyError):
        svc.predict(OfflineResearchPredictionRequest(
            model_id="does_not_exist", sample_token=tok
        ))


def test_api_auth_csrf_cross_domain_and_routing(tmp_path: Path) -> None:
    cfg = load_app_config()
    cfg.app.temp_dir = tmp_path / "api_tmp_media"
    cfg.app.allow_public_demo_analysis = False
    pipe_svc = ScreeningPipelineService(
        app_config=cfg,
        auto_load_bundle=False,
        auto_load_research_activity=False,
        db_path=tmp_path / "api_state" / "api_test.sqlite3",
    )
    app = create_app(service=pipe_svc)
    anon = TestClient(app)

    assert anon.get("/api/v1/research/models").status_code == 401
    assert anon.get("/api/v1/research/offline/samples").status_code == 401
    assert anon.post("/api/v1/research/offline/predict", json={}).status_code == 401

    client, hdr = _make_auth_client(tmp_path / "auth_sub")
    # Inject synthetic isolated service onto test app state
    client.app.state.offline_research_service = _build_synthetic_env(tmp_path / "svc")  # type: ignore[attr-defined]

    reg = client.get("/api/v1/research/models")
    assert reg.status_code == 200
    assert reg.json()["workflow_a_offline_romp2d_status"] == "ready"
    assert reg.json()["workflow_b_live_mediapipe_classification_status"] == "unavailable"

    samples = client.get("/api/v1/research/offline/samples?per_class=1")
    assert samples.status_code == 200
    tok = samples.json()["samples"][0]["sample_token"]

    # Missing CSRF token rejected
    assert client.post("/api/v1/research/offline/predict", json={"sample_token": tok}).status_code == 403

    ok = client.post(
        "/api/v1/research/offline/predict",
        headers=hdr,
        json={"model_id": "task18_targeted_sac_disc_svm", "sample_token": tok},
    )
    assert ok.status_code == 200
    assert ok.json()["provenance"]["checksum_verified"] is True
    assert ok.json()["provenance"]["non_diagnostic"] is True

    bad_dom = client.post(
        "/api/v1/research/offline/predict",
        headers=hdr,
        json={"model_id": "task18_targeted_sac_disc_svm", "source_domain": "video_upload", "sample_token": tok},
    )
    assert bad_dom.status_code == 422

    # Unknown sample token -> 404
    miss = client.post(
        "/api/v1/research/offline/predict",
        headers=hdr,
        json={"model_id": "task18_targeted_sac_disc_svm", "sample_token": "smp_000000000000"},
    )
    assert miss.status_code == 404


def test_real_local_artifacts_genuine_offline_inference() -> None:
    """Runs ONLY when optional local git-ignored artifacts + dataset exist."""
    svc = OfflineResearchService()
    reg = svc.list_models()
    if reg.workflow_a_offline_romp2d_status != "ready" or not (TEMPORAL_DATASET_DIR / "dataset_resampled_T64.npz").is_file():
        pytest.skip("Optional local offline model artifacts or dataset not present.")

    samples = svc.list_offline_samples(per_class=1)
    assert samples.available is True and len(samples.samples) == 11
    tok = samples.samples[0].sample_token

    res_svm = svc.predict(OfflineResearchPredictionRequest(model_id="task18_targeted_sac_disc_svm", sample_token=tok))
    assert res_svm.calibrated is False
    assert res_svm.predicted_class in MMASD_11_CLASSES
    assert res_svm.provenance.checksum_verified is True

    res_rf = svc.predict(OfflineResearchPredictionRequest(model_id="task17_rf_reg_ext243_tempscaled", sample_token=tok))
    assert res_rf.calibrated is True
    assert res_rf.temperature_T == 0.6387
    assert np.isclose(sum(s.score for s in res_rf.class_scores), 1.0, atol=1e-3)
    assert EXPECTED_V1_SHA256 and EXPECTED_STAGE14D_SHA256
