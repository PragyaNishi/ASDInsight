"""Focused CI-safe tests for Task 17 final validation read-only API & loader."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from asdinsight.config import load_app_config
from asdinsight.models.final_validation_api import (
    TASK17_VALIDATION_ARTIFACT_DIR,
    load_final_validation_report,
)
from asdinsight.web.app import create_app
from asdinsight.web.service import ScreeningPipelineService

_HAS_REAL_TASK17 = (TASK17_VALIDATION_ARTIFACT_DIR / "final_validation_report.json").is_file()


def _write_synthetic_task17_dir(root: Path) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    cands = {}
    for k in (
        "task4_svm_rbf_baseline",
        "svm_reg_ext243_bal",
        "svm_reg_ext243_os_sac",
        "logreg_l2_ext243",
        "rf_reg_ext243",
    ):
        cands[k] = {
            "model_key": k,
            "macro_f1_mean": 0.78,
            "macro_f1_std": 0.01,
            "balanced_acc_mean": 0.77,
            "anonymized_participant_summary": {
                "n_participants": 4,
                "mean": 0.77,
                "sorted_accuracies_anonymized": [0.6, 0.75, 0.85, 0.9],
                # Intentionally inject a raw key to confirm defensive stripping
                "per_participant": {"RAW_SECRET_ID_99": 0.9},
            },
        }
    rep = {
        "schema_version": "task17_final_validation_v1",
        "dataset_name": "MMASD",
        "n_clips": 1693,
        "n_participants": 32,
        "n_classes": 11,
        "n_distinct_partitions": 5,
        "predeclared_seeds": [11, 29, 47, 73, 101],
        "classes": [f"cls_{i}" for i in range(11)],
        "candidates": cands,
        "calibration_comparison": {"rf_temperature_median": 0.65},
        "recommendations": {"best_classification_candidate": "svm_reg_ext243_bal"},
        "limitations": ["Synthetic unit test fixture only."],
    }
    (root / "final_validation_report.json").write_text(json.dumps(rep), encoding="utf-8")
    return root


def test_task17_loader_missing_malformed_and_sanitization(tmp_path: Path) -> None:
    r_miss = load_final_validation_report(tmp_path / "missing")
    assert r_miss.available is False and r_miss.status == "unavailable"

    bad = tmp_path / "bad"
    bad.mkdir()
    (bad / "final_validation_report.json").write_text("{bad-json", encoding="utf-8")
    r_bad = load_final_validation_report(bad)
    assert r_bad.available is False and r_bad.status == "malformed"

    synth = _write_synthetic_task17_dir(tmp_path / "synth")
    r_ok = load_final_validation_report(synth)
    assert r_ok.available is True and r_ok.status == "ready"
    assert r_ok.romp2d_offline_only is True
    assert r_ok.mediapipe_compatible is False
    assert r_ok.non_diagnostic is True
    assert len(r_ok.candidates) == 5
    assert "RAW_SECRET_ID_99" not in r_ok.model_dump_json()


def test_task17_endpoint_auth_and_unavailable_graceful(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    web_app_mod = sys.modules["asdinsight.web.app"]
    cfg = load_app_config()
    cfg.app.temp_dir = tmp_path / "t17_tmp"
    cfg.app.allow_public_demo_analysis = False
    svc = ScreeningPipelineService(
        app_config=cfg,
        auto_load_bundle=False,
        db_path=tmp_path / "state" / "t17.sqlite3",
    )
    app = create_app(service=svc)
    client = TestClient(app)

    # Unauthenticated rejected
    assert client.get("/api/v1/research/final-validation").status_code == 401
    # Health contract preserved
    h = client.get("/api/v1/health").json()
    assert h["model_loaded"] is False and h["model_version"] is None

    assert client.post("/api/v1/auth/demo").status_code == 200
    orig_loader = web_app_mod.load_final_validation_report
    monkeypatch.setattr(
        web_app_mod,
        "load_final_validation_report",
        lambda *_a, **_k: orig_loader(tmp_path / "absent"),
    )
    r_un = client.get("/api/v1/research/final-validation")
    assert r_un.status_code == 200 and r_un.json()["available"] is False

    synth = _write_synthetic_task17_dir(tmp_path / "synth_api")
    monkeypatch.setattr(
        web_app_mod,
        "load_final_validation_report",
        lambda *_a, **_k: orig_loader(synth),
    )
    r_ok = client.get("/api/v1/research/final-validation")
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert body["available"] is True and len(body["candidates"]) == 5
    assert "RAW_SECRET_ID_99" not in r_ok.text
    svc.close()


@pytest.mark.skipif(
    not _HAS_REAL_TASK17,
    reason="Local git-ignored Task 17 artifacts not present (fresh-clone / CI environment).",
)
def test_load_real_task17_artifacts_when_present() -> None:
    res = load_final_validation_report(TASK17_VALIDATION_ARTIFACT_DIR)
    assert res.available is True and res.status == "ready"
    assert res.n_distinct_partitions == 5
    assert res.n_clips == 1693
    assert res.n_participants == 32
    assert len(res.candidates) == 5
    assert res.romp2d_offline_only is True
    assert res.mediapipe_compatible is False
