"""Focused tests for Task 8 offline Task 4 Temporal Model Evaluation dashboard & API.

Ordinary unit tests use deterministic synthetic fixtures matching the Task 4 artifact schema so
they pass cleanly on fresh clones / CI without git-ignored local research artifacts. The real
local-artifact integration check runs whenever Task 4 outputs exist on disk.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from asdinsight.config import load_app_config
from asdinsight.models.temporal_evaluation import (
    EXPECTED_MODEL_ORDER,
    TASK4_EVAL_ARTIFACT_DIR,
    load_temporal_evaluation_dashboard,
)
from asdinsight.web.app import create_app
from asdinsight.web.service import ScreeningPipelineService

_SYNTH_CLASSES = [
    "arm_swing_as",
    "body_swing_bs",
    "chest_expansion_ce",
    "drumming_dr",
    "frog_pose_fg",
    "maracas_forward_shaking_mfs",
    "maracas_shaking_ms",
    "sing_and_clap_sac",
    "squat_sq",
    "tree_pose_tr",
    "twist_pose_tw",
]
_HAS_REAL_TASK4 = (TASK4_EVAL_ARTIFACT_DIR / "task4_comparison_summary.json").is_file()


def _write_synthetic_task4_artifact_dir(root: Path) -> tuple[Path, list[str]]:
    """Create a deterministic schema-faithful synthetic Task 4 artifact dir (no real data)."""
    root.mkdir(parents=True, exist_ok=True)
    index_to_class = {str(i): c for i, c in enumerate(_SYNTH_CLASSES)}
    class_to_index = {c: i for i, c in enumerate(_SYNTH_CLASSES)}
    (root / "class_mapping.json").write_text(
        json.dumps({"index_to_class": index_to_class, "class_to_index": class_to_index}),
        encoding="utf-8",
    )

    synth_subjects = [f"SYNTH_SUBJ_{i:02d}" for i in range(1, 13)]
    base_metrics = [
        ("logistic_regression", "classical_sklearn", 0.71, 0.72, 0.72, 0.71, 0.88, 0.17, 0.02, 0.70, 0.45, 3, 6),
        ("svm_rbf", "classical_sklearn", 0.78, 0.77, 0.79, 0.78, 0.96, 0.18, 0.01, 0.77, 0.52, 2, 4),
        ("random_forest", "classical_sklearn", 0.76, 0.75, 0.78, 0.80, 0.99, 0.23, 0.02, 0.79, 0.50, 4, 2),
        ("hist_gradient_boosting", "classical_sklearn", 0.74, 0.73, 0.76, 0.77, 1.00, 0.26, 0.005, 0.76, 0.48, 3, 3),
        ("gru_sequence", "numpy_neural_sequence_exact_backprop", 0.70, 0.71, 0.72, 0.72, 0.95, 0.25, 0.03, 0.71, 0.42, 4, 5),
        ("temporal_cnn", "numpy_neural_sequence_exact_backprop", 0.73, 0.74, 0.74, 0.75, 0.94, 0.21, 0.025, 0.74, 0.49, 3, 4),
    ]
    comparison_table = []
    for (name, fam, mf1, bacc, wf1, acc, trf1, gap, fstd, pmean, sac_f1, sac_dr, dr_sac) in base_metrics:
        comparison_table.append(
            {
                "model_name": name,
                "model_family": fam,
                "macro_f1": mf1,
                "balanced_accuracy": bacc,
                "weighted_f1": wf1,
                "accuracy": acc,
                "train_macro_f1_mean": trf1,
                "gap": gap,
                "fold_std": fstd,
                "part_acc_mean": pmean,
                "sac_f1": sac_f1,
                "sac_as_dr": sac_dr,
                "dr_as_sac": dr_sac,
            }
        )
        mdir = root / name
        mdir.mkdir(exist_ok=True)
        cm = [[10 if i == j else 0 for j in range(11)] for i in range(11)]
        per_class = {
            c: {
                "precision": 1.0,
                "recall": 1.0,
                "f1": sac_f1 if c == "sing_and_clap_sac" else 0.75,
                "support": 10,
            }
            for c in _SYNTH_CLASSES
        }
        per_part = {sid: round(0.55 + 0.03 * idx, 4) for idx, sid in enumerate(synth_subjects)}
        vals = list(per_part.values())
        rep = {
            "model_name": name,
            "model_family": fam,
            "input_schema": "synthetic_test_schema",
            "non_diagnostic": True,
            "exploratory_reused_dataset": True,
            "external_generalization_claimed": False,
            "clinical_validity_claimed": False,
            "application_integrated": False,
            "probabilities_calibrated": False,
            "n_clips": 110,
            "n_participants": len(synth_subjects),
            "macro_f1": mf1,
            "weighted_f1": wf1,
            "balanced_accuracy": bacc,
            "accuracy": acc,
            "train_macro_f1_mean": trf1,
            "train_to_oof_macro_f1_gap": gap,
            "fold_macro_f1_mean": mf1,
            "fold_macro_f1_std": fstd,
            "fold_metrics": [
                {
                    "fold_index": 0,
                    "train_clips": 73,
                    "val_clips": 37,
                    "train_macro_f1": trf1,
                    "val_macro_f1": mf1,
                    "val_balanced_accuracy": bacc,
                    "val_accuracy": acc,
                },
                {
                    "fold_index": 1,
                    "train_clips": 73,
                    "val_clips": 37,
                    "train_macro_f1": trf1,
                    "val_macro_f1": mf1,
                    "val_balanced_accuracy": bacc,
                    "val_accuracy": acc,
                },
                {
                    "fold_index": 2,
                    "train_clips": 74,
                    "val_clips": 36,
                    "train_macro_f1": trf1,
                    "val_macro_f1": mf1,
                    "val_balanced_accuracy": bacc,
                    "val_accuracy": acc,
                },
            ],
            "reproducibility": {"elapsed_sec": 1.0, "random_seed": 42},
            "per_class_metrics": per_class,
            "confusion_matrix": cm,
            "classes": _SYNTH_CLASSES,
            "sac_vs_dr_analysis": {
                "sac_f1": sac_f1,
                "sac_recall": 0.5,
                "dr_f1": 0.85,
                "sac_predicted_as_dr": sac_dr,
                "dr_predicted_as_sac": dr_sac,
                "sac_support": 10,
                "dr_support": 10,
            },
            "participant_accuracy": {
                "n_participants": len(synth_subjects),
                "mean": round(sum(vals) / len(vals), 4),
                "std": 0.1,
                "median": round(sorted(vals)[len(vals) // 2], 4),
                "min": min(vals),
                "max": max(vals),
                "per_participant": per_part,
            },
        }
        (mdir / "evaluation_report.json").write_text(json.dumps(rep), encoding="utf-8")

    summary = {
        "task": "Task 4 — Synthetic CI Fixture",
        "non_diagnostic": True,
        "exploratory_reused_dataset": True,
        "external_generalization_claimed": False,
        "clinical_validity_claimed": False,
        "application_integrated": False,
        "elapsed_sec": 1.0,
        "n_clips": 110,
        "n_participants": len(synth_subjects),
        "comparison_table": comparison_table,
    }
    (root / "task4_comparison_summary.json").write_text(json.dumps(summary), encoding="utf-8")
    return root, synth_subjects


def test_synthetic_task4_fixture_loader_and_anonymization(tmp_path: Path) -> None:
    """Ordinary CI-safe test verifying 6 models, 11 classes, CMs, leaders & zero ID leakage."""
    synth_dir, synth_subjects = _write_synthetic_task4_artifact_dir(tmp_path / "task4_synth")
    res = load_temporal_evaluation_dashboard(synth_dir)
    assert res.available is True
    assert res.status == "ready"
    assert res.dataset_name == "MMASD"
    assert res.n_clips == 110
    assert res.n_participants == 12
    assert res.n_classes == 11
    assert len(res.models) == 6
    assert [m.model_name for m in res.models] == [k for k, _ in EXPECTED_MODEL_ORDER]
    assert [m.display_name for m in res.models] == [v for _, v in EXPECTED_MODEL_ORDER]
    assert res.romp2d_offline_only is True
    assert res.mediapipe_compatible is False
    assert res.non_diagnostic is True
    assert res.clinical_validity_claimed is False
    assert res.application_integrated is False
    assert res.asd_diagnostic_model_status == "unavailable"

    for m in res.models:
        assert len(m.confusion_matrix) == 11
        assert all(len(row) == 11 for row in m.confusion_matrix)
        assert sum(sum(row) for row in m.confusion_matrix) == 110
        assert set(m.per_class_metrics.keys()) == set(_SYNTH_CLASSES)
        assert m.participant_summary is not None
        assert m.participant_summary.n_participants == 12
        assert m.participant_summary.sorted_accuracies_anonymized == sorted(
            m.participant_summary.sorted_accuracies_anonymized
        )

    payload_text = res.model_dump_json()
    for sid in synth_subjects:
        assert f'"{sid}"' not in payload_text, f"Raw participant ID leaked: {sid}"

    assert res.metric_leaders["macro_f1"] == "SVM (RBF)"
    assert res.metric_leaders["accuracy"] == "Random Forest"
    assert res.metric_leaders["lowest_overfitting_gap"] == "Logistic Regression"


def test_missing_and_malformed_task4_artifacts_handled_safely(tmp_path: Path) -> None:
    """CI-safe test for missing directories, malformed JSON, and invalid confusion matrices."""
    r_miss = load_temporal_evaluation_dashboard(tmp_path / "does_not_exist")
    assert r_miss.available is False and r_miss.status == "unavailable"

    bad_dir = tmp_path / "bad_json"
    bad_dir.mkdir()
    (bad_dir / "task4_comparison_summary.json").write_text("{}", encoding="utf-8")
    (bad_dir / "class_mapping.json").write_text("{not-json", encoding="utf-8")
    r_bad = load_temporal_evaluation_dashboard(bad_dir)
    assert r_bad.available is False and r_bad.status == "malformed"

    cm_dir, _ = _write_synthetic_task4_artifact_dir(tmp_path / "bad_cm")
    svm_path = cm_dir / "svm_rbf" / "evaluation_report.json"
    rep = json.loads(svm_path.read_text(encoding="utf-8"))
    rep["confusion_matrix"] = [[1, 0], [0, 1]]
    svm_path.write_text(json.dumps(rep), encoding="utf-8")
    r_cm = load_temporal_evaluation_dashboard(cm_dir)
    assert r_cm.available is False and r_cm.status == "malformed"
    assert "confusion matrix" in r_cm.status_message.lower()


def test_temporal_evaluation_endpoint_auth_unavailable_and_ui_wiring(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CI-safe API test covering auth 401, graceful unavailable state, synthetic ready state & UI IDs."""
    import sys

    web_app_mod = sys.modules["asdinsight.web.app"]

    synth_dir, _ = _write_synthetic_task4_artifact_dir(tmp_path / "task4_api_synth")

    cfg = load_app_config()
    cfg.app.temp_dir = tmp_path / "te_tmp"
    cfg.app.allow_public_demo_analysis = False
    svc = ScreeningPipelineService(
        app_config=cfg,
        auto_load_bundle=False,
        db_path=tmp_path / "state" / "te.sqlite3",
    )
    app = create_app(service=svc)
    client = TestClient(app)

    assert client.get("/api/v1/research/temporal-evaluation").status_code == 401
    h = client.get("/api/v1/health").json()
    assert h["model_loaded"] is False and h["model_version"] is None

    reg = client.post(
        "/api/v1/auth/register",
        json={"full_name": "Eval Viewer", "email": "evalview@example.org", "password": "EvalPassword99!"},
    )
    assert reg.status_code == 200

    # Verify graceful unavailable response when Task 4 artifacts are absent
    orig_loader = web_app_mod.load_temporal_evaluation_dashboard
    monkeypatch.setattr(
        web_app_mod,
        "load_temporal_evaluation_dashboard",
        lambda *_args, **_kwargs: orig_loader(tmp_path / "absent_dir"),
    )
    r_unavail = client.get("/api/v1/research/temporal-evaluation")
    assert r_unavail.status_code == 200
    assert r_unavail.json()["available"] is False
    assert r_unavail.json()["status"] == "unavailable"

    # Verify authenticated ready response using synthetic Task 4 fixtures
    monkeypatch.setattr(
        web_app_mod,
        "load_temporal_evaluation_dashboard",
        lambda *_args, **_kwargs: orig_loader(synth_dir),
    )
    resp = client.get("/api/v1/research/temporal-evaluation")
    assert resp.status_code == 200
    body = resp.json()
    assert body["available"] is True
    assert len(body["models"]) == 6
    assert body["romp2d_offline_only"] is True
    assert body["mediapipe_compatible"] is False

    html_text = client.get("/").text
    for dom_id in (
        "temporalEvalView",
        "teStatusMessage",
        "teOverviewGrid",
        "teLeadersGrid",
        "teComparisonChart",
        "teComparisonTableBody",
        "tePerClassMatrixWrap",
        "teSacDrCallout",
        "teModelTabs",
        "teCmWrap",
        "teParticipantStatsGrid",
        "teParticipantDistChart",
        "teLimitationsList",
        "teUnavailableList",
        "teRetryBtn",
    ):
        assert f'id="{dom_id}"' in html_text, f"Missing HTML id {dom_id}"
    svc.close()


@pytest.mark.skipif(
    not _HAS_REAL_TASK4,
    reason="Local git-ignored Task 4 artifacts not present (fresh-clone / CI environment).",
)
def test_load_real_task4_artifacts_integrity_and_no_participant_ids() -> None:
    """Integration check against real local Task 4 artifacts when present."""
    res = load_temporal_evaluation_dashboard(TASK4_EVAL_ARTIFACT_DIR)
    assert res.available is True
    assert res.status == "ready"
    assert res.n_clips == 1693
    assert res.n_participants == 32
    assert res.n_classes == 11
    assert len(res.models) == 6
    assert [m.model_name for m in res.models] == [k for k, _ in EXPECTED_MODEL_ORDER]
    for m in res.models:
        assert len(m.confusion_matrix) == 11
        assert sum(sum(row) for row in m.confusion_matrix) == 1693
        assert m.participant_summary is not None
        assert m.participant_summary.n_participants == 32

    payload_text = res.model_dump_json()
    raw_report = json.loads(
        (TASK4_EVAL_ARTIFACT_DIR / "svm_rbf" / "evaluation_report.json").read_text(encoding="utf-8")
    )
    raw_subject_ids = list(raw_report["participant_accuracy"]["per_participant"].keys())
    assert len(raw_subject_ids) == 32
    for sid in raw_subject_ids:
        assert f'"{sid}"' not in payload_text, f"Raw participant ID leaked: {sid}"
    assert res.metric_leaders["macro_f1"] == "SVM (RBF)"
    assert res.metric_leaders["accuracy"] == "Random Forest"
    assert res.metric_leaders["lowest_overfitting_gap"] == "Logistic Regression"
