"""Unit tests for Stage 5.1 isolated pose_activity_v2.0.0 experiment preparation."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
import yaml
from sklearn.exceptions import NotFittedError

from asdinsight.features.pose_activity_v2 import (
    POSE_ACTIVITY_V2_FEATURE_NAMES,
    POSE_ACTIVITY_V2_SCHEMA_VERSION,
)
from asdinsight.features.pose_activity_v2_experiment import (
    FORBIDDEN_V1_FEATURE_NAMES,
    FPS_SCENARIOS,
    MMASD_11_CLASSES,
    V1_EXPECTED_SHA256,
    V2_CONFIG_PATH,
    ScenarioClipRecord,
    _compute_canonical_manifest_hash,
    _finalize_scenario_manifest,
    build_and_validate_cv_splits,
    build_baseline_model_specs,
    build_frames_with_explicit_fps,
    build_unfitted_model_pipeline,
    collect_package_versions,
    compute_oof_evaluation_report,
    fit_outer_fold_grouped,
    get_frozen_provisional_params,
    run_preparation_audit,
    validate_inner_grouped_splits,
    verify_v1_artifact_integrity,
)


def _make_synthetic_records(n_subjs: int = 12) -> list[ScenarioClipRecord]:
    recs: list[ScenarioClipRecord] = []
    idx = 0
    for s_idx in range(n_subjs):
        subj = f"S{s_idx:02d}"
        for sess in ("D1", "D8"):
            for cls in MMASD_11_CLASSES:
                idx += 1
                recs.append(
                    ScenarioClipRecord(
                        clip_id=f"{cls}_{subj}_{sess}_{idx:03d}",
                        subject_id=subj,
                        session_id=sess,
                        activity_label=cls,
                        n_frames=150,
                        source_fps_hz=25.0,
                        fps_source="inferred_not_verified",
                        duration_sec=6.0,
                        status="ok",
                        complete_19=True,
                        missing_features=[],
                    )
                )
    return recs


def test_config_matches_approved_v2_schema_and_blocks_training() -> None:
    cfg = yaml.safe_load(V2_CONFIG_PATH.read_text(encoding="utf-8"))
    assert cfg["non_diagnostic"] is True
    assert cfg["training_authorized"] is False
    assert cfg["feature_schema"]["version"] == POSE_ACTIVITY_V2_SCHEMA_VERSION
    assert cfg["feature_schema"]["pose_only"] is True
    assert cfg["feature_schema"]["features"] == list(POSE_ACTIVITY_V2_FEATURE_NAMES)
    assert set(cfg["feature_schema"]["features"]).isdisjoint(FORBIDDEN_V1_FEATURE_NAMES)
    assert tuple(cfg["dataset"]["classes"]) == MMASD_11_CLASSES
    assert set(cfg["fps_scenarios"].keys()) == set(FPS_SCENARIOS)
    assert cfg["fps_scenarios"]["SESSION_INFERRED"]["fps_source_label"] == "inferred_not_verified"
    assert cfg["cross_validation"]["primary_n_splits"] == 3
    assert cfg["cross_validation"]["secondary_n_splits"] == 4
    assert cfg["cross_validation"]["group_by"] == "subject_id"
    assert cfg["protected_v1_artifact"]["expected_sha256"] == V1_EXPECTED_SHA256


def test_no_load_mmasd_or_silent_default_fps_import() -> None:
    src = Path("src/asdinsight/features/pose_activity_v2_experiment.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported_names.add(alias.name)
    assert "load_mmasd" not in imported_names
    assert "_load_romp_npz_frames_from_dir" not in imported_names
    assert "_load_openpose_frames_from_path" not in imported_names

    with pytest.raises(ValueError, match="explicit_fps_hz"):
        build_frames_with_explicit_fps([0, 1], [None, None], 0.0)


def test_cv_splits_deterministic_zero_leakage_and_catches_duplicates_or_missing_class() -> None:
    recs = _make_synthetic_records(12)
    p1 = build_and_validate_cv_splits(recs, n_splits=3)
    p2 = build_and_validate_cv_splits(recs, n_splits=3)
    assert p1.clip_to_fold == p2.clip_to_fold
    assert len(p1.folds) == 3
    for fold in p1.folds:
        assert fold.participant_overlap_count == 0
        assert fold.split_session_count == 0
        assert fold.all_classes_in_train is True
        assert fold.all_classes_in_val is True
        assert all(v >= 1 for v in fold.val_class_participant_counts.values())

    p4 = build_and_validate_cv_splits(recs, n_splits=4)
    assert len(p4.folds) == 4
    assert all(f.participant_overlap_count == 0 and f.split_session_count == 0 for f in p4.folds)

    # Duplicate clip_id rejected
    dup = list(recs) + [recs[0]]
    with pytest.raises(ValueError, match="Duplicate clip_id"):
        build_and_validate_cv_splits(dup, n_splits=3)

    # Missing class in dataset rejected
    missing_cls = [r for r in recs if r.activity_label != "squat_sq"]
    with pytest.raises(ValueError, match="missing classes"):
        build_and_validate_cv_splits(missing_cls, n_splits=3)


def test_baseline_pipelines_are_strictly_unfitted_and_fold_local() -> None:
    specs = build_baseline_model_specs(seed=42)
    assert [s.name for s in specs] == [
        "dummy_most_frequent",
        "dummy_stratified",
        "logistic_regression",
        "random_forest",
        "svm_rbf",
    ]
    X = np.zeros((5, 19), dtype=np.float64)
    for spec in specs:
        pipe = build_unfitted_model_pipeline(spec, with_inner_grid_search=False)
        with pytest.raises(NotFittedError):
            pipe.predict(X)
        if spec.param_grid:
            gs = build_unfitted_model_pipeline(spec, with_inner_grid_search=True)
            assert gs.cv.n_splits == 3
            assert gs.scoring == "f1_macro"


def test_oof_evaluation_report_contract_and_11_class_alignment() -> None:
    n = 33
    y_true = [MMASD_11_CLASSES[i % 11] for i in range(n)]
    y_pred = list(y_true)
    y_pred[0] = MMASD_11_CLASSES[1]  # one deliberate error
    y_proba = np.full((n, 11), 0.01, dtype=np.float64)
    for i in range(n):
        y_proba[i, i % 11] = 0.90
    folds = [i // 11 for i in range(n)]

    rep = compute_oof_evaluation_report(
        scenario_name="GLOBAL_25",
        model_name="synthetic_check",
        n_splits=3,
        random_seed=42,
        clip_ids=[f"c{i}" for i in range(n)],
        y_true=y_true,
        y_pred=y_pred,
        y_proba=y_proba,
        fold_assignments=folds,
        train_macro_f1_mean=1.0,
    )
    assert rep.classes == list(MMASD_11_CLASSES)
    assert np.asarray(rep.confusion_matrix).shape == (11, 11)
    assert len(rep.fold_metrics) == 3
    assert 0.0 <= rep.macro_f1 < 1.0
    assert 0.0 <= rep.weighted_f1 < 1.0
    assert 0.0 <= rep.balanced_accuracy < 1.0
    assert rep.train_to_oof_macro_f1_gap is not None and rep.train_to_oof_macro_f1_gap > 0.0
    assert rep.non_diagnostic is True
    assert set(rep.per_class_metrics.keys()) == set(MMASD_11_CLASSES)


def test_preparation_audit_passes_valid_and_catches_tampering(tmp_path: Path) -> None:
    recs = _make_synthetic_records(12)
    pkg = collect_package_versions()
    manifests = {
        sc: _finalize_scenario_manifest(
            scenario_name=sc,
            fps_source_label="inferred_not_verified" if sc == "SESSION_INFERRED" else f"explicit_{sc}",
            source_archive="synthetic.zip",
            source_archive_sha256="0" * 64,
            package_versions=pkg,
            records=recs,
            excluded=[],
            feature_missingness={},
        )
        for sc in FPS_SCENARIOS
    }
    ok_audit = run_preparation_audit(manifests, artifact_root=tmp_path)
    assert ok_audit.passed is True
    assert ok_audit.v1_artifact_intact is True
    assert ok_audit.has_trained_model_artifacts is False

    # Tamper manifest hash -> audit must fail
    tampered = dict(manifests)
    tampered["GLOBAL_25"] = manifests["GLOBAL_25"].model_copy(update={"manifest_sha256": "deadbeef"})
    assert run_preparation_audit(tampered, artifact_root=tmp_path).passed is False

    # Wrong fps_source on SESSION_INFERRED -> audit must fail
    bad_recs = [recs[0].model_copy(update={"fps_source": "assumed_30"})] + recs[1:]
    bad_inf = _finalize_scenario_manifest(
        scenario_name="SESSION_INFERRED",
        fps_source_label="assumed_30",
        source_archive="synthetic.zip",
        source_archive_sha256="0" * 64,
        package_versions=pkg,
        records=bad_recs,
        excluded=[],
        feature_missingness={},
    )
    bad_map = dict(manifests)
    bad_map["SESSION_INFERRED"] = bad_inf
    bad_audit = run_preparation_audit(bad_map, artifact_root=tmp_path)
    assert bad_audit.checks["no_silent_fps_defaults"] is False
    assert bad_audit.passed is False

    # Trained artifact present in v2 dir -> audit must block
    (tmp_path / "unexpected.joblib").write_bytes(b"fake")
    assert run_preparation_audit(manifests, artifact_root=tmp_path).checks["no_v2_training_performed"] is False


def test_v1_artifact_sha256_preserved() -> None:
    intact, actual = verify_v1_artifact_integrity()
    assert intact is True
    assert actual.lower() == V1_EXPECTED_SHA256.lower()


def test_stage511_frozen_params_and_svm_probability_restrictions() -> None:
    cfg = yaml.safe_load(V2_CONFIG_PATH.read_text(encoding="utf-8"))
    frozen_pre, frozen_th = get_frozen_provisional_params()
    assert cfg["feature_schema"]["threshold_policy"] == "frozen_provisional_uncalibrated"
    assert cfg["feature_schema"]["provisional_thresholds_calibrated_in_cv"] is False
    assert cfg["feature_schema"]["frozen_preprocessing_params"] == frozen_pre
    assert cfg["feature_schema"]["frozen_event_thresholds"] == frozen_th
    assert "source_fps_hz" not in frozen_pre

    svm_spec = next(s for s in build_baseline_model_specs() if s.name == "svm_rbf")
    assert svm_spec.fixed_params["probability"] is False
    assert cfg["models"]["svm_rbf"]["fixed_params"]["probability"] is False

    # Uncalibrated SVM probabilities must be rejected
    n = 11
    y = list(MMASD_11_CLASSES)
    with pytest.raises(ValueError, match="Uncalibrated SVM probabilities are forbidden"):
        compute_oof_evaluation_report(
            scenario_name="GLOBAL_25",
            model_name="svm_rbf",
            n_splits=3,
            random_seed=42,
            clip_ids=[f"c{i}" for i in range(n)],
            y_true=y,
            y_pred=y,
            fold_assignments=[0] * n,
            y_proba=np.full((n, 11), 1.0 / 11.0),
            probabilities_calibrated=False,
        )

    # decision_scores with probability=False accepted cleanly
    rep = compute_oof_evaluation_report(
        scenario_name="GLOBAL_25",
        model_name="svm_rbf",
        n_splits=3,
        random_seed=42,
        clip_ids=[f"c{i}" for i in range(n)],
        participant_ids=[f"S{i:02d}" for i in range(n)],
        expected_clip_ids=[f"c{i}" for i in range(n)],
        y_true=y,
        y_pred=y,
        fold_assignments=[0] * n,
        decision_scores=np.zeros((n, 11)),
        probabilities_calibrated=False,
        model_config_snapshot=svm_spec.model_dump(),
    )
    assert rep.oof_probabilities is None
    assert rep.oof_decision_scores is not None
    assert rep.oof_participant_ids == [f"S{i:02d}" for i in range(n)]
    assert rep.oof_fold_ids == [0] * n
    assert rep.model_config_snapshot["name"] == "svm_rbf"


def test_stage511_nested_grouped_inner_cv_and_no_val_leakage() -> None:
    rng = np.random.default_rng(42)
    # 12 train participants + 3 held-out val participants, 2 classes
    classes = list(MMASD_11_CLASSES[:2])
    X_tr, y_tr, g_tr = [], [], []
    for s in range(12):
        for c_idx, c in enumerate(classes):
            for _ in range(2):
                X_tr.append(rng.normal(loc=c_idx * 2.0, scale=0.5, size=19))
                y_tr.append(c)
                g_tr.append(f"TR_{s:02d}")
    X_va = np.vstack([rng.normal(loc=100.0, scale=1.0, size=(6, 19))])  # extreme outlier val
    g_va = [f"VA_{i:02d}" for i in range(6)]
    X_tr_arr = np.asarray(X_tr, dtype=np.float64)
    # Inject NaN in train to confirm imputer runs strictly in-fold
    X_tr_arr[0, 0] = np.nan

    splits = validate_inner_grouped_splits(y_tr, g_tr, n_splits=3)
    assert len(splits) == 3
    for itr, iva in splits:
        assert set(np.asarray(g_tr)[itr]).isdisjoint(set(np.asarray(g_tr)[iva]))

    # SVM with probability=False runs nested grouped CV and returns decision_scores, NOT probabilities
    svm_spec = next(s for s in build_baseline_model_specs() if s.name == "svm_rbf")
    out = fit_outer_fold_grouped(
        svm_spec, X_tr_arr, y_tr, g_tr, X_va, groups_val=g_va, use_inner_grid_search=True
    )
    assert out["inner_splits_verified"] == 3
    assert out["val_proba"] is None
    assert out["val_decision"] is not None

    # Outer participant leakage immediately raises
    with pytest.raises(ValueError, match="Outer fold participant leakage"):
        fit_outer_fold_grouped(
            svm_spec, X_tr_arr, y_tr, g_tr, X_va, groups_val=["TR_00"] * 6
        )


def test_stage511_oof_completeness_guards() -> None:
    y = list(MMASD_11_CLASSES)
    cids = [f"c{i}" for i in range(11)]
    # Duplicate clip_id rejected
    with pytest.raises(ValueError, match="Duplicate clip_id"):
        compute_oof_evaluation_report(
            scenario_name="GLOBAL_25", model_name="logistic_regression", n_splits=3, random_seed=42,
            clip_ids=[cids[0]] + cids[1:-1] + [cids[0]], y_true=y, y_pred=y, fold_assignments=[0] * 11,
        )
    # Missing eligible clip rejected
    with pytest.raises(ValueError, match="OOF cohort mismatch"):
        compute_oof_evaluation_report(
            scenario_name="GLOBAL_25", model_name="logistic_regression", n_splits=3, random_seed=42,
            clip_ids=cids[:-1], expected_clip_ids=cids, y_true=y[:-1], y_pred=y[:-1], fold_assignments=[0] * 10,
        )
    # Extra ineligible clip rejected
    with pytest.raises(ValueError, match="OOF cohort mismatch"):
        compute_oof_evaluation_report(
            scenario_name="GLOBAL_25", model_name="logistic_regression", n_splits=3, random_seed=42,
            clip_ids=cids, expected_clip_ids=cids[:-1], y_true=y, y_pred=y, fold_assignments=[0] * 11,
        )
