"""Unit tests for E3/E4/E5 participant-grouped experiments, ablations, robustness, and SHAP summaries."""

from __future__ import annotations

import math

import numpy as np
import pytest

from asdinsight.config import load_app_config, load_training_config
from asdinsight.data.splits import make_participant_train_val_test_split
from asdinsight.landmarks.skeleton import build_upper_body_skeleton
from asdinsight.models.experiments import (
    evaluate_bundle_on_held_out,
    perturb_pose_records,
    run_ablation_suite,
    run_robustness_suite,
    summarize_cohort_explanations,
)
from asdinsight.models.trainer import run_participant_cv_training
from asdinsight.schemas import FrameLandmarks, LandmarkPoint, NormalizedSampleRecord


def _make_experiment_cohort() -> list[NormalizedSampleRecord]:
    # 18 geometric participants (9 per class, 2 clips each -> 36 samples), no clinical claims.
    # Sufficient independent participants per class for strict participant-grouped calibration.
    records: list[NormalizedSampleRecord] = []
    for p_idx in range(18):
        label = 1 if p_idx >= 9 else 0
        amp = 0.22 if label == 1 else 0.015
        yaw = 28.0 if label == 1 else 4.0
        for clip_idx in range(2):
            frames = []
            for f_idx in range(24):
                t = f_idx / 15.0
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
                frames.append(
                    FrameLandmarks(
                        frame_index=f_idx,
                        timestamp_sec=t,
                        subject_detected=True,
                        face_detected=True,
                        pose_detected=True,
                        head_pose_euler={"yaw": yaw, "pitch": 0.0, "roll": 0.0},
                        upper_body=build_upper_body_skeleton(joints),
                        normalized=True,
                    )
                )
            records.append(
                NormalizedSampleRecord(
                    sample_id=f"exp_p{p_idx}_c{clip_idx}",
                    dataset_source="MMASD",
                    subject_id=f"exp_subj_{p_idx:02d}",
                    label=label,
                    frames=frames,
                )
            )
    return records


def test_e3_e4_e5_ablations_robustness_and_cohort_explanations() -> None:
    a_cfg = load_app_config()
    t_cfg = load_training_config()
    t_cfg.cross_validation.n_splits = 3
    t_cfg.modeling.candidate_models = ["logistic_regression", "random_forest"]
    t_cfg.modeling.enable_temporal_models = False
    t_cfg.modeling.augmentation.copies_per_sample = 1
    t_cfg.modeling.selection.bootstrap_samples = 20

    records = _make_experiment_cohort()
    split = make_participant_train_val_test_split(
        records, train_fraction=0.67, val_fraction=0.0, test_fraction=0.33, random_seed=42
    )
    train_recs = [records[i] for i in split.train_indices]
    test_recs = [records[i] for i in split.test_indices]
    assert not (set(r.subject_id for r in train_recs) & set(r.subject_id for r in test_recs))

    # E4 Domain + augmentation ablation suite
    ablation_specs = {
        "all_domains": {
            "included_domains": ["gaze_head", "motor_repetitive", "posture_gesture"],
            "use_augmentation": True,
        },
        "no_gaze_head": {
            "included_domains": ["motor_repetitive", "posture_gesture"],
            "use_augmentation": True,
        },
        "without_augmentation": {
            "included_domains": ["gaze_head", "motor_repetitive", "posture_gesture"],
            "use_augmentation": False,
        },
    }
    ablation_res = run_ablation_suite(
        train_recs,
        test_recs,
        ablation_configs=ablation_specs,
        base_training_config=t_cfg,
        app_config=a_cfg,
    )
    assert len(ablation_res) == 3
    no_gaze_row = next(r for r in ablation_res if r["scenario"] == "no_gaze_head")
    all_row = next(r for r in ablation_res if r["scenario"] == "all_domains")
    assert "gaze_head" in no_gaze_row["excluded_domains"]
    assert "facial_affect" in no_gaze_row["excluded_domains"]
    assert no_gaze_row["num_features"] < all_row["num_features"]
    assert "held_out" in all_row and all_row["held_out"]["roc_auc"] is not None

    # E3 + E4 Robustness suite on untouched held-out test records
    bundle = run_participant_cv_training(
        train_recs, training_config=t_cfg, app_config=a_cfg, model_version="0.4.0-e3"
    )
    held_eval = evaluate_bundle_on_held_out(bundle, test_recs, app_config=a_cfg, bootstrap_samples=20)
    assert held_eval["num_samples"] == len(test_recs)
    assert held_eval["tuned_threshold_metrics"]["roc_auc"] is not None

    rob = run_robustness_suite(
        bundle,
        test_recs,
        perturbation_grid=[
            ("clean", 0.0, 0.0),
            ("dropout_20pct", 0.20, 0.0),
            ("noise_0.03", 0.0, 0.03),
        ],
        app_config=a_cfg,
        random_seed=42,
    )
    assert [r["condition"] for r in rob] == ["clean", "dropout_20pct", "noise_0.03"]
    assert rob[0]["mean_abs_prob_shift"] == pytest.approx(0.0)
    assert all(np.isfinite(r["mean_abs_prob_shift"]) for r in rob)

    # E5 Cohort SHAP summary + sanity check
    shap_summary = summarize_cohort_explanations(bundle, test_recs, app_config=a_cfg, top_k=5, max_samples=6)
    assert shap_summary["explanation_type"] == "tabular_shap"
    assert shap_summary["num_evaluated"] == 6
    assert shap_summary["sanity_check_pass_rate"] == pytest.approx(1.0)
    assert len(shap_summary["top_global_features"]) >= 1
    assert "not a medical or clinical diagnosis" in shap_summary["disclaimer"].lower()


def test_perturb_pose_records_determinism_and_sequence_explanations() -> None:
    a_cfg = load_app_config()
    t_cfg = load_training_config()
    t_cfg.cross_validation.n_splits = 3
    t_cfg.modeling.candidate_models = []
    t_cfg.modeling.enable_temporal_models = True
    t_cfg.modeling.augmentation.enabled = False
    t_cfg.modeling.selection.bootstrap_samples = 0

    records = _make_experiment_cohort()
    pert_a = perturb_pose_records(records[:4], joint_dropout_rate=0.25, coordinate_noise_std=0.02, random_seed=7)
    pert_b = perturb_pose_records(records[:4], joint_dropout_rate=0.25, coordinate_noise_std=0.02, random_seed=7)
    assert pert_a == pert_b

    seq_bundle = run_participant_cv_training(
        records, training_config=t_cfg, app_config=a_cfg, model_version="0.4.0-seq"
    )
    assert seq_bundle.is_sequence_model is True
    seq_summary = summarize_cohort_explanations(seq_bundle, records[:4], app_config=a_cfg, top_k=4, max_samples=4)
    assert seq_summary["explanation_type"] == "sequence_saliency"
    assert seq_summary["sanity_check_pass_rate"] == pytest.approx(1.0)
    assert len(seq_summary["top_joints"]) == 4
