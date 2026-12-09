"""End-to-end unit tests for participant-level CV training, artifact round-trip, and inference."""

from __future__ import annotations

import math
from pathlib import Path

from asdinsight.config import load_app_config, load_training_config
from asdinsight.landmarks.skeleton import build_upper_body_skeleton
from asdinsight.models.trainer import (
    load_model_bundle,
    predict_screening_indicator,
    run_participant_cv_training,
    save_model_bundle,
)
from asdinsight.schemas import BehavioralFeatures, FrameLandmarks, LandmarkPoint, NormalizedSampleRecord


def _make_participant_records() -> list[NormalizedSampleRecord]:
    # 10 synthetic geometric participants (2 clips each -> 20 samples), strictly grouped by subject_id.
    records: list[NormalizedSampleRecord] = []
    for p_idx in range(10):
        label = 1 if p_idx >= 5 else 0
        amp = 0.20 if label == 1 else 0.01
        yaw = 28.0 if label == 1 else 3.0
        source = "MMASD" if p_idx % 2 == 0 else "DREAM"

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
                    sample_id=f"p{p_idx}_c{clip_idx}",
                    dataset_source=source,  # type: ignore[arg-type]
                    subject_id=f"subj_{p_idx:02d}",
                    label=label,
                    frames=frames,
                )
            )
    return records


def test_participant_cv_training_1se_selection_and_bundle_roundtrip(tmp_path: Path) -> None:
    t_cfg = load_training_config()
    a_cfg = load_app_config()

    # Keep test fast while exercising baselines + temporal candidate + augmentation + 1-SE
    t_cfg.cross_validation.n_splits = 3
    t_cfg.modeling.candidate_models = ["random_forest", "svm_rbf"]
    t_cfg.modeling.enable_temporal_models = True
    t_cfg.modeling.augmentation.copies_per_sample = 1
    t_cfg.modeling.selection.bootstrap_samples = 30

    records = _make_participant_records()
    bundle = run_participant_cv_training(
        records,
        training_config=t_cfg,
        app_config=a_cfg,
        model_version="0.4.0-test",
    )

    sel = bundle.metadata.selection_report
    assert sel.selection_rule == "1_se_parsimony"
    assert len(sel.candidates) == 4  # random_forest, svm_rbf, temporal_cnn_gru, temporal_stgcn_attention
    assert "facial_affect" in bundle.metadata.excluded_domains
    assert not any(f.startswith("facial_affect__") for f in bundle.metadata.feature_names)

    saved_dir = save_model_bundle(bundle, tmp_path / "model_art")
    assert (saved_dir / "metadata.json").exists()
    reloaded = load_model_bundle(saved_dir)

    pred = predict_screening_indicator(reloaded, records[-1], app_config=a_cfg)
    assert pred.indicator_tier != "insufficient_quality"
    assert pred.screening_score is not None
    assert 0.0 <= pred.screening_score <= 1.0
    assert "not a medical or clinical diagnosis" in pred.disclaimer.lower()

    # Missingness gating must return insufficient_quality without fabricating a score
    incomplete_feats = BehavioralFeatures(
        video_id="incomplete",
        schema_version=a_cfg.features.schema_version,
        num_frames_analyzed=10,
        valid_frame_ratio=0.2,
        missing_feature_ratio=0.90,
    )
    rejected = predict_screening_indicator(reloaded, incomplete_feats, app_config=a_cfg)
    assert rejected.indicator_tier == "insufficient_quality"
    assert rejected.screening_score is None
