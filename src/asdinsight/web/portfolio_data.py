"""Aggregate-only, non-identifying portfolio demo data and synthetic verification sequence.

Strict governance guarantees:
- Contains ZERO raw dataset samples (no MMASD, DREAM, ChildPlay, SSBD, or MMDB records).
- Contains ZERO participant IDs, clip IDs, session IDs, or trained model binaries (.joblib).
- All benchmark numbers are published aggregate summaries only; per-participant spreads and
  unverified model binaries are explicitly marked unavailable in cloud portfolio mode.
- Clearly distinguishes synthetic verification input from real-person video or offline inference.
"""

from __future__ import annotations

import math
import uuid

from asdinsight.data.registry import DATASET_LIMITS_REGISTRY
from asdinsight.features.pose_activity_v2_experiment import MMASD_11_CLASSES
from asdinsight.landmarks.skeleton import build_upper_body_skeleton
from asdinsight.models.final_validation_api import FinalValidationResponse
from asdinsight.models.research_inference import (
    NON_DIAGNOSTIC_ACTIVITY_DISCLAIMER,
    RESEARCH_MODEL_SPECS,
    ResearchModelRegistryItem,
    ResearchModelsRegistryResponse,
)
from asdinsight.models.temporal_evaluation import (
    TemporalEvaluationDashboardResponse,
    TemporalModelEvalSummary,
)
from asdinsight.schemas import (
    DatasetInfoSummary,
    FrameLandmarks,
    LandmarkPoint,
    SkeletonAnalysisRequest,
)


def build_synthetic_verification_request() -> SkeletonAnalysisRequest:
    """Create the deterministic non-person 24-frame synthetic verification skeleton sequence."""
    frames: list[FrameLandmarks] = []
    for i in range(24):
        t = i / 15.0
        dy = 0.08 * math.sin(2.0 * math.pi * 2.0 * t)
        joints = {
            "head": LandmarkPoint(x=0.0, y=-0.5, visibility=0.95),
            "left_shoulder": LandmarkPoint(x=0.30, y=-0.30, visibility=0.95),
            "right_shoulder": LandmarkPoint(x=-0.30, y=-0.30, visibility=0.95),
            "left_elbow": LandmarkPoint(x=0.45, y=-0.10, visibility=0.95),
            "right_elbow": LandmarkPoint(x=-0.45, y=-0.10, visibility=0.95),
            "left_wrist": LandmarkPoint(x=0.50, y=0.08 + dy, visibility=0.95),
            "right_wrist": LandmarkPoint(x=-0.50, y=0.08 + dy, visibility=0.95),
            "left_hip": LandmarkPoint(x=0.20, y=0.30, visibility=0.95),
            "right_hip": LandmarkPoint(x=-0.20, y=0.30, visibility=0.95),
        }
        ub = build_upper_body_skeleton(joints, source_format="canonical")
        frames.append(
            FrameLandmarks(
                frame_index=i,
                timestamp_sec=round(t, 6),
                face_detected=False,
                pose_detected=True,
                subject_detected=True,
                upper_body=ub,
                normalized=True,
            )
        )
    return SkeletonAnalysisRequest(
        sample_id=f"synth-{uuid.uuid4().hex[:10]}",
        source_format="canonical",
        normalize_input=False,
        frames=frames,
    )


def get_portfolio_dataset_inventory() -> list[DatasetInfoSummary]:
    """Return static, non-identifying metadata for the investigated dataset sources.

    Does NOT expose local server directories or distribute any restricted files.
    """
    specs = [
        (
            "MMASD",
            "MMASD (Multimodal ASD Dataset)",
            "Primary motor activity recognition training and evaluation (offline research only).",
            "ROMP2D skeleton coordinate sequences (1,693 clips, 32 participants, 11 activity classes).",
            "Aggregate activity metrics only; raw data and model binaries excluded from cloud demo.",
        ),
        (
            "DREAM",
            "DREAM Dataset",
            "Parsed Kinect v2 upper-body session format and adapter compatibility research (not trained).",
            "3D upper-body skeletons (no hips), gaze vectors, ADOS pre-test metadata.",
            "Public schema summary only; restricted raw session files excluded from cloud demo.",
        ),
        (
            "ChildPlay_Gaze",
            "ChildPlay Gaze Dataset",
            "Gaze-direction annotation parsing and visual-attention schema research (metadata only).",
            "Clip-level gaze target CSV annotations (no RGB video frames).",
            "Metadata summary only; no raw videos or frames hosted online.",
        ),
        (
            "SSBD",
            "SSBD (Self-Stimulatory Behavior Dataset)",
            "Temporal behavioral event XML parsing and exploration (metadata only).",
            "Interval XML annotations across 75 video IDs (no raw RGB videos).",
            "Metadata summary only; no raw videos or frames hosted online.",
        ),
        (
            "MMDB_RTN",
            "MMDB / Response-to-Name (Pending Access)",
            "Adapter preparation for future authorized response-to-name research.",
            "Conditional dyadic audio onset cues & video metadata subject to external DUA.",
            "Access pending; zero files present locally or online.",
        ),
    ]
    out: list[DatasetInfoSummary] = []
    for source, title, purpose, modalities, ann_scope in specs:
        limits = DATASET_LIMITS_REGISTRY[source]  # type: ignore[index]
        out.append(
            DatasetInfoSummary(
                source=source,  # type: ignore[arg-type]
                display_name=title,
                available_on_disk=False,
                availability_status="not_available_locally",
                local_item_count=0,
                local_file_count=0,
                has_diagnostic_labels=False,
                requires_external_authorisation=True,
                integration_status="not_present_locally",
                purpose=purpose,
                modalities=modalities,
                annotations_scope=ann_scope,
                cohort_scope=limits.cohort_scope,
                diagnosis_label_scope=limits.diagnosis_label_scope,
                known_limitations=list(limits.known_limitations),
            )
        )
    return out


def get_portfolio_models_registry(
    *, asd_diagnostic_model_status: str = "unavailable"
) -> ResearchModelsRegistryResponse:
    """Return registry metadata explicitly marking cloud binaries disabled for licensing compliance."""
    items: list[ResearchModelRegistryItem] = []
    for spec in RESEARCH_MODEL_SPECS:
        items.append(
            ResearchModelRegistryItem(
                model_id=spec.model_id,
                display_name=spec.display_name,
                version=spec.version,
                role=spec.role,
                input_domain=spec.input_domain,
                feature_schema=spec.feature_schema,
                feature_count=spec.feature_count,
                required_preprocessing=spec.required_preprocessing,
                availability="unavailable" if spec.supports_offline_predict else "benchmark_only",
                availability_reason=(
                    "Offline ROMP2D model binary is intentionally excluded from public cloud hosting "
                    "pending dataset redistribution permission verification. Run locally with authorized "
                    "research artifacts for genuine offline inference."
                ),
                supports_offline_predict=False,
                calibrated=spec.calibrated,
                calibration_method=spec.calibration_method,
                mediapipe_compatible=False,
                romp2d_offline_only=True,
                checksum_verified=False,
                artifact_sha256_prefix=None,
                classes=list(MMASD_11_CLASSES),
                evaluation_metrics=dict(spec.evaluation_metrics),
                limitations=list(spec.limitations)
                + [
                    "Cloud Portfolio Mode: trained model binary not deployed online (licensing/redistribution safeguard).",
                ],
            )
        )
    return ResearchModelsRegistryResponse(
        asd_diagnostic_model_status=asd_diagnostic_model_status,
        workflow_a_offline_romp2d_status="unavailable",
        workflow_b_live_mediapipe_classification_status="unavailable",
        workflow_b_note=(
            "Public Portfolio Mode: personal video uploads and unverified ROMP2D model binaries "
            "are disabled online. Explore precomputed aggregate research summaries and run the "
            "built-in non-person synthetic verification sequence to test analysis and reporting."
        ),
        models=items,
        disclaimer=NON_DIAGNOSTIC_ACTIVITY_DISCLAIMER,
    )


def get_portfolio_temporal_evaluation(
    *, asd_diagnostic_model_status: str = "unavailable"
) -> TemporalEvaluationDashboardResponse:
    """Return honest aggregate-only Task 4 summary without fabricating confusion matrices."""
    classes = list(MMASD_11_CLASSES)
    n_cls = len(classes)
    empty_cm = [[0 for _ in range(n_cls)] for _ in range(n_cls)]
    empty_pc = {c: {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0} for c in classes}

    rows = [
        ("svm_rbf", "SVM (RBF)", "kernel_svm", "summary_215", 0.7821, 0.7753, 0.7991, 0.7974, 0.9834, 0.2013, 0.0166),
        ("random_forest", "Random Forest", "tree_ensemble", "summary_215", 0.7773, 0.7636, 0.7976, 0.8009, 0.9922, 0.2149, 0.0168),
        ("hist_gradient_boosting", "Histogram Gradient Boosting", "gradient_boosting", "summary_215", 0.7567, 0.7432, 0.7832, 0.7850, 1.0000, 0.2433, 0.0037),
        ("logistic_regression", "Logistic Regression", "linear_model", "summary_215", 0.7442, 0.7619, 0.7509, 0.7437, 0.9371, 0.1929, 0.0176),
        ("temporal_cnn", "Temporal CNN", "numpy_temporal_cnn", "sequence_64x83", 0.7407, 0.7503, 0.7598, 0.7590, 0.9658, 0.2251, 0.0306),
        ("gru_sequence", "GRU Sequence", "numpy_gru", "sequence_64x83", 0.7206, 0.7282, 0.7432, 0.7383, 0.9826, 0.2620, 0.0369),
    ]
    models = [
        TemporalModelEvalSummary(
            model_name=key,
            display_name=name,
            model_family=family,
            input_schema=schema,
            probabilities_calibrated=False,
            n_clips=1693,
            n_participants=32,
            macro_f1=f1,
            balanced_accuracy=bacc,
            weighted_f1=wf1,
            accuracy=acc,
            train_macro_f1_mean=tr,
            train_to_oof_macro_f1_gap=gap,
            fold_macro_f1_mean=f1,
            fold_macro_f1_std=fstd,
            per_class_metrics=empty_pc,
            confusion_matrix=empty_cm,
            sac_vs_dr_analysis=None,
            participant_summary=None,
        )
        for key, name, family, schema, f1, bacc, wf1, acc, tr, gap, fstd in rows
    ]
    return TemporalEvaluationDashboardResponse(
        available=True,
        status="ready",
        status_message=(
            "Precomputed aggregate Task 4 benchmark summary (6 models · MMASD ROMP2D only). "
            "Detailed confusion matrices and participant-level spreads are omitted from public cloud hosting."
        ),
        n_clips=1693,
        n_participants=32,
        n_classes=n_cls,
        classes=classes,
        class_supports={},
        models=models,
        metric_leaders={
            "macro_f1": "svm_rbf",
            "balanced_accuracy": "svm_rbf",
            "weighted_f1": "svm_rbf",
            "accuracy": "random_forest",
            "smallest_overfitting_gap": "logistic_regression",
        },
        unavailable_metrics=[
            "Confusion matrices, per-class counts, and participant-level distributions are excluded from public cloud demo mode (available locally with authorized evaluation artifacts).",
            "All Task 4 models are uncalibrated; calibrated probabilities are evaluated separately on Task 17 Random Forest.",
            "MediaPipe Pose 33 real-person evaluation is unavailable (no consented target-domain footage collected).",
        ],
        limitations=[
            "Precomputed aggregate research summary — live ROMP2D model binaries are NOT deployed on cloud.",
            "Non-diagnostic 11-class motor activity recognition on 32 MMASD participants only (NOT ASD diagnosis).",
            "Reused exploratory cohort; independent external validation has not been conducted.",
        ],
        asd_diagnostic_model_status=asd_diagnostic_model_status,
    )


def get_portfolio_final_validation(
    *, asd_diagnostic_model_status: str = "unavailable"
) -> FinalValidationResponse:
    """Return aggregate-only multi-partition optimization & calibration highlights."""
    return FinalValidationResponse(
        available=True,
        status="ready",
        status_message=(
            "Precomputed aggregate optimization & calibration summary (MMASD ROMP2D only). "
            "Model binaries and raw dataset samples are excluded from public cloud hosting."
        ),
        asd_diagnostic_model_status=asd_diagnostic_model_status,
        schema_version="portfolio_aggregate_summary_v1",
        dataset_name="MMASD",
        n_clips=1693,
        n_participants=32,
        n_classes=11,
        n_distinct_partitions=8,
        predeclared_seeds=[11, 29, 47, 73, 101, 131, 179, 211],
        classes=list(MMASD_11_CLASSES),
        candidates={
            "matched_svm_baseline_all8": {
                "display_name": "Matched RBF-SVM Baseline (ALL-8)",
                "macro_f1_mean": 0.7631,
                "macro_f1_std": 0.0149,
                "gap_mean": 0.2196,
                "note": "Precomputed aggregate summary across 8 distinct participant-grouped partitions.",
            },
            "task17_svm_reg_ext243_os_sac": {
                "display_name": "Task 17 Regularized SVM (243 dims, CTRL-5)",
                "macro_f1_mean": 0.7883,
                "macro_f1_std": 0.0103,
                "balanced_acc_mean": 0.7857,
                "gap_mean": 0.1816,
            },
            "task18_targeted_sac_disc_svm_all8": {
                "display_name": "Task 18 Optimized RBF-SVM (255 dims, ALL-8)",
                "macro_f1_mean": 0.7969,
                "macro_f1_std": 0.0105,
                "gap_mean": 0.1812,
                "delta_vs_baseline_pp": 3.38,
                "dr_to_sac_fp_reduction_vs_t17_pct": 48.7,
            },
            "task19_common_pose_102_ctrl5": {
                "display_name": "Task 19 Common Pose Features (102 dims, CTRL-5)",
                "macro_f1_mean": 0.7943,
                "macro_f1_std": 0.0106,
                "gap_mean": 0.1585,
                "note": "Source-domain MMASD ROMP2D only; does not prove live MediaPipe generalization.",
            },
        },
        calibration_comparison={
            "rf_raw": {"brier_mean": 0.3474, "nll_mean": 0.8350, "ece_10bin_mean": 0.1743},
            "rf_temperature_scaled": {
                "brier_mean": 0.3076,
                "nll_mean": 0.7485,
                "ece_10bin_mean": 0.0419,
                "temperature_median": 0.6387,
                "selective_acc_mean": 0.8593,
                "unfiltered_acc_mean": 0.8010,
                "coverage_mean": 0.8566,
            },
        },
        recommendations={
            "offline_classifier": "Task 18 Optimized RBF-SVM (79.69% mean Macro-F1 across 8 partitions; +3.38 pp over matched baseline).",
            "calibrated_offline_candidate": "Task 17 Temperature-Scaled RF (T=0.6387, ECE=0.0419, 85.93% selective accuracy at 85.66% coverage).",
            "cloud_demo_notice": "Precomputed aggregate summaries only — model binaries are excluded pending redistribution confirmation.",
        },
        limitations=[
            "Precomputed aggregate summary only; live ROMP2D inference is disabled in public cloud portfolio mode.",
            "Same 32-participant MMASD cohort — NOT independent external validation.",
            "Sing and Clap remains challenging (55.27% F1 across 8 partitions).",
        ],
        external_validation_status="BLOCKED_NO_EXTERNAL_COHORT",
    )
