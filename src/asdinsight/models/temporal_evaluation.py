"""Read-only loader for offline Task 4 MMASD ROMP2D temporal evaluation artifacts.

STRICT PRIVACY & GOVERNANCE RULES:
- Read-only: NEVER modifies, overwrites, or trains any model or artifact.
- Privacy: STRIPS all raw participant identifiers (`per_participant` dict keys) before
  returning API payloads — exposes aggregate statistics + anonymized sorted accuracy values ONLY.
- Separation: Explicitly tagged `romp2d_offline_only=True`, `mediapipe_compatible=False`,
  `non_diagnostic=True`, `clinical_validity_claimed=False`.
- Honesty: Never fabricates missing metrics; reports unavailable/malformed artifacts explicitly.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

TASK4_EVAL_ARTIFACT_DIR = Path("artifacts/models/research_mmasd_temporal_task4_v1")
EXPECTED_MODEL_ORDER: tuple[tuple[str, str], ...] = (
    ("svm_rbf", "SVM (RBF)"),
    ("random_forest", "Random Forest"),
    ("hist_gradient_boosting", "Histogram Gradient Boosting"),
    ("logistic_regression", "Logistic Regression"),
    ("gru_sequence", "GRU Sequence"),
    ("temporal_cnn", "Temporal CNN"),
)


class _StrictEvalModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TemporalPerClassMetric(_StrictEvalModel):
    precision: float
    recall: float
    f1: float
    support: int


class TemporalSacDrSummary(_StrictEvalModel):
    sac_f1: float
    sac_recall: float
    dr_f1: float
    sac_predicted_as_dr: int
    dr_predicted_as_sac: int
    sac_support: int
    dr_support: int


class TemporalParticipantSummary(_StrictEvalModel):
    """Anonymized participant-level accuracy summary (ZERO raw participant IDs)."""

    n_participants: int
    mean: float
    std: float
    median: float
    min: float
    max: float
    sorted_accuracies_anonymized: list[float] = Field(default_factory=list)


class TemporalFoldSummary(_StrictEvalModel):
    fold_index: int
    val_clips: int
    train_macro_f1: float
    val_macro_f1: float
    val_balanced_accuracy: float
    val_accuracy: float
    best_epoch: int | None = None
    epochs_run: int | None = None


class TemporalModelEvalSummary(_StrictEvalModel):
    model_name: str
    display_name: str
    model_family: str
    input_schema: str
    probabilities_calibrated: bool = False
    n_clips: int
    n_participants: int
    macro_f1: float
    balanced_accuracy: float
    weighted_f1: float
    accuracy: float
    train_macro_f1_mean: float | None = None
    train_to_oof_macro_f1_gap: float | None = None
    fold_macro_f1_mean: float
    fold_macro_f1_std: float
    elapsed_sec: float | None = None
    parameter_count: int | None = None
    fold_metrics: list[TemporalFoldSummary] = Field(default_factory=list)
    per_class_metrics: dict[str, TemporalPerClassMetric]
    confusion_matrix: list[list[int]]
    sac_vs_dr_analysis: TemporalSacDrSummary | None = None
    participant_summary: TemporalParticipantSummary | None = None


class TemporalEvaluationDashboardResponse(_StrictEvalModel):
    available: bool
    status: Literal["ready", "unavailable", "malformed"]
    status_message: str
    dataset_name: str = "MMASD"
    modality: str = "ROMP2D (SMPL-24 derived, offline only)"
    evaluation_protocol: str = "Participant-grouped 3-fold StratifiedGroupKFold (groups=subject_id)"
    n_clips: int | None = None
    n_participants: int | None = None
    n_classes: int | None = None
    classes: list[str] = Field(default_factory=list)
    class_supports: dict[str, int] = Field(default_factory=dict)
    models: list[TemporalModelEvalSummary] = Field(default_factory=list)
    metric_leaders: dict[str, str] = Field(default_factory=dict)
    unavailable_metrics: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    romp2d_offline_only: Literal[True] = True
    mediapipe_compatible: Literal[False] = False
    non_diagnostic: Literal[True] = True
    clinical_validity_claimed: Literal[False] = False
    application_integrated: Literal[False] = False
    asd_diagnostic_model_status: Literal["unavailable", "loaded"] = "unavailable"


_LIMITATIONS: list[str] = [
    "Small participant cohort (N=32): individual movement styles cause wide inter-participant variance and limit statistical certainty.",
    "Severe class imbalance: drumming_dr accounts for 545/1,693 clips (32.2%), whereas the other 10 classes range from 102 to 130 clips.",
    "Overfitting & generalization gaps: train-to-OOF Macro-F1 gaps range from 0.193 to 0.262 (HistGradientBoosting hits 1.000 training Macro-F1).",
    "Weak sing_and_clap_sac performance: it is the lowest-F1 class across all six models (0.434–0.532) due to systematic confusion with drumming_dr.",
    "Exploratory reused-dataset results: metrics are conditional on this specific MMASD subset and 3-fold participant-grouped protocol (not external validation).",
    "ROMP2D ≠ MediaPipe: these offline SMPL-24 ROMP2D benchmark results do NOT establish live MediaPipe Pose 33 video performance.",
    "Non-diagnostic scope: motor-activity recognition carries NO clinical validation and NO autism screening or diagnostic capability.",
]


def _unavailable_response(
    status: Literal["unavailable", "malformed"],
    message: str,
) -> TemporalEvaluationDashboardResponse:
    return TemporalEvaluationDashboardResponse(
        available=False,
        status=status,
        status_message=message,
        limitations=list(_LIMITATIONS),
    )


def _compute_metric_leaders(models: list[TemporalModelEvalSummary]) -> dict[str, str]:
    if not models:
        return {}
    leaders = {
        "macro_f1": max(models, key=lambda m: m.macro_f1).display_name,
        "balanced_accuracy": max(models, key=lambda m: m.balanced_accuracy).display_name,
        "weighted_f1": max(models, key=lambda m: m.weighted_f1).display_name,
        "accuracy": max(models, key=lambda m: m.accuracy).display_name,
        "lowest_fold_std": min(models, key=lambda m: m.fold_macro_f1_std).display_name,
    }
    with_gap = [m for m in models if m.train_to_oof_macro_f1_gap is not None]
    if with_gap:
        leaders["lowest_overfitting_gap"] = min(
            with_gap, key=lambda m: float(m.train_to_oof_macro_f1_gap or 0.0)
        ).display_name
    with_pa = [m for m in models if m.participant_summary is not None]
    if with_pa:
        leaders["participant_mean_accuracy"] = max(
            with_pa, key=lambda m: m.participant_summary.mean if m.participant_summary else -1.0
        ).display_name
    return leaders


def load_temporal_evaluation_dashboard(
    artifact_dir: Path = TASK4_EVAL_ARTIFACT_DIR,
    *,
    asd_diagnostic_model_status: Literal["unavailable", "loaded"] = "unavailable",
) -> TemporalEvaluationDashboardResponse:
    """Safely load Task 4 offline ROMP2D evaluation artifacts with participant IDs stripped."""
    root = Path(artifact_dir)
    if not root.is_dir():
        return _unavailable_response(
            "unavailable",
            "Offline Task 4 evaluation artifact directory is not available locally.",
        )

    summary_path = root / "task4_comparison_summary.json"
    mapping_path = root / "class_mapping.json"
    if not summary_path.is_file() or not mapping_path.is_file():
        return _unavailable_response(
            "unavailable",
            "Required Task 4 evaluation summary or class mapping files are missing.",
        )

    try:
        summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
        mapping_data = json.loads(mapping_path.read_text(encoding="utf-8"))
        idx_to_cls = mapping_data["index_to_class"]
        if not isinstance(idx_to_cls, dict) or len(idx_to_cls) != 11:
            return _unavailable_response("malformed", "Class mapping must define exactly 11 classes.")
        classes = [str(idx_to_cls[str(i)]) for i in range(len(idx_to_cls))]
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        return _unavailable_response("malformed", f"Invalid Task 4 summary/class mapping: {exc}")

    models: list[TemporalModelEvalSummary] = []
    unavailable_notes: list[str] = []
    class_supports: dict[str, int] = {}

    for model_key, display_name in EXPECTED_MODEL_ORDER:
        rep_path = root / model_key / "evaluation_report.json"
        if not rep_path.is_file():
            unavailable_notes.append(f"Missing evaluation_report.json for '{model_key}'.")
            continue
        try:
            rep = json.loads(rep_path.read_text(encoding="utf-8"))
            if rep.get("classes") != classes:
                return _unavailable_response(
                    "malformed",
                    f"Class ordering mismatch in '{model_key}/evaluation_report.json'.",
                )
            cm = rep["confusion_matrix"]
            if (
                not isinstance(cm, list)
                or len(cm) != len(classes)
                or any(not isinstance(row, list) or len(row) != len(classes) for row in cm)
            ):
                return _unavailable_response(
                    "malformed",
                    f"Invalid confusion matrix dimensions in '{model_key}/evaluation_report.json'.",
                )

            per_class_raw = rep["per_class_metrics"]
            per_class = {
                c: TemporalPerClassMetric(
                    precision=float(per_class_raw[c]["precision"]),
                    recall=float(per_class_raw[c]["recall"]),
                    f1=float(per_class_raw[c]["f1"]),
                    support=int(per_class_raw[c]["support"]),
                )
                for c in classes
            }
            if not class_supports:
                class_supports = {c: per_class[c].support for c in classes}

            # Strip ALL raw participant identifiers! Expose sorted numeric values only.
            pa_summary: TemporalParticipantSummary | None = None
            pa_raw = rep.get("participant_accuracy")
            if isinstance(pa_raw, dict):
                per_p_vals = (
                    sorted(float(v) for v in pa_raw["per_participant"].values())
                    if isinstance(pa_raw.get("per_participant"), dict)
                    else []
                )
                pa_summary = TemporalParticipantSummary(
                    n_participants=int(pa_raw["n_participants"]),
                    mean=float(pa_raw["mean"]),
                    std=float(pa_raw["std"]),
                    median=float(pa_raw["median"]),
                    min=float(pa_raw["min"]),
                    max=float(pa_raw["max"]),
                    sorted_accuracies_anonymized=per_p_vals,
                )
            else:
                unavailable_notes.append(f"Participant-level summary unavailable for '{model_key}'.")

            sac_raw = rep.get("sac_vs_dr_analysis")
            sac_obj = TemporalSacDrSummary.model_validate(sac_raw) if isinstance(sac_raw, dict) else None

            fold_objs: list[TemporalFoldSummary] = []
            for f in rep.get("fold_metrics", []):
                fold_objs.append(
                    TemporalFoldSummary(
                        fold_index=int(f["fold_index"]),
                        val_clips=int(f["val_clips"]),
                        train_macro_f1=float(f["train_macro_f1"]),
                        val_macro_f1=float(f["val_macro_f1"]),
                        val_balanced_accuracy=float(f["val_balanced_accuracy"]),
                        val_accuracy=float(f["val_accuracy"]),
                        best_epoch=int(f["best_epoch"]) if f.get("best_epoch") is not None else None,
                        epochs_run=int(f["epochs_run"]) if f.get("epochs_run") is not None else None,
                    )
                )

            repro = rep.get("reproducibility") if isinstance(rep.get("reproducibility"), dict) else {}
            elapsed = repro.get("elapsed_sec")
            param_cnt = repro.get("parameter_count")
            models.append(
                TemporalModelEvalSummary(
                    model_name=model_key,
                    display_name=display_name,
                    model_family=str(rep.get("model_family", "unknown")),
                    input_schema=str(rep.get("input_schema", "unknown")),
                    probabilities_calibrated=bool(rep.get("probabilities_calibrated", False)),
                    n_clips=int(rep["n_clips"]),
                    n_participants=int(rep["n_participants"]),
                    macro_f1=float(rep["macro_f1"]),
                    balanced_accuracy=float(rep["balanced_accuracy"]),
                    weighted_f1=float(rep["weighted_f1"]),
                    accuracy=float(rep["accuracy"]),
                    train_macro_f1_mean=(
                        float(rep["train_macro_f1_mean"])
                        if rep.get("train_macro_f1_mean") is not None
                        else None
                    ),
                    train_to_oof_macro_f1_gap=(
                        float(rep["train_to_oof_macro_f1_gap"])
                        if rep.get("train_to_oof_macro_f1_gap") is not None
                        else None
                    ),
                    fold_macro_f1_mean=float(rep["fold_macro_f1_mean"]),
                    fold_macro_f1_std=float(rep["fold_macro_f1_std"]),
                    elapsed_sec=float(elapsed) if elapsed is not None else None,
                    parameter_count=int(param_cnt) if param_cnt is not None else None,
                    fold_metrics=fold_objs,
                    per_class_metrics=per_class,
                    confusion_matrix=[[int(x) for x in row] for row in cm],
                    sac_vs_dr_analysis=sac_obj,
                    participant_summary=pa_summary,
                )
            )
        except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            return _unavailable_response("malformed", f"Malformed report for '{model_key}': {exc}")

    if not models:
        return _unavailable_response("unavailable", "No valid Task 4 model evaluation reports found.")

    unavailable_notes.append("Calibrated probabilities: unavailable (all Task 4 models are uncalibrated; SVM uses decision scores).")
    unavailable_notes.append("MediaPipe Pose 33 real-person evaluation: unavailable (no consented recordings collected).")

    return TemporalEvaluationDashboardResponse(
        available=True,
        status="ready",
        status_message=(
            f"Loaded verified offline Task 4 evaluation artifacts for {len(models)}/6 models "
            "(MMASD ROMP2D only — non-diagnostic, not MediaPipe)."
        ),
        n_clips=int(summary_data.get("n_clips", models[0].n_clips)),
        n_participants=int(summary_data.get("n_participants", models[0].n_participants)),
        n_classes=len(classes),
        classes=classes,
        class_supports=class_supports,
        models=models,
        metric_leaders=_compute_metric_leaders(models),
        unavailable_metrics=unavailable_notes,
        limitations=list(_LIMITATIONS),
        asd_diagnostic_model_status=asd_diagnostic_model_status,
    )
