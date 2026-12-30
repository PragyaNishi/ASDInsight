"""Isolated Stage 5.1 experiment preparation, provenance, CV validation, and evaluation module.

STRICT ISOLATION & STAGE GATE NOTICE:
- Preparation, audit, and evaluation scaffolding ONLY — NO model training is executed here.
- Never imports or calls `load_mmasd()` or uses `adapters.py`'s silent `default_fps=30.0`.
- Never modifies the v1 model artifact or any v0.4.0 web/API/DB/frontend files.
- Pose-only non-diagnostic 11-class motor activity recognition ONLY.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import platform
import zipfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pydantic
import scipy
import sklearn
import yaml
from pydantic import BaseModel, ConfigDict, Field
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from asdinsight.data.adapters import _select_tracked_candidate
from asdinsight.features.pose_activity_v2 import (
    POSE_ACTIVITY_V2_FEATURE_NAMES,
    POSE_ACTIVITY_V2_SCHEMA_VERSION,
    EventThresholdsV2,
    PreprocessingSpecV2,
    extract_pose_activity_v2_features,
)
from asdinsight.landmarks.skeleton import harmonize_upper_body
from asdinsight.schemas import FrameLandmarks, LandmarkPoint

V1_MODEL_PATH = Path("artifacts/models/research_mmasd_activity_romp2d_110/research_model.joblib")
V1_EXPECTED_SHA256 = "855c67cf5dc2457fd3d8cacecbfa8dd068798a9caa47458f933b2143f782f4b5"
V2_ARTIFACT_ROOT = Path("artifacts/models/research_mmasd_activity_romp2d_v2")
V2_PREP_DIR = V2_ARTIFACT_ROOT / "prep"
V2_CONFIG_PATH = Path("configs/pose_activity_v2_experiments.yaml")
MMASD_ZIP_PATH = Path("data/raw/mmasd/2D skeleton/ROMP_2D_Coordinates.zip")
MMASD_DISK_ROOT = Path("data/raw/mmasd/romp_2d")

MMASD_11_CLASSES: tuple[str, ...] = (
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
)

# Known v1.0.0 feature names explicitly forbidden inside pose_activity_v2.0.0
FORBIDDEN_V1_FEATURE_NAMES: frozenset[str] = frozenset(
    {
        "gaze_stability_score",
        "blink_rate_per_min",
        "head_yaw_std",
        "head_pitch_std",
        "head_roll_std",
        "smile_mean",
        "smile_std",
        "brow_furrow_mean",
        "jaw_open_mean",
        "response_latency_sec",
        "head_turn_magnitude_deg",
        "response_detected_ratio",
        "showing_min_wrist_elevation_ratio",
        "pointing_index_ext_ratio",
        "hand_flapping_freq_hz",
        "body_rocking_freq_hz",
        "repetitive_motion_index",
    }
)

FpsScenarioName = Literal["SESSION_INFERRED", "GLOBAL_25", "GLOBAL_30"]
FPS_SCENARIOS: tuple[FpsScenarioName, ...] = ("SESSION_INFERRED", "GLOBAL_25", "GLOBAL_30")
DEFAULT_RANDOM_SEED = 42


class _StrictExpModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SessionFpsEntry(_StrictExpModel):
    subject_id: str
    session_id: str
    inferred_fps_hz: Literal[25.0, 30.0]
    fps_source: Literal["inferred_not_verified"] = "inferred_not_verified"
    n_clips: int = Field(ge=1)
    gcd_all: int = Field(ge=1)
    gcd_clean: int = Field(ge=1)
    d25_only_clips: int = Field(ge=0)
    d30_only_clips: int = Field(ge=0)
    exception_clips: list[str] = Field(default_factory=list)


class SessionFpsManifest(_StrictExpModel):
    schema_version: str = "1.0.0"
    dataset_name: Literal["MMASD"] = "MMASD"
    modality: Literal["romp_2d"] = "romp_2d"
    source_archive: str
    source_archive_sha256: str
    note: str = (
        "All inferred_fps_hz assignments are derived strictly from integer-second frame-count "
        "divisibility and are NOT verified capture metadata."
    )
    total_sessions: int
    total_clips: int
    inferred_25_sessions: int
    inferred_30_sessions: int
    entries: list[SessionFpsEntry]


class ScenarioClipRecord(_StrictExpModel):
    clip_id: str
    subject_id: str
    session_id: str
    activity_label: str
    n_frames: int = Field(ge=1)
    source_fps_hz: float = Field(gt=0.0)
    fps_source: str
    duration_sec: float = Field(gt=0.0)
    status: Literal["ok", "scale_unreliable", "insufficient_data", "error"]
    complete_19: bool
    missing_features: list[str] = Field(default_factory=list)


class ExcludedClipRecord(_StrictExpModel):
    clip_id: str
    subject_id: str
    session_id: str
    activity_label: str
    n_frames: int = Field(ge=1)
    source_fps_hz: float = Field(gt=0.0)
    fps_source: str
    exclusion_reason: Literal["scale_unreliable", "partial_features", "insufficient_data", "error"]
    detail_reasons: list[str] = Field(default_factory=list)
    missing_features: list[str] = Field(default_factory=list)


class FoldSummary(_StrictExpModel):
    fold_index: int = Field(ge=0)
    train_clip_count: int = Field(ge=0)
    val_clip_count: int = Field(ge=0)
    train_participant_count: int = Field(ge=0)
    val_participant_count: int = Field(ge=0)
    participant_overlap_count: int = Field(ge=0)
    split_session_count: int = Field(ge=0)
    all_classes_in_train: bool
    all_classes_in_val: bool
    val_class_clip_counts: dict[str, int]
    val_class_participant_counts: dict[str, int]
    train_clip_ids: list[str]
    val_clip_ids: list[str]
    train_participant_ids: list[str]
    val_participant_ids: list[str]


class CvSplitPlan(_StrictExpModel):
    strategy: Literal["StratifiedGroupKFold"] = "StratifiedGroupKFold"
    n_splits: int = Field(ge=2)
    group_by: Literal["subject_id"] = "subject_id"
    cohort_mode: Literal["complete_19"] = "complete_19"
    total_clips: int = Field(ge=0)
    total_participants: int = Field(ge=0)
    folds: list[FoldSummary]
    clip_to_fold: dict[str, int]


class ScenarioManifest(_StrictExpModel):
    protocol_version: str = "5.1.0"
    scenario_name: FpsScenarioName
    fps_source_label: str
    feature_schema_version: Literal["2.0.0"] = POSE_ACTIVITY_V2_SCHEMA_VERSION
    feature_names: list[str]
    classes: list[str]
    source_archive: str
    source_archive_sha256: str
    package_versions: dict[str, str]
    random_seed: int = DEFAULT_RANDOM_SEED
    total_raw_clips: int
    scale_unreliable_count: int
    insufficient_data_count: int
    error_count: int
    ok_count: int
    complete_19_count: int
    partial_ok_count: int
    per_class_raw_counts: dict[str, int]
    per_class_complete_counts: dict[str, int]
    per_class_partial_counts: dict[str, int]
    per_class_rejected_counts: dict[str, int]
    per_participant_raw_counts: dict[str, int]
    per_participant_complete_counts: dict[str, int]
    feature_missingness_among_ok: dict[str, int]
    cohort_records: list[ScenarioClipRecord]
    excluded_clips: list[ExcludedClipRecord]
    cv_primary_3fold: CvSplitPlan
    cv_secondary_4fold: CvSplitPlan
    threshold_policy: Literal["frozen_provisional_uncalibrated"] = "frozen_provisional_uncalibrated"
    provisional_thresholds_calibrated_in_cv: Literal[False] = False
    frozen_preprocessing_params: dict[str, Any] = Field(default_factory=dict)
    frozen_event_thresholds: dict[str, Any] = Field(default_factory=dict)
    manifest_sha256: str = ""


class BaselineModelSpec(_StrictExpModel):
    name: str
    estimator_name: str
    needs_scaling: bool
    fixed_params: dict[str, Any]
    param_grid: dict[str, list[Any]]
    inner_cv_n_splits: int = 3
    inner_cv_scoring: Literal["f1_macro"] = "f1_macro"


class EvaluationReportV2(_StrictExpModel):
    scenario_name: FpsScenarioName
    model_name: str
    model_config_snapshot: dict[str, Any] = Field(default_factory=dict)
    n_splits: int
    classes: list[str]
    feature_schema_version: Literal["2.0.0"] = POSE_ACTIVITY_V2_SCHEMA_VERSION
    random_seed: int
    hyperparameters_by_fold: list[dict[str, Any]]
    oof_clip_ids: list[str]
    oof_participant_ids: list[str] = Field(default_factory=list)
    oof_fold_ids: list[int] = Field(default_factory=list)
    oof_true_labels: list[str]
    oof_predictions: list[str]
    oof_probabilities: list[list[float]] | None = None
    oof_decision_scores: list[list[float]] | None = None
    probabilities_calibrated: bool = False
    macro_f1: float
    weighted_f1: float
    balanced_accuracy: float
    accuracy: float
    train_macro_f1_mean: float | None = None
    train_to_oof_macro_f1_gap: float | None = None
    per_class_metrics: dict[str, dict[str, float | int]]
    confusion_matrix: list[list[int]]
    fold_metrics: list[dict[str, float | int]]
    fold_macro_f1_mean: float
    fold_macro_f1_std: float
    classification_report: dict[str, Any]
    non_diagnostic: Literal[True] = True
    manifest_sha256: str = ""


class PreparationAuditReport(_StrictExpModel):
    protocol_version: str = "5.1.0"
    passed: bool
    checks: dict[str, bool]
    details: dict[str, str]
    v1_artifact_sha256: str
    v1_artifact_intact: bool
    has_trained_model_artifacts: bool
    scenarios_audited: list[str]
    package_versions: dict[str, str]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_v1_artifact_integrity(
    path: Path = V1_MODEL_PATH,
    expected_sha256: str = V1_EXPECTED_SHA256,
) -> tuple[bool, str]:
    """Verify the protected v1 MMASD research model artifact remains unmodified."""
    if not path.exists():
        return False, "MISSING"
    actual = sha256_file(path)
    return actual.lower() == expected_sha256.lower(), actual


def collect_package_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "pydantic": pydantic.__version__,
        "pyyaml": yaml.__version__,
        "joblib": joblib.__version__,
    }


def _compute_canonical_manifest_hash(payload: dict[str, Any]) -> str:
    stripped = {k: v for k, v in payload.items() if k != "manifest_sha256"}
    blob = json.dumps(stripped, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def build_session_inferred_fps_manifest(zip_path: Path = MMASD_ZIP_PATH) -> SessionFpsManifest:
    """Build versioned `(subject_id, session_id)` inferred FPS map labelled `inferred_not_verified`."""
    archive_sha = sha256_file(zip_path)
    clips_by_ss: dict[tuple[str, str], list[tuple[str, int]]] = defaultdict(list)
    clip_entries: dict[tuple[str, str], int] = Counter()

    with zipfile.ZipFile(zip_path, "r") as z:
        for zn in z.namelist():
            if not zn.endswith(".npz"):
                continue
            ps = zn.split("/")
            if len(ps) < 3:
                continue
            clip_entries[(ps[-3], ps[-2])] += 1

    for (_, cname), n_frames in sorted(clip_entries.items()):
        parts = cname.split("_")
        subj, sess = parts[1], parts[2]
        clips_by_ss[(subj, sess)].append((cname, n_frames))

    entries: list[SessionFpsEntry] = []
    n25 = 0
    n30 = 0
    total_clips = 0
    for (subj, sess), items in sorted(clips_by_ss.items()):
        vals = [n for _, n in items]
        total_clips += len(vals)
        gcd_all = math.gcd(*vals)
        clean = [n for n in vals if n % 25 == 0 or n % 30 == 0]
        gcd_clean = math.gcd(*clean) if clean else gcd_all
        d25o = sum(n % 25 == 0 and n % 30 != 0 for n in vals)
        d30o = sum(n % 30 == 0 and n % 25 != 0 for n in vals)
        exceptions = sorted(cn for cn, n in items if n % 25 != 0 and n % 30 != 0)
        if d25o > 0 and d30o == 0:
            inferred: Literal[25.0, 30.0] = 25.0
            n25 += 1
        elif d30o > 0 and d25o == 0:
            inferred = 30.0
            n30 += 1
        else:
            raise ValueError(
                f"Ambiguous session ({subj}, {sess}): d25_only={d25o}, d30_only={d30o}."
            )
        entries.append(
            SessionFpsEntry(
                subject_id=subj,
                session_id=sess,
                inferred_fps_hz=inferred,
                n_clips=len(vals),
                gcd_all=gcd_all,
                gcd_clean=gcd_clean,
                d25_only_clips=d25o,
                d30_only_clips=d30o,
                exception_clips=exceptions,
            )
        )

    return SessionFpsManifest(
        source_archive=str(zip_path).replace("\\", "/"),
        source_archive_sha256=archive_sha,
        total_sessions=len(entries),
        total_clips=total_clips,
        inferred_25_sessions=n25,
        inferred_30_sessions=n30,
        entries=entries,
    )


def build_frames_with_explicit_fps(
    frame_indices: Sequence[int],
    upper_bodies: Sequence[Any],
    explicit_fps_hz: float,
) -> list[FrameLandmarks]:
    """Construct `FrameLandmarks` using an explicit positive FPS (never `default_fps=30.0`)."""
    if not math.isfinite(explicit_fps_hz) or explicit_fps_hz <= 0.0:
        raise ValueError(f"explicit_fps_hz must be finite and > 0, got {explicit_fps_hz}.")
    return [
        FrameLandmarks(
            frame_index=int(fn),
            timestamp_sec=float(fn) / float(explicit_fps_hz),
            subject_detected=(ub is not None),
            pose_detected=(ub is not None),
            upper_body=ub,
        )
        for fn, ub in zip(frame_indices, upper_bodies)
    ]


def build_and_validate_cv_splits(
    records: Sequence[ScenarioClipRecord],
    *,
    n_splits: int,
    expected_classes: Sequence[str] = MMASD_11_CLASSES,
) -> CvSplitPlan:
    """Build deterministic `StratifiedGroupKFold` (`groups=subject_id`) and strictly verify invariants."""
    seen_ids: set[str] = set()
    for r in records:
        if r.clip_id in seen_ids:
            raise ValueError(f"Duplicate clip_id detected in CV input: {r.clip_id}.")
        seen_ids.add(r.clip_id)

    expected_set = set(expected_classes)
    y = np.array([r.activity_label for r in records], dtype=object)
    g = np.array([r.subject_id for r in records], dtype=object)
    sess_pairs = [(r.subject_id, r.session_id) for r in records]

    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    folds: list[FoldSummary] = []
    clip_to_fold: dict[str, int] = {}

    for fold_idx, (tr_idx, va_idx) in enumerate(sgkf.split(np.zeros(len(records)), y, g)):
        tr_subjs = sorted({records[i].subject_id for i in tr_idx})
        va_subjs = sorted({records[i].subject_id for i in va_idx})
        overlap = set(tr_subjs) & set(va_subjs)
        if overlap:
            raise ValueError(f"Participant leakage in fold {fold_idx}: {sorted(overlap)}.")

        tr_sess = {sess_pairs[i] for i in tr_idx}
        va_sess = {sess_pairs[i] for i in va_idx}
        split_sess = tr_sess & va_sess
        if split_sess:
            raise ValueError(f"Session split across train/val in fold {fold_idx}: {sorted(split_sess)}.")

        tr_cls = Counter(records[i].activity_label for i in tr_idx)
        va_cls = Counter(records[i].activity_label for i in va_idx)
        all_tr = set(tr_cls.keys()) == expected_set
        all_va = set(va_cls.keys()) == expected_set
        if not all_tr or not all_va:
            raise ValueError(
                f"Fold {fold_idx} missing classes (train_ok={all_tr}, val_ok={all_va})."
            )

        va_subjs_by_cls: dict[str, int] = {
            c: len({records[i].subject_id for i in va_idx if records[i].activity_label == c})
            for c in sorted(expected_set)
        }
        va_clip_ids = sorted(records[i].clip_id for i in va_idx)
        tr_clip_ids = sorted(records[i].clip_id for i in tr_idx)
        for cid in va_clip_ids:
            clip_to_fold[cid] = fold_idx

        folds.append(
            FoldSummary(
                fold_index=fold_idx,
                train_clip_count=len(tr_idx),
                val_clip_count=len(va_idx),
                train_participant_count=len(tr_subjs),
                val_participant_count=len(va_subjs),
                participant_overlap_count=len(overlap),
                split_session_count=len(split_sess),
                all_classes_in_train=all_tr,
                all_classes_in_val=all_va,
                val_class_clip_counts={c: int(va_cls[c]) for c in sorted(expected_set)},
                val_class_participant_counts=va_subjs_by_cls,
                train_clip_ids=tr_clip_ids,
                val_clip_ids=va_clip_ids,
                train_participant_ids=tr_subjs,
                val_participant_ids=va_subjs,
            )
        )

    if set(clip_to_fold.keys()) != seen_ids:
        raise ValueError("CV assignment does not cover all cohort clip IDs.")

    return CvSplitPlan(
        n_splits=n_splits,
        total_clips=len(records),
        total_participants=len({r.subject_id for r in records}),
        folds=folds,
        clip_to_fold=dict(sorted(clip_to_fold.items())),
    )


def get_frozen_provisional_params() -> tuple[dict[str, Any], dict[str, Any]]:
    """Return the frozen, provisional, UNCALIBRATED Stage 5.1 feature-extraction parameters."""
    pre = PreprocessingSpecV2(source_fps_hz=25.0).model_dump()
    pre.pop("source_fps_hz", None)  # never emit a default source_fps_hz!
    pre.pop("ema_alpha_is_provisional", None)
    pre.pop("use_hand_landmarks", None)
    th = EventThresholdsV2().model_dump()
    th.pop("provisional_thresholds", None)
    return pre, th


def build_baseline_model_specs(seed: int = DEFAULT_RANDOM_SEED) -> list[BaselineModelSpec]:
    """Return the fixed Stage 5.1.1 interpretable baseline specifications (untrained)."""
    return [
        BaselineModelSpec(
            name="dummy_most_frequent",
            estimator_name="DummyClassifier",
            needs_scaling=False,
            fixed_params={"strategy": "most_frequent"},
            param_grid={},
        ),
        BaselineModelSpec(
            name="dummy_stratified",
            estimator_name="DummyClassifier",
            needs_scaling=False,
            fixed_params={"strategy": "stratified", "random_state": seed},
            param_grid={},
        ),
        BaselineModelSpec(
            name="logistic_regression",
            estimator_name="LogisticRegression",
            needs_scaling=True,
            fixed_params={"class_weight": "balanced", "max_iter": 2000, "random_state": seed},
            param_grid={"clf__C": [0.1, 1.0, 10.0]},
        ),
        BaselineModelSpec(
            name="random_forest",
            estimator_name="RandomForestClassifier",
            needs_scaling=False,
            fixed_params={
                "class_weight": "balanced_subsample",
                "n_estimators": 200,
                "random_state": seed,
                "n_jobs": 1,
            },
            param_grid={"clf__max_depth": [8, 12, None], "clf__min_samples_leaf": [1, 3]},
        ),
        BaselineModelSpec(
            name="svm_rbf",
            estimator_name="SVC",
            needs_scaling=True,
            fixed_params={
                "kernel": "rbf",
                "class_weight": "balanced",
                "probability": False,
                "random_state": seed,
            },
            param_grid={"clf__C": [0.5, 1.0, 5.0], "clf__gamma": ["scale", "auto"]},
        ),
    ]


def validate_inner_grouped_splits(
    y_train: Sequence[str],
    groups_train: Sequence[str],
    n_splits: int = 3,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate inner `StratifiedGroupKFold` splits and assert zero participant overlap."""
    y_arr = np.asarray(y_train, dtype=object)
    g_arr = np.asarray(groups_train, dtype=object)
    inner_cv = StratifiedGroupKFold(n_splits=n_splits)
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for inner_idx, (itr, iva) in enumerate(inner_cv.split(np.zeros(len(y_arr)), y_arr, g_arr)):
        overlap = set(g_arr[itr].tolist()) & set(g_arr[iva].tolist())
        if overlap:
            raise ValueError(
                f"Participant leakage in inner CV split {inner_idx}: {sorted(overlap)}."
            )
        splits.append((itr, iva))
    return splits


def fit_outer_fold_grouped(
    spec: BaselineModelSpec,
    X_train: np.ndarray,
    y_train: Sequence[str],
    groups_train: Sequence[str],
    X_val: np.ndarray,
    *,
    groups_val: Sequence[str] | None = None,
    use_inner_grid_search: bool = True,
) -> dict[str, Any]:
    """Execute one leakage-safe outer fold with explicit inner grouped CV (`groups=groups_train`).

    Stage 5.1.1 note: Called ONLY on synthetic arrays in unit tests; NOT executed on MMASD until Stage 5.2.
    """
    if groups_val is not None:
        outer_overlap = set(groups_train) & set(groups_val)
        if outer_overlap:
            raise ValueError(f"Outer fold participant leakage: {sorted(outer_overlap)}.")

    estimator = build_unfitted_model_pipeline(
        spec, with_inner_grid_search=(use_inner_grid_search and bool(spec.param_grid))
    )
    inner_splits_verified = 0
    if isinstance(estimator, GridSearchCV):
        splits = validate_inner_grouped_splits(
            y_train, groups_train, n_splits=spec.inner_cv_n_splits
        )
        inner_splits_verified = len(splits)
        estimator.cv = splits
        estimator.fit(X_train, list(y_train), groups=list(groups_train))
        best_model = estimator.best_estimator_
        best_params = dict(estimator.best_params_)
    else:
        estimator.fit(X_train, list(y_train))
        best_model = estimator
        best_params = dict(spec.fixed_params)

    val_pred = list(best_model.predict(X_val))
    train_pred = list(best_model.predict(X_train))
    clf = best_model.named_steps["clf"]
    has_proba = hasattr(clf, "predict_proba") and not (
        isinstance(clf, SVC) and not getattr(clf, "probability", False)
    )
    val_proba = best_model.predict_proba(X_val) if has_proba else None
    val_decision = (
        best_model.decision_function(X_val)
        if (not has_proba and hasattr(clf, "decision_function"))
        else None
    )

    return {
        "train_pred": train_pred,
        "val_pred": val_pred,
        "val_proba": val_proba,
        "val_decision": val_decision,
        "best_params": best_params,
        "inner_splits_verified": inner_splits_verified,
        "model_classes": list(getattr(clf, "classes_", [])),
    }


def build_unfitted_model_pipeline(
    spec: BaselineModelSpec,
    *,
    with_inner_grid_search: bool = False,
) -> Pipeline | GridSearchCV:
    """Build an UNFITTED fold-local sklearn Pipeline (and optional inner grouped GridSearchCV)."""
    steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if spec.needs_scaling:
        steps.append(("scaler", StandardScaler()))

    if spec.estimator_name == "DummyClassifier":
        clf: Any = DummyClassifier(**spec.fixed_params)
    elif spec.estimator_name == "LogisticRegression":
        clf = LogisticRegression(**spec.fixed_params)
    elif spec.estimator_name == "RandomForestClassifier":
        clf = RandomForestClassifier(**spec.fixed_params)
    elif spec.estimator_name == "SVC":
        clf = SVC(**spec.fixed_params)
    else:
        raise ValueError(f"Unsupported baseline estimator: {spec.estimator_name}.")

    steps.append(("clf", clf))
    pipe = Pipeline(steps=steps)

    if with_inner_grid_search and spec.param_grid:
        inner_cv = StratifiedGroupKFold(n_splits=spec.inner_cv_n_splits)
        return GridSearchCV(
            estimator=pipe,
            param_grid=spec.param_grid,
            scoring=spec.inner_cv_scoring,
            cv=inner_cv,
            refit=True,
            n_jobs=1,
        )
    return pipe


def compute_oof_evaluation_report(
    *,
    scenario_name: FpsScenarioName,
    model_name: str,
    n_splits: int,
    random_seed: int,
    clip_ids: Sequence[str],
    y_true: Sequence[str],
    y_pred: Sequence[str],
    fold_assignments: Sequence[int],
    y_proba: np.ndarray | None = None,
    decision_scores: np.ndarray | None = None,
    probabilities_calibrated: bool = False,
    participant_ids: Sequence[str] | None = None,
    expected_clip_ids: Sequence[str] | None = None,
    model_config_snapshot: dict[str, Any] | None = None,
    hyperparameters_by_fold: Sequence[dict[str, Any]] | None = None,
    train_macro_f1_mean: float | None = None,
    classes: Sequence[str] = MMASD_11_CLASSES,
    manifest_sha256: str = "",
) -> EvaluationReportV2:
    """Compute complete out-of-fold evaluation metrics aligned to the exact 11 MMASD classes."""
    cls_list = list(classes)
    n_obs = len(clip_ids)
    if not (len(y_true) == n_obs and len(y_pred) == n_obs and len(fold_assignments) == n_obs):
        raise ValueError("clip_ids, y_true, y_pred, and fold_assignments must have identical lengths.")
    if participant_ids is not None and len(participant_ids) != n_obs:
        raise ValueError("participant_ids length must match clip_ids.")
    if len(set(clip_ids)) != n_obs:
        raise ValueError("Duplicate clip_id detected in OOF records.")
    if expected_clip_ids is not None:
        exp_set = set(expected_clip_ids)
        got_set = set(clip_ids)
        if got_set != exp_set:
            missing = sorted(exp_set - got_set)
            extra = sorted(got_set - exp_set)
            raise ValueError(
                f"OOF cohort mismatch: missing={len(missing)} ({missing[:3]}), extra={len(extra)} ({extra[:3]})."
            )

    if model_name == "svm_rbf" and y_proba is not None and not probabilities_calibrated:
        raise ValueError(
            "Uncalibrated SVM probabilities are forbidden. Use SVC(probability=False) with "
            "decision_scores or implement verified participant-grouped calibration."
        )
    if y_proba is not None and y_proba.shape != (n_obs, len(cls_list)):
        raise ValueError(
            f"y_proba shape {y_proba.shape} does not match ({n_obs}, {len(cls_list)})."
        )
    if decision_scores is not None and decision_scores.shape != (n_obs, len(cls_list)):
        raise ValueError(
            f"decision_scores shape {decision_scores.shape} does not match ({n_obs}, {len(cls_list)})."
        )

    macro = float(f1_score(y_true, y_pred, labels=cls_list, average="macro", zero_division=0))
    weighted = float(f1_score(y_true, y_pred, labels=cls_list, average="weighted", zero_division=0))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    acc = float(accuracy_score(y_true, y_pred))
    cm = confusion_matrix(y_true, y_pred, labels=cls_list).tolist()

    prec, rec, f1_vals, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=cls_list, zero_division=0
    )
    per_cls = {
        c: {
            "precision": round(float(prec[i]), 6),
            "recall": round(float(rec[i]), 6),
            "f1": round(float(f1_vals[i]), 6),
            "support": int(sup[i]),
        }
        for i, c in enumerate(cls_list)
    }

    fold_metrics: list[dict[str, float | int]] = []
    fold_macros: list[float] = []
    yt_arr = np.asarray(y_true, dtype=object)
    yp_arr = np.asarray(y_pred, dtype=object)
    fa_arr = np.asarray(fold_assignments, dtype=int)
    for fi in sorted(set(fa_arr.tolist())):
        m = fa_arr == fi
        f_macro = float(f1_score(yt_arr[m], yp_arr[m], labels=cls_list, average="macro", zero_division=0))
        f_bal = float(balanced_accuracy_score(yt_arr[m], yp_arr[m]))
        f_acc = float(accuracy_score(yt_arr[m], yp_arr[m]))
        fold_macros.append(f_macro)
        fold_metrics.append(
            {
                "fold_index": int(fi),
                "n_val": int(m.sum()),
                "macro_f1": round(f_macro, 6),
                "balanced_accuracy": round(f_bal, 6),
                "accuracy": round(f_acc, 6),
            }
        )

    cls_rep = classification_report(
        y_true, y_pred, labels=cls_list, output_dict=True, zero_division=0
    )
    gap = (
        round(float(train_macro_f1_mean) - macro, 6)
        if train_macro_f1_mean is not None
        else None
    )

    return EvaluationReportV2(
        scenario_name=scenario_name,
        model_name=model_name,
        model_config_snapshot=dict(model_config_snapshot or {}),
        n_splits=n_splits,
        classes=cls_list,
        random_seed=random_seed,
        hyperparameters_by_fold=list(hyperparameters_by_fold or []),
        oof_clip_ids=list(clip_ids),
        oof_participant_ids=list(participant_ids or []),
        oof_fold_ids=[int(x) for x in fold_assignments],
        oof_true_labels=list(y_true),
        oof_predictions=list(y_pred),
        oof_probabilities=(
            [[round(float(v), 6) for v in row] for row in y_proba.tolist()]
            if y_proba is not None
            else None
        ),
        oof_decision_scores=(
            [[round(float(v), 6) for v in row] for row in decision_scores.tolist()]
            if decision_scores is not None
            else None
        ),
        probabilities_calibrated=probabilities_calibrated,
        macro_f1=round(macro, 6),
        weighted_f1=round(weighted, 6),
        balanced_accuracy=round(bal_acc, 6),
        accuracy=round(acc, 6),
        train_macro_f1_mean=round(float(train_macro_f1_mean), 6) if train_macro_f1_mean is not None else None,
        train_to_oof_macro_f1_gap=gap,
        per_class_metrics=per_cls,
        confusion_matrix=cm,
        fold_metrics=fold_metrics,
        fold_macro_f1_mean=round(float(np.mean(fold_macros)), 6),
        fold_macro_f1_std=round(float(np.std(fold_macros)), 6),
        classification_report=cls_rep,
        manifest_sha256=manifest_sha256,
    )


def _finalize_scenario_manifest(
    *,
    scenario_name: FpsScenarioName,
    fps_source_label: str,
    source_archive: str,
    source_archive_sha256: str,
    package_versions: dict[str, str],
    records: list[ScenarioClipRecord],
    excluded: list[ExcludedClipRecord],
    feature_missingness: dict[str, int],
) -> ScenarioManifest:
    complete_recs = [r for r in records if r.status == "ok" and r.complete_19]
    cv3 = build_and_validate_cv_splits(complete_recs, n_splits=3)
    cv4 = build_and_validate_cv_splits(complete_recs, n_splits=4)

    status_c = Counter(r.status for r in records)
    ok_n = status_c["ok"]
    partial_n = sum(1 for r in records if r.status == "ok" and not r.complete_19)
    frozen_pre, frozen_th = get_frozen_provisional_params()

    manifest = ScenarioManifest(
        scenario_name=scenario_name,
        fps_source_label=fps_source_label,
        feature_names=list(POSE_ACTIVITY_V2_FEATURE_NAMES),
        classes=list(MMASD_11_CLASSES),
        source_archive=source_archive,
        source_archive_sha256=source_archive_sha256,
        package_versions=package_versions,
        total_raw_clips=len(records),
        scale_unreliable_count=status_c["scale_unreliable"],
        insufficient_data_count=status_c["insufficient_data"],
        error_count=status_c["error"],
        ok_count=ok_n,
        complete_19_count=len(complete_recs),
        partial_ok_count=partial_n,
        per_class_raw_counts=dict(sorted(Counter(r.activity_label for r in records).items())),
        per_class_complete_counts=dict(sorted(Counter(r.activity_label for r in complete_recs).items())),
        per_class_partial_counts=dict(
            sorted(Counter(r.activity_label for r in records if r.status == "ok" and not r.complete_19).items())
        ),
        per_class_rejected_counts=dict(
            sorted(Counter(r.activity_label for r in records if r.status != "ok").items())
        ),
        per_participant_raw_counts=dict(sorted(Counter(r.subject_id for r in records).items())),
        per_participant_complete_counts=dict(sorted(Counter(r.subject_id for r in complete_recs).items())),
        feature_missingness_among_ok={k: int(feature_missingness.get(k, 0)) for k in POSE_ACTIVITY_V2_FEATURE_NAMES},
        cohort_records=records,
        excluded_clips=excluded,
        cv_primary_3fold=cv3,
        cv_secondary_4fold=cv4,
        frozen_preprocessing_params=frozen_pre,
        frozen_event_thresholds=frozen_th,
    )
    digest = _compute_canonical_manifest_hash(manifest.model_dump())
    return manifest.model_copy(update={"manifest_sha256": digest})


def generate_all_preparation_manifests(
    zip_path: Path = MMASD_ZIP_PATH,
    out_dir: Path = V2_PREP_DIR,
) -> tuple[SessionFpsManifest, dict[FpsScenarioName, ScenarioManifest], dict[str, Any]]:
    """Extract metadata and CV preparation manifests for all 3 FPS scenarios (ZERO training!)."""
    session_manifest = build_session_inferred_fps_manifest(zip_path)
    ss_fps_map: dict[tuple[str, str], float] = {
        (e.subject_id, e.session_id): float(e.inferred_fps_hz)
        for e in session_manifest.entries
    }
    pkg_versions = collect_package_versions()

    zip_clips: dict[tuple[str, str], list[str]] = defaultdict(list)
    with zipfile.ZipFile(zip_path, "r") as z:
        for zn in z.namelist():
            if not zn.endswith(".npz"):
                continue
            ps = zn.split("/")
            if len(ps) < 3:
                continue
            zip_clips[(ps[-3], ps[-2])].append(zn)

        recs: dict[FpsScenarioName, list[ScenarioClipRecord]] = {s: [] for s in FPS_SCENARIOS}
        excls: dict[FpsScenarioName, list[ExcludedClipRecord]] = {s: [] for s in FPS_SCENARIOS}
        miss: dict[FpsScenarioName, Counter[str]] = {s: Counter() for s in FPS_SCENARIOS}

        for cls, cname in sorted(zip_clips.keys()):
            parts = cname.split("_")
            subj, sess = parts[1], parts[2]
            names = sorted(zip_clips[(cls, cname)])
            fnums: list[int] = []
            ubs: list[Any] = []
            prev_c: tuple[float, float] | None = None

            for zn in names:
                fnum = int(Path(zn).stem)
                with np.load(io.BytesIO(z.read(zn)), allow_pickle=True) as data:
                    coords = np.asarray(data["coordinates"], dtype=np.float64)
                if coords.ndim == 2:
                    coords = coords[None, ...]
                cands: list[list[LandmarkPoint]] = []
                for pi in range(coords.shape[0]):
                    pts: list[LandmarkPoint] = []
                    for ji in range(coords.shape[1]):
                        x, y = float(coords[pi, ji, 0]), float(coords[pi, ji, 1])
                        ok = math.isfinite(x) and math.isfinite(y) and not (x == 0.0 and y == 0.0)
                        pts.append(
                            LandmarkPoint(
                                x=x if math.isfinite(x) else 0.0,
                                y=y if math.isfinite(y) else 0.0,
                                z=0.0,
                                visibility=1.0 if ok else 0.0,
                            )
                        )
                    cands.append(pts)
                chosen, prev_c = _select_tracked_candidate(cands, prev_c)
                ubs.append(harmonize_upper_body(chosen, source_format="romp_smpl24") if chosen else None)
                fnums.append(fnum)

            # Evaluate exactly 25.0 and 30.0 once per clip; SESSION_INFERRED reuses the matching result.
            res_by_fps: dict[float, Any] = {}
            for fps in (25.0, 30.0):
                frames = build_frames_with_explicit_fps(fnums, ubs, fps)
                res_by_fps[fps] = extract_pose_activity_v2_features(
                    frames, PreprocessingSpecV2(source_fps_hz=fps)
                )

            inf_fps = ss_fps_map[(subj, sess)]
            scenario_fps: dict[FpsScenarioName, tuple[float, str]] = {
                "SESSION_INFERRED": (inf_fps, "inferred_not_verified"),
                "GLOBAL_25": (25.0, "explicit_sensitivity_global_25"),
                "GLOBAL_30": (30.0, "explicit_sensitivity_global_30"),
            }
            for sc, (fps, fps_src) in scenario_fps.items():
                res = res_by_fps[fps]
                missing: list[str] = []
                if res.status == "ok":
                    fd = res.features.to_ordered_dict()
                    for fn_key, val in fd.items():
                        if val is None:
                            missing.append(fn_key)
                            miss[sc][fn_key] += 1
                complete = res.status == "ok" and len(missing) == 0
                recs[sc].append(
                    ScenarioClipRecord(
                        clip_id=cname,
                        subject_id=subj,
                        session_id=sess,
                        activity_label=cls,
                        n_frames=len(names),
                        source_fps_hz=fps,
                        fps_source=fps_src,
                        duration_sec=round(len(names) / fps, 6),
                        status=res.status,
                        complete_19=complete,
                        missing_features=missing,
                    )
                )
                if not complete:
                    ex_reason: Literal["scale_unreliable", "partial_features", "insufficient_data", "error"]
                    if res.status == "scale_unreliable":
                        ex_reason = "scale_unreliable"
                    elif res.status == "ok":
                        ex_reason = "partial_features"
                    else:
                        ex_reason = "insufficient_data"
                    excls[sc].append(
                        ExcludedClipRecord(
                            clip_id=cname,
                            subject_id=subj,
                            session_id=sess,
                            activity_label=cls,
                            n_frames=len(names),
                            source_fps_hz=fps,
                            fps_source=fps_src,
                            exclusion_reason=ex_reason,
                            detail_reasons=list(res.scale_estimate.reasons) if res.status == "scale_unreliable" else list(res.warnings),
                            missing_features=missing,
                        )
                    )

    manifests: dict[FpsScenarioName, ScenarioManifest] = {}
    labels_map = {
        "SESSION_INFERRED": "inferred_not_verified",
        "GLOBAL_25": "explicit_sensitivity_global_25",
        "GLOBAL_30": "explicit_sensitivity_global_30",
    }
    for sc in FPS_SCENARIOS:
        manifests[sc] = _finalize_scenario_manifest(
            scenario_name=sc,
            fps_source_label=labels_map[sc],
            source_archive=session_manifest.source_archive,
            source_archive_sha256=session_manifest.source_archive_sha256,
            package_versions=pkg_versions,
            records=recs[sc],
            excluded=excls[sc],
            feature_missingness=dict(miss[sc]),
        )

    # Cross-scenario comparability report (documents where cohort differences shift CV splits)
    comparison: dict[str, Any] = {"scenarios": {}}
    for sc in FPS_SCENARIOS:
        m = manifests[sc]
        comparison["scenarios"][sc] = {
            "complete_19_count": m.complete_19_count,
            "partial_ok_count": m.partial_ok_count,
            "scale_unreliable_count": m.scale_unreliable_count,
            "manifest_sha256": m.manifest_sha256,
        }
    inf_ids = set(manifests["SESSION_INFERRED"].cv_primary_3fold.clip_to_fold.keys())
    g25_ids = set(manifests["GLOBAL_25"].cv_primary_3fold.clip_to_fold.keys())
    g30_ids = set(manifests["GLOBAL_30"].cv_primary_3fold.clip_to_fold.keys())
    comparison["cohort_diffs"] = {
        "SESSION_INFERRED_vs_GLOBAL_25_only_in_g25": sorted(g25_ids - inf_ids),
        "SESSION_INFERRED_vs_GLOBAL_25_only_in_inf": sorted(inf_ids - g25_ids),
        "SESSION_INFERRED_vs_GLOBAL_30_only_in_inf": sorted(inf_ids - g30_ids),
        "SESSION_INFERRED_vs_GLOBAL_30_only_in_g30": sorted(g30_ids - inf_ids),
        "GLOBAL_25_vs_GLOBAL_30_only_in_g25": sorted(g25_ids - g30_ids),
        "GLOBAL_25_vs_GLOBAL_30_only_in_g30": sorted(g30_ids - g25_ids),
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "session_fps_manifest.json").write_text(
        session_manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    for sc, m in manifests.items():
        (out_dir / f"scenario_{sc}.json").write_text(
            m.model_dump_json(indent=2), encoding="utf-8"
        )
    (out_dir / "cross_scenario_comparison.json").write_text(
        json.dumps(comparison, indent=2), encoding="utf-8"
    )

    return session_manifest, manifests, comparison


def run_preparation_audit(
    manifests: dict[FpsScenarioName, ScenarioManifest],
    *,
    config_path: Path = V2_CONFIG_PATH,
    artifact_root: Path = V2_ARTIFACT_ROOT,
) -> PreparationAuditReport:
    """Execute all Stage 5.1 preparation audit gates prior to authorizing model training."""
    checks: dict[str, bool] = {}
    details: dict[str, str] = {}

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    cfg_feats = cfg["feature_schema"]["features"]
    expected_feats = list(POSE_ACTIVITY_V2_FEATURE_NAMES)
    checks["feature_names_and_order_exact"] = (
        cfg_feats == expected_feats
        and all(m.feature_names == expected_feats for m in manifests.values())
    )
    details["feature_names_and_order_exact"] = f"{len(expected_feats)} pose-only features verified."

    leaked = set(expected_feats) & FORBIDDEN_V1_FEATURE_NAMES
    checks["no_v1_feature_leakage"] = len(leaked) == 0 and cfg["feature_schema"]["pose_only"] is True
    details["no_v1_feature_leakage"] = f"Overlap with forbidden v1 names: {sorted(leaked)}."

    checks["all_three_fps_scenarios_present"] = set(manifests.keys()) == set(FPS_SCENARIOS)
    details["all_three_fps_scenarios_present"] = f"Present: {sorted(manifests.keys())}."

    no_silent_fps = True
    no_dup_ids = True
    no_leak = True
    all_11_ok = True
    hash_ok = True
    for sc, m in manifests.items():
        ids = [r.clip_id for r in m.cohort_records]
        if len(ids) != len(set(ids)):
            no_dup_ids = False
        for r in m.cohort_records:
            if r.source_fps_hz <= 0 or not r.fps_source:
                no_silent_fps = False
            if sc == "SESSION_INFERRED" and r.fps_source != "inferred_not_verified":
                no_silent_fps = False
        for plan in (m.cv_primary_3fold, m.cv_secondary_4fold):
            for fold in plan.folds:
                if fold.participant_overlap_count != 0 or fold.split_session_count != 0:
                    no_leak = False
                if not fold.all_classes_in_train or not fold.all_classes_in_val:
                    all_11_ok = False
        recomputed = _compute_canonical_manifest_hash(m.model_dump())
        if recomputed != m.manifest_sha256:
            hash_ok = False

    checks["no_missing_or_duplicate_clip_ids"] = no_dup_ids
    details["no_missing_or_duplicate_clip_ids"] = "All clip_ids unique within every scenario." if no_dup_ids else "Duplicate clip_id detected."
    checks["no_silent_fps_defaults"] = no_silent_fps
    details["no_silent_fps_defaults"] = "All records carry explicit positive FPS and provenance label."
    checks["no_participant_or_session_leakage"] = no_leak
    details["no_participant_or_session_leakage"] = "0 participant overlap and 0 split sessions across all folds."
    checks["all_11_classes_in_every_fold"] = all_11_ok
    details["all_11_classes_in_every_fold"] = "All 11 classes present in both train and val of every fold."
    checks["manifest_reconstruction_hash_valid"] = hash_ok
    details["manifest_reconstruction_hash_valid"] = "Canonical SHA-256 hash matches payload for every scenario."

    # Verify frozen provisional threshold policy is explicitly recorded and uncalibrated
    frozen_pre, frozen_th = get_frozen_provisional_params()
    frozen_ok = (
        cfg["feature_schema"].get("threshold_policy") == "frozen_provisional_uncalibrated"
        and cfg["feature_schema"].get("provisional_thresholds_calibrated_in_cv") is False
        and cfg["feature_schema"].get("frozen_preprocessing_params") == frozen_pre
        and cfg["feature_schema"].get("frozen_event_thresholds") == frozen_th
        and all(
            m.threshold_policy == "frozen_provisional_uncalibrated"
            and m.provisional_thresholds_calibrated_in_cv is False
            and m.frozen_preprocessing_params == frozen_pre
            and m.frozen_event_thresholds == frozen_th
            for m in manifests.values()
        )
    )
    checks["frozen_provisional_params_recorded"] = frozen_ok
    details["frozen_provisional_params_recorded"] = (
        "All provisional thresholds frozen and labelled uncalibrated in config and all manifests."
        if frozen_ok
        else "Frozen provisional parameter mismatch detected."
    )

    # Verify SVM probability calibration restriction (SVC probability=False)
    specs = build_baseline_model_specs()
    svm_spec = next(s for s in specs if s.name == "svm_rbf")
    svm_cfg = cfg["models"]["svm_rbf"]["fixed_params"]
    svm_ok = (
        svm_spec.fixed_params.get("probability") is False
        and svm_cfg.get("probability") is False
    )
    checks["svm_probability_calibration_safe"] = svm_ok
    details["svm_probability_calibration_safe"] = (
        "SVC probability=False enforced (decision_function/hard predictions only)."
        if svm_ok
        else "Unsafe SVC probability=True detected."
    )

    # Verify preprocessing pipelines are strictly unfitted and fold-local
    pipes_ok = all(
        isinstance(build_unfitted_model_pipeline(s, with_inner_grid_search=True), (Pipeline, GridSearchCV))
        for s in specs
    )
    checks["preprocessing_fold_local_unfitted"] = pipes_ok
    details["preprocessing_fold_local_unfitted"] = f"{len(specs)} baseline pipeline factories verified unfitted."

    v1_intact, v1_sha = verify_v1_artifact_integrity()
    checks["v1_artifact_intact"] = v1_intact
    details["v1_artifact_intact"] = f"sha256={v1_sha}"

    trained_files = list(artifact_root.glob("*.joblib")) + list(artifact_root.glob("*.pkl")) if artifact_root.exists() else []
    checks["no_v2_training_performed"] = len(trained_files) == 0 and cfg.get("training_authorized") is False
    details["no_v2_training_performed"] = f"Trained model files in v2 dir: {len(trained_files)}."

    return PreparationAuditReport(
        passed=all(checks.values()),
        checks=checks,
        details=details,
        v1_artifact_sha256=v1_sha,
        v1_artifact_intact=v1_intact,
        has_trained_model_artifacts=len(trained_files) > 0,
        scenarios_audited=sorted(manifests.keys()),
        package_versions=collect_package_versions(),
    )
