"""Feature-based baseline estimators (Random Forest, SVM RBF, Logistic, GBDT) with class weighting."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from asdinsight.schemas import BehavioralFeatures, FeatureExtractionResult


class CalibrationSplitError(ValueError):
    """Raised when participant-grouped calibration cannot form leak-free valid folds."""

BaselineModelName = Literal[
    "logistic_regression",
    "random_forest",
    "svm_rbf",
    "extra_trees",
    "hist_gradient_boosting",
]

# Lower complexity rank = simpler/more parsimonious model for the 1-SE selection rule.
MODEL_COMPLEXITY_RANKS: dict[str, int] = {
    "logistic_regression": 1,
    "random_forest": 2,
    "extra_trees": 2,
    "svm_rbf": 3,
    "hist_gradient_boosting": 3,
    "temporal_cnn_gru": 4,
    "temporal_stgcn_attention": 5,
}


def extract_feature_matrix(
    items: Sequence[BehavioralFeatures | FeatureExtractionResult | dict[str, float | None]],
    feature_names: Sequence[str] | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Convert model-safe behavioral dicts (excluding exploratory domains) into a float64 matrix."""
    dicts: list[dict[str, float | None]] = []
    for item in items:
        if isinstance(item, FeatureExtractionResult):
            dicts.append(item.features.to_model_feature_dict())
        elif isinstance(item, BehavioralFeatures):
            dicts.append(item.to_model_feature_dict())
        else:
            # Filter out exploratory facial_affect keys defensively even for raw dicts.
            dicts.append(
                {k: v for k, v in item.items() if not str(k).startswith("facial_affect__")}
            )

    if feature_names is None:
        resolved_names = sorted({k for d in dicts for k in d.keys()})
    else:
        resolved_names = list(feature_names)

    if not dicts or not resolved_names:
        return np.empty((len(dicts), len(resolved_names)), dtype=np.float64), resolved_names

    matrix = np.full((len(dicts), len(resolved_names)), np.nan, dtype=np.float64)
    for row_idx, d in enumerate(dicts):
        for col_idx, name in enumerate(resolved_names):
            val = d.get(name)
            if val is not None and np.isfinite(val):
                matrix[row_idx, col_idx] = float(val)

    return matrix, resolved_names


def build_baseline_estimator(
    model_name: BaselineModelName,
    *,
    class_weight: Literal["balanced"] | None = "balanced",
    imputation_strategy: Literal["median", "mean"] = "median",
    random_seed: int = 42,
    calibrate: bool = False,
    calibration_method: Literal["sigmoid", "isotonic"] = "sigmoid",
    calibration_cv: int = 3,
) -> Pipeline | CalibratedClassifierCV:
    """Build a reproducible scikit-learn Pipeline (with optional probability calibration)."""
    imputer = SimpleImputer(strategy=imputation_strategy, keep_empty_features=True)

    if model_name == "logistic_regression":
        base_pipe = Pipeline(
            [
                ("imputer", imputer),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        max_iter=1000,
                        class_weight=class_weight,
                        random_state=random_seed,
                    ),
                ),
            ]
        )
    elif model_name == "random_forest":
        base_pipe = Pipeline(
            [
                ("imputer", imputer),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=100,
                        max_depth=6,
                        min_samples_leaf=2,
                        class_weight=class_weight,
                        random_state=random_seed,
                    ),
                ),
            ]
        )
    elif model_name == "extra_trees":
        base_pipe = Pipeline(
            [
                ("imputer", imputer),
                (
                    "clf",
                    ExtraTreesClassifier(
                        n_estimators=100,
                        max_depth=6,
                        min_samples_leaf=2,
                        class_weight=class_weight,
                        random_state=random_seed,
                    ),
                ),
            ]
        )
    elif model_name == "svm_rbf":
        base_pipe = Pipeline(
            [
                ("imputer", imputer),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        C=1.0,
                        gamma="scale",
                        probability=True,
                        class_weight=class_weight,
                        random_state=random_seed,
                    ),
                ),
            ]
        )
    elif model_name == "hist_gradient_boosting":
        base_pipe = Pipeline(
            [
                ("imputer", imputer),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=100,
                        max_depth=4,
                        min_samples_leaf=5,
                        class_weight=class_weight,
                        random_state=random_seed,
                    ),
                ),
            ]
        )
    else:
        raise ValueError(f"Unsupported baseline model name: {model_name}")

    if not calibrate:
        return base_pipe

    return CalibratedClassifierCV(
        estimator=base_pipe,
        method=calibration_method,
        cv=calibration_cv,
    )


def make_group_calibration_splits(
    groups: Sequence[str] | np.ndarray,
    y: Sequence[int] | np.ndarray,
    *,
    requested_cv: int = 3,
    random_seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Create strictly participant-grouped calibration folds (never random ungrouped splits)."""
    y_arr = np.asarray(y, dtype=int)
    g_arr = np.asarray([str(g) for g in groups], dtype=object)
    if len(y_arr) != len(g_arr) or len(y_arr) == 0:
        raise CalibrationSplitError("groups and y must have identical non-zero lengths.")

    unique_classes = np.unique(y_arr)
    if len(unique_classes) < 2:
        raise CalibrationSplitError("Calibration requires at least 2 classes in training participants.")

    subj_per_class = {
        int(cls): len(set(g_arr[y_arr == cls].tolist())) for cls in unique_classes
    }
    min_subjs = min(subj_per_class.values())
    if min_subjs < 2:
        raise CalibrationSplitError(
            f"Insufficient independent participants per class for grouped calibration: {subj_per_class}. "
            "Need at least 2 unique participants per class."
        )

    unique_subjects = sorted(set(g_arr.tolist()))
    effective_splits = min(max(2, requested_cv), len(unique_subjects), min_subjs)

    # Try sklearn StratifiedGroupKFold first; if small participant counts yield a single-class
    # fold, construct deterministic class-balanced subject-grouped folds (NEVER ungrouped).
    x_dummy = np.zeros((len(y_arr), 1), dtype=float)
    try:
        splitter = StratifiedGroupKFold(
            n_splits=effective_splits, shuffle=True, random_state=random_seed
        )
        raw_splits = list(splitter.split(x_dummy, y_arr, groups=g_arr))
    except ValueError:
        splitter_gkf = GroupKFold(n_splits=effective_splits)
        raw_splits = list(splitter_gkf.split(x_dummy, y_arr, groups=g_arr))

    valid_splits: list[tuple[np.ndarray, np.ndarray]] = []
    for tr_idx, va_idx in raw_splits:
        tr_subjs = set(g_arr[tr_idx].tolist())
        va_subjs = set(g_arr[va_idx].tolist())
        if tr_subjs & va_subjs:
            raise CalibrationSplitError(
                f"Participant overlap detected inside calibration split: {sorted(tr_subjs & va_subjs)}"
            )
        if len(np.unique(y_arr[tr_idx])) < 2 or len(np.unique(y_arr[va_idx])) < 2:
            continue
        valid_splits.append((tr_idx, va_idx))

    if len(valid_splits) < 2 and min_subjs >= effective_splits:
        rng = np.random.default_rng(random_seed)
        fold_subjects: list[set[str]] = [set() for _ in range(effective_splits)]
        for cls in sorted(unique_classes):
            cls_subjs = sorted(set(g_arr[y_arr == cls].tolist()))
            rng.shuffle(cls_subjs)
            for idx, sid in enumerate(cls_subjs):
                fold_subjects[idx % effective_splits].add(sid)

        rebuilt_splits: list[tuple[np.ndarray, np.ndarray]] = []
        for va_set in fold_subjects:
            va_idx = np.flatnonzero(np.isin(g_arr, list(va_set)))
            tr_idx = np.flatnonzero(~np.isin(g_arr, list(va_set)))
            if len(tr_idx) == 0 or len(va_idx) == 0:
                continue
            if set(g_arr[tr_idx].tolist()) & set(g_arr[va_idx].tolist()):
                raise CalibrationSplitError("Participant overlap detected in grouped calibration.")
            if len(np.unique(y_arr[tr_idx])) >= 2 and len(np.unique(y_arr[va_idx])) >= 2:
                rebuilt_splits.append((tr_idx, va_idx))
        valid_splits = rebuilt_splits

    if len(valid_splits) < 2:
        raise CalibrationSplitError(
            f"Could not form >=2 participant-grouped calibration folds with both classes present "
            f"(subjects per class={subj_per_class}, requested_cv={requested_cv})."
        )
    return valid_splits


class ParticipantGroupedCalibratedClassifier(BaseEstimator, ClassifierMixin):
    """Probability calibrator enforcing zero participant or augmented-copy leakage across folds."""

    is_participant_grouped: bool = True

    def __init__(
        self,
        estimator: Any,
        *,
        method: Literal["sigmoid", "isotonic"] = "sigmoid",
        cv: int = 3,
        random_seed: int = 42,
    ) -> None:
        self.estimator = estimator
        self.method = method
        self.cv = cv
        self.random_seed = random_seed

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        groups: Sequence[str] | np.ndarray,
        is_augmented: Sequence[bool] | np.ndarray | None = None,
    ) -> ParticipantGroupedCalibratedClassifier:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=int)
        g_arr = np.asarray([str(g) for g in groups], dtype=object)
        if is_augmented is None:
            aug_mask = np.zeros(len(y_arr), dtype=bool)
        else:
            aug_mask = np.asarray(is_augmented, dtype=bool)
        if len(X_arr) != len(y_arr) or len(y_arr) != len(g_arr) or len(aug_mask) != len(y_arr):
            raise CalibrationSplitError("X, y, groups, and is_augmented must share identical length.")

        orig_indices = np.flatnonzero(~aug_mask)
        if len(orig_indices) == 0:
            raise CalibrationSplitError("Calibration requires unaugmented participant samples.")

        # Build grouped splits strictly over UNAUGMENTED samples so copies never cross folds.
        orig_splits = make_group_calibration_splits(
            g_arr[orig_indices],
            y_arr[orig_indices],
            requested_cv=self.cv,
            random_seed=self.random_seed,
        )

        oof_scores: list[np.ndarray] = []
        oof_targets: list[np.ndarray] = []
        recorded_splits: list[tuple[list[str], list[str]]] = []

        for local_tr, local_va in orig_splits:
            va_idx = orig_indices[local_va]
            va_subjects = set(g_arr[va_idx].tolist())
            # Training rows = all rows (orig + augmented) whose subject_id is NOT in va_subjects.
            tr_idx = np.flatnonzero(~np.isin(g_arr, list(va_subjects)))
            tr_subjects = set(g_arr[tr_idx].tolist())
            if tr_subjects & va_subjects:
                raise CalibrationSplitError("Participant leakage detected during calibration fitting.")

            fold_est = clone(self.estimator)
            fold_est.fit(X_arr[tr_idx], y_arr[tr_idx])
            raw_va = predict_positive_proba(fold_est, X_arr[va_idx])
            oof_scores.append(raw_va)
            oof_targets.append(y_arr[va_idx])
            recorded_splits.append((sorted(tr_subjects), sorted(va_subjects)))

        cal_x = np.concatenate(oof_scores)
        cal_y = np.concatenate(oof_targets)
        self.classes_ = np.unique(y_arr)
        self.calibration_splits_ = recorded_splits

        if self.method == "isotonic":
            self._calibrator: Any = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            self._calibrator.fit(cal_x, cal_y)
        else:
            eps = 1e-6
            logits = np.log(np.clip(cal_x, eps, 1.0 - eps) / np.clip(1.0 - cal_x, eps, 1.0 - eps))
            self._calibrator = LogisticRegression(C=1.0, max_iter=1000, random_state=self.random_seed)
            self._calibrator.fit(logits.reshape(-1, 1), cal_y)

        # Refit final base estimator on all training rows (orig + train-only augmented copies).
        self.base_estimator_ = clone(self.estimator)
        self.base_estimator_.fit(X_arr, y_arr)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        raw_p = np.clip(predict_positive_proba(self.base_estimator_, X), 1e-6, 1.0 - 1e-6)
        if self.method == "isotonic":
            cal_p = np.clip(self._calibrator.predict(raw_p), 0.0, 1.0)
        else:
            logits = np.log(raw_p / (1.0 - raw_p))
            cal_p = np.clip(self._calibrator.predict_proba(logits.reshape(-1, 1))[:, 1], 0.0, 1.0)
        return np.column_stack([1.0 - cal_p, cal_p])

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def predict_positive_proba(estimator: object, X: np.ndarray) -> np.ndarray:
    """Safely extract positive-class probability scores in [0, 1]."""
    proba = estimator.predict_proba(X)  # type: ignore[attr-defined]
    if proba.ndim == 2 and proba.shape[1] >= 2:
        return np.asarray(proba[:, 1], dtype=np.float64)
    return np.asarray(proba[:, 0], dtype=np.float64)
