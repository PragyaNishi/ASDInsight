"""Feature-based baseline estimators (Random Forest, SVM RBF, Logistic, GBDT) with class weighting."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from asdinsight.schemas import BehavioralFeatures, FeatureExtractionResult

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


def predict_positive_proba(estimator: object, X: np.ndarray) -> np.ndarray:
    """Safely extract positive-class probability scores in [0, 1]."""
    proba = estimator.predict_proba(X)  # type: ignore[attr-defined]
    if proba.ndim == 2 and proba.shape[1] >= 2:
        return np.asarray(proba[:, 1], dtype=np.float64)
    return np.asarray(proba[:, 0], dtype=np.float64)
