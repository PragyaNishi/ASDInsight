"""Focused unit tests for Task 18 targeted optimization helpers (CI-safe, synthetic only)."""

from __future__ import annotations

import numpy as np

from asdinsight.models.task18_targeted_optimization import (
    CollinearityPruner,
    _tempered_class_weights,
    extract_sac_dr_refinement_features,
)


def test_collinearity_pruner_drops_constants_and_duplicates_train_only() -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(size=(80, 1))
    indep = rng.normal(size=(80, 1))
    const = np.ones((80, 1))
    X_tr = np.hstack([base, base * 2.0 + 1e-6 * rng.normal(size=(80, 1)), indep, const])
    pruner = CollinearityPruner(threshold=0.95).fit(X_tr)
    Xt = pruner.transform(X_tr)
    assert Xt.shape == (80, 2)
    # Test transform reuses training mask even if test columns differ
    X_te = np.ones((10, 4))
    assert pruner.transform(X_te).shape == (10, 2)


def test_tempered_class_weights_compress_majority_minority_ratio() -> None:
    y = np.array([0] * 500 + [1] * 100)
    full = _tempered_class_weights(y, 1.0)
    assert full == "balanced"
    sqrt_w = _tempered_class_weights(y, 0.5)
    assert isinstance(sqrt_w, dict)
    ratio = sqrt_w[1] / sqrt_w[0]
    assert np.isclose(ratio, np.sqrt(5.0), rtol=1e-4)
    assert _tempered_class_weights(y, None) is None


def test_sac_dr_refinement_features_deterministic_and_finite() -> None:
    rng = np.random.default_rng(13)
    data = {
        "coords_xy": rng.normal(size=(6, 64, 15, 2)),
        "angles_norm": rng.uniform(0.2, 0.9, size=(6, 64, 8)),
    }
    f1, names = extract_sac_dr_refinement_features(data)
    f2, _ = extract_sac_dr_refinement_features(data)
    assert f1.shape == (6, 12)
    assert len(names) == 12
    assert np.all(np.isfinite(f1))
    assert np.array_equal(f1, f2)
