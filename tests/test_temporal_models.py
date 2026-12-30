"""Unit tests for Task 4 NumPy GRU & Temporal 1D-CNN classifiers (gradient checks & mechanics).

NOTE: Synthetic arrays ONLY — never training evidence.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from asdinsight.models.temporal_models import (
    NumpyGRUClassifier,
    NumpyTemporalCNNClassifier,
    _compute_class_weights,
    augment_sequence_batch,
)


def _finite_diff_check(model, X: np.ndarray, y: np.ndarray, param_name: str, idx: tuple[int, ...], eps: float = 1e-5) -> float:
    cw = _compute_class_weights(y, model.num_classes)
    _, _, grads = model.forward_loss_and_grads(X, y, cw, training=False)
    ana = float(grads[param_name][idx])
    orig = float(model.params[param_name][idx])
    model.params[param_name][idx] = orig + eps
    lp, _, _ = model.forward_loss_and_grads(X, y, cw, training=False)
    model.params[param_name][idx] = orig - eps
    lm, _, _ = model.forward_loss_and_grads(X, y, cw, training=False)
    model.params[param_name][idx] = orig
    num = (lp - lm) / (2.0 * eps)
    return abs(ana - num) / max(1.0, abs(ana), abs(num))


def test_gru_bptt_gradient_check_and_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    X = rng.normal(size=(4, 6, 5)).astype(np.float32)
    y = np.array([0, 1, 2, 0], dtype=np.int64)
    m = NumpyGRUClassifier(input_dim=5, num_classes=3, hidden_dim=4, dropout=0.0, seed=11)
    for name, idx in (("W_xz", (1, 2)), ("W_hz", (0, 3)), ("W_hr", (2, 1)), ("W_hn", (1, 0)), ("b_n", (2,)), ("W_o", (3, 1))):
        err = _finite_diff_check(m, X, y, name, idx)
        assert err < 1e-5, f"GRU grad mismatch for {name}{idx}: rel_err={err}"

    p_before = m.predict_proba(X)
    fp = tmp_path / "gru_weights.npz"
    m.save(fp)
    m2 = NumpyGRUClassifier(input_dim=5, num_classes=3, hidden_dim=4, dropout=0.0, seed=99)
    m2.load(fp)
    assert np.allclose(p_before, m2.predict_proba(X), atol=1e-12)


def test_tcn_conv1d_gradient_check_and_roundtrip(tmp_path: Path) -> None:
    rng = np.random.default_rng(13)
    X = rng.normal(size=(4, 9, 4)).astype(np.float32)
    y = np.array([0, 1, 2, 1], dtype=np.int64)
    m = NumpyTemporalCNNClassifier(input_dim=4, num_classes=3, channels=5, kernel_size=3, dropout=0.0, seed=5)
    for name, idx in (("W1", (2, 1)), ("b1", (3,)), ("W2", (4, 2)), ("b2", (0,)), ("W_o", (2, 1)), ("b_o", (2,))):
        err = _finite_diff_check(m, X, y, name, idx)
        assert err < 1e-5, f"TCN grad mismatch for {name}{idx}: rel_err={err}"

    p_before = m.predict_proba(X)
    fp = tmp_path / "tcn_weights.npz"
    m.save(fp)
    m2 = NumpyTemporalCNNClassifier(input_dim=4, num_classes=3, channels=5, kernel_size=3, dropout=0.0, seed=99)
    m2.load(fp)
    assert np.allclose(p_before, m2.predict_proba(X), atol=1e-12)


def test_gru_and_tcn_fit_with_early_stopping_and_augmentation() -> None:
    rng = np.random.default_rng(21)
    # Linearly separable synthetic temporal pattern
    X = rng.normal(0.0, 0.2, size=(24, 12, 4)).astype(np.float32)
    y = np.array([0, 1] * 12, dtype=np.int64)
    X[y == 1, 6:, 0] += 2.0
    X_aug = augment_sequence_batch(X, np.random.default_rng(0))
    assert X_aug.shape == X.shape and not np.array_equal(X_aug, X)

    gru = NumpyGRUClassifier(4, 2, hidden_dim=8, max_epochs=25, patience=8, batch_size=8, seed=42)
    gru.fit(X[:16], y[:16], X[16:], y[16:])
    assert gru.history_ is not None and gru.history_.epochs_run >= 1
    assert gru.predict_proba(X[16:]).shape == (8, 2)

    tcn = NumpyTemporalCNNClassifier(4, 2, channels=8, kernel_size=3, max_epochs=25, patience=8, batch_size=8, seed=42)
    tcn.fit(X[:16], y[:16], X[16:], y[16:])
    assert tcn.history_ is not None and tcn.history_.epochs_run >= 1
    assert tcn.predict_proba(X[16:]).shape == (8, 2)
