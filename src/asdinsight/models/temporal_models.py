"""Compact, genuine NumPy neural sequence classifiers (GRU & Temporal 1D-CNN) for Task 4.

Why pure NumPy?
- PyTorch is NOT installed in this environment; these classes implement EXACT analytical
  backpropagation through time (GRU BPTT) and vectorized im2col 1D convolution backprop
  with AdamW, class-weighted cross-entropy, dropout, gradient clipping, training-only
  augmentation, and early stopping — zero proxy heads, zero new dependencies.
- Gradient accuracy is verified directly by finite-difference checks in `tests/test_temporal_models.py`.
- Offline, exploratory, NON-DIAGNOSTIC 11-class motor activity recognition research ONLY.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(shifted)
    return ex / np.sum(ex, axis=1, keepdims=True)


def _compute_class_weights(y: np.ndarray, num_classes: int) -> np.ndarray:
    counts = np.bincount(y.astype(np.int64), minlength=num_classes).astype(np.float64)
    n = float(len(y))
    w = np.where(counts > 0.0, n / (float(num_classes) * np.maximum(counts, 1.0)), 0.0)
    return w.astype(np.float64)


def _clip_grad_norm(grads: dict[str, np.ndarray], max_norm: float = 5.0) -> None:
    sq = sum(float(np.sum(g * g)) for g in grads.values())
    norm = math.sqrt(sq)
    if norm > max_norm and norm > 0.0:
        scale = max_norm / norm
        for k in grads:
            grads[k] *= scale


def _macro_f1_int(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    cm = np.bincount(y_true * num_classes + y_pred, minlength=num_classes * num_classes).reshape(
        num_classes, num_classes
    )
    tp = np.diag(cm).astype(np.float64)
    row = cm.sum(axis=1).astype(np.float64)
    col = cm.sum(axis=0).astype(np.float64)
    den = row + col
    f1 = np.where(den > 0.0, 2.0 * tp / np.where(den > 0.0, den, 1.0), 0.0)
    return float(f1.mean())


def augment_sequence_batch(
    X: np.ndarray,
    rng: np.random.Generator,
    *,
    noise_std: float = 0.02,
    max_shift: int = 3,
    scale_jitter: float = 0.05,
) -> np.ndarray:
    """Training-only augmentation on standardized sequence batch `(B, T, D)`."""
    out = X.copy()
    bsz, t_len, _ = out.shape
    if noise_std > 0.0:
        out += rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
    if scale_jitter > 0.0:
        scales = rng.uniform(1.0 - scale_jitter, 1.0 + scale_jitter, size=(bsz, 1, 1)).astype(np.float32)
        out *= scales
    if max_shift > 0 and t_len > 2 * max_shift:
        shifts = rng.integers(-max_shift, max_shift + 1, size=bsz)
        for i, sh in enumerate(shifts):
            if sh == 0:
                continue
            shifted = np.empty_like(out[i])
            if sh > 0:
                shifted[:sh] = out[i, 0]
                shifted[sh:] = out[i, :-sh]
            else:
                k = -int(sh)
                shifted[:-k] = out[i, k:]
                shifted[-k:] = out[i, -1]
            out[i] = shifted
    return out


class _AdamWState:
    def __init__(self, params: dict[str, np.ndarray], lr: float, weight_decay: float) -> None:
        self.lr = lr
        self.wd = weight_decay
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps = 1e-8
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: dict[str, np.ndarray], grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        bc1 = 1.0 - b1 ** self.t
        bc2 = 1.0 - b2 ** self.t
        for k in params:
            g = grads[k]
            self.m[k] = b1 * self.m[k] + (1.0 - b1) * g
            self.v[k] = b2 * self.v[k] + (1.0 - b2) * (g * g)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            # Decoupled weight decay on 2D+ weight tensors only (not biases)
            if params[k].ndim >= 2 and self.wd > 0.0:
                params[k] *= 1.0 - self.lr * self.wd
            params[k] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


@dataclass
class TrainHistory:
    epochs_run: int
    best_epoch: int
    best_val_macro_f1: float
    train_loss: list[float]
    train_macro_f1: list[float]
    val_loss: list[float]
    val_macro_f1: list[float]

    def to_dict(self) -> dict[str, Any]:
        return {
            "epochs_run": self.epochs_run,
            "best_epoch": self.best_epoch,
            "best_val_macro_f1": round(self.best_val_macro_f1, 4),
            "train_loss": [round(x, 5) for x in self.train_loss],
            "train_macro_f1": [round(x, 4) for x in self.train_macro_f1],
            "val_loss": [round(x, 5) for x in self.val_loss],
            "val_macro_f1": [round(x, 4) for x in self.val_macro_f1],
        }


class NumpyGRUClassifier:
    """Compact single-layer GRU + temporal mean pooling + linear head with exact BPTT."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        *,
        hidden_dim: int = 32,
        dropout: float = 0.25,
        lr: float = 3e-3,
        weight_decay: float = 1e-2,
        batch_size: int = 32,
        max_epochs: int = 60,
        patience: int = 12,
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.params: dict[str, np.ndarray] = {}
        self.history_: TrainHistory | None = None
        self._init_params(np.random.default_rng(self.seed))

    def _init_params(self, rng: np.random.Generator) -> None:
        d, h, k = self.input_dim, self.hidden_dim, self.num_classes
        sx = math.sqrt(2.0 / (d + h))
        sh = math.sqrt(2.0 / (h + h))
        so = math.sqrt(2.0 / (h + k))
        self.params = {
            "W_xz": rng.normal(0.0, sx, (d, h)),
            "W_hz": rng.normal(0.0, sh, (h, h)),
            "b_z": np.zeros(h),
            "W_xr": rng.normal(0.0, sx, (d, h)),
            "W_hr": rng.normal(0.0, sh, (h, h)),
            "b_r": np.zeros(h),
            "W_xn": rng.normal(0.0, sx, (d, h)),
            "W_hn": rng.normal(0.0, sh, (h, h)),
            "b_n": np.zeros(h),
            "W_o": rng.normal(0.0, so, (h, k)),
            "b_o": np.zeros(k),
        }

    def parameter_count(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def forward_loss_and_grads(
        self,
        X: np.ndarray,
        y: np.ndarray,
        class_weights: np.ndarray,
        *,
        training: bool = True,
        rng: np.random.Generator | None = None,
    ) -> tuple[float, np.ndarray, dict[str, np.ndarray]]:
        p = self.params
        X64 = np.asarray(X, dtype=np.float64)
        bsz, t_len, _ = X64.shape
        h_dim = self.hidden_dim

        hs = np.zeros((t_len + 1, bsz, h_dim), dtype=np.float64)
        zs = np.empty((t_len, bsz, h_dim), dtype=np.float64)
        rs = np.empty((t_len, bsz, h_dim), dtype=np.float64)
        ns = np.empty((t_len, bsz, h_dim), dtype=np.float64)
        rhs = np.empty((t_len, bsz, h_dim), dtype=np.float64)

        for t in range(t_len):
            xt = X64[:, t, :]
            hp = hs[t]
            zt = _sigmoid(xt @ p["W_xz"] + hp @ p["W_hz"] + p["b_z"])
            rt = _sigmoid(xt @ p["W_xr"] + hp @ p["W_hr"] + p["b_r"])
            rht = rt * hp
            nt = np.tanh(xt @ p["W_xn"] + rht @ p["W_hn"] + p["b_n"])
            ht = (1.0 - zt) * hp + zt * nt
            zs[t], rs[t], ns[t], rhs[t] = zt, rt, nt, rht
            hs[t + 1] = ht

        pool = hs[1:].mean(axis=0)  # (B, H)
        drop_mask = None
        if training and self.dropout > 0.0:
            gen = rng if rng is not None else np.random.default_rng(self.seed)
            keep = 1.0 - self.dropout
            drop_mask = (gen.random(pool.shape) < keep).astype(np.float64) / keep
            pool_d = pool * drop_mask
        else:
            pool_d = pool

        logits = pool_d @ p["W_o"] + p["b_o"]
        probs = _softmax(logits)
        sw = class_weights[y.astype(np.int64)]
        sw_sum = float(np.maximum(sw.sum(), 1e-12))
        log_p = -np.log(np.clip(probs[np.arange(bsz), y], 1e-12, 1.0))
        loss = float(np.sum(sw * log_p) / sw_sum)

        dlogits = probs.copy()
        dlogits[np.arange(bsz), y] -= 1.0
        dlogits *= (sw / sw_sum)[:, None]

        grads = {k: np.zeros_like(v) for k, v in p.items()}
        grads["W_o"] = pool_d.T @ dlogits
        grads["b_o"] = dlogits.sum(axis=0)
        dpool = dlogits @ p["W_o"].T
        if drop_mask is not None:
            dpool *= drop_mask
        dh_pool = dpool / float(t_len)

        dh_next = np.zeros((bsz, h_dim), dtype=np.float64)
        for t in range(t_len - 1, -1, -1):
            xt = X64[:, t, :]
            hp = hs[t]
            zt, rt, nt, rht = zs[t], rs[t], ns[t], rhs[t]
            dh = dh_next + dh_pool
            dn = dh * zt * (1.0 - nt * nt)
            dz = dh * (nt - hp) * zt * (1.0 - zt)
            drh = dn @ p["W_hn"].T
            dr = drh * hp * rt * (1.0 - rt)

            grads["W_xn"] += xt.T @ dn
            grads["W_hn"] += rht.T @ dn
            grads["b_n"] += dn.sum(axis=0)
            grads["W_xz"] += xt.T @ dz
            grads["W_hz"] += hp.T @ dz
            grads["b_z"] += dz.sum(axis=0)
            grads["W_xr"] += xt.T @ dr
            grads["W_hr"] += hp.T @ dr
            grads["b_r"] += dr.sum(axis=0)

            dh_next = dh * (1.0 - zt) + dz @ p["W_hz"].T + dr @ p["W_hr"].T + drh * rt

        return loss, probs, grads

    def predict_proba(self, X: np.ndarray, *, batch_size: int = 128) -> np.ndarray:
        p = self.params
        n = X.shape[0]
        out = np.empty((n, self.num_classes), dtype=np.float64)
        for i in range(0, n, batch_size):
            xb = np.asarray(X[i : i + batch_size], dtype=np.float64)
            bsz, t_len, _ = xb.shape
            h = np.zeros((bsz, self.hidden_dim), dtype=np.float64)
            acc = np.zeros_like(h)
            for t in range(t_len):
                xt = xb[:, t, :]
                zt = _sigmoid(xt @ p["W_xz"] + h @ p["W_hz"] + p["b_z"])
                rt = _sigmoid(xt @ p["W_xr"] + h @ p["W_hr"] + p["b_r"])
                nt = np.tanh(xt @ p["W_xn"] + (rt * h) @ p["W_hn"] + p["b_n"])
                h = (1.0 - zt) * h + zt * nt
                acc += h
            logits = (acc / float(t_len)) @ p["W_o"] + p["b_o"]
            out[i : i + bsz] = _softmax(logits)
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1).astype(np.int64)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> NumpyGRUClassifier:
        rng = np.random.default_rng(self.seed)
        self._init_params(rng)
        opt = _AdamWState(self.params, lr=self.lr, weight_decay=self.weight_decay)
        cw = _compute_class_weights(y_train, self.num_classes)

        best_val_f1 = -1.0
        best_epoch = 0
        best_params = {k: v.copy() for k, v in self.params.items()}
        no_imp = 0
        tr_losses, tr_f1s, va_losses, va_f1s = [], [], [], []
        n_tr = len(X_train)

        for epoch in range(1, self.max_epochs + 1):
            perm = rng.permutation(n_tr)
            ep_loss = 0.0
            ep_n = 0
            for i in range(0, n_tr, self.batch_size):
                idx = perm[i : i + self.batch_size]
                xb = X_train[idx]
                if self.augment:
                    xb = augment_sequence_batch(xb, rng)
                loss, _, grads = self.forward_loss_and_grads(xb, y_train[idx], cw, training=True, rng=rng)
                _clip_grad_norm(grads, 5.0)
                opt.step(self.params, grads)
                ep_loss += loss * len(idx)
                ep_n += len(idx)

            tr_probs = self.predict_proba(X_train)
            tr_pred = np.argmax(tr_probs, axis=1)
            tr_f1 = _macro_f1_int(y_train, tr_pred, self.num_classes)
            va_probs = self.predict_proba(X_val)
            va_pred = np.argmax(va_probs, axis=1)
            va_f1 = _macro_f1_int(y_val, va_pred, self.num_classes)
            v_sw = cw[y_val.astype(np.int64)]
            va_loss = float(
                np.sum(v_sw * (-np.log(np.clip(va_probs[np.arange(len(y_val)), y_val], 1e-12, 1.0))))
                / np.maximum(v_sw.sum(), 1e-12)
            )

            tr_losses.append(ep_loss / max(ep_n, 1))
            tr_f1s.append(tr_f1)
            va_losses.append(va_loss)
            va_f1s.append(va_f1)

            if va_f1 > best_val_f1 + 1e-4:
                best_val_f1 = va_f1
                best_epoch = epoch
                best_params = {k: v.copy() for k, v in self.params.items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= self.patience:
                    break

        self.params = best_params
        self.history_ = TrainHistory(len(tr_losses), best_epoch, best_val_f1, tr_losses, tr_f1s, va_losses, va_f1s)
        return self

    def save(self, path: Path) -> None:
        np.savez_compressed(path, **self.params)

    def load(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as d:
            self.params = {k: np.asarray(d[k], dtype=np.float64) for k in d.files}


def _im2col_1d(X: np.ndarray, k: int, dilation: int) -> tuple[np.ndarray, int]:
    """Extract padded 1D sliding patches from `(B, T, C)` -> `(B, T, k*C)`."""
    bsz, t_len, ch = X.shape
    pad = dilation * (k // 2)
    padded = np.pad(X, ((0, 0), (pad, pad), (0, 0)), mode="constant")
    cols = np.empty((bsz, t_len, k * ch), dtype=X.dtype)
    for j in range(k):
        start = j * dilation
        cols[:, :, j * ch : (j + 1) * ch] = padded[:, start : start + t_len, :]
    return cols, pad


def _col2im_1d(dcols: np.ndarray, t_len: int, ch: int, k: int, dilation: int) -> np.ndarray:
    bsz = dcols.shape[0]
    pad = dilation * (k // 2)
    dpadded = np.zeros((bsz, t_len + 2 * pad, ch), dtype=dcols.dtype)
    for j in range(k):
        start = j * dilation
        dpadded[:, start : start + t_len, :] += dcols[:, :, j * ch : (j + 1) * ch]
    if pad == 0:
        return dpadded
    return dpadded[:, pad:-pad, :]


class NumpyTemporalCNNClassifier:
    """Compact 2-layer dilated 1D Temporal CNN + GlobalAvgPool + linear head (exact backprop)."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        *,
        channels: int = 32,
        kernel_size: int = 5,
        dropout: float = 0.25,
        lr: float = 3e-3,
        weight_decay: float = 1e-2,
        batch_size: int = 32,
        max_epochs: int = 60,
        patience: int = 12,
        augment: bool = True,
        seed: int = 42,
    ) -> None:
        self.input_dim = int(input_dim)
        self.num_classes = int(num_classes)
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.augment = bool(augment)
        self.seed = int(seed)
        self.params: dict[str, np.ndarray] = {}
        self.history_: TrainHistory | None = None
        self._init_params(np.random.default_rng(self.seed))

    def _init_params(self, rng: np.random.Generator) -> None:
        d, c, k, ncls = self.input_dim, self.channels, self.kernel_size, self.num_classes
        self.params = {
            "W1": rng.normal(0.0, math.sqrt(2.0 / (k * d)), (k * d, c)),
            "b1": np.zeros(c),
            "W2": rng.normal(0.0, math.sqrt(2.0 / (k * c)), (k * c, c)),
            "b2": np.zeros(c),
            "W_o": rng.normal(0.0, math.sqrt(2.0 / (c + ncls)), (c, ncls)),
            "b_o": np.zeros(ncls),
        }

    def parameter_count(self) -> int:
        return int(sum(v.size for v in self.params.values()))

    def forward_loss_and_grads(
        self,
        X: np.ndarray,
        y: np.ndarray,
        class_weights: np.ndarray,
        *,
        training: bool = True,
        rng: np.random.Generator | None = None,
    ) -> tuple[float, np.ndarray, dict[str, np.ndarray]]:
        p = self.params
        k = self.kernel_size
        X64 = np.asarray(X, dtype=np.float64)
        bsz, t_len, d_in = X64.shape

        col1, _ = _im2col_1d(X64, k, dilation=1)
        z1 = col1 @ p["W1"] + p["b1"]
        a1 = np.maximum(z1, 0.0)
        drop_mask = None
        if training and self.dropout > 0.0:
            gen = rng if rng is not None else np.random.default_rng(self.seed)
            keep = 1.0 - self.dropout
            drop_mask = (gen.random(a1.shape) < keep).astype(np.float64) / keep
            a1_d = a1 * drop_mask
        else:
            a1_d = a1

        col2, _ = _im2col_1d(a1_d, k, dilation=2)
        z2 = col2 @ p["W2"] + p["b2"]
        a2 = np.maximum(z2, 0.0)
        pool = a2.mean(axis=1)  # (B, C)

        logits = pool @ p["W_o"] + p["b_o"]
        probs = _softmax(logits)
        sw = class_weights[y.astype(np.int64)]
        sw_sum = float(np.maximum(sw.sum(), 1e-12))
        loss = float(np.sum(sw * (-np.log(np.clip(probs[np.arange(bsz), y], 1e-12, 1.0)))) / sw_sum)

        dlogits = probs.copy()
        dlogits[np.arange(bsz), y] -= 1.0
        dlogits *= (sw / sw_sum)[:, None]

        grads: dict[str, np.ndarray] = {}
        grads["W_o"] = pool.T @ dlogits
        grads["b_o"] = dlogits.sum(axis=0)
        dpool = dlogits @ p["W_o"].T
        da2 = np.broadcast_to((dpool / float(t_len))[:, None, :], a2.shape).copy()
        dz2 = da2 * (z2 > 0.0)

        grads["W2"] = col2.reshape(-1, col2.shape[-1]).T @ dz2.reshape(-1, self.channels)
        grads["b2"] = dz2.sum(axis=(0, 1))
        dcol2 = dz2 @ p["W2"].T
        da1_d = _col2im_1d(dcol2, t_len, self.channels, k, dilation=2)
        da1 = da1_d * drop_mask if drop_mask is not None else da1_d
        dz1 = da1 * (z1 > 0.0)

        grads["W1"] = col1.reshape(-1, col1.shape[-1]).T @ dz1.reshape(-1, self.channels)
        grads["b1"] = dz1.sum(axis=(0, 1))
        return loss, probs, grads

    def predict_proba(self, X: np.ndarray, *, batch_size: int = 128) -> np.ndarray:
        p = self.params
        k = self.kernel_size
        n = X.shape[0]
        out = np.empty((n, self.num_classes), dtype=np.float64)
        for i in range(0, n, batch_size):
            xb = np.asarray(X[i : i + batch_size], dtype=np.float64)
            col1, _ = _im2col_1d(xb, k, dilation=1)
            a1 = np.maximum(col1 @ p["W1"] + p["b1"], 0.0)
            col2, _ = _im2col_1d(a1, k, dilation=2)
            a2 = np.maximum(col2 @ p["W2"] + p["b2"], 0.0)
            logits = a2.mean(axis=1) @ p["W_o"] + p["b_o"]
            out[i : i + xb.shape[0]] = _softmax(logits)
        return out

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1).astype(np.int64)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> NumpyTemporalCNNClassifier:
        rng = np.random.default_rng(self.seed)
        self._init_params(rng)
        opt = _AdamWState(self.params, lr=self.lr, weight_decay=self.weight_decay)
        cw = _compute_class_weights(y_train, self.num_classes)

        best_val_f1 = -1.0
        best_epoch = 0
        best_params = {k: v.copy() for k, v in self.params.items()}
        no_imp = 0
        tr_losses, tr_f1s, va_losses, va_f1s = [], [], [], []
        n_tr = len(X_train)

        for epoch in range(1, self.max_epochs + 1):
            perm = rng.permutation(n_tr)
            ep_loss = 0.0
            ep_n = 0
            for i in range(0, n_tr, self.batch_size):
                idx = perm[i : i + self.batch_size]
                xb = X_train[idx]
                if self.augment:
                    xb = augment_sequence_batch(xb, rng)
                loss, _, grads = self.forward_loss_and_grads(xb, y_train[idx], cw, training=True, rng=rng)
                _clip_grad_norm(grads, 5.0)
                opt.step(self.params, grads)
                ep_loss += loss * len(idx)
                ep_n += len(idx)

            tr_probs = self.predict_proba(X_train)
            tr_f1 = _macro_f1_int(y_train, np.argmax(tr_probs, axis=1), self.num_classes)
            va_probs = self.predict_proba(X_val)
            va_f1 = _macro_f1_int(y_val, np.argmax(va_probs, axis=1), self.num_classes)
            v_sw = cw[y_val.astype(np.int64)]
            va_loss = float(
                np.sum(v_sw * (-np.log(np.clip(va_probs[np.arange(len(y_val)), y_val], 1e-12, 1.0))))
                / np.maximum(v_sw.sum(), 1e-12)
            )
            tr_losses.append(ep_loss / max(ep_n, 1))
            tr_f1s.append(tr_f1)
            va_losses.append(va_loss)
            va_f1s.append(va_f1)

            if va_f1 > best_val_f1 + 1e-4:
                best_val_f1 = va_f1
                best_epoch = epoch
                best_params = {k: v.copy() for k, v in self.params.items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= self.patience:
                    break

        self.params = best_params
        self.history_ = TrainHistory(len(tr_losses), best_epoch, best_val_f1, tr_losses, tr_f1s, va_losses, va_f1s)
        return self

    def save(self, path: Path) -> None:
        np.savez_compressed(path, **self.params)

    def load(self, path: Path) -> None:
        with np.load(path, allow_pickle=False) as d:
            self.params = {k: np.asarray(d[k], dtype=np.float64) for k in d.files}
