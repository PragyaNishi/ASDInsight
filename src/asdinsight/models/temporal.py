"""Handcrafted temporal-summary and graph-summary sequence classifiers (scikit-learn proxies).

IMPORTANT: These classes are NOT trainable neural CNN+GRU or ST-GCN deep-learning
architectures. They compute fixed NumPy kinematic summaries (3-frame moving average,
EMA decay, or fixed normalized skeleton adjacency pooling) and fit scikit-learn
MLPClassifier / LogisticRegression heads. Legacy class names ``TemporalCnnGruClassifier``
and ``TemporalStGcnAttentionClassifier`` are retained solely as backward-compatible aliases.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Sequence
from typing import Literal

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from asdinsight.landmarks.skeleton import UPPER_BODY_JOINT_NAMES
from asdinsight.schemas import FrameLandmarks, NormalizedSampleRecord

# Canonical 9-joint undirected skeleton adjacency edges for ST-GCN spatial message passing:
# 0: head, 1: left_shoulder, 2: right_shoulder, 3: left_elbow, 4: right_elbow,
# 5: left_wrist, 6: right_wrist, 7: left_hip, 8: right_hip
_UPPER_BODY_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),
    (0, 2),
    (1, 2),
    (1, 3),
    (3, 5),
    (2, 4),
    (4, 6),
    (1, 7),
    (2, 8),
    (7, 8),
)


class OptionalDependencyError(ImportError):
    """Raised when an optional deep-learning backend (e.g., torch) is requested but not installed."""


def is_torch_available() -> bool:
    """Return True if PyTorch is installed in the current Python environment."""
    return importlib.util.find_spec("torch") is not None


def _build_normalized_adjacency(num_joints: int = 9) -> np.ndarray:
    """Symmetric normalized skeleton adjacency matrix D^(-1/2) (A + I) D^(-1/2)."""
    adj = np.eye(num_joints, dtype=np.float64)
    for u, v in _UPPER_BODY_EDGES:
        adj[u, v] = 1.0
        adj[v, u] = 1.0
    deg = np.sum(adj, axis=1)
    d_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(deg, 1e-8)))
    return d_inv_sqrt @ adj @ d_inv_sqrt


def frames_to_pose_tensor(
    frames: Sequence[FrameLandmarks],
    *,
    max_seq_len: int = 64,
) -> np.ndarray:
    """Convert normalized FrameLandmarks into a fixed-length tensor (T, 9, 3) [x, y, valid_mask]."""
    num_joints = len(UPPER_BODY_JOINT_NAMES)
    tensor = np.zeros((max_seq_len, num_joints, 3), dtype=np.float64)
    if not frames:
        return tensor

    if len(frames) > max_seq_len:
        indices = np.linspace(0, len(frames) - 1, max_seq_len).round().astype(int)
        selected = [frames[int(i)] for i in indices]
    else:
        selected = list(frames)

    for t_idx, frame in enumerate(selected):
        if frame.upper_body is None:
            continue
        for j_idx, j_name in enumerate(UPPER_BODY_JOINT_NAMES):
            pt = frame.upper_body.joints.get(j_name)
            if pt is not None and np.isfinite(pt.x) and np.isfinite(pt.y):
                tensor[t_idx, j_idx, 0] = float(pt.x)
                tensor[t_idx, j_idx, 1] = float(pt.y)
                tensor[t_idx, j_idx, 2] = 1.0
    return tensor


def records_to_pose_sequences(
    records: Sequence[NormalizedSampleRecord],
    *,
    max_seq_len: int = 64,
) -> np.ndarray:
    """Batch-convert NormalizedSampleRecords into pose tensor (N, T, 9, 3)."""
    if not records:
        return np.empty((0, max_seq_len, len(UPPER_BODY_JOINT_NAMES), 3), dtype=np.float64)
    return np.stack(
        [frames_to_pose_tensor(r.frames, max_seq_len=max_seq_len) for r in records],
        axis=0,
    )


def _compute_sample_class_weights(y: np.ndarray) -> np.ndarray:
    classes, counts = np.unique(y, return_counts=True)
    n = float(len(y))
    k = float(len(classes))
    weight_map = {cls: n / (k * float(cnt)) for cls, cnt in zip(classes, counts)}
    return np.asarray([weight_map[val] for val in y], dtype=np.float64)


class HandcraftedTemporalSummaryClassifier(BaseEstimator, ClassifierMixin):
    """Handcrafted temporal-summary proxy (fixed 3-frame conv + EMA + sklearn MLP/LogReg).

    NOTE: This is NOT a trainable neural CNN+GRU architecture.
    """

    is_deep_learning: bool = False
    architecture_description: str = (
        "Handcrafted NumPy temporal summary (fixed 3-frame moving average + fixed EMA decay) "
        "with scikit-learn MLPClassifier/LogisticRegression head — NOT a trainable CNN+GRU."
    )

    def __init__(
        self,
        *,
        backend: Literal["numpy_sklearn", "torch"] = "numpy_sklearn",
        random_seed: int = 42,
        hidden_dim: int = 32,
        ema_decay: float = 0.85,
    ) -> None:
        self.backend = backend
        self.random_seed = random_seed
        self.hidden_dim = hidden_dim
        self.ema_decay = ema_decay

    def _encode_sequences(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Extract multi-scale 1D temporal conv + gated EMA memory features + saliency diagnostics."""
        # X shape: (N, T, J, 3)
        n, t_len, j_len, _ = X.shape
        coords = X[:, :, :, :2]  # (N, T, J, 2)
        mask = X[:, :, :, 2]     # (N, T, J)

        vel = np.zeros_like(coords)
        if t_len >= 2:
            pair_mask = mask[:, 1:, :] * mask[:, :-1, :]
            vel[:, 1:, :, :] = (coords[:, 1:, :, :] - coords[:, :-1, :, :]) * pair_mask[:, :, :, None]

        # Local temporal smoothing (kernel=3 1D conv) + gated EMA state over speed per joint
        speed = np.linalg.norm(vel, axis=-1)  # (N, T, J)
        if t_len >= 3:
            conv3 = (speed[:, :-2, :] + speed[:, 1:-1, :] + speed[:, 2:, :]) / 3.0
            conv3_pad = np.pad(conv3, ((0, 0), (1, 1), (0, 0)), mode="edge")
        else:
            conv3_pad = speed

        # Gated recurrent EMA summary across time
        gru_state = np.zeros((n, j_len), dtype=np.float64)
        for t in range(t_len):
            gate = self.ema_decay * (0.5 + 0.5 * mask[:, t, :])
            gru_state = gate * gru_state + (1.0 - gate) * conv3_pad[:, t, :]

        mean_pos = np.sum(coords * mask[:, :, :, None], axis=1) / np.maximum(
            np.sum(mask, axis=1, keepdims=False)[:, :, None], 1.0
        )
        std_pos = np.sqrt(
            np.sum(((coords - mean_pos[:, None, :, :]) ** 2) * mask[:, :, :, None], axis=1)
            / np.maximum(np.sum(mask, axis=1, keepdims=False)[:, :, None], 1.0)
        )
        mean_speed = np.mean(conv3_pad, axis=1)  # (N, J)
        max_speed = np.max(conv3_pad, axis=1)    # (N, J)
        avail = np.mean(mask, axis=1)            # (N, J)

        # Concatenate 7 descriptors per joint -> (N, J * 7)
        feat_tensor = np.concatenate(
            [mean_pos, std_pos, mean_speed[:, :, None], max_speed[:, :, None], gru_state[:, :, None], avail[:, :, None]],
            axis=-1,
        )
        flat_features = feat_tensor.reshape(n, -1)
        frame_energy = np.mean(conv3_pad, axis=-1)  # (N, T)
        joint_energy = mean_speed + gru_state        # (N, J)
        return flat_features, frame_energy, joint_energy

    def fit(self, X: np.ndarray, y: np.ndarray) -> HandcraftedTemporalSummaryClassifier:
        if self.backend == "torch" and not is_torch_available():
            raise OptionalDependencyError(
                "PyTorch ('torch') is not installed in .venv. "
                "This module implements handcrafted NumPy/scikit-learn proxies only."
            )
        if self.backend == "torch":
            raise NotImplementedError(
                "A trainable PyTorch CNN+GRU model is not implemented in this phase; "
                "use backend='numpy_sklearn' for the handcrafted temporal-summary proxy."
            )

        y_arr = np.asarray(y, dtype=int)
        self.classes_ = np.unique(y_arr)
        feats, _, _ = self._encode_sequences(X)

        self._scaler = StandardScaler()
        x_scaled = self._scaler.fit_transform(feats)

        if len(self.classes_) < 2:
            self._constant_class = int(self.classes_[0])
            self._clf = None
            return self

        self._constant_class = None
        if len(y_arr) >= 12:
            self._clf = MLPClassifier(
                hidden_layer_sizes=(self.hidden_dim,),
                max_iter=300,
                alpha=1e-2,
                random_state=self.random_seed,
            )
            self._clf.fit(x_scaled, y_arr)
        else:
            self._clf = LogisticRegression(
                C=1.0,
                max_iter=500,
                class_weight="balanced",
                random_state=self.random_seed,
            )
            self._clf.fit(x_scaled, y_arr)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        feats, _, _ = self._encode_sequences(X)
        if getattr(self, "_constant_class", None) is not None or self._clf is None:
            prob_pos = np.full(len(X), 1.0 if self._constant_class == 1 else 0.0, dtype=np.float64)
            return np.column_stack([1.0 - prob_pos, prob_pos])
        x_scaled = self._scaler.transform(feats)
        return self._clf.predict_proba(x_scaled)

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        return (proba[:, 1] >= 0.5).astype(int)

    def compute_saliency(self, sequence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (joint_scores[9], temporal_saliency[T]) for a single sequence (T, 9, 3)."""
        _, frame_energy, joint_energy = self._encode_sequences(sequence[None, ...])
        j_scores = joint_energy[0]
        t_scores = frame_energy[0]
        if float(np.sum(j_scores)) > 0:
            j_scores = j_scores / float(np.sum(j_scores))
        if float(np.sum(t_scores)) > 0:
            t_scores = t_scores / float(np.sum(t_scores))
        return j_scores, t_scores


class HandcraftedGraphSummaryClassifier(BaseEstimator, ClassifierMixin):
    """Handcrafted skeleton-graph summary proxy (fixed adjacency pooling + sklearn LogReg).

    NOTE: This is NOT a trainable neural ST-GCN + Attention architecture.
    """

    is_deep_learning: bool = False
    architecture_description: str = (
        "Handcrafted NumPy fixed skeleton-adjacency projection + energy-gated pooling "
        "with scikit-learn LogisticRegression head — NOT a trainable ST-GCN/Attention network."
    )

    def __init__(
        self,
        *,
        backend: Literal["numpy_sklearn", "torch"] = "numpy_sklearn",
        random_seed: int = 42,
    ) -> None:
        self.backend = backend
        self.random_seed = random_seed

    def _graph_temporal_encode(
        self, X: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # Spatial graph convolution A_norm @ X_t over upper-body joints
        n, t_len, j_len, _ = X.shape
        adj_norm = _build_normalized_adjacency(j_len)
        coords = X[:, :, :, :2]  # (N, T, J, 2)
        mask = X[:, :, :, 2]

        # Graph message passing per frame
        masked_coords = coords * mask[:, :, :, None]
        gcn_feats = np.einsum("ij,ntjd->ntid", adj_norm, masked_coords)  # (N, T, J, 2)

        # Temporal difference on graph representations
        gcn_vel = np.zeros_like(gcn_feats)
        if t_len >= 2:
            pair_mask = mask[:, 1:, :] * mask[:, :-1, :]
            gcn_vel[:, 1:, :, :] = (gcn_feats[:, 1:, :, :] - gcn_feats[:, :-1, :, :]) * pair_mask[:, :, :, None]

        motion_mag = np.linalg.norm(gcn_vel, axis=-1)  # (N, T, J)
        frame_energy = np.mean(motion_mag, axis=-1)    # (N, T)

        # Energy-gated softmax temporal attention weights
        logits = frame_energy - np.max(frame_energy, axis=1, keepdims=True)
        exp_w = np.exp(logits * 3.0)
        attn_weights = exp_w / np.maximum(np.sum(exp_w, axis=1, keepdims=True), 1e-8)  # (N, T)

        attn_pooled_gcn = np.sum(gcn_feats * attn_weights[:, :, None, None], axis=1)  # (N, J, 2)
        attn_pooled_vel = np.sum(motion_mag * attn_weights[:, :, None], axis=1)        # (N, J)
        joint_energy = np.mean(motion_mag, axis=1) + attn_pooled_vel                    # (N, J)

        feat_tensor = np.concatenate(
            [attn_pooled_gcn, attn_pooled_vel[:, :, None], np.std(gcn_vel, axis=1)],
            axis=-1,
        )
        return feat_tensor.reshape(n, -1), attn_weights, joint_energy

    def fit(self, X: np.ndarray, y: np.ndarray) -> HandcraftedGraphSummaryClassifier:
        if self.backend == "torch" and not is_torch_available():
            raise OptionalDependencyError(
                "PyTorch ('torch') is not installed in .venv. "
                "This module implements handcrafted NumPy/scikit-learn proxies only."
            )
        if self.backend == "torch":
            raise NotImplementedError(
                "A trainable PyTorch ST-GCN/Attention model is not implemented in this phase; "
                "use backend='numpy_sklearn' for the handcrafted graph-summary proxy."
            )

        y_arr = np.asarray(y, dtype=int)
        self.classes_ = np.unique(y_arr)
        feats, _, _ = self._graph_temporal_encode(X)

        self._scaler = StandardScaler()
        x_scaled = self._scaler.fit_transform(feats)

        if len(self.classes_) < 2:
            self._constant_class = int(self.classes_[0])
            self._clf = None
            return self

        self._constant_class = None
        self._clf = LogisticRegression(
            C=1.0,
            max_iter=500,
            class_weight="balanced",
            random_state=self.random_seed,
        )
        sample_weights = _compute_sample_class_weights(y_arr)
        self._clf.fit(x_scaled, y_arr, sample_weight=sample_weights)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        feats, _, _ = self._graph_temporal_encode(X)
        if getattr(self, "_constant_class", None) is not None or self._clf is None:
            prob_pos = np.full(len(X), 1.0 if self._constant_class == 1 else 0.0, dtype=np.float64)
            return np.column_stack([1.0 - prob_pos, prob_pos])
        x_scaled = self._scaler.transform(feats)
        return self._clf.predict_proba(x_scaled)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    def compute_saliency(self, sequence: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return (joint_scores[9], temporal_attention[T]) for a single sequence (T, 9, 3)."""
        _, attn_weights, joint_energy = self._graph_temporal_encode(sequence[None, ...])
        j_scores = joint_energy[0]
        if float(np.sum(j_scores)) > 0:
            j_scores = j_scores / float(np.sum(j_scores))
        return j_scores, attn_weights[0]


# Backward-compatible aliases (explicitly documented as handcrafted sklearn proxies).
TemporalCnnGruClassifier = HandcraftedTemporalSummaryClassifier
TemporalStGcnAttentionClassifier = HandcraftedGraphSummaryClassifier
