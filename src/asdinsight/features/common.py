"""Shared gap-aware time-series, resampling, and geometry helpers for feature extraction."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from asdinsight.schemas import LandmarkPoint


@dataclass(frozen=True)
class ContiguousSegment:
    """Gap-free time-series segment with strictly increasing timestamps."""

    timestamps: np.ndarray  # shape (N,)
    values: np.ndarray      # shape (N, D)


def landmark_distance_2d(a: LandmarkPoint, b: LandmarkPoint) -> float:
    """Euclidean 2D distance between two landmarks."""
    return math.hypot(a.x - b.x, a.y - b.y)


def safe_mean(values: Sequence[float]) -> float | None:
    """Return finite arithmetic mean or None if empty."""
    finite = [float(v) for v in values if math.isfinite(v)]
    if not finite:
        return None
    return float(sum(finite) / len(finite))


def safe_std(values: Sequence[float]) -> float | None:
    """Return finite population standard deviation or None if fewer than 2 samples."""
    finite = [float(v) for v in values if math.isfinite(v)]
    if len(finite) < 2:
        return None
    return float(np.std(np.asarray(finite, dtype=np.float64), ddof=0))


def safe_variance(values: Sequence[float]) -> float | None:
    """Return finite population variance or None if fewer than 2 samples."""
    finite = [float(v) for v in values if math.isfinite(v)]
    if len(finite) < 2:
        return None
    return float(np.var(np.asarray(finite, dtype=np.float64), ddof=0))


def safe_range(values: Sequence[float]) -> float | None:
    """Return max - min or None if empty."""
    finite = [float(v) for v in values if math.isfinite(v)]
    if not finite:
        return None
    return float(max(finite) - min(finite))


def split_contiguous_segments(
    timestamps: Sequence[float],
    values: Sequence[Sequence[float] | float | None],
    max_gap_sec: float,
) -> list[ContiguousSegment]:
    """Split a time series into contiguous valid segments without bridging missing gaps."""
    if len(timestamps) != len(values) or not timestamps:
        return []

    segments: list[ContiguousSegment] = []
    cur_t: list[float] = []
    cur_v: list[list[float]] = []

    def _flush() -> None:
        if cur_t:
            segments.append(
                ContiguousSegment(
                    timestamps=np.asarray(cur_t, dtype=np.float64),
                    values=np.asarray(cur_v, dtype=np.float64),
                )
            )
            cur_t.clear()
            cur_v.clear()

    for t, raw_val in zip(timestamps, values):
        if not math.isfinite(t) or raw_val is None:
            _flush()
            continue

        vec = [float(raw_val)] if isinstance(raw_val, (int, float)) else [float(x) for x in raw_val]
        if not vec or not all(math.isfinite(x) for x in vec):
            _flush()
            continue

        if cur_t:
            dt = t - cur_t[-1]
            if dt <= 0.0 or dt > max_gap_sec:
                _flush()

        cur_t.append(float(t))
        cur_v.append(vec)

    _flush()
    return segments


def compute_segment_squared_velocities(segment: ContiguousSegment) -> np.ndarray:
    """Compute instantaneous squared speed ||dx/dt||^2 within a gap-free segment."""
    if len(segment.timestamps) < 2:
        return np.empty(0, dtype=np.float64)
    dt = np.diff(segment.timestamps)
    valid_mask = dt > 1e-9
    if not np.any(valid_mask):
        return np.empty(0, dtype=np.float64)
    diffs = np.diff(segment.values, axis=0)[valid_mask]
    vel = diffs / dt[valid_mask, None]
    return np.sum(vel ** 2, axis=1)


def resample_segment_uniform(
    segment: ContiguousSegment,
    target_fs: float | None = None,
) -> tuple[np.ndarray, float] | None:
    """Resample a contiguous segment onto a uniform grid for FFT and autocorrelation."""
    if len(segment.timestamps) < 3:
        return None

    t = segment.timestamps
    duration = float(t[-1] - t[0])
    if duration <= 1e-9:
        return None

    if target_fs is None:
        dts = np.diff(t)
        pos_dts = dts[dts > 1e-9]
        if pos_dts.size == 0:
            return None
        median_dt = float(np.median(pos_dts))
        fs = 1.0 / median_dt
    else:
        fs = float(target_fs)

    n_samples = int(round(duration * fs)) + 1
    if n_samples < 3:
        return None

    t_grid = np.linspace(t[0], t[-1], n_samples, dtype=np.float64)
    actual_dt = duration / float(n_samples - 1)
    actual_fs = 1.0 / actual_dt

    dim = segment.values.shape[1]
    resampled = np.empty((n_samples, dim), dtype=np.float64)
    for col in range(dim):
        resampled[:, col] = np.interp(t_grid, t, segment.values[:, col])

    return resampled, actual_fs
