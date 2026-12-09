"""Repetitive movement indicators: spectral peak ratio, autocorrelation period, movement energy."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from asdinsight.config import FeatureConfig
from asdinsight.features.common import (
    ContiguousSegment,
    compute_segment_squared_velocities,
    resample_segment_uniform,
    safe_mean,
    split_contiguous_segments,
)
from asdinsight.schemas import FrameLandmarks, UpperBodyJointName


@dataclass(frozen=True)
class _JointMotionStats:
    energy: float | None
    spectral_peak_ratio: float | None
    dominant_freq_hz: float | None
    autocorr_period_sec: float | None
    autocorr_peak_strength: float | None


def _compute_segment_spectrum(
    resampled: np.ndarray,
    fs: float,
    min_freq_hz: float,
    max_freq_hz: float,
) -> tuple[float, float] | None:
    """Compute spectral peak ratio inside [min_freq_hz, max_freq_hz] and dominant frequency."""
    n = resampled.shape[0]
    if n < 4 or fs <= 0.0:
        return None

    centered = resampled - np.mean(resampled, axis=0, keepdims=True)
    if float(np.sum(centered ** 2)) < 1e-12:
        return 0.0, None  # type: ignore[return-value]

    window = np.hanning(n)[:, None]
    windowed = centered * window
    fft_vals = np.fft.rfft(windowed, axis=0)
    power = np.sum(np.abs(fft_vals) ** 2, axis=1)
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)

    total_ac_power = float(np.sum(power[1:]))
    if total_ac_power <= 1e-12:
        return None

    band_mask = (freqs >= min_freq_hz) & (freqs <= max_freq_hz)
    if not np.any(band_mask):
        return None

    band_power = power[band_mask]
    band_freqs = freqs[band_mask]
    peak_idx = int(np.argmax(band_power))
    peak_ratio = float(np.clip(band_power[peak_idx] / total_ac_power, 0.0, 1.0))
    dom_freq = float(band_freqs[peak_idx])
    return peak_ratio, dom_freq


def _compute_segment_autocorr(
    resampled: np.ndarray,
    fs: float,
    min_lag_sec: float,
    max_lag_sec: float,
    min_peak: float,
) -> tuple[float | None, float | None]:
    """Find strongest local autocorrelation peak within [min_lag_sec, max_lag_sec]."""
    n = resampled.shape[0]
    if n < 6 or fs <= 0.0:
        return None, None

    # Use the highest-variance coordinate axis for robust 1D periodicity estimation.
    variances = np.var(resampled, axis=0)
    axis_idx = int(np.argmax(variances))
    if float(variances[axis_idx]) < 1e-12:
        return None, None

    sig = resampled[:, axis_idx] - float(np.mean(resampled[:, axis_idx]))
    denom = float(np.dot(sig, sig))
    if denom <= 1e-12:
        return None, None

    full_acf = np.correlate(sig, sig, mode="full")[n - 1 :] / denom
    min_lag = max(1, int(math_ceil(min_lag_sec * fs)))
    max_lag = min(n - 2, int(round(max_lag_sec * fs)))
    if max_lag <= min_lag:
        return None, None

    # Locate local maxima inside [min_lag, max_lag].
    best_lag: int | None = None
    best_val = -1.0
    for lag in range(min_lag, max_lag + 1):
        val = float(full_acf[lag])
        left = float(full_acf[lag - 1])
        right = float(full_acf[lag + 1])
        if val >= left and val >= right and (val > left or val > right) and val >= min_peak:
            if val > best_val:
                best_val = val
                best_lag = lag

    if best_lag is None:
        return None, None
    return float(best_lag / fs), float(np.clip(best_val, 0.0, 1.0))


def math_ceil(val: float) -> int:
    return int(np.ceil(val))


def _analyze_joint_trajectory(
    timestamps: Sequence[float],
    frames: Sequence[FrameLandmarks],
    joint_name: UpperBodyJointName,
    config: FeatureConfig,
) -> _JointMotionStats:
    coords: list[list[float] | None] = []
    for frame in frames:
        pt = frame.upper_body.joints.get(joint_name) if frame.upper_body is not None else None
        coords.append([pt.x, pt.y] if pt is not None else None)

    segments: list[ContiguousSegment] = split_contiguous_segments(
        timestamps=timestamps,
        values=coords,
        max_gap_sec=config.max_consecutive_gap_sec,
    )
    if not segments:
        return _JointMotionStats(None, None, None, None, None)

    sq_vels = [compute_segment_squared_velocities(seg) for seg in segments]
    all_sq_vels = np.concatenate([v for v in sq_vels if v.size > 0]) if any(v.size > 0 for v in sq_vels) else np.empty(0)
    energy = float(np.mean(all_sq_vels)) if all_sq_vels.size > 0 else None

    spec_ratios: list[float] = []
    dom_freqs: list[float] = []
    spec_weights: list[float] = []
    acf_periods: list[float] = []
    acf_strengths: list[float] = []

    for seg in segments:
        if len(seg.timestamps) < config.min_segment_frames:
            continue
        res = resample_segment_uniform(seg)
        if res is None:
            continue
        resampled, fs = res

        spec = _compute_segment_spectrum(
            resampled,
            fs=fs,
            min_freq_hz=config.fft_min_freq_hz,
            max_freq_hz=config.fft_max_freq_hz,
        )
        if spec is not None:
            ratio, freq = spec
            spec_ratios.append(ratio)
            spec_weights.append(float(len(seg.timestamps)))
            if freq is not None:
                dom_freqs.append(freq)

        period_sec, peak_strength = _compute_segment_autocorr(
            resampled,
            fs=fs,
            min_lag_sec=config.autocorr_min_lag_sec,
            max_lag_sec=config.autocorr_max_lag_sec,
            min_peak=config.autocorr_min_peak,
        )
        if period_sec is not None and peak_strength is not None:
            acf_periods.append(period_sec)
            acf_strengths.append(peak_strength)

    weighted_spec = (
        float(np.average(spec_ratios, weights=spec_weights)) if spec_ratios else None
    )
    mean_dom_freq = safe_mean(dom_freqs)
    best_acf_strength = float(max(acf_strengths)) if acf_strengths else None
    best_acf_period = (
        acf_periods[int(np.argmax(acf_strengths))] if acf_periods and acf_strengths else None
    )

    return _JointMotionStats(
        energy=energy,
        spectral_peak_ratio=weighted_spec,
        dominant_freq_hz=mean_dom_freq,
        autocorr_period_sec=best_acf_period,
        autocorr_peak_strength=best_acf_strength,
    )


def _compute_bilateral_wrist_speed_corr(
    timestamps: Sequence[float],
    frames: Sequence[FrameLandmarks],
    max_gap_sec: float,
) -> float | None:
    """Compute Pearson correlation between left and right wrist speeds over shared valid pairs."""
    left_speeds: list[float] = []
    right_speeds: list[float] = []

    for idx in range(1, len(frames)):
        dt = timestamps[idx] - timestamps[idx - 1]
        if dt <= 1e-9 or dt > max_gap_sec:
            continue
        ub_prev = frames[idx - 1].upper_body
        ub_cur = frames[idx].upper_body
        if ub_prev is None or ub_cur is None:
            continue
        lw0, lw1 = ub_prev.joints.get("left_wrist"), ub_cur.joints.get("left_wrist")
        rw0, rw1 = ub_prev.joints.get("right_wrist"), ub_cur.joints.get("right_wrist")
        if lw0 is None or lw1 is None or rw0 is None or rw1 is None:
            continue
        ls = float(np.hypot(lw1.x - lw0.x, lw1.y - lw0.y) / dt)
        rs = float(np.hypot(rw1.x - rw0.x, rw1.y - rw0.y) / dt)
        left_speeds.append(ls)
        right_speeds.append(rs)

    if len(left_speeds) < 3:
        return None
    l_arr = np.asarray(left_speeds, dtype=np.float64)
    r_arr = np.asarray(right_speeds, dtype=np.float64)
    if float(np.std(l_arr)) < 1e-9 or float(np.std(r_arr)) < 1e-9:
        return None
    corr = float(np.corrcoef(l_arr, r_arr)[0, 1])
    return corr if np.isfinite(corr) else None


def _max_optional(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return float(max(present)) if present else None


def _mean_optional(values: Sequence[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return safe_mean(present)


def extract_repetitive_movement_indicators(
    frames: Sequence[FrameLandmarks],
    config: FeatureConfig,
) -> dict[str, float | None]:
    """Compute spectral peak ratio, autocorrelation period, and movement energy."""
    total_frames = len(frames)
    if total_frames == 0:
        return {
            "wrist_movement_energy": None,
            "elbow_movement_energy": None,
            "head_movement_energy": None,
            "wrist_spectral_peak_ratio": None,
            "wrist_dominant_freq_hz": None,
            "elbow_spectral_peak_ratio": None,
            "head_spectral_peak_ratio": None,
            "wrist_autocorr_period_sec": None,
            "wrist_autocorr_peak_strength": None,
            "head_autocorr_period_sec": None,
            "head_autocorr_peak_strength": None,
            "bilateral_wrist_speed_corr": None,
            "valid_motion_frame_ratio": 0.0,
        }

    timestamps = [f.timestamp_sec for f in frames]
    lw = _analyze_joint_trajectory(timestamps, frames, "left_wrist", config)
    rw = _analyze_joint_trajectory(timestamps, frames, "right_wrist", config)
    le = _analyze_joint_trajectory(timestamps, frames, "left_elbow", config)
    re = _analyze_joint_trajectory(timestamps, frames, "right_elbow", config)
    hd = _analyze_joint_trajectory(timestamps, frames, "head", config)

    # Select dominant frequency & period from whichever wrist showed stronger spectral/autocorr peak.
    wrist_spec_candidates = [
        (lw.spectral_peak_ratio, lw.dominant_freq_hz),
        (rw.spectral_peak_ratio, rw.dominant_freq_hz),
    ]
    valid_spec = [(r, f) for r, f in wrist_spec_candidates if r is not None]
    if valid_spec:
        best_wrist_spec, best_wrist_freq = max(valid_spec, key=lambda item: item[0])
    else:
        best_wrist_spec, best_wrist_freq = None, None

    wrist_acf_candidates = [
        (lw.autocorr_peak_strength, lw.autocorr_period_sec),
        (rw.autocorr_peak_strength, rw.autocorr_period_sec),
    ]
    valid_acf = [(s, p) for s, p in wrist_acf_candidates if s is not None and p is not None]
    if valid_acf:
        best_wrist_acf_strength, best_wrist_acf_period = max(valid_acf, key=lambda item: item[0])
    else:
        best_wrist_acf_strength, best_wrist_acf_period = None, None

    valid_motion_frames = sum(
        1
        for f in frames
        if f.upper_body is not None
        and any(
            f.upper_body.joints.get(j) is not None
            for j in ("left_wrist", "right_wrist", "left_elbow", "right_elbow", "head")
        )
    )

    return {
        "wrist_movement_energy": _mean_optional([lw.energy, rw.energy]),
        "elbow_movement_energy": _mean_optional([le.energy, re.energy]),
        "head_movement_energy": hd.energy,
        "wrist_spectral_peak_ratio": best_wrist_spec,
        "wrist_dominant_freq_hz": best_wrist_freq,
        "elbow_spectral_peak_ratio": _max_optional([le.spectral_peak_ratio, re.spectral_peak_ratio]),
        "head_spectral_peak_ratio": hd.spectral_peak_ratio,
        "wrist_autocorr_period_sec": best_wrist_acf_period,
        "wrist_autocorr_peak_strength": best_wrist_acf_strength,
        "head_autocorr_period_sec": hd.autocorr_period_sec,
        "head_autocorr_peak_strength": hd.autocorr_peak_strength,
        "bilateral_wrist_speed_corr": _compute_bilateral_wrist_speed_corr(
            timestamps, frames, max_gap_sec=config.max_consecutive_gap_sec
        ),
        "valid_motion_frame_ratio": float(valid_motion_frames / float(total_frames)),
    }
