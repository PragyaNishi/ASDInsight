"""Isolated pose_activity_v2.0.0 preprocessing and 19-feature extraction pipeline.

STRICT ISOLATION NOTICE:
- Completely independent from v1.0.0 (`BehavioralFeatures`) and the v0.4.0 MMASD artifact.
- NOT wired to FastAPI, frontend UI, database, or live MediaPipe inference.
- Pose-only motor-activity feature engineering ONLY; never claims ASD diagnosis or clinical validity.
- All calibration-dependent thresholds in `EventThresholdsV2` and `ema_alpha_15hz` are
  explicitly configurable PROVISIONAL values requiring training-fold-only calibration.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.signal import butter, sosfiltfilt

from asdinsight.schemas import FrameLandmarks, LandmarkPoint, UpperBodyJointName

POSE_ACTIVITY_V2_SCHEMA_VERSION = "2.0.0"

POSE_ACTIVITY_V2_FEATURE_NAMES: tuple[str, ...] = (
    "wrist_movement_energy",
    "elbow_movement_energy",
    "head_movement_energy",
    "wrist_spectral_peak_ratio",
    "wrist_dominant_freq_hz",
    "elbow_spectral_peak_ratio",
    "head_spectral_peak_ratio",
    "wrist_is_periodic",
    "wrist_autocorr_peak_strength",
    "wrist_autocorr_period_sec",
    "head_is_periodic",
    "head_autocorr_peak_strength",
    "head_autocorr_period_sec",
    "bilateral_wrist_speed_corr",
    "head_sway_rms",
    "arm_extended_duration_ratio",
    "arm_extended_event_rate_per_min",
    "elevated_wrist_osc_rate_per_min",
    "elevated_wrist_hold_rate_per_min",
)

# MediaPipe Pose 33-landmark indices for cranium_proxy head anchor fallback
_MP_NOSE = 0
_MP_LEFT_EYE = 2
_MP_RIGHT_EYE = 5
_MP_LEFT_EAR = 7
_MP_RIGHT_EAR = 8

_SIDE_JOINTS: dict[str, tuple[UpperBodyJointName, UpperBodyJointName, UpperBodyJointName]] = {
    "left": ("left_shoulder", "left_elbow", "left_wrist"),
    "right": ("right_shoulder", "right_elbow", "right_wrist"),
}

_REQUIRED_TORSO_JOINTS: tuple[UpperBodyJointName, ...] = (
    "left_shoulder",
    "right_shoulder",
    "left_hip",
    "right_hip",
)

_TRACKED_V2_JOINTS: tuple[UpperBodyJointName, ...] = (
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
)


class _StrictV2Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class EventThresholdsV2(_StrictV2Model):
    """Configurable, PROVISIONAL thresholds for pose_activity_v2.0.0.

    Numerical defaults marked [PROVISIONAL] are hypotheses only and MUST be
    calibrated strictly inside training folds before any benchmark claim.
    """

    # Periodicity [PROVISIONAL]
    theta_acf: float = Field(default=0.30, gt=0.0, le=1.0)
    acf_min_lag_sec: float = Field(default=0.15, gt=0.0)
    acf_max_lag_sec: float = Field(default=2.0, gt=0.0)

    # Arm extension hysteresis [PROVISIONAL in clip_torso_p75 units]
    straight_enter: float = Field(default=0.88, gt=0.0, le=1.0)
    straight_exit: float = Field(default=0.80, gt=0.0, le=1.0)
    len_enter: float = Field(default=0.40, gt=0.0)
    len_exit_ratio: float = Field(default=0.85, gt=0.0, lt=1.0)

    # Elevated wrist hysteresis [PROVISIONAL in clip_torso_p75 units]
    elev_enter: float = Field(default=0.09)
    elev_exit_delta: float = Field(default=0.04, gt=0.0)

    # Oscillation & steady-hold hysteresis [PROVISIONAL]
    jit_floor: float = Field(default=0.015, ge=0.0)
    steady_enter: float = Field(default=0.45, gt=0.0)
    steady_exit_ratio: float = Field(default=1.3, gt=1.0)

    # Timing defaults [ENG]
    min_hold_ext_sec: float = Field(default=0.40, gt=0.0)
    min_hold_hold_sec: float = Field(default=0.50, gt=0.0)
    cooldown_sec: float = Field(default=0.50, ge=0.0)
    osc_min_dur_sec: float = Field(default=0.50, gt=0.0)
    osc_min_cycles: float = Field(default=2.0, gt=0.0)
    osc_freq_min_hz: float = Field(default=0.8, gt=0.0)
    osc_freq_max_hz: float = Field(default=5.0, gt=0.0)

    # Numerical near-zero tolerances (NOT exact mathematical zero)
    near_zero_std_tol: float = Field(default=1e-6, gt=0.0)
    near_zero_var_tol: float = Field(default=1e-12, gt=0.0)
    provisional_thresholds: Literal[True] = True

    @property
    def len_exit(self) -> float:
        return float(Decimal(str(self.len_enter)) * Decimal(str(self.len_exit_ratio)))

    @property
    def elev_exit(self) -> float:
        return float(Decimal(str(self.elev_enter)) - Decimal(str(self.elev_exit_delta)))

    @property
    def steady_exit(self) -> float:
        # Decimal arithmetic avoids IEEE-754 surprises (e.g. 1.3 * 0.45 == 0.5850000000000001)
        # without rounding small values down to 0.0.
        return float(Decimal(str(self.steady_enter)) * Decimal(str(self.steady_exit_ratio)))

    @model_validator(mode="after")
    def _validate_bounds(self) -> EventThresholdsV2:
        if self.acf_min_lag_sec >= self.acf_max_lag_sec:
            raise ValueError("acf_min_lag_sec must be < acf_max_lag_sec.")
        if self.straight_exit >= self.straight_enter:
            raise ValueError("straight_exit must be < straight_enter.")
        if self.len_exit >= self.len_enter:
            raise ValueError("len_exit must be < len_enter.")
        if self.elev_exit >= self.elev_enter:
            raise ValueError("elev_exit must be < elev_enter.")
        if self.steady_exit <= self.steady_enter:
            raise ValueError("steady_exit must be > steady_enter.")
        if self.osc_freq_min_hz >= self.osc_freq_max_hz:
            raise ValueError("osc_freq_min_hz must be < osc_freq_max_hz.")
        if not math.isclose(self.near_zero_std_tol ** 2, self.near_zero_var_tol, rel_tol=1e-6):
            raise ValueError(
                "near_zero_var_tol must match near_zero_std_tol ** 2 for tolerance consistency."
            )
        return self


class PreprocessingSpecV2(_StrictV2Model):
    """Explicit preprocessing contract for pose_activity_v2.0.0.

    `source_fps_hz` is REQUIRED with NO silent default so callers never assume 30 FPS implicitly.
    """

    source_fps_hz: float = Field(gt=0.0, le=240.0)
    target_fs_hz: float = Field(default=15.0, gt=0.0, le=60.0)
    antialias_order: int = Field(default=6, ge=2, le=12)
    antialias_cutoff_hz: float = Field(default=6.0, gt=0.0)
    ema_alpha_15hz: float = Field(default=0.60, gt=0.0, le=1.0)
    ema_alpha_is_provisional: Literal[True] = True
    max_gap_sec: float = Field(default=0.20, ge=0.0, le=2.0)
    min_visibility: float = Field(default=0.50, ge=0.0, le=1.0)
    min_torso_valid_frames: int = Field(default=15, ge=2)
    min_torso_valid_ratio: float = Field(default=0.30, gt=0.0, le=1.0)
    max_torso_iqr_over_median: float = Field(default=0.60, gt=0.0)
    min_torso_shoulder_ratio: float = Field(default=0.80, gt=0.0)
    max_torso_shoulder_ratio: float = Field(default=3.50, gt=0.0)
    min_spectral_segment_sec: float = Field(default=3.0, gt=0.0)
    spectral_min_freq_hz: float = Field(default=0.67, gt=0.0)
    spectral_max_freq_hz: float = Field(default=5.0, gt=0.0)
    min_corr_pairs: int = Field(default=30, ge=3)
    min_energy_intervals_per_side: int = Field(default=15, ge=1)
    min_head_sway_frames: int = Field(default=15, ge=2)
    min_event_exposure_sec: float = Field(default=3.0, gt=0.0)
    head_anchor: Literal["cranium_proxy", "existing_head"] = "cranium_proxy"
    use_hand_landmarks: Literal[False] = False
    scale_mode: Literal["clip_torso_p75"] = "clip_torso_p75"
    normalization_eps: float = Field(default=1e-4, gt=0.0)

    @model_validator(mode="after")
    def _validate_spec(self) -> PreprocessingSpecV2:
        if self.min_torso_shoulder_ratio >= self.max_torso_shoulder_ratio:
            raise ValueError("min_torso_shoulder_ratio must be < max_torso_shoulder_ratio.")
        if self.spectral_min_freq_hz >= self.spectral_max_freq_hz:
            raise ValueError("spectral_min_freq_hz must be < spectral_max_freq_hz.")
        if self.source_fps_hz > self.target_fs_hz:
            if self.antialias_cutoff_hz >= self.source_fps_hz / 2.0:
                raise ValueError(
                    "antialias_cutoff_hz must be strictly below source Nyquist (source_fps_hz / 2)."
                )
            if self.antialias_cutoff_hz >= self.target_fs_hz / 2.0:
                raise ValueError(
                    "antialias_cutoff_hz must be strictly below target Nyquist (target_fs_hz / 2)."
                )
        return self


class ScaleEstimateV2(_StrictV2Model):
    """Clip-level torso scale diagnostics and reliability gate outcome."""

    status: Literal["ok", "scale_unreliable"]
    scale_mode: Literal["clip_torso_p75"] = "clip_torso_p75"
    scale_value: float | None = Field(default=None, gt=0.0)
    total_frames: int = Field(ge=0)
    valid_torso_frames: int = Field(ge=0)
    valid_torso_ratio: float = Field(ge=0.0, le=1.0)
    iqr_over_median: float | None = Field(default=None, ge=0.0)
    median_torso_over_shoulder: float | None = Field(default=None, gt=0.0)
    reasons: list[str] = Field(default_factory=list)


class ExposureStatsV2(_StrictV2Model):
    """Consistent frame-bin exposure durations on the uniform target_fs_hz grid."""

    dt_sec: float = Field(gt=0.0)
    arm_union_sec: float = Field(ge=0.0)
    arm_side_sum_sec: float = Field(ge=0.0)
    wrist_union_sec: float = Field(ge=0.0)
    wrist_side_sum_sec: float = Field(ge=0.0)
    left_arm_sec: float = Field(ge=0.0)
    right_arm_sec: float = Field(ge=0.0)
    left_wrist_sec: float = Field(ge=0.0)
    right_wrist_sec: float = Field(ge=0.0)


class PoseActivityV2Features(_StrictV2Model):
    """Standalone 19-feature vector for pose_activity_v2.0.0 (zero new features)."""

    wrist_movement_energy: float | None = None
    elbow_movement_energy: float | None = None
    head_movement_energy: float | None = None
    wrist_spectral_peak_ratio: float | None = None
    wrist_dominant_freq_hz: float | None = None
    elbow_spectral_peak_ratio: float | None = None
    head_spectral_peak_ratio: float | None = None
    wrist_is_periodic: float | None = None
    wrist_autocorr_peak_strength: float | None = None
    wrist_autocorr_period_sec: float | None = None
    head_is_periodic: float | None = None
    head_autocorr_peak_strength: float | None = None
    head_autocorr_period_sec: float | None = None
    bilateral_wrist_speed_corr: float | None = None
    head_sway_rms: float | None = None
    arm_extended_duration_ratio: float | None = None
    arm_extended_event_rate_per_min: float | None = None
    elevated_wrist_osc_rate_per_min: float | None = None
    elevated_wrist_hold_rate_per_min: float | None = None

    @model_validator(mode="after")
    def _check_finite(self) -> PoseActivityV2Features:
        for name in POSE_ACTIVITY_V2_FEATURE_NAMES:
            val = getattr(self, name)
            if val is not None and not math.isfinite(val):
                raise ValueError(f"Feature '{name}' must be finite or None, got {val}.")
        return self

    def to_ordered_dict(self) -> dict[str, float | None]:
        return {name: getattr(self, name) for name in POSE_ACTIVITY_V2_FEATURE_NAMES}


class PoseActivityV2Result(_StrictV2Model):
    """Complete isolated extraction result including provenance and warnings."""

    schema_version: Literal["2.0.0"] = POSE_ACTIVITY_V2_SCHEMA_VERSION
    success: bool
    status: Literal["ok", "scale_unreliable", "insufficient_data"]
    features: PoseActivityV2Features
    scale_estimate: ScaleEstimateV2
    exposure_stats: ExposureStatsV2 | None = None
    source_fps_hz: float
    target_fs_hz: float
    source_fps_below_target: bool = False
    effective_spectral_max_hz: float
    filter_padlen_src: int | None = None
    short_segments_dropped_antialias: int = 0
    preprocessing_spec: PreprocessingSpecV2
    thresholds_used: EventThresholdsV2
    warnings: list[str] = Field(default_factory=list)


def compute_sos_padlen(sos: np.ndarray) -> int:
    """Compute SciPy `sosfiltfilt` default `padlen` dynamically from the actual SOS array.

    Matches `scipy.signal.sosfiltfilt`:
      ntaps = 2 * n_sections + 1 - min(zero_b2_count, zero_a2_count)
      padlen = 3 * ntaps
    """
    n_sections = int(sos.shape[0])
    ntaps = 2 * n_sections + 1
    ntaps -= int(min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum()))
    return 3 * ntaps


def build_antialias_sos(spec: PreprocessingSpecV2) -> tuple[np.ndarray, int]:
    """Build Butterworth SOS low-pass filter and exact minimum `padlen` for `spec.source_fps_hz`."""
    sos = butter(
        spec.antialias_order,
        spec.antialias_cutoff_hz,
        btype="low",
        fs=spec.source_fps_hz,
        output="sos",
    )
    return sos, compute_sos_padlen(sos)


def _is_visible(pt: LandmarkPoint | None, min_vis: float) -> bool:
    if pt is None or not (math.isfinite(pt.x) and math.isfinite(pt.y)):
        return False
    if pt.visibility is not None and pt.visibility < min_vis:
        return False
    if pt.presence is not None and pt.presence < min_vis:
        return False
    return True


def _resolve_head_point(frame: FrameLandmarks, spec: PreprocessingSpecV2) -> LandmarkPoint | None:
    """Resolve `head` using cranium_proxy (ear mid -> eye mid -> nose) or existing upper_body head."""
    if spec.head_anchor == "cranium_proxy" and len(frame.pose_landmarks) > _MP_RIGHT_EAR:
        pts = frame.pose_landmarks
        le, re = pts[_MP_LEFT_EAR], pts[_MP_RIGHT_EAR]
        if _is_visible(le, spec.min_visibility) and _is_visible(re, spec.min_visibility):
            return LandmarkPoint(
                x=0.5 * (le.x + re.x),
                y=0.5 * (le.y + re.y),
                z=0.5 * (le.z + re.z),
                visibility=min(
                    le.visibility if le.visibility is not None else 1.0,
                    re.visibility if re.visibility is not None else 1.0,
                ),
            )
        ly, ry = pts[_MP_LEFT_EYE], pts[_MP_RIGHT_EYE]
        if _is_visible(ly, spec.min_visibility) and _is_visible(ry, spec.min_visibility):
            return LandmarkPoint(
                x=0.5 * (ly.x + ry.x),
                y=0.5 * (ly.y + ry.y),
                z=0.5 * (ly.z + ry.z),
                visibility=min(
                    ly.visibility if ly.visibility is not None else 1.0,
                    ry.visibility if ry.visibility is not None else 1.0,
                ),
            )
        nose = pts[_MP_NOSE]
        if _is_visible(nose, spec.min_visibility):
            return nose

    if frame.upper_body is not None:
        head = frame.upper_body.joints.get("head")
        if _is_visible(head, spec.min_visibility):
            return head
    return None


def _extract_visible_joint_map(
    frame: FrameLandmarks, spec: PreprocessingSpecV2
) -> dict[UpperBodyJointName, tuple[float, float] | None]:
    """Return 2D image-space coordinates for tracked joints ONLY (never inspects hand landmarks)."""
    out: dict[UpperBodyJointName, tuple[float, float] | None] = {
        name: None for name in _TRACKED_V2_JOINTS
    }
    head = _resolve_head_point(frame, spec)
    if head is not None:
        out["head"] = (float(head.x), float(head.y))

    if frame.upper_body is None:
        return out
    for name in _TRACKED_V2_JOINTS:
        if name == "head":
            continue
        pt = frame.upper_body.joints.get(name)
        if _is_visible(pt, spec.min_visibility):
            out[name] = (float(pt.x), float(pt.y))  # type: ignore[union-attr]
    return out


def compute_clip_robust_torso_scale(
    joint_maps: Sequence[dict[UpperBodyJointName, tuple[float, float] | None]],
    spec: PreprocessingSpecV2,
) -> ScaleEstimateV2:
    """Compute clip-level P75 torso scale with explicit `scale_unreliable` reliability checks.

    NOTE: 2D projected torso length does NOT recover true 3D anatomical length.
    """
    total = len(joint_maps)
    torso_lengths: list[float] = []
    ratios_tl_sw: list[float] = []

    for jm in joint_maps:
        ls, rs, lh, rh = (jm[k] for k in _REQUIRED_TORSO_JOINTS)
        if ls is None or rs is None or lh is None or rh is None:
            continue
        sm_x, sm_y = 0.5 * (ls[0] + rs[0]), 0.5 * (ls[1] + rs[1])
        hm_x, hm_y = 0.5 * (lh[0] + rh[0]), 0.5 * (lh[1] + rh[1])
        tl = math.hypot(sm_x - hm_x, sm_y - hm_y)
        if not math.isfinite(tl) or tl <= spec.normalization_eps:
            continue
        torso_lengths.append(tl)
        sw = math.hypot(ls[0] - rs[0], ls[1] - rs[1])
        if math.isfinite(sw) and sw > spec.normalization_eps:
            ratios_tl_sw.append(tl / sw)

    valid_n = len(torso_lengths)
    valid_ratio = (valid_n / float(total)) if total > 0 else 0.0
    min_needed = max(spec.min_torso_valid_frames, int(math.ceil(spec.min_torso_valid_ratio * total)))
    reasons: list[str] = []

    if total == 0 or valid_n < min_needed:
        reasons.append(
            f"Insufficient valid torso frames: {valid_n}/{total} (minimum required: {min_needed})."
        )
        return ScaleEstimateV2(
            status="scale_unreliable",
            scale_value=None,
            total_frames=total,
            valid_torso_frames=valid_n,
            valid_torso_ratio=round(valid_ratio, 4),
            reasons=reasons,
        )

    tl_arr = np.asarray(torso_lengths, dtype=np.float64)
    med_tl = float(np.median(tl_arr))
    q25, q75 = float(np.percentile(tl_arr, 25)), float(np.percentile(tl_arr, 75))
    iqr_over_med = (q75 - q25) / max(med_tl, spec.normalization_eps)
    med_ratio = float(np.median(ratios_tl_sw)) if ratios_tl_sw else None

    if iqr_over_med > spec.max_torso_iqr_over_median:
        reasons.append(
            f"Unstable torso scale (IQR/median={iqr_over_med:.3f} > {spec.max_torso_iqr_over_median:.3f}); "
            "possible depth change or tracking ID switch."
        )
    if len(ratios_tl_sw) < min_needed:
        reasons.append(
            f"Degenerate or insufficient valid shoulder-width frames: {len(ratios_tl_sw)}/{total} "
            f"(minimum required: {min_needed}); cannot verify torso/shoulder sanity gate."
        )
    elif med_ratio is not None and not (
        spec.min_torso_shoulder_ratio <= med_ratio <= spec.max_torso_shoulder_ratio
    ):
        reasons.append(
            f"Median torso/shoulder ratio ({med_ratio:.3f}) outside sanity bounds "
            f"[{spec.min_torso_shoulder_ratio:.2f}, {spec.max_torso_shoulder_ratio:.2f}]."
        )
    if q75 <= spec.normalization_eps:
        reasons.append("Clip P75 torso scale collapsed below normalization_eps.")

    if reasons:
        return ScaleEstimateV2(
            status="scale_unreliable",
            scale_value=None,
            total_frames=total,
            valid_torso_frames=valid_n,
            valid_torso_ratio=round(valid_ratio, 4),
            iqr_over_median=round(iqr_over_med, 4),
            median_torso_over_shoulder=round(med_ratio, 4) if med_ratio is not None else None,
            reasons=reasons,
        )

    return ScaleEstimateV2(
        status="ok",
        scale_value=q75,
        total_frames=total,
        valid_torso_frames=valid_n,
        valid_torso_ratio=round(valid_ratio, 4),
        iqr_over_median=round(iqr_over_med, 4),
        median_torso_over_shoulder=round(med_ratio, 4) if med_ratio is not None else None,
        reasons=[],
    )


def _interpolate_short_gaps_1d(
    timestamps: Sequence[float],
    series: Sequence[tuple[float, float] | None],
    max_gap_sec: float,
) -> list[tuple[float, float] | None]:
    """Linearly interpolate missing gaps whose elapsed span <= max_gap_sec without bridging longer gaps."""
    out = list(series)
    n = len(out)
    i = 0
    while i < n:
        if out[i] is not None:
            i += 1
            continue
        start = i
        while i < n and out[i] is None:
            i += 1
        end = i
        if start == 0 or end == n:
            continue
        t_prev = timestamps[start - 1]
        t_next = timestamps[end]
        gap = t_next - t_prev
        if gap <= 0.0 or gap > max_gap_sec + 1e-9:
            continue
        p0, p1 = out[start - 1], out[end]
        assert p0 is not None and p1 is not None
        for k in range(start, end):
            u = (timestamps[k] - t_prev) / gap
            out[k] = (p0[0] + u * (p1[0] - p0[0]), p0[1] + u * (p1[1] - p0[1]))
    return out


@dataclass(frozen=True)
class _UniformSegment:
    start_time_sec: float
    timestamps: np.ndarray  # shape (M,) on uniform target_fs grid
    values: np.ndarray      # shape (M, 2) normalized + smoothed


def _validate_timestamps(
    timestamps: Sequence[float],
    source_fps_hz: float,
    rel_tol: float = 0.05,
) -> None:
    """Validate strictly increasing finite timestamps consistent with explicit `source_fps_hz`."""
    for i, t in enumerate(timestamps):
        if not math.isfinite(t):
            raise ValueError(f"Non-finite timestamp at frame index {i}: {t}.")
        if i > 0 and t <= timestamps[i - 1]:
            raise ValueError(
                f"Timestamps must be strictly increasing; frame {i} ({t:.6f}s) <= frame {i - 1} ({timestamps[i - 1]:.6f}s)."
            )
    if len(timestamps) >= 2:
        dts = np.diff(np.asarray(timestamps, dtype=np.float64))
        med_dt = float(np.median(dts))
        expected_dt = 1.0 / source_fps_hz
        if abs(med_dt - expected_dt) / expected_dt > rel_tol:
            implied_fps = (1.0 / med_dt) if med_dt > 0.0 else float("inf")
            raise ValueError(
                f"Timestamp median interval ({med_dt:.6f}s, ~{implied_fps:.2f} Hz) disagrees with "
                f"spec.source_fps_hz={source_fps_hz:.2f} Hz (expected {expected_dt:.6f}s, tol={rel_tol:.0%})."
            )


def _split_and_resample_joint(
    timestamps: Sequence[float],
    series: Sequence[tuple[float, float] | None],
    spec: PreprocessingSpecV2,
    sos: np.ndarray | None,
    padlen: int | None,
) -> tuple[list[_UniformSegment], int, int]:
    """Split contiguous segments (gap <= max_gap_sec), regrid if non-uniform, anti-alias filter, resample, and EMA smooth."""
    filled = _interpolate_short_gaps_1d(timestamps, series, spec.max_gap_sec)
    raw_segs: list[tuple[list[float], list[tuple[float, float]]]] = []
    cur_t: list[float] = []
    cur_v: list[tuple[float, float]] = []

    def _flush() -> None:
        if cur_t:
            raw_segs.append((list(cur_t), list(cur_v)))
            cur_t.clear()
            cur_v.clear()

    for t, pt in zip(timestamps, filled):
        if pt is None or not math.isfinite(t):
            _flush()
            continue
        if cur_t and ((t - cur_t[-1]) <= 0.0 or (t - cur_t[-1]) > spec.max_gap_sec + 1e-9):
            _flush()
        cur_t.append(float(t))
        cur_v.append(pt)
    _flush()

    dt_src = 1.0 / spec.source_fps_hz
    dt_tgt = 1.0 / spec.target_fs_hz
    needs_aa = spec.source_fps_hz > spec.target_fs_hz + 1e-9
    dropped_aa = 0
    regrid_count = 0
    out_segs: list[_UniformSegment] = []

    for seg_ts, seg_vs in raw_segs:
        ts_arr = np.asarray(seg_ts, dtype=np.float64)
        vs_arr = np.asarray(seg_vs, dtype=np.float64)
        if len(ts_arr) < 2:
            continue

        # Constant channels have exact analytical response y(t) == c under linear interpolation,
        # unit-DC-gain zero-phase SOS filtering, and causal EMA. Short-circuiting exact constants
        # prevents platform-dependent 1-ULP IIR/BLAS residuals from leaking into static velocities.
        const_vals = [
            float(vs_arr[0, c]) if bool(np.all(vs_arr[:, c] == vs_arr[0, c])) else None
            for c in (0, 1)
        ]

        if needs_aa:
            assert sos is not None and padlen is not None
            # Ensure uniform source_fps_hz spacing before applying SOS digital filtering.
            dts = np.diff(ts_arr)
            if float(np.max(np.abs(dts - dt_src))) > 0.05 * dt_src:
                regrid_count += 1
                n_src = int(math.floor((ts_arr[-1] - ts_arr[0] + 1e-9) / dt_src)) + 1
                uni_t = ts_arr[0] + np.arange(n_src, dtype=np.float64) * dt_src
                uni_v = np.empty((len(uni_t), 2), dtype=np.float64)
                for c in (0, 1):
                    if const_vals[c] is not None:
                        uni_v[:, c] = const_vals[c]
                    else:
                        uni_v[:, c] = np.interp(uni_t, ts_arr, vs_arr[:, c])
                ts_arr, vs_arr = uni_t, uni_v
            # Must satisfy SciPy's exact padlen requirement dynamically computed for source_fps_hz.
            if len(ts_arr) <= padlen:
                dropped_aa += 1
                continue
            filtered = np.empty_like(vs_arr)
            for c in (0, 1):
                if const_vals[c] is not None:
                    filtered[:, c] = const_vals[c]
                else:
                    filtered[:, c] = sosfiltfilt(sos, vs_arr[:, c])
        else:
            filtered = vs_arr

        t0 = ts_arr[0]
        t1 = ts_arr[-1]
        # Snap uniformly onto global target grid bins inside [t0, t1] so left/right joints align!
        idx_start = int(math.ceil((t0 - 1e-9) / dt_tgt))
        idx_end = int(math.floor((t1 + 1e-9) / dt_tgt))
        if idx_end < idx_start:
            continue
        grid_t = np.arange(idx_start, idx_end + 1, dtype=np.float64) * dt_tgt
        res = np.empty((len(grid_t), 2), dtype=np.float64)
        for c in (0, 1):
            if const_vals[c] is not None:
                res[:, c] = const_vals[c]
            else:
                res[:, c] = np.interp(grid_t, ts_arr, filtered[:, c])

        # Causal gap-aware EMA on the uniform target_fs_hz grid (reset per segment).
        alpha = spec.ema_alpha_15hz
        smoothed = np.empty_like(res)
        for c in (0, 1):
            if const_vals[c] is not None:
                smoothed[:, c] = const_vals[c]
            else:
                smoothed[0, c] = res[0, c]
                for k in range(1, len(res)):
                    smoothed[k, c] = alpha * res[k, c] + (1.0 - alpha) * smoothed[k - 1, c]

        out_segs.append(
            _UniformSegment(
                start_time_sec=float(grid_t[0]),
                timestamps=grid_t,
                values=smoothed,
            )
        )

    return out_segs, dropped_aa, regrid_count


def _compute_joint_energy(
    segments: Sequence[_UniformSegment],
    dt_tgt: float,
    min_intervals: int = 1,
) -> tuple[float | None, int]:
    """Order-independent mean squared velocity across all intervals of one joint."""
    total_sum = 0.0
    total_count = 0
    for seg in segments:
        if len(seg.values) < 2:
            continue
        vel = np.diff(seg.values, axis=0) / dt_tgt
        sq = np.sum(vel ** 2, axis=1)
        total_sum += float(np.sum(sq))
        total_count += int(sq.size)
    if total_count < min_intervals:
        return None, total_count
    return total_sum / float(total_count), total_count


def _compute_joint_spectral(
    segments: Sequence[_UniformSegment],
    *,
    fs: float,
    min_seg_len: int,
    f_min: float,
    f_max: float,
    near_zero_var_tol: float,
) -> tuple[float | None, float | None]:
    """Per-segment Hanning rFFT ratio & dominant freq, length-weighted across eligible segments."""
    ratios: list[float] = []
    freqs_dom: list[float] = []
    weights: list[float] = []

    for seg in segments:
        n = len(seg.values)
        if n < min_seg_len:
            continue
        centered = seg.values - np.mean(seg.values, axis=0, keepdims=True)
        if float(np.sum(centered ** 2)) < near_zero_var_tol:
            ratios.append(0.0)
            freqs_dom.append(0.0)
            weights.append(float(n))
            continue

        win = np.hanning(n)[:, None]
        fft_vals = np.fft.rfft(centered * win, axis=0)
        power = np.sum(np.abs(fft_vals) ** 2, axis=1)
        freqs = np.fft.rfftfreq(n, d=1.0 / fs)

        ac_power = float(np.sum(power[1:]))
        if ac_power < near_zero_var_tol:
            ratios.append(0.0)
            freqs_dom.append(0.0)
            weights.append(float(n))
            continue

        mask = (freqs >= f_min) & (freqs <= f_max)
        if not np.any(mask):
            continue
        bp = power[mask]
        bf = freqs[mask]
        # Deterministic lowest-frequency tie-break via first argmax.
        peak_idx = int(np.argmax(bp))
        ratios.append(float(np.clip(bp[peak_idx] / ac_power, 0.0, 1.0)))
        freqs_dom.append(float(bf[peak_idx]))
        weights.append(float(n))

    if not weights:
        return None, None
    w_arr = np.asarray(weights, dtype=np.float64)
    w_sum = float(np.sum(w_arr))
    return (
        float(np.sum(np.asarray(ratios) * w_arr) / w_sum),
        float(np.sum(np.asarray(freqs_dom) * w_arr) / w_sum),
    )


def _select_group_autocorr(
    side_segments: Sequence[tuple[str, Sequence[_UniformSegment]]],
    *,
    fs: float,
    min_seg_len: int,
    thresholds: EventThresholdsV2,
) -> tuple[float | None, float | None, float | None]:
    """Single deterministic winning tuple (side, seg, axis, lag, peak) for (is_periodic, peak, period).

    Uses the approved biased ACF estimator (1/N scaling) and single higher-variance axis per segment:
    - Biased ACF keeps N=45 white-noise FP rate (~8.7% at theta_acf=0.30) far below overlap-normalized
      Pearson (~84%), at the cost of (N - lag)/N attenuation for low frequencies on 3.0s segments.
    - Single-axis selection avoids doubling the noise max-over-axes FP rate, though strong drift on one
      axis may mask orthogonal periodicity.
    """
    min_lag = max(1, int(math.ceil(thresholds.acf_min_lag_sec * fs)))
    max_lag_cfg = int(math.floor(thresholds.acf_max_lag_sec * fs))

    candidates: list[tuple[float, float, float, int, int]] = []
    # Sort key tuple: (-peak_val, lag_sec, start_time_sec, side_order, axis_order)

    for side_order, (_, segs) in enumerate(side_segments):
        ordered_segs = sorted(segs, key=lambda s: s.start_time_sec)
        for seg in ordered_segs:
            n = len(seg.values)
            if n < min_seg_len:
                continue
            vars_xy = np.var(seg.values, axis=0)
            # Tie-break: x (0) before y (1).
            axis_order = 0 if vars_xy[0] >= vars_xy[1] else 1
            if float(vars_xy[axis_order]) < thresholds.near_zero_var_tol:
                candidates.append((0.0, 0.0, seg.start_time_sec, side_order, axis_order))
                continue

            sig = seg.values[:, axis_order] - float(np.mean(seg.values[:, axis_order]))
            denom = float(np.dot(sig, sig))
            if denom < thresholds.near_zero_var_tol:
                candidates.append((0.0, 0.0, seg.start_time_sec, side_order, axis_order))
                continue

            full_acf = np.correlate(sig, sig, mode="full")[n - 1 :] / denom
            max_lag = min(n - 2, max_lag_cfg)
            if max_lag < min_lag:
                candidates.append((0.0, 0.0, seg.start_time_sec, side_order, axis_order))
                continue

            best_peak = 0.0
            best_lag_idx = 0
            for lag in range(min_lag, max_lag + 1):
                val = float(full_acf[lag])
                left = float(full_acf[lag - 1])
                right = float(full_acf[lag + 1])
                is_local_max = val >= left and val >= right and (val > left or val > right)
                if is_local_max and val > 0.0:
                    if val > best_peak or (val == best_peak and (best_lag_idx == 0 or lag < best_lag_idx)):
                        best_peak = val
                        best_lag_idx = lag

            candidates.append(
                (
                    -float(np.clip(best_peak, 0.0, 1.0)),
                    float(best_lag_idx / fs) if best_lag_idx > 0 else 0.0,
                    seg.start_time_sec,
                    side_order,
                    axis_order,
                )
            )

    if not candidates:
        return None, None, None

    candidates.sort()
    neg_peak, lag_sec, _, _, _ = candidates[0]
    peak_val = 0.0 if neg_peak == 0.0 else float(-neg_peak)
    lag_sec = 0.0 if lag_sec == 0.0 else lag_sec
    is_periodic = 1.0 if peak_val >= thresholds.theta_acf else 0.0
    period_sec = lag_sec if is_periodic == 1.0 else 0.0
    return is_periodic, peak_val, period_sec


def _segments_to_grid_map(
    segments: Sequence[_UniformSegment], dt_tgt: float
) -> dict[int, tuple[float, float]]:
    """Map integer uniform grid bin index -> (x, y) for exact cross-joint alignment."""
    mapping: dict[int, tuple[float, float]] = {}
    for seg in segments:
        for t, pt in zip(seg.timestamps, seg.values):
            idx = int(round(float(t) / dt_tgt))
            mapping[idx] = (float(pt[0]), float(pt[1]))
    return mapping


def _compute_bilateral_wrist_speed_corr(
    lw_map: dict[int, tuple[float, float]],
    rw_map: dict[int, tuple[float, float]],
    dt_tgt: float,
    min_pairs: int,
    near_zero_std_tol: float,
) -> float | None:
    """Pearson correlation of wrist speeds with explicit near-zero tolerance contract.

    - Both std < near_zero_std_tol (observed bilateral stillness) -> 0.0
    - Exactly one std < near_zero_std_tol (undefined 0/0) -> None
    - Fewer than `min_pairs` shared consecutive pairs -> None
    """
    common = sorted(set(lw_map.keys()) & set(rw_map.keys()))
    ls_vals: list[float] = []
    rs_vals: list[float] = []
    for i in range(1, len(common)):
        if common[i] != common[i - 1] + 1:
            continue
        k0, k1 = common[i - 1], common[i]
        lw0, lw1 = lw_map[k0], lw_map[k1]
        rw0, rw1 = rw_map[k0], rw_map[k1]
        ls_vals.append(math.hypot(lw1[0] - lw0[0], lw1[1] - lw0[1]) / dt_tgt)
        rs_vals.append(math.hypot(rw1[0] - rw0[0], rw1[1] - rw0[1]) / dt_tgt)

    if len(ls_vals) < min_pairs:
        return None
    l_arr = np.asarray(ls_vals, dtype=np.float64)
    r_arr = np.asarray(rs_vals, dtype=np.float64)
    std_l = float(np.std(l_arr))
    std_r = float(np.std(r_arr))
    if std_l < near_zero_std_tol and std_r < near_zero_std_tol:
        return 0.0
    if std_l < near_zero_std_tol or std_r < near_zero_std_tol:
        return None
    corr = float(np.corrcoef(l_arr, r_arr)[0, 1])
    return float(np.clip(corr, -1.0, 1.0)) if math.isfinite(corr) else None


def _count_debounced_events_from_bins(
    active_bins: Sequence[int],
    dt_tgt: float,
    min_hold_sec: float,
    cooldown_sec: float,
) -> int:
    """Count debounced events from sorted active frame-bin indices using consistent frame-bin duration."""
    if not active_bins:
        return 0
    cooldown_bins = max(0, int(round(cooldown_sec / dt_tgt)))
    events = 0
    start_b = active_bins[0]
    last_b = active_bins[0]
    for b in active_bins[1:]:
        if (b - last_b - 1) <= cooldown_bins:
            last_b = b
        else:
            dur = (last_b - start_b + 1) * dt_tgt
            if dur >= min_hold_sec - 1e-9:
                events += 1
            start_b = b
            last_b = b
    if (last_b - start_b + 1) * dt_tgt >= min_hold_sec - 1e-9:
        events += 1
    return events


def run_elevated_wrist_hold_step(
    *,
    in_hold: bool,
    elev_cond: bool,
    ext_cond: bool,
    in_osc: bool,
    speed: float,
    thresholds: EventThresholdsV2,
) -> bool:
    """Single deterministic transition step for `elevated_wrist_hold` hysteresis.

    - Entry requires `speed <= steady_enter` (and elevated, not extended, not oscillating).
    - Active hold remains active strictly WHILE `speed < steady_exit`; exits at `speed >= steady_exit`.
    """
    if ext_cond or in_osc or not elev_cond:
        return False
    if not in_hold:
        return speed <= thresholds.steady_enter
    return speed < thresholds.steady_exit


def _evaluate_arm_fsms(
    s_map: dict[int, tuple[float, float]],
    e_map: dict[int, tuple[float, float]],
    w_map: dict[int, tuple[float, float]],
    dt_tgt: float,
    thresholds: EventThresholdsV2,
) -> dict[str, object]:
    """Run independent per-arm priority FSM: ARM_EXTENDED (1) > ELEVATED_OSC (2) > ELEVATED_HOLD (3)."""
    valid_arm_bins = sorted(set(s_map) & set(e_map) & set(w_map))
    valid_wrist_bins = sorted(set(s_map) & set(w_map))

    # 1. ARM_EXTENDED hysteresis (requires shoulder, elbow, wrist)
    ext_active: set[int] = set()
    in_ext = False
    prev_b: int | None = None
    for b in valid_arm_bins:
        if prev_b is not None and (b - prev_b) > 1:
            in_ext = False  # gap terminates active state
        ps, pe, pw = s_map[b], e_map[b], w_map[b]
        arm_len = math.hypot(pw[0] - ps[0], pw[1] - ps[1])
        seg_sum = math.hypot(pe[0] - ps[0], pe[1] - ps[1]) + math.hypot(pw[0] - pe[0], pw[1] - pe[1])
        straight = arm_len / max(seg_sum, 1e-6)
        if not in_ext:
            in_ext = straight >= thresholds.straight_enter and arm_len >= thresholds.len_enter
        else:
            in_ext = not (straight <= thresholds.straight_exit or arm_len <= thresholds.len_exit)
        if in_ext:
            ext_active.add(b)
        prev_b = b
    ext_events = _count_debounced_events_from_bins(
        sorted(ext_active), dt_tgt, thresholds.min_hold_ext_sec, thresholds.cooldown_sec
    )

    # 2. ELEVATED hysteresis (requires shoulder, wrist; y-down => positive = wrist above shoulder)
    elev_bins: list[int] = []
    in_elev = False
    prev_b = None
    for b in valid_wrist_bins:
        if prev_b is not None and (b - prev_b) > 1:
            in_elev = False
        elev = s_map[b][1] - w_map[b][1]
        if not in_elev:
            in_elev = elev >= thresholds.elev_enter
        else:
            in_elev = elev > thresholds.elev_exit
        if in_elev:
            elev_bins.append(b)
        prev_b = b

    # 3. Qualifying ELEVATED_OSC contiguous segments (priority 2; strictly excludes ARM_EXTENDED)
    elev_osc_bins = [b for b in elev_bins if b not in ext_active]
    osc_active: set[int] = set()
    osc_events = 0
    i = 0
    while i < len(elev_osc_bins):
        seg_start = i
        while i + 1 < len(elev_osc_bins) and elev_osc_bins[i + 1] == elev_osc_bins[i] + 1:
            i += 1
        seg_bins = elev_osc_bins[seg_start : i + 1]
        seg_dur = len(seg_bins) * dt_tgt
        if len(seg_bins) >= 4 and seg_dur >= thresholds.osc_min_dur_sec - 1e-9:
            # Count reversals independently on horizontal (x) and vertical (y) axes;
            # take the dominant axis so vertical oscillation is detected without double-counting diagonals.
            def _axis_reversals(axis_idx: int) -> int:
                coords = [w_map[b][axis_idx] for b in seg_bins]
                diffs = np.diff(np.asarray(coords, dtype=np.float64))
                signs = [int(np.sign(d)) for d in diffs if abs(d) >= thresholds.jit_floor]
                return sum(
                    1 for k in range(1, len(signs)) if signs[k] != 0 and signs[k] != signs[k - 1]
                )

            reversals = max(_axis_reversals(0), _axis_reversals(1))
            cycles = reversals / 2.0
            freq = cycles / seg_dur
            if (
                cycles >= thresholds.osc_min_cycles
                and thresholds.osc_freq_min_hz <= freq <= thresholds.osc_freq_max_hz
            ):
                osc_events += 1
                osc_active.update(seg_bins)
        i += 1

    # 4. ELEVATED_HOLD hysteresis (priority 3; suppressed by ARM_EXTENDED and ELEVATED_OSC)
    elev_set = set(elev_bins)
    hold_active: list[int] = []
    in_hold = False
    prev_b = None
    for b in valid_wrist_bins:
        if prev_b is not None and (b - prev_b) > 1:
            in_hold = False
        speed = 0.0
        if prev_b is not None and b == prev_b + 1:
            pw0, pw1 = w_map[prev_b], w_map[b]
            speed = math.hypot(pw1[0] - pw0[0], pw1[1] - pw0[1]) / dt_tgt
        in_hold = run_elevated_wrist_hold_step(
            in_hold=in_hold,
            elev_cond=(b in elev_set),
            ext_cond=(b in ext_active),
            in_osc=(b in osc_active),
            speed=speed,
            thresholds=thresholds,
        )
        if in_hold:
            hold_active.append(b)
        prev_b = b
    hold_events = _count_debounced_events_from_bins(
        hold_active, dt_tgt, thresholds.min_hold_hold_sec, thresholds.cooldown_sec
    )

    return {
        "valid_arm_bins": set(valid_arm_bins),
        "valid_wrist_bins": set(valid_wrist_bins),
        "ext_active": ext_active,
        "ext_events": ext_events,
        "osc_events": osc_events,
        "hold_events": hold_events,
    }


def extract_pose_activity_v2_features(
    frames: Sequence[FrameLandmarks],
    spec: PreprocessingSpecV2,
    thresholds: EventThresholdsV2 | None = None,
) -> PoseActivityV2Result:
    """Extract the isolated 19-feature `pose_activity_v2.0.0` vector.

    Strictly ignores face, iris, hand, audio, and facial-affect modalities.
    Requires explicit `spec.source_fps_hz` (never silently assumes 30 FPS).
    """
    th = thresholds or EventThresholdsV2()
    warnings: list[str] = []
    src_below_target = spec.source_fps_hz < spec.target_fs_hz - 1e-9
    eff_f_max = (
        min(spec.spectral_max_freq_hz, 0.80 * (spec.source_fps_hz / 2.0))
        if src_below_target
        else spec.spectral_max_freq_hz
    )
    if src_below_target:
        warnings.append(
            f"source_fps_hz ({spec.source_fps_hz:.2f}) < target_fs_hz ({spec.target_fs_hz:.2f}); "
            f"spectral upper bound clamped to {eff_f_max:.2f} Hz."
        )
    if eff_f_max < spec.spectral_min_freq_hz:
        warnings.append(
            f"Effective spectral band [{spec.spectral_min_freq_hz:.2f}, {eff_f_max:.2f}] Hz is empty "
            f"at source_fps_hz={spec.source_fps_hz:.2f}; spectral features return None."
        )

    timestamps = [float(f.timestamp_sec) for f in frames]
    _validate_timestamps(timestamps, spec.source_fps_hz)

    joint_maps = [_extract_visible_joint_map(f, spec) for f in frames]
    scale_est = compute_clip_robust_torso_scale(joint_maps, spec)
    if scale_est.status != "ok" or scale_est.scale_value is None:
        return PoseActivityV2Result(
            success=False,
            status="scale_unreliable",
            features=PoseActivityV2Features(),
            scale_estimate=scale_est,
            source_fps_hz=spec.source_fps_hz,
            target_fs_hz=spec.target_fs_hz,
            source_fps_below_target=src_below_target,
            effective_spectral_max_hz=round(eff_f_max, 4),
            preprocessing_spec=spec,
            thresholds_used=th,
            warnings=warnings + scale_est.reasons,
        )

    s_clip = scale_est.scale_value

    # Per-frame mid-shoulder origin removal + clip-level P75 torso scaling.
    norm_series: dict[UpperBodyJointName, list[tuple[float, float] | None]] = {
        j: [] for j in ("head", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist")
    }
    for jm in joint_maps:
        ls, rs = jm["left_shoulder"], jm["right_shoulder"]
        if ls is None or rs is None:
            for j in norm_series:
                norm_series[j].append(None)
            continue
        ox, oy = 0.5 * (ls[0] + rs[0]), 0.5 * (ls[1] + rs[1])
        for j in norm_series:
            pt = jm[j]
            norm_series[j].append(((pt[0] - ox) / s_clip, (pt[1] - oy) / s_clip) if pt is not None else None)

    sos: np.ndarray | None = None
    padlen: int | None = None
    if spec.source_fps_hz > spec.target_fs_hz + 1e-9:
        sos, padlen = build_antialias_sos(spec)

    segs_by_joint: dict[UpperBodyJointName, list[_UniformSegment]] = {}
    dropped_total = 0
    regrid_total = 0
    for j, series in norm_series.items():
        segs, dropped, regridded = _split_and_resample_joint(timestamps, series, spec, sos, padlen)
        segs_by_joint[j] = segs
        dropped_total += dropped
        regrid_total += regridded

    if regrid_total > 0:
        warnings.append(
            f"Regridded {regrid_total} non-uniform segment(s) onto a uniform {spec.source_fps_hz:.2f} Hz grid "
            "before anti-alias filtering due to omitted frame timestamps."
        )
    if dropped_total > 0:
        warnings.append(
            f"Dropped {dropped_total} short segment(s) below source anti-alias filter requirement "
            f"(N <= padlen={padlen} at {spec.source_fps_hz:.2f} Hz)."
        )

    dt_tgt = 1.0 / spec.target_fs_hz
    min_spec_len = int(math.ceil(spec.min_spectral_segment_sec * spec.target_fs_hz))

    # Features 1-3: Order-independent mean squared velocity (with per-side minimum interval guard)
    min_ei = spec.min_energy_intervals_per_side
    e_lw, n_lw = _compute_joint_energy(segs_by_joint["left_wrist"], dt_tgt, min_ei)
    e_rw, n_rw = _compute_joint_energy(segs_by_joint["right_wrist"], dt_tgt, min_ei)
    e_le, n_le = _compute_joint_energy(segs_by_joint["left_elbow"], dt_tgt, min_ei)
    e_re, n_re = _compute_joint_energy(segs_by_joint["right_elbow"], dt_tgt, min_ei)
    for j_name, count in (("left_wrist", n_lw), ("right_wrist", n_rw), ("left_elbow", n_le), ("right_elbow", n_re)):
        if 0 < count < min_ei:
            warnings.append(
                f"Excluded {j_name} from unweighted energy mean ({count} < min_energy_intervals_per_side={min_ei})."
            )
    wrist_energy = (
        float(np.mean([v for v in (e_lw, e_rw) if v is not None]))
        if (e_lw is not None or e_rw is not None)
        else None
    )
    elbow_energy = (
        float(np.mean([v for v in (e_le, e_re) if v is not None]))
        if (e_le is not None or e_re is not None)
        else None
    )
    head_energy, _ = _compute_joint_energy(segs_by_joint["head"], dt_tgt, 1)

    # Features 4-7: Deterministic clip-level side-selected spectral features
    lw_r, lw_f = _compute_joint_spectral(
        segs_by_joint["left_wrist"], fs=spec.target_fs_hz, min_seg_len=min_spec_len,
        f_min=spec.spectral_min_freq_hz, f_max=eff_f_max, near_zero_var_tol=th.near_zero_var_tol,
    )
    rw_r, rw_f = _compute_joint_spectral(
        segs_by_joint["right_wrist"], fs=spec.target_fs_hz, min_seg_len=min_spec_len,
        f_min=spec.spectral_min_freq_hz, f_max=eff_f_max, near_zero_var_tol=th.near_zero_var_tol,
    )
    if lw_r is not None and (rw_r is None or lw_r >= rw_r):
        wrist_spec_ratio, wrist_dom_freq = lw_r, lw_f
    elif rw_r is not None:
        wrist_spec_ratio, wrist_dom_freq = rw_r, rw_f
    else:
        wrist_spec_ratio, wrist_dom_freq = None, None

    le_r, _ = _compute_joint_spectral(
        segs_by_joint["left_elbow"], fs=spec.target_fs_hz, min_seg_len=min_spec_len,
        f_min=spec.spectral_min_freq_hz, f_max=eff_f_max, near_zero_var_tol=th.near_zero_var_tol,
    )
    re_r, _ = _compute_joint_spectral(
        segs_by_joint["right_elbow"], fs=spec.target_fs_hz, min_seg_len=min_spec_len,
        f_min=spec.spectral_min_freq_hz, f_max=eff_f_max, near_zero_var_tol=th.near_zero_var_tol,
    )
    if le_r is not None and (re_r is None or le_r >= re_r):
        elbow_spec_ratio = le_r
    elif re_r is not None:
        elbow_spec_ratio = re_r
    else:
        elbow_spec_ratio = None

    head_spec_ratio, _ = _compute_joint_spectral(
        segs_by_joint["head"], fs=spec.target_fs_hz, min_seg_len=min_spec_len,
        f_min=spec.spectral_min_freq_hz, f_max=eff_f_max, near_zero_var_tol=th.near_zero_var_tol,
    )

    # Features 8-13: Single deterministic winning tuple per group
    w_per, w_peak, w_period = _select_group_autocorr(
        [("left_wrist", segs_by_joint["left_wrist"]), ("right_wrist", segs_by_joint["right_wrist"])],
        fs=spec.target_fs_hz, min_seg_len=min_spec_len, thresholds=th,
    )
    h_per, h_peak, h_period = _select_group_autocorr(
        [("head", segs_by_joint["head"])],
        fs=spec.target_fs_hz, min_seg_len=min_spec_len, thresholds=th,
    )

    # Feature 14: Bilateral wrist speed correlation
    lw_map = _segments_to_grid_map(segs_by_joint["left_wrist"], dt_tgt)
    rw_map = _segments_to_grid_map(segs_by_joint["right_wrist"], dt_tgt)
    bilat_corr = _compute_bilateral_wrist_speed_corr(
        lw_map, rw_map, dt_tgt, spec.min_corr_pairs, th.near_zero_std_tol
    )

    # Feature 15: Head sway RMS
    head_pts = [pt for seg in segs_by_joint["head"] for pt in seg.values]
    if len(head_pts) >= spec.min_head_sway_frames:
        h_arr = np.asarray(head_pts, dtype=np.float64)
        var_x = float(np.var(h_arr[:, 0], ddof=0))
        var_y = float(np.var(h_arr[:, 1], ddof=0))
        head_sway = 0.0 if (var_x + var_y) < th.near_zero_var_tol else math.sqrt(var_x + var_y)
    else:
        head_sway = None

    # Features 16-19: Independent L/R event FSMs & consistent frame-bin exposure times
    ls_map = _segments_to_grid_map(segs_by_joint["left_shoulder"], dt_tgt)
    rs_map = _segments_to_grid_map(segs_by_joint["right_shoulder"], dt_tgt)
    le_map = _segments_to_grid_map(segs_by_joint["left_elbow"], dt_tgt)
    re_map = _segments_to_grid_map(segs_by_joint["right_elbow"], dt_tgt)

    left_res = _evaluate_arm_fsms(ls_map, le_map, lw_map, dt_tgt, th)
    right_res = _evaluate_arm_fsms(rs_map, re_map, rw_map, dt_tgt, th)

    l_arm_b: set[int] = left_res["valid_arm_bins"]  # type: ignore[assignment]
    r_arm_b: set[int] = right_res["valid_arm_bins"]  # type: ignore[assignment]
    l_wr_b: set[int] = left_res["valid_wrist_bins"]  # type: ignore[assignment]
    r_wr_b: set[int] = right_res["valid_wrist_bins"]  # type: ignore[assignment]

    arm_union_sec = len(l_arm_b | r_arm_b) * dt_tgt
    arm_side_sum_sec = (len(l_arm_b) + len(r_arm_b)) * dt_tgt
    wrist_union_sec = len(l_wr_b | r_wr_b) * dt_tgt
    wrist_side_sum_sec = (len(l_wr_b) + len(r_wr_b)) * dt_tgt

    exposure = ExposureStatsV2(
        dt_sec=dt_tgt,
        arm_union_sec=arm_union_sec,
        arm_side_sum_sec=arm_side_sum_sec,
        wrist_union_sec=wrist_union_sec,
        wrist_side_sum_sec=wrist_side_sum_sec,
        left_arm_sec=len(l_arm_b) * dt_tgt,
        right_arm_sec=len(r_arm_b) * dt_tgt,
        left_wrist_sec=len(l_wr_b) * dt_tgt,
        right_wrist_sec=len(r_wr_b) * dt_tgt,
    )

    if arm_union_sec >= spec.min_event_exposure_sec - 1e-9:
        ext_union: set[int] = left_res["ext_active"] | right_res["ext_active"]  # type: ignore[operator]
        arm_ext_ratio = (len(ext_union) * dt_tgt) / arm_union_sec
        arm_ext_rate = (
            int(left_res["ext_events"]) + int(right_res["ext_events"])  # type: ignore[arg-type]
        ) / (arm_side_sum_sec / 60.0)
    else:
        arm_ext_ratio = None
        arm_ext_rate = None

    if wrist_union_sec >= spec.min_event_exposure_sec - 1e-9:
        wrist_osc_rate = (
            int(left_res["osc_events"]) + int(right_res["osc_events"])  # type: ignore[arg-type]
        ) / (wrist_side_sum_sec / 60.0)
        wrist_hold_rate = (
            int(left_res["hold_events"]) + int(right_res["hold_events"])  # type: ignore[arg-type]
        ) / (wrist_side_sum_sec / 60.0)
    else:
        wrist_osc_rate = None
        wrist_hold_rate = None

    features = PoseActivityV2Features(
        wrist_movement_energy=wrist_energy,
        elbow_movement_energy=elbow_energy,
        head_movement_energy=head_energy,
        wrist_spectral_peak_ratio=wrist_spec_ratio,
        wrist_dominant_freq_hz=wrist_dom_freq,
        elbow_spectral_peak_ratio=elbow_spec_ratio,
        head_spectral_peak_ratio=head_spec_ratio,
        wrist_is_periodic=w_per,
        wrist_autocorr_peak_strength=w_peak,
        wrist_autocorr_period_sec=w_period,
        head_is_periodic=h_per,
        head_autocorr_peak_strength=h_peak,
        head_autocorr_period_sec=h_period,
        bilateral_wrist_speed_corr=bilat_corr,
        head_sway_rms=head_sway,
        arm_extended_duration_ratio=arm_ext_ratio,
        arm_extended_event_rate_per_min=arm_ext_rate,
        elevated_wrist_osc_rate_per_min=wrist_osc_rate,
        elevated_wrist_hold_rate_per_min=wrist_hold_rate,
    )

    any_valid = any(v is not None for v in features.to_ordered_dict().values())
    return PoseActivityV2Result(
        success=any_valid,
        status="ok" if any_valid else "insufficient_data",
        features=features,
        scale_estimate=scale_est,
        exposure_stats=exposure,
        source_fps_hz=spec.source_fps_hz,
        target_fs_hz=spec.target_fs_hz,
        source_fps_below_target=src_below_target,
        effective_spectral_max_hz=round(eff_f_max, 4),
        filter_padlen_src=padlen,
        short_segments_dropped_antialias=dropped_total,
        preprocessing_spec=spec,
        thresholds_used=th,
        warnings=warnings,
    )
