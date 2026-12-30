"""Isolated pose_activity_v3.0.0 full-body preprocessing and 24-feature extraction pipeline.

STRICT ISOLATION NOTICE:
- Completely independent from v0.4.0, v1.0.0, and v2.0.0 (`pose_activity_v2.py`).
- NOT integrated into FastAPI, frontend, database, or live inference.
- Pose-only motor-activity representation for research ONLY; never claims ASD diagnosis or clinical validity.
- All provisional temporal/filtering defaults are explicitly marked uncalibrated (`provisional_thresholds: True`).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator
from scipy.signal import butter, sosfiltfilt

POSE_ACTIVITY_V3_SCHEMA_VERSION = "3.0.0"

POSE_ACTIVITY_V3_FEATURE_NAMES: tuple[str, ...] = (
    # Group A — Lower-body & joint angles (deg, [0, 180])
    "knee_angle_mean_deg",
    "knee_angle_min_deg",
    "knee_angle_asymmetry_deg",
    "hip_angle_mean_deg",
    "ankle_angle_mean_deg",
    # Group B — Trunk orientation, twist proxy & posture ratios
    "trunk_inclination_mean_deg",
    "trunk_inclination_std_deg",
    "shoulder_hip_width_ratio_mean",
    "shoulder_hip_width_ratio_std",
    "pelvis_height_ratio_mean",
    "pelvis_height_ratio_std",
    "stance_width_ratio_mean",
    "ankle_elevation_asymmetry_ratio",
    # Group C — Postural stability & whole-body sway (torso units)
    "pelvis_sway_rms_x",
    "head_above_pelvis_sway_rms",
    # Group D — Decomposed movement energy (torso^2/s^2 & [0, 1] fraction)
    "upper_body_energy",
    "lower_body_energy",
    "whole_body_energy",
    "upper_to_total_energy_fraction",
    # Group E — Limb & upper-lower coordination ([-1, 1])
    "bilateral_wrist_speed_corr",
    "bilateral_knee_speed_corr",
    "upper_lower_speed_corr",
    # Group F — Temporal / rhythmic signatures (Hz)
    "dominant_wrist_freq_hz",
    "dominant_pelvis_freq_hz",
)

FullBodyJointNameV3 = Literal[
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_foot",
    "right_foot",
]

FULL_BODY_JOINT_NAMES_V3: tuple[FullBodyJointNameV3, ...] = (
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
    "left_foot",
    "right_foot",
)

# Verified empirically against MMASD ROMP2D bone-length hierarchy and y-down ordering
SMPL24_TO_V3_INDEX: dict[FullBodyJointNameV3, int] = {
    "head": 15,
    "left_shoulder": 16,
    "right_shoulder": 17,
    "left_elbow": 18,
    "right_elbow": 19,
    "left_wrist": 20,
    "right_wrist": 21,
    "left_hip": 1,
    "right_hip": 2,
    "left_knee": 4,
    "right_knee": 5,
    "left_ankle": 7,
    "right_ankle": 8,
    "left_foot": 10,
    "right_foot": 11,
}

# Canonical MediaPipe Pose 33-landmark equivalents (verified 1:1 except approximate head & foot_index)
MEDIAPIPE33_TO_V3_INDEX: dict[FullBodyJointNameV3, int] = {
    "head": 0,            # fallback proxy: ears (7,8) -> eyes (2,5) -> nose (0)
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_foot": 31,      # left_foot_index (toe proxy for SMPL foot center)
    "right_foot": 32,     # right_foot_index (toe proxy for SMPL foot center)
}

_UPPER_ENERGY_JOINTS: tuple[FullBodyJointNameV3, ...] = (
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
)
_LOWER_ENERGY_JOINTS: tuple[FullBodyJointNameV3, ...] = (
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)
_WHOLE_ENERGY_JOINTS: tuple[FullBodyJointNameV3, ...] = ("head",) + _UPPER_ENERGY_JOINTS + _LOWER_ENERGY_JOINTS


class _StrictV3Model(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class FullBodyFrameV3(_StrictV3Model):
    """Canonical 15-joint 2D full-body frame representation (y-down image convention)."""

    frame_index: int = Field(ge=0)
    timestamp_sec: float = Field(ge=0.0)
    joints: dict[FullBodyJointNameV3, tuple[float, float] | None] = Field(default_factory=dict)
    source_backend: Literal["romp_smpl24", "mediapipe_pose33", "synthetic"] = "synthetic"

    @model_validator(mode="after")
    def _validate_points(self) -> FullBodyFrameV3:
        for name, pt in self.joints.items():
            if pt is not None:
                if not (math.isfinite(pt[0]) and math.isfinite(pt[1])):
                    raise ValueError(f"Joint '{name}' has non-finite coordinate: {pt}.")
        return self


class PreprocessingSpecV3(_StrictV3Model):
    """Explicit preprocessing contract for pose_activity_v3.0.0.

    `source_fps_hz` is REQUIRED with NO silent default.
    """

    source_fps_hz: float = Field(gt=0.0, le=240.0)
    target_fs_hz: float = Field(default=15.0, gt=0.0, le=60.0)
    antialias_order: int = Field(default=6, ge=2, le=12)
    antialias_cutoff_hz: float = Field(default=6.0, gt=0.0)
    ema_alpha_15hz: float = Field(default=0.60, gt=0.0, le=1.0)
    max_gap_sec: float = Field(default=0.20, ge=0.0, le=2.0)
    min_torso_valid_frames: int = Field(default=15, ge=2)
    min_torso_valid_ratio: float = Field(default=0.30, gt=0.0, le=1.0)
    max_torso_iqr_over_median: float = Field(default=0.60, gt=0.0)
    oblique_ratio_flag: float = Field(default=3.50, gt=0.0)
    min_angle_frames: int = Field(default=15, ge=1)
    min_posture_frames: int = Field(default=15, ge=1)
    min_sway_frames: int = Field(default=15, ge=2)
    min_energy_intervals_per_joint: int = Field(default=15, ge=1)
    min_corr_pairs: int = Field(default=30, ge=3)
    min_spectral_segment_sec: float = Field(default=3.0, gt=0.0)
    wrist_spectral_min_hz: float = Field(default=0.67, gt=0.0)
    pelvis_spectral_min_hz: float = Field(default=0.33, gt=0.0)
    spectral_max_hz: float = Field(default=5.0, gt=0.0)
    near_zero_std_tol: float = Field(default=1e-6, gt=0.0)
    near_zero_var_tol: float = Field(default=1e-12, gt=0.0)
    normalization_eps: float = Field(default=1e-4, gt=0.0)
    scale_mode: Literal["clip_fullbody_torso_p75"] = "clip_fullbody_torso_p75"
    provisional_thresholds: Literal[True] = True

    @model_validator(mode="after")
    def _validate_spec(self) -> PreprocessingSpecV3:
        if not math.isclose(self.near_zero_std_tol ** 2, self.near_zero_var_tol, rel_tol=1e-6):
            raise ValueError("near_zero_var_tol must match near_zero_std_tol ** 2.")
        if self.wrist_spectral_min_hz >= self.spectral_max_hz:
            raise ValueError("wrist_spectral_min_hz must be < spectral_max_hz.")
        if self.pelvis_spectral_min_hz >= self.spectral_max_hz:
            raise ValueError("pelvis_spectral_min_hz must be < spectral_max_hz.")
        if self.source_fps_hz > self.target_fs_hz:
            if self.antialias_cutoff_hz >= self.source_fps_hz / 2.0:
                raise ValueError("antialias_cutoff_hz must be < source Nyquist (source_fps_hz / 2).")
            if self.antialias_cutoff_hz >= self.target_fs_hz / 2.0:
                raise ValueError("antialias_cutoff_hz must be < target Nyquist (target_fs_hz / 2).")
        return self


class ScaleEstimateV3(_StrictV3Model):
    """Clip-level 2D projected torso-length scale diagnostics (retains oblique views; sensitive to foreshortening/bending/tilt)."""

    status: Literal["ok", "scale_unreliable"]
    scale_mode: Literal["clip_fullbody_torso_p75"] = "clip_fullbody_torso_p75"
    scale_value: float | None = Field(default=None, gt=0.0)
    total_frames: int = Field(ge=0)
    valid_torso_frames: int = Field(ge=0)
    valid_torso_ratio: float = Field(ge=0.0, le=1.0)
    iqr_over_median: float | None = Field(default=None, ge=0.0)
    median_torso_over_shoulder: float | None = Field(default=None, gt=0.0)
    is_oblique_view: bool = False
    reasons: list[str] = Field(default_factory=list)


class PoseActivityV3Features(_StrictV3Model):
    """Standalone 24-feature vector for pose_activity_v3.0.0."""

    knee_angle_mean_deg: float | None = None
    knee_angle_min_deg: float | None = None
    knee_angle_asymmetry_deg: float | None = None
    hip_angle_mean_deg: float | None = None
    ankle_angle_mean_deg: float | None = None
    trunk_inclination_mean_deg: float | None = None
    trunk_inclination_std_deg: float | None = None
    shoulder_hip_width_ratio_mean: float | None = None
    shoulder_hip_width_ratio_std: float | None = None
    pelvis_height_ratio_mean: float | None = None
    pelvis_height_ratio_std: float | None = None
    stance_width_ratio_mean: float | None = None
    ankle_elevation_asymmetry_ratio: float | None = None
    pelvis_sway_rms_x: float | None = None
    head_above_pelvis_sway_rms: float | None = None
    upper_body_energy: float | None = None
    lower_body_energy: float | None = None
    whole_body_energy: float | None = None
    upper_to_total_energy_fraction: float | None = None
    bilateral_wrist_speed_corr: float | None = None
    bilateral_knee_speed_corr: float | None = None
    upper_lower_speed_corr: float | None = None
    dominant_wrist_freq_hz: float | None = None
    dominant_pelvis_freq_hz: float | None = None

    @model_validator(mode="after")
    def _check_finite(self) -> PoseActivityV3Features:
        for name in POSE_ACTIVITY_V3_FEATURE_NAMES:
            val = getattr(self, name)
            if val is not None and not math.isfinite(val):
                raise ValueError(f"Feature '{name}' must be finite or None, got {val}.")
        return self

    def to_ordered_dict(self) -> dict[str, float | None]:
        return {name: getattr(self, name) for name in POSE_ACTIVITY_V3_FEATURE_NAMES}


class PoseActivityV3Result(_StrictV3Model):
    """Complete isolated extraction result for pose_activity_v3.0.0."""

    schema_version: Literal["3.0.0"] = POSE_ACTIVITY_V3_SCHEMA_VERSION
    success: bool
    status: Literal["ok", "scale_unreliable", "insufficient_data"]
    features: PoseActivityV3Features
    scale_estimate: ScaleEstimateV3
    source_fps_hz: float
    target_fs_hz: float
    source_fps_below_target: bool = False
    effective_spectral_max_hz: float
    filter_padlen_src: int | None = None
    short_segments_dropped_antialias: int = 0
    regridded_segments: int = 0
    preprocessing_spec: PreprocessingSpecV3
    warnings: list[str] = Field(default_factory=list)


def from_romp_smpl24(
    person_coords: np.ndarray,
    *,
    frame_index: int,
    timestamp_sec: float,
    treat_origin_zero_as_missing: bool = True,
) -> FullBodyFrameV3:
    """Convert one tracked person's SMPL-24 `(24, >=2)` array into `FullBodyFrameV3`."""
    arr = np.asarray(person_coords, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] < 22 or arr.shape[1] < 2:
        raise ValueError(f"Expected SMPL-24 array of shape (>=22, >=2), got {arr.shape}.")
    joints: dict[FullBodyJointNameV3, tuple[float, float] | None] = {}
    for name, idx in SMPL24_TO_V3_INDEX.items():
        if idx >= arr.shape[0]:
            joints[name] = None
            continue
        x, y = float(arr[idx, 0]), float(arr[idx, 1])
        if not (math.isfinite(x) and math.isfinite(y)):
            joints[name] = None
        elif treat_origin_zero_as_missing and x == 0.0 and y == 0.0:
            joints[name] = None
        else:
            joints[name] = (x, y)
    return FullBodyFrameV3(
        frame_index=frame_index,
        timestamp_sec=timestamp_sec,
        joints=joints,
        source_backend="romp_smpl24",
    )


def from_mediapipe_pose33(
    landmarks: Sequence[Any],
    *,
    frame_index: int,
    timestamp_sec: float,
    min_visibility: float = 0.50,
) -> FullBodyFrameV3:
    """Convert MediaPipe Pose 33 landmarks (objects with x, y, optional visibility/presence) to `FullBodyFrameV3`."""
    def _valid_pt(idx: int) -> tuple[float, float] | None:
        if idx >= len(landmarks):
            return None
        lm = landmarks[idx]
        x = float(lm["x"] if isinstance(lm, dict) else lm.x)
        y = float(lm["y"] if isinstance(lm, dict) else lm.y)
        vis = lm.get("visibility") if isinstance(lm, dict) else getattr(lm, "visibility", None)
        pres = lm.get("presence") if isinstance(lm, dict) else getattr(lm, "presence", None)
        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        if vis is not None and float(vis) < min_visibility:
            return None
        if pres is not None and float(pres) < min_visibility:
            return None
        return (x, y)

    joints: dict[FullBodyJointNameV3, tuple[float, float] | None] = {}
    for name, idx in MEDIAPIPE33_TO_V3_INDEX.items():
        if name == "head":
            # cranium_proxy: ear mid -> eye mid -> nose
            le, re = _valid_pt(7), _valid_pt(8)
            ly, ry = _valid_pt(2), _valid_pt(5)
            if le is not None and re is not None:
                joints["head"] = (0.5 * (le[0] + re[0]), 0.5 * (le[1] + re[1]))
            elif ly is not None and ry is not None:
                joints["head"] = (0.5 * (ly[0] + ry[0]), 0.5 * (ly[1] + ry[1]))
            else:
                joints["head"] = _valid_pt(0)
        else:
            joints[name] = _valid_pt(idx)
    return FullBodyFrameV3(
        frame_index=frame_index,
        timestamp_sec=timestamp_sec,
        joints=joints,
        source_backend="mediapipe_pose33",
    )


def compute_sos_padlen(sos: np.ndarray) -> int:
    """Compute SciPy `sosfiltfilt` default `padlen` dynamically from the actual SOS array."""
    n_sections = int(sos.shape[0])
    ntaps = 2 * n_sections + 1 - int(min((sos[:, 2] == 0).sum(), (sos[:, 5] == 0).sum()))
    return 3 * ntaps


def build_antialias_sos(spec: PreprocessingSpecV3) -> tuple[np.ndarray, int]:
    sos = butter(
        spec.antialias_order,
        spec.antialias_cutoff_hz,
        btype="low",
        fs=spec.source_fps_hz,
        output="sos",
    )
    return sos, compute_sos_padlen(sos)


def _validate_timestamps(
    timestamps: Sequence[float],
    source_fps_hz: float,
    rel_tol: float = 0.05,
) -> None:
    """Reject non-finite, duplicate, decreasing timestamps and >5% median-interval mismatch vs source_fps_hz."""
    for i, t in enumerate(timestamps):
        if not math.isfinite(t):
            raise ValueError(f"Non-finite timestamp at index {i}: {t}.")
        if i > 0 and t <= timestamps[i - 1]:
            raise ValueError(
                f"Timestamps must be strictly increasing; index {i} ({t:.6f}s) <= {timestamps[i - 1]:.6f}s."
            )
    if len(timestamps) >= 2:
        med_dt = float(np.median(np.diff(np.asarray(timestamps, dtype=np.float64))))
        expected_dt = 1.0 / source_fps_hz
        if abs(med_dt - expected_dt) / expected_dt > rel_tol:
            implied = (1.0 / med_dt) if med_dt > 0.0 else float("inf")
            raise ValueError(
                f"Timestamp median interval ({med_dt:.6f}s, ~{implied:.2f} Hz) disagrees with "
                f"source_fps_hz={source_fps_hz:.2f} Hz (tol={rel_tol:.0%})."
            )


def _midpoint(
    a: tuple[float, float] | None,
    b: tuple[float, float] | None,
) -> tuple[float, float] | None:
    if a is None or b is None:
        return None
    return (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))


def _dist(
    a: tuple[float, float] | None,
    b: tuple[float, float] | None,
) -> float | None:
    if a is None or b is None:
        return None
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _interior_angle_deg(
    a: tuple[float, float] | None,
    b: tuple[float, float] | None,
    c: tuple[float, float] | None,
    eps: float = 1e-6,
) -> float | None:
    """Interior angle ∠ABC in degrees `[0, 180]`, returning `None` if either segment is degenerate."""
    if a is None or b is None or c is None:
        return None
    u_x, u_y = a[0] - b[0], a[1] - b[1]
    v_x, v_y = c[0] - b[0], c[1] - b[1]
    nu = math.hypot(u_x, u_y)
    nv = math.hypot(v_x, v_y)
    if nu <= eps or nv <= eps:
        return None
    cos_t = max(-1.0, min(1.0, (u_x * v_x + u_y * v_y) / (nu * nv)))
    return math.degrees(math.acos(cos_t))


def compute_clip_fullbody_torso_scale(
    frames: Sequence[FullBodyFrameV3],
    spec: PreprocessingSpecV3,
) -> ScaleEstimateV3:
    """Compute clip P75 2D projected torso scale (`mid(shoulders)` to `mid(hips)`).

    Note: 2D projected torso length is NOT universally yaw- or foreshortening-invariant; it is
    sensitive to perspective projection, camera elevation, lateral tilt, and forward bending/crouching.
    Oblique/sideways views (`median(tl/sw) > oblique_ratio_flag` or collapsed `sw`) are
    FLAGGED via `is_oblique_view=True` rather than discarded as `scale_unreliable`, avoiding
    the v2 MNAR exclusion of sideways `maracas_*` recordings.
    """
    total = len(frames)
    torso_lengths: list[float] = []
    ratios_tl_sw: list[float] = []

    for fr in frames:
        ls = fr.joints.get("left_shoulder")
        rs = fr.joints.get("right_shoulder")
        lh = fr.joints.get("left_hip")
        rh = fr.joints.get("right_hip")
        sm = _midpoint(ls, rs)
        hm = _midpoint(lh, rh)
        tl = _dist(sm, hm)
        if tl is None or not math.isfinite(tl) or tl <= spec.normalization_eps:
            continue
        torso_lengths.append(tl)
        sw = _dist(ls, rs)
        if sw is not None and math.isfinite(sw) and sw > spec.normalization_eps:
            ratios_tl_sw.append(tl / sw)

    valid_n = len(torso_lengths)
    valid_ratio = (valid_n / float(total)) if total > 0 else 0.0
    min_needed = max(spec.min_torso_valid_frames, int(math.ceil(spec.min_torso_valid_ratio * total)))
    reasons: list[str] = []

    if total == 0 or valid_n < min_needed:
        reasons.append(f"Insufficient valid torso frames: {valid_n}/{total} (min: {min_needed}).")
        return ScaleEstimateV3(
            status="scale_unreliable",
            scale_value=None,
            total_frames=total,
            valid_torso_frames=valid_n,
            valid_torso_ratio=round(valid_ratio, 4),
            reasons=reasons,
        )

    arr = np.asarray(torso_lengths, dtype=np.float64)
    med_tl = float(np.median(arr))
    q25, q75 = float(np.percentile(arr, 25)), float(np.percentile(arr, 75))
    iqr_over_med = (q75 - q25) / max(med_tl, spec.normalization_eps)
    med_ratio = float(np.median(ratios_tl_sw)) if ratios_tl_sw else None
    is_oblique = (
        len(ratios_tl_sw) < min_needed
        or (med_ratio is not None and med_ratio > spec.oblique_ratio_flag)
    )

    if iqr_over_med > spec.max_torso_iqr_over_median:
        reasons.append(
            f"Unstable torso scale (IQR/median={iqr_over_med:.3f} > {spec.max_torso_iqr_over_median:.3f})."
        )
    if q75 <= spec.normalization_eps:
        reasons.append("Clip P75 torso scale collapsed below normalization_eps.")

    return ScaleEstimateV3(
        status="scale_unreliable" if reasons else "ok",
        scale_value=None if reasons else q75,
        total_frames=total,
        valid_torso_frames=valid_n,
        valid_torso_ratio=round(valid_ratio, 4),
        iqr_over_median=round(iqr_over_med, 4),
        median_torso_over_shoulder=round(med_ratio, 4) if med_ratio is not None else None,
        is_oblique_view=is_oblique,
        reasons=reasons,
    )


def _interpolate_short_gaps(
    timestamps: Sequence[float],
    series: Sequence[tuple[float, float] | None],
    max_gap_sec: float,
) -> list[tuple[float, float] | None]:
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
        t_prev, t_next = timestamps[start - 1], timestamps[end]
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
    timestamps: np.ndarray
    values: np.ndarray  # shape (M, 2)


def _split_and_resample(
    timestamps: Sequence[float],
    series: Sequence[tuple[float, float] | None],
    spec: PreprocessingSpecV3,
    sos: np.ndarray | None,
    padlen: int | None,
) -> tuple[list[_UniformSegment], int, int]:
    filled = _interpolate_short_gaps(timestamps, series, spec.max_gap_sec)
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
        if needs_aa:
            assert sos is not None and padlen is not None
            if float(np.max(np.abs(np.diff(ts_arr) - dt_src))) > 0.05 * dt_src:
                regrid_count += 1
                n_src = int(math.floor((ts_arr[-1] - ts_arr[0] + 1e-9) / dt_src)) + 1
                uni_t = ts_arr[0] + np.arange(n_src, dtype=np.float64) * dt_src
                uni_v = np.empty((len(uni_t), 2), dtype=np.float64)
                uni_v[:, 0] = np.interp(uni_t, ts_arr, vs_arr[:, 0])
                uni_v[:, 1] = np.interp(uni_t, ts_arr, vs_arr[:, 1])
                ts_arr, vs_arr = uni_t, uni_v
            if len(ts_arr) <= padlen:
                dropped_aa += 1
                continue
            filtered = np.empty_like(vs_arr)
            filtered[:, 0] = sosfiltfilt(sos, vs_arr[:, 0])
            filtered[:, 1] = sosfiltfilt(sos, vs_arr[:, 1])
        else:
            filtered = vs_arr

        idx_start = int(math.ceil((ts_arr[0] - 1e-9) / dt_tgt))
        idx_end = int(math.floor((ts_arr[-1] + 1e-9) / dt_tgt))
        if idx_end < idx_start:
            continue
        grid_t = np.arange(idx_start, idx_end + 1, dtype=np.float64) * dt_tgt
        res = np.empty((len(grid_t), 2), dtype=np.float64)
        res[:, 0] = np.interp(grid_t, ts_arr, filtered[:, 0])
        res[:, 1] = np.interp(grid_t, ts_arr, filtered[:, 1])

        alpha = spec.ema_alpha_15hz
        smoothed = np.empty_like(res)
        smoothed[0] = res[0]
        for k in range(1, len(res)):
            smoothed[k] = alpha * res[k] + (1.0 - alpha) * smoothed[k - 1]
        out_segs.append(_UniformSegment(start_time_sec=float(grid_t[0]), timestamps=grid_t, values=smoothed))

    return out_segs, dropped_aa, regrid_count


def _segments_to_grid_map(segments: Sequence[_UniformSegment], dt_tgt: float) -> dict[int, tuple[float, float]]:
    mapping: dict[int, tuple[float, float]] = {}
    for seg in segments:
        for t, pt in zip(seg.timestamps, seg.values):
            mapping[int(round(float(t) / dt_tgt))] = (float(pt[0]), float(pt[1]))
    return mapping


def _joint_energy(
    segments: Sequence[_UniformSegment],
    dt_tgt: float,
    min_intervals: int,
) -> tuple[float | None, int]:
    total_sum = 0.0
    total_cnt = 0
    for seg in segments:
        if len(seg.values) < 2:
            continue
        vel = np.diff(seg.values, axis=0) / dt_tgt
        sq = np.sum(vel ** 2, axis=1)
        total_sum += float(np.sum(sq))
        total_cnt += int(sq.size)
    if total_cnt < min_intervals:
        return None, total_cnt
    return total_sum / float(total_cnt), total_cnt


def _speed_map(gmap: dict[int, tuple[float, float]], dt_tgt: float) -> dict[int, float]:
    keys = sorted(gmap)
    out: dict[int, float] = {}
    for i in range(1, len(keys)):
        if keys[i] != keys[i - 1] + 1:
            continue
        p0, p1 = gmap[keys[i - 1]], gmap[keys[i]]
        out[keys[i]] = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) / dt_tgt
    return out


def _pair_speed_corr(
    s_a: dict[int, float],
    s_b: dict[int, float],
    min_pairs: int,
    near_zero_std_tol: float,
) -> float | None:
    common = sorted(set(s_a) & set(s_b))
    if len(common) < min_pairs:
        return None
    a = np.asarray([s_a[k] for k in common], dtype=np.float64)
    b = np.asarray([s_b[k] for k in common], dtype=np.float64)
    sa, sb = float(np.std(a)), float(np.std(b))
    if sa < near_zero_std_tol and sb < near_zero_std_tol:
        return 0.0
    if sa < near_zero_std_tol or sb < near_zero_std_tol:
        return None
    corr = float(np.corrcoef(a, b)[0, 1])
    return float(np.clip(corr, -1.0, 1.0)) if math.isfinite(corr) else None


def _dominant_freq_hz(
    segments: Sequence[_UniformSegment],
    *,
    fs: float,
    min_seg_len: int,
    f_min: float,
    f_max: float,
    near_zero_var_tol: float,
) -> tuple[float | None, float | None]:
    if f_max < f_min:
        return None, None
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
        idx = int(np.argmax(bp))
        ratios.append(float(np.clip(bp[idx] / ac_power, 0.0, 1.0)))
        freqs_dom.append(float(bf[idx]))
        weights.append(float(n))
    if not weights:
        return None, None
    w = np.asarray(weights, dtype=np.float64)
    return (
        float(np.sum(np.asarray(ratios) * w) / np.sum(w)),
        float(np.sum(np.asarray(freqs_dom) * w) / np.sum(w)),
    )


def _mean_or_none(vals: Sequence[float], min_n: int) -> float | None:
    return float(np.mean(vals)) if len(vals) >= min_n else None


def _std_or_none(vals: Sequence[float], min_n: int) -> float | None:
    return float(np.std(vals, ddof=0)) if len(vals) >= min_n else None


def extract_pose_activity_v3_features(
    frames: Sequence[FullBodyFrameV3],
    spec: PreprocessingSpecV3,
) -> PoseActivityV3Result:
    """Extract the isolated 24-feature `pose_activity_v3.0.0` full-body vector.

    Requires explicit `spec.source_fps_hz`. Never fabricates missing joints or silently assumes FPS.
    """
    warnings: list[str] = []
    src_below_target = spec.source_fps_hz < spec.target_fs_hz - 1e-9
    eff_f_max = (
        min(spec.spectral_max_hz, 0.80 * (spec.source_fps_hz / 2.0))
        if src_below_target
        else spec.spectral_max_hz
    )
    if src_below_target:
        warnings.append(
            f"source_fps_hz ({spec.source_fps_hz:.2f}) < target_fs_hz ({spec.target_fs_hz:.2f}); "
            f"spectral upper bound clamped to {eff_f_max:.2f} Hz."
        )
    if eff_f_max < spec.pelvis_spectral_min_hz:
        warnings.append(
            f"Pelvis spectral band [{spec.pelvis_spectral_min_hz:.2f}, {eff_f_max:.2f}] Hz is empty."
        )
    if eff_f_max < spec.wrist_spectral_min_hz:
        warnings.append(
            f"Wrist spectral band [{spec.wrist_spectral_min_hz:.2f}, {eff_f_max:.2f}] Hz is empty."
        )

    timestamps = [float(f.timestamp_sec) for f in frames]
    _validate_timestamps(timestamps, spec.source_fps_hz)

    scale_est = compute_clip_fullbody_torso_scale(frames, spec)
    if scale_est.status != "ok" or scale_est.scale_value is None:
        return PoseActivityV3Result(
            success=False,
            status="scale_unreliable",
            features=PoseActivityV3Features(),
            scale_estimate=scale_est,
            source_fps_hz=spec.source_fps_hz,
            target_fs_hz=spec.target_fs_hz,
            source_fps_below_target=src_below_target,
            effective_spectral_max_hz=round(eff_f_max, 4),
            preprocessing_spec=spec,
            warnings=warnings + scale_est.reasons,
        )

    if scale_est.is_oblique_view:
        warnings.append(
            "Oblique/sideways view detected (torso/shoulder ratio high or shoulders collapsed); "
            "retained using 2D projected torso-length normalization (sensitive to foreshortening, bending, and camera elevation)."
        )

    s_clip = scale_est.scale_value
    sos: np.ndarray | None = None
    padlen: int | None = None
    if spec.source_fps_hz > spec.target_fs_hz + 1e-9:
        sos, padlen = build_antialias_sos(spec)

    # Normalize all 15 joints relative to per-frame pelvis (mid-hip) origin & clip P75 torso scale.
    # For dynamic limb motion, pelvis-centered full-body coords keep lower & upper limbs in one frame.
    # (For `pelvis_sway_rms_x` and `dominant_pelvis_freq_hz`, pelvis is measured relative to ankle midpoint!)
    norm_series: dict[str, list[tuple[float, float] | None]] = {
        j: [] for j in FULL_BODY_JOINT_NAMES_V3
    }
    norm_series["pelvis_over_ankles"] = []

    for fr in frames:
        lh = fr.joints.get("left_hip")
        rh = fr.joints.get("right_hip")
        pelvis = _midpoint(lh, rh)
        if pelvis is None:
            for k in norm_series:
                norm_series[k].append(None)
            continue
        for j in FULL_BODY_JOINT_NAMES_V3:
            pt = fr.joints.get(j)
            norm_series[j].append(
                ((pt[0] - pelvis[0]) / s_clip, (pt[1] - pelvis[1]) / s_clip) if pt is not None else None
            )
        ankle_mid = _midpoint(fr.joints.get("left_ankle"), fr.joints.get("right_ankle"))
        if ankle_mid is not None:
            norm_series["pelvis_over_ankles"].append(
                ((pelvis[0] - ankle_mid[0]) / s_clip, (pelvis[1] - ankle_mid[1]) / s_clip)
            )
        else:
            norm_series["pelvis_over_ankles"].append(None)

    segs_by_joint: dict[str, list[_UniformSegment]] = {}
    dropped_total = 0
    regrid_total = 0
    for k, series in norm_series.items():
        segs, dropped, regridded = _split_and_resample(timestamps, series, spec, sos, padlen)
        segs_by_joint[k] = segs
        dropped_total += dropped
        regrid_total += regridded

    if regrid_total > 0:
        warnings.append(f"Regridded {regrid_total} non-uniform segment(s) before anti-alias filtering.")
    if dropped_total > 0:
        warnings.append(
            f"Dropped {dropped_total} short segment(s) below source AA padlen={padlen} at {spec.source_fps_hz:.2f} Hz."
        )

    dt_tgt = 1.0 / spec.target_fs_hz
    gmaps: dict[str, dict[int, tuple[float, float]]] = {
        k: _segments_to_grid_map(segs, dt_tgt) for k, segs in segs_by_joint.items()
    }
    all_bins = sorted(set().union(*gmaps.values())) if gmaps else []

    # Group A & B — Geometry & orientation computed on the smoothed uniform target grid
    knee_all: list[float] = []
    knee_asym: list[float] = []
    hip_all: list[float] = []
    ankle_all: list[float] = []
    trunk_inc: list[float] = []
    sw_hw_ratios: list[float] = []
    pelvis_h_ratios: list[float] = []
    stance_w_ratios: list[float] = []
    ankle_y_asym: list[float] = []
    pelvis_x_over_ankles: list[float] = []
    head_rel_pelvis_x: list[float] = []

    for b in all_bins:
        ls = gmaps["left_shoulder"].get(b)
        rs = gmaps["right_shoulder"].get(b)
        lh = gmaps["left_hip"].get(b)
        rh = gmaps["right_hip"].get(b)
        lk = gmaps["left_knee"].get(b)
        rk = gmaps["right_knee"].get(b)
        la = gmaps["left_ankle"].get(b)
        ra = gmaps["right_ankle"].get(b)
        lf = gmaps["left_foot"].get(b)
        rf = gmaps["right_foot"].get(b)
        hd = gmaps["head"].get(b)
        poa = gmaps["pelvis_over_ankles"].get(b)

        ka_l = _interior_angle_deg(lh, lk, la)
        ka_r = _interior_angle_deg(rh, rk, ra)
        if ka_l is not None:
            knee_all.append(ka_l)
        if ka_r is not None:
            knee_all.append(ka_r)
        if ka_l is not None and ka_r is not None:
            knee_asym.append(abs(ka_l - ka_r))

        ha_l = _interior_angle_deg(ls, lh, lk)
        ha_r = _interior_angle_deg(rs, rh, rk)
        if ha_l is not None:
            hip_all.append(ha_l)
        if ha_r is not None:
            hip_all.append(ha_r)

        aa_l = _interior_angle_deg(lk, la, lf)
        aa_r = _interior_angle_deg(rk, ra, rf)
        if aa_l is not None:
            ankle_all.append(aa_l)
        if aa_r is not None:
            ankle_all.append(aa_r)

        sm = _midpoint(ls, rs)
        hm = _midpoint(lh, rh)
        if sm is not None and hm is not None:
            dx, dy = sm[0] - hm[0], sm[1] - hm[1]
            mag = math.hypot(dx, dy)
            if mag > 1e-6:
                # Angle from image-space vertical-up vector (0, -1) in [0, 180] deg
                cos_v = max(-1.0, min(1.0, (-dy) / mag))
                trunk_inc.append(math.degrees(math.acos(cos_v)))

        sw = _dist(ls, rs)
        hw = _dist(lh, rh)
        if sw is not None and hw is not None and hw > spec.normalization_eps:
            sw_hw_ratios.append(sw / hw)

        if la is not None and ra is not None:
            stance_w_ratios.append(abs(la[0] - ra[0]))
            ankle_y_asym.append(abs(la[1] - ra[1]))
            if hm is not None:
                pelvis_h_ratios.append(0.5 * (la[1] + ra[1]) - hm[1])

        if poa is not None:
            pelvis_x_over_ankles.append(poa[0])
        if hd is not None and hm is not None:
            head_rel_pelvis_x.append(hd[0] - hm[0])

    knee_mean = _mean_or_none(knee_all, spec.min_angle_frames)
    knee_min = float(np.percentile(knee_all, 10)) if len(knee_all) >= spec.min_angle_frames else None
    knee_asym_mean = _mean_or_none(knee_asym, spec.min_angle_frames)
    hip_mean = _mean_or_none(hip_all, spec.min_angle_frames)
    ankle_mean = _mean_or_none(ankle_all, spec.min_angle_frames)

    trunk_mean = _mean_or_none(trunk_inc, spec.min_posture_frames)
    trunk_std = _std_or_none(trunk_inc, spec.min_posture_frames)
    swhw_mean = _mean_or_none(sw_hw_ratios, spec.min_posture_frames)
    swhw_std = _std_or_none(sw_hw_ratios, spec.min_posture_frames)
    pelv_h_mean = _mean_or_none(pelvis_h_ratios, spec.min_posture_frames)
    pelv_h_std = _std_or_none(pelvis_h_ratios, spec.min_posture_frames)
    stance_mean = _mean_or_none(stance_w_ratios, spec.min_posture_frames)
    ankle_y_mean = _mean_or_none(ankle_y_asym, spec.min_posture_frames)

    pelv_sway = (
        0.0
        if len(pelvis_x_over_ankles) >= spec.min_sway_frames and float(np.var(pelvis_x_over_ankles)) < spec.near_zero_var_tol
        else _std_or_none(pelvis_x_over_ankles, spec.min_sway_frames)
    )
    head_sway = (
        0.0
        if len(head_rel_pelvis_x) >= spec.min_sway_frames and float(np.var(head_rel_pelvis_x)) < spec.near_zero_var_tol
        else _std_or_none(head_rel_pelvis_x, spec.min_sway_frames)
    )

    # Group D — Decomposed movement energy (order-independent unweighted mean of valid joints)
    min_ei = spec.min_energy_intervals_per_joint
    j_energies: dict[str, float] = {}
    for j in _WHOLE_ENERGY_JOINTS:
        val, cnt = _joint_energy(segs_by_joint[j], dt_tgt, min_ei)
        if val is not None:
            j_energies[j] = val
        elif 0 < cnt < min_ei:
            warnings.append(f"Excluded {j} from energy mean ({cnt} < min_energy_intervals_per_joint={min_ei}).")

    u_vals = [j_energies[j] for j in _UPPER_ENERGY_JOINTS if j in j_energies]
    l_vals = [j_energies[j] for j in _LOWER_ENERGY_JOINTS if j in j_energies]
    w_vals = [j_energies[j] for j in _WHOLE_ENERGY_JOINTS if j in j_energies]
    e_upper = float(np.mean(u_vals)) if u_vals else None
    e_lower = float(np.mean(l_vals)) if l_vals else None
    e_whole = float(np.mean(w_vals)) if w_vals else None
    if e_upper is not None and e_lower is not None:
        e_sum = e_upper + e_lower
        e_frac = 0.0 if e_sum < spec.near_zero_var_tol else float(np.clip(e_upper / e_sum, 0.0, 1.0))
    else:
        e_frac = None

    # Group E — Limb & upper-lower speed correlations
    s_lw = _speed_map(gmaps["left_wrist"], dt_tgt)
    s_rw = _speed_map(gmaps["right_wrist"], dt_tgt)
    s_lk = _speed_map(gmaps["left_knee"], dt_tgt)
    s_rk = _speed_map(gmaps["right_knee"], dt_tgt)

    corr_wr = _pair_speed_corr(s_lw, s_rw, spec.min_corr_pairs, spec.near_zero_std_tol)
    corr_kn = _pair_speed_corr(s_lk, s_rk, spec.min_corr_pairs, spec.near_zero_std_tol)

    w_avg_speed: dict[int, float] = {}
    for k in set(s_lw) | set(s_rw):
        vals_k = [v for v in (s_lw.get(k), s_rw.get(k)) if v is not None]
        w_avg_speed[k] = float(np.mean(vals_k))
    k_avg_speed: dict[int, float] = {}
    for k in set(s_lk) | set(s_rk):
        vals_k = [v for v in (s_lk.get(k), s_rk.get(k)) if v is not None]
        k_avg_speed[k] = float(np.mean(vals_k))
    corr_ul = _pair_speed_corr(w_avg_speed, k_avg_speed, spec.min_corr_pairs, spec.near_zero_std_tol)

    # Group F — Temporal / rhythmic dominant frequencies
    min_spec_len = int(math.ceil(spec.min_spectral_segment_sec * spec.target_fs_hz))
    lw_r, lw_f = _dominant_freq_hz(
        segs_by_joint["left_wrist"], fs=spec.target_fs_hz, min_seg_len=min_spec_len,
        f_min=spec.wrist_spectral_min_hz, f_max=eff_f_max, near_zero_var_tol=spec.near_zero_var_tol,
    )
    rw_r, rw_f = _dominant_freq_hz(
        segs_by_joint["right_wrist"], fs=spec.target_fs_hz, min_seg_len=min_spec_len,
        f_min=spec.wrist_spectral_min_hz, f_max=eff_f_max, near_zero_var_tol=spec.near_zero_var_tol,
    )
    if lw_r is not None and (rw_r is None or lw_r >= rw_r):
        dom_wrist_freq = lw_f
    elif rw_r is not None:
        dom_wrist_freq = rw_f
    else:
        dom_wrist_freq = None

    _, dom_pelvis_freq = _dominant_freq_hz(
        segs_by_joint["pelvis_over_ankles"], fs=spec.target_fs_hz, min_seg_len=min_spec_len,
        f_min=spec.pelvis_spectral_min_hz, f_max=eff_f_max, near_zero_var_tol=spec.near_zero_var_tol,
    )

    features = PoseActivityV3Features(
        knee_angle_mean_deg=knee_mean,
        knee_angle_min_deg=knee_min,
        knee_angle_asymmetry_deg=knee_asym_mean,
        hip_angle_mean_deg=hip_mean,
        ankle_angle_mean_deg=ankle_mean,
        trunk_inclination_mean_deg=trunk_mean,
        trunk_inclination_std_deg=trunk_std,
        shoulder_hip_width_ratio_mean=swhw_mean,
        shoulder_hip_width_ratio_std=swhw_std,
        pelvis_height_ratio_mean=pelv_h_mean,
        pelvis_height_ratio_std=pelv_h_std,
        stance_width_ratio_mean=stance_mean,
        ankle_elevation_asymmetry_ratio=ankle_y_mean,
        pelvis_sway_rms_x=pelv_sway,
        head_above_pelvis_sway_rms=head_sway,
        upper_body_energy=e_upper,
        lower_body_energy=e_lower,
        whole_body_energy=e_whole,
        upper_to_total_energy_fraction=e_frac,
        bilateral_wrist_speed_corr=corr_wr,
        bilateral_knee_speed_corr=corr_kn,
        upper_lower_speed_corr=corr_ul,
        dominant_wrist_freq_hz=dom_wrist_freq,
        dominant_pelvis_freq_hz=dom_pelvis_freq,
    )
    any_valid = any(v is not None for v in features.to_ordered_dict().values())
    return PoseActivityV3Result(
        success=any_valid,
        status="ok" if any_valid else "insufficient_data",
        features=features,
        scale_estimate=scale_est,
        source_fps_hz=spec.source_fps_hz,
        target_fs_hz=spec.target_fs_hz,
        source_fps_below_target=src_below_target,
        effective_spectral_max_hz=round(eff_f_max, 4),
        filter_padlen_src=padlen,
        short_segments_dropped_antialias=dropped_total,
        regridded_segments=regrid_total,
        preprocessing_spec=spec,
        warnings=warnings,
    )
