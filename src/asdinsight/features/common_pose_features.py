"""Isolated experimental cross-domain common pose feature extractor (`common_pose_features_v1`).

SCIENTIFIC & GOVERNANCE BOUNDARIES:
- Experimental research module ONLY — does NOT replace the offline 255-feature ROMP2D schema
  nor the MediaPipe Pose 33 pipeline, and is NOT wired into live web prediction.
- Uses ONLY the 12 high-fidelity shared anatomical joints present in both SMPL-24 (ROMP2D)
  and MediaPipe Pose 33 (`shoulders, elbows, wrists, hips, knees, ankles`).
- Excludes proxy-offset joints (`head/nose`, `foot/foot_index`) to avoid systematic distal biases.
- Excludes raw pixel coordinates, FPS-dependent Hz units, raw clip duration, and modality-specific
  confidence flags — every output feature is dimensionless, translation-invariant, uniform-scale
  invariant, and time-normalized on a fixed `T` step grid.
- Passing synthetic verification establishes SOFTWARE parity only — it does NOT establish
  real-world ROMP2D-to-MediaPipe equivalence or cross-domain classification accuracy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from asdinsight.data.mediapipe_activity_dataset import (
    MEDIAPIPE_POSE33_LANDMARK_NAMES,
    RawMediaPipePoseSequence,
)
from asdinsight.data.temporal_mmasd import (
    CANONICAL_JOINT_NAMES,
    TemporalSequenceRecord,
    _compute_masked_velocity,
    _interpolate_short_joint_gaps,
    _resample_masked_sequence,
)
from asdinsight.features.pose_activity_v3 import _dist, _interior_angle_deg, _midpoint

COMMON_POSE_SCHEMA_VERSION = "common_pose_features_v1"

# 12 high-fidelity 1:1 anatomical joints shared by SMPL-24 (ROMP2D) and MediaPipe Pose 33.
# Deliberately excludes `head`/`nose` (vertical/depth offset) and `foot`/`foot_index` (toe offset).
COMMON12_JOINT_NAMES: tuple[str, ...] = (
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
)
_C12: dict[str, int] = {name: i for i, name in enumerate(COMMON12_JOINT_NAMES)}

ROMP2D_CANONICAL15_TO_COMMON12: tuple[int, ...] = tuple(
    CANONICAL_JOINT_NAMES.index(name) for name in COMMON12_JOINT_NAMES
)
MEDIAPIPE33_TO_COMMON12: tuple[int, ...] = tuple(
    MEDIAPIPE_POSE33_LANDMARK_NAMES.index(name) for name in COMMON12_JOINT_NAMES
)

COMMON_ANGLE_NAMES: tuple[str, ...] = (
    "left_elbow",
    "right_elbow",
    "left_knee",
    "right_knee",
    "left_hip",
    "right_hip",
)
COMMON_ANGLE_TRIPLETS: tuple[tuple[int, int, int], ...] = (
    (_C12["left_shoulder"], _C12["left_elbow"], _C12["left_wrist"]),
    (_C12["right_shoulder"], _C12["right_elbow"], _C12["right_wrist"]),
    (_C12["left_hip"], _C12["left_knee"], _C12["left_ankle"]),
    (_C12["right_hip"], _C12["right_knee"], _C12["right_ankle"]),
    (_C12["left_shoulder"], _C12["left_hip"], _C12["left_knee"]),
    (_C12["right_shoulder"], _C12["right_hip"], _C12["right_knee"]),
)

_DYNAMIC_LIMB_JOINTS: tuple[str, ...] = (
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


def _build_feature_names() -> tuple[str, ...]:
    names: list[str] = []
    # Group 1: 6 core angles x 5 stats = 30
    for aname in COMMON_ANGLE_NAMES:
        for stat in ("mean", "std", "p10", "p90", "range"):
            names.append(f"ang_{aname}_{stat}")
    # Group 2: bilateral symmetry, pooled angles & dimensionless posture ratios = 27
    names.extend([
        "ang_elbow_asym_mean", "ang_elbow_lr_mean",
        "ang_knee_asym_mean", "ang_knee_lr_mean",
        "ang_hip_asym_mean", "ang_hip_lr_mean",
        "sh_hip_width_ratio_mean", "sh_hip_width_ratio_std",
        "trunk_inclination_norm_mean", "trunk_inclination_norm_std",
        "inter_wrist_torso_mean", "inter_wrist_torso_std",
        "inter_wrist_torso_p10", "inter_wrist_torso_p90", "inter_wrist_torso_min",
        "wrist_rel_sh_y_mean", "wrist_rel_sh_y_std",
        "wrist_rel_sh_y_p10", "wrist_rel_sh_y_p90",
        "wrist_above_sh_frac",
        "wrist_diff_y_abs_mean", "wrist_diff_y_abs_std",
        "stance_width_torso_mean", "stance_width_torso_std",
        "ankle_y_asym_mean",
        "pelvis_ankle_height_mean", "pelvis_ankle_height_std",
    ])
    # Group 3: 8 dynamic limb joint speeds on T-step grid x 3 stats = 24
    for jname in _DYNAMIC_LIMB_JOINTS:
        for stat in ("mean", "std", "p90"):
            names.append(f"spd_{jname}_{stat}")
    # Group 4: bilateral coordination & clap/drum pulse kinematics = 9
    names.extend([
        "wrist_vx_corr", "wrist_vy_corr", "wrist_speed_corr",
        "knee_speed_corr", "upper_lower_speed_corr",
        "inter_wrist_vel_std", "inter_wrist_dist_range",
        "inter_wrist_zcr", "inter_wrist_crest_factor",
    ])
    # Group 5: dimensionless energy ratios & trunk sway relative to pelvis = 6
    names.extend([
        "upper_to_total_energy_frac",
        "wrist_to_upper_energy_frac",
        "horz_to_vert_wrist_speed_ratio",
        "bilateral_wrist_energy_asym_frac",
        "sh_sway_x_torso_std",
        "sh_sway_y_torso_std",
    ])
    # Group 6: FPS-independent normalized-frequency periodicity (cycles/clip) = 6
    names.extend([
        "inter_wrist_dist_dom_cyc", "inter_wrist_dist_peak_ratio",
        "wrist_vy_dom_cyc", "wrist_vy_peak_ratio",
        "sh_mid_x_dom_cyc", "sh_mid_x_peak_ratio",
    ])
    return tuple(names)


COMMON_POSE_FEATURE_NAMES: tuple[str, ...] = _build_feature_names()


@dataclass(frozen=True)
class CommonPoseConfig:
    """Configuration for cross-domain common 12-joint kinematic feature extraction."""

    target_length: int = 64
    min_raw_frames: int = 10
    min_torso_valid_frames: int = 10
    max_gap_frames_interp: int = 3
    eps: float = 1e-4

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": COMMON_POSE_SCHEMA_VERSION,
            "target_length": self.target_length,
            "min_raw_frames": self.min_raw_frames,
            "min_torso_valid_frames": self.min_torso_valid_frames,
            "max_gap_frames_interp": self.max_gap_frames_interp,
            "eps": self.eps,
        }


@dataclass(frozen=True)
class CommonPoseFeatureResult:
    """Extracted cross-domain common features plus explicit quality metadata."""

    schema_version: str
    source_modality: str
    features: dict[str, float]
    vector: np.ndarray  # shape (102,) float64
    scale_value: float
    valid_joint_ratio: float
    unavailable_feature_count: int
    raw_num_frames: int


def adapt_romp2d_canonical15_to_common12(
    coords15_xy: np.ndarray,
    mask15: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Select the 12 high-fidelity shared joints from canonical ROMP2D (T, 15, 2) arrays."""
    idx = np.asarray(ROMP2D_CANONICAL15_TO_COMMON12, dtype=np.int64)
    return (
        np.asarray(coords15_xy[:, idx, :2], dtype=np.float64),
        np.asarray(mask15[:, idx], dtype=np.float32),
    )


def adapt_romp2d_record_to_common12(rec: TemporalSequenceRecord) -> tuple[np.ndarray, np.ndarray]:
    """Adapt a `TemporalSequenceRecord` from MMASD ROMP2D to `(T, 12, 2)` and `(T, 12)` mask."""
    return adapt_romp2d_canonical15_to_common12(rec.coords_xy, rec.valid_mask)


def adapt_mediapipe_pose33_to_common12(
    raw: RawMediaPipePoseSequence,
) -> tuple[np.ndarray, np.ndarray]:
    """Adapt a `RawMediaPipePoseSequence` to isotropic pixel `(T, 12, 2)` and `(T, 12)` mask.

    Mandatory isotropic `(frame_width, frame_height)` scaling ensures non-square aspect ratios
    cannot distort angles, distances, torso scale, or relative velocities.
    """
    idx = np.asarray(MEDIAPIPE33_TO_COMMON12, dtype=np.int64)
    w = float(raw.frame_width)
    h = float(raw.frame_height)
    xy = np.full((raw.landmarks_norm_xyz.shape[0], len(COMMON12_JOINT_NAMES), 2), np.nan, dtype=np.float64)
    mask = np.asarray(raw.valid_mask_33[:, idx], dtype=np.float32)
    for j, mp_idx in enumerate(idx):
        ok = mask[:, j] > 0.5
        xy[ok, j, 0] = np.asarray(raw.landmarks_norm_xyz[ok, mp_idx, 0], dtype=np.float64) * w
        xy[ok, j, 1] = np.asarray(raw.landmarks_norm_xyz[ok, mp_idx, 1], dtype=np.float64) * h
    return xy, mask


def _safe_stats(values: np.ndarray, valid: np.ndarray) -> tuple[float, float, float, float, float, bool]:
    arr = values[valid]
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, False
    p10 = float(np.percentile(arr, 10))
    p90 = float(np.percentile(arr, 90))
    return float(np.mean(arr)), float(np.std(arr)), p10, p90, float(np.max(arr) - np.min(arr)), True


def _safe_corr(a: np.ndarray, b: np.ndarray, valid: np.ndarray, min_samples: int = 8) -> tuple[float, bool]:
    idx = valid & np.isfinite(a) & np.isfinite(b)
    if int(np.sum(idx)) < min_samples:
        return 0.0, False
    xa, xb = a[idx], b[idx]
    sa, sb = float(np.std(xa)), float(np.std(xb))
    # Reject float32 rounding dust on stationary joints (below 1e-4 torso units/step)
    if sa <= 1e-4 or sb <= 1e-4:
        return 0.0, False
    c = float(np.corrcoef(xa, xb)[0, 1])
    if not math.isfinite(c):
        return 0.0, False
    return float(np.clip(c, -1.0, 1.0)), True


def _dom_freq_norm(sig: np.ndarray, valid: np.ndarray) -> tuple[float, float, bool]:
    """Return dominant normalized frequency (cycles per clip) and spectral peak ratio."""
    idx = np.where(valid & np.isfinite(sig))[0]
    if idx.size < 12:
        return 0.0, 0.0, False
    x = np.interp(np.arange(sig.size), idx, sig[idx])
    x = x - float(np.mean(x))
    if float(np.std(x)) <= 1e-8:
        return 0.0, 0.0, True
    spec = np.abs(np.fft.rfft(x)) ** 2
    if spec.size <= 2:
        return 0.0, 0.0, False
    ac = spec[1:]
    tot = float(np.sum(ac))
    if tot <= 1e-12:
        return 0.0, 0.0, True
    pk = int(np.argmax(ac))
    dom_cyc = float(pk + 1)
    peak_ratio = float(ac[pk] / tot)
    return dom_cyc, peak_ratio, True


def extract_common_pose_features_from_normalized_t(
    coords_norm: np.ndarray,
    valid_mask: np.ndarray,
    *,
    source_modality: str = "unknown",
    scale_value: float = 1.0,
    raw_num_frames: int | None = None,
) -> CommonPoseFeatureResult:
    """Extract the 102 dimensionless features from an ALREADY pelvis-centered, torso-scaled (L, 12, 2) clip."""
    c = np.asarray(coords_norm, dtype=np.float64)
    m = np.asarray(valid_mask, dtype=np.float32) > 0.5
    if c.ndim != 3 or c.shape[1] != len(COMMON12_JOINT_NAMES) or c.shape[2] != 2:
        raise ValueError(f"Expected coords_norm shape (L, 12, 2), got {c.shape}.")
    if m.shape != (c.shape[0], len(COMMON12_JOINT_NAMES)):
        raise ValueError(f"Expected valid_mask shape ({c.shape[0]}, 12), got {m.shape}.")
    t_len = c.shape[0]
    eps = 1e-6

    feats: dict[str, float] = {}
    unavail = 0

    def _put(name: str, val: float, ok: bool = True) -> None:
        nonlocal unavail
        if not ok or not math.isfinite(val):
            feats[name] = 0.0
            unavail += 1
        else:
            # Avoid negative zero for deterministic parity
            feats[name] = 0.0 if val == 0.0 else float(val)

    # Group 1: 6 core angles (deg/180 in [0, 1])
    ang = np.zeros((t_len, len(COMMON_ANGLE_TRIPLETS)), dtype=np.float64)
    amask = np.zeros((t_len, len(COMMON_ANGLE_TRIPLETS)), dtype=bool)
    for t in range(t_len):
        for k, (ia, ib, ic) in enumerate(COMMON_ANGLE_TRIPLETS):
            if not (m[t, ia] and m[t, ib] and m[t, ic]):
                continue
            deg = _interior_angle_deg(
                (float(c[t, ia, 0]), float(c[t, ia, 1])),
                (float(c[t, ib, 0]), float(c[t, ib, 1])),
                (float(c[t, ic, 0]), float(c[t, ic, 1])),
                eps=eps,
            )
            if deg is not None and math.isfinite(deg):
                ang[t, k] = float(deg / 180.0)
                amask[t, k] = True

    for k, aname in enumerate(COMMON_ANGLE_NAMES):
        mn, sd, p10, p90, rg, ok = _safe_stats(ang[:, k], amask[:, k])
        _put(f"ang_{aname}_mean", mn, ok)
        _put(f"ang_{aname}_std", sd, ok)
        _put(f"ang_{aname}_p10", p10, ok)
        _put(f"ang_{aname}_p90", p90, ok)
        _put(f"ang_{aname}_range", rg, ok)

    # Group 2: symmetry, pooled angles & dimensionless posture ratios
    for label, li, ri in (("elbow", 0, 1), ("knee", 2, 3), ("hip", 4, 5)):
        both = amask[:, li] & amask[:, ri]
        asym_mn, _, _, _, _, ok_a = _safe_stats(np.abs(ang[:, li] - ang[:, ri]), both)
        lr_mn, _, _, _, _, ok_l = _safe_stats(0.5 * (ang[:, li] + ang[:, ri]), both)
        _put(f"ang_{label}_asym_mean", asym_mn, ok_a)
        _put(f"ang_{label}_lr_mean", lr_mn, ok_l)

    ls, rs = _C12["left_shoulder"], _C12["right_shoulder"]
    lh, rh = _C12["left_hip"], _C12["right_hip"]
    lw, rw = _C12["left_wrist"], _C12["right_wrist"]
    la, ra = _C12["left_ankle"], _C12["right_ankle"]

    sh_ok = m[:, ls] & m[:, rs]
    hp_ok = m[:, lh] & m[:, rh]
    sh_hp_ok = sh_ok & hp_ok
    sh_w = np.linalg.norm(c[:, ls] - c[:, rs], axis=1)
    hp_w = np.linalg.norm(c[:, lh] - c[:, rh], axis=1)
    ratio_ok = sh_hp_ok & (hp_w > eps)
    sw_hw = np.where(ratio_ok, sh_w / np.maximum(hp_w, eps), 0.0)
    mn, sd, _, _, _, ok = _safe_stats(sw_hw, ratio_ok)
    _put("sh_hip_width_ratio_mean", mn, ok)
    _put("sh_hip_width_ratio_std", sd, ok)

    sh_mid = 0.5 * (c[:, ls] + c[:, rs])
    hp_mid = 0.5 * (c[:, lh] + c[:, rh])
    trunk_vec = sh_mid - hp_mid
    # Normalized angle from straight-up (-y in image y-down coords), in [0, 1]
    trunk_inc = np.abs(np.arctan2(trunk_vec[:, 0], -trunk_vec[:, 1])) / math.pi
    mn, sd, _, _, _, ok = _safe_stats(trunk_inc, sh_hp_ok)
    _put("trunk_inclination_norm_mean", mn, ok)
    _put("trunk_inclination_norm_std", sd, ok)

    wr_ok = m[:, lw] & m[:, rw]
    iw = np.linalg.norm(c[:, lw] - c[:, rw], axis=1)
    mn, sd, p10, p90, iw_rg, ok_iw = _safe_stats(iw, wr_ok)
    iw_min = float(np.min(iw[wr_ok])) if np.any(wr_ok) else 0.0
    _put("inter_wrist_torso_mean", mn, ok_iw)
    _put("inter_wrist_torso_std", sd, ok_iw)
    _put("inter_wrist_torso_p10", p10, ok_iw)
    _put("inter_wrist_torso_p90", p90, ok_iw)
    _put("inter_wrist_torso_min", iw_min, ok_iw)

    wr_mid_y = 0.5 * (c[:, lw, 1] + c[:, rw, 1])
    wr_sh_ok = wr_ok & sh_ok
    wr_rel_sh_y = wr_mid_y - sh_mid[:, 1]
    mn, sd, p10, p90, _, ok = _safe_stats(wr_rel_sh_y, wr_sh_ok)
    _put("wrist_rel_sh_y_mean", mn, ok)
    _put("wrist_rel_sh_y_std", sd, ok)
    _put("wrist_rel_sh_y_p10", p10, ok)
    _put("wrist_rel_sh_y_p90", p90, ok)
    _put(
        "wrist_above_sh_frac",
        float(np.mean(wr_mid_y[wr_sh_ok] < sh_mid[wr_sh_ok, 1])) if np.any(wr_sh_ok) else 0.0,
        bool(np.any(wr_sh_ok)),
    )

    wr_dy = np.abs(c[:, lw, 1] - c[:, rw, 1])
    mn, sd, _, _, _, ok = _safe_stats(wr_dy, wr_ok)
    _put("wrist_diff_y_abs_mean", mn, ok)
    _put("wrist_diff_y_abs_std", sd, ok)

    an_ok = m[:, la] & m[:, ra]
    stance = np.linalg.norm(c[:, la] - c[:, ra], axis=1)
    mn, sd, _, _, _, ok = _safe_stats(stance, an_ok)
    _put("stance_width_torso_mean", mn, ok)
    _put("stance_width_torso_std", sd, ok)

    an_asym = np.abs(c[:, la, 1] - c[:, ra, 1])
    mn, _, _, _, _, ok = _safe_stats(an_asym, an_ok)
    _put("ankle_y_asym_mean", mn, ok)

    an_mid_y = 0.5 * (c[:, la, 1] + c[:, ra, 1])
    pel_an_ok = an_ok & hp_ok
    pel_an_h = np.abs(an_mid_y - hp_mid[:, 1])
    mn, sd, _, _, _, ok = _safe_stats(pel_an_h, pel_an_ok)
    _put("pelvis_ankle_height_mean", mn, ok)
    _put("pelvis_ankle_height_std", sd, ok)

    # Group 3: velocities on T-step grid (FPS-independent!)
    vel = _compute_masked_velocity(c.astype(np.float32), m.astype(np.float32)).astype(np.float64)
    v_valid = np.zeros_like(m, dtype=bool)
    if t_len >= 2:
        v_valid[1:] = m[1:] & m[:-1]
    spd = np.linalg.norm(vel, axis=2)

    for jname in _DYNAMIC_LIMB_JOINTS:
        ji = _C12[jname]
        mn, sd, _, p90, _, ok = _safe_stats(spd[:, ji], v_valid[:, ji])
        _put(f"spd_{jname}_mean", mn, ok)
        _put(f"spd_{jname}_std", sd, ok)
        _put(f"spd_{jname}_p90", p90, ok)

    # Group 4: bilateral coordination & clap/drum pulse kinematics
    w_vv = v_valid[:, lw] & v_valid[:, rw]
    k_vv = v_valid[:, _C12["left_knee"]] & v_valid[:, _C12["right_knee"]]
    up_spd = np.mean(spd[:, [_C12["left_elbow"], _C12["right_elbow"], lw, rw]], axis=1)
    lo_spd = np.mean(spd[:, [_C12["left_knee"], _C12["right_knee"], la, ra]], axis=1)
    ul_vv = (
        v_valid[:, _C12["left_elbow"]]
        & v_valid[:, _C12["right_elbow"]]
        & w_vv
        & k_vv
        & v_valid[:, la]
        & v_valid[:, ra]
    )

    _put("wrist_vx_corr", *_safe_corr(vel[:, lw, 0], vel[:, rw, 0], w_vv))
    _put("wrist_vy_corr", *_safe_corr(vel[:, lw, 1], vel[:, rw, 1], w_vv))
    _put("wrist_speed_corr", *_safe_corr(spd[:, lw], spd[:, rw], w_vv))
    _put("knee_speed_corr", *_safe_corr(spd[:, _C12["left_knee"]], spd[:, _C12["right_knee"]], k_vv))
    _put("upper_lower_speed_corr", *_safe_corr(up_spd, lo_spd, ul_vv))

    if int(np.sum(wr_ok)) >= 4:
        iw_seq = np.interp(np.arange(t_len), np.where(wr_ok)[0], iw[wr_ok])
        diw = np.diff(iw_seq)
        iw_c = iw_seq - float(np.mean(iw_seq))
        zcr = float(np.mean((iw_c[:-1] * iw_c[1:]) < 0.0)) if iw_c.size >= 2 else 0.0
        adiw = np.abs(diw)
        crest = float(np.max(adiw) / (np.sqrt(np.mean(adiw ** 2)) + eps)) if adiw.size >= 1 else 0.0
        _put("inter_wrist_vel_std", float(np.std(diw)), True)
        _put("inter_wrist_dist_range", iw_rg, ok_iw)
        _put("inter_wrist_zcr", zcr, True)
        _put("inter_wrist_crest_factor", crest, True)
    else:
        for nm in ("inter_wrist_vel_std", "inter_wrist_dist_range", "inter_wrist_zcr", "inter_wrist_crest_factor"):
            _put(nm, 0.0, False)

    # Group 5: dimensionless energy fractions & shoulder-mid sway relative to pelvis
    def _mean_sq_speed(jnames: tuple[str, ...]) -> float:
        vals = [spd[v_valid[:, _C12[jn]], _C12[jn]] ** 2 for jn in jnames if np.any(v_valid[:, _C12[jn]])]
        if not vals:
            return 0.0
        return float(np.mean(np.concatenate(vals)))

    e_wr_l = float(np.mean(spd[v_valid[:, lw], lw] ** 2)) if np.any(v_valid[:, lw]) else 0.0
    e_wr_r = float(np.mean(spd[v_valid[:, rw], rw] ** 2)) if np.any(v_valid[:, rw]) else 0.0
    e_wr = _mean_sq_speed(("left_wrist", "right_wrist"))
    e_up = _mean_sq_speed(("left_elbow", "right_elbow", "left_wrist", "right_wrist"))
    e_lo = _mean_sq_speed(("left_knee", "right_knee", "left_ankle", "right_ankle"))
    e_tot = e_up + e_lo

    _put("upper_to_total_energy_frac", e_up / (e_tot + eps), e_tot > 0.0)
    _put("wrist_to_upper_energy_frac", e_wr / (e_up + eps), e_up > 0.0)
    if np.any(w_vv):
        vx_rms = float(np.sqrt(np.mean(np.concatenate([vel[w_vv, lw, 0] ** 2, vel[w_vv, rw, 0] ** 2]))))
        vy_rms = float(np.sqrt(np.mean(np.concatenate([vel[w_vv, lw, 1] ** 2, vel[w_vv, rw, 1] ** 2]))))
        _put("horz_to_vert_wrist_speed_ratio", vx_rms / (vy_rms + eps), (vx_rms + vy_rms) > 0.0)
    else:
        _put("horz_to_vert_wrist_speed_ratio", 0.0, False)
    _put(
        "bilateral_wrist_energy_asym_frac",
        abs(e_wr_l - e_wr_r) / (e_wr_l + e_wr_r + eps),
        (e_wr_l + e_wr_r) > 0.0,
    )

    _, sh_sx, _, _, _, ok_sh = _safe_stats(sh_mid[:, 0], sh_ok)
    _, sh_sy, _, _, _, _ = _safe_stats(sh_mid[:, 1], sh_ok)
    _put("sh_sway_x_torso_std", sh_sx, ok_sh)
    _put("sh_sway_y_torso_std", sh_sy, ok_sh)

    # Group 6: FPS-independent normalized-frequency periodicity (cycles/clip)
    wr_vy_mid = 0.5 * (vel[:, lw, 1] + vel[:, rw, 1])
    for prefix, sig, val in (
        ("inter_wrist_dist", iw, wr_ok),
        ("wrist_vy", wr_vy_mid, w_vv),
        ("sh_mid_x", sh_mid[:, 0], sh_ok),
    ):
        cyc, pr, ok_p = _dom_freq_norm(sig, val)
        _put(f"{prefix}_dom_cyc", cyc, ok_p)
        _put(f"{prefix}_peak_ratio", pr, ok_p)

    vec = np.asarray([feats[k] for k in COMMON_POSE_FEATURE_NAMES], dtype=np.float64)
    return CommonPoseFeatureResult(
        schema_version=COMMON_POSE_SCHEMA_VERSION,
        source_modality=source_modality,
        features=feats,
        vector=vec,
        scale_value=float(scale_value),
        valid_joint_ratio=round(float(np.mean(m)), 6),
        unavailable_feature_count=unavail,
        raw_num_frames=int(raw_num_frames if raw_num_frames is not None else t_len),
    )


def extract_common_pose_features(
    coords12_xy: np.ndarray,
    mask12: np.ndarray,
    *,
    source_modality: str = "unknown",
    config: CommonPoseConfig | None = None,
) -> tuple[CommonPoseFeatureResult | None, str | None]:
    """Normalize (pelvis-centered, P75 2D torso scale), resample, and extract 102 common features."""
    cfg = config or CommonPoseConfig()
    coords = np.asarray(coords12_xy, dtype=np.float64)
    mask = np.asarray(mask12, dtype=np.float32)
    if coords.ndim != 3 or coords.shape[1] != 12 or coords.shape[2] != 2:
        return None, "invalid_shape"
    t_len = coords.shape[0]
    if t_len < cfg.min_raw_frames:
        return None, "too_few_frames"

    ls, rs = _C12["left_shoulder"], _C12["right_shoulder"]
    lh, rh = _C12["left_hip"], _C12["right_hip"]

    torso_lens: list[float] = []
    pelvis_pts: list[tuple[float, float] | None] = []
    for t in range(t_len):
        p_lh = (float(coords[t, lh, 0]), float(coords[t, lh, 1])) if mask[t, lh] > 0.5 else None
        p_rh = (float(coords[t, rh, 0]), float(coords[t, rh, 1])) if mask[t, rh] > 0.5 else None
        p_ls = (float(coords[t, ls, 0]), float(coords[t, ls, 1])) if mask[t, ls] > 0.5 else None
        p_rs = (float(coords[t, rs, 0]), float(coords[t, rs, 1])) if mask[t, rs] > 0.5 else None
        hm = _midpoint(p_lh, p_rh)
        pelvis_pts.append(hm)
        sm = _midpoint(p_ls, p_rs)
        tl = _dist(sm, hm)
        if tl is not None and math.isfinite(tl) and tl > cfg.eps:
            torso_lens.append(tl)

    if len(torso_lens) < cfg.min_torso_valid_frames:
        return None, "scale_unreliable"
    q75 = float(np.percentile(np.asarray(torso_lens, dtype=np.float64), 75))
    if not math.isfinite(q75) or q75 <= cfg.eps:
        return None, "scale_unreliable"

    rel = np.zeros((t_len, 12, 2), dtype=np.float32)
    rel_m = np.zeros((t_len, 12), dtype=np.float32)
    for t in range(t_len):
        hm = pelvis_pts[t]
        if hm is None:
            continue
        for j in range(12):
            if mask[t, j] > 0.5 and math.isfinite(coords[t, j, 0]) and math.isfinite(coords[t, j, 1]):
                rel[t, j, 0] = (float(coords[t, j, 0]) - hm[0]) / q75
                rel[t, j, 1] = (float(coords[t, j, 1]) - hm[1]) / q75
                rel_m[t, j] = 1.0

    rel_i, m_i = _interpolate_short_joint_gaps(rel, rel_m, cfg.max_gap_frames_interp)
    c_r, m_r = _resample_masked_sequence(rel_i, m_i, cfg.target_length)

    return (
        extract_common_pose_features_from_normalized_t(
            c_r,
            m_r,
            source_modality=source_modality,
            scale_value=q75,
            raw_num_frames=t_len,
        ),
        None,
    )
