"""Reusable temporal skeleton dataset and preprocessing pipeline for MMASD ROMP2D.

STRICT BOUNDARIES:
- Offline, non-diagnostic 11-class motor activity recognition research dataset preparation ONLY.
- Never modifies original source data, v1, v2, v3, backend APIs, or frontend files.
- Never trains models or fits preprocessing scalers on the full dataset.
- Uses explicit verified SMPL-24 joint indexing from ROMP2D (`pose_activity_v3.SMPL24_TO_V3_INDEX`).
- Does NOT assume MediaPipe joint definitions or silently assume native MMASD FPS (25 vs 30 Hz).
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import time
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from asdinsight.data.adapters import _parse_mmasd_clip_metadata
from asdinsight.features.pose_activity_v2_experiment import (
    MMASD_11_CLASSES,
    MMASD_ZIP_PATH,
    sha256_file,
    verify_v1_artifact_integrity,
)
from asdinsight.features.pose_activity_v3 import (
    FULL_BODY_JOINT_NAMES_V3,
    SMPL24_TO_V3_INDEX,
    _dist,
    _interior_angle_deg,
    _midpoint,
)
from asdinsight.features.pose_activity_v3_extract import _select_tracked_person_index

TEMPORAL_DATASET_VERSION = "mmasd_romp2d_temporal_v1"
DEFAULT_OUTPUT_DIR = Path("artifacts/datasets/mmasd_romp2d_temporal_v1")

ROMP2D_NUM_JOINTS = 24
ROMP2D_COORD_KEY = "coordinates"
CANONICAL_JOINT_NAMES: tuple[str, ...] = FULL_BODY_JOINT_NAMES_V3
CANONICAL_SMPL24_INDICES: tuple[int, ...] = tuple(
    SMPL24_TO_V3_INDEX[name] for name in CANONICAL_JOINT_NAMES
)
LABEL_TO_INDEX: dict[str, int] = {name: i for i, name in enumerate(MMASD_11_CLASSES)}

# 8 biomechanically grounded interior joint angles (A, B=vertex, C) over CANONICAL_JOINT_NAMES indices.
_JIDX: dict[str, int] = {name: i for i, name in enumerate(CANONICAL_JOINT_NAMES)}
JOINT_ANGLE_NAMES: tuple[str, ...] = (
    "left_knee_deg",
    "right_knee_deg",
    "left_hip_deg",
    "right_hip_deg",
    "left_ankle_deg",
    "right_ankle_deg",
    "left_elbow_deg",
    "right_elbow_deg",
)
JOINT_ANGLE_TRIPLETS: tuple[tuple[int, int, int], ...] = (
    (_JIDX["left_hip"], _JIDX["left_knee"], _JIDX["left_ankle"]),
    (_JIDX["right_hip"], _JIDX["right_knee"], _JIDX["right_ankle"]),
    (_JIDX["left_shoulder"], _JIDX["left_hip"], _JIDX["left_knee"]),
    (_JIDX["right_shoulder"], _JIDX["right_hip"], _JIDX["right_knee"]),
    (_JIDX["left_knee"], _JIDX["left_ankle"], _JIDX["left_foot"]),
    (_JIDX["right_knee"], _JIDX["right_ankle"], _JIDX["right_foot"]),
    (_JIDX["left_shoulder"], _JIDX["left_elbow"], _JIDX["left_wrist"]),
    (_JIDX["right_shoulder"], _JIDX["right_elbow"], _JIDX["right_wrist"]),
)


@dataclass(frozen=True)
class PreprocessConfig:
    """Configuration for leak-free per-clip temporal skeleton preprocessing."""

    target_length: int = 64
    min_raw_frames: int = 10
    min_torso_valid_frames: int = 10
    max_gap_frames_interp: int = 3
    eps: float = 1e-4
    oblique_ratio_flag: float = 3.50
    include_angles: bool = True
    include_velocity: bool = True
    treat_origin_zero_as_missing: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_length": self.target_length,
            "min_raw_frames": self.min_raw_frames,
            "min_torso_valid_frames": self.min_torso_valid_frames,
            "max_gap_frames_interp": self.max_gap_frames_interp,
            "eps": self.eps,
            "oblique_ratio_flag": self.oblique_ratio_flag,
            "include_angles": self.include_angles,
            "include_velocity": self.include_velocity,
            "treat_origin_zero_as_missing": self.treat_origin_zero_as_missing,
        }


@dataclass(frozen=True)
class TemporalSequenceRecord:
    """Validated variable-length ROMP2D sequence extracted for one tracked person."""

    clip_id: str
    subject_id: str
    session_id: str
    activity_label: str
    label_index: int
    frame_indices: np.ndarray  # shape (T,), int32
    coords_xy: np.ndarray      # shape (T, 15, 2), float32; NaN where missing/invalid
    valid_mask: np.ndarray     # shape (T, 15), float32; 1.0 valid, 0.0 missing
    raw_num_frames: int
    missing_frame_count: int
    missing_joint_ratio: float


@dataclass(frozen=True)
class RejectedSequenceRecord:
    """Explicitly recorded reason for rejecting a malformed or unusable clip."""

    clip_id: str
    activity_label: str
    subject_id: str | None
    session_id: str | None
    reason: str
    detail: str


@dataclass(frozen=True)
class PreprocessedSequence:
    """Preprocessed fixed-length sequence suitable for GRU, Temporal CNN, and classical baselines."""

    clip_id: str
    subject_id: str
    session_id: str
    activity_label: str
    label_index: int
    raw_length: int
    scale_value: float
    iqr_over_median: float
    is_oblique_view: bool
    coords_xy: np.ndarray          # (L, 15, 2) float32; 0.0 where invalid
    valid_mask: np.ndarray         # (L, 15) float32
    angles_norm: np.ndarray | None # (L, 8) float32 in [0, 1]; 0.0 where invalid
    angle_mask: np.ndarray | None  # (L, 8) float32
    velocity_xy: np.ndarray | None # (L, 15, 2) float32 per normalized step; 0.0 where invalid
    features_seq: np.ndarray       # (L, C) float32 concatenated for GRU/TCN


@dataclass
class TemporalLoadResult:
    """Complete result from loading a ROMP2D archive."""

    records: list[TemporalSequenceRecord] = field(default_factory=list)
    rejected: list[RejectedSequenceRecord] = field(default_factory=list)
    source_archive: str = ""
    source_archive_sha256: str = ""
    total_clips_discovered: int = 0
    observed_raw_shapes: list[str] = field(default_factory=list)
    observed_dtypes: list[str] = field(default_factory=list)


def _extract_canonical_15_from_smpl24(
    person_xy: np.ndarray,
    *,
    treat_origin_zero_as_missing: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract canonical 15 joints from one SMPL-24 (24, >=2) array with explicit NaN/mask."""
    out = np.full((len(CANONICAL_JOINT_NAMES), 2), np.nan, dtype=np.float32)
    mask = np.zeros((len(CANONICAL_JOINT_NAMES),), dtype=np.float32)
    for j, smpl_idx in enumerate(CANONICAL_SMPL24_INDICES):
        if smpl_idx >= person_xy.shape[0]:
            continue
        x = float(person_xy[smpl_idx, 0])
        y = float(person_xy[smpl_idx, 1])
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        if treat_origin_zero_as_missing and x == 0.0 and y == 0.0:
            continue
        out[j, 0] = x
        out[j, 1] = y
        mask[j] = 1.0
    return out, mask


def build_sequence_from_smpl24_frames(
    frames: list[np.ndarray | None],
    *,
    clip_id: str,
    activity_label: str,
    subject_id: str,
    session_id: str = "",
    frame_indices: list[int] | None = None,
    min_raw_frames: int = 10,
    treat_origin_zero_as_missing: bool = True,
) -> tuple[TemporalSequenceRecord | None, RejectedSequenceRecord | None]:
    """Validate and construct one `TemporalSequenceRecord` from raw SMPL-24 frame arrays."""
    if not subject_id:
        return None, RejectedSequenceRecord(
            clip_id=clip_id,
            activity_label=activity_label,
            subject_id=None,
            session_id=session_id or None,
            reason="missing_subject_id",
            detail="Could not parse non-empty participant ID.",
        )
    if activity_label not in LABEL_TO_INDEX:
        return None, RejectedSequenceRecord(
            clip_id=clip_id,
            activity_label=activity_label,
            subject_id=subject_id,
            session_id=session_id or None,
            reason="unknown_activity_label",
            detail=f"Label '{activity_label}' not in MMASD_11_CLASSES.",
        )
    n = len(frames)
    if n < min_raw_frames:
        return None, RejectedSequenceRecord(
            clip_id=clip_id,
            activity_label=activity_label,
            subject_id=subject_id,
            session_id=session_id or None,
            reason="too_few_frames",
            detail=f"Sequence length {n} < min_raw_frames={min_raw_frames}.",
        )

    fidxs = (
        np.asarray(frame_indices, dtype=np.int32)
        if frame_indices is not None
        else np.arange(n, dtype=np.int32)
    )
    if len(fidxs) != n:
        return None, RejectedSequenceRecord(
            clip_id=clip_id,
            activity_label=activity_label,
            subject_id=subject_id,
            session_id=session_id or None,
            reason="frame_index_mismatch",
            detail=f"len(frame_indices)={len(fidxs)} != len(frames)={n}.",
        )

    coords = np.full((n, len(CANONICAL_JOINT_NAMES), 2), np.nan, dtype=np.float32)
    mask = np.zeros((n, len(CANONICAL_JOINT_NAMES)), dtype=np.float32)
    prev_center: tuple[float, float] | None = None
    missing_frames = 0

    for t, raw in enumerate(frames):
        if raw is None:
            prev_center = None
            missing_frames += 1
            continue
        arr = np.asarray(raw, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[None, ...]
        if arr.ndim != 3 or arr.shape[1] != ROMP2D_NUM_JOINTS or arr.shape[2] < 2:
            return None, RejectedSequenceRecord(
                clip_id=clip_id,
                activity_label=activity_label,
                subject_id=subject_id,
                session_id=session_id or None,
                reason="invalid_shape",
                detail=f"Frame {t} has invalid SMPL-24 shape {arr.shape}.",
            )
        if arr.shape[0] == 0:
            prev_center = None
            missing_frames += 1
            continue
        pi, prev_center = _select_tracked_person_index(arr, prev_center)
        if pi is None:
            missing_frames += 1
            continue
        c15, m15 = _extract_canonical_15_from_smpl24(
            arr[pi], treat_origin_zero_as_missing=treat_origin_zero_as_missing
        )
        coords[t] = c15
        mask[t] = m15
        if float(m15.sum()) == 0.0:
            missing_frames += 1

    total_slots = max(n * len(CANONICAL_JOINT_NAMES), 1)
    valid_slots = int(mask.sum())
    if valid_slots == 0:
        return None, RejectedSequenceRecord(
            clip_id=clip_id,
            activity_label=activity_label,
            subject_id=subject_id,
            session_id=session_id or None,
            reason="all_joints_invalid",
            detail="No finite non-zero canonical joints detected in sequence.",
        )

    rec = TemporalSequenceRecord(
        clip_id=clip_id,
        subject_id=subject_id,
        session_id=session_id,
        activity_label=activity_label,
        label_index=LABEL_TO_INDEX[activity_label],
        frame_indices=fidxs,
        coords_xy=coords,
        valid_mask=mask,
        raw_num_frames=n,
        missing_frame_count=missing_frames,
        missing_joint_ratio=round(1.0 - (valid_slots / float(total_slots)), 6),
    )
    return rec, None


def load_mmasd_romp2d_sequences(
    zip_path: Path = MMASD_ZIP_PATH,
    *,
    config: PreprocessConfig | None = None,
    max_clips: int | None = None,
) -> TemporalLoadResult:
    """Load all ROMP2D sequences read-only from `ROMP_2D_Coordinates.zip`."""
    cfg = config or PreprocessConfig()
    if not zip_path.exists():
        raise FileNotFoundError(f"MMASD ROMP2D archive not found: {zip_path}")

    archive_sha = sha256_file(zip_path)
    zip_clips: dict[tuple[str, str], list[str]] = defaultdict(list)
    observed_shapes: set[str] = set()
    observed_dtypes: set[str] = set()
    records: list[TemporalSequenceRecord] = []
    rejected: list[RejectedSequenceRecord] = []

    with zipfile.ZipFile(zip_path, "r") as z:
        for zn in z.namelist():
            if zn.endswith(".npz"):
                ps = zn.split("/")
                if len(ps) >= 3:
                    zip_clips[(ps[-3], ps[-2])].append(zn)

        keys = sorted(zip_clips.keys())
        if max_clips is not None:
            keys = keys[:max_clips]

        for act_label, cname in keys:
            meta = _parse_mmasd_clip_metadata(cname, act_label)
            subj = str(meta.get("subject_id") or "").strip()
            sess = str(meta.get("session_id") or "").strip()
            zns = sorted(zip_clips[(act_label, cname)])
            frames: list[np.ndarray | None] = []
            fnums: list[int] = []
            corrupt_detail: str | None = None

            for zn in zns:
                stem = Path(zn).stem
                if not stem.isdigit():
                    corrupt_detail = f"Non-numeric frame filename: {zn}"
                    break
                fnums.append(int(stem))
                try:
                    with np.load(io.BytesIO(z.read(zn)), allow_pickle=True) as d:
                        if ROMP2D_COORD_KEY not in d:
                            corrupt_detail = f"Missing '{ROMP2D_COORD_KEY}' key in {zn}"
                            break
                        raw = np.asarray(d[ROMP2D_COORD_KEY])
                        observed_dtypes.add(str(raw.dtype))
                        observed_shapes.add(
                            f"(N,{raw.shape[1]},{raw.shape[2]})"
                            if raw.ndim == 3
                            else str(raw.shape)
                        )
                        frames.append(raw)
                except Exception as exc:
                    corrupt_detail = f"Failed to read {zn}: {exc}"
                    break

            if corrupt_detail is not None:
                rejected.append(
                    RejectedSequenceRecord(
                        clip_id=cname,
                        activity_label=act_label,
                        subject_id=subj or None,
                        session_id=sess or None,
                        reason="corrupt_npz",
                        detail=corrupt_detail,
                    )
                )
                continue

            rec, rej = build_sequence_from_smpl24_frames(
                frames,
                clip_id=cname,
                activity_label=act_label,
                subject_id=subj,
                session_id=sess,
                frame_indices=fnums,
                min_raw_frames=cfg.min_raw_frames,
                treat_origin_zero_as_missing=cfg.treat_origin_zero_as_missing,
            )
            if rej is not None:
                rejected.append(rej)
            elif rec is not None:
                records.append(rec)

    return TemporalLoadResult(
        records=records,
        rejected=rejected,
        source_archive=str(zip_path).replace("\\", "/"),
        source_archive_sha256=archive_sha,
        total_clips_discovered=len(zip_clips),
        observed_raw_shapes=sorted(observed_shapes),
        observed_dtypes=sorted(observed_dtypes),
    )


def _interpolate_short_joint_gaps(
    values: np.ndarray,
    mask: np.ndarray,
    max_gap_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Linearly interpolate gaps <= `max_gap_frames` inside a (T, J, 2) array."""
    out_v = values.copy()
    out_m = mask.copy()
    t_len, j_len, _ = out_v.shape
    for j in range(j_len):
        i = 0
        while i < t_len:
            if out_m[i, j] > 0.5:
                i += 1
                continue
            start = i
            while i < t_len and out_m[i, j] <= 0.5:
                i += 1
            end = i
            gap = end - start
            if start == 0 or end == t_len or gap > max_gap_frames:
                continue
            p0, p1 = out_v[start - 1, j], out_v[end, j]
            denom = float(end - (start - 1))
            for k in range(start, end):
                u = float(k - (start - 1)) / denom
                out_v[k, j] = p0 + u * (p1 - p0)
                out_m[k, j] = 1.0
    return out_v, out_m


def _resample_masked_sequence(
    values: np.ndarray,
    mask: np.ndarray,
    target_length: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Resample (T, J, 2) & (T, J) to `target_length` without interpolating across missing slots."""
    t_len, j_len, _ = values.shape
    out_v = np.zeros((target_length, j_len, 2), dtype=np.float32)
    out_m = np.zeros((target_length, j_len), dtype=np.float32)
    if t_len == 0:
        return out_v, out_m
    if t_len == 1:
        for k in range(target_length):
            out_v[k] = np.where(mask[0, :, None] > 0.5, values[0], 0.0)
            out_m[k] = mask[0]
        return out_v, out_m

    src_u = np.linspace(0.0, float(t_len - 1), num=target_length, dtype=np.float64)
    lo = np.floor(src_u).astype(np.int64)
    hi = np.minimum(lo + 1, t_len - 1)
    alpha = (src_u - lo).astype(np.float32)

    for k in range(target_length):
        i0, i1, a = int(lo[k]), int(hi[k]), float(alpha[k])
        both = (mask[i0] > 0.5) & (mask[i1] > 0.5)
        only0 = (mask[i0] > 0.5) & (mask[i1] <= 0.5) & (a <= 0.5)
        only1 = (mask[i1] > 0.5) & (mask[i0] <= 0.5) & (a > 0.5)
        for j in range(j_len):
            if both[j]:
                out_v[k, j] = (1.0 - a) * values[i0, j] + a * values[i1, j]
                out_m[k, j] = 1.0
            elif only0[j]:
                out_v[k, j] = values[i0, j]
                out_m[k, j] = 1.0
            elif only1[j]:
                out_v[k, j] = values[i1, j]
                out_m[k, j] = 1.0
    return out_v, out_m


def _compute_angles_normalized(
    coords_xy: np.ndarray,
    valid_mask: np.ndarray,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 8 interior joint angles divided by 180.0 (range [0, 1]), masked explicitly."""
    t_len = coords_xy.shape[0]
    ang = np.zeros((t_len, len(JOINT_ANGLE_TRIPLETS)), dtype=np.float32)
    amask = np.zeros((t_len, len(JOINT_ANGLE_TRIPLETS)), dtype=np.float32)
    for t in range(t_len):
        for k, (ia, ib, ic) in enumerate(JOINT_ANGLE_TRIPLETS):
            if valid_mask[t, ia] <= 0.5 or valid_mask[t, ib] <= 0.5 or valid_mask[t, ic] <= 0.5:
                continue
            pa = (float(coords_xy[t, ia, 0]), float(coords_xy[t, ia, 1]))
            pb = (float(coords_xy[t, ib, 0]), float(coords_xy[t, ib, 1]))
            pc = (float(coords_xy[t, ic, 0]), float(coords_xy[t, ic, 1]))
            deg = _interior_angle_deg(pa, pb, pc, eps=eps)
            if deg is not None and math.isfinite(deg):
                ang[t, k] = float(deg / 180.0)
                amask[t, k] = 1.0
    return ang, amask


def _compute_masked_velocity(
    coords_xy: np.ndarray,
    valid_mask: np.ndarray,
) -> np.ndarray:
    """Frame-to-frame velocity per normalized resampled step; zeroed across invalid neighbors."""
    t_len, j_len, _ = coords_xy.shape
    vel = np.zeros((t_len, j_len, 2), dtype=np.float32)
    if t_len < 2:
        return vel
    both_valid = (valid_mask[1:] > 0.5) & (valid_mask[:-1] > 0.5)
    diff = coords_xy[1:] - coords_xy[:-1]
    vel[1:] = np.where(both_valid[:, :, None], diff, 0.0)
    return vel


def preprocess_temporal_sequence(
    rec: TemporalSequenceRecord,
    config: PreprocessConfig | None = None,
    *,
    scale_override: float | None = None,
) -> tuple[PreprocessedSequence | None, RejectedSequenceRecord | None]:
    """Normalize (pelvis-centered, P75 2D projected torso scale) and resample one sequence."""
    cfg = config or PreprocessConfig()
    ls_i, rs_i = _JIDX["left_shoulder"], _JIDX["right_shoulder"]
    lh_i, rh_i = _JIDX["left_hip"], _JIDX["right_hip"]
    t_len, j_len, _ = rec.coords_xy.shape

    torso_lens: list[float] = []
    ratios_tl_sw: list[float] = []
    pelvis_pts: list[tuple[float, float] | None] = []

    for t in range(t_len):
        lh = (float(rec.coords_xy[t, lh_i, 0]), float(rec.coords_xy[t, lh_i, 1])) if rec.valid_mask[t, lh_i] > 0.5 else None
        rh = (float(rec.coords_xy[t, rh_i, 0]), float(rec.coords_xy[t, rh_i, 1])) if rec.valid_mask[t, rh_i] > 0.5 else None
        ls = (float(rec.coords_xy[t, ls_i, 0]), float(rec.coords_xy[t, ls_i, 1])) if rec.valid_mask[t, ls_i] > 0.5 else None
        rs = (float(rec.coords_xy[t, rs_i, 0]), float(rec.coords_xy[t, rs_i, 1])) if rec.valid_mask[t, rs_i] > 0.5 else None
        hm = _midpoint(lh, rh)
        pelvis_pts.append(hm)
        sm = _midpoint(ls, rs)
        tl = _dist(sm, hm)
        if tl is not None and math.isfinite(tl) and tl > cfg.eps:
            torso_lens.append(tl)
            sw = _dist(ls, rs)
            if sw is not None and math.isfinite(sw) and sw > cfg.eps:
                ratios_tl_sw.append(tl / sw)

    if len(torso_lens) < cfg.min_torso_valid_frames:
        return None, RejectedSequenceRecord(
            clip_id=rec.clip_id,
            activity_label=rec.activity_label,
            subject_id=rec.subject_id,
            session_id=rec.session_id or None,
            reason="too_few_valid_torso_frames",
            detail=f"Valid torso frames {len(torso_lens)} < {cfg.min_torso_valid_frames}.",
        )

    tl_arr = np.asarray(torso_lens, dtype=np.float64)
    q25, q50, q75 = float(np.percentile(tl_arr, 25)), float(np.percentile(tl_arr, 50)), float(np.percentile(tl_arr, 75))
    iqr_over_med = (q75 - q25) / max(q50, cfg.eps)
    scale_val = float(scale_override) if scale_override is not None else q75
    if not math.isfinite(scale_val) or scale_val <= cfg.eps:
        return None, RejectedSequenceRecord(
            clip_id=rec.clip_id,
            activity_label=rec.activity_label,
            subject_id=rec.subject_id,
            session_id=rec.session_id or None,
            reason="scale_collapsed",
            detail=f"Invalid torso scale value: {scale_val}.",
        )
    med_ratio = float(np.median(ratios_tl_sw)) if ratios_tl_sw else None
    is_oblique = (len(ratios_tl_sw) < cfg.min_torso_valid_frames) or (
        med_ratio is not None and med_ratio > cfg.oblique_ratio_flag
    )

    # Body-centered pelvis-relative & scale-normalized coordinates
    rel = np.zeros((t_len, j_len, 2), dtype=np.float32)
    rel_mask = np.zeros((t_len, j_len), dtype=np.float32)
    for t in range(t_len):
        hm = pelvis_pts[t]
        if hm is None:
            continue
        for j in range(j_len):
            if rec.valid_mask[t, j] > 0.5:
                rel[t, j, 0] = (float(rec.coords_xy[t, j, 0]) - hm[0]) / scale_val
                rel[t, j, 1] = (float(rec.coords_xy[t, j, 1]) - hm[1]) / scale_val
                rel_mask[t, j] = 1.0

    # Short-gap interpolation strictly within <= max_gap_frames_interp
    rel_i, mask_i = _interpolate_short_joint_gaps(rel, rel_mask, cfg.max_gap_frames_interp)

    # Temporal resampling to fixed length L
    coords_r, mask_r = _resample_masked_sequence(rel_i, mask_i, cfg.target_length)

    parts: list[np.ndarray] = [
        coords_r.reshape(cfg.target_length, j_len * 2),
        mask_r,
    ]
    angles_n: np.ndarray | None = None
    angle_m: np.ndarray | None = None
    if cfg.include_angles:
        angles_n, angle_m = _compute_angles_normalized(coords_r, mask_r)
        parts.append(angles_n)
    vel_xy: np.ndarray | None = None
    if cfg.include_velocity:
        vel_xy = _compute_masked_velocity(coords_r, mask_r)
        parts.append(vel_xy.reshape(cfg.target_length, j_len * 2))

    features_seq = np.concatenate(parts, axis=1).astype(np.float32)
    return (
        PreprocessedSequence(
            clip_id=rec.clip_id,
            subject_id=rec.subject_id,
            session_id=rec.session_id,
            activity_label=rec.activity_label,
            label_index=rec.label_index,
            raw_length=rec.raw_num_frames,
            scale_value=round(scale_val, 6),
            iqr_over_median=round(iqr_over_med, 6),
            is_oblique_view=is_oblique,
            coords_xy=coords_r,
            valid_mask=mask_r,
            angles_norm=angles_n,
            angle_mask=angle_m,
            velocity_xy=vel_xy,
            features_seq=features_seq,
        ),
        None,
    )


def summarize_for_classical_baseline(seq: PreprocessedSequence) -> np.ndarray:
    """Summarize one preprocessed sequence into a NaN-safe fixed-width classical ML vector.

    No global fitting occurs here — imputation and scaling MUST happen inside training folds.
    """
    blocks: list[np.ndarray] = []
    # Coords stats per (J*2): masked mean, std, p10, p90
    c_len, j_len, _ = seq.coords_xy.shape
    c_flat = seq.coords_xy.reshape(c_len, j_len * 2)
    m_flat = np.repeat(seq.valid_mask, 2, axis=1) > 0.5
    c_nan = np.where(m_flat, c_flat, np.nan)
    with np.errstate(all="ignore"):
        blocks.extend(
            [
                np.nanmean(c_nan, axis=0),
                np.nanstd(c_nan, axis=0),
                np.nanpercentile(c_nan, 10, axis=0),
                np.nanpercentile(c_nan, 90, axis=0),
                seq.valid_mask.mean(axis=0),
            ]
        )
        if seq.angles_norm is not None and seq.angle_mask is not None:
            a_nan = np.where(seq.angle_mask > 0.5, seq.angles_norm, np.nan)
            blocks.extend(
                [
                    np.nanmean(a_nan, axis=0),
                    np.nanstd(a_nan, axis=0),
                    np.nanpercentile(a_nan, 10, axis=0),
                    np.nanpercentile(a_nan, 90, axis=0),
                ]
            )
        if seq.velocity_xy is not None:
            speed = np.linalg.norm(seq.velocity_xy, axis=2)  # (L, J)
            s_valid = np.zeros_like(seq.valid_mask, dtype=bool)
            if c_len >= 2:
                s_valid[1:] = (seq.valid_mask[1:] > 0.5) & (seq.valid_mask[:-1] > 0.5)
            s_nan = np.where(s_valid, speed, np.nan)
            blocks.extend(
                [
                    np.nanmean(s_nan, axis=0),
                    np.nanstd(s_nan, axis=0),
                    np.nanpercentile(s_nan, 90, axis=0),
                ]
            )
    blocks.append(
        np.asarray(
            [float(seq.raw_length), float(seq.iqr_over_median), 1.0 if seq.is_oblique_view else 0.0],
            dtype=np.float32,
        )
    )
    return np.concatenate([b.astype(np.float32) for b in blocks], axis=0)


def fit_channel_scaler(
    features_seq: np.ndarray,
    train_indices: np.ndarray,
    *,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-channel (mean, std) STRICTLY on training-split indices (leak-free)."""
    X_tr = np.asarray(features_seq[train_indices], dtype=np.float64)
    flat = X_tr.reshape(-1, X_tr.shape[-1])
    mean = np.nanmean(flat, axis=0)
    std = np.nanstd(flat, axis=0)
    mean = np.where(np.isfinite(mean), mean, 0.0)
    std = np.where(np.isfinite(std) & (std > eps), std, 1.0)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_channel_scaler(
    features_seq: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Apply previously fitted training-only channel scaler to (N, L, C) arrays."""
    safe_std = np.where(std > 0.0, std, 1.0)
    return ((features_seq - mean[None, None, :]) / safe_std[None, None, :]).astype(np.float32)


def build_and_save_temporal_dataset(
    zip_path: Path = MMASD_ZIP_PATH,
    out_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    config: PreprocessConfig | None = None,
) -> dict[str, Any]:
    """Build and persist raw-variable, fixed-length GRU/TCN, and classical baseline datasets."""
    t0 = time.time()
    cfg = config or PreprocessConfig()
    v1_ok, v1_sha = verify_v1_artifact_integrity()
    if not v1_ok:
        raise RuntimeError(f"ABORT: Protected v1 artifact SHA-256 mismatch: {v1_sha}")
    if out_dir.exists() and any(out_dir.iterdir()):
        raise RuntimeError(f"ABORT: Refusing to overwrite non-empty output directory: {out_dir}")
    out_dir.mkdir(parents=True, exist_ok=True)

    load_res = load_mmasd_romp2d_sequences(zip_path=zip_path, config=cfg)
    pre_seqs: list[PreprocessedSequence] = []
    all_rejected: list[RejectedSequenceRecord] = list(load_res.rejected)
    raw_kept: list[TemporalSequenceRecord] = []

    for rec in load_res.records:
        seq, rej = preprocess_temporal_sequence(rec, config=cfg)
        if rej is not None:
            all_rejected.append(rej)
        elif seq is not None:
            raw_kept.append(rec)
            pre_seqs.append(seq)

    # 1. Packed variable-length raw sequences (object-free, allow_pickle=False safe!)
    offsets = np.zeros(len(raw_kept) + 1, dtype=np.int64)
    for i, r in enumerate(raw_kept):
        offsets[i + 1] = offsets[i] + r.raw_num_frames
    np.savez_compressed(
        out_dir / "sequences_variable_length.npz",
        coords_xy_flat=np.concatenate([r.coords_xy for r in raw_kept], axis=0).astype(np.float32),
        valid_mask_flat=np.concatenate([r.valid_mask for r in raw_kept], axis=0).astype(np.float32),
        frame_indices_flat=np.concatenate([r.frame_indices for r in raw_kept], axis=0).astype(np.int32),
        offsets=offsets,
        raw_lengths=np.asarray([r.raw_num_frames for r in raw_kept], dtype=np.int32),
        clip_ids=np.asarray([r.clip_id for r in raw_kept]),
        subject_ids=np.asarray([r.subject_id for r in raw_kept]),
        session_ids=np.asarray([r.session_id for r in raw_kept]),
        activity_labels=np.asarray([r.activity_label for r in raw_kept]),
        label_indices=np.asarray([r.label_index for r in raw_kept], dtype=np.int64),
    )

    # 2. Fixed-length resampled tensors for GRU / Temporal CNN
    coords_arr = np.stack([s.coords_xy for s in pre_seqs], axis=0)
    mask_arr = np.stack([s.valid_mask for s in pre_seqs], axis=0)
    feat_arr = np.stack([s.features_seq for s in pre_seqs], axis=0)
    save_kw: dict[str, Any] = {
        "coords_xy": coords_arr,
        "valid_mask": mask_arr,
        "features_seq": feat_arr,
        "clip_ids": np.asarray([s.clip_id for s in pre_seqs]),
        "subject_ids": np.asarray([s.subject_id for s in pre_seqs]),
        "session_ids": np.asarray([s.session_id for s in pre_seqs]),
        "activity_labels": np.asarray([s.activity_label for s in pre_seqs]),
        "label_indices": np.asarray([s.label_index for s in pre_seqs], dtype=np.int64),
        "raw_lengths": np.asarray([s.raw_length for s in pre_seqs], dtype=np.int32),
        "scale_values": np.asarray([s.scale_value for s in pre_seqs], dtype=np.float32),
        "iqr_over_median": np.asarray([s.iqr_over_median for s in pre_seqs], dtype=np.float32),
        "is_oblique_view": np.asarray([s.is_oblique_view for s in pre_seqs], dtype=bool),
        "joint_names": np.asarray(CANONICAL_JOINT_NAMES),
        "smpl24_indices": np.asarray(CANONICAL_SMPL24_INDICES, dtype=np.int32),
        "angle_names": np.asarray(JOINT_ANGLE_NAMES),
        "class_names": np.asarray(MMASD_11_CLASSES),
    }
    if cfg.include_angles:
        save_kw["angles_norm"] = np.stack([s.angles_norm for s in pre_seqs], axis=0)  # type: ignore[arg-type]
        save_kw["angle_mask"] = np.stack([s.angle_mask for s in pre_seqs], axis=0)    # type: ignore[arg-type]
    if cfg.include_velocity:
        save_kw["velocity_xy"] = np.stack([s.velocity_xy for s in pre_seqs], axis=0)  # type: ignore[arg-type]
    np.savez_compressed(out_dir / f"dataset_resampled_T{cfg.target_length}.npz", **save_kw)

    # 3. Classical ML summary baseline matrix (unfitted — impute/scale inside train folds!)
    X_class = np.stack([summarize_for_classical_baseline(s) for s in pre_seqs], axis=0)
    np.savez_compressed(
        out_dir / "dataset_classical_summary.npz",
        X_summary=X_class,
        clip_ids=save_kw["clip_ids"],
        subject_ids=save_kw["subject_ids"],
        session_ids=save_kw["session_ids"],
        activity_labels=save_kw["activity_labels"],
        label_indices=save_kw["label_indices"],
        raw_lengths=save_kw["raw_lengths"],
        is_oblique_view=save_kw["is_oblique_view"],
        class_names=save_kw["class_names"],
    )

    # 4. Metadata & explicit rejection log
    rej_reasons = dict(Counter(r.reason for r in all_rejected))
    raw_lens = [s.raw_length for s in pre_seqs]
    meta = {
        "dataset_version": TEMPORAL_DATASET_VERSION,
        "non_diagnostic": True,
        "fps_assumption": "none_step_index_velocity_native_fps_unverified",
        "source_archive": load_res.source_archive,
        "source_archive_sha256": load_res.source_archive_sha256,
        "observed_raw_shapes": load_res.observed_raw_shapes,
        "observed_raw_dtypes": load_res.observed_dtypes,
        "canonical_joint_names": list(CANONICAL_JOINT_NAMES),
        "canonical_smpl24_indices": list(CANONICAL_SMPL24_INDICES),
        "angle_names": list(JOINT_ANGLE_NAMES),
        "class_names": list(MMASD_11_CLASSES),
        "preprocess_config": cfg.to_dict(),
        "total_clips_discovered": load_res.total_clips_discovered,
        "valid_sequences": len(pre_seqs),
        "rejected_sequences": len(all_rejected),
        "rejection_reason_counts": rej_reasons,
        "rejected_details": [
            {
                "clip_id": r.clip_id,
                "activity_label": r.activity_label,
                "subject_id": r.subject_id,
                "session_id": r.session_id,
                "reason": r.reason,
                "detail": r.detail,
            }
            for r in all_rejected
        ],
        "oblique_view_count": int(sum(1 for s in pre_seqs if s.is_oblique_view)),
        "raw_frame_length_stats": {
            "min": int(min(raw_lens)) if raw_lens else 0,
            "p05": float(np.percentile(raw_lens, 5)) if raw_lens else 0.0,
            "median": float(np.median(raw_lens)) if raw_lens else 0.0,
            "p95": float(np.percentile(raw_lens, 95)) if raw_lens else 0.0,
            "max": int(max(raw_lens)) if raw_lens else 0,
        },
        "activity_distribution": dict(sorted(Counter(s.activity_label for s in pre_seqs).items())),
        "participant_count": len({s.subject_id for s in pre_seqs}),
        "participant_distribution": dict(sorted(Counter(s.subject_id for s in pre_seqs).items())),
        "dimensions": {
            "coords_xy": list(coords_arr.shape),
            "valid_mask": list(mask_arr.shape),
            "angles_norm": list(save_kw["angles_norm"].shape) if cfg.include_angles else None,
            "velocity_xy": list(save_kw["velocity_xy"].shape) if cfg.include_velocity else None,
            "features_seq_gru_tcn": list(feat_arr.shape),
            "classical_summary_X": list(X_class.shape),
        },
        "elapsed_sec": round(time.time() - t0, 2),
        "v1_artifact_intact": verify_v1_artifact_integrity()[0],
    }
    (out_dir / "dataset_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    cs = {
        p.name: sha256_file(p)
        for p in sorted(out_dir.iterdir())
        if p.is_file() and p.name != "checksums_sha256.json"
    }
    (out_dir / "checksums_sha256.json").write_text(json.dumps(cs, indent=2), encoding="utf-8")
    print(
        f"[Task 3] Built {TEMPORAL_DATASET_VERSION} in {meta['elapsed_sec']}s | "
        f"valid={meta['valid_sequences']} rej={meta['rejected_sequences']} "
        f"gru_tcn={meta['dimensions']['features_seq_gru_tcn']} "
        f"classical={meta['dimensions']['classical_summary_X']}"
    )
    return meta


if __name__ == "__main__":
    build_and_save_temporal_dataset()
