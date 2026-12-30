"""Reusable video-to-MediaPipe Pose 33 dataset and shared preprocessing pipeline (Task 5A).

IMPORTANT STATUS & GOVERNANCE:
- Original MMASD raw RGB videos are NOT publicly distributed (privacy protection per arXiv:2306.08243).
- No real human video dataset has been extracted here; this module provides the validated,
  reusable infrastructure for future consented/authorized video collections ONLY.
- Uses MediaPipe Pose 33 native landmark definitions (NOT assumed interchangeable with SMPL-24).
- Applies mandatory isotropic `(frame_width, frame_height)` pixel scaling BEFORE any angle,
  distance, torso-scale, or velocity calculation so non-square video aspect ratios never distort features.
- Shared `preprocess_mediapipe_pose33_sequence()` is identical for training and future inference.
- NEVER trains models, NEVER integrates into v0.4.0, and NEVER touches v1/v2/v3/Task 3/Task 4 artifacts.
"""

from __future__ import annotations

import csv
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import cv2
import numpy as np

from asdinsight.config import LandmarkConfig
from asdinsight.data.temporal_mmasd import (
    _compute_masked_velocity,
    _interpolate_short_joint_gaps,
    _resample_masked_sequence,
)
from asdinsight.features.pose_activity_v2_experiment import MMASD_11_CLASSES, sha256_file
from asdinsight.features.pose_activity_v3 import _dist, _interior_angle_deg, _midpoint
from asdinsight.landmarks.backend import LandmarkDetectorBackend, MediaPipeSolutionsBackend
from asdinsight.schemas import LandmarkPoint

MEDIAPIPE_DATASET_SCHEMA_VERSION = "mediapipe_pose33_activity_v1"
LABEL_TO_INDEX: dict[str, int] = {name: i for i, name in enumerate(MMASD_11_CLASSES)}

# Official MediaPipe Pose 33 landmark order (BlazePose indices 0..32)
MEDIAPIPE_POSE33_LANDMARK_NAMES: tuple[str, ...] = (
    "nose", "left_eye_inner", "left_eye", "left_eye_outer",
    "right_eye_inner", "right_eye", "right_eye_outer",
    "left_ear", "right_ear", "mouth_left", "mouth_right",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_pinky", "right_pinky",
    "left_index", "right_index", "left_thumb", "right_thumb",
    "left_hip", "right_hip", "left_knee", "right_knee",
    "left_ankle", "right_ankle", "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
)

# Native MediaPipe 15-landmark modeling subset (distinct from SMPL-24 indexing!)
MEDIAPIPE_SUBSET_NAMES: tuple[str, ...] = (
    "nose",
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
    "left_foot_index",
    "right_foot_index",
)
MEDIAPIPE_SUBSET_INDICES: tuple[int, ...] = tuple(
    MEDIAPIPE_POSE33_LANDMARK_NAMES.index(name) for name in MEDIAPIPE_SUBSET_NAMES
)
_S: dict[str, int] = {name: i for i, name in enumerate(MEDIAPIPE_SUBSET_NAMES)}

MP_ANGLE_NAMES: tuple[str, ...] = (
    "left_knee_deg",
    "right_knee_deg",
    "left_hip_deg",
    "right_hip_deg",
    "left_ankle_deg",
    "right_ankle_deg",
    "left_elbow_deg",
    "right_elbow_deg",
)
MP_ANGLE_TRIPLETS: tuple[tuple[int, int, int], ...] = (
    (_S["left_hip"], _S["left_knee"], _S["left_ankle"]),
    (_S["right_hip"], _S["right_knee"], _S["right_ankle"]),
    (_S["left_shoulder"], _S["left_hip"], _S["left_knee"]),
    (_S["right_shoulder"], _S["right_hip"], _S["right_knee"]),
    (_S["left_knee"], _S["left_ankle"], _S["left_foot_index"]),
    (_S["right_knee"], _S["right_ankle"], _S["right_foot_index"]),
    (_S["left_shoulder"], _S["left_elbow"], _S["left_wrist"]),
    (_S["right_shoulder"], _S["right_elbow"], _S["right_wrist"]),
)


@dataclass(frozen=True)
class MediaPipePreprocessConfig:
    """Shared extraction and preprocessing contract for BOTH training and future inference."""

    target_length: int = 64
    min_raw_frames: int = 10
    min_torso_valid_frames: int = 10
    max_gap_frames_interp: int = 3
    min_visibility: float = 0.50
    min_presence: float = 0.50
    pose_model_complexity: Literal[0, 1, 2] = 1
    eps: float = 1e-4
    oblique_ratio_flag: float = 3.50
    include_angles: bool = True
    include_velocity: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": MEDIAPIPE_DATASET_SCHEMA_VERSION,
            "target_length": self.target_length,
            "min_raw_frames": self.min_raw_frames,
            "min_torso_valid_frames": self.min_torso_valid_frames,
            "max_gap_frames_interp": self.max_gap_frames_interp,
            "min_visibility": self.min_visibility,
            "min_presence": self.min_presence,
            "pose_model_complexity": self.pose_model_complexity,
            "eps": self.eps,
            "oblique_ratio_flag": self.oblique_ratio_flag,
            "include_angles": self.include_angles,
            "include_velocity": self.include_velocity,
        }


@dataclass(frozen=True)
class RawMediaPipePoseSequence:
    """Raw extracted MediaPipe Pose 33 normalized landmarks with exact video geometry & ordering."""

    clip_id: str
    subject_id: str
    session_id: str
    activity_label: str
    label_index: int
    frame_width: int
    frame_height: int
    source_fps_hz: float
    frame_indices: np.ndarray        # (T,) int32
    timestamps_sec: np.ndarray       # (T,) float64
    landmarks_norm_xyz: np.ndarray   # (T, 33, 3) float32; NaN where missing/invalid
    visibility: np.ndarray           # (T, 33) float32; NaN if backend omitted
    presence: np.ndarray             # (T, 33) float32; NaN if backend omitted
    valid_mask_33: np.ndarray        # (T, 33) float32; 1.0 valid, 0.0 missing
    pose_detected_flags: np.ndarray  # (T,) bool
    source_video_meta: dict[str, Any] = field(default_factory=dict)

    @property
    def failed_detection_count(self) -> int:
        return int(np.sum(~self.pose_detected_flags))

    @property
    def missing_landmark_ratio(self) -> float:
        total = max(self.valid_mask_33.size, 1)
        return round(1.0 - (float(self.valid_mask_33.sum()) / float(total)), 6)


@dataclass(frozen=True)
class PreprocessedMediaPipeSequence:
    """Fixed-length tensor generated by the shared training/inference preprocessing function."""

    clip_id: str
    subject_id: str
    session_id: str
    activity_label: str
    label_index: int
    raw_length: int
    scale_value_px: float
    iqr_over_median: float
    is_oblique_view: bool
    coords_xy: np.ndarray          # (L, 15, 2) float32 pelvis-centered, torso-P75 scaled
    valid_mask: np.ndarray         # (L, 15) float32
    angles_norm: np.ndarray | None # (L, 8) float32 in [0, 1]
    angle_mask: np.ndarray | None  # (L, 8) float32
    velocity_xy: np.ndarray | None # (L, 15, 2) float32 step-indexed
    features_seq: np.ndarray       # (L, C) float32 ready for sequence models


@dataclass(frozen=True)
class RejectedMediaPipeClip:
    clip_id: str
    activity_label: str
    subject_id: str | None
    reason: str
    detail: str


def _compute_mp_angles(
    coords_xy: np.ndarray,
    valid_mask: np.ndarray,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    t_len = coords_xy.shape[0]
    ang = np.zeros((t_len, len(MP_ANGLE_TRIPLETS)), dtype=np.float32)
    amask = np.zeros((t_len, len(MP_ANGLE_TRIPLETS)), dtype=np.float32)
    for t in range(t_len):
        for k, (ia, ib, ic) in enumerate(MP_ANGLE_TRIPLETS):
            if valid_mask[t, ia] <= 0.5 or valid_mask[t, ib] <= 0.5 or valid_mask[t, ic] <= 0.5:
                continue
            deg = _interior_angle_deg(
                (float(coords_xy[t, ia, 0]), float(coords_xy[t, ia, 1])),
                (float(coords_xy[t, ib, 0]), float(coords_xy[t, ib, 1])),
                (float(coords_xy[t, ic, 0]), float(coords_xy[t, ic, 1])),
                eps=eps,
            )
            if deg is not None and math.isfinite(deg):
                ang[t, k] = float(deg / 180.0)
                amask[t, k] = 1.0
    return ang, amask


def _validate_clip_metadata(
    *,
    clip_id: str,
    subject_id: str,
    session_id: str,
    activity_label: str,
) -> RejectedMediaPipeClip | None:
    """Validate required pseudonymous clip metadata before any file open or frame decode."""
    cid = clip_id.strip()
    sid = subject_id.strip()
    sess = session_id.strip()
    act = activity_label.strip()
    if not cid:
        return RejectedMediaPipeClip(
            clip_id, act, sid or None, "missing_clip_id", "Empty or whitespace-only clip_id."
        )
    if not sid:
        return RejectedMediaPipeClip(
            cid, act, None, "missing_subject_id", "Empty or whitespace-only subject_id."
        )
    if not sess:
        return RejectedMediaPipeClip(
            cid, act, sid, "missing_session_id", "Empty or whitespace-only session_id."
        )
    if act not in LABEL_TO_INDEX:
        return RejectedMediaPipeClip(
            cid, act, sid, "unknown_activity_label",
            f"Label '{act}' not in MMASD_11_CLASSES.",
        )
    return None


def raw_landmarks_to_sequence(
    pose_frames: list[list[LandmarkPoint]],
    *,
    frame_indices: list[int],
    timestamps_sec: list[float],
    frame_width: int,
    frame_height: int,
    source_fps_hz: float,
    clip_id: str,
    subject_id: str,
    session_id: str,
    activity_label: str,
    config: MediaPipePreprocessConfig | None = None,
    source_video_meta: dict[str, Any] | None = None,
) -> tuple[RawMediaPipePoseSequence | None, RejectedMediaPipeClip | None]:
    """Validate and pack raw per-frame MediaPipe Pose 33 detections into a structured sequence."""
    cfg = config or MediaPipePreprocessConfig()
    meta_err = _validate_clip_metadata(
        clip_id=clip_id,
        subject_id=subject_id,
        session_id=session_id,
        activity_label=activity_label,
    )
    if meta_err is not None:
        return None, meta_err
    if frame_width <= 0 or frame_height <= 0 or not math.isfinite(source_fps_hz) or source_fps_hz <= 0.0:
        return None, RejectedMediaPipeClip(
            clip_id, activity_label, subject_id, "invalid_video_geometry",
            f"Invalid W={frame_width}, H={frame_height}, fps={source_fps_hz}.",
        )
    t_len = len(pose_frames)
    if t_len < cfg.min_raw_frames:
        return None, RejectedMediaPipeClip(
            clip_id, activity_label, subject_id, "too_few_frames",
            f"Frame count {t_len} < min_raw_frames={cfg.min_raw_frames}.",
        )
    if len(frame_indices) != t_len or len(timestamps_sec) != t_len:
        return None, RejectedMediaPipeClip(
            clip_id, activity_label, subject_id, "temporal_length_mismatch",
            "frame_indices/timestamps_sec length mismatch vs pose_frames.",
        )
    for i in range(1, t_len):
        if not math.isfinite(timestamps_sec[i]) or timestamps_sec[i] <= timestamps_sec[i - 1]:
            return None, RejectedMediaPipeClip(
                clip_id, activity_label, subject_id, "non_monotonic_timestamps",
                f"Timestamps must strictly increase (index {i}).",
            )

    xyz = np.full((t_len, 33, 3), np.nan, dtype=np.float32)
    vis = np.full((t_len, 33), np.nan, dtype=np.float32)
    pres = np.full((t_len, 33), np.nan, dtype=np.float32)
    mask = np.zeros((t_len, 33), dtype=np.float32)
    detected = np.zeros((t_len,), dtype=bool)

    for t, lms in enumerate(pose_frames):
        if not lms or len(lms) < 33:
            continue
        detected[t] = True
        for j in range(33):
            pt = lms[j]
            v = pt.visibility
            pr = pt.presence
            if v is not None:
                vis[t, j] = float(v)
            if pr is not None:
                pres[t, j] = float(pr)
            if not (math.isfinite(pt.x) and math.isfinite(pt.y) and math.isfinite(pt.z)):
                continue
            if v is not None and float(v) < cfg.min_visibility:
                continue
            if pr is not None and float(pr) < cfg.min_presence:
                continue
            xyz[t, j, 0] = float(pt.x)
            xyz[t, j, 1] = float(pt.y)
            xyz[t, j, 2] = float(pt.z)
            mask[t, j] = 1.0

    if float(mask.sum()) == 0.0:
        return None, RejectedMediaPipeClip(
            clip_id, activity_label, subject_id, "no_valid_landmarks",
            "Zero valid MediaPipe Pose 33 landmarks survived visibility/presence filtering.",
        )

    return (
        RawMediaPipePoseSequence(
            clip_id=clip_id,
            subject_id=subject_id.strip(),
            session_id=session_id.strip(),
            activity_label=activity_label,
            label_index=LABEL_TO_INDEX[activity_label],
            frame_width=int(frame_width),
            frame_height=int(frame_height),
            source_fps_hz=float(source_fps_hz),
            frame_indices=np.asarray(frame_indices, dtype=np.int32),
            timestamps_sec=np.asarray(timestamps_sec, dtype=np.float64),
            landmarks_norm_xyz=xyz,
            visibility=vis,
            presence=pres,
            valid_mask_33=mask,
            pose_detected_flags=detected,
            source_video_meta=dict(source_video_meta or {}),
        ),
        None,
    )


def preprocess_mediapipe_pose33_sequence(
    raw: RawMediaPipePoseSequence,
    config: MediaPipePreprocessConfig | None = None,
) -> tuple[PreprocessedMediaPipeSequence | None, RejectedMediaPipeClip | None]:
    """SHARED preprocessing used identically by training dataset creation AND future inference.

    1. Scales MediaPipe normalized `[0, 1]` `(x, y)` to isotropic pixel coordinates `(x*W, y*H)`.
    2. Selects native MediaPipe 15-joint subset (`MEDIAPIPE_SUBSET_INDICES`).
    3. Centers each frame on pelvis midpoint (`mid(left_hip=23, right_hip=24)`).
    4. Scales by clip P75 2D projected torso length (`mid(shoulders) -> mid(hips)`).
    5. Interpolates only short gaps (`<= max_gap_frames_interp`), never bridges long dropouts.
    6. Resamples cleanly to `target_length` and computes masked angles + step-indexed velocities.
    """
    cfg = config or MediaPipePreprocessConfig()
    t_len = raw.landmarks_norm_xyz.shape[0]
    j_len = len(MEDIAPIPE_SUBSET_INDICES)
    w, h = float(raw.frame_width), float(raw.frame_height)

    # Mandatory isotropic pixel scaling!
    px_xy = np.full((t_len, j_len, 2), np.nan, dtype=np.float32)
    mask15 = np.zeros((t_len, j_len), dtype=np.float32)
    for j, mp_idx in enumerate(MEDIAPIPE_SUBSET_INDICES):
        ok = raw.valid_mask_33[:, mp_idx] > 0.5
        px_xy[ok, j, 0] = raw.landmarks_norm_xyz[ok, mp_idx, 0] * w
        px_xy[ok, j, 1] = raw.landmarks_norm_xyz[ok, mp_idx, 1] * h
        mask15[ok, j] = 1.0

    ls_i, rs_i = _S["left_shoulder"], _S["right_shoulder"]
    lh_i, rh_i = _S["left_hip"], _S["right_hip"]
    torso_lens: list[float] = []
    ratios: list[float] = []
    pelvis_pts: list[tuple[float, float] | None] = []

    for t in range(t_len):
        lh = (float(px_xy[t, lh_i, 0]), float(px_xy[t, lh_i, 1])) if mask15[t, lh_i] > 0.5 else None
        rh = (float(px_xy[t, rh_i, 0]), float(px_xy[t, rh_i, 1])) if mask15[t, rh_i] > 0.5 else None
        ls = (float(px_xy[t, ls_i, 0]), float(px_xy[t, ls_i, 1])) if mask15[t, ls_i] > 0.5 else None
        rs = (float(px_xy[t, rs_i, 0]), float(px_xy[t, rs_i, 1])) if mask15[t, rs_i] > 0.5 else None
        hm = _midpoint(lh, rh)
        pelvis_pts.append(hm)
        sm = _midpoint(ls, rs)
        tl = _dist(sm, hm)
        if tl is not None and math.isfinite(tl) and tl > cfg.eps:
            torso_lens.append(tl)
            sw = _dist(ls, rs)
            if sw is not None and math.isfinite(sw) and sw > cfg.eps:
                ratios.append(tl / sw)

    if len(torso_lens) < cfg.min_torso_valid_frames:
        return None, RejectedMediaPipeClip(
            raw.clip_id, raw.activity_label, raw.subject_id, "too_few_valid_torso_frames",
            f"Valid torso frames {len(torso_lens)} < {cfg.min_torso_valid_frames}.",
        )
    arr = np.asarray(torso_lens, dtype=np.float64)
    q25, q50, q75 = float(np.percentile(arr, 25)), float(np.percentile(arr, 50)), float(np.percentile(arr, 75))
    iqr_over_med = (q75 - q25) / max(q50, cfg.eps)
    if q75 <= cfg.eps:
        return None, RejectedMediaPipeClip(
            raw.clip_id, raw.activity_label, raw.subject_id, "scale_collapsed",
            f"Torso P75 scale collapsed: {q75}.",
        )
    med_ratio = float(np.median(ratios)) if ratios else None
    is_oblique = (len(ratios) < cfg.min_torso_valid_frames) or (
        med_ratio is not None and med_ratio > cfg.oblique_ratio_flag
    )

    rel = np.zeros((t_len, j_len, 2), dtype=np.float32)
    rel_mask = np.zeros((t_len, j_len), dtype=np.float32)
    for t in range(t_len):
        hm = pelvis_pts[t]
        if hm is None:
            continue
        for j in range(j_len):
            if mask15[t, j] > 0.5:
                rel[t, j, 0] = (float(px_xy[t, j, 0]) - hm[0]) / q75
                rel[t, j, 1] = (float(px_xy[t, j, 1]) - hm[1]) / q75
                rel_mask[t, j] = 1.0

    rel_i, mask_i = _interpolate_short_joint_gaps(rel, rel_mask, cfg.max_gap_frames_interp)
    coords_r, mask_r = _resample_masked_sequence(rel_i, mask_i, cfg.target_length)

    parts: list[np.ndarray] = [coords_r.reshape(cfg.target_length, j_len * 2), mask_r]
    angles_n: np.ndarray | None = None
    angle_m: np.ndarray | None = None
    if cfg.include_angles:
        angles_n, angle_m = _compute_mp_angles(coords_r, mask_r)
        parts.append(angles_n)
    vel_xy: np.ndarray | None = None
    if cfg.include_velocity:
        vel_xy = _compute_masked_velocity(coords_r, mask_r)
        parts.append(vel_xy.reshape(cfg.target_length, j_len * 2))

    return (
        PreprocessedMediaPipeSequence(
            clip_id=raw.clip_id,
            subject_id=raw.subject_id,
            session_id=raw.session_id,
            activity_label=raw.activity_label,
            label_index=raw.label_index,
            raw_length=t_len,
            scale_value_px=round(q75, 4),
            iqr_over_median=round(iqr_over_med, 6),
            is_oblique_view=is_oblique,
            coords_xy=coords_r,
            valid_mask=mask_r,
            angles_norm=angles_n,
            angle_mask=angle_m,
            velocity_xy=vel_xy,
            features_seq=np.concatenate(parts, axis=1).astype(np.float32),
        ),
        None,
    )


def extract_mediapipe_sequence_from_video(
    video_path: Path | str,
    *,
    clip_id: str,
    subject_id: str,
    session_id: str,
    activity_label: str,
    config: MediaPipePreprocessConfig | None = None,
    backend: LandmarkDetectorBackend | None = None,
) -> tuple[RawMediaPipePoseSequence | None, RejectedMediaPipeClip | None]:
    """Decode a permitted video at NATIVE FPS using existing video loader and extract Pose 33 landmarks."""
    cfg = config or MediaPipePreprocessConfig()
    meta_err = _validate_clip_metadata(
        clip_id=clip_id,
        subject_id=subject_id,
        session_id=session_id,
        activity_label=activity_label,
    )
    if meta_err is not None:
        return None, meta_err

    vpath = Path(video_path)
    safe_label = vpath.name or clip_id.strip() or "video"
    if not str(video_path).strip() or not vpath.exists():
        return None, RejectedMediaPipeClip(
            clip_id.strip(),
            activity_label.strip(),
            subject_id.strip(),
            "missing_video_file",
            f"Video file not found: {safe_label}",
        )

    owns_backend = backend is None
    det = backend
    pose_frames: list[list[LandmarkPoint]] = []
    fidxs: list[int] = []
    ts: list[float] = []
    w = h = 0
    fps = 0.0
    video_sha = sha256_file(vpath)
    codec: str | None = None

    try:
        cap = cv2.VideoCapture(str(vpath))
        if not cap.isOpened():
            cap.release()
            return None, RejectedMediaPipeClip(
                clip_id.strip(),
                activity_label.strip(),
                subject_id.strip(),
                "unreadable_video",
                f"Unable to open video: {safe_label}",
            )
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS))
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
            fourcc = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
            if fourcc != 0:
                codec = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4)).strip() or None
            if not math.isfinite(fps) or fps <= 0.0 or w <= 0 or h <= 0:
                return None, RejectedMediaPipeClip(
                    clip_id.strip(),
                    activity_label.strip(),
                    subject_id.strip(),
                    "invalid_video_metadata",
                    f"Invalid video metadata for {safe_label}: w={w}, h={h}, fps={fps}",
                )
            if det is None:
                lm_cfg = LandmarkConfig(
                    pose_model_complexity=cfg.pose_model_complexity,
                    min_landmark_visibility=cfg.min_visibility,
                )
                det = MediaPipeSolutionsBackend(lm_cfg)
            idx = 0
            while True:
                ok, frame_bgr = cap.read()
                if not ok or frame_bgr is None:
                    break
                res = det.detect(frame_bgr)
                pose_frames.append(list(res.pose_landmarks))
                fidxs.append(idx)
                ts.append(float(idx) / fps)
                idx += 1
        finally:
            cap.release()
    finally:
        if owns_backend and det is not None:
            det.close()

    return raw_landmarks_to_sequence(
        pose_frames,
        frame_indices=fidxs,
        timestamps_sec=ts,
        frame_width=w,
        frame_height=h,
        source_fps_hz=fps,
        clip_id=clip_id,
        subject_id=subject_id,
        session_id=session_id,
        activity_label=activity_label,
        config=cfg,
        source_video_meta={
            "filename": vpath.name,
            "file_size_bytes": vpath.stat().st_size,
            "video_sha256": video_sha,
            "codec": codec,
            "native_frame_count": len(fidxs),
            "duration_sec": round(len(fidxs) / fps, 4) if fps > 0 else 0.0,
        },
    )


def build_mediapipe_activity_dataset_from_manifest(
    manifest_csv_path: Path | str,
    out_dir: Path | str,
    *,
    config: MediaPipePreprocessConfig | None = None,
    backend: LandmarkDetectorBackend | None = None,
) -> dict[str, Any]:
    """Batch-build a verified MediaPipe Pose 33 dataset from a consented CSV manifest.

    Required CSV columns: `clip_id,subject_id,session_id,activity_label,video_path,consent_verified`.
    Refuses any row where `consent_verified` is not explicitly `true`/`1`/`yes`.
    """
    cfg = config or MediaPipePreprocessConfig()
    mpath = Path(manifest_csv_path)
    odir = Path(out_dir)
    if odir.exists() and any(odir.iterdir()):
        raise RuntimeError(f"ABORT: Refusing to overwrite non-empty output directory: {odir}")
    odir.mkdir(parents=True, exist_ok=True)

    raw_kept: list[RawMediaPipePoseSequence] = []
    pre_kept: list[PreprocessedMediaPipeSequence] = []
    rejected: list[RejectedMediaPipeClip] = []

    with mpath.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        required = {"clip_id", "subject_id", "session_id", "activity_label", "video_path", "consent_verified"}
        if not reader.fieldnames or not required.issubset(set(reader.fieldnames)):
            raise ValueError(f"Manifest missing required columns: {sorted(required)}")

        for row in reader:
            cid = str(row["clip_id"] or "").strip()
            sid = str(row["subject_id"] or "").strip()
            sess = str(row["session_id"] or "").strip()
            act = str(row["activity_label"] or "").strip()
            vpath = str(row["video_path"] or "").strip()
            consent = str(row["consent_verified"] or "").strip().lower() in {"true", "1", "yes"}
            if not consent:
                rejected.append(
                    RejectedMediaPipeClip(cid, act, sid or None, "consent_not_verified", "consent_verified must be true.")
                )
                continue
            meta_err = _validate_clip_metadata(
                clip_id=cid,
                subject_id=sid,
                session_id=sess,
                activity_label=act,
            )
            if meta_err is not None:
                rejected.append(meta_err)
                continue
            if not vpath:
                rejected.append(
                    RejectedMediaPipeClip(cid, act, sid, "missing_video_file", f"Empty video_path for clip '{cid}'.")
                )
                continue
            raw_seq, r_err = extract_mediapipe_sequence_from_video(
                vpath,
                clip_id=cid,
                subject_id=sid,
                session_id=sess,
                activity_label=act,
                config=cfg,
                backend=backend,
            )
            if r_err is not None or raw_seq is None:
                rejected.append(r_err or RejectedMediaPipeClip(cid, act, sid or None, "unknown_error", ""))
                continue
            pre_seq, p_err = preprocess_mediapipe_pose33_sequence(raw_seq, config=cfg)
            if p_err is not None or pre_seq is None:
                rejected.append(p_err or RejectedMediaPipeClip(cid, act, sid or None, "preprocess_error", ""))
                continue
            raw_kept.append(raw_seq)
            pre_kept.append(pre_seq)

    if pre_kept:
        np.savez_compressed(
            odir / f"mediapipe_dataset_T{cfg.target_length}.npz",
            coords_xy=np.stack([s.coords_xy for s in pre_kept], axis=0),
            valid_mask=np.stack([s.valid_mask for s in pre_kept], axis=0),
            features_seq=np.stack([s.features_seq for s in pre_kept], axis=0),
            clip_ids=np.asarray([s.clip_id for s in pre_kept]),
            subject_ids=np.asarray([s.subject_id for s in pre_kept]),
            session_ids=np.asarray([s.session_id for s in pre_kept]),
            activity_labels=np.asarray([s.activity_label for s in pre_kept]),
            label_indices=np.asarray([s.label_index for s in pre_kept], dtype=np.int64),
            raw_lengths=np.asarray([s.raw_length for s in pre_kept], dtype=np.int32),
            scale_values_px=np.asarray([s.scale_value_px for s in pre_kept], dtype=np.float32),
            is_oblique_view=np.asarray([s.is_oblique_view for s in pre_kept], dtype=bool),
            subset_landmark_names=np.asarray(MEDIAPIPE_SUBSET_NAMES),
            class_names=np.asarray(MMASD_11_CLASSES),
        )

    meta = {
        "schema_version": MEDIAPIPE_DATASET_SCHEMA_VERSION,
        "non_diagnostic": True,
        "preprocess_config": cfg.to_dict(),
        "valid_sequences": len(pre_kept),
        "rejected_sequences": len(rejected),
        "rejection_reason_counts": dict(Counter(r.reason for r in rejected)),
        "rejected_details": [r.__dict__ for r in rejected],
        "activity_distribution": dict(sorted(Counter(s.activity_label for s in pre_kept).items())),
        "participant_distribution": dict(sorted(Counter(s.subject_id for s in pre_kept).items())),
        "mean_missing_landmark_ratio": round(float(np.mean([r.missing_landmark_ratio for r in raw_kept])), 4) if raw_kept else None,
        "failed_detection_frames_total": int(sum(r.failed_detection_count for r in raw_kept)),
        "features_seq_shape": list(np.stack([s.features_seq for s in pre_kept], axis=0).shape) if pre_kept else None,
    }
    (odir / "dataset_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    cs = {p.name: sha256_file(p) for p in sorted(odir.iterdir()) if p.is_file() and p.name != "checksums_sha256.json"}
    (odir / "checksums_sha256.json").write_text(json.dumps(cs, indent=2), encoding="utf-8")
    return meta
