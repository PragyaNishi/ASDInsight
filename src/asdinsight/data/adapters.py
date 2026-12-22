"""Permitted dataset loaders and format normalizers reusing Phase 2 skeleton/normalizer modules."""

from __future__ import annotations

import csv
import json
import math
import os
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from asdinsight.config import AppConfig, TrainingConfig, load_app_config, load_training_config
from asdinsight.data.registry import get_dataset_limits
from asdinsight.landmarks.normalizer import (
    NormalizationStrategy,
    interpolate_missing_landmarks,
    normalize_landmark_sequence,
    smooth_landmark_sequence,
)
from asdinsight.landmarks.skeleton import harmonize_upper_body
from asdinsight.schemas import (
    AudioCueEvent,
    DatasetAvailabilityStatus,
    DatasetLoadReport,
    DatasetSourceName,
    FrameLandmarks,
    LandmarkPoint,
    NormalizedSampleRecord,
    SkeletonSourceFormat,
)

# Kinect v2 25-joint canonical name order matching SKELETON_FORMAT_MAPS["kinect_v2"]
_KINECT_V2_NAMED_INDICES: dict[str, int] = {
    "head": 3,
    "left_shoulder": 4,
    "shoulderleft": 4,
    "leftshoulder": 4,
    "right_shoulder": 8,
    "shoulderright": 8,
    "rightshoulder": 8,
    "left_elbow": 5,
    "elbowleft": 5,
    "leftelbow": 5,
    "right_elbow": 9,
    "elbowright": 9,
    "rightelbow": 9,
    "left_wrist": 6,
    "wristleft": 6,
    "leftwrist": 6,
    "right_wrist": 10,
    "wristright": 10,
    "rightwrist": 10,
    "left_hip": 12,
    "hipleft": 12,
    "lefthip": 12,
    "right_hip": 16,
    "hipright": 16,
    "righthip": 16,
}


def _safe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        parsed = float(value)
        return parsed if math.isfinite(parsed) else None
    except (TypeError, ValueError):
        return None


def _read_manifest_rows(root_path: Path, candidate_names: Sequence[str]) -> list[dict[str, Any]]:
    """Read rows from the first available CSV or JSON manifest inside root_path."""
    for name in candidate_names:
        candidate = root_path / name
        if not candidate.exists():
            continue
        if candidate.suffix.lower() == ".csv":
            with candidate.open("r", encoding="utf-8-sig", newline="") as handle:
                return [dict(row) for row in csv.DictReader(handle)]
        if candidate.suffix.lower() == ".json":
            data = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [dict(item) for item in data]
            if isinstance(data, dict) and isinstance(data.get("records"), list):
                return [dict(item) for item in data["records"]]
    return []


def _parse_flat_or_nested_points(
    raw_points: Any,
    *,
    default_stride: int = 3,
    default_visibility: float = 1.0,
) -> list[LandmarkPoint]:
    """Parse [x, y, conf, ...] flat arrays or [[x, y, ...], ...] point lists."""
    if not raw_points or not isinstance(raw_points, list):
        return []

    points: list[LandmarkPoint] = []
    if all(isinstance(v, (int, float)) for v in raw_points):
        stride = default_stride
        if len(raw_points) in (25 * 4, 18 * 4, 33 * 4):
            stride = 4
        elif len(raw_points) in (25 * 3, 18 * 3, 33 * 3):
            stride = 3
        elif len(raw_points) in (25 * 2, 18 * 2):
            stride = 2

        for idx in range(0, len(raw_points) - stride + 1, stride):
            x = float(raw_points[idx])
            y = float(raw_points[idx + 1])
            if stride == 2:
                z, vis = 0.0, default_visibility
            elif stride == 3:
                # 2D OpenPose [x, y, conf] -> treat 3rd element as confidence when in [0, 1]
                third = float(raw_points[idx + 2])
                z, vis = 0.0, max(0.0, min(1.0, third))
            else:
                z = float(raw_points[idx + 2])
                vis = max(0.0, min(1.0, float(raw_points[idx + 3])))
            if x == 0.0 and y == 0.0 and vis == 0.0:
                points.append(LandmarkPoint(x=0.0, y=0.0, z=0.0, visibility=0.0))
            else:
                points.append(LandmarkPoint(x=x, y=y, z=z, visibility=vis))
        return points

    for item in raw_points:
        if isinstance(item, (list, tuple)) and len(item) >= 2:
            x = float(item[0])
            y = float(item[1])
            z = float(item[2]) if len(item) >= 3 else 0.0
            vis = float(item[3]) if len(item) >= 4 else default_visibility
            vis = max(0.0, min(1.0, vis))
            points.append(LandmarkPoint(x=x, y=y, z=z, visibility=vis))
        elif isinstance(item, dict):
            x = _safe_float(item.get("x"))
            y = _safe_float(item.get("y"))
            z = _safe_float(item.get("z")) or 0.0
            vis = _safe_float(item.get("visibility", item.get("confidence", item.get("score"))))
            if x is None or y is None:
                points.append(LandmarkPoint(x=0.0, y=0.0, z=0.0, visibility=0.0))
            else:
                points.append(
                    LandmarkPoint(
                        x=x,
                        y=y,
                        z=z,
                        visibility=max(0.0, min(1.0, vis if vis is not None else default_visibility)),
                    )
                )
    return points


def _parse_named_kinect_joints(joint_dict: dict[str, Any]) -> list[LandmarkPoint]:
    """Map named Kinect v2 joint dictionary into a 25-slot Kinect v2 array."""
    slots = [LandmarkPoint(x=0.0, y=0.0, z=0.0, visibility=0.0) for _ in range(25)]
    for raw_name, raw_val in joint_dict.items():
        slot_idx = _KINECT_V2_NAMED_INDICES.get(raw_name.strip().lower())
        if slot_idx is None:
            continue
        parsed = _parse_flat_or_nested_points([raw_val])
        if parsed:
            slots[slot_idx] = parsed[0]
    return slots


def _gaze_vector_to_euler(gaze_vec: Sequence[float]) -> dict[str, float] | None:
    """Convert a 3D unit/unnormalized gaze vector [gx, gy, gz] into approximate yaw/pitch deg."""
    if len(gaze_vec) < 3:
        return None
    gx, gy, gz = float(gaze_vec[0]), float(gaze_vec[1]), float(gaze_vec[2])
    if not (math.isfinite(gx) and math.isfinite(gy) and math.isfinite(gz)):
        return None
    depth = max(abs(gz), 1e-6)
    yaw_deg = float(math.degrees(math.atan2(gx, depth)))
    pitch_deg = float(math.degrees(math.atan2(gy, depth)))
    return {"yaw": yaw_deg, "pitch": pitch_deg, "roll": 0.0}


def _summarize_normalization_method(frames: Sequence[FrameLandmarks]) -> str:
    """Summarize the dominant normalization method used across normalized frames."""
    methods = [f.normalization_method for f in frames if f.normalization_method]
    if not methods:
        return "none"
    unique = sorted(set(methods))
    return unique[0] if len(unique) == 1 else ",".join(unique)


def _normalize_frame_sequence(
    raw_frames: Sequence[dict[str, Any]],
    *,
    source_format: SkeletonSourceFormat,
    app_config: AppConfig,
    retain_raw_pose_landmarks: bool = False,
    normalization_strategy: NormalizationStrategy = "auto",
) -> list[FrameLandmarks]:
    """Convert raw parsed frame dictionaries through Phase 2 harmonization & normalization.

    Note on cross-dataset comparability: pass ``normalization_strategy="shoulder_width"``
    when comparing hip-present datasets (e.g., MMASD) with hip-absent datasets (e.g., DREAM
    v1.2 Kinect v2). Identical normalized dimensions alone do not eliminate camera geometry,
    2D/3D projection, or cohort domain shift.
    """
    lm_cfg = app_config.landmarks
    frame_models: list[FrameLandmarks] = []

    for default_idx, item in enumerate(raw_frames):
        frame_idx = int(item.get("frame_index", default_idx))
        timestamp_sec = float(item.get("timestamp_sec", frame_idx / app_config.video.target_sample_fps))
        pose_pts: list[LandmarkPoint] = item.get("pose_points") or []
        head_euler: dict[str, float] | None = item.get("head_pose_euler")

        inferred_fmt = source_format
        if source_format == "openpose_body25" and len(pose_pts) == 18:
            inferred_fmt = "openpose_coco18"

        upper_body = (
            harmonize_upper_body(
                pose_pts,
                source_format=inferred_fmt,
                min_visibility=lm_cfg.min_landmark_visibility,
            )
            if pose_pts
            else None
        )
        pose_detected = upper_body is not None and upper_body.valid_joint_ratio > 0.0
        face_detected = bool(item.get("face_detected", head_euler is not None))
        subject_detected = pose_detected or face_detected

        frame_models.append(
            FrameLandmarks(
                frame_index=frame_idx,
                timestamp_sec=timestamp_sec,
                subject_detected=subject_detected,
                face_detected=face_detected,
                pose_detected=pose_detected,
                pose_landmarks=pose_pts if retain_raw_pose_landmarks else [],
                upper_body=upper_body,
                head_pose_euler=head_euler,
                normalized=False,
            )
        )

    if not frame_models:
        return []

    interpolated = interpolate_missing_landmarks(
        frame_models,
        max_gap_frames=lm_cfg.max_interpolation_gap_frames,
    )
    normalized = normalize_landmark_sequence(
        interpolated,
        eps=lm_cfg.normalization_eps,
        strategy=normalization_strategy,
    )
    return smooth_landmark_sequence(
        normalized,
        method=lm_cfg.smoothing_method,
        alpha=lm_cfg.smoothing_alpha,
        window=lm_cfg.smoothing_window_frames,
    )


def _extract_ados_dict(row: dict[str, Any]) -> dict[str, float]:
    ados: dict[str, float] = {}

    def _collect(prefix: str, obj: Any) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                key_name = f"{prefix}_{k}" if prefix else str(k)
                if isinstance(v, dict):
                    _collect(key_name, v)
                else:
                    fv = _safe_float(v)
                    if fv is not None:
                        ados[key_name] = fv

    raw_nested = row.get("ados_scores") or row.get("ados")
    if isinstance(raw_nested, dict):
        _collect("", raw_nested)
    for key, val in row.items():
        low = str(key).strip().lower()
        if low.startswith("ados_"):
            fv = _safe_float(val)
            if fv is not None:
                ados[low] = fv
    return ados


def _count_files_recursive(root_path: Path) -> int:
    """Count files recursively using os.scandir without following symlinks."""
    if not root_path.exists() or not root_path.is_dir():
        return 0
    total = 0
    stack = [str(root_path)]
    while stack:
        current = stack.pop()
        try:
            with os.scandir(current) as it:
                for entry in it:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            total += 1
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def _has_binary_or_diagnostic_label(
    source: DatasetSourceName,
    records: Sequence[NormalizedSampleRecord],
) -> bool:
    """Return True only when records carry explicit ASD/TD diagnostic labels (not task/behavior names)."""
    if source == "SSBD":
        return False
    accepted = {"0", "1", "asd", "td", "control", "autism", "neurotypical"}
    for rec in records:
        if rec.label is None:
            continue
        if str(rec.label).strip().lower() in accepted:
            return True
    return False


def _missing_dataset_report(
    source: DatasetSourceName,
    root_path: Path,
    reason: str,
    *,
    availability_status: DatasetAvailabilityStatus | None = None,
    file_count: int = 0,
) -> DatasetLoadReport:
    resolved_status: DatasetAvailabilityStatus = (
        availability_status
        if availability_status is not None
        else ("requires_external_authorisation" if source == "MMDB_RTN" else "not_available_locally")
    )
    return DatasetLoadReport(
        dataset_source=source,
        root_dir=str(root_path),
        available_on_disk=False,
        availability_status=resolved_status,
        num_records=0,
        num_subjects=0,
        file_count=file_count,
        session_count=0,
        clip_count=0,
        has_diagnostic_labels=False,
        has_media_or_skeletons=False,
        records=[],
        warnings=[reason],
        limit_metadata=get_dataset_limits(source),
    )


def _finalize_load_report(
    source: DatasetSourceName,
    root_path: Path,
    records: list[NormalizedSampleRecord],
    warnings: list[str],
    *,
    file_count: int | None = None,
) -> DatasetLoadReport:
    resolved_files = _count_files_recursive(root_path) if file_count is None else file_count
    unique_subjects = {r.subject_id for r in records}
    unique_sessions = {r.session_id for r in records if r.session_id}
    unique_clips = {r.sample_id for r in records}
    has_media = any(bool(r.frames) or bool(r.video_path) for r in records)
    has_diag = _has_binary_or_diagnostic_label(source, records)

    if resolved_files == 0:
        available = False
        status: DatasetAvailabilityStatus = "empty_directory"
    elif not records:
        available = False
        status = (
            "requires_external_authorisation" if source == "MMDB_RTN" else "missing_annotations"
        )
    elif not has_media:
        available = True
        status = "metadata_only"
    elif not has_diag:
        available = True
        status = "missing_annotations"
    else:
        available = True
        status = "available_usable"

    return DatasetLoadReport(
        dataset_source=source,
        root_dir=str(root_path),
        available_on_disk=available,
        availability_status=status,
        num_records=len(records),
        num_subjects=len(unique_subjects),
        file_count=resolved_files,
        session_count=len(unique_sessions),
        clip_count=len(unique_clips),
        has_diagnostic_labels=has_diag,
        has_media_or_skeletons=has_media,
        records=records,
        warnings=warnings,
        limit_metadata=get_dataset_limits(source),
    )


def _candidate_stats(points: Sequence[LandmarkPoint]) -> tuple[float, float, tuple[float, float]] | None:
    """Compute (bbox_height, mean_conf, (cx, cy)) over valid joints."""
    valid = [
        p
        for p in points
        if math.isfinite(p.x)
        and math.isfinite(p.y)
        and (p.visibility is None or p.visibility > 0.1)
        and not (p.x == 0.0 and p.y == 0.0)
    ]
    if not valid:
        return None
    xs = [p.x for p in valid]
    ys = [p.y for p in valid]
    confs = [p.visibility for p in valid if p.visibility is not None]
    mean_conf = float(sum(confs) / len(confs)) if confs else 1.0
    height = max(ys) - min(ys)
    center = (sum(xs) / len(xs), sum(ys) / len(ys))
    return height, mean_conf, center


def _select_tracked_candidate(
    candidates: Sequence[list[LandmarkPoint]],
    prev_center: tuple[float, float] | None,
) -> tuple[list[LandmarkPoint], tuple[float, float] | None]:
    """Select the primary person consistently across frames despite index reordering."""
    scored: list[tuple[list[LandmarkPoint], float, float, tuple[float, float]]] = []
    for pts in candidates:
        stats = _candidate_stats(pts)
        if stats is not None:
            h, conf, center = stats
            scored.append((pts, h, conf, center))

    if not scored:
        return [], prev_center

    if prev_center is None:
        chosen = max(scored, key=lambda item: item[1] * max(item[2], 0.1))
        return chosen[0], chosen[3]

    def _cost(item: tuple[list[LandmarkPoint], float, float, tuple[float, float]]) -> float:
        _, h, conf, center = item
        dist = math.hypot(center[0] - prev_center[0], center[1] - prev_center[1])
        return dist - 0.05 * h - 10.0 * conf

    chosen = min(scored, key=_cost)
    return chosen[0], chosen[3]


def _extract_openpose_candidates(payload: dict[str, Any]) -> list[list[LandmarkPoint]]:
    if isinstance(payload.get("people"), list) and payload["people"]:
        out: list[list[LandmarkPoint]] = []
        for person in payload["people"]:
            raw = person.get("pose_keypoints_3d") or person.get("pose_keypoints_2d")
            pts = _parse_flat_or_nested_points(raw)
            if pts:
                out.append(pts)
        return out
    raw = (
        payload.get("pose_keypoints_3d")
        or payload.get("pose_keypoints_2d")
        or payload.get("keypoints")
    )
    pts = _parse_flat_or_nested_points(raw)
    return [pts] if pts else []


def _load_openpose_frames_from_path(
    sk_path: Path,
    *,
    default_fps: float = 30.0,
) -> list[dict[str, Any]]:
    if not sk_path.exists():
        return []
    prev_center: tuple[float, float] | None = None

    if sk_path.is_dir():
        files = sorted(sk_path.glob("*.json"))
        parsed_frames: list[dict[str, Any]] = []
        for idx, jf in enumerate(files):
            payload = json.loads(jf.read_text(encoding="utf-8"))
            candidates = _extract_openpose_candidates(payload)
            pts, prev_center = _select_tracked_candidate(candidates, prev_center)
            parsed_frames.append(
                {
                    "frame_index": idx,
                    "timestamp_sec": idx / default_fps,
                    "pose_points": pts,
                }
            )
        return parsed_frames

    payload = json.loads(sk_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("frames"), list):
        out: list[dict[str, Any]] = []
        for idx, fr in enumerate(payload["frames"]):
            if isinstance(fr.get("people"), list) and fr["people"]:
                candidates = _extract_openpose_candidates(fr)
                pts, prev_center = _select_tracked_candidate(candidates, prev_center)
            else:
                raw_pts = (
                    fr.get("pose_keypoints_3d")
                    or fr.get("pose_keypoints_2d")
                    or fr.get("keypoints")
                    or fr.get("joints")
                )
                pts = _parse_flat_or_nested_points(raw_pts)
            out.append(
                {
                    "frame_index": int(fr.get("frame_index", idx)),
                    "timestamp_sec": _safe_float(fr.get("timestamp_sec")) or (idx / default_fps),
                    "pose_points": pts,
                }
            )
        return out
    if isinstance(payload, list):
        return [
            {
                "frame_index": idx,
                "timestamp_sec": idx / default_fps,
                "pose_points": _parse_flat_or_nested_points(
                    fr.get("pose_keypoints_2d", fr) if isinstance(fr, dict) else fr
                ),
            }
            for idx, fr in enumerate(payload)
        ]
    return []


def _load_romp_npz_frames_from_dir(
    clip_dir: Path,
    *,
    default_fps: float = 30.0,
) -> list[dict[str, Any]]:
    """Load per-frame ROMP SMPL-24 .npz coordinates with consistent person tracking."""
    if not clip_dir.exists() or not clip_dir.is_dir():
        return []

    npz_files = sorted(clip_dir.glob("*.npz"))
    parsed_frames: list[dict[str, Any]] = []
    prev_center: tuple[float, float] | None = None

    for idx, nf in enumerate(npz_files):
        with np.load(nf, allow_pickle=True) as data:
            if "coordinates" not in data:
                parsed_frames.append(
                    {"frame_index": idx, "timestamp_sec": idx / default_fps, "pose_points": []}
                )
                continue
            coords = np.asarray(data["coordinates"], dtype=np.float64)

        if coords.ndim == 2:
            coords = coords[None, ...]
        candidates: list[list[LandmarkPoint]] = []
        if coords.ndim == 3 and coords.shape[2] >= 2:
            for p_idx in range(coords.shape[0]):
                pts: list[LandmarkPoint] = []
                for j_idx in range(coords.shape[1]):
                    x = float(coords[p_idx, j_idx, 0])
                    y = float(coords[p_idx, j_idx, 1])
                    z = float(coords[p_idx, j_idx, 2]) if coords.shape[2] >= 3 else 0.0
                    valid = math.isfinite(x) and math.isfinite(y) and not (x == 0.0 and y == 0.0)
                    pts.append(
                        LandmarkPoint(
                            x=x if math.isfinite(x) else 0.0,
                            y=y if math.isfinite(y) else 0.0,
                            z=z if math.isfinite(z) else 0.0,
                            visibility=1.0 if valid else 0.0,
                        )
                    )
                candidates.append(pts)

        chosen_pts, prev_center = _select_tracked_candidate(candidates, prev_center)
        parsed_frames.append(
            {
                "frame_index": idx,
                "timestamp_sec": idx / default_fps,
                "pose_points": chosen_pts,
            }
        )
    return parsed_frames


def _parse_mmasd_clip_metadata(clip_name: str, activity_dir_name: str) -> dict[str, str | None]:
    """Extract participant, session, and suffix tokens from MMASD clip names (e.g. as_20583_D16_000_i)."""
    parts = clip_name.strip().split("_")
    subject_id = parts[1].strip() if len(parts) >= 2 and parts[1].strip() else ""
    session_id = parts[2].strip() if len(parts) >= 3 and parts[2].strip() else None
    clip_index = parts[3].strip() if len(parts) >= 4 and parts[3].strip() else None
    clip_suffix = parts[4].strip() if len(parts) >= 5 and parts[4].strip() else None
    return {
        "subject_id": subject_id,
        "session_id": session_id,
        "activity_label": activity_dir_name,
        "clip_index": clip_index,
        "clip_suffix": clip_suffix,
    }


def _discover_mmasd_clip_dirs(
    modality_root: Path,
    max_clips: int | None,
) -> list[tuple[str, Path]]:
    """Collect (activity_name, clip_dir) pairs, balanced across activities and subjects."""
    by_activity: list[list[tuple[str, Path]]] = []
    for act_dir in sorted(p for p in modality_root.iterdir() if p.is_dir()):
        clips = sorted(c for c in act_dir.iterdir() if c.is_dir())
        if not clips:
            continue
        # Reorder clips round-robin by subject_id within each activity so small samples span all subjects.
        by_subj: dict[str, list[Path]] = {}
        for c in clips:
            sid = _parse_mmasd_clip_metadata(c.name, act_dir.name)["subject_id"] or c.name
            by_subj.setdefault(sid, []).append(c)
        ordered_act_clips: list[tuple[str, Path]] = []
        subj_queues = [by_subj[sid] for sid in sorted(by_subj)]
        idx = 0
        while True:
            added = False
            for q in subj_queues:
                if idx < len(q):
                    ordered_act_clips.append((act_dir.name, q[idx]))
                    added = True
            if not added:
                break
            idx += 1
        by_activity.append(ordered_act_clips)

    if not by_activity:
        return []
    if max_clips is None:
        return [item for group in by_activity for item in group]

    # Interleave across activities so bounded samples represent all activity classes and subjects.
    selected: list[tuple[str, Path]] = []
    pos = 0
    while len(selected) < max_clips:
        added_any = False
        for group in by_activity:
            if pos < len(group):
                selected.append(group[pos])
                added_any = True
                if len(selected) >= max_clips:
                    break
        if not added_any:
            break
        pos += 1
    return selected


def load_mmasd(
    root_dir: Path | str,
    app_config: AppConfig | None = None,
    training_config: TrainingConfig | None = None,
    *,
    skeleton_modality: Literal["openpose", "romp_2d", "both"] = "openpose",
    max_clips: int | None = None,
    normalization_strategy: NormalizationStrategy = "auto",
) -> DatasetLoadReport:
    """Load MMASD OpenPose/ROMP skeletons, activity labels, and optional ADOS-2 scores."""
    cfg_app = app_config or load_app_config()
    cfg_train = training_config or load_training_config()
    root_path = Path(root_dir)
    if not root_path.exists():
        return _missing_dataset_report(
            "MMASD", root_path, f"MMASD directory not found on disk: {root_path}"
        )
    file_count = _count_files_recursive(root_path)
    if file_count == 0:
        return _missing_dataset_report(
            "MMASD",
            root_path,
            f"MMASD directory exists but is empty (0 files): {root_path}",
            availability_status="empty_directory",
            file_count=0,
        )

    rows = _read_manifest_rows(
        root_path, ("manifest.csv", "metadata.csv", "labels.csv", "manifest.json")
    )
    records: list[NormalizedSampleRecord] = []
    warnings: list[str] = []

    if rows:
        for idx, row in enumerate(rows):
            subject_id = str(row.get("subject_id", "")).strip()
            if cfg_train.datasets.require_subject_id and not subject_id:
                warnings.append(f"Skipped MMASD row {idx} missing required subject_id.")
                continue

            sample_id = str(row.get("sample_id") or row.get("clip_id") or f"mmasd-{idx}").strip()
            sk_rel = row.get("skeleton_path") or row.get("openpose_path")
            raw_frames = _load_openpose_frames_from_path(root_path / str(sk_rel)) if sk_rel else []

            inferred_fmt: SkeletonSourceFormat = "openpose_body25"
            if raw_frames and len(raw_frames[0].get("pose_points", [])) == 18:
                inferred_fmt = "openpose_coco18"

            norm_frames = _normalize_frame_sequence(
                raw_frames,
                source_format=inferred_fmt,
                app_config=cfg_app,
                normalization_strategy=normalization_strategy,
            )
            records.append(
                NormalizedSampleRecord(
                    sample_id=sample_id,
                    dataset_source="MMASD",
                    subject_id=subject_id,
                    session_id=str(row["session_id"]).strip() if row.get("session_id") else None,
                    source_format=inferred_fmt,
                    label=row.get("label") if row.get("label") not in (None, "") else None,
                    activity_label=(
                        str(row["activity_label"]).strip() if row.get("activity_label") else None
                    ),
                    ados_scores=_extract_ados_dict(row),
                    video_path=(
                        str(root_path / str(row["video_path"])) if row.get("video_path") else None
                    ),
                    frames=norm_frames,
                    metadata={"normalization_method": _summarize_normalization_method(norm_frames)},
                )
            )
        return _finalize_load_report("MMASD", root_path, records, warnings)

    # Auto-discover extracted MMASD skeleton directories (2d_openpose/output and/or romp_2d).
    op_root = root_path / "2d_openpose" / "output"
    if not op_root.exists():
        op_root = root_path / "2d_openpose"
    rm_root = root_path / "romp_2d"

    modalities_to_load: list[tuple[str, Path]] = []
    if skeleton_modality in ("openpose", "both") and op_root.exists():
        modalities_to_load.append(("openpose", op_root))
    if skeleton_modality in ("romp_2d", "both") and rm_root.exists():
        modalities_to_load.append(("romp_2d", rm_root))

    if not modalities_to_load:
        warnings.append("No manifest CSV/JSON or 2d_openpose/romp_2d folders found in MMASD directory.")
        return _finalize_load_report("MMASD", root_path, records, warnings)

    warnings.append(
        "No external ADOS-2 metadata CSV found in MMASD directory; ados_scores remain empty."
    )

    for mod_name, mod_root in modalities_to_load:
        clip_entries = _discover_mmasd_clip_dirs(mod_root, max_clips=max_clips)
        for act_name, clip_dir in clip_entries:
            parsed_meta = _parse_mmasd_clip_metadata(clip_dir.name, act_name)
            subject_id = parsed_meta["subject_id"] or ""
            if cfg_train.datasets.require_subject_id and not subject_id:
                warnings.append(f"Skipped MMASD clip '{clip_dir.name}' missing subject_id.")
                continue

            if mod_name == "openpose":
                raw_frames = _load_openpose_frames_from_path(clip_dir)
                inferred_fmt = (
                    "openpose_coco18"
                    if raw_frames and len(raw_frames[0].get("pose_points", [])) == 18
                    else "openpose_body25"
                )
            else:
                raw_frames = _load_romp_npz_frames_from_dir(clip_dir)
                inferred_fmt = "romp_smpl24"

            if not raw_frames:
                warnings.append(
                    f"Clip '{clip_dir.name}' ({mod_name}) has 0 frame files on disk."
                )

            norm_frames = _normalize_frame_sequence(
                raw_frames,
                source_format=inferred_fmt,
                app_config=cfg_app,
                normalization_strategy=normalization_strategy,
            )
            sample_id = (
                f"{clip_dir.name}__{mod_name}"
                if skeleton_modality == "both"
                else clip_dir.name
            )
            records.append(
                NormalizedSampleRecord(
                    sample_id=sample_id,
                    dataset_source="MMASD",
                    subject_id=subject_id,
                    session_id=parsed_meta["session_id"],
                    source_format=inferred_fmt,
                    label=None,
                    activity_label=act_name,
                    ados_scores={},
                    frames=norm_frames,
                    metadata={
                        "modality": mod_name,
                        "clip_index": parsed_meta["clip_index"],
                        "clip_suffix": parsed_meta["clip_suffix"],
                        "normalization_method": _summarize_normalization_method(norm_frames),
                    },
                )
            )

    return _finalize_load_report("MMASD", root_path, records, warnings)


def _parse_ssbd_timestamp(token: str) -> float | None:
    """Parse SSBD timestamp tokens (4-digit MMSS like '0212' -> 132s, or plain seconds)."""
    cleaned = token.strip()
    if not cleaned:
        return None
    if len(cleaned) == 4 and cleaned.isdigit():
        minutes = int(cleaned[:2])
        seconds = int(cleaned[2:])
        if seconds < 60:
            return float(minutes * 60 + seconds)
    return _safe_float(cleaned)


def _find_local_ssbd_video(root_path: Path, video_id: str) -> str | None:
    for ext in (".mp4", ".avi", ".mov", ".webm"):
        for candidate in (
            root_path / f"{video_id}{ext}",
            root_path / "videos" / f"{video_id}{ext}",
            root_path / "Videos" / f"{video_id}{ext}",
        ):
            if candidate.exists():
                return str(candidate)
    return None


def _read_ssbd_xml_annotations(root_path: Path) -> list[dict[str, Any]]:
    xml_files = sorted(root_path.glob("**/*.xml"))
    rows: list[dict[str, Any]] = []
    for xf in xml_files:
        try:
            tree = ET.parse(xf)
            root = tree.getroot()
            video_id = root.attrib.get("id") or xf.stem
            explicit_subj = root.attrib.get("subject_id") or root.attrib.get("uploader_id")
            subject_id = explicit_subj or video_id
            is_proxy = 0 if explicit_subj else 1

            dur_txt = (root.findtext("duration") or "").strip().rstrip("sS")
            duration_sec = _safe_float(dur_txt)
            persons_val = _safe_float(root.findtext("persons"))
            width_val = _safe_float(root.findtext("width"))
            height_val = _safe_float(root.findtext("height"))
            frames_val = _safe_float(root.findtext("frames"))
            conversation = (root.findtext("conversation") or "").strip() or None
            local_video = _find_local_ssbd_video(root_path, video_id)

            for b_idx, beh in enumerate(root.findall(".//behaviour") + root.findall(".//behavior")):
                beh_id = beh.attrib.get("id") or f"b_{b_idx + 1:02d}"
                category = (beh.findtext("category") or beh.attrib.get("category") or "").strip()
                intensity = (beh.findtext("intensity") or "").strip() or None
                bodypart = (beh.findtext("bodypart") or "").strip() or None
                modality = (beh.findtext("modality") or "").strip() or None
                time_txt = (beh.findtext("time") or "").strip()

                start_sec, end_sec = None, None
                sep = (
                    "::"
                    if "::" in time_txt
                    else (":" if ":" in time_txt else ("-" if "-" in time_txt else None))
                )
                if sep is not None:
                    parts = time_txt.split(sep, 1)
                    start_sec = _parse_ssbd_timestamp(parts[0])
                    end_sec = _parse_ssbd_timestamp(parts[1])

                rows.append(
                    {
                        "sample_id": f"{video_id}_{beh_id}_{len(rows)}",
                        "video_id": video_id,
                        "subject_id": subject_id,
                        "subject_id_is_proxy": is_proxy,
                        "label": category or None,
                        "activity_label": category or None,
                        "intensity": intensity,
                        "bodypart": bodypart,
                        "modality": modality,
                        "start_sec": start_sec,
                        "end_sec": end_sec,
                        "duration_sec": duration_sec,
                        "persons": int(persons_val) if persons_val is not None else None,
                        "width": int(width_val) if width_val is not None else None,
                        "height": int(height_val) if height_val is not None else None,
                        "frame_count": int(frames_val) if frames_val is not None else None,
                        "conversation": conversation,
                        "video_path": local_video,
                    }
                )
        except ET.ParseError:
            continue
    return rows


def load_ssbd(
    root_dir: Path | str,
    app_config: AppConfig | None = None,
    training_config: TrainingConfig | None = None,
) -> DatasetLoadReport:
    """Load SSBD repetitive behavior clip annotations and optional pre-extracted keypoints."""
    cfg_app = app_config or load_app_config()
    cfg_train = training_config or load_training_config()
    root_path = Path(root_dir)
    if not root_path.exists():
        return _missing_dataset_report(
            "SSBD", root_path, f"SSBD directory not found on disk: {root_path}"
        )
    file_count = _count_files_recursive(root_path)
    if file_count == 0:
        return _missing_dataset_report(
            "SSBD",
            root_path,
            f"SSBD directory exists but is empty (0 files): {root_path}",
            availability_status="empty_directory",
            file_count=0,
        )

    rows = _read_manifest_rows(root_path, ("annotations.csv", "manifest.csv", "annotations.json"))
    if not rows:
        rows = _read_ssbd_xml_annotations(root_path)

    records: list[NormalizedSampleRecord] = []
    warnings: list[str] = []
    if not rows:
        warnings.append("No SSBD annotations CSV/JSON/XML found; 0 records loaded.")
        return _finalize_load_report("SSBD", root_path, records, warnings)

    proxy_count = 0
    for idx, row in enumerate(rows):
        subject_id = str(row.get("subject_id", "")).strip()
        if cfg_train.datasets.require_subject_id and not subject_id:
            warnings.append(f"Skipped SSBD row {idx} missing required subject_id.")
            continue
        if row.get("subject_id_is_proxy") == 1:
            proxy_count += 1

        sample_id = str(row.get("sample_id") or row.get("clip_id") or f"ssbd-{idx}").strip()
        sk_rel = row.get("skeleton_path")
        raw_frames = _load_openpose_frames_from_path(root_path / str(sk_rel)) if sk_rel else []
        fmt: SkeletonSourceFormat = (
            "openpose_coco18"
            if raw_frames and len(raw_frames[0].get("pose_points", [])) == 18
            else ("openpose_body25" if raw_frames else "canonical")
        )
        norm_frames = _normalize_frame_sequence(raw_frames, source_format=fmt, app_config=cfg_app)

        raw_vp = row.get("video_path")
        resolved_vp = (
            str(raw_vp)
            if (raw_vp and Path(str(raw_vp)).is_absolute())
            else (str(root_path / str(raw_vp)) if raw_vp else None)
        )

        behavior_lbl = row.get("behavior_class") or row.get("activity_label") or row.get("label")
        records.append(
            NormalizedSampleRecord(
                sample_id=sample_id,
                dataset_source="SSBD",
                subject_id=subject_id,
                session_id=str(row["video_id"]) if row.get("video_id") else None,
                source_format=fmt,
                label=behavior_lbl,
                activity_label=str(behavior_lbl) if behavior_lbl is not None else None,
                video_path=resolved_vp,
                frames=norm_frames,
                metadata={
                    "start_sec": _safe_float(row.get("start_sec")),
                    "end_sec": _safe_float(row.get("end_sec")),
                    "duration_sec": _safe_float(row.get("duration_sec")),
                    "intensity": row.get("intensity"),
                    "bodypart": row.get("bodypart"),
                    "modality": row.get("modality"),
                    "persons": row.get("persons"),
                    "conversation": row.get("conversation"),
                    "subject_id_is_proxy": row.get("subject_id_is_proxy"),
                },
            )
        )

    if proxy_count > 0:
        warnings.append(
            f"SSBD uses video-level clip IDs as subject_id proxies for {proxy_count} behavior "
            "records (no cross-video participant identity is provided in SSBD)."
        )
    if records and all(not r.frames and r.video_path is None for r in records):
        warnings.append(
            "No local video or skeleton files found in SSBD directory; XML event intervals "
            "loaded as annotation metadata only (pose/gaze/audio modalities unavailable)."
        )

    return _finalize_load_report("SSBD", root_path, records, warnings)


def _resolve_childplay_base(root_path: Path) -> Path:
    """Resolve either root_path directly or nested ChildPlay-gaze/ folder."""
    nested = root_path / "ChildPlay-gaze"
    if nested.is_dir() and (nested / "annotations").is_dir():
        return nested
    return root_path


def _find_local_childplay_video(base_path: Path, clip_name: str) -> str | None:
    for ext in (".mp4", ".avi", ".mov", ".webm"):
        candidate = base_path / "clips" / f"{clip_name}{ext}"
        if candidate.exists():
            return str(candidate)
    return None


def _load_childplay_release_layout(
    base_path: Path,
    root_path: Path,
    *,
    cfg_app: AppConfig,
    cfg_train: TrainingConfig,
    child_only: bool,
    max_clips: int | None,
) -> DatasetLoadReport:
    """Load ChildPlay Gaze from clips.csv, splits.csv, videos.csv, and annotations/{train,val,test}."""
    clips_meta: dict[str, dict[str, str]] = {}
    for row in _read_manifest_rows(base_path, ("clips.csv",)):
        clip_name = str(row.get("clip", "")).strip()
        if clip_name:
            clips_meta[clip_name] = {k: str(v) for k, v in row.items() if v is not None}

    splits_meta: dict[str, dict[str, str]] = {}
    for row in _read_manifest_rows(base_path, ("splits.csv",)):
        clip_name = str(row.get("clip", "")).strip()
        if clip_name:
            splits_meta[clip_name] = {k: str(v) for k, v in row.items() if v is not None}

    videos_meta: dict[str, dict[str, str]] = {}
    for row in _read_manifest_rows(base_path, ("videos.csv",)):
        vid = str(row.get("video_id", "")).strip()
        if vid:
            videos_meta[vid] = {k: str(v) for k, v in row.items() if v is not None}

    ann_root = base_path / "annotations"
    csv_entries: list[tuple[str, Path]] = []
    for split_name in ("train", "val", "test"):
        split_dir = ann_root / split_name
        if split_dir.is_dir():
            for cf in sorted(split_dir.glob("*.csv")):
                csv_entries.append((split_name, cf))
    if not csv_entries:
        # Also allow CSVs directly under annotations/
        for cf in sorted(ann_root.glob("*.csv")):
            csv_entries.append(("unspecified", cf))

    if max_clips is not None:
        csv_entries = csv_entries[:max_clips]

    records: list[NormalizedSampleRecord] = []
    warnings: list[str] = []
    clips_without_child_rows = 0

    for split_folder, cf in csv_entries:
        clip_name = cf.stem
        c_meta = clips_meta.get(clip_name) or splits_meta.get(clip_name) or {}
        video_id = str(c_meta.get("video_id") or clip_name.split("_")[0]).strip()
        if cfg_train.datasets.require_subject_id and not video_id:
            warnings.append(f"Skipped ChildPlay clip '{clip_name}' missing video_id/subject_id.")
            continue

        fps = _safe_float(c_meta.get("fps")) or _safe_float(
            videos_meta.get(video_id, {}).get("fps")
        ) or cfg_app.video.target_sample_fps
        official_split = c_meta.get("split") or split_folder
        channel_id = c_meta.get("channel_id") or videos_meta.get(video_id, {}).get("channel_id")
        resolution = c_meta.get("resolution") or videos_meta.get(video_id, {}).get("resolution")

        gaze_annots: list[dict[str, float | str | None]] = []
        total_rows = 0
        inside_visible_cnt = 0
        outside_frame_cnt = 0
        gaze_shift_cnt = 0

        with cf.open("r", encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                is_child_val = _safe_float(row.get("is_child"))
                if child_only and (is_child_val is None or int(round(is_child_val)) != 1):
                    continue
                total_rows += 1
                frame_num = int(_safe_float(row.get("frame")) or 1)
                t_sec = max(0.0, (frame_num - 1) / fps)
                gaze_cls = str(row.get("gaze_class", "")).strip() or None
                if gaze_cls == "inside_visible":
                    inside_visible_cnt += 1
                elif gaze_cls == "outside_frame":
                    outside_frame_cnt += 1
                elif gaze_cls == "gaze_shift":
                    gaze_shift_cnt += 1

                gaze_annots.append(
                    {
                        "frame": float(frame_num),
                        "timestamp_sec": t_sec,
                        "person_id": _safe_float(row.get("person_id")),
                        "is_child": is_child_val,
                        "bbox_x": _safe_float(row.get("bbox_x")),
                        "bbox_y": _safe_float(row.get("bbox_y")),
                        "bbox_width": _safe_float(row.get("bbox_width")),
                        "bbox_height": _safe_float(row.get("bbox_height")),
                        "gaze_class": gaze_cls,
                        "gaze_x": _safe_float(row.get("gaze_x")),
                        "gaze_y": _safe_float(row.get("gaze_y")),
                    }
                )

        if total_rows == 0:
            clips_without_child_rows += 1

        local_video = _find_local_childplay_video(base_path, clip_name)
        records.append(
            NormalizedSampleRecord(
                sample_id=clip_name,
                dataset_source="ChildPlay_Gaze",
                subject_id=video_id,
                session_id=official_split,
                source_format="canonical",
                label=None,
                activity_label="free_play_gaze",
                video_path=local_video,
                frames=[],
                gaze_annotations=gaze_annots,
                metadata={
                    "official_split": official_split,
                    "channel_id": channel_id,
                    "resolution": resolution,
                    "fps": fps,
                    "annotated_rows": total_rows,
                    "inside_visible_ratio": (
                        inside_visible_cnt / float(total_rows) if total_rows > 0 else None
                    ),
                    "outside_frame_ratio": (
                        outside_frame_cnt / float(total_rows) if total_rows > 0 else None
                    ),
                    "gaze_shift_ratio": (
                        gaze_shift_cnt / float(total_rows) if total_rows > 0 else None
                    ),
                    "subject_id_is_proxy": 1,
                },
            )
        )

    if records:
        warnings.append(
            "ChildPlay Gaze uses source YouTube video_id as subject_id proxy and contains "
            "gaze-target labels only (no clinical ASD diagnostic labels)."
        )
    if clips_without_child_rows > 0:
        warnings.append(
            f"{clips_without_child_rows} ChildPlay clip(s) had 0 child-flagged (is_child=1) rows."
        )
    if records and all(not r.frames and r.video_path is None for r in records):
        warnings.append(
            "No local video clips or skeleton files found in ChildPlay Gaze directory; "
            "2D head bbox and gaze-target CSV annotations loaded as metadata only "
            "(pose/FaceMesh/audio modalities unavailable)."
        )

    return _finalize_load_report("ChildPlay_Gaze", root_path, records, warnings)


def load_childplay_gaze(
    root_dir: Path | str,
    app_config: AppConfig | None = None,
    training_config: TrainingConfig | None = None,
    *,
    child_only: bool = True,
    max_clips: int | None = None,
) -> DatasetLoadReport:
    """Load ChildPlay Gaze annotations (release folder layout or flat CSV/JSON manifest)."""
    cfg_app = app_config or load_app_config()
    cfg_train = training_config or load_training_config()
    root_path = Path(root_dir)
    if not root_path.exists():
        return _missing_dataset_report(
            "ChildPlay_Gaze",
            root_path,
            f"ChildPlay Gaze directory not found on disk: {root_path}",
        )
    file_count = _count_files_recursive(root_path)
    if file_count == 0:
        return _missing_dataset_report(
            "ChildPlay_Gaze",
            root_path,
            f"ChildPlay Gaze directory exists but is empty (0 files): {root_path}",
            availability_status="empty_directory",
            file_count=0,
        )

    base_path = _resolve_childplay_base(root_path)
    if (base_path / "annotations").is_dir():
        return _load_childplay_release_layout(
            base_path,
            root_path,
            cfg_app=cfg_app,
            cfg_train=cfg_train,
            child_only=child_only,
            max_clips=max_clips,
        )

    rows = _read_manifest_rows(root_path, ("annotations.csv", "manifest.csv", "annotations.json"))
    records: list[NormalizedSampleRecord] = []
    warnings: list[str] = []
    if not rows:
        warnings.append("No ChildPlay Gaze annotations CSV/JSON found; 0 records loaded.")
        return _finalize_load_report("ChildPlay_Gaze", root_path, records, warnings)

    # Group flat frame-level CSV rows by clip_id/sample_id if needed
    grouped: dict[str, list[dict[str, Any]]] = {}
    for idx, row in enumerate(rows):
        sid = str(row.get("sample_id") or row.get("clip_id") or f"cp-{idx}").strip()
        grouped.setdefault(sid, []).append(row)

    for sample_id, group_rows in grouped.items():
        first = group_rows[0]
        subject_id = str(first.get("subject_id", "")).strip()
        if cfg_train.datasets.require_subject_id and not subject_id:
            warnings.append(f"Skipped ChildPlay sample '{sample_id}' missing required subject_id.")
            continue

        raw_frames: list[dict[str, Any]] = []
        gaze_annots: list[dict[str, float | str | None]] = []

        # Support either nested JSON annotations list or flat per-frame CSV rows
        nested_frames = first.get("frames") if len(group_rows) == 1 and isinstance(first.get("frames"), list) else group_rows
        for f_idx, f_row in enumerate(nested_frames):
            t_sec = _safe_float(f_row.get("timestamp_sec"))
            if t_sec is None:
                t_sec = f_idx / cfg_app.video.target_sample_fps

            yaw = _safe_float(f_row.get("yaw_deg"))
            pitch = _safe_float(f_row.get("pitch_deg"))
            roll = _safe_float(f_row.get("roll_deg")) or 0.0
            euler = None
            if yaw is not None and pitch is not None:
                euler = {"yaw": yaw, "pitch": pitch, "roll": roll}
            elif all(f_row.get(k) is not None for k in ("gaze_x", "gaze_y", "gaze_z")):
                gx = _safe_float(f_row.get("gaze_x"))
                gy = _safe_float(f_row.get("gaze_y"))
                gz = _safe_float(f_row.get("gaze_z"))
                if gx is not None and gy is not None and gz is not None:
                    euler = _gaze_vector_to_euler([gx, gy, gz])

            raw_frames.append(
                {
                    "frame_index": int(f_row.get("frame_index", f_idx)),
                    "timestamp_sec": t_sec,
                    "head_pose_euler": euler,
                    "face_detected": euler is not None,
                }
            )
            gaze_annots.append(
                {
                    "timestamp_sec": t_sec,
                    "gaze_target": str(f_row["gaze_target"]) if f_row.get("gaze_target") is not None else None,
                    "looking_at_head": _safe_float(f_row.get("looking_at_head")),
                }
            )

        norm_frames = _normalize_frame_sequence(
            raw_frames, source_format="canonical", app_config=cfg_app
        )
        records.append(
            NormalizedSampleRecord(
                sample_id=sample_id,
                dataset_source="ChildPlay_Gaze",
                subject_id=subject_id,
                source_format="canonical",
                label=first.get("label") if first.get("label") not in (None, "") else None,
                video_path=str(root_path / str(first["video_path"])) if first.get("video_path") else None,
                frames=norm_frames,
                gaze_annotations=gaze_annots,
            )
        )

    return _finalize_load_report("ChildPlay_Gaze", root_path, records, warnings)


_DREAM_SKELETON_TO_KINECT_SLOT: dict[str, int] = {
    "head": 3,
    "sholder_left": 4,
    "shoulder_left": 4,
    "sholder_right": 8,
    "shoulder_right": 8,
    "elbow_left": 5,
    "elbow_right": 9,
    "wrist_left": 6,
    "wrist_right": 10,
}


def _select_dream_session_files(
    root_path: Path, max_sessions: int | None
) -> list[Path]:
    """Discover DREAM JSON session files, preferring dataset/User * layout cleanly."""
    dataset_subdir = root_path / "dataset"
    scan_root = dataset_subdir if dataset_subdir.is_dir() else root_path
    ignored_names = {"dream.1.2.json", "data_example.json"}

    candidates = [
        p
        for p in sorted(scan_root.glob("**/*.json"))
        if p.name.lower() not in ignored_names and "docs" not in p.parts
    ]
    if max_sessions is None or len(candidates) <= max_sessions:
        return candidates

    # Interleave round-robin across participant directories so bounded loads cover all subjects.
    by_parent: dict[Path, list[Path]] = {}
    for p in candidates:
        by_parent.setdefault(p.parent, []).append(p)
    queues = [by_parent[k] for k in sorted(by_parent)]
    selected: list[Path] = []
    idx = 0
    while len(selected) < max_sessions:
        added = False
        for q in queues:
            if idx < len(q):
                selected.append(q[idx])
                added = True
                if len(selected) >= max_sessions:
                    break
        if not added:
            break
        idx += 1
    return selected


def _safe_seq_float(seq: Any, idx: int) -> float | None:
    if not isinstance(seq, list) or idx >= len(seq):
        return None
    return _safe_float(seq[idx])


def _extract_dream_v12_frames(
    payload: dict[str, Any],
    *,
    target_fps: float,
    max_frames_per_session: int | None,
) -> tuple[list[dict[str, Any]], list[dict[str, float | str | None]], dict[str, Any]]:
    """Parse column-major DREAM v1.2 skeleton, eye_gaze, and head_gaze sequences."""
    skeleton = payload.get("skeleton")
    eye_gaze = payload.get("eye_gaze") if isinstance(payload.get("eye_gaze"), dict) else {}
    head_gaze = payload.get("head_gaze") if isinstance(payload.get("head_gaze"), dict) else {}

    n_total = 0
    if isinstance(skeleton, dict):
        for jdata in skeleton.values():
            if isinstance(jdata, dict) and isinstance(jdata.get("x"), list):
                n_total = max(n_total, len(jdata["x"]))
    for gaze_dict in (eye_gaze, head_gaze):
        if isinstance(gaze_dict.get("rx"), list):
            n_total = max(n_total, len(gaze_dict["rx"]))

    native_fps = _safe_float(payload.get("frame_rate"))
    if native_fps is None or native_fps <= 0.0:
        native_fps = 25.0

    task = payload.get("task") if isinstance(payload.get("task"), dict) else {}
    raw_start = task.get("start")
    raw_end = task.get("end")
    start_idx = int(raw_start) if isinstance(raw_start, int) and 0 <= raw_start < n_total else 0
    end_idx = int(raw_end) if isinstance(raw_end, int) and start_idx < raw_end <= n_total else n_total

    span = max(0, end_idx - start_idx)
    stride = max(1, int(round(native_fps / target_fps))) if target_fps > 0 and native_fps > target_fps else 1
    if max_frames_per_session is not None and max_frames_per_session > 0 and span > 0:
        min_stride = math.ceil(span / max_frames_per_session)
        stride = max(stride, min_stride)

    raw_frames: list[dict[str, Any]] = []
    gaze_annots: list[dict[str, float | str | None]] = []

    for k in range(start_idx, end_idx, stride):
        t_sec = k / native_fps
        pose_pts = [LandmarkPoint(x=0.0, y=0.0, z=0.0, visibility=0.0) for _ in range(25)]
        if isinstance(skeleton, dict):
            for jname, slot in _DREAM_SKELETON_TO_KINECT_SLOT.items():
                jdata = skeleton.get(jname)
                if not isinstance(jdata, dict):
                    continue
                x = _safe_seq_float(jdata.get("x"), k)
                y = _safe_seq_float(jdata.get("y"), k)
                if x is None or y is None:
                    continue
                z = _safe_seq_float(jdata.get("z"), k) or 0.0
                conf = _safe_seq_float(jdata.get("confidence"), k)
                vis = conf if conf is not None else 1.0
                pose_pts[slot] = LandmarkPoint(x=x, y=y, z=z, visibility=vis)

        gaze_vec: list[float] | None = None
        gaze_src: str | None = None
        for src_name, gdict in (("eye_gaze", eye_gaze), ("head_gaze", head_gaze)):
            rx = _safe_seq_float(gdict.get("rx"), k)
            ry = _safe_seq_float(gdict.get("ry"), k)
            rz = _safe_seq_float(gdict.get("rz"), k)
            if rx is not None and ry is not None and rz is not None:
                gaze_vec = [rx, ry, rz]
                gaze_src = src_name
                break

        euler = _gaze_vector_to_euler(gaze_vec) if gaze_vec is not None else None
        raw_frames.append(
            {
                "frame_index": k,
                "timestamp_sec": t_sec,
                "pose_points": pose_pts,
                "head_pose_euler": euler,
                "face_detected": euler is not None,
            }
        )
        if gaze_vec is not None:
            gaze_annots.append(
                {
                    "timestamp_sec": t_sec,
                    "gaze_x": gaze_vec[0],
                    "gaze_y": gaze_vec[1],
                    "gaze_z": gaze_vec[2],
                    "gaze_source": gaze_src,
                }
            )

    meta = {
        "native_frame_rate": native_fps,
        "total_session_frames": n_total,
        "task_start_frame": start_idx,
        "task_end_frame": end_idx,
        "sampled_frame_count": len(raw_frames),
        "sample_stride": stride,
        "effective_sample_fps": native_fps / stride,
    }
    return raw_frames, gaze_annots, meta


def load_dream(
    root_dir: Path | str,
    app_config: AppConfig | None = None,
    training_config: TrainingConfig | None = None,
    *,
    max_sessions: int | None = None,
    max_frames_per_session: int | None = 450,
    sample_fps: float | None = None,
    normalization_strategy: NormalizationStrategy = "auto",
) -> DatasetLoadReport:
    """Load DREAM Kinect v2 skeleton joints, head pose, gaze vectors, and ADOS metadata."""
    cfg_app = app_config or load_app_config()
    cfg_train = training_config or load_training_config()
    root_path = Path(root_dir)
    if not root_path.exists():
        return _missing_dataset_report(
            "DREAM", root_path, f"DREAM directory not found on disk: {root_path}"
        )
    file_count = _count_files_recursive(root_path)
    if file_count == 0:
        return _missing_dataset_report(
            "DREAM",
            root_path,
            f"DREAM directory exists but is empty (0 files): {root_path}",
            availability_status="empty_directory",
            file_count=0,
        )

    session_files = _select_dream_session_files(root_path, max_sessions=max_sessions)
    records: list[NormalizedSampleRecord] = []
    warnings: list[str] = []
    if not session_files:
        warnings.append("No DREAM JSON session files found; 0 records loaded.")
        return _finalize_load_report("DREAM", root_path, records, warnings)

    target_fps = (
        sample_fps
        if (sample_fps is not None and sample_fps > 0)
        else cfg_app.video.target_sample_fps
    )
    loaded_v12_sessions = 0

    for idx, sf in enumerate(session_files):
        payload = json.loads(sf.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or (
            isinstance(payload.get("properties"), dict) and "participant" not in payload
        ):
            continue

        participant = payload.get("participant") if isinstance(payload.get("participant"), dict) else {}
        subject_id = str(payload.get("subject_id") or "").strip()
        if not subject_id and participant.get("id") is not None:
            subject_id = f"User_{participant['id']}"

        if cfg_train.datasets.require_subject_id and not subject_id:
            warnings.append(f"Skipped DREAM file '{sf.name}' missing required subject_id.")
            continue

        sample_id = str(payload.get("sample_id") or payload.get("session_id") or sf.stem or f"dream-{idx}")
        session_id = str(payload.get("session_id") or sf.stem).strip() or None
        raw_frames: list[dict[str, Any]] = []
        gaze_annots: list[dict[str, float | str | None]] = []
        session_meta: dict[str, Any] = {
            "raw_video_available": False,
            "audio_cues_available": False,
        }

        if isinstance(payload.get("frames"), list):
            for f_idx, fr in enumerate(payload.get("frames", [])):
                t_sec = _safe_float(fr.get("timestamp_sec"))
                if t_sec is None:
                    t_sec = f_idx / cfg_app.video.target_sample_fps

                joints_raw = fr.get("kinect_joints") or fr.get("joints") or fr.get("skeleton")
                if isinstance(joints_raw, dict):
                    pose_pts = _parse_named_kinect_joints(joints_raw)
                else:
                    pose_pts = _parse_flat_or_nested_points(joints_raw, default_stride=3)

                euler = None
                if isinstance(fr.get("head_pose"), dict):
                    hp = fr["head_pose"]
                    y = _safe_float(hp.get("yaw"))
                    p = _safe_float(hp.get("pitch"))
                    r = _safe_float(hp.get("roll")) or 0.0
                    if y is not None and p is not None:
                        euler = {"yaw": y, "pitch": p, "roll": r}
                elif isinstance(fr.get("gaze_vector"), (list, tuple)):
                    euler = _gaze_vector_to_euler(fr["gaze_vector"])

                raw_frames.append(
                    {
                        "frame_index": int(fr.get("frame_index", f_idx)),
                        "timestamp_sec": t_sec,
                        "pose_points": pose_pts,
                        "head_pose_euler": euler,
                        "face_detected": euler is not None,
                    }
                )
                if isinstance(fr.get("gaze_vector"), (list, tuple)) and len(fr["gaze_vector"]) >= 3:
                    gaze_annots.append(
                        {
                            "timestamp_sec": t_sec,
                            "gaze_x": float(fr["gaze_vector"][0]),
                            "gaze_y": float(fr["gaze_vector"][1]),
                            "gaze_z": float(fr["gaze_vector"][2]),
                        }
                    )
            activity_label = str(payload["activity_label"]) if payload.get("activity_label") else None
        elif isinstance(payload.get("skeleton"), dict):
            loaded_v12_sessions += 1
            raw_frames, gaze_annots, v12_meta = _extract_dream_v12_frames(
                payload,
                target_fps=target_fps,
                max_frames_per_session=max_frames_per_session,
            )
            task = payload.get("task") if isinstance(payload.get("task"), dict) else {}
            ability = str(task.get("ability") or "").strip()
            condition = str(payload.get("condition") or "").strip()
            stem_parts = sf.stem.split("_")
            if len(stem_parts) >= 5 and stem_parts[1].isdigit():
                session_stage = "_".join(stem_parts[2:-2]).strip() or None
            elif len(stem_parts) >= 4:
                session_stage = stem_parts[1].strip() or None
            else:
                session_stage = None
            activity_label = (
                str(payload["activity_label"])
                if payload.get("activity_label")
                else ("_".join(part for part in (ability, condition) if part) or None)
            )
            session_meta.update(
                {
                    **v12_meta,
                    "task_ability": ability or None,
                    "condition": condition or None,
                    "session_stage": session_stage,
                    "participant_age_months": participant.get("ageInMonths"),
                    "participant_gender": participant.get("gender"),
                    "hips_available": False,
                }
            )
        else:
            warnings.append(f"Skipped DREAM file '{sf.name}' without frames or skeleton dict.")
            continue

        norm_frames = _normalize_frame_sequence(
            raw_frames,
            source_format="kinect_v2",
            app_config=cfg_app,
            normalization_strategy=normalization_strategy,
        )
        session_meta["normalization_method"] = _summarize_normalization_method(norm_frames)
        records.append(
            NormalizedSampleRecord(
                sample_id=sample_id,
                dataset_source="DREAM",
                subject_id=subject_id,
                session_id=session_id,
                source_format="kinect_v2",
                label=payload.get("label"),
                activity_label=activity_label,
                ados_scores=_extract_ados_dict(payload),
                frames=norm_frames,
                gaze_annotations=gaze_annots,
                metadata=session_meta,
            )
        )

    if loaded_v12_sessions > 0:
        warnings.append(
            "DREAM v1.2 skeletons omit left_hip/right_hip (7/9 canonical upper-body joints max; shoulder-width normalization fallback used)."
        )
        warnings.append(
            "DREAM v1.2 provides Kinect skeleton and eye/head gaze JSONs only (no raw RGB video or audio cues locally)."
        )
        warnings.append(
            "Cohort limit: DREAM represents an ASD robot-assisted therapy / ADOS cohort without a general-population TD screening control group."
        )

    return _finalize_load_report("DREAM", root_path, records, warnings)


def load_mmdb_rtn(
    root_dir: Path | str,
    app_config: AppConfig | None = None,
    training_config: TrainingConfig | None = None,
) -> DatasetLoadReport:
    """Conditional loader for MMDB/RTN sessions and audio name-call onset cues."""
    cfg_app = app_config or load_app_config()
    cfg_train = training_config or load_training_config()
    root_path = Path(root_dir)
    if not root_path.exists():
        return _missing_dataset_report(
            "MMDB_RTN",
            root_path,
            f"MMDB/RTN directory not present on disk (requires external authorisation): {root_path}",
            availability_status="requires_external_authorisation",
        )
    file_count = _count_files_recursive(root_path)
    if file_count == 0:
        return _missing_dataset_report(
            "MMDB_RTN",
            root_path,
            f"MMDB/RTN directory exists but is empty (0 files; requires external authorisation): {root_path}",
            availability_status="empty_directory",
            file_count=0,
        )

    rows = _read_manifest_rows(root_path, ("manifest.csv", "cues.json", "annotations.json"))
    records: list[NormalizedSampleRecord] = []
    warnings: list[str] = []
    if not rows:
        warnings.append("No MMDB/RTN manifest or cue JSON found; 0 records loaded.")
        return _finalize_load_report("MMDB_RTN", root_path, records, warnings)

    for idx, row in enumerate(rows):
        subject_id = str(row.get("subject_id", "")).strip()
        if cfg_train.datasets.require_subject_id and not subject_id:
            warnings.append(f"Skipped MMDB_RTN row {idx} missing required subject_id.")
            continue

        sample_id = str(row.get("sample_id") or row.get("session_id") or f"mmdb-{idx}").strip()
        raw_cues = row.get("audio_cues") or row.get("name_call_onsets_sec") or []
        if isinstance(raw_cues, str):
            raw_cues = [float(x.strip()) for x in raw_cues.split(";") if x.strip()]

        cues: list[AudioCueEvent] = []
        for c in raw_cues:
            if isinstance(c, dict):
                onset = _safe_float(c.get("onset_sec"))
                if onset is not None and onset >= 0.0:
                    cues.append(
                        AudioCueEvent(
                            onset_sec=onset,
                            cue_label=str(c.get("cue_label", "name_call")),
                            source="mmdb_rtn",
                        )
                    )
            else:
                onset = _safe_float(c)
                if onset is not None and onset >= 0.0:
                    cues.append(AudioCueEvent(onset_sec=onset, cue_label="name_call", source="mmdb_rtn"))

        if not cues:
            warnings.append(f"MMDB_RTN sample '{sample_id}' has no audio-onset cues; RTN remains conditional.")

        raw_frames_input = row.get("frames") if isinstance(row.get("frames"), list) else []
        parsed_frames: list[dict[str, Any]] = []
        for f_idx, fr in enumerate(raw_frames_input):
            yaw = _safe_float(fr.get("yaw_deg"))
            pitch = _safe_float(fr.get("pitch_deg", 0.0)) or 0.0
            euler = {"yaw": yaw, "pitch": pitch, "roll": 0.0} if yaw is not None else None
            pose_pts = _parse_flat_or_nested_points(fr.get("pose_points"))
            parsed_frames.append(
                {
                    "frame_index": int(fr.get("frame_index", f_idx)),
                    "timestamp_sec": _safe_float(fr.get("timestamp_sec")) or (f_idx / cfg_app.video.target_sample_fps),
                    "pose_points": pose_pts,
                    "head_pose_euler": euler,
                    "face_detected": euler is not None,
                }
            )

        norm_frames = _normalize_frame_sequence(
            parsed_frames, source_format="canonical", app_config=cfg_app
        )
        records.append(
            NormalizedSampleRecord(
                sample_id=sample_id,
                dataset_source="MMDB_RTN",
                subject_id=subject_id,
                session_id=str(row["session_id"]).strip() if row.get("session_id") else None,
                source_format="canonical",
                label=row.get("label") if row.get("label") not in (None, "") else None,
                video_path=str(root_path / str(row["video_path"])) if row.get("video_path") else None,
                frames=norm_frames,
                audio_cues=cues,
            )
        )

    return _finalize_load_report("MMDB_RTN", root_path, records, warnings)


_DATASET_LOADERS: dict[
    DatasetSourceName,
    Callable[[Path | str, AppConfig | None, TrainingConfig | None], DatasetLoadReport],
] = {
    "MMASD": load_mmasd,
    "SSBD": load_ssbd,
    "ChildPlay_Gaze": load_childplay_gaze,
    "DREAM": load_dream,
    "MMDB_RTN": load_mmdb_rtn,
}


def inspect_dataset_directory(
    source: DatasetSourceName,
    root_dir: Path | str,
) -> dict[str, Any]:
    """Fast recursive local-disk inspection distinguishing files, clips, sessions, and participants."""
    root_path = Path(root_dir)
    limits = get_dataset_limits(source)
    if not root_path.exists() or not root_path.is_dir():
        return {
            "available_on_disk": False,
            "availability_status": (
                "requires_external_authorisation" if source == "MMDB_RTN" else "not_available_locally"
            ),
            "integration_status": "not_present_locally",
            "local_file_count": 0,
            "local_record_count": 0,
            "local_session_count": None,
            "local_clip_count": None,
            "local_participant_count": None,
            "has_diagnostic_labels": False,
            "requires_external_authorisation": limits.requires_dua,
            "count_notes": "Directory not present locally.",
        }

    file_count = _count_files_recursive(root_path)
    if file_count == 0:
        return {
            "available_on_disk": False,
            "availability_status": "empty_directory",
            "integration_status": "not_present_locally",
            "local_file_count": 0,
            "local_record_count": 0,
            "local_session_count": 0,
            "local_clip_count": 0,
            "local_participant_count": 0,
            "has_diagnostic_labels": False,
            "requires_external_authorisation": limits.requires_dua,
            "count_notes": (
                "Directory exists on disk but contains 0 files (empty directory; requires external authorisation)."
                if source == "MMDB_RTN"
                else "Directory exists on disk but contains 0 files (empty directory)."
            ),
        }

    # Check source-specific structure without loading full frame arrays into RAM.
    if source == "MMASD":
        has_manifest = any(
            (root_path / name).exists()
            for name in ("manifest.csv", "metadata.csv", "labels.csv", "manifest.json")
        )
        op_root = root_path / "2d_openpose" / "output"
        if not op_root.is_dir():
            op_root = root_path / "2d_openpose"
        rm_root = root_path / "romp_2d"
        clip_dirs: list[Path] = []
        subj_ids: set[str] = set()
        act_names: set[str] = set()
        if op_root.is_dir():
            for act_entry in os.scandir(op_root):
                if not act_entry.is_dir(follow_symlinks=False):
                    continue
                act_names.add(act_entry.name)
                for clip_entry in os.scandir(act_entry.path):
                    if clip_entry.is_dir(follow_symlinks=False):
                        clip_dirs.append(Path(clip_entry.path))
                        parts = clip_entry.name.split("_")
                        if len(parts) >= 2 and parts[1].strip():
                            subj_ids.add(parts[1].strip())
        if not clip_dirs and rm_root.is_dir():
            for act_entry in os.scandir(rm_root):
                if not act_entry.is_dir(follow_symlinks=False):
                    continue
                act_names.add(act_entry.name)
                for clip_entry in os.scandir(act_entry.path):
                    if clip_entry.is_dir(follow_symlinks=False):
                        clip_dirs.append(Path(clip_entry.path))
                        parts = clip_entry.name.split("_")
                        if len(parts) >= 2 and parts[1].strip():
                            subj_ids.add(parts[1].strip())

        if has_manifest:
            report = load_mmasd(root_path)
            return {
                "available_on_disk": report.available_on_disk,
                "availability_status": report.availability_status,
                "integration_status": "integrated" if report.available_on_disk else "not_present_locally",
                "local_file_count": file_count,
                "local_record_count": report.num_records,
                "local_session_count": report.session_count,
                "local_clip_count": report.clip_count,
                "local_participant_count": report.num_subjects,
                "has_diagnostic_labels": report.has_diagnostic_labels,
                "requires_external_authorisation": limits.requires_dua,
                "count_notes": f"Parsed from manifest ({file_count} files recursively).",
            }

        if not clip_dirs:
            return {
                "available_on_disk": False,
                "availability_status": "missing_annotations",
                "integration_status": "not_present_locally",
                "local_file_count": file_count,
                "local_record_count": 0,
                "local_session_count": None,
                "local_clip_count": 0,
                "local_participant_count": None,
                "has_diagnostic_labels": False,
                "requires_external_authorisation": limits.requires_dua,
                "count_notes": f"{file_count} files found, but no manifest or OpenPose/ROMP clip folders detected.",
            }
        return {
            "available_on_disk": True,
            "availability_status": "missing_annotations",
            "integration_status": "integrated",
            "local_file_count": file_count,
            "local_record_count": len(clip_dirs),
            "local_session_count": None,
            "local_clip_count": len(clip_dirs),
            "local_participant_count": len(subj_ids) if subj_ids else None,
            "has_diagnostic_labels": False,
            "requires_external_authorisation": limits.requires_dua,
            "count_notes": (
                f"{file_count} files recursively; {len(clip_dirs)} clips across {len(act_names)} activities "
                f"and {len(subj_ids)} parsed participant IDs; no ADOS/diagnostic label manifest present."
            ),
        }

    if source == "DREAM":
        scan_root = root_path / "dataset" if (root_path / "dataset").is_dir() else root_path
        ignored = {"dream.1.2.json", "data_example.json"}
        session_count = 0
        user_dirs: set[str] = set()
        stack = [str(scan_root)]
        while stack:
            cur = stack.pop()
            try:
                with os.scandir(cur) as it:
                    for entry in it:
                        if entry.is_dir(follow_symlinks=False):
                            if entry.name != "docs":
                                stack.append(entry.path)
                        elif (
                            entry.is_file(follow_symlinks=False)
                            and entry.name.lower().endswith(".json")
                            and entry.name.lower() not in ignored
                        ):
                            session_count += 1
                            parent_name = Path(cur).name
                            if parent_name and parent_name != "dataset":
                                user_dirs.add(parent_name)
            except OSError:
                continue
        if session_count == 0:
            return {
                "available_on_disk": False,
                "availability_status": "missing_annotations",
                "integration_status": "not_present_locally",
                "local_file_count": file_count,
                "local_record_count": 0,
                "local_session_count": 0,
                "local_clip_count": 0,
                "local_participant_count": None,
                "has_diagnostic_labels": False,
                "requires_external_authorisation": limits.requires_dua,
                "count_notes": f"{file_count} files found, but 0 DREAM session JSON files detected.",
            }
        return {
            "available_on_disk": True,
            "availability_status": "missing_annotations",
            "integration_status": "integrated",
            "local_file_count": file_count,
            "local_record_count": session_count,
            "local_session_count": session_count,
            "local_clip_count": session_count,
            "local_participant_count": len(user_dirs) if user_dirs else None,
            "has_diagnostic_labels": False,
            "requires_external_authorisation": limits.requires_dua,
            "count_notes": (
                f"{file_count} files recursively; {session_count} session JSON files across "
                f"{len(user_dirs)} participant folders; ADOS pre-test metadata only (no binary ASD/TD labels or raw videos)."
            ),
        }

    if source == "SSBD":
        report = load_ssbd(root_path)
        return {
            "available_on_disk": report.available_on_disk,
            "availability_status": report.availability_status,
            "integration_status": (
                "partial_metadata_only"
                if report.availability_status == "metadata_only"
                else ("integrated" if report.available_on_disk else "not_present_locally")
            ),
            "local_file_count": file_count,
            "local_record_count": report.num_records,
            "local_session_count": report.session_count,
            "local_clip_count": report.clip_count,
            "local_participant_count": None,  # video_id proxies are not verified participant IDs
            "has_diagnostic_labels": report.has_diagnostic_labels,
            "requires_external_authorisation": limits.requires_dua,
            "count_notes": (
                f"{file_count} files recursively; {report.num_records} behavior-interval records across "
                f"{report.num_subjects} video-ID proxies (no verified participant IDs, videos, or ASD diagnosis)."
            ),
        }

    if source == "ChildPlay_Gaze":
        base_path = _resolve_childplay_base(root_path)
        ann_root = base_path / "annotations"
        clip_csv_count = 0
        if ann_root.is_dir():
            for split_name in ("train", "val", "test"):
                split_dir = ann_root / split_name
                if split_dir.is_dir():
                    clip_csv_count += sum(
                        1 for e in os.scandir(split_dir) if e.is_file() and e.name.lower().endswith(".csv")
                    )
            if clip_csv_count == 0:
                clip_csv_count = sum(
                    1 for e in os.scandir(ann_root) if e.is_file() and e.name.lower().endswith(".csv")
                )
        video_files = 0
        clips_dir = base_path / "clips"
        if clips_dir.is_dir():
            video_files = sum(
                1
                for e in os.scandir(clips_dir)
                if e.is_file() and os.path.splitext(e.name)[1].lower() in (".mp4", ".avi", ".mov", ".webm")
            )
        if clip_csv_count == 0:
            report = load_childplay_gaze(root_path)
            return {
                "available_on_disk": report.available_on_disk,
                "availability_status": report.availability_status,
                "integration_status": (
                    "partial_metadata_only"
                    if report.availability_status == "metadata_only"
                    else ("integrated" if report.available_on_disk else "not_present_locally")
                ),
                "local_file_count": file_count,
                "local_record_count": report.num_records,
                "local_session_count": report.session_count,
                "local_clip_count": report.clip_count,
                "local_participant_count": None,
                "has_diagnostic_labels": report.has_diagnostic_labels,
                "requires_external_authorisation": limits.requires_dua,
                "count_notes": f"{file_count} files recursively; {report.num_records} parsed records.",
            }
        status: DatasetAvailabilityStatus = "missing_annotations" if video_files > 0 else "metadata_only"
        return {
            "available_on_disk": True,
            "availability_status": status,
            "integration_status": "partial_metadata_only" if video_files == 0 else "integrated",
            "local_file_count": file_count,
            "local_record_count": clip_csv_count,
            "local_session_count": None,
            "local_clip_count": clip_csv_count,
            "local_participant_count": None,  # YouTube video_id proxies are not verified participant IDs
            "has_diagnostic_labels": False,
            "requires_external_authorisation": limits.requires_dua,
            "count_notes": (
                f"{file_count} files recursively; {clip_csv_count} clip annotation CSVs and "
                f"{video_files} local video files (no verified participant IDs or ASD diagnosis)."
            ),
        }

    # MMDB_RTN or fallback
    report = load_dataset_source(source, root_path)
    return {
        "available_on_disk": report.available_on_disk,
        "availability_status": report.availability_status,
        "integration_status": (
            "partial_metadata_only"
            if report.availability_status == "metadata_only"
            else ("integrated" if report.available_on_disk else "not_present_locally")
        ),
        "local_file_count": file_count,
        "local_record_count": report.num_records,
        "local_session_count": report.session_count,
        "local_clip_count": report.clip_count,
        "local_participant_count": report.num_subjects if report.num_records > 0 else None,
        "has_diagnostic_labels": report.has_diagnostic_labels,
        "requires_external_authorisation": limits.requires_dua,
        "count_notes": (
            f"{file_count} files recursively; {report.num_records} parseable records."
            if report.num_records > 0
            else f"{file_count} files found, but 0 parseable manifest/cue records detected."
        ),
    }


def load_dataset_source(
    source: DatasetSourceName,
    root_dir: Path | str,
    app_config: AppConfig | None = None,
    training_config: TrainingConfig | None = None,
) -> DatasetLoadReport:
    """Dispatch loading and normalization for a permitted dataset source."""
    loader = _DATASET_LOADERS[source]
    return loader(root_dir, app_config, training_config)
