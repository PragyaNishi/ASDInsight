"""Isolated fail-closed adapter contract for Enhanced-MMASD / MMASD+ skeleton CSVs (Task 20).

STATUS & GOVERNANCE BOUNDARIES:
- NO Enhanced-MMASD data has been downloaded or bundled in this repository.
- Official repo `pavanravva/Enhanced-MMASD` has NO root `LICENSE` file (`license: null`), and its
  training scripts use `input_size = 75` (NOT verified standard MediaPipe Pose 33: 99 or 132 cols).
- Therefore, this module is a FAIL-CLOSED ingestion contract ready for future authorized samples:
    1. Refuses ingestion unless `license_authorized=True` is explicitly passed after verification.
    2. Refuses to treat `unknown_75d_csv` or unverified coordinate spaces as MediaPipe Pose 33
       image coordinates or ROMP2D-compatible skeletons.
    3. Strictly DROPS `ASD_Label` (non-diagnostic 11-class motor activity recognition ONLY).
    4. Never silently defaults unknown action labels to class 0.
    5. Uses basename-only error details (never leaks absolute local filesystem paths).
"""

from __future__ import annotations

import csv
import hashlib
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from asdinsight.data.adapters import _parse_mmasd_clip_metadata
from asdinsight.features.pose_activity_v2_experiment import MMASD_11_CLASSES

ENHANCED_MMASD_ADAPTER_SCHEMA = "enhanced_mmasd_csv_contract_v1"

CoordinateSpace = Literal[
    "unknown_75d_csv",
    "image_normalized_xy",
    "pixel_xy",
    "mediapipe_world_xyz",
]
LabelScheme = Literal[
    "proposed_model_py",
    "lstm_py_alpha",
    "explicit_prefix",
]

# Official MMASD_11_CLASSES canonical order mapped from Enhanced-MMASD prefixes
ENHANCED_MMASD_PREFIX_MAP: dict[str, str] = {
    "as": "arm_swing_as",
    "arm": "arm_swing_as",
    "bs": "body_swing_bs",
    "ce": "chest_expansion_ce",
    "dr": "drumming_dr",
    "fg": "frog_pose_fg",
    "mfs": "maracas_forward_shaking_mfs",
    "ms": "maracas_shaking_ms",
    "sac": "sing_and_clap_sac",
    "sq": "squat_sq",
    "tr": "tree_pose_tr",
    "tw": "twist_pose_tw",
}

# Verified directly from `Code/proposed_model.py` (`action_to_label` dict)
ENHANCED_MMASD_PROPOSED_INT_MAP: dict[int, str] = {
    0: "arm_swing_as",
    1: "body_swing_bs",
    2: "chest_expansion_ce",
    3: "drumming_dr",
    4: "frog_pose_fg",
    5: "maracas_forward_shaking_mfs",
    6: "maracas_shaking_ms",
    7: "squat_sq",
    8: "twist_pose_tw",
    9: "sing_and_clap_sac",
    10: "tree_pose_tr",
}

# Verified directly from `Code/lstm.py` (`classification_report(..., target_names=...)`)
ENHANCED_MMASD_LSTM_INT_MAP: dict[int, str] = {
    0: "arm_swing_as",
    1: "body_swing_bs",
    2: "drumming_dr",
    3: "frog_pose_fg",
    4: "maracas_forward_shaking_mfs",
    5: "maracas_shaking_ms",
    6: "sing_and_clap_sac",
    7: "squat_sq",
    8: "tree_pose_tr",
    9: "twist_pose_tw",
    10: "chest_expansion_ce",
}

LABEL_TO_CANONICAL_INDEX: dict[str, int] = {name: i for i, name in enumerate(MMASD_11_CLASSES)}
_FORBIDDEN_DIAGNOSTIC_COLS = frozenset({"asd_label", "asd", "diagnosis", "ados_score"})
_CLIP_STEM_RE = re.compile(
    r"^(?:processed_)?(?P<prefix>[A-Za-z]+)_(?P<subj>\d+)_(?P<sess>D\d+)_(?P<seq>\d+)",
    re.IGNORECASE,
)


class EnhancedMMASDGovernanceError(PermissionError):
    """Raised when license authorization or schema verification prerequisites are not met."""


@dataclass(frozen=True)
class EnhancedMMASDClipRecord:
    """Parsed skeleton CSV sequence with `ASD_Label` strictly stripped."""

    clip_id: str
    canonical_match_key: str | None
    subject_id: str | None
    session_id: str | None
    activity_label: str
    label_index: int
    coordinate_space: CoordinateSpace
    feature_columns: tuple[str, ...]
    values: np.ndarray            # (T, D) float32; NaN where missing/non-finite
    valid_mask: np.ndarray        # (T, D) float32; 1.0 finite, 0.0 missing
    file_sha256: str
    dropped_columns: tuple[str, ...]
    raw_num_frames: int
    missing_value_ratio: float


@dataclass(frozen=True)
class EnhancedMMASDRejectedClip:
    """Safe basename-only rejection entry (no absolute filesystem paths)."""

    clip_id: str
    reason: str
    detail: str


def normalize_clip_match_key(name: str) -> str | None:
    """Extract normalized `(prefix, subject, session, seq)` key for 1:1 ROMP2D matching."""
    stem = Path(name).stem
    m = _CLIP_STEM_RE.match(stem)
    if not m:
        return None
    raw_prefix = m.group("prefix").lower()
    canonical_act = ENHANCED_MMASD_PREFIX_MAP.get(raw_prefix)
    if canonical_act is None:
        return None
    code = canonical_act.split("_")[-1]
    return f"{code}_{m.group('subj')}_{m.group('sess').upper()}_{int(m.group('seq')):03d}"


def _resolve_activity_label(
    raw_action_value: str | None,
    clip_stem: str,
    label_scheme: LabelScheme,
) -> tuple[str | None, str | None]:
    if label_scheme == "explicit_prefix":
        m = _CLIP_STEM_RE.match(clip_stem)
        if not m:
            return None, f"Could not parse action prefix from clip stem '{clip_stem}'."
        act = ENHANCED_MMASD_PREFIX_MAP.get(m.group("prefix").lower())
        if act is None:
            return None, f"Unknown activity prefix '{m.group('prefix')}' in '{clip_stem}'."
        return act, None

    if raw_action_value is None or str(raw_action_value).strip() == "":
        return None, "Missing Action_Label value."
    try:
        code = int(float(str(raw_action_value).strip()))
    except ValueError:
        return None, f"Non-integer Action_Label value '{raw_action_value}'."

    table = (
        ENHANCED_MMASD_PROPOSED_INT_MAP
        if label_scheme == "proposed_model_py"
        else ENHANCED_MMASD_LSTM_INT_MAP
    )
    act = table.get(code)
    if act is None:
        return None, f"Action_Label {code} outside valid 0..10 range for scheme '{label_scheme}'."
    return act, None


def load_enhanced_mmasd_csv(
    csv_path: Path | str,
    *,
    label_scheme: LabelScheme = "proposed_model_py",
    coordinate_space: CoordinateSpace = "unknown_75d_csv",
    license_authorized: bool = False,
    schema_verified: bool = False,
    expected_feature_dim: int | None = None,
    min_frames: int = 10,
    seen_sha256: set[str] | None = None,
) -> tuple[EnhancedMMASDClipRecord | None, EnhancedMMASDRejectedClip | None]:
    """Validate and parse one Enhanced-MMASD skeleton CSV file under strict fail-closed guards.

    Refuses to run unless `license_authorized=True` AND refuses unverified `unknown_75d_csv`
    when `schema_verified=False` so unverified coordinates can never enter MediaPipe training.
    """
    if not license_authorized:
        raise EnhancedMMASDGovernanceError(
            "Refusing to ingest Enhanced-MMASD data: license_authorized=False. "
            "Confirm dataset-level data-use permission with repository authors/supervisor first."
        )
    if coordinate_space == "unknown_75d_csv" and not schema_verified:
        raise EnhancedMMASDGovernanceError(
            "Refusing to ingest unverified 'unknown_75d_csv' coordinates: inspect an authorized "
            "sample CSV header to verify landmark ordering, units (image vs world), and visibility "
            "flags before setting schema_verified=True and an explicit coordinate_space."
        )

    path = Path(csv_path)
    safe_name = path.name or "clip.csv"
    if not path.exists():
        return None, EnhancedMMASDRejectedClip(safe_name, "missing_file", f"File not found: {safe_name}")

    raw_bytes = path.read_bytes()
    file_sha = hashlib.sha256(raw_bytes).hexdigest()
    if seen_sha256 is not None:
        if file_sha in seen_sha256:
            return None, EnhancedMMASDRejectedClip(
                safe_name, "duplicate_sha256", f"Duplicate CSV content checksum for {safe_name}."
            )
        seen_sha256.add(file_sha)

    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return None, EnhancedMMASDRejectedClip(safe_name, "decode_error", f"Non-UTF8 file: {safe_name}")

    rows = list(csv.DictReader(text.splitlines()))
    if not rows or not rows[0]:
        return None, EnhancedMMASDRejectedClip(safe_name, "empty_csv", f"No data rows in {safe_name}.")

    fieldnames = [f for f in rows[0].keys() if f is not None]
    dropped: list[str] = []
    feat_cols: list[str] = []
    action_col: str | None = None
    for col in fieldnames:
        low = col.strip().lower()
        if low in {"unnamed: 0", ""}:
            dropped.append(col)
        elif low in _FORBIDDEN_DIAGNOSTIC_COLS:
            # Strictly drop diagnostic/clinical labels (non-diagnostic activity recognition only)
            dropped.append(col)
        elif low == "action_label":
            action_col = col
            dropped.append(col)
        else:
            feat_cols.append(col)

    if not feat_cols:
        return None, EnhancedMMASDRejectedClip(safe_name, "no_feature_columns", f"No feature columns in {safe_name}.")
    if expected_feature_dim is not None and len(feat_cols) != expected_feature_dim:
        return None, EnhancedMMASDRejectedClip(
            safe_name,
            "feature_dim_mismatch",
            f"Expected {expected_feature_dim} feature cols, got {len(feat_cols)} in {safe_name}.",
        )

    raw_action = rows[0].get(action_col) if action_col is not None else None
    act_label, act_err = _resolve_activity_label(raw_action, path.stem, label_scheme)
    if act_err is not None or act_label is None:
        return None, EnhancedMMASDRejectedClip(safe_name, "invalid_action_label", act_err or "Invalid label.")

    if len(rows) < min_frames:
        return None, EnhancedMMASDRejectedClip(
            safe_name, "too_few_frames", f"Row count {len(rows)} < min_frames={min_frames}."
        )

    t_len, d_len = len(rows), len(feat_cols)
    vals = np.full((t_len, d_len), np.nan, dtype=np.float32)
    mask = np.zeros((t_len, d_len), dtype=np.float32)
    for t, row in enumerate(rows):
        for j, col in enumerate(feat_cols):
            cell = row.get(col)
            if cell is None or str(cell).strip() == "":
                continue
            try:
                v = float(str(cell).strip())
            except ValueError:
                continue
            if math.isfinite(v):
                vals[t, j] = np.float32(v)
                mask[t, j] = 1.0

    valid_slots = int(mask.sum())
    if valid_slots == 0:
        return None, EnhancedMMASDRejectedClip(
            safe_name, "all_values_invalid", f"Zero finite coordinate values in {safe_name}."
        )

    # Parse participant/session metadata using existing MMASD helper where possible
    match_key = normalize_clip_match_key(path.stem)
    meta = _parse_mmasd_clip_metadata(match_key or path.stem, act_label)
    subj = str(meta.get("subject_id") or "").strip() or None
    sess = str(meta.get("session_id") or "").strip() or None

    return (
        EnhancedMMASDClipRecord(
            clip_id=path.stem,
            canonical_match_key=match_key,
            subject_id=subj,
            session_id=sess,
            activity_label=act_label,
            label_index=LABEL_TO_CANONICAL_INDEX[act_label],
            coordinate_space=coordinate_space,
            feature_columns=tuple(feat_cols),
            values=vals,
            valid_mask=mask,
            file_sha256=file_sha,
            dropped_columns=tuple(dropped),
            raw_num_frames=t_len,
            missing_value_ratio=round(1.0 - (valid_slots / float(max(t_len * d_len, 1))), 6),
        ),
        None,
    )


def match_enhanced_mmasd_to_romp2d(
    enhanced_records: list[EnhancedMMASDClipRecord],
    romp2d_clip_ids: list[str],
) -> dict[str, Any]:
    """Match parsed Enhanced-MMASD clips 1:1 against ROMP2D clip IDs without inventing links."""
    romp_by_key: dict[str, str] = {}
    for cid in romp2d_clip_ids:
        key = normalize_clip_match_key(cid)
        if key is not None and key not in romp_by_key:
            romp_by_key[key] = cid

    matched: list[tuple[str, str, str]] = []  # (match_key, enhanced_clip_id, romp2d_clip_id)
    unmatched_enhanced: list[str] = []
    matched_romp_keys: set[str] = set()
    for rec in enhanced_records:
        if rec.canonical_match_key and rec.canonical_match_key in romp_by_key:
            matched.append((rec.canonical_match_key, rec.clip_id, romp_by_key[rec.canonical_match_key]))
            matched_romp_keys.add(rec.canonical_match_key)
        else:
            unmatched_enhanced.append(rec.clip_id)

    unmatched_romp = [cid for k, cid in romp_by_key.items() if k not in matched_romp_keys]
    return {
        "matched_count": len(matched),
        "unmatched_enhanced_count": len(unmatched_enhanced),
        "unmatched_romp2d_count": len(unmatched_romp),
        "matched_pairs": matched,
    }
