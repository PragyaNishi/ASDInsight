"""Synthetic contract tests for `enhanced_mmasd_adapter.py` (Task 20).

STRICT HONESTY NOTICE:
All CSV files below are SYNTHETIC temporary test fixtures ONLY — they do NOT represent
real Enhanced-MMASD data or establish MediaPipe pose accuracy/equivalence.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from asdinsight.data.enhanced_mmasd_adapter import (
    EnhancedMMASDGovernanceError,
    load_enhanced_mmasd_csv,
    match_enhanced_mmasd_to_romp2d,
    normalize_clip_match_key,
)


def _write_synthetic_csv(path: Path, *, rows: int = 16, n_feats: int = 75, action_val: str = "9") -> Path:
    cols = ["Unnamed: 0"] + [f"f{i}" for i in range(n_feats)] + ["ASD_Label", "Action_Label"]
    lines = [",".join(cols)]
    for t in range(rows):
        vals = [str(t)] + [f"{0.1 * (t + j):.3f}" for j in range(n_feats)] + ["1", action_val]
        lines.append(",".join(vals))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_refuses_unlicensed_and_unverified_schema(tmp_path: Path) -> None:
    p = _write_synthetic_csv(tmp_path / "processed_sac_90001_D1_000_1.csv")
    with pytest.raises(EnhancedMMASDGovernanceError, match="license_authorized=False"):
        load_enhanced_mmasd_csv(p, license_authorized=False)

    with pytest.raises(EnhancedMMASDGovernanceError, match="unknown_75d_csv"):
        load_enhanced_mmasd_csv(p, license_authorized=True, coordinate_space="unknown_75d_csv", schema_verified=False)


def test_strips_asd_label_and_parses_explicit_label_schemes(tmp_path: Path) -> None:
    p = _write_synthetic_csv(tmp_path / "processed_sac_90001_D1_000_1.csv", action_val="9")
    rec, err = load_enhanced_mmasd_csv(
        p,
        label_scheme="proposed_model_py",
        coordinate_space="mediapipe_world_xyz",
        license_authorized=True,
        schema_verified=True,
        expected_feature_dim=75,
    )
    assert err is None and rec is not None
    assert rec.activity_label == "sing_and_clap_sac"
    assert rec.values.shape == (16, 75)
    assert "ASD_Label" in rec.dropped_columns
    assert "Action_Label" in rec.dropped_columns
    assert "Unnamed: 0" in rec.dropped_columns
    assert "ASD_Label" not in rec.feature_columns
    assert rec.subject_id == "90001"
    assert rec.session_id == "D1"
    assert rec.canonical_match_key == "sac_90001_D1_000"

    # Under lstm_py_alpha scheme, int 6 maps to sing_and_clap_sac (NOT 9)
    p2 = _write_synthetic_csv(tmp_path / "processed_sac_90001_D1_001_1.csv", action_val="6")
    rec2, err2 = load_enhanced_mmasd_csv(
        p2,
        label_scheme="lstm_py_alpha",
        coordinate_space="mediapipe_world_xyz",
        license_authorized=True,
        schema_verified=True,
    )
    assert err2 is None and rec2 is not None and rec2.activity_label == "sing_and_clap_sac"


def test_rejects_unknown_label_duplicates_and_hides_absolute_paths(tmp_path: Path) -> None:
    bad = _write_synthetic_csv(tmp_path / "unknown_999.csv", action_val="99")
    rec, err = load_enhanced_mmasd_csv(
        bad,
        label_scheme="proposed_model_py",
        coordinate_space="image_normalized_xy",
        license_authorized=True,
        schema_verified=True,
    )
    assert rec is None and err is not None and err.reason == "invalid_action_label"

    missing = tmp_path / "secret_dir" / "missing_clip.csv"
    rec_m, err_m = load_enhanced_mmasd_csv(
        missing,
        coordinate_space="image_normalized_xy",
        license_authorized=True,
        schema_verified=True,
    )
    assert rec_m is None and err_m is not None and err_m.reason == "missing_file"
    assert str(tmp_path) not in err_m.detail

    seen: set[str] = set()
    p1 = _write_synthetic_csv(tmp_path / "processed_dr_90001_D1_000_0.csv", action_val="3")
    p2 = _write_synthetic_csv(tmp_path / "processed_dr_90001_D1_001_0.csv", action_val="3")
    r1, e1 = load_enhanced_mmasd_csv(p1, coordinate_space="image_normalized_xy", license_authorized=True, schema_verified=True, seen_sha256=seen)
    r2, e2 = load_enhanced_mmasd_csv(p2, coordinate_space="image_normalized_xy", license_authorized=True, schema_verified=True, seen_sha256=seen)
    assert e1 is None and r1 is not None
    assert r2 is None and e2 is not None and e2.reason == "duplicate_sha256"


def test_masks_nan_and_matches_romp2d_stems(tmp_path: Path) -> None:
    p = tmp_path / "processed_Arm_90002_D16_000_0.csv"
    cols = ["f0", "f1", "f2", "Action_Label"]
    rows = [",".join(cols)] + [f"{'NaN' if t == 2 else 0.5},1.0,2.0,0" for t in range(12)]
    p.write_text("\n".join(rows) + "\n", encoding="utf-8")

    rec, err = load_enhanced_mmasd_csv(
        p,
        label_scheme="proposed_model_py",
        coordinate_space="pixel_xy",
        license_authorized=True,
        schema_verified=True,
    )
    assert err is None and rec is not None
    assert rec.valid_mask[2, 0] == 0.0 and np.isnan(rec.values[2, 0])
    assert rec.canonical_match_key == "as_90002_D16_000"
    assert normalize_clip_match_key("as_90002_D16_000_i") == "as_90002_D16_000"

    match = match_enhanced_mmasd_to_romp2d([rec], ["as_90002_D16_000_i", "dr_90001_D1_000_y"])
    assert match["matched_count"] == 1
    assert match["unmatched_enhanced_count"] == 0
    assert match["unmatched_romp2d_count"] == 1
