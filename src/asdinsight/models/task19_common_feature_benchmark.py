"""Offline source-domain information-retention benchmark for `common_pose_features_v1` (Task 19).

Evaluates the 102 dimensionless, translation-invariant, uniform-scale-invariant, time-normalized
common 12-joint features on the existing MMASD ROMP2D dataset across the exact Task 17
controlled 5 distinct 3-fold StratifiedGroupKFold partitions: [11, 29, 47, 73, 101].

STRICT INTERPRETATION NOTICE:
This is a SOURCE-DOMAIN (MMASD ROMP2D) information-retention benchmark ONLY.
It measures how much accuracy survives removing head/feet, raw coordinates, masks, and duration.
It does NOT prove MediaPipe generalization or real-world cross-domain accuracy.
Writes strictly to `artifacts/models/research_mmasd_task19_common_v1/` (git-ignored).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from asdinsight.features.common_pose_features import (
    COMMON_POSE_FEATURE_NAMES,
    COMMON_POSE_SCHEMA_VERSION,
    adapt_romp2d_canonical15_to_common12,
    extract_common_pose_features_from_normalized_t,
)
from asdinsight.models.backend_completion_experiments import (
    _load_data,
    _sanitize,
    _sha256_file,
    extract_coordination_rhythm_features,
)
from asdinsight.models.task17_final_validation import (
    _make_distinct_partitions,
    _participant_cluster_bootstrap_paired,
)
from asdinsight.models.task18_targeted_optimization import (
    TASK17_SEEDS,
    _eval_on_partition,
    _summarize_group,
    extract_sac_dr_refinement_features,
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
OUT_DIR = PROJECT_ROOT / "artifacts" / "models" / "research_mmasd_task19_common_v1"


def main() -> None:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = _load_data()
    coords15 = data["coords_xy"]
    mask15 = data["valid_mask"]
    n = coords15.shape[0]

    X_common = np.zeros((n, len(COMMON_POSE_FEATURE_NAMES)), dtype=np.float64)
    unavail_counts: list[int] = []
    for i in range(n):
        c12, m12 = adapt_romp2d_canonical15_to_common12(coords15[i], mask15[i])
        res = extract_common_pose_features_from_normalized_t(
            c12,
            m12,
            source_modality="romp2d_resampled_T64",
            scale_value=1.0,
            raw_num_frames=int(data["raw_lengths"][i]),
        )
        X_common[i] = res.vector
        unavail_counts.append(res.unavailable_feature_count)

    X_215 = _sanitize(data["X_summary"])
    X_cr, _ = extract_coordination_rhythm_features(data)
    X_ref, _ = extract_sac_dr_refinement_features(data)
    X_255 = np.hstack([X_215, X_cr, X_ref])

    y = data["y"]
    subjects = data["subjects"]
    sessions = data["sessions"]
    clip_ids = data["clip_ids"]
    class_names = data["class_names"]
    n_classes = len(class_names)
    sac_i = class_names.index("sing_and_clap_sac")
    uniq_subjs = sorted(set(subjects.tolist()))

    partitions, part_meta = _make_distinct_partitions(
        y, subjects, sessions, clip_ids, n_classes, TASK17_SEEDS
    )
    grid = [
        {"C": c, "gamma": g, "cw_power": 0.5}
        for c in (1.0, 2.0, 3.0)
        for g in ("scale", 0.003, 0.005)
    ]

    print(
        f"Task 19 source-domain benchmark: X_common={X_common.shape}, "
        f"mean_unavail={np.mean(unavail_counts):.2f}, X_255={X_255.shape}",
        flush=True,
    )

    runs_common = [
        _eval_on_partition(X_common, y, subjects, class_names, partitions[sd], grid, seed=sd)
        for sd in TASK17_SEEDS
    ]
    runs_full = [
        _eval_on_partition(X_255, y, subjects, class_names, partitions[sd], grid, seed=sd)
        for sd in TASK17_SEEDS
    ]

    sum_common = _summarize_group(runs_common, y, subjects, class_names, uniq_subjs)
    sum_full = _summarize_group(runs_full, y, subjects, class_names, uniq_subjs)
    paired = _participant_cluster_bootstrap_paired(
        y,
        subjects,
        [r["y_oof"] for r in runs_common],
        [r["y_oof"] for r in runs_full],
        sac_i,
        n_boot=1000,
        seed=42,
    )

    per_class_delta = {
        c: round(sum_common["per_class_f1_mean"][c] - sum_full["per_class_f1_mean"][c], 4)
        for c in class_names
    }
    report: dict[str, Any] = {
        "task": "Task 19 — Common Pose Feature Source-Domain Information Retention Benchmark",
        "schema_version": COMMON_POSE_SCHEMA_VERSION,
        "interpretation_notice": (
            "SOURCE-DOMAIN (MMASD ROMP2D) ONLY. Does NOT establish MediaPipe generalization "
            "or real-world cross-domain accuracy."
        ),
        "non_diagnostic": True,
        "romp2d_offline_only": True,
        "mediapipe_validated": False,
        "n_clips": int(n),
        "n_participants": len(uniq_subjs),
        "controlled_seeds_task17": TASK17_SEEDS,
        "partitions_meta": part_meta,
        "common102_mean_unavailable_features": round(float(np.mean(unavail_counts)), 3),
        "common102_results": sum_common,
        "romp2d_full255_reference": sum_full,
        "delta_macro_f1_common_minus_full": round(sum_common["macro_f1_mean"] - sum_full["macro_f1_mean"], 4),
        "delta_balanced_acc_common_minus_full": round(sum_common["balanced_acc_mean"] - sum_full["balanced_acc_mean"], 4),
        "delta_gap_common_minus_full": round(sum_common["gap_mean"] - sum_full["gap_mean"], 4),
        "per_class_f1_delta_common_minus_full": per_class_delta,
        "paired_bootstrap_common_vs_full255": paired,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    rep_path = OUT_DIR / "task19_common_feature_benchmark.json"
    rep_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    cs = {rep_path.name: _sha256_file(rep_path)}
    (OUT_DIR / "checksums_sha256.json").write_text(json.dumps(cs, indent=2), encoding="utf-8")

    print(
        f"[COMMON-102] F1={sum_common['macro_f1_mean']:.4f}±{sum_common['macro_f1_std']:.4f} "
        f"| Bal={sum_common['balanced_acc_mean']:.4f} | Gap={sum_common['gap_mean']:.4f} "
        f"| sac={sum_common['sac_f1_mean']:.4f} (d→s={sum_common['dr_as_sac_mean']})",
        flush=True,
    )
    print(
        f"[FULL-255]   F1={sum_full['macro_f1_mean']:.4f}±{sum_full['macro_f1_std']:.4f} "
        f"| Bal={sum_full['balanced_acc_mean']:.4f} | Gap={sum_full['gap_mean']:.4f} "
        f"| sac={sum_full['sac_f1_mean']:.4f} (d→s={sum_full['dr_as_sac_mean']})",
        flush=True,
    )
    print(
        f"[DELTA]      dF1={report['delta_macro_f1_common_minus_full']:+.4f} "
        f"| paired={paired}",
        flush=True,
    )
    print(f"REPORT: {rep_path} ({report['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
