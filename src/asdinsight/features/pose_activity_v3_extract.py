"""Isolated Stage 6.1A full-dataset pose_activity_v3.0.0 extraction and quality audit.

STRICT ISOLATION NOTICE:
- NOT model training. Does NOT integrate v3 into v0.4.0.
- Does NOT modify v0.4.0, v1, v2, or pose_activity_v3.py source code.
- Writes outputs strictly under artifacts/models/research_mmasd_activity_romp2d_v3/stage61a/.
- Uses explicit FPS from Stage 5.1.1 session_fps_manifest.json (`inferred_not_verified`) or
  explicit global 25.0 / 30.0 FPS — zero silent defaults.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from asdinsight.data.adapters import _select_tracked_candidate
from asdinsight.features.pose_activity_v2_experiment import (
    FPS_SCENARIOS,
    MMASD_11_CLASSES,
    MMASD_ZIP_PATH,
    V2_PREP_DIR,
    FpsScenarioName,
    ScenarioManifest,
    SessionFpsManifest,
    verify_v1_artifact_integrity,
)
from asdinsight.features.pose_activity_v3 import (
    POSE_ACTIVITY_V3_FEATURE_NAMES,
    POSE_ACTIVITY_V3_SCHEMA_VERSION,
    FullBodyFrameV3,
    PreprocessingSpecV3,
    extract_pose_activity_v3_features,
    from_romp_smpl24,
)
from asdinsight.schemas import LandmarkPoint

V3_STAGE61A_DIR = Path("artifacts/models/research_mmasd_activity_romp2d_v3/stage61a")

# Conservative 2D anatomical bone-length upper bounds relative to clip P75 torso length.
# (In 2D projection limbs may foreshorten shorter, not genuinely stretch far past 3D ratios.)
_BONE_BOUNDS: tuple[tuple[str, int, int, float], ...] = (
    ("left_thigh", 1, 4, 1.50),
    ("right_thigh", 2, 5, 1.50),
    ("left_shank", 4, 7, 1.50),
    ("right_shank", 5, 8, 1.50),
    ("left_foot_seg", 7, 10, 0.70),
    ("right_foot_seg", 8, 11, 0.70),
    ("left_upper_arm", 16, 18, 1.10),
    ("right_upper_arm", 17, 19, 1.10),
    ("left_forearm", 18, 20, 1.10),
    ("right_forearm", 19, 21, 1.10),
)

_LR_PAIRS: tuple[tuple[str, str], ...] = (
    ("left_thigh", "right_thigh"),
    ("left_shank", "right_shank"),
    ("left_upper_arm", "right_upper_arm"),
    ("left_forearm", "right_forearm"),
)


def _select_tracked_person_index(
    coords: np.ndarray,
    prev_center: tuple[float, float] | None,
) -> tuple[int | None, tuple[float, float] | None]:
    """Match v2 `_select_tracked_candidate` semantics while returning the chosen SMPL-24 index."""
    if coords.ndim != 3 or coords.shape[0] == 0 or coords.shape[2] < 2:
        return None, prev_center
    candidates: list[list[LandmarkPoint]] = []
    for pi in range(coords.shape[0]):
        pts: list[LandmarkPoint] = []
        for ji in range(coords.shape[1]):
            x, y = float(coords[pi, ji, 0]), float(coords[pi, ji, 1])
            ok = math.isfinite(x) and math.isfinite(y) and not (x == 0.0 and y == 0.0)
            pts.append(
                LandmarkPoint(
                    x=x if math.isfinite(x) else 0.0,
                    y=y if math.isfinite(y) else 0.0,
                    z=0.0,
                    visibility=1.0 if ok else 0.0,
                )
            )
        candidates.append(pts)
    chosen, new_center = _select_tracked_candidate(candidates, prev_center)
    if not chosen:
        return None, new_center
    # Identify exact index matching chosen list
    for pi, cand in enumerate(candidates):
        if cand is chosen:
            return pi, new_center
    return 0, new_center


def _compute_clip_skeleton_quality(
    person_seq: list[np.ndarray | None],
    s_clip: float | None,
) -> dict[str, Any]:
    """Compute evidence-based ROMP2D geometry and tracking-continuity diagnostics."""
    n = len(person_seq)
    offscreen_neg_frames = 0
    implausible_bone_frames = 0
    lr_asym_frames = 0
    sudden_jump_frames = 0
    pelvis_disc_frames = 0
    bone_counts: Counter[str] = Counter()

    prev_pelvis: tuple[float, float] | None = None
    prev_wrists: tuple[tuple[float, float] | None, tuple[float, float] | None] = (None, None)

    for arr in person_seq:
        if arr is None:
            prev_pelvis = None
            prev_wrists = (None, None)
            continue
        # Negative image coords are guaranteed off-screen (upper frame dimension unavailable).
        if bool(np.any(arr[:, 0] < 0.0) or np.any(arr[:, 1] < 0.0)):
            offscreen_neg_frames += 1

        if s_clip is not None and s_clip > 1e-4:
            blens: dict[str, float] = {}
            bad_bone = False
            for bname, a, b, max_r in _BONE_BOUNDS:
                d = float(math.hypot(arr[b, 0] - arr[a, 0], arr[b, 1] - arr[a, 1])) / s_clip
                blens[bname] = d
                if d > max_r:
                    bad_bone = True
                    bone_counts[bname] += 1
            if bad_bone:
                implausible_bone_frames += 1

            bad_lr = False
            for la, rb in _LR_PAIRS:
                va, vb = blens[la], blens[rb]
                if max(va, vb) > 0.15 and max(va, vb) / max(min(va, vb), 1e-4) > 2.0:
                    bad_lr = True
            if bad_lr:
                lr_asym_frames += 1

            pelv = (0.5 * (float(arr[1, 0]) + float(arr[2, 0])), 0.5 * (float(arr[1, 1]) + float(arr[2, 1])))
            lw = (float(arr[20, 0]), float(arr[20, 1]))
            rw = (float(arr[21, 0]), float(arr[21, 1]))
            if prev_pelvis is not None:
                pd = math.hypot(pelv[0] - prev_pelvis[0], pelv[1] - prev_pelvis[1]) / s_clip
                if pd > 0.50:
                    pelvis_disc_frames += 1
                if pd > 0.80:
                    sudden_jump_frames += 1
                elif prev_wrists[0] is not None and prev_wrists[1] is not None:
                    wd_l = math.hypot(lw[0] - prev_wrists[0][0], lw[1] - prev_wrists[0][1]) / s_clip
                    wd_r = math.hypot(rw[0] - prev_wrists[1][0], rw[1] - prev_wrists[1][1]) / s_clip
                    if max(wd_l, wd_r) > 0.80:
                        sudden_jump_frames += 1
            prev_pelvis = pelv
            prev_wrists = (lw, rw)

    denom = max(n, 1)
    r_off = offscreen_neg_frames / denom
    r_bone = implausible_bone_frames / denom
    r_lr = lr_asym_frames / denom
    r_jump = sudden_jump_frames / denom
    r_pdisc = pelvis_disc_frames / denom
    severe_flag = (r_off >= 0.05) or (r_bone >= 0.05) or (r_lr >= 0.05) or (r_jump >= 0.05)
    any_flag = (offscreen_neg_frames + implausible_bone_frames + lr_asym_frames + sudden_jump_frames) > 0

    return {
        "n_frames": n,
        "offscreen_neg_frames": offscreen_neg_frames,
        "implausible_bone_frames": implausible_bone_frames,
        "lr_asym_frames": lr_asym_frames,
        "sudden_jump_frames": sudden_jump_frames,
        "pelvis_disc_frames": pelvis_disc_frames,
        "bone_violation_counts": dict(bone_counts),
        "any_quality_flag": any_flag,
        "severe_quality_flag": severe_flag,
    }


def run_stage61a(out_dir: Path = V3_STAGE61A_DIR) -> dict[str, Any]:
    t0 = time.time()
    v1_ok, v1_sha = verify_v1_artifact_integrity()
    if not v1_ok:
        raise RuntimeError(f"ABORT: v1 SHA-256 mismatch: {v1_sha}")

    out_dir.mkdir(parents=True, exist_ok=True)
    session_m = SessionFpsManifest.model_validate_json(
        (V2_PREP_DIR / "session_fps_manifest.json").read_text(encoding="utf-8")
    )
    ss_fps_map = {
        (e.subject_id, e.session_id): float(e.inferred_fps_hz)
        for e in session_m.entries
    }
    v2_manifests: dict[FpsScenarioName, ScenarioManifest] = {
        sc: ScenarioManifest.model_validate_json(
            (V2_PREP_DIR / f"scenario_{sc}.json").read_text(encoding="utf-8")
        )
        for sc in FPS_SCENARIOS
    }
    v2_su_ids = {
        e.clip_id
        for e in v2_manifests["SESSION_INFERRED"].excluded_clips
        if e.exclusion_reason == "scale_unreliable"
    }
    v2_comp_ids = {
        sc: set(v2_manifests[sc].cv_primary_3fold.clip_to_fold.keys())
        for sc in FPS_SCENARIOS
    }

    zip_clips: dict[tuple[str, str], list[str]] = defaultdict(list)
    with zipfile.ZipFile(MMASD_ZIP_PATH, "r") as z:
        for zn in z.namelist():
            if zn.endswith(".npz"):
                ps = zn.split("/")
                if len(ps) >= 3:
                    zip_clips[(ps[-3], ps[-2])].append(zn)

        sc_records: dict[FpsScenarioName, list[dict[str, Any]]] = {sc: [] for sc in FPS_SCENARIOS}
        quality_records: dict[str, dict[str, Any]] = {}

        for cls, cname in sorted(zip_clips.keys()):
            parts = cname.split("_")
            subj, sess = parts[1], parts[2]
            zns = sorted(zip_clips[(cls, cname)])
            fnums: list[int] = []
            person_seq: list[np.ndarray | None] = []
            prev_c: tuple[float, float] | None = None

            for zn in zns:
                fnum = int(Path(zn).stem)
                with np.load(io.BytesIO(z.read(zn)), allow_pickle=True) as d:
                    coords = np.asarray(d["coordinates"], dtype=np.float64)
                if coords.ndim == 2:
                    coords = coords[None, ...]
                pi, prev_c = _select_tracked_person_index(coords, prev_c)
                person_seq.append(coords[pi] if pi is not None else None)
                fnums.append(fnum)

            res_by_fps: dict[float, Any] = {}
            for fps in (25.0, 30.0):
                frames = [
                    from_romp_smpl24(arr, frame_index=fn, timestamp_sec=fn / fps)
                    if arr is not None
                    else FullBodyFrameV3(frame_index=fn, timestamp_sec=fn / fps, joints={}, source_backend="romp_smpl24")
                    for fn, arr in zip(fnums, person_seq)
                ]
                res_by_fps[fps] = extract_pose_activity_v3_features(
                    frames, PreprocessingSpecV3(source_fps_hz=fps)
                )

            qinfo = _compute_clip_skeleton_quality(person_seq, res_by_fps[25.0].scale_estimate.scale_value)
            # Check extreme joint angles on 25.0 FPS result
            f25 = res_by_fps[25.0].features
            angle_flags: list[str] = []
            if f25.knee_angle_min_deg is not None and f25.knee_angle_min_deg < 25.0:
                angle_flags.append("extreme_knee_flexion_lt_25deg")
            if f25.hip_angle_mean_deg is not None and f25.hip_angle_mean_deg < 35.0:
                angle_flags.append("extreme_hip_flexion_lt_35deg")
            if f25.ankle_angle_mean_deg is not None and (f25.ankle_angle_mean_deg < 35.0 or f25.ankle_angle_mean_deg > 175.0):
                angle_flags.append("extreme_ankle_angle")
            if f25.trunk_inclination_mean_deg is not None and f25.trunk_inclination_mean_deg > 90.0:
                angle_flags.append("inverted_trunk_gt_90deg")
            qinfo["angle_flags"] = angle_flags
            qinfo["clip_id"] = cname
            qinfo["subject_id"] = subj
            qinfo["session_id"] = sess
            qinfo["activity_label"] = cls
            quality_records[cname] = qinfo

            inf_fps = ss_fps_map[(subj, sess)]
            fps_map: dict[FpsScenarioName, tuple[float, str]] = {
                "SESSION_INFERRED": (inf_fps, "inferred_not_verified"),
                "GLOBAL_25": (25.0, "explicit_sensitivity_global_25"),
                "GLOBAL_30": (30.0, "explicit_sensitivity_global_30"),
            }
            for sc, (fps, fps_src) in fps_map.items():
                r = res_by_fps[fps]
                fd = r.features.to_ordered_dict()
                missing = [k for k, v in fd.items() if v is None]
                sc_records[sc].append(
                    {
                        "clip_id": cname,
                        "subject_id": subj,
                        "session_id": sess,
                        "activity_label": cls,
                        "n_frames": len(zns),
                        "source_fps_hz": fps,
                        "fps_source": fps_src,
                        "status": r.status,
                        "scale_status": r.scale_estimate.status,
                        "is_oblique_view": r.scale_estimate.is_oblique_view,
                        "median_torso_over_shoulder": r.scale_estimate.median_torso_over_shoulder,
                        "iqr_over_median": r.scale_estimate.iqr_over_median,
                        "complete_24": (r.status == "ok" and len(missing) == 0),
                        "missing_features": missing,
                        "warnings": list(r.warnings),
                        "severe_quality_flag": qinfo["severe_quality_flag"],
                        "any_quality_flag": qinfo["any_quality_flag"],
                        "angle_flags": angle_flags,
                        "features": fd,
                    }
                )

    # Save per-scenario extracted feature files
    for sc in FPS_SCENARIOS:
        payload = {
            "schema_version": POSE_ACTIVITY_V3_SCHEMA_VERSION,
            "scenario_name": sc,
            "feature_names": list(POSE_ACTIVITY_V3_FEATURE_NAMES),
            "n_clips": len(sc_records[sc]),
            "records": sc_records[sc],
        }
        (out_dir / f"v3_features_{sc}.json").write_text(json.dumps(payload), encoding="utf-8")

    # --- Skeleton quality summary ---
    q_vals = list(quality_records.values())
    bone_tot: Counter[str] = Counter()
    angle_tot: Counter[str] = Counter()
    for q in q_vals:
        bone_tot.update(q["bone_violation_counts"])
        angle_tot.update(q["angle_flags"])
    q_summary = {
        "total_clips": len(q_vals),
        "clips_with_offscreen_neg": sum(1 for q in q_vals if q["offscreen_neg_frames"] > 0),
        "clips_with_offscreen_neg_ge5pct": sum(1 for q in q_vals if q["offscreen_neg_frames"] / max(q["n_frames"], 1) >= 0.05),
        "clips_with_implausible_bone": sum(1 for q in q_vals if q["implausible_bone_frames"] > 0),
        "clips_with_implausible_bone_ge5pct": sum(1 for q in q_vals if q["implausible_bone_frames"] / max(q["n_frames"], 1) >= 0.05),
        "clips_with_lr_asym": sum(1 for q in q_vals if q["lr_asym_frames"] > 0),
        "clips_with_lr_asym_ge5pct": sum(1 for q in q_vals if q["lr_asym_frames"] / max(q["n_frames"], 1) >= 0.05),
        "clips_with_sudden_jump": sum(1 for q in q_vals if q["sudden_jump_frames"] > 0),
        "clips_with_pelvis_disc": sum(1 for q in q_vals if q["pelvis_disc_frames"] > 0),
        "clips_with_any_quality_flag": sum(1 for q in q_vals if q["any_quality_flag"]),
        "clips_with_severe_quality_flag": sum(1 for q in q_vals if q["severe_quality_flag"]),
        "bone_violation_frame_totals": dict(bone_tot.most_common()),
        "angle_flag_clip_counts": dict(angle_tot.most_common()),
    }
    (out_dir / "skeleton_quality_report.json").write_text(
        json.dumps({"summary": q_summary, "per_clip": quality_records}, indent=2), encoding="utf-8"
    )

    # --- Oblique-view retention vs v2 scale_unreliable (SESSION_INFERRED) ---
    inf_recs = sc_records["SESSION_INFERRED"]
    obl_recs = [r for r in inf_recs if r["is_oblique_view"]]
    obl_analysis = {
        "total_oblique_clips": len(obl_recs),
        "oblique_ok": sum(1 for r in obl_recs if r["status"] == "ok"),
        "oblique_complete_24": sum(1 for r in obl_recs if r["complete_24"]),
        "oblique_missing_features": sum(1 for r in obl_recs if r["status"] == "ok" and not r["complete_24"]),
        "oblique_with_any_geom_flag": sum(1 for r in obl_recs if r["any_quality_flag"]),
        "oblique_with_severe_geom_flag": sum(1 for r in obl_recs if r["severe_quality_flag"]),
        "v2_scale_unreliable_total": len(v2_su_ids),
        "v2_scale_unreliable_retained_ok_in_v3": sum(1 for r in inf_recs if r["clip_id"] in v2_su_ids and r["status"] == "ok"),
        "v2_scale_unreliable_complete24_in_v3": sum(1 for r in inf_recs if r["clip_id"] in v2_su_ids and r["complete_24"]),
        "v2_scale_unreliable_severe_geom_in_v3": sum(1 for r in inf_recs if r["clip_id"] in v2_su_ids and r["severe_quality_flag"]),
        "by_class": {
            c: {
                "total": sum(1 for r in obl_recs if r["activity_label"] == c),
                "complete_24": sum(1 for r in obl_recs if r["activity_label"] == c and r["complete_24"]),
                "severe_geom": sum(1 for r in obl_recs if r["activity_label"] == c and r["severe_quality_flag"]),
            }
            for c in MMASD_11_CLASSES
        },
        "by_participant": dict(sorted(Counter(r["subject_id"] for r in obl_recs).items())),
    }
    (out_dir / "oblique_retention_analysis.json").write_text(
        json.dumps(obl_analysis, indent=2), encoding="utf-8"
    )

    # --- Feature quality, distributions & redundancy (SESSION_INFERRED complete/ok) ---
    ok_inf = [r for r in inf_recs if r["status"] == "ok"]
    feat_stats: dict[str, Any] = {}
    mat_cols: list[np.ndarray] = []
    comp_inf = [r for r in inf_recs if r["complete_24"]]
    for fn in POSE_ACTIVITY_V3_FEATURE_NAMES:
        vals = [r["features"][fn] for r in ok_inf if r["features"][fn] is not None]
        miss_n = len(ok_inf) - len(vals)
        arr = np.asarray(vals, dtype=np.float64)
        q25, q50, q75 = float(np.percentile(arr, 25)), float(np.percentile(arr, 50)), float(np.percentile(arr, 75))
        iqr = q75 - q25
        outliers = int(np.sum((arr < q25 - 3.0 * iqr) | (arr > q75 + 3.0 * iqr)))
        feat_stats[fn] = {
            "missing_count_in_ok": miss_n,
            "missing_pct_in_ok": round(100.0 * miss_n / max(len(ok_inf), 1), 2),
            "mean": round(float(np.mean(arr)), 4),
            "std": round(float(np.std(arr)), 4),
            "min": round(float(np.min(arr)), 4),
            "p05": round(float(np.percentile(arr, 5)), 4),
            "p25": round(q25, 4),
            "p50": round(q50, 4),
            "p75": round(q75, 4),
            "p95": round(float(np.percentile(arr, 95)), 4),
            "max": round(float(np.max(arr)), 4),
            "extreme_3iqr_outliers": outliers,
            "near_constant": bool(np.std(arr) < 1e-6),
        }
        mat_cols.append(np.asarray([r["features"][fn] for r in comp_inf], dtype=np.float64))

    X_comp = np.column_stack(mat_cols)
    corr_mat = np.corrcoef(X_comp, rowvar=False)
    high_corrs: list[dict[str, Any]] = []
    for i in range(len(POSE_ACTIVITY_V3_FEATURE_NAMES)):
        for j in range(i + 1, len(POSE_ACTIVITY_V3_FEATURE_NAMES)):
            rv = float(corr_mat[i, j])
            if math.isfinite(rv) and abs(rv) >= 0.80:
                high_corrs.append(
                    {
                        "f1": POSE_ACTIVITY_V3_FEATURE_NAMES[i],
                        "f2": POSE_ACTIVITY_V3_FEATURE_NAMES[j],
                        "pearson_r": round(rv, 4),
                    }
                )
    high_corrs.sort(key=lambda x: -abs(x["pearson_r"]))
    (out_dir / "feature_quality_and_redundancy.json").write_text(
        json.dumps({"per_feature": feat_stats, "high_corr_pairs_ge_080": high_corrs}, indent=2),
        encoding="utf-8",
    )

    # --- Cohort manifests (A: full v3, B: shared v2∩v3, C: clean-quality v3) ---
    cohorts: dict[str, Any] = {}
    for sc in FPS_SCENARIOS:
        recs = sc_records[sc]
        v3_comp = sorted(r["clip_id"] for r in recs if r["complete_24"])
        v3_comp_set = set(v3_comp)
        shared = sorted(v3_comp_set & v2_comp_ids[sc])
        clean = sorted(r["clip_id"] for r in recs if r["complete_24"] and not r["severe_quality_flag"])
        only_v3 = sorted(v3_comp_set - v2_comp_ids[sc])
        only_v2 = sorted(v2_comp_ids[sc] - v3_comp_set)
        cohorts[sc] = {
            "raw_clips": len(recs),
            "v3_ok": sum(1 for r in recs if r["status"] == "ok"),
            "v3_scale_unreliable": sum(1 for r in recs if r["status"] == "scale_unreliable"),
            "v3_complete_24": len(v3_comp),
            "v3_partial_ok": sum(1 for r in recs if r["status"] == "ok" and not r["complete_24"]),
            "v2_complete_19": len(v2_comp_ids[sc]),
            "shared_v2_v3": len(shared),
            "clean_quality_v3": len(clean),
            "only_in_v3_count": len(only_v3),
            "only_in_v2_count": len(only_v2),
            "per_class_v3_complete_24": dict(sorted(Counter(r["activity_label"] for r in recs if r["complete_24"]).items())),
            "per_class_v3_rejected": dict(sorted(Counter(r["activity_label"] for r in recs if r["status"] != "ok").items())),
            "cohort_a_full_v3_ids": v3_comp,
            "cohort_b_shared_v2_v3_ids": shared,
            "cohort_c_clean_v3_ids": clean,
        }
    (out_dir / "cohorts_manifest.json").write_text(json.dumps(cohorts, indent=2), encoding="utf-8")

    v1_ok_after, v1_sha_after = verify_v1_artifact_integrity()
    summary = {
        "stage": "6.1A",
        "elapsed_sec": round(time.time() - t0, 2),
        "schema_version": POSE_ACTIVITY_V3_SCHEMA_VERSION,
        "training_performed": False,
        "v1_artifact_intact": v1_ok_after,
        "v1_artifact_sha256": v1_sha_after,
        "skeleton_quality_summary": q_summary,
        "oblique_retention_summary": {k: v for k, v in obl_analysis.items() if k not in ("by_class", "by_participant")},
        "high_corr_pairs_count": len(high_corrs),
        "high_corr_pairs_ge_080": high_corrs,
        "scenario_counts": {
            sc: {k: v for k, v in cohorts[sc].items() if not k.endswith("_ids")}
            for sc in FPS_SCENARIOS
        },
    }
    (out_dir / "stage61a_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Stage 6.1A] DONE in {time.time()-t0:.1f}s | v1 intact={v1_ok_after}")
    print("Quality summary:", q_summary)
    print("Oblique summary:", summary["oblique_retention_summary"])
    print("High corr pairs (|r|>=0.80):", high_corrs)
    for sc in FPS_SCENARIOS:
        c = summary["scenario_counts"][sc]
        print(f"  {sc:16s}: ok={c['v3_ok']} rej={c['v3_scale_unreliable']} comp24={c['v3_complete_24']} partial={c['v3_partial_ok']} shared_v2_v3={c['shared_v2_v3']} clean_v3={c['clean_quality_v3']} only_v3={c['only_in_v3_count']} only_v2={c['only_in_v2_count']}")
    return summary


if __name__ == "__main__":
    run_stage61a()
