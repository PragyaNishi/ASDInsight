# Task 19 — MediaPipe-Compatible Dataset Acquisition & Cross-Domain Feasibility Report

**Date:** `2026-12-31`  
**Repository:** `ASDInsight` (`main` @ `c0da404aad931287369aac3d6533c6c6f722bbdc`)  
**Local Disk Space Available:** `185.56 GB` (`data/raw/` currently contains `0` RGB videos across `childplay_gaze`, `dream`, `mmasd`, `mmdb_rtn`, `ssbd`)  
**Artifact Directory:** `artifacts/models/research_mmasd_task19_common_v1/` (`1/1` checksum verified, git-ignored)

> **Non-Diagnostic & Scientific Honesty Notice:** The MediaPipe target-domain data blocker is **NOT** yet resolved locally — zero authorized real-person RGB training videos are available on disk. Server-side `ROMP2D ≠ MediaPipe` protection (`HTTP 422`) and `GET /api/v1/health` (`model_loaded: false`, `model_version: null`, `ephemeral_only: true`) remain strictly preserved. Source-domain `COMMON-102` results establish information retention on `MMASD ROMP2D` ONLY — they do **NOT** prove real-world MediaPipe generalization or diagnostic validity.

---

## 1. Official Dataset Sources & Access Links (Approach A)

| Dataset | Official Source / Portal | Publication | Modalities Distributed | Raw RGB? |
| --- | --- | --- | --- | :---: |
| **MMASD (Original)** | https://github.com/Li-Jicheng/MMASD-A-Multimodal-Dataset-for-Autism-Intervention-Analysis | Li et al., ICMI 2023 (`arXiv:2306.08243`) | OpenPose 2D (25 kp), ROMP 3D/2D (71/24 kp), Optical Flow, ADOS-2 | **No** (child privacy) |
| **MMASD+ (Enhanced-MMASD)** ★ | https://github.com/pavanravva/Enhanced-MMASD | Ravva, Kiafar, Kullu, Li, Bhat, Barmaki (`arXiv:2408.15077`) | **MediaPipe 3D-Skeleton CSVs**, ROMP `.npy`, Farneback optical flow, YOLOv8+DeepSORT child/therapist filtering | **No** (child privacy) |
| **NTU RGB+D 120** | https://rose1.ntu.edu.sg/dataset/actionRecognition/ | Liu et al., IEEE TPAMI 2019 | RGB, Depth, IR, 3D Skeletons | Yes (portal request) |
| **Toyota Smarthome** | https://project.inria.fr/toyotasmarthome/ | Das et al., ICCV 2019 | RGB (blurred faces), Depth, 3D Skeletons | Yes (email request) |
| **UCF101** | https://www.crcv.ucf.edu/data-sets/ucf101/ | Soomro et al., 2012 | RGB YouTube clips | Yes (public archive) |
| **Kinetics-400 / 700-2020** | https://github.com/cvdfoundation/kinetics-dataset | Carreira et al., DeepMind / CVDF | YouTube URLs / CVDF rendered archives | Yes (massive archive) |
| **Penn Action** | https://www.cis.upenn.edu/~kostas/Penn_Action.tar.gz | Zhang et al., ICCV 2013 | RGB sequences + 2D joint `.mat` annotations | Yes (public archive) |
| **Human3.6M** | http://vision.imar.ro/human3.6m/register.php | Ionescu et al., IEEE TPAMI 2014 | Multi-view RGB + MoCap 3D poses | Yes (EULA account) |

---

## 2. Dataset Licensing, Access Restrictions & Operational Feasibility

| Dataset | License / Terms (Authoritative Source) | Access Gate | Participants / Clips | Est. Size | Fits `185.6 GB` Disk? | Participant IDs? | Redistribution of Derived Models? |
| --- | --- | --- | :---: | :---: | :---: | :---: | --- |
| **MMASD (Original)** | Academic/non-commercial (literature cites `CC BY-NC-SA 4.0`; confirm root `LICENSE`) | Google Drive link in README (`tinyurl.com/mr3rd2dp`) | `32` children / `1,315` paper (`1,693` parsed ROMP2D clips locally) | Already local (`ROMP_2D_Coordinates.zip`) | Yes | Yes | Restricted / share-alike non-commercial; verify w/ authors |
| **MMASD+ (Enhanced-MMASD)** ★ | Paper published `CC BY 4.0`; **verify exact GitHub root `LICENSE` before download/use** | Public GitHub README → Google Drive (`1_riwTPPj4UxNqEGdyXqpXzjU7EhlC8N1`) | Same `32`-child MMASD cohort (exact CSV clip count & IDs unverified until inspected) | Derived CSVs (unverified exact size; not downloaded) | Likely yes (skeletons only) | **Expected** (verify exact schema) | Verify root `LICENSE` & original MMASD terms before redistribution |
| **NTU RGB+D 120** | Non-commercial research/education only | Institutional email portal registration; 30-day download links | `106` subjects / `114,480` clips (`120` classes) | `~2.3 TB` full / `~260 GB` RGB / `~10.3 GB` skeleton | RGB: **No**; Skeleton: Yes | Yes | No raw redistribution |
| **Toyota Smarthome** | Non-commercial research/education/art (`License_v2.pdf`) | Online request form + institutional email (supervisor req. for Gmail) | `18` senior adults / `16,115` trimmed clips (`31` classes) | Multi-GB (exact archive unverified; faces blurred) | Unverified | Yes | Prohibited (`License_v2.pdf`) |
| **UCF101** | Academic research (sources cite `CC BY-NC 4.0`-like terms; YouTube source video copyrights) | Direct CRCV `.rar` download | Unknown unique people (`13,320` clips / `101` classes; `gXX` groups are video clusters) | `~6.5 GB` archive (`30–60 GB` unpacked frames) | Yes | **No verified person IDs** | Academic only |
| **Kinetics-400 / 700-2020** | Non-commercial research annotations; YouTube creator copyrights | CVDF / AWS / YouTube URL extraction | Unlabeled actors (`~300k` K400 / `~650k` K700 clips) | `~436 GB` K400 / `~867 GB` K700 | **No** | **No** | No video redistribution |
| **Penn Action** | Academic/non-commercial research | Direct UPenn `.tar.gz` | Unlabeled (`2,326` clips / `15` classes) | `~3.01 GB` | Yes | **No** | Academic only |
| **Human3.6M** | Strict academic EULA (non-commercial) | Account registration + EULA approval | `11` professional actors (`15` actions) | `100+ GB` full (`8–40 GB` subsets) | Full: borderline/no | Yes | Prohibited |

> **Original MMASD RGB Video Access Procedure:** Original raw RGB videos of children with ASD are **explicitly NOT distributed** by the authors for child-privacy protection (`arXiv:2306.08243`). Access to raw therapy videos would require formal institutional IRB/ethics approval and direct written negotiation/DUA with the University of Delaware dataset authors (Jicheng Li / Anjana Bhat / Roghayeh Leila Barmaki); **status: `BLOCKED` / not publicly available.**

---

## 3. Exact 11-Class Activity Compatibility Matrix

Source taxonomy extracted verbatim from `src/asdinsight/features/pose_activity_v2_experiment.py` (`MMASD_11_CLASSES`):

| MMASD Class | MMASD+ | NTU RGB+D 120 | Kinetics-400/700 | UCF101 | Penn Action | Toyota Smarthome | Human3.6M |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `arm_swing_as` | **Exact** *(same source)* | **Partial/Exact** (`A98 arm swings`) | Unavailable | Unavailable | Unavailable | Unavailable | Unavailable |
| `body_swing_bs` | **Exact** *(same source)* | Unavailable | Unavailable | Unavailable | Unavailable | Unavailable | Unavailable |
| `chest_expansion_ce` | **Exact** *(same source)* | Related only (`A97 arm circles`, `A104 stretch oneself`) | Related only (`stretching arm`) | Unavailable | Unavailable | Unavailable | Unavailable |
| `drumming_dr` | **Exact** *(same source)* | Unavailable | **Partial** (`playing drums` — drum kit ≠ lap drum) | **Partial** (`Drumming` — instruments) | Unavailable | Unavailable | Unavailable |
| `frog_pose_fg` | **Exact** *(same source)* | Unavailable | Unavailable | Unavailable | Unavailable | Unavailable | Unavailable |
| `maracas_forward_shaking_mfs` | **Exact** *(same source)* | Unavailable | Unavailable | Unavailable | Unavailable | Unavailable | Unavailable |
| `maracas_shaking_ms` | **Exact** *(same source)* | Unavailable | Unavailable | Unavailable | Unavailable | Unavailable | Unavailable |
| `sing_and_clap_sac` | **Exact** *(same source)* | **Partial** (`A10 clapping` — omits singing!) | **Partial** (`clapping` — omits singing!) | Unavailable *(HandClapping is not in standard 101)* | Unavailable | Unavailable | Unavailable |
| `squat_sq` | **Exact** *(same source)* | **Exact** (`A80 squat down`) | **Exact** (`squat`) | **Exact** (`BodyWeightSquats`) | **Exact** (`squats`) | Unavailable | Unavailable |
| `tree_pose_tr` | **Exact** *(same source)* | Unavailable | Unavailable | Unavailable | Unavailable | Unavailable | Unavailable |
| `twist_pose_tw` | **Exact** *(same source)* | Unavailable | Unavailable | Unavailable | Unavailable | Unavailable | Unavailable |
| **Exact Matches** | **11 / 11** *(derived skeleton only)* | `1–2 / 11` | `1 / 11` | `1 / 11` | `1 / 11` | `0 / 11` | `0 / 11` |

*No datasets were merged to manufacture 11-class coverage, ordinary clapping was NOT equated with `sing_and_clap_sac`, and instrument drum kits were NOT equated with therapy lap-drumming.*

---

## 4. Recommended Dataset Candidates (Ranked)

1. **MMASD+ (`pavanravva/Enhanced-MMASD`) — Rank #1 (Best Scientific Fit, Skeleton-Only):** Same University of Delaware research group as MMASD, covers **all 11 classes** with **MediaPipe 3D-Skeleton CSVs** + therapist/child filtering. **Caveats:** No raw RGB videos; NOT yet downloaded or inspected locally; exact root `LICENSE`, CSV schema (image-normalized vs. world-metric 3D, visibility flags, `(W, H)`, FPS, subject/session IDs), and redistribution permission must be verified first. Also shares the **same 32-child cohort** (not independent external validation!).
2. **NTU RGB+D 120 (`A10, A80, A98` subset) — Rank #2 (Limited-Scope Pretraining/Abstention Only):** Clean participant IDs (`106` subjects), academic access, strong for `squat_sq`/`arm_swing_as` research checks. Covers only `1–2` exact classes; RGB exceeds disk (`~260 GB`).
3. **Adult-Volunteer Consented RGB Pilot (Approach C) — Rank #1 for Independent Real-Video Validation:** Only route that produces genuine **live RGB → MediaPipe Pose 33** footage covering all 11 classes with true consent, unmirrored framing, known `30.00 fps` CFR, and independent adult participants.
4. **Penn Action / UCF101 / Kinetics / Toyota Smarthome / Human3.6M — Rejected for 11-Class Modeling:** Insufficient class overlap (`0–1/11` exact), missing verified participant IDs (Penn/UCF101/Kinetics), or excessive disk/copyright barriers (Kinetics/Human3.6M).

---

## 5. ROMP2D vs. MediaPipe Pose 33 Schema Comparison (Approach B1)

Verified directly from `src/asdinsight/features/pose_activity_v3.py`, `src/asdinsight/data/temporal_mmasd.py`, and `src/asdinsight/data/mediapipe_activity_dataset.py`:

| Property | MMASD `ROMP2D` (`temporal_mmasd.py`) | `MediaPipe Pose 33` (`mediapipe_activity_dataset.py`) | Compatibility Impact |
| --- | --- | --- | --- |
| **Native joint set** | `SMPL-24` projected 2D (`coordinates`) | BlazePose `33` landmarks (`x, y, z, visibility, presence`) | Requires explicit joint-subset mapping |
| **12 core limb joints** | `L/R_shoulder (16,17)`, `elbow (18,19)`, `wrist (20,21)`, `hip (1,2)`, `knee (4,5)`, `ankle (7,8)` | `L/R_shoulder (11,12)`, `elbow (13,14)`, `wrist (15,16)`, `hip (23,24)`, `knee (25,26)`, `ankle (27,28)` | **Strong 1:1 semantic match** (minor internal-vs-surface center bias remains) |
| **3 proxy-offset joints** | `head (15)`, `L/R_foot (10,11)` | `nose (0)`, `L/R_foot_index (31,32)` | **Systematic offset** — excluded from `common_pose_features_v1` |
| **Coordinate space** | Pixel/image coordinates (`y`-down) | Normalized `[0, 1]` (`y`-down) | **Mandatory `(W, H)` isotropic pixel scaling** before geometry |
| **Confidence / visibility** | None stored in `ROMP2D` | `visibility` & `presence` gated at `>= 0.50` | Different dropout/masking distributions |
| **Normalization** | Pelvis-midpoint center + clip `P75` 2D projected torso length | Identical pelvis-midpoint + clip `P75` 2D projected torso length | Matched mathematically |
| **Frame rate / timing** | Native FPS **unverified** (`25` vs `30 Hz`); resampled to `T=64` | Native video FPS stored; resampled to `T=64` | Any `Hz`/duration feature shifts between domains — removed in `COMMON-102` |
| **Tracking** | Multi-person heuristic (`_select_tracked_person_index`) | Single-person BlazePose detector | Child/therapist ID-switch risk absent in single-person video |
| **Domain-specific extras** | `raw_length`, `is_oblique_view`, `valid_mask` | `scale_value_px`, `face/iris/audio` in web app | **Excluded** from `COMMON-102` |

---

## 6. Common Representation Feasibility (`common_pose_features_v1`) (Approach B2)

Implemented in isolated module `src/asdinsight/features/common_pose_features.py` (**existing `ROMP2D`, `MediaPipe`, and `255`-feature pipelines remain completely untouched**):

- **12 high-fidelity shared joints only** (`head/nose` and `foot/foot_index` strictly excluded).
- **`102` strictly dimensionless, translation-invariant, uniform-scale-invariant, time-normalized (`T=64`) features:**
  - Group 1 (`30`): `6` core interior joint angles (`L/R_elbow`, `L/R_knee`, `L/R_hip`, `deg/180`) × `mean, std, p10, p90, range`.
  - Group 2 (`27`): bilateral angle asymmetry & L/R-pooled means (`6`), `sh/hip` width ratio (`2`), normalized trunk inclination (`2`), inter-wrist distances (`5`), wrist-vs-shoulder height (`5`), wrist vertical diff (`2`), stance width (`2`), ankle asymmetry (`1`), pelvis-ankle height (`2`).
  - Group 3 (`24`): `8` dynamic limb joint speeds on `T=64` step grid × `mean, std, p90`.
  - Group 4 (`9`): bilateral velocity/speed correlations & clap/drum pulse kinematics (`zcr`, `crest_factor`, `inter_wrist_vel_std`, `inter_wrist_dist_range`).
  - Group 5 (`6`): dimensionless energy ratios (upper/total, wrist/upper, H/V wrist speed ratio, mirror-invariant wrist energy asymmetry) & shoulder-mid sway relative to pelvis (`x`, `y`).
  - Group 6 (`6`): FPS-independent normalized periodicity (cycles per clip & spectral peak ratio on `T=64` grid).
- **Numerical bugs caught & fixed during Task 19 development:**
  1. Interleaved Group-2 feature name ordering fixed to match insertion order.
  2. `_safe_corr` variance floor raised from `1e-8` to `1e-4` torso-units/step to reject `float32` rounding dust on stationary joints (prevented spurious `~0.85–0.93` correlations!).
  3. Caught & fixed a NumPy fancy-indexing axis-reordering bug in `task19_common_feature_benchmark.py` (`coords15[i, :, idx12, :]` → `(12, 64, 2)`); switched to `adapt_romp2d_canonical15_to_common12(coords15[i], mask15[i])` and added a strict `(L, 12, 2)` runtime shape guard inside `common_pose_features.py`.

---

## 7. Synthetic Compatibility Verification Results (Approach B3)

Executed in `tests/test_common_pose_features.py` (**ALL SYNTHETIC FIXTURES — establishes software/mathematical parity ONLY, NOT real-world equivalence!**):

- `test_shared_12_joint_mapping_parity_excludes_head_and_feet` — **PASS**
- `test_romp2d_and_mediapipe_adapters_exact_schema_and_value_parity` — **PASS** (`102/102` matching names & values within `1e-4`)
- `test_translation_uniform_scale_and_aspect_ratio_invariance` — **PASS** (`+dx/+dy`, `1.85×` scale, and `1920×1080` vs `720×1280` MediaPipe inputs)
- `test_mirror_invariance_of_symmetric_features_and_temporal_consistency` — **PASS** (`L/R` mirror invariance on symmetric features; `30` vs `60` frames harmonic consistency)
- `test_missing_landmarks_and_scale_unreliable_rejection` — **PASS** (2-frame gap interpolated; collapsed hips → `scale_unreliable`; 5 frames → `too_few_frames`)
- **Result:** **`5/5` passed in `3.11s`.**

---

## 8. Offline Source-Domain Information-Retention Benchmark (Approach B4)

Evaluated on `MMASD ROMP2D` (`1,693` clips, `32` participants, `11` classes) across the **exact Task 17 controlled 5 distinct 3-fold `StratifiedGroupKFold` partitions (`[11, 29, 47, 73, 101]`, mean Jaccard `0.6932`)** using identical SVM configuration (`VarianceThreshold → StandardScaler → SVC(rbf)` w/ sqrt-tempered `cw_power=0.5`, nested `C/gamma` strictly inside train folds):

| Metric | **`COMMON-102`** *(12 shared joints, dimensionless, FPS-free)* | `FULL-255` *(Task 18 ROMP2D-specific)* | `Δ (COMMON − FULL)` |
| --- | :---: | :---: | :---: |
| **Dimensionality (`kept_dims`)** | **`102.0`** (`−60%`) | `240.0` / `255` | `−138.0` |
| **Mean unavailable features** | **`0.00`** | — | — |
| **Macro-F1** | **`0.7943 ± 0.0106`** | `0.7957 ± 0.0076` | **`−0.0014`** *(CI `[−0.0175, +0.0197]`, `P>0=0.458`)* |
| **Balanced Accuracy** | **`0.7848 ± 0.0085`** | `0.7812 ± 0.0073` | **`+0.0036`** *(CI `[−0.0092, +0.0206]`)* |
| **Weighted-F1 / Accuracy** | **`0.8108` / `0.8135`** | `0.8092` / `0.8110` | `+0.0016` / `+0.0025` |
| **Train Macro-F1** | `0.9528` | `0.9765` | `−0.0237` |
| **Generalization Gap** | **`0.1585 ± 0.0176`** | `0.1808 ± 0.0088` | **`−0.0223`** *(lowest gap in ASDInsight!)* |
| **`sing_and_clap_sac` P / R / F1** | `.596 / .441 / .505` | `.607 / .504 / .550` | `−0.0453` *(CI `[−0.1092, +0.0402]`)* |
| **`dr→sac` / `s→d`** | **`33.2`** / `57.0` | `36.6` / `50.0` | **`−3.4`** / `+7.0` |
| **Participant Acc (`N=32`)** | **`0.7997 ± 0.1636`** *(min `.113`, max `.987`)* | `0.7971 ± 0.1646` *(min `.093`, max `.985`)* | `+0.0026` |
| **Fit / Infer Time** | **`0.11s` / `0.1159s`** | `0.15s` / `0.1585s` | `−27%` / `−27%` |

- **Per-class F1 (`COMMON-102` vs. `FULL-255`):** `tree_pose_tr` **`+0.0373`** (`0.8973`), `body_swing_bs` **`+0.0165`** (`0.7673`), `frog_pose_fg` **`+0.0136`** (`0.8553`), `maracas_forward_shaking_mfs` **`+0.0092`** (`0.8301`), `arm_swing_as` **`+0.0090`** (`0.8638`), `drumming_dr` **`+0.0087`** (`0.8536`), `maracas_shaking_ms` **`+0.0049`** (`0.8066`); slight drops on `chest_expansion_ce` `−0.0047` (`0.8406`), `twist_pose_tw` `−0.0310` (`0.8402`), `squat_sq` `−0.0336` (`0.6771`, lost foot/ankle angle), and `sing_and_clap_sac` `−0.0453` (`0.5049`, lost `wrist_dist_to_head_y`).
- **Interpretation:** Removing domain-specific extras retained **`99.8%` of source-domain Macro-F1** while cutting overfitting (`0.1808 → 0.1585`) and `dr→sac` false positives (`36.6 → 33.2`). **This is a source-domain feasibility win ONLY — real target-domain MediaPipe validation is still required before removing any compatibility guard!**

---

## 9. Domain Adaptation Feasibility (Approach B5)

| Method | Minimum Target-Domain Data Required | Current Status |
| --- | --- | --- |
| **Shared invariant features (`common_pose_features_v1`)** | `0` for design; `≥ 12` unseen labeled participants for **validation** | Source-domain verified (`0.7943`); **target-domain validation BLOCKED** |
| **CORAL / covariance alignment** | `~200–500` unlabeled target clips across all `11` classes + held-out labeled participants for test | Not executed (no real target data; unlabeled alignment alone cannot prove accuracy) |
| **Paired cross-estimator calibration (ROMP2D ↔ MediaPipe)** | Same clips processed by both estimators (**MMASD+!**) — verify exact clip ID pairing | **HIGHEST-VALUE NEXT CHECK** once MMASD+ `LICENSE` & schema are verified |
| **Target-domain fine-tuning / native MediaPipe training** | `N ≥ 12–16` consented adults (`264–352` clips) for pilot; `N ≥ 40–60+` for reliable generalization | **BLOCKED** pending `D-01–D-10` & recordings |

---

## 10. Authorized Target-Domain Data Availability (Section 4)

- **Local raw RGB videos:** **`0`** across all 5 `data/raw/` directories.
- **Section 4 ingestion pilot:** **NOT executed** (no authorized RGB video dataset available locally; MMASD+ requires license/schema verification & user authorization prior to downloading).
- **No paid services, no unauthorized scraping, and no synthetic target-domain training samples used.**

---

## 11. Adult-Volunteer Pilot Prerequisites & Sample-Size Review (Approach C)

Reviewed existing Tasks 5A–7 infrastructure (`mediapipe_activity_dataset.py`, `task6_institutional_approval_checklist.md`, `task6_pilot_recording_checklist.md`, `task7_supervisor_decision_register.md`, `task7_protocol_freeze_checklist.md`):
- **All `10` governance decisions (`D-01–D-10`) remain `PENDING`** — ethics pathway, `N=12` vs `N=16`, separate pilot QA duration (`6–8 s`) & pose coverage (`≥ 0.90`), unmirrored rear camera, prop standardization (`maracas_*` & `drumming_dr`), encrypted offline storage, retention/deletion deadline, and skeleton-only render opt-in.
- **Sample-size sufficiency distinction:**
  - **`N = 12–16` adults (`2` trials × `11` classes = `264–352` clips):** Sufficient for **technical feasibility testing** (landmark coverage, jitter floor, failure modes, and rough `3–4`-fold participant-grouped CI `±0.08–0.15` Macro-F1).
  - **Reliable generalization / app integration:** Requires a substantially larger, diverse multi-session cohort (`~40–60+` participants) with varied cameras, clothing, lighting, and body proportions + separate external test cohort.

---

## 12. Remaining Blockers & Section 6 Approach Classification

| Approach | Classification | Rationale |
| --- | :---: | --- |
| **A1 — Original MMASD raw RGB videos** | **`BLOCKED`** | Not publicly distributed for child-privacy protection (`arXiv:2306.08243`). |
| **A1+ — MMASD+ MediaPipe 3D-Skeleton CSVs** | **`FEASIBLE WITH AUTHORIZED DATA ACCESS`** | Same lab, exact 11 classes, paired w/ ROMP2D — pending root `LICENSE`, CSV schema & download authorization. |
| **A2 — Public RGB datasets (`NTU-120` subset)** | **`FEASIBLE FOR LIMITED-SCOPE RESEARCH`** | `1–2/11` exact classes (`squat`, `arm_swing`); NOT a substitute for 11-class MMASD. |
| **A2 — `UCF101 / Kinetics / Penn / Toyota / H3.6M`** | **`NOT SCIENTIFICALLY APPROPRIATE`** | `0–1/11` overlap, missing verified person IDs, or disk/license blockers. |
| **B — `common_pose_features_v1` (shared invariant)** | **`EXPERIMENTAL AND REQUIRES TARGET-DOMAIN VALIDATION`** | Source-domain `0.7943` (gap `0.1585`), synthetic `5/5` pass — zero real MediaPipe test data yet. |
| **C — Consented adult-volunteer RGB pilot** | **`FEASIBLE WITH AUTHORIZED DATA ACCESS`** *(currently `BLOCKED` on `D-01–D-10`)* | Complete Task 5A–7 pipeline ready; awaiting ethics/supervisor sign-off & recordings. |
| **Existing non-predictive video analysis (`v0.4.0`)** | **`FEASIBLE NOW`** | Verified, authenticated, `model_loaded: false`, safe for academic demonstration. |

---

## 13. Recommended Task 20 Implementation Route

1. **Primary Low-Cost Technical Path (Skeleton-Domain Unblock):** With user authorization, inspect **MMASD+ (`pavanravva/Enhanced-MMASD`)** root `LICENSE` and a small sample of its **MediaPipe 3D-Skeleton CSVs** (no blind bulk download):
   - Verify whether coordinates are image-normalized `[0, 1]`, pixel, or world-metric 3D, whether visibility flags & `(W, H)` exist, and whether clips pair `1:1` with existing `MMASD ROMP2D` participants/clips.
   - If compatible & permitted, build a **read-only paired adapter** (`romp2d` vs `mediapipe_csv`) to run **the first genuine paired cross-estimator test** of `common_pose_features_v1` AND train an **isolated MediaPipe-skeleton baseline** (strictly keeping `model_loaded: false` and acknowledging same-32-child-cohort limitation!).
2. **Parallel Governance Path (Real-Video Unblock):** Submit `docs/research/task7_supervisor_decision_register.md` (`D-01–D-10`) to the research supervisor to unlock the consented adult-volunteer RGB pilot (`N=16` recommended for clean `4-fold` CV).
3. **Live Video App Route:** Keep `video_upload` prediction **blocked (`HTTP 422`)** and `model_loaded: false` until real target-domain MediaPipe RGB clips from held-out unseen participants pass quantitative evaluation.

---

## 14. Automated Test Results

- **Focused tests (`test_common_pose_features.py`, `test_mediapipe_activity_dataset.py`, `test_research_activity.py` incl. domain compatibility guard regression tests):** **`26/26` passed** (`FOCUSED_EXIT=0`).
- **Full `pytest` suite:** **`197/197` passed**, `0` failed (`FULL_EXIT=0`; `2` pre-existing `fastapi`/`starlette` deprecation warnings).
- **`pip check`:** `No broken requirements found.`
- **`node --check src\asdinsight\web\static\app.js`:** `NODE_EXIT=0`.

---

## 15. Protected Artifact Integrity

- `v1` SHA-256 (`research_model.joblib`): **`MATCH`** (`855C67CF5DC2457FD3D8CACECBFA8DD068798A9CAA47458F933B2143F782F4B5`)
- Task 4 checksums: **`45 / 45`**
- Stage 14D candidate SHA-256: **`MATCH`** (`e8a202c6d123bf7fe4033229200990d0359fd28507199f4e0ba11be4c790efb7`)
- Task 17 checksums: **`4 / 4`**
- Task 18 checksums: **`2 / 2`**
- Task 19 checksums: **`1 / 1`**
- `GET /api/v1/health`: HTTP **`200`** (`model_loaded: False`, `model_version: None`, `ephemeral_only: True`)
- `pip check`: `No broken requirements found.`
- `node --check src\asdinsight\web\static\app.js`: `NODE_EXIT=0`

---

## 16. Files Created & Modified

- **Created:**
  - `src/asdinsight/features/common_pose_features.py`
  - `tests/test_common_pose_features.py`
  - `src/asdinsight/models/task19_common_feature_benchmark.py`
  - `docs/research/task19_mediapipe_compatibility_feasibility_report.md`
- **Modified:**
  - `docs/research/backend_completion_progress.json` (added Stage `"19"` entry)
- **Local git-ignored outputs:**
  - `artifacts/models/research_mmasd_task19_common_v1/` (`task19_common_feature_benchmark.json`, `checksums_sha256.json`)

---

## 17. Proposed Git Checkpoint (NOT Executed)

```powershell
git add src/asdinsight/features/common_pose_features.py tests/test_common_pose_features.py src/asdinsight/models/task19_common_feature_benchmark.py docs/research/task19_mediapipe_compatibility_feasibility_report.md docs/research/backend_completion_progress.json
git commit -m "feat: add cross-domain common12 pose features and Task 19 MediaPipe feasibility report"
git push origin main
```

*(No automatic commit/push and no Task 20 training started.)*
