# ASDInsight — Task 6: Supervisor Review Package (Proposed Adult-Volunteer Pilot)

> **Governance Notice:** `PROPOSED RESEARCH PACKAGE — NOT APPROVED FOR RECRUITMENT OR RECORDING.`
> This package is documentation and readiness preparation only. It does **NOT** authorize participant recruitment, video recording, or clinical use. No institutional approvals, participants, recordings, or real-person MediaPipe results are claimed.
> **Scope Notice:** This proposed pilot evaluates **non-clinical adult motor-activity recognition** across 11 activity classes inherited from the MMASD taxonomy. It is **NOT** an autism dataset, and it makes **no** autism diagnosis, screening, severity prediction, or clinical claims.

---

## Status Classification Legend

Throughout this package, every statement is tagged by actual project status:
- **`[COMPLETED IMPLEMENTATION]`** — Source code exists in the repository.
- **`[SYNTHETIC-TEST VERIFIED]`** — Verified by automated tests using synthetic/mocked fixtures only (`pytest` passing).
- **`[PROPOSED PROCEDURE]`** — Recommended protocol awaiting supervisor and institutional approval.
- **`[NOT YET PERFORMED]`** — Work requiring future ethics approval, authorized footage, or separate authorization.

---

## 1. Project Title & Research Objective

- **Working Title:** *Participant-Independent 11-Class Motor Activity Recognition from MediaPipe Pose 33 Sequences: A Non-Clinical Adult-Volunteer Technical Pilot (ASDInsight)*
- **Objective (`[PROPOSED PROCEDURE]`):** Collect a small, consented, ethically approved adult-volunteer RGB video dataset covering 11 structured motor-activity classes, extract native **MediaPipe Pose 33** sequences using the existing hardened Task 5A–5E pipeline, and evaluate compact participant-independent motor activity recognition models.

---

## 2. Background & Motivation

- **Existing offline benchmark (`[COMPLETED IMPLEMENTATION]`):** ASDInsight currently includes isolated, non-diagnostic research benchmarks on derived MMASD ROMP2D skeletons (`1,693` clips, `32` participants, `11` classes), culminating in Task 4 (`svm_rbf` Macro-F1 `0.7821`, `random_forest` `0.7773`, `temporal_cnn` `0.7407`, `gru_sequence` `0.7206` on 3-fold participant-grouped CV — all exploratory on reused data, with systematic `sing_and_clap_sac ↔ drumming_dr` confusion).
- **Why ROMP2D cannot be reused for MediaPipe (`[COMPLETED IMPLEMENTATION]`):**
  - Original MMASD/MMASD+ raw RGB videos are **intentionally withheld** upstream to protect child privacy (`arXiv:2306.08243`, `arXiv:2408.15077`).
  - No single public video dataset identified in Task 5B covers all 11 MMASD classes with full-body views, participant IDs, and suitable licensing (stitching multiple datasets causes severe source-dataset confounding).
  - ROMP2D (SMPL-24 pixels, no confidence channel, unverified native FPS) and MediaPipe Pose 33 (normalized `[0, 1]` coordinates with `visibility`/`presence`, different foot/head joint definitions) are **not interchangeable**.
- **Current app status (`[COMPLETED IMPLEMENTATION]`):** The `v0.4.0` web application runs video QA, behavioral indicator extraction, and report generation while keeping diagnostic classification **disabled** (`model_loaded=false`, `model_version=null`).

---

## 3. Research Questions (`[PROPOSED PROCEDURE]`)

1. **RQ1 (Extraction Reliability):** What sequence completion rate, per-joint visibility/dropout rate, and failed-detection rate does MediaPipe Pose 33 achieve across the 11 activities at `1280×720`, `30.00 fps` CFR?
2. **RQ2 (MediaPipe-Native Classification):** Under participant-independent grouped CV (`StratifiedGroupKFold`, `groups=subject_id`), how well do compact classical and neural sequence baselines distinguish all 11 classes from the `83`-dimensional `mediapipe_pose33_activity_v1` representation?
3. **RQ3 (Viewpoint Sensitivity):** How do dropout rates and classification metrics differ between frontal (`0°`) and mild oblique (`~30°–45°`) views?
4. **RQ4 (Hard-Pair Separability):** Does MediaPipe Pose 33 still exhibit strong confusion between `sing_and_clap_sac` and `drumming_dr` when both are performed from the same seated position?
5. **RQ5 (Pilot Sufficiency):** Is `N = 12–16` adequate to quantify fold/participant variance, or is a larger cohort warranted?

---

## 4. Dataset & Feature Extraction Methodology

- **Schema (`[COMPLETED IMPLEMENTATION]` / `[SYNTHETIC-TEST VERIFIED]`):** `mediapipe_pose33_activity_v1` implemented in `src/asdinsight/data/mediapipe_activity_dataset.py` (tested in `tests/test_mediapipe_activity_dataset.py`, `7/7` passing; full repository suite `180/180` passing as of Task 5E).
- **11 motor activity classes (taxonomy inherited from MMASD; non-clinical):** `arm_swing_as`, `body_swing_bs`, `chest_expansion_ce`, `drumming_dr`, `frog_pose_fg`, `maracas_forward_shaking_mfs`, `maracas_shaking_ms`, `sing_and_clap_sac`, `squat_sq`, `tree_pose_tr`, `twist_pose_tw`.
- **Native MediaPipe 15-landmark modeling subset** (full 33 landmarks also preserved in raw intermediate structure):
  - `nose (0)`, `left/right_shoulder (11/12)`, `left/right_elbow (13/14)`, `left/right_wrist (15/16)`, `left/right_hip (23/24)`, `left/right_knee (25/26)`, `left/right_ankle (27/28)`, `left/right_foot_index (31/32)`.
- **Shared preprocessing (identical for training and future inference; `[COMPLETED IMPLEMENTATION]`):**
  1. Decode at **native container FPS** (bypassing `v0.4.0`'s `15 Hz` un-anti-aliased pre-sampler).
  2. Filter by `visibility ≥ 0.50` and `presence ≥ 0.50` (`NaN` + binary mask `0.0`; never fabricates missing joints).
  3. Apply mandatory **isotropic pixel scaling** (`x*W`, `y*H`) before any geometric/velocity computation (verified invariant across `16:9`, `4:3`, `9:16`, and `1:1`).
  4. Center on pelvis midpoint (`mid(23, 24)`) and scale by clip P75 2D projected torso length (`mid(11, 12) → mid(23, 24)`).
  5. Short-gap interpolation (`≤ 3` frames) and masked resampling to fixed `target_length = 64` frames.
- **83-dimensional temporal feature vector (`(64, 83)` `float32`):**
  - `30` normalized coordinates (`15 × 2`: x, y)
  - `15` binary validity masks (`15`)
  - `8` normalized interior joint angles (`angle_deg / 180.0`: L/R knee, hip, ankle via `foot_index`, elbow)
  - `30` step-indexed frame-to-frame velocities (`15 × 2`, zeroed across invalid neighbors)
- **Pipeline hardening (`[SYNTHETIC-TEST VERIFIED]`):** Rejects empty/whitespace `clip_id`, `subject_id`, `session_id`, unknown `activity_label`, missing `consent_verified`, and `NaN`/`Inf`/`≤ 0` FPS **before** frame decoding; uses basename-only safe rejection logs; outputs `allow_pickle=False` `.npz` + SHA-256 checksums.
- **Real-person extraction (`[NOT YET PERFORMED]`):** `0` authorized videos exist locally; zero real-person MediaPipe metrics have been measured.

---

## 5. Proposed Participant Recruitment & Recording Protocol (`[PROPOSED PROCEDURE]`)

- **Cohort:** `N = 12–16` healthy consenting **adults aged 18+ only**. **No children, no clinical participants, no autism status collected.**
- **Trials:** **2 trials per activity** (`22` activity clips per participant; `264–352` clips total, plus `2` optional `5 s` static stillness calibration clips).
  - `T01`: Frontal (`0°`), `6–8 s` (`180–240` frames @ `30.00 fps` CFR).
  - `T02`: Mild oblique (`~30°–45°`, alternating left/right across participants), `6–8 s`.
- **Capture spec:** Fixed tripod, `1280×720` (16:9), **`30.00 fps` CFR**, H.264 `.mp4`, full-body head-to-toe with `≥ 15%` margin, plain wall background, strictly **1 person in frame**, even diffuse lighting, **audio disabled/stripped**, selfie-mirroring **disabled**.
- **Safety:** Flat non-slip mat for floor/balance tasks; modified comfortable depth for `frog_pose_fg`; optional out-of-frame support nearby for `tree_pose_tr`; right to skip any activity or stop immediately.
- **Details:** Complete activity instructions and operational checklist are in `docs/research_planning/task5c_adult_motor_activity_protocol.md` and `docs/research/task6_pilot_recording_checklist.md`.

---

## 6. Consent & Privacy Safeguards (`[PROPOSED PROCEDURE]`)

*(Not yet institutionally approved; official template must come from the institution.)*
- Written informed consent required before any recording; explicit non-clinical description.
- Clear disclosure of identifiable full-body video recording, absence of audio, strictly offline local MediaPipe processing, zero cloud/API upload, retention window, optional opt-in permissions (anonymized landmarks / skeleton-only thesis figures), and withdrawal/deletion rights.
- Programmatic consent gate in Task 5A (`consent_verified=true` required per manifest row).

---

## 7. Data Storage, Pseudonymization & Deletion Procedures (`[PROPOSED PROCEDURE]`)

- **Pseudonymization:** Sequential IDs `AP01..AP16`, session IDs `S01`, clip IDs `<act>_<APxx>_<Sxx>_<view>_<trial>`.
- **Physical separation:**
  1. Signed consent forms & `APxx ↔ Name` key: locked cabinet or separate encrypted institutional volume (never inside repo).
  2. Raw `.mp4` videos (audio stripped): `.gitignore`d local encrypted directory (`data/raw/adult_pilot/videos/`, outside cloud sync folders like OneDrive/Google Drive). Confirmed ignored by `.gitignore` (`/data/`, `*.mp4`, `artifacts/*`).
  3. Derived `.npz` landmarks & metadata: separate directory (`artifacts/datasets/mediapipe_adult_pilot_v1/`), containing pseudonymous IDs only and zero raw video files.
- **Deletion:** Raw videos deleted promptly after verified extraction and SHA-256 checksum verification (or within the exact window approved by ethics), including synchronized purge of any temporary encrypted backups. Audit log records deletion date without PII.

---

## 8. Proposed Participant-Grouped Model Evaluation (`[NOT YET PERFORMED]`)

- **CV design:** `StratifiedGroupKFold(n_splits=3` for `N=12`, or `4` for `N=16`, `groups=subject_id)` — zero participant/session leakage; all 11 classes represented in every train and validation fold.
- **Leakage prevention:** All learned preprocessing (imputation, scaling), hyperparameter tuning (inner grouped CV), training-only augmentation, and neural early-stopping splits fitted **strictly inside outer training participants only**.
- **Models:** `DummyClassifier` baselines, `LogisticRegression`, `SVC(rbf, probability=False)`, `RandomForest`, `HistGradientBoosting`, compact `NumpyGRUClassifier`, compact `NumpyTemporalCNNClassifier`.
- **Metrics:** Macro-F1 (primary), Balanced Accuracy, per-class P/R/F1, confusion matrix, `sing_and_clap_sac ↔ drumming_dr` breakdown, train-to-OOF gap, fold mean ± std, participant-level accuracy distribution, and frontal vs. oblique viewpoint stratification.
- **Non-merging rule:** Do **not** merge adult MediaPipe data with child MMASD ROMP2D data without a separate domain-adaptation design.

---

## 9. Known Technical Limitations

1. **Small pilot sample (`N = 12–16`):** Wide participant-clustered confidence intervals (`±0.08–0.15` Macro-F1) and sensitivity to individual movement style.
2. **Adult-vs-child & studio-vs-naturalistic gap:** Adult body proportions and controlled tripod scenes do not generalize to children or clinical settings.
3. **Single-person detector limitation:** MediaPipe Pose 33 has no multi-person ID tracking selector; background people invalidate clips.
4. **2D projected torso scaling:** `clip_fullbody_torso_p75` is sensitive to camera elevation, lateral tilt, and deep forward bending/crouching (e.g., `frog_pose_fg`).
5. **No paired MMASD ground truth:** Raw MMASD videos are unavailable, so same-video ROMP2D-vs-MediaPipe comparison remains impossible on MMASD.
6. **Hardware/codec VFR risk:** Smartphones may silently switch to variable frame rate in low light; CFR must be verified prior to extraction.
7. **Unverified real-world landmark noise:** Jitter floor and floor-pose occlusion rates remain unknown until authorized footage is collected.
8. **Current app QA duration mismatch:** `configs/default.yaml` sets `min_duration_sec: 10.0` for the web app, whereas proposed pilot clips are `6–8 s` (compatible with Task 5A's `min_raw_frames: 10`, *not* with the web app's default `10 s` QA gate without explicit pilot-only config).

---

## 10. Expected Outcomes & Research Contributions (`[NOT YET PERFORMED]`)

- A legally obtained, consented, well-documented **adult** MediaPipe Pose 33 motor-activity pilot dataset and reproducible extraction benchmark.
- Empirical measurement of MediaPipe Pose 33 dropout, jitter floor, and viewpoint sensitivity across 11 structured motor tasks.
- Fair, leak-free participant-independent comparison of classical vs. compact sequence models on **MediaPipe-native** features.
- Quantitative evidence on whether the pilot warrants cohort expansion, protocol refinement, or further research on hard activity pairs (`sing_and_clap_sac` vs `drumming_dr`).

---

## 11. Questions Requiring Supervisor or Institutional Approval

1. Ethics pathway (exempt / expedited / full IRB review) and official institutional consent template.
2. Target sample size (`N = 12` vs `N = 16`) and whether a `3rd` frontal trial or static stillness clips should be included.
3. Prop standardization: physical lightweight shakers vs. empty-hand mimic for `maracas_*`; thigh tap vs. low flat table/pad for `drumming_dr`.
4. Exact approved storage location (encrypted laptop vs. institutional server) and raw-video deletion deadline.
5. Permission for anonymized skeleton-only visualizations (never raw video) in thesis/publications/portfolio.
6. Premises, tripod/camera equipment, and safety sign-off for floor/balance poses.
7. Confirmation of non-clinical framing across all recruitment flyers and participant handouts.

---

*Related documents: `docs/research/task6_institutional_approval_checklist.md`, `docs/research/task6_pilot_recording_checklist.md`, `docs/research_planning/task5c_adult_motor_activity_protocol.md`, `docs/mediapipe_validation_protocol.md`.*
