# ASDInsight — Task 5C: Adult-Volunteer Motor Activity Recognition Research Protocol

> **Document Status:** `PROPOSED PROTOCOL — NOT YET APPROVED FOR RECRUITMENT OR RECORDING`
> **Approval Notice:** This document does **NOT** constitute institutional ethics approval, IRB/REC exemption, or legal compliance. No participants have been recruited, no videos have been recorded, and no signed consent forms exist. All procedures below are **proposed** procedures requiring formal supervisor and institutional review before execution.
> **Scope Notice:** This proposed dataset is a **non-clinical adult motor-activity dataset** — it is **NOT** an autism dataset and involves **no** autism diagnosis, screening, severity prediction, or clinical claims.

---

## 1. Research Objectives & Clearly Defined Research Questions

### Primary Objective
To establish a small, consented, ethically governed **adult-volunteer video dataset** covering the 11 structured motor activity classes inherited from the MMASD taxonomy, enabling end-to-end offline extraction of native **MediaPipe Pose 33** sequences via the existing Task 5A pipeline (`src/asdinsight/data/mediapipe_activity_dataset.py`) and participant-independent evaluation of motor activity recognition models.

### Research Questions
- **RQ1 (Pipeline Reliability):** What clip-level extraction success rate (`%` valid sequences), per-joint visibility/dropout rate, and failed-detection rate does MediaPipe Pose 33 (`pose_model_complexity=1`, native `30 fps` CFR, `min_visibility=0.50`, `min_presence=0.50`) achieve across all 11 scripted motor activities in controlled indoor recordings?
- **RQ2 (Within-Cohort Generalization):** Using participant-independent grouped cross-validation (`StratifiedGroupKFold`, `groups=subject_id`), how accurately do compact classical and sequence models (Logistic Regression, SVM-RBF, Random Forest, HistGradientBoosting, GRU, Temporal 1D-CNN) recognize all 11 activities from **MediaPipe-native** features (`mediapipe_pose33_activity_v1`)?
- **RQ3 (Viewpoint Sensitivity):** How does recognition performance and landmark dropout change between frontal (`0°`) and mild oblique (`~30°–45°`) camera viewpoints?
- **RQ4 (Hard-Pair Separability):** With MediaPipe Pose 33 (which includes hand-index/pinky/thumb and heel/foot-index cues not present in ROMP2D), does confusion persist between `sing_and_clap_sac` and `drumming_dr`?
- **RQ5 (Pilot Sufficiency):** Are `12–16` adult volunteers sufficient to bound fold-to-fold and participant-level variance tightly enough to justify expanding recruitment or modifying the capture protocol?

---

## 2. Participant Recruitment & Inclusion / Exclusion Criteria *(Proposed)*

*(Do NOT begin recruitment until written institutional approval/exemption is issued.)*

### Proposed Sample Target
- **Target cohort:** `N = 12–16` healthy adult volunteers recruited via institutional noticeboards or voluntary peer channels (zero coercion; no academic grade dependency or mandatory participation).
- **Optional diversity target:** Aim for varied height, build, and clothing colors (avoiding baggy clothing that obscures hips/knees) to prevent trivial visual confounding.

### Inclusion Criteria
- Aged **18 years or older** at the time of recording.
- Able to read, understand, and voluntarily sign the institutionally approved informed-consent document in English (or an approved translated version).
- Able to comfortably stand, squat, balance briefly on one foot (`tree_pose_tr`), sit on a chair/floor mat, and raise/swing both arms without pain or assistive restriction.

### Exclusion Criteria
- Minors (under 18 years of age).
- Any self-reported injury, acute musculoskeletal pain, dizziness, balance impairment, or medical condition making scripted movements unsafe (no medical diagnosis data is collected or recorded — participants simply self-screen out).
- Inability or unwillingness to consent to local video recording and offline pose-landmark extraction.
- Direct reporting or grading relationship with the primary investigator (unless institutional ethics explicitly authorizes a mitigation mechanism).

### Safety & Rest Rules
- Perform floor/balance poses (`frog_pose_fg`, `tree_pose_tr`, `squat_sq`) on a flat, non-slip mat with an open clear space (`≥ 2 m × 2 m`).
- Participants may skip any activity or stop immediately at any time without penalty or explanation.

---

## 3. Standardized Activity Instructions (All 11 MMASD-Derived Classes)

Each trial lasts **`6–8 seconds`** (`180–240` frames at `30.00 fps` CFR), starting from a neutral ready stance/seat for `~0.5 s` before movement. Use the exact canonical taxonomy keys below:

| # | Class Key | Starting Position | Consistent Execution Instruction | Key Safety / Consistency Notes |
| ---: | --- | --- | --- | --- |
| 1 | `arm_swing_as` | Standing, feet hip-width, arms relaxed at sides | Swing both arms smoothly forward and backward (or side-to-side consistently per session script) at a steady comfortable rhythm (`~0.8–1.5 Hz`). | Keep torso upright; do not walk out of frame. |
| 2 | `body_swing_bs` | Standing, feet slightly wider than shoulders | Gently shift body weight left and right, swaying torso and shoulders rhythmically side-to-side (`~0.5–1.0 Hz`) while feet remain planted. | Avoid stepping laterally out of frame. |
| 3 | `chest_expansion_ce` | Standing upright, hands meeting in front of chest | Open both arms wide horizontally outward to shoulder height (expanding chest), then return smoothly to center; repeat steadily (`~0.5–0.8 Hz`). | Keep elbows slightly soft; full wingspan inside frame margins. |
| 4 | `drumming_dr` | Seated on a stable stool/chair facing camera | Mimic steady drumming by alternating left/right wrists tapping gently on thighs or a low flat table/pad (`~1.5–2.5 Hz`). | Keep knees and ankles visible (avoid solid desk blocking lower body). |
| 5 | `frog_pose_fg` | On non-slip floor mat, knees wide | Hold a comfortable modified deep-squat / frog crouch (hips lowered between wide knees, torso leaning slightly forward, hands resting near mat). | Allow shallow comfortable depth; never force knee/hip discomfort. Stop if painful. |
| 6 | `maracas_forward_shaking_mfs` | Standing, holding two lightweight safe shakers (or closed fists) | Extend forearms forward at chest height and shake steadily forward-and-back (`~2–3 Hz`) with moderate amplitude. | Use standardized lightweight props (or empty-hand mimic consistently across cohort). |
| 7 | `maracas_shaking_ms` | Standing, holding two lightweight safe shakers | Shake both hands briskly side-to-side/up-and-down near shoulder/chest level (`~2–3 Hz`). | Clearly differentiate lateral/vertical shaking from `mfs` forward motion. |
| 8 | `sing_and_clap_sac` | Seated on a stable stool/chair facing camera | Clap both hands rhythmically in front of chest/chin (`~1.0–2.0 Hz`) with mild natural head/torso nod *(do NOT record audio)*. | Use the same stool/height as `drumming_dr` so the model must learn arm motion rather than seat height! |
| 9 | `squat_sq` | Standing, feet shoulder-width apart | Perform smooth controlled bodyweight squats (hips down and back, knees tracking over toes, return upright; `2–3` repetitions per `6–8 s` clip). | Moderate comfortable depth; keep feet flat and head inside top frame margin. |
| 10 | `tree_pose_tr` | Standing near a wall/chair out of frame if needed for safety | Lift one foot to rest gently against the opposite ankle or inner calf (avoid pressing against knee joint); hold balanced pose with hands at chest or overhead. | Alternate left/right foot across trials (`T01` left, `T02` right) to prevent side bias. |
| 11 | `twist_pose_tw` | Seated cross-legged or on stool, upright spine | Slowly rotate upper torso to one side, hold briefly (`1–2 s`), return to center, and rotate to the opposite side (gentle spinal twist). | Keep hips planted and knees visible on mat/stool. |

*(Pre-recording note: run a brief verbal walkthrough and `1` unrecorded practice repetition per task so movements are consistent without coaching mid-clip.)*

---

## 4. Camera Placement, Environment & Video-Quality Specifications *(Proposed)*

| Parameter | Required Specification | Rationale |
| --- | --- | --- |
| **Camera mount** | Fixed tripod, level horizon (camera roll `0°`, neutral pitch near torso/chest height `~1.0–1.2 m`) | Eliminates handheld jitter and horizon-tilt bias on `ankle_elevation_asymmetry_ratio` and `trunk_inclination`. |
| **Distance & framing** | Full body visible **head-to-toe** with **`≥ 15%` vertical & horizontal margin** at peak arm span (`chest_expansion_ce`, `arm_swing_as`) | Prevents off-screen wrist/ankle clipping and MediaPipe extrapolation artefacts. |
| **Background & scene** | Plain, matte, neutral wall; **strictly 1 person in frame**; no mirrors or moving background objects | MediaPipe Pose 33 is single-person only and has no multi-person ID tracking selector. |
| **Lighting** | Even diffuse front/overhead indoor lighting (target mean luminance `90–190` on `[0, 255]`, no strong backlighting or flicker) | Exceeds `default.yaml` QA bounds (`35–230`) and minimizes motion blur/noise. |
| **Resolution & aspect** | **`1280 × 720` (16:9)** landscape CFR (fixed across the entire cohort) | High landmark clarity with manageable local file size; exact `(W, H)` recorded for isotropic pixel scaling. |
| **Frame rate** | **`30.00 fps` Constant Frame Rate (CFR)** — disable auto-FPS / low-light variable frame rate | Satisfies `v3` anti-alias / native-FPS requirements without VFR timestamp drift. |
| **Format & audio** | H.264 `.mp4` (mild compression, no heavy messaging-app transcoding); **audio disabled or stripped immediately before saving** | Reduces biometric privacy risk (voice is unused by `pose_activity`). |
| **Clothing** | Fitted everyday athletic/casual attire contrasting with background; avoid flowing coats/long skirts or bright logos covering joints | Improves hip/knee/ankle localization stability. |
| **Video QA gate** | `min_fps ≥ 25`, `blur_variance ≥ 40` (target `≥ 100`), `brightness ∈ [35, 230]`, `pose_coverage ≥ 0.90` on pilot clips | Ensures recordings cleanly pass ASDInsight QA checks and Task 5A extraction. |

---

## 5. Trial Structure, Identifiers & Manifest Format *(Proposed)*

### Trial Structure (`1` session per participant, `~15–20 min` incl. consent & breaks)
- **2 viewpoints × 11 activities = `22` clips per participant** (or `2` frontal + `1` oblique = `33` clips if time allows):
  - `Trial 01 (T01)`: Frontal (`0°`), `6–8 s` per class (`11` clips).
  - `Trial 02 (T02)`: Mild oblique (`~30°–45°`, alternate left/right across participants), `6–8 s` per class (`11` clips).
  - Optional `2` static calibration clips (`5 s` upright standing, `5 s` seated stillness) to measure MediaPipe's empirical jitter floor!
- **Total expected volume (minimum `22` clips/participant):**
  - `N = 12` participants → **`264` activity clips** (+ `24` optional stillness clips).
  - `N = 16` participants → **`352` activity clips** (+ `32` optional stillness clips).

### Pseudonymized Naming Convention
- **Participant ID (`subject_id`):** `AP01`, `AP02`, …, `AP16` (assigned sequentially; no initials, birth dates, or names).
- **Session ID (`session_id`):** `S01` (or `S02` if returning on another day).
- **Clip ID (`clip_id`):** `<activity_code>_<subject_id>_<session_id>_<view>_<trial>`
  - Example: `sq_AP03_S01_front_01` or `tr_AP07_S01_obl45_02`.

### Exact Task 5A Manifest CSV Format (`consent_verified` gate enforced)
Matches `build_mediapipe_activity_dataset_from_manifest()` in [mediapipe_activity_dataset.py](file:///c:/Users/nishi/ASDInsight/src/asdinsight/data/mediapipe_activity_dataset.py):

```csv
clip_id,subject_id,session_id,activity_label,video_path,consent_verified
sq_AP01_S01_front_01,AP01,S01,squat_sq,data/raw/adult_pilot/videos/AP01/sq_AP01_S01_front_01.mp4,true
tr_AP01_S01_obl45_02,AP01,S01,tree_pose_tr,data/raw/adult_pilot/videos/AP01/tr_AP01_S01_obl45_02.mp4,true
```

*(Note: Any row with `consent_verified != true` is programmatically rejected by the Task 5A pipeline.)*

---

## 6. Informed-Consent Information Checklist *(Not a Legal Consent Form)*

Before drafting an official form using your institution's approved template, ensure the participant information sheet & consent form explicitly cover:

- [ ] **Study purpose & non-clinical scope:** Clearly state this is a non-clinical computer-vision motor-activity recognition study — **NOT** an autism assessment or medical test.
- [ ] **What is recorded:** Full-body video (identifiable face & body), **no audio**, scripted movements, approximate duration (`15–20 min`).
- [ ] **Processing pipeline:** Videos are decoded locally offline using MediaPipe Pose 33 to extract 2D/3D numerical body landmark coordinates (no cloud upload, no third-party APIs).
- [ ] **Risks & comfort:** Mild physical exertion/fatigue, minor privacy risk from identifiable video, right to rest or skip any pose without penalty.
- [ ] **Benefits & compensation:** State honestly whether compensation exists (typically none for academic pilot) and that no personal clinical feedback is provided.
- [ ] **Storage & retention period:** Specify exact storage location (encrypted local institutional drive), exact raw-video retention deadline (e.g., deleted within `30 days` of verified MediaPipe extraction unless separately consented), and separate retention period for anonymized numeric landmarks.
- [ ] **Access control:** Named PI/supervisor and authorized researchers only; no public posting or external sharing of raw videos.
- [ ] **Pseudonymization & re-identification risk:** Explain that participant IDs (`AP01..AP16`) are separated from the signed consent key, while acknowledging that raw videos are inherently identifiable until deleted.
- [ ] **Optional separate permissions (opt-in checkboxes):** (a) Retain anonymized landmark `.npz` files for future academic benchmarking; (b) Include blurred/silhouette or skeleton-only visual figures in thesis/papers/portfolio *(raw video excluded by default)*.
- [ ] **Voluntary participation & withdrawal/deletion rights:** Clear right to withdraw at any time during recording, and exact contact + cutoff window (e.g., prior to anonymized aggregate publication) for requesting deletion of both raw videos and derived participant records.
- [ ] **Ethics/IRB & supervisor contact details:** Institutional ethics office reference number, complaint contact, and PI contact email (populated **after** review).

---

## 7. Privacy & Data-Security Plan *(Proposed)*

| Layer | Location / Control | Access & Retention |
| --- | --- | --- |
| **Signed consent forms & ID key (`APxx ↔ Name`)** | Locked institutional cabinet OR separate encrypted volume, **never** inside the code repository or alongside videos | PI/supervisor only; destroyed per institutional policy after retention window. |
| **Raw RGB videos (audio stripped)** | Strictly local `.gitignore`d directory (`data/raw/adult_pilot/videos/`, outside cloud sync folders like OneDrive/Google Drive!) with OS full-disk encryption (BitLocker / FileVault) | Authorized researchers only; **never committed to Git**, never uploaded to external APIs/notebooks; deleted promptly after verified landmark extraction + checksum verification. |
| **Derived numeric landmarks & metadata** | Separate directory (`artifacts/datasets/mediapipe_adult_pilot_v1/`, `allow_pickle=False` `.npz` + `dataset_metadata.json` + `checksums_sha256.json`) | Pseudonymized IDs (`AP01..AP16`) only; no names, emails, or faces; retained strictly per approved consent scope. |
| **Backup policy** | Encrypted offline backup during active extraction only (if permitted by ethics); purge raw video backups synchronously with primary deletion | Document deletion dates in an audit log (no PII). |
| **Breach / incident response** | Notify supervisor and institutional data-protection / ethics officer immediately if unauthorized access or device loss is suspected | Follow institutional incident-response policy. |

---

## 8. Proposed Participant-Independent Training & Evaluation Protocol

*(Executed ONLY after institutional approval, collection, consent verification, and Task 5A extraction.)*

1. **Preprocessing consistency:** Use the exact shared `preprocess_mediapipe_pose33_sequence()` from [mediapipe_activity_dataset.py](file:///c:/Users/nishi/ASDInsight/src/asdinsight/data/mediapipe_activity_dataset.py) (isotropic `(x*W, y*H)` pixel scaling, `min_visibility=0.50`, `min_presence=0.50`, pelvis-centering, `clip_fullbody_torso_p75`, `target_length=64`).
2. **Outer validation:** `StratifiedGroupKFold(n_splits=3` for `N=12`, or `n_splits=4` for `N=16`, **`groups=subject_id`**) — zero participant/session overlap across train and validation; verify `11/11` classes in every fold.
3. **Inner tuning & early stopping:** Fit all imputation, scaling, augmentation, hyperparameter tuning (`GridSearchCV` grouped by `subject_id`), and neural early-stopping splits **strictly inside outer training participants only**.
4. **Candidate models:** Compact baselines only (`DummyClassifier`, `LogisticRegression`, `SVC(rbf, probability=False)`, `RandomForest`, `HistGradientBoosting`, compact `NumpyGRUClassifier`, compact `NumpyTemporalCNNClassifier`).
5. **Metrics:** Macro-F1 (primary), Balanced Accuracy, per-class precision/recall/F1, confusion matrix, `sing_and_clap_sac ↔ drumming_dr` confusion counts, train-to-OOF gap, fold-to-fold mean ± std, participant-level accuracy distribution, and **viewpoint-stratified metrics (`frontal` vs `oblique`)**.
6. **Non-claim rules:** Do **not** merge adult MediaPipe data with child MMASD ROMP2D data into a single training set without a separate domain-adaptation study. Label all results strictly **adult pilot motor-activity recognition** — zero ASD or clinical claims.

---

## 9. Limitations of a `12–16`-Participant Pilot & Expansion Criteria

### Inherent Limitations
- **Small sample uncertainty:** With only `4` unseen participants per fold (`3-fold` on `N=12` or `4-fold` on `N=16`), 95% participant-clustered confidence intervals will be wide (`±0.08–0.15` Macro-F1), and a single outlier participant heavily shifts fold scores.
- **Demographic / domain gap:** Healthy **adult** proportions, balance, and movement compliance differ substantially from young children in naturalistic or therapy settings — pilot results do **NOT** transfer to pediatric clinical cohorts.
- **Controlled studio bias:** Plain backgrounds, fixed tripods, and single-person framing overestimate real-world webcam robustness.
- **Taxonomy mismatch risk:** Empty-hand or adult-scripted props (`drumming_dr`, `maracas_*`) may not mirror original MMASD therapy recordings.
- **Unverified cross-backend parity:** Because MMASD raw videos are unavailable, paired same-video ROMP2D-vs-MediaPipe comparison remains impossible on MMASD itself.

### Explicit Criteria for Expanding Recruitment (`N > 16`)
Expand the cohort (target `N = 25–35+` participants or add multi-setting/multi-day sessions) **only if** ethics approves and **any** of the following occur:
1. Fold-to-fold Macro-F1 `std > 0.06` or participant-level accuracy range spans `> 0.45`.
2. Worst-class F1 (especially `sing_and_clap_sac`, `squat_sq`, or `frog_pose_fg`) remains `< 0.65` with high confusion driven by inter-individual style differences rather than protocol ambiguity.
3. Oblique-view accuracy trails frontal by `> 0.10`, indicating insufficient viewpoint diversity.
4. Any class suffers `> 20%` extraction dropout or `scale_unreliable` rejection under MediaPipe Pose 33.

*(Conversely, if Extraction Dropout > 25% across clean studio clips, fix camera framing/lighting/protocol instructions BEFORE recruiting more volunteers!)*

---

## 10. Supervisor & Ethics-Review Checklist (Resolve Before Any Recruitment)

- [ ] **Ethics pathway determination:** Confirm in writing whether the institution classifies this healthy-adult, non-clinical, video-recording pilot as **exempt**, **expedited review**, or **full IRB/REC review**.
- [ ] **Approved consent template:** Obtain the institution's official adult participant-information sheet and consent form template; insert exact approved retention, withdrawal, and contact details.
- [ ] **Data-storage compliance:** Confirm whether local encrypted personal laptop storage is allowed or whether an institutional encrypted research server/share is mandatory; verify zero cloud-sync leakage (e.g., OneDrive/Dropbox).
- [ ] **Raw-video retention & deletion policy:** Set the exact maximum retention window for raw `.mp4` files and confirm whether anonymized `.npz` landmarks may be retained after graduation/publication.
- [ ] **Portfolio / thesis sharing rules:** Confirm explicitly whether **anonymized skeleton-only renders or aggregate charts** (never raw video) may appear in a public GitHub repo, resume portfolio, or thesis presentation.
- [ ] **Audio-handling verification:** Confirm microphone recording will be disabled on the capture device (or verified stripped locally via `ffmpeg -an` prior to archiving).
- [ ] **Recruitment channel fairness:** Confirm recruitment avoids power-imbalanced relationships (e.g., no student grading incentives or pressure on lab subordinates).
- [ ] **Physical safety sign-off:** Confirm non-slip mat availability and supervisor agreement on modified shallow depth for `frog_pose_fg` and safe balance support for `tree_pose_tr`.
- [ ] **Prop standardization:** Agree on whether `maracas_*` uses two lightweight shakers or empty-hand mimic, and specify the exact stool/pad setup for `drumming_dr` and `sing_and_clap_sac`.
- [ ] **Non-clinical framing review:** Verify all participant-facing flyers, scripts, and reports avoid describing this as an *"autism dataset"*, *"screening test"*, or *"diagnostic tool"*.
- [ ] **Jurisdiction / legal review:** Confirm applicable local data-protection requirements (e.g., GDPR, DPDP Act, HIPAA/FERPA applicability — institutional legal/DPO confirms, **not** assumed here).

---

*Document saved under `docs/research_planning/task5c_adult_motor_activity_protocol.md`. No participants recruited, no videos recorded, no code/models/artifacts modified. Stopped cleanly after Task 5C.*
