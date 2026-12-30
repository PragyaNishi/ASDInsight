# ASDInsight — Task 7: Supervisor Decision Register (Adult-Volunteer Motor Activity Pilot)

> **Status:** `ALL DECISIONS PENDING — NO INSTITUTIONAL OR SUPERVISOR CONFIRMATION CLAIMED.`
> This register consolidates every unresolved decision identified across Tasks 5A–6 without making institutional, ethical, or scientific decisions on the supervisor's behalf.
> **Scope Reminder:** Non-clinical adult motor-activity recognition (`11` MMASD-derived classes, MediaPipe Pose 33). **Not** an autism study, screening system, or diagnostic tool.

---

## Status Legend

- `PENDING` — Unresolved; requires supervisor and/or institutional confirmation.
- `SUPERVISOR CONFIRMED` — Written confirmation received from research supervisor / PI (ethics/institutional items may still be pending).
- `INSTITUTIONALLY APPROVED` — Written approval/exemption issued by the relevant ethics committee (IRB/REC), DPO, or institutional authority.

---

## 1. Decision Register (`10` Unresolved Decisions)

| ID | Decision Area | Current Project Position | Conflicting / Relevant Docs | Available Options | Technical / Research Implications | Recommended Question to Supervisor | Status |
| --- | --- | --- | --- | --- | --- | --- | :---: |
| **D-01** | **Ethics pathway** | No approval or exemption exists. | `task5c` §10, `task6_institutional_approval_checklist` #1, `task6_supervisor_review_package` §11 | (A) Formal exemption<br>(B) Expedited IRB/REC review<br>(C) Full IRB/REC review | Determines consent template, review timeline, data-sharing limits, and when recruitment may legally begin. | *"Does a non-clinical, audio-free video study with healthy 18+ adults qualify for IRB exemption, expedited review, or full ethics review at our institution?"* | `PENDING` |
| **D-02** | **Participant count (`12` vs `16`)** | Proposed range `12–16` healthy adults (2 trials × 11 classes = `264–352` clips). | `task5c` §2/§5/§9, `task6_supervisor_review_package` §5/§9 | (A) `N = 12` (`3-fold` CV, `4` unseen/fold)<br>(B) `N = 16` (`4-fold` CV, `4` unseen/fold)<br>(C) Expand beyond `16` after interim check | `N = 16` cuts fold-composition sensitivity and enables `4-fold` `StratifiedGroupKFold` cleanly; `N = 12` lowers scheduling burden at wider CI (`±0.08–0.15` Macro-F1). | *"Should we target `N = 12` (`3-fold` CV) or `N = 16` (`4-fold` CV) for the initial pilot, and do you approve pre-specifying expansion triggers?"* | `PENDING` |
| **D-03** | **Minimum recording duration** | **Inconsistency flagged:** App config `configs/default.yaml` enforces `min_duration_sec: 10.0`; Task 5C/6 pilot specifies `6–8 s` (`180–240` frames @ `30 fps`). Task 5A uses `min_raw_frames: 10` (`0.33 s`). | `configs/default.yaml` (`video.min_duration_sec: 10.0`), `task5c` §3–4, `task6_pilot_recording_checklist` §D, `mediapipe_activity_dataset.py` (`min_raw_frames: 10`) | (A) Keep `6–8 s` clips with a **separate pilot QA profile**<br>(B) Extend pilot recordings to `10–12 s` to match app QA<br>(C) Keep `6–8 s` + enforce `≥ 5.0 s` hard floor in pilot QA | Option (A)/(C) matches MMASD clip lengths (`median ≈ 5.8–7.0 s`) and reduces volunteer fatigue on `frog_pose_fg`/`tree_pose_tr`, without weakening `v0.4.0` app QA. Option (B) risks fatigue on hold poses. | *"Should pilot clips stay `6–8 s` under a separate research QA profile (recommended for `frog_pose_fg` and `tree_pose_tr` comfort), leaving `configs/default.yaml` at `10 s`?"* | `PENDING` |
| **D-04** | **Pose coverage threshold** | **Inconsistency flagged:** `v0.4.0` app / `mediapipe_validation_protocol.md` requires `pose_coverage ≥ 0.55`; Task 5C/6 pilot recommends `pose_coverage ≥ 0.90`. | `configs/default.yaml` (`min_pose_coverage_ratio: 0.55`), `docs/mediapipe_validation_protocol.md` §3, `task5c` §4, `task6_pilot_recording_checklist` §D | (A) Pilot-specific `≥ 0.90` target (`≥ 0.80` warning band)<br>(B) Uniform `≥ 0.55` across app and pilot<br>(C) Class-specific relaxed gate for floor poses (e.g., `frog_pose_fg`) | Strict `≥ 0.90` catches framing/lighting mistakes immediately during studio recording, while `0.55` accommodates uncontrolled home clips in `v0.4.0`. | *"Do you approve keeping `pose_coverage ≥ 0.90` as the separate studio-pilot target while preserving `≥ 0.55` in the general web app?"* | `PENDING` |
| **D-05** | **Camera mirroring & anatomical orientation** | Task 6 disables selfie-mirroring (`OFF`); `mediapipe_validation_protocol.md` flags mirroring as a handedness risk. | `docs/mediapipe_validation_protocol.md` §4, `task6_pilot_recording_checklist` §B, `mediapipe_activity_dataset.py` | (A) Rear camera / non-mirrored recording (`OFF`) + verify L/R label overlay on 1 calibration test clip<br>(B) Allow front camera only if export metadata verifies unmirrored frames | Mirrored videos swap anatomical left/right wrists, knees, and ankles, distorting `tree_pose_tr` alternating-foot trials and asymmetric features. | *"Can we mandate rear-camera / unmirrored capture verified once before participant sessions begin?"* | `PENDING` |
| **D-06** | **Maracas activity standardization** | Open between lightweight handheld shakers vs. empty-hand mimic for `maracas_shaking_ms` and `maracas_forward_shaking_mfs`. | `task5c` §3/§10, `task6_supervisor_review_package` §11, `task6_institutional_approval_checklist` #11 | (A) Two standardized lightweight safe shakers (same pair for all participants)<br>(B) Empty-hand closed-fist mimic | Props improve ecological similarity to MMASD therapy tasks and wrist rhythm consistency, but add minor wrist occlusion; empty-hand mimic removes prop confounds/logistics. | *"Should every participant use the same pair of lightweight shakers, or perform empty-hand mimic for `maracas_shaking_ms` and `maracas_forward_shaking_mfs`?"* | `PENDING` |
| **D-07** | **Drumming activity standardization** | Open between thigh-tap vs. low flat table/pad (`sing_and_clap_sac` uses same stool height to prevent shortcutting). | `task5c` §3/§10, `task6_supervisor_review_package` §11, `task6_institutional_approval_checklist` #11 | (A) Seated thigh-tap (no table)<br>(B) Seated low flat lap-pad/table keeping knees & ankles fully visible | Thigh-tap avoids lower-body occlusion completely (`knee`/`ankle` stay visible!). A solid table blocks legs and worsens MediaPipe lower-body dropout. | *"Do you approve seated thigh-tap (same stool as `sing_and_clap_sac`, no desk) so knees and ankles remain fully visible to MediaPipe?"* | `PENDING` |
| **D-08** | **Approved storage location** | Proposed `.gitignore`d local encrypted dir (`data/raw/adult_pilot/videos/`) outside cloud sync. | `task5c` §7/§10, `task6_institutional_approval_checklist` #7–8, `.gitignore` | (A) Supervisor-approved encrypted institutional server/network share<br>(B) BitLocker/FileVault-encrypted local research laptop (offline, zero cloud sync) | Determines DPO compliance, backup control, and collaborator access; personal laptops may be prohibited by some institutions. | *"Is an encrypted offline laptop acceptable for raw pilot videos, or must raw media be stored exclusively on an institutional encrypted server?"* | `PENDING` |
| **D-09** | **Raw-video retention & deletion** | Proposed prompt deletion after verified extraction + SHA-256 checks (placeholder `30 days`). | `task5c` §6–7/§10, `task6_institutional_approval_checklist` #9 | (A) Delete raw `.mp4` immediately after extraction verification (`≤ 7 days`)<br>(B) Retain encrypted for `30 days` (to permit re-extraction if a pipeline bug appears)<br>(C) Institutional fixed schedule (e.g., end of semester / thesis defense) | Immediate deletion minimizes privacy risk; a short `14–30 day` window enables one-time bug-fix re-extraction without re-recording participants. | *"What exact maximum retention period (e.g., 7 days vs. 30 days) should apply to raw `.mp4` files and signed consent keys?"* | `PENDING` |
| **D-10** | **Permission for skeleton-only research visuals** | Proposed opt-in consent checkbox; **raw video never shared publicly by default**. | `task5c` §6/§10, `task6_institutional_approval_checklist` #3 | (A) Opt-in anonymized stick-figure / skeleton-only plots allowed in thesis, paper & portfolio<br>(B) Aggregate numeric charts/tables only (no per-clip skeleton renders)<br>(C) Restricted strictly to internal committee defense | Skeleton-only renders improve thesis/portfolio explainability with very low visual identifiability, but still require explicit ethics/participant permission. | *"May our consent form include an optional opt-in clause allowing anonymized skeleton-only renders (never raw video) in academic papers, thesis, and portfolio?"* | `PENDING` |

---

## 2. Proposed Separation: Application QA (`configs/default.yaml`) vs. Research Pilot QA Profile

> **`configs/default.yaml` and `v0.4.0` application behavior remain UNCHANGED.** All pilot thresholds below are **PROPOSED — requiring supervisor/research validation** before any future config file (e.g., `configs/pilot_qa_profile.yaml`) is ever created.

| QA Parameter | Existing App QA (`configs/default.yaml`, **Unchanged**) | Proposed Separate Pilot QA Profile (**Proposed, Unapproved**) | Why Separate? |
| --- | --- | --- | --- |
| **Intended input** | General user-uploaded web videos (uncontrolled) | Controlled studio adult-volunteer clips (`11` scripted tasks) | Prevents weakening general web-app checks to accommodate short lab clips. |
| **Min duration** | `10.0 s` | `5.0 s` hard floor *(target `6–8 s`)* | Matches MMASD lengths & avoids fatigue on `frog_pose_fg` / `tree_pose_tr`. |
| **Max duration** | `180.0 s` | `15.0 s` *(target `6–8 s`)* | Rejects accidental un-trimmed long recordings. |
| **Resolution** | `>= 320 × 240` | Exact `1280 × 720` (16:9) | Eliminates resolution/aspect variance across volunteers. |
| **Frame rate** | `>= 10.0 fps` (downsampled to `15.0 fps` in `sampler.py`) | Exact `30.00 fps` CFR *(reject VFR / `NaN` / `≤ 0`)* | Preserves native timing for Task 5A extraction without un-anti-aliased subsampling. |
| **Brightness** | `[35.0, 230.0]` | Warn outside `[90.0, 190.0]`, fail outside `[35.0, 230.0]` | Catches dim/overexposed studio setups before dismissing participant. |
| **Sharpness (blur var)** | `>= 40.0` | Warn `< 100.0`, fail `< 40.0` | Encourages crisp tripod focus while keeping same hard failure baseline. |
| **Pose coverage** | `>= 0.55` (upper-body web pipeline) | `>= 0.90` target *(warn `0.80–0.89`, fail `< 0.80`)* | Full-body pilot requires ankles/knees/hips visible for lower-body features. |
| **Face coverage** | `>= 0.45` | Informational only (not required for pose-only `v1` features) | `mediapipe_pose33_activity_v1` uses `nose (0)` from Pose, not FaceMesh. |
| **Audio track** | Allowed (optional cue metadata) | **Must be absent / stripped** | Minimizes biometric voice risk; pilot is video-only. |
| **Mirroring** | Warning only | **Must be OFF (unmirrored)** | Preserves true L/R anatomical indices for asymmetric activities. |

**Implementation Pattern (Future Only — NOT Implemented Yet):**
If approved later, load a standalone `configs/pilot_qa_profile.yaml` inside the offline research extraction script only — **zero edits** to `configs/default.yaml`, `src/asdinsight/video/quality.py`, or any `v0.4.0` web endpoint.

---

*See companion freeze checklist: `docs/research/task7_protocol_freeze_checklist.md`.*
