# ASDInsight — Task 7: Protocol-Freeze Checklist (Stage-Gated)

> **Status:** `NOT FROZEN — ALL GATES PENDING.`
> No stage below may begin until **every required condition** for that stage is verified in writing. Do **not** skip gates or mark items complete without documented evidence.

---

## Gate 1 — Before Recruiting Participants

- [ ] `D-01` Ethics pathway decided in writing (`INSTITUTIONALLY APPROVED`: exemption, expedited, or full IRB/REC approval).
- [ ] Official institutional participant-information sheet and written informed-consent template approved (with non-clinical wording verified).
- [ ] `D-02` Final participant target confirmed (`N = 12` vs `N = 16`) + expansion criteria documented.
- [ ] Recruitment channels approved; zero coercion / grading-relationship conflict confirmed.
- [ ] `D-06` & `D-07` Activity script & props frozen (`maracas_*` props vs empty-hand; `drumming_dr` thigh-tap vs pad; matching stool height with `sing_and_clap_sac`).
- [ ] Physical safety review passed (non-slip mat, modified depth for `frog_pose_fg`, safe balance support out of frame for `tree_pose_tr`).
- [ ] Premises & equipment permissions secured (room, lighting, tripod, `≥ 2 m × 2 m` clear floor space).
- [ ] Final written supervisor sign-off obtained (`SUPERVISOR CONFIRMED`).

---

## Gate 2 — Before Recording Participants

- [ ] `D-03` & `D-04` Separate pilot QA profile approved (`6–8 s` duration, `pose_coverage ≥ 0.90` target; `configs/default.yaml` untouched).
- [ ] `D-05` Camera tested on a non-participant setup shot confirming **`1280×720`**, **`30.00 fps` CFR**, **mirroring OFF**, neutral horizon, and **`≥ 15%` full-body margins**.
- [ ] Audio recording verified **disabled** on capture device (or verified local stripping workflow ready).
- [ ] `D-08` & `D-09` Encrypted, non-cloud-synced raw-video storage location and retention/deletion schedule configured (`data/raw/adult_pilot/videos/`, confirmed `.gitignore`d).
- [ ] Physical separation ready for signed consent forms / `APxx ↔ Name` key vs. raw videos.
- [ ] Written informed consent signed **before** turning on camera for each participant (`consent_verified=true` logged only after verification).

---

## Gate 3 — Before Processing Collected Videos

- [ ] Every recorded clip verified in manifest CSV with exact required columns:
  `clip_id,subject_id,session_id,activity_label,video_path,consent_verified`
  (non-empty `clip_id`, `subject_id`, `session_id`; valid 11-class label; `consent_verified=true`).
- [ ] Every clip confirmed **audio-free**, constant frame rate (`30.00 fps` CFR), single person in frame, and readable.
- [ ] Any withdrawn participant's clips removed from disk and manifest **before** running extraction.
- [ ] Extraction executed strictly offline via hardened Task 5E pipeline (`src/asdinsight/data/mediapipe_activity_dataset.py`, `mediapipe_pose33_activity_v1`, zero cloud APIs).
- [ ] Output `.npz` verified `allow_pickle=False`, zero raw videos copied into output directory, basename-only rejection log reviewed, and `checksums_sha256.json` recorded.
- [ ] Raw `.mp4` videos deleted per `D-09` approved retention deadline (and deletion date logged without PII).

---

## Gate 4 — Before Training a MediaPipe-Native Model

- [ ] Real-world extraction quality audited: per-class completion rate, per-joint visibility/dropout, oblique vs. frontal dropout, and jitter floor (if optional stillness clips collected).
- [ ] Protocol frozen in writing: exact eligible clip IDs, class mapping (`MMASD_11_CLASSES`), `StratifiedGroupKFold(groups=subject_id)` splits (`3-fold` for `N=12`, `4-fold` for `N=16`), zero participant/session overlap, and `11/11` classes in train & val.
- [ ] Training-only leakage guards verified: all imputation, scaling, augmentation, hyperparameter tuning, and early stopping restricted strictly to outer training participants.
- [ ] Model artifacts directed to a **new versioned directory** (never overwriting `v1`, `v2`, `v3`, Task 3, Task 4, or `v0.4.0`).
- [ ] Adult MediaPipe pilot **never merged** with child MMASD ROMP2D data without a separate domain-adaptation protocol.

---

## Gate 5 — Before Publishing Research Results or Portfolio Visuals

- [ ] `D-10` Consent and ethics permissions verified for every figure, table, or skeleton-only visualization (**raw identifiable video excluded unless separately and explicitly consented + approved**).
- [ ] Zero PII, absolute file paths, consent keys, or raw data present in repository, supplementary files, or public artifacts (`git status` & `.gitignore` verified).
- [ ] All reported metrics independently reproduced from saved OOF predictions with participant-level variance and wide small-sample uncertainty intervals reported honestly.
- [ ] Explicit disclaimers preserved: **non-clinical adult motor-activity pilot**, **not an autism dataset**, **not clinically validated**, **not integrated into diagnostic screening**.
- [ ] Supervisor final review completed prior to submission/publication/public portfolio release.

---

*Frozen-state timestamp: `NOT YET FROZEN` · Next action: supervisor review of `docs/research/task7_supervisor_decision_register.md`.*
