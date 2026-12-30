# ASDInsight — Task 6: Pilot Recording Operational Checklist

> **Precondition:** Do **NOT** use this checklist to record any participant until **all applicable items** in `docs/research/task6_institutional_approval_checklist.md` are formally approved and written informed consent has been signed.

---

## A. Pre-Session Consent & Privacy Verification
- [ ] Institutional approval/exemption confirmed in writing and active.
- [ ] Participant is aged **18+** and has voluntarily self-screened safe for scripted standing/seated/balance movements.
- [ ] **Signed informed consent obtained BEFORE turning on the camera** (stored separately in locked/encrypted key location, never in repo).
- [ ] Pseudonymous `subject_id` assigned (`AP01..AP16`) and `session_id` assigned (`S01`). Zero names, initials, or birth dates in filenames.
- [ ] Participant reminded they may rest, skip any activity, or withdraw at any time without penalty.

---

## B. Room, Camera & Capture Setup
- [ ] **Single-person scene:** confirm zero bystanders, reflections, or mirrors behind participant.
- [ ] **Background:** plain, matte, neutral wall; clear `≥ 2 m × 2 m` floor area with non-slip mat for floor/balance tasks.
- [ ] **Lighting:** even diffuse front/overhead illumination (no harsh backlight, window glare, or flicker). Target mean luminance `90–190` on `[0, 255]`.
- [ ] **Camera mount:** fixed tripod, level horizon (roll `0°`), chest/torso height (`~1.0–1.2 m`), neutral pitch.
- [ ] **Full-body framing:** head-to-toe visible with **`≥ 15%` vertical & horizontal margin**, verified with participant briefly extending arms wide (`chest_expansion_ce` wingspan).
- [ ] **Resolution:** **`1280 × 720` (16:9)** landscape (fixed across all sessions).
- [ ] **Frame rate:** **`30.00 fps` Constant Frame Rate (CFR)** — disable auto-FPS / low-light variable frame rate.
- [ ] **Format:** H.264 `.mp4` (original camera file; do **not** send through WhatsApp/messaging apps that re-compress and drop resolution/FPS).
- [ ] **Selfie mirroring:** **OFF** (preserve true anatomical left/right).
- [ ] **Audio:** microphone **disabled** on capture device *(or verified stripped immediately via `ffmpeg -i in.mp4 -c:v copy -an out.mp4` before storage)*.

---

## C. Per-Participant Trial Tracking Sheet (`6–8 s` per clip)

**Participant ID:** `AP__` · **Session ID:** `S01` · **Date:** `YYYY-MM-DD` · **Oblique Side (`L`/`R`):** `___`

| # | Activity Label | `T01` Frontal (`0°`) File Verified | `T02` Oblique (`~30–45°`) File Verified | Notes / Skipped |
| ---: | --- | :---: | :---: | --- |
| 1 | `arm_swing_as` | `[ ]` | `[ ]` | |
| 2 | `body_swing_bs` | `[ ]` | `[ ]` | |
| 3 | `chest_expansion_ce` | `[ ]` | `[ ]` | |
| 4 | `drumming_dr` *(same stool as `sac`)* | `[ ]` | `[ ]` | |
| 5 | `frog_pose_fg` *(comfortable depth, mat)* | `[ ]` | `[ ]` | |
| 6 | `maracas_forward_shaking_mfs` | `[ ]` | `[ ]` | |
| 7 | `maracas_shaking_ms` | `[ ]` | `[ ]` | |
| 8 | `sing_and_clap_sac` *(same stool as `dr`)* | `[ ]` | `[ ]` | |
| 9 | `squat_sq` | `[ ]` | `[ ]` | |
| 10 | `tree_pose_tr` *(`T01` L-foot / `T02` R-foot)* | `[ ]` | `[ ]` | |
| 11 | `twist_pose_tw` | `[ ]` | `[ ]` | |
| Opt | Static standing (`5 s`) | `[ ]` | `[ ]` | Jitter-floor check |
| Opt | Static seated (`5 s`) | `[ ]` | `[ ]` | Jitter-floor check |

**Filename format:** `<act_code>_<subject_id>_<session_id>_<front|obl45>_<01|02>.mp4`
*(Example: `sq_AP03_S01_front_01.mp4`)*

---

## D. Post-Recording Video Quality & Rejection Criteria

Verify **every clip** before dismissing the participant if a quick retake is needed:

- [ ] Container opens cleanly; **exact `1280×720`**, **`30.00 fps` CFR** (not VFR), duration **`6–8 s`** (`180–240` frames).
- [ ] **Zero audio stream** confirmed (no voice recorded/retained).
- [ ] Brightness within `[35, 230]` (target `[90, 190]`); sharpness blur variance `≥ 40` (target `≥ 100`).
- [ ] Single person in frame for **100%** of frames; head, shoulders, wrists, hips, knees, ankles, and feet remain inside frame margins.
- [ ] Note: Task 5A pilot extraction targets **`pose_coverage ≥ 0.90`** across full-body poses (stricter than the `v0.4.0` upper-body web app default of `0.55`).

**Immediate Rejection / Retake Triggers:**
- Consent missing, withdrawn, or unverified (`consent_verified != true`).
- Second person enters camera frame or mirror reflects a duplicate body.
- Head, wrists, ankles, or feet clipped out of frame during peak movement.
- Severe motion blur, strong backlight/silhouette, or camera bumped/moved mid-clip.
- Variable frame rate, corrupted container, missing/zero/non-finite FPS, or retained audio track.
- Clip shorter than `5 s` (or fails Task 5A `min_raw_frames` / `min_torso_valid_frames`).

---

## E. Secure Storage, Manifest Entry & Cleanup
- [ ] Transfer clips directly via USB/local cable (no cloud backup/sync!) into encrypted, `.gitignore`d directory: `data/raw/adult_pilot/videos/<APxx>/`.
- [ ] Wipe SD card / camera copy once local copy & checksums are verified.
- [ ] Add verified rows to manifest CSV with exact required columns:
  `clip_id,subject_id,session_id,activity_label,video_path,consent_verified`
  (ensure `subject_id`, `session_id`, `clip_id` non-empty; `consent_verified=true` only after verifying signed form).
- [ ] Confirm `git status` shows **zero** video files or raw data directories tracked or staged.
- [ ] Record scheduled raw-video deletion date matching the approved institutional retention policy.
