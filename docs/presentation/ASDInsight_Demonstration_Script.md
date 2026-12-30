# ASDInsight — Live Academic Demonstration Script & Supervisor Q&A

> **Target Duration:** 7–10 minutes (plus live Q&A)  
> **Companion Deck:** [ASDInsight_Academic_Presentation.pptx](./ASDInsight_Academic_Presentation.pptx) (14 slides)  
> **Pre-Demo Manual Checklist:** [asdinsight_final_demo_checklist.md](../release/asdinsight_final_demo_checklist.md)  
> **Strict Framing:** Exploratory, non-diagnostic academic research prototype (`v0.4.0`). **Never** describe ASDInsight as an autism diagnosis, screening, or clinically validated system.

---

## Pre-Demo Setup (2 Minutes Before Presenting)

1. From `c:\Users\nishi\ASDInsight` in PowerShell 5.1, start the server **without** `--reload`:
   ```powershell
   .\.venv\Scripts\uvicorn.exe asdinsight.web.app:app --host 127.0.0.1 --port 8000
   ```
2. Open two browser tabs:
   - Tab 1: `http://127.0.0.1:8000/api/v1/health` (verify `model_loaded: false`, `model_version: null`)
   - Tab 2: `http://127.0.0.1:8000/` (Sign In landing gate)
3. *(Optional)* If demonstrating file upload/QA without a camera, create the disposable non-person synthetic MP4 from Section 3 of `asdinsight_final_demo_checklist.md` (`$env:TEMP\asdinsight_demo_synthetic_11s.mp4`). **Do not** use children's footage, clinical videos, or unconsented recordings.
4. Keep `ASDInsight_Academic_Presentation.pptx` open in Presenter View (every slide includes concise speaker notes).

---

## Part 1: Timed 7–10 Minute Presentation Script (Slides + Live App)

### [0:00 – 0:45] Opening & Scope (Slides 1–3)
> "Hello everyone. Today I am presenting **ASDInsight v0.4.0**, an exploratory academic research prototype for video-based behavioural indicator extraction and non-diagnostic motor activity recognition.
>
> Before anything else, I want to be completely clear about scope: ASDInsight is **not** an autism diagnosis tool, **not** a clinical screening system, and **not** clinically validated. In fact, its live diagnostic health endpoint deliberately reports `model_loaded: false` and `model_version: null`. What it *does* contribute is a privacy-first engineering pipeline, leak-free offline benchmarking on derived MMASD skeleton data, and hardened MediaPipe Pose 33 infrastructure awaiting ethics approval for real-person research."

### [0:45 – 1:45] Architecture & Dataset Audit (Slides 4–5)
> "Architecture-wise, ASDInsight enforces a strict separation between two lanes. The top lane is the local FastAPI web prototype — ephemeral video ingestion, single-pass OpenCV quality checks, MediaPipe landmark extraction, interpretable indicators, and escaped PDF/HTML/JSON reports. Every uploaded video is deleted in a `finally` block.
>
> The bottom lane holds our isolated offline research work. I audited five local datasets — `MMASD`, `DREAM`, `ChildPlay_Gaze`, `SSBD`, and an empty `MMDB_RTN` folder. Zero local datasets contain verified binary ASD-versus-TD control labels, and zero contain local raw RGB videos. `MMASD` provides 1,693 `ROMP2D` skeleton clips across 32 participants and 11 structured motor activities — with substantial imbalance, since `drumming_dr` makes up 545 clips, or 32.2%."

### [1:45 – 2:45] Methodology & Task 4 Model Results (Slides 6–9)
> "Because multiple clips belong to the same participant, random clip splits leak body size and background cues. Both the preserved `v1` baseline (`110` clips, `5-fold`) and the Task 4 benchmark (`1,693` clips, `3-fold`) strictly use `StratifiedGroupKFold` grouped by `subject_id`, keeping all scaling, imputation, tuning, augmentation, and early stopping inside training folds only.
>
> Across six Task 4 models on identical splits:
> - `SVM (RBF)` led OOF **Macro-F1 (`0.7821`)** and **Balanced Accuracy (`0.7753`)**.
> - `Random Forest` led raw **Accuracy (`0.8009`)** and mean participant accuracy (`0.7945`).
> - `HistGradientBoosting` had the lowest fold variance (`±0.0037`), but hit **`1.0000` training Macro-F1**.
> - `Logistic Regression` had the smallest overfitting gap (`0.1929`).
> - `Temporal CNN` (`0.7407`) outperformed `GRU Sequence` (`0.7206`) and achieved the best `squat_sq` F1 (`0.7407`).
>
> Crucially, **every** model shows a `0.193–0.262` train-to-OOF Macro-F1 gap, and probabilities are **not** calibrated. Looking at the per-class heatmap, distinct full-body poses like `frog_pose_fg` and `tree_pose_tr` reach `0.89` F1, whereas `sing_and_clap_sac` is weakest across *every* model (`0.4345–0.5323` F1) because both `sac` and `drumming_dr` are seated rhythmic upper-body tasks — producing 30–60 `sac → dr` and 30–96 `dr → sac` confusions."

### [2:45 – 3:45] Live Application Walkthrough (Slide 10 → Browser Tab 2)
Switch to browser (`http://127.0.0.1:8000/`). *See Part 2 below for click-by-click actions.*

### [3:45 – 4:45] MediaPipe Pipeline & Why Real Validation Is Pending (Slide 11)
> "A natural question is: why doesn't the app run our Task 4 models on live uploaded videos? Because offline `MMASD ROMP2D` skeletons use SMPL-24 pixel coordinates without confidence channels and with unverified native FPS, whereas live video uses `MediaPipe Pose 33` with normalized coordinates, visibility/presence scores, and different anatomical anchors. Matching feature names do **not** mean compatible distributions.
>
> To solve this cleanly, Tasks 5A–5E built and hardened an isolated `mediapipe_pose33_activity_v1` dataset pipeline using isotropic `(x*W, y*H)` scaling, a 15-landmark subset, `(64, 83)` temporal sequences, and pre-decode validation for consent, `session_id`, and `NaN`/`Inf`/`≤0` FPS. It passes synthetic tests (`7/7`), and `0` real-person videos have been extracted yet."

### [4:45 – 5:45] Ethics, Limitations & Roadmap (Slides 12–14)
> "All ten governance decisions in the Task 7 Decision Register — including ethics pathway, `N=12` vs `16`, clip duration, pose coverage threshold, prop standardization, storage location, and raw-video deletion window — remain **`PENDING`** supervisor and institutional approval. No recruitment or recording happens until approved.
>
> In closing, ASDInsight demonstrates disciplined software engineering and honest ML evaluation: `185/185` passing automated tests locally, live Chrome 159 QA verification (`Task 12A`), server-side fail-closed rejection of incompatible live `video_upload` inputs on the `ROMP2D` model, intact `v1` SHA-256 and `45/45` Task 4 checksums, and a clear roadmap from ethics approval to an adult-volunteer MediaPipe pilot and calibrated external validation. Thank you — I'm happy to answer your questions."

---

## Part 2: Step-by-Step Live Application Demonstration (~3 Minutes)

| Step | Screen / Action | Exact Points to Explain |
| --- | --- | --- |
| **1. Health Tab** | Show `http://127.0.0.1:8000/api/v1/health` | Point out `model_loaded: false`, `model_version: null`, `ephemeral_only: true` — intentional safety boundary. |
| **2. Sign In Gate** | Show non-diagnostic notice → click **Continue in Local Demo Mode** | Note `scrypt` hashed accounts, HTTP-only cookies, CSRF double-submit header, and rate limiting (`10` attempts / `60 s`). |
| **3. Dashboard** | Highlight status pills & shortcut buttons | Show **ASD Diagnostic Model: Unavailable**, **Ephemeral Storage Active**, and direct links to **Research Demo** and **Model Benchmark (Task 4)**. |
| **4. Video Analysis** | Expand *Advanced Research Mode: Analyze Pre-Extracted Skeleton Sequence JSON* → **Load Synthetic Verification Sequence** → **Analyze Skeleton JSON** | Explicitly state this is a **synthetic** 24-frame sequence (zero personal data) verifying extraction and reporting without claiming real-video accuracy. *(Optional: upload `$env:TEMP\asdinsight_demo_synthetic_11s.mp4` and click **Run Video Quality Check** to show the per-check `PASS`/`WARN`/`FAIL` QA table.)* |
| **5. Results & Export** | Walk through Sections A–G, skeleton SVG, and click **Download PDF Report** | Highlight honest disabled-ML banner ("no synthetic probability fabricated"), zero-retention deletion, and XML/HTML-escaped server-verified exports. |
| **6. Previous Reports** | Show search bar, QA filter, input type filter | Explain per-user owner isolation; show no-match **Clear Filters** recovery. |
| **7. Research & Datasets** | Scroll through the 5 dataset cards | Point out `0` local raw videos and absence of ASD-vs-TD labels across all five datasets. |
| **8. Model Benchmark (Task 4)** | Show overview (`1,693` clips, `32` participants), metric-leader cards, bar chart, `11×6` F1 heatmap, click **SVM (RBF)** & **Random Forest** tabs | Point out `ROMP2D ≠ MediaPipe`, `sing_and_clap_sac` callout, confusion matrix updates, and **anonymized participant spread** (zero raw IDs exposed). |
| **9. Research Demo (`v1`)** | Briefly show `v1` 110-clip baseline (`0.9956` train vs `0.5122` OOF, gap `0.4834`) & `Load Null Feature Template` | Emphasize zero fabricated feature values and why we preserve the `v1` artifact intact. |
| **10. Logout** | Click **Logout** | Confirm immediate return to Sign In and cleared sensitive view state. |

*(Verification note: Live Chrome 159 QA was executed in `Task 12A` on `2026-12-30` with `0` console errors, `0` uncaught JS exceptions, and `10` genuine screenshots saved in `docs/presentation/screenshots/`. Rehearse once in your own browser window before presenting live.)*

---

## Part 3: Likely Supervisor & Interview Questions (with Accurate Answers)

### Q1. *Why can't ASDInsight currently perform live MediaPipe-based activity predictions?*
> **Answer:** Because we do not have a MediaPipe-native trained model yet. The existing offline models (`v1` and `Task 4`) were trained on `MMASD ROMP2D` (`SMPL-24`) pixel coordinates without confidence channels and with unverified native FPS. `MMASD` intentionally withholds raw RGB videos upstream for child privacy, so we cannot re-extract MediaPipe skeletons from `MMASD`. Feeding MediaPipe coordinates into a `ROMP2D` model would cause severe domain mismatch even if feature names look similar. Instead, we built and hardened the `mediapipe_pose33_activity_v1` pipeline (`Tasks 5A–5E`) and prepared an adult-volunteer pilot protocol (`Tasks 6–7`) to collect legitimate MediaPipe-native training data after ethics approval.

### Q2. *How do you handle the accusation that your model is overfitting (`0.193–0.262` gaps)?*
> **Answer:** Rather than hiding training scores, we surface them prominently on both the slides and the dashboard. A `0.193–0.262` gap on `Task 4` (`HistGradientBoosting` hits `1.0000` train F1) and `0.4834` on the smaller `110`-clip `v1` baseline tell us directly that `32` participants is too small for high-capacity models to generalize cleanly without stronger regularization, more participants, or better representation learning. That is why we treat `Task 4` strictly as an exploratory offline benchmark and report pooled out-of-fold Macro-F1 and participant-level spread (`min–max` `0.00–1.00` depending on model) instead of cherry-picking accuracy or training F1.

### Q3. *Why did classical models (`SVM RBF`, `Random Forest`) beat the neural models (`Temporal CNN`, `GRU`)?*
> **Answer:** On `1,693` clips from only `32` participants, compact engineered summary statistics (`215` features) give strong inductive bias with lower variance, whereas sequence models (`11,499` GRU / `18,827` CNN parameters trained in pure NumPy with exact backprop) have higher variance across folds (`fold_std 0.0306–0.0369` vs. `0.0166–0.0168` for SVM/RF). Notably, the `Temporal CNN` still achieved the highest F1 on `squat_sq` (`0.7407`), showing temporal filters add complementary signal on vertical cyclic motion.

### Q4. *Why is `sing_and_clap_sac` so weak (`0.4345–0.5323` F1)?*
> **Answer:** Both `sing_and_clap_sac` (`113` clips) and `drumming_dr` (`545` clips, `32.2%`) are seated, rhythmic upper-body tasks with repetitive wrist motion. In 2D skeleton space without audio or hand-shape detail, their trajectories overlap heavily, driving `30–60` `sac → dr` and `30–96` `dr → sac` confusions. In our proposed adult pilot, Decision `D-07` explicitly recommends matching seat height and using thigh-tap drumming so lower-body visibility is preserved and background shortcuts are eliminated.

### Q5. *Are the model probabilities trustworthy as confidence scores?*
> **Answer:** No. None of the Task 4 models have calibrated probabilities (`probabilities_calibrated: false`), and `SVC` explicitly runs with `probability=False` to avoid ungrouped internal Platt scaling leakage. Displaying raw uncalibrated probabilities as clinical confidence would be misleading, so we report hard predictions, decision-based evaluation metrics, and explicit warnings.

### Q6. *Why does `configs/default.yaml` enforce `10 s` / `pose ≥ 0.55` while the pilot protocol proposes `6–8 s` / `pose ≥ 0.90`?*
> **Answer:** They target different inputs. The web app handles uncontrolled user clips (`≥ 10 s` for spectral/gaze stability, `≥ 0.55` pose coverage). The proposed studio pilot targets short scripted holds (`frog_pose_fg`, `tree_pose_tr`) where `10–12 s` risks fatigue, while fixed tripod framing justifies a stricter `≥ 0.90` pose target. We intentionally documented this mismatch in Task 7 (`D-03`, `D-04`) instead of silently weakening `configs/default.yaml`.

### Q7. *Why aren't there real-child autism screening claims if the project is called ASDInsight?*
> **Answer:** The name reflects the original research motivation — studying quantitative behavioural indicators *associated with* developmental analysis. During the technical audit, we verified that zero local datasets contain binary ASD-vs-TD diagnostic controls. Scientifically and ethically, you cannot train a diagnostic classifier without matched controls, clinical gold-standard labels, and IRB approval — so we kept the diagnostic endpoint disabled (`model_loaded: false`) and pivoted ML experimentation cleanly to verifiable, non-diagnostic motor activity recognition.

### Q8. *What security and privacy controls exist in the web application?*
> **Answer:** Salted `scrypt` password hashes, SHA-256 hashed session tokens in `HttpOnly; SameSite=Lax` cookies, double-submit CSRF tokens, per-IP sliding-window rate limiting on auth routes, strict per-user report ownership, auth-before-validation `401` handling, XML/HTML-escaped PDF and HTML reports, magic-byte upload checks, and `finally:`-guarded deletion of ephemeral video files. It is built for local demonstration — production hosting would additionally require HTTPS/TLS, externalized rate limiting, MFA, backups, and institutional privacy review.
