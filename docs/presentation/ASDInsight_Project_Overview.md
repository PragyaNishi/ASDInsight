# ASDInsight — Project Overview (Academic & Portfolio Reference)

**Version:** `0.4.0`  
**Classification:** Exploratory, non-diagnostic academic research prototype  
**Diagnostic Endpoint Contract:** `GET /api/v1/health` → `model_loaded: false`, `model_version: null`, `ephemeral_only: true`  
**Presentation Deck:** [ASDInsight_Academic_Presentation.pptx](./ASDInsight_Academic_Presentation.pptx)  
**Demonstration Script:** [ASDInsight_Demonstration_Script.md](./ASDInsight_Demonstration_Script.md)

---

## 1. Project Summary

**ASDInsight** is a privacy-first, locally runnable research platform that separates three distinct responsibilities:

1. **Ephemeral Video Quality Assessment & Behavioural Indicator Extraction:** Single-pass OpenCV streaming QA, MediaPipe landmark extraction, interpretable upper-body indicators (gaze/head, repetitive motion, gestures, conditional response-to-name, exploratory facial affect), and escaped PDF/HTML/JSON report generation — with zero raw video retention.
2. **Leak-Free Offline Motor Activity Benchmarking (`MMASD ROMP2D`):** Reproducible, non-diagnostic 11-class motor activity recognition experiments using strict participant-grouped cross-validation (`StratifiedGroupKFold`, `groups=subject_id`), culminating in the **Task 4** six-model benchmark (`1,693` clips, `32` participants) presented in an interactive, anonymized web dashboard (`Task 8`).
3. **Prepared MediaPipe Pose 33 Research Infrastructure (`Tasks 5A–5E`):** A hardened, synthetic-test-verified extraction and preprocessing pipeline (`mediapipe_pose33_activity_v1`, 15-joint subset, `(64, 83)` sequences) plus supervisor-ready adult-volunteer ethics and protocol packages (`Tasks 6–7`), pending institutional approval prior to any real-person recording.

ASDInsight is **not** a medical device, **not** clinically validated, **not** production-ready, and does **not** diagnose or screen for Autism Spectrum Disorder (ASD).

---

## 2. Technical Stack (Verified in `.venv`)

| Layer | Technologies |
| --- | --- |
| **Runtime & Packaging** | Python `3.10.7` (`>=3.10,<3.11`), `pyproject.toml`, `pydantic 2.14.4`, `pydantic-settings 2.15.0`, `pyyaml 6.0.3` |
| **Backend & Security** | `FastAPI 0.162.5`, `Uvicorn 0.54.0`, `SQLite` (local persistent state), salted `scrypt` password hashing, `HttpOnly` session cookies, double-submit CSRF, per-IP rate limiting |
| **Frontend** | Vanilla HTML5 / CSS3 / ES6 JavaScript SPA (responsive breakpoints `920px`, `900px`, `720px`, ARIA states, `:focus-visible` keyboard focus rings) |
| **Video & Computer Vision** | `opencv-contrib-python 4.11.0.86`, `mediapipe 0.10.21` (FaceMesh+Iris, Pose, Hands) |
| **ML, Numerics & Explainability** | `numpy 1.26.4`, `pandas 2.3.3`, `scipy 1.15.3`, `scikit-learn 1.7.2`, `joblib 1.5.3`, `shap 0.49.1`, custom NumPy exact-backprop `GRU` & dilated `Temporal CNN` |
| **Reporting & Visualization** | `reportlab 4.5.1` (XML-escaped PDF), standalone `html.escape()` HTML, structured JSON, `matplotlib 3.10.8` |
| **Testing & Tooling** | `pytest 9.2.0`, `httpx 0.28.1` (`185/185` passing locally), Node.js `v24.11.0` (`node --check` syntax verification), SHA-256 artifact manifests |

---

## 3. Major Implemented Modules

| Module / Path | Responsibility | Status |
| --- | --- | --- |
| `src/asdinsight/video/` | Magic-byte container validation, single-`VideoCapture` streaming, O(1) brightness/blur QA | Implemented (`synthetic-verified`) |
| `src/asdinsight/landmarks/` | MediaPipe backend wrapper, harmonization, cross-dataset `shoulder_width` normalization | Implemented (`real-person pending`) |
| `src/asdinsight/features/` | Behavioural indicators (`1.0.0`), missingness gating; isolated `pose_activity_v2` & `v3` research modules | Implemented & isolated |
| `src/asdinsight/data/` | Dataset adapters/registry (`MMASD`, `DREAM`, `ChildPlay_Gaze`, `SSBD`, `MMDB_RTN`), `temporal_mmasd.py` (`Task 3`), `mediapipe_activity_dataset.py` (`Tasks 5A–5E`) | Implemented (`185/185` tests locally) |
| `src/asdinsight/models/` | Leak-free calibration, `research_activity.py` (`v1`, incl. server-side fail-closed `video_upload` guard), `temporal_models.py` & `task4_train_compare.py` (`Task 4`), `temporal_evaluation.py` (`Task 8` anonymized reader) | Implemented & checksum-verified |
| `src/asdinsight/reporting/` | XML-escaped ReportLab PDF & standalone HTML reports with provenance headers | Implemented |
| `src/asdinsight/web/` | FastAPI app, SQLite store, auth/CSRF/rate-limit middleware, multi-view SPA incl. upload progress, QA tables, Previous Reports toolbar, `Research Demo`/`Evaluation`, `Model Benchmark (Task 4)` | Implemented (`Chrome 159 QA verified`) |
| `docs/research/` & `docs/research_planning/` | `Task 5C` adult protocol, `Task 6` supervisor review package, `Task 7` decision register (`D-01–D-10`, all `PENDING`) | Complete documentation |
| `docs/release/` | `asdinsight_demo_readiness.md`, `asdinsight_final_demo_checklist.md`, `asdinsight_release_notes.md`, `asdinsight_remaining_limitations.md` | Complete documentation |

---

## 4. Research Methodology

1. **Dataset Honesty Audit:** Audited all five local dataset directories — zero contain verified ASD-vs-TD diagnostic controls and zero contain raw RGB videos. Cross-dataset merging was explicitly rejected to prevent severe source-dataset confounding.
2. **Participant-Grouped Cross-Validation:** Every clip from a given `subject_id` remains in a single fold (`5-fold` on `v1` `110` clips / `31` participants; `3-fold` on `Task 4` `1,693` clips / `32` participants) to prevent identity/background leakage.
3. **Training-Fold-Only Preprocessing:** Scaling, imputation, hyperparameter tuning (inner grouped CV), augmentation, and neural early-stopping splits are fitted strictly inside training participants only.
4. **Honest Calibration & Metric Selection:** `SVC` disables ungrouped Platt scaling (`probability=False`). Primary evaluation uses pooled out-of-fold **Macro-F1** and **Balanced Accuracy** to prevent `drumming_dr` (`32.2%`) from masking minority-class errors.
5. **Reproducibility & Preservation:** Fixed random seeds, persisted splits (`cv_splits.json`), `allow_pickle=False` `.npz` exports, and verified SHA-256 manifests (`v1`: `855c67cf5dc2457fd3d8cacecbfa8dd068798a9caa47458f933b2143f782f4b5`; `Task 4`: `45/45` intact).

---

## 5. Key Evaluation Results (Offline `MMASD ROMP2D` Only)

### Task 4 Temporal Benchmark (`1,693` clips · `32` participants · `11` classes · `3-fold` grouped CV)

| Model | OOF Macro-F1 | Balanced Acc | Weighted F1 | Accuracy | Train Macro-F1 | Train–OOF Gap | Fold Std | `sac` F1 | Prob. Calibrated |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`svm_rbf`** | **`0.7821`** | **`0.7753`** | **`0.7991`** | `0.7974` | `0.9834` | `0.2013` | `0.0166` | **`0.5323`** | No (`False`) |
| **`random_forest`** | `0.7773` | `0.7636` | `0.7976` | **`0.8009`** | `0.9922` | `0.2149` | `0.0168` | `0.5181` | No |
| **`hist_gradient_boosting`** | `0.7567` | `0.7432` | `0.7832` | `0.7850` | `1.0000` | `0.2433` | **`0.0037`** | `0.4954` | No |
| **`logistic_regression`** | `0.7442` | `0.7619` | `0.7509` | `0.7437` | `0.9371` | **`0.1929`** | `0.0176` | `0.4983` | No |
| **`temporal_cnn`** | `0.7407` | `0.7503` | `0.7598` | `0.7590` | `0.9658` | `0.2251` | `0.0306` | `0.5041` | No |
| **`gru_sequence`** | `0.7206` | `0.7282` | `0.7432` | `0.7383` | `0.9826` | `0.2620` | `0.0369` | `0.4345` | No |

- **Preserved `v1` Baseline (`110` clips · `31` participants · `5-fold` grouped CV):** `random_forest` OOF Macro-F1 `0.5122`, Balanced Acc `0.5182`, Training Macro-F1 `0.9956` (gap `0.4834`).
- **Key Error Pattern:** `sing_and_clap_sac` (`113` clips) is the weakest class across all six models (`0.4345–0.5323` F1), showing heavy bidirectional confusion with `drumming_dr` (`545` clips; `30–60` `sac→dr`, `30–96` `dr→sac`).
- **Participant Variance (`N=32`):** Mean participant accuracy ranges from `0.7230` (`logistic_regression`) to `0.7945` (`random_forest`), with wide individual ranges (`0.0000–1.0000` depending on model; anonymized in the web UI).

*Source files: `artifacts/models/research_mmasd_temporal_task4_v1/{task4_comparison_summary.json, */evaluation_report.json}` and `artifacts/models/research_mmasd_activity_romp2d_110/evaluation_results.json`.*

---

## 6. Project Authorship & Scope of Contributions

Based on the repository's commit history (`ce66aff` down through Phase 1–5 commits) and workspace tasks (Tasks 1–11), ASDInsight was developed as an individual software engineering and ML research prototype covering:
- Full-stack FastAPI + vanilla SPA application, security hardening, and zero-retention video processing.
- Automated QA, behavioural feature engineering, and missingness-gating fixes.
- Multi-dataset audit, participant-grouped ML pipelines, exact-backprop NumPy temporal models (`GRU` / `Temporal CNN`), and forensic reproducibility auditing.
- Hardened MediaPipe Pose 33 extraction pipeline (`Tasks 5A–5E`), adult-volunteer research planning docs (`Tasks 6–7`), interactive `Model Benchmark` UI (`Task 8`), and demo/presentation packaging (`Tasks 9–11`).

No external collaborators, IRB approvals, clinical partnerships, completed human data collection, or cloud deployments are claimed.

---

## 7. Current Limitations

- **Non-diagnostic:** Zero binary ASD-vs-TD datasets locally; `model_loaded: false`, `model_version: null`.
- **No live MediaPipe activity classifier:** `0` real-person MediaPipe videos extracted; `ROMP2D ≠ MediaPipe Pose 33`.
- **Overfitting & variance:** `0.193–0.262` train-to-OOF Macro-F1 gaps (`Task 4`), `0.4834` (`v1`), `N=32` participants, unverified native `MMASD` FPS.
- **Imbalance & class overlap:** `drumming_dr = 32.2%`; `sing_and_clap_sac` F1 `≤ 0.5323`.
- **Uncalibrated probabilities:** `probabilities_calibrated: false` across all models.
- **Live Chrome 159 QA verified (`Task 12A`):** Executed against `http://127.0.0.1:8000` with `0` console errors and `10` genuine screenshots; `.global-disclaimer` wrapping defect fixed and re-verified. Optional adult-volunteer video upload remains `NOT RUN`.
- **Fresh-clone CI note:** `tests/test_temporal_evaluation.py` depends on git-ignored local Task 4 artifacts (`artifacts/models/research_mmasd_temporal_task4_v1/`).
- **Pending ethics governance:** All `Task 7` supervisor decisions (`D-01–D-10`) remain `PENDING`.
- **Local-only architecture:** Single-process SQLite and in-memory rate limiter are unsuitable for multi-worker public hosting without TLS, external stores, MFA, and DPO governance.

---

## 8. Future Development Roadmap (`[PROPOSED / PENDING]`)

1. **Baseline Freeze (`v0.5.0-demo`):** Resolve CI's git-ignored Task 4 artifact dependency before running clean GitHub Actions builds.
2. **Phase 1 — Governance & Protocol Freeze:** Resolve `Task 7` decisions (`D-01–D-10`), obtain IRB/REC approval and official consent forms, define approved encrypted storage & retention, and separate the pilot QA config (`6–8 s`, `pose ≥ 0.90`) from `configs/default.yaml`.
3. **Phase 2 — Consented Adult-Volunteer Pilot:** Record `N=12–16` healthy adults (`18+`, audio stripped, unmirrored `1280×720`, `30.00 fps` CFR, `2` trials × `11` classes) using pseudonymous IDs (`AP01..AP16`).
4. **Phase 3 — MediaPipe-Native Training & Viewpoint Audit:** Extract `(64, 83)` sequences via the hardened `Task 5A–5E` pipeline, quantify dropout/jitter, train participant-grouped classical & temporal baselines, and evaluate frontal vs. oblique views and `sac ↔ dr` separability.
5. **Phase 4 — Generalization & Calibration:** Expand to larger multi-site cohorts, add participant-grouped probability calibration, and pursue external validation before making any broader generalization claims.
