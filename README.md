# ASDInsight

**Exploratory Video-Based Behavioural Indicator & Motor Activity Research Prototype**

Version: `0.4.0` (proposed release baseline tag: `v0.5.0-demo`) · Python: `>=3.10,<3.11` (verified on `3.10.7`) · Tests: **`185/185` passed locally**

> **Important Non-Diagnostic Disclaimer:** ASDInsight is an exploratory academic research prototype for quantitative behavioural-indicator extraction and offline motor activity recognition. It is **not** a medical device, **not** clinically validated, **not** production-ready, and does **not** diagnose, screen for, or assess Autism Spectrum Disorder (ASD). No local dataset contains verified binary ASD-versus-typically-developing (TD) control labels, and the diagnostic endpoint intentionally reports `model_loaded: false` and `model_version: null` (`GET /api/v1/health`).

---

## Project Motivation & Objectives

Automated analysis of short movement videos presents major scientific and ethical challenges:
- **Privacy & missing control labels:** Public autism-related datasets rarely include matched ASD-vs-TD diagnostic controls, and raw videos (e.g., MMASD/MMASD+) are withheld upstream to protect child privacy.
- **Tracker domain mismatch:** Derived offline skeleton datasets (`ROMP2D` / `SMPL-24`) differ fundamentally from live webcam/video trackers (`MediaPipe Pose 33`).
- **Identity leakage & small-cohort overfitting:** Multiple clips per participant inflate random-split metrics and cause high-capacity models to memorize body size or background cues.

**ASDInsight's objectives are to:**
1. Provide a privacy-first, zero-retention video QA and interpretable behavioural-indicator extraction prototype.
2. Benchmark non-diagnostic 11-class motor activity recognition strictly offline using leak-free participant-grouped cross-validation.
3. Enforce strict separation between offline `ROMP2D` models and live `MediaPipe` video uploads (including **server-side fail-closed rejection**).
4. Prepare hardened `MediaPipe Pose 33` infrastructure and ethics documentation for a future consented adult-volunteer pilot.

---

## Current Research Scope (Strict Separation)

| Component | Modality & Scope | Current Status |
| --- | --- | --- |
| **Live Web App (`v0.4.0`)** | Ephemeral video upload / QA, MediaPipe Holistic indicators, PDF/HTML/JSON reports | Implemented & **live Chrome 159 QA verified** (`Task 12A`) |
| **ASD Diagnostic Screening** | Binary ASD-vs-TD classification | **Unavailable / intentionally disabled** (`model_loaded: false`, `model_version: null`) |
| **Offline `v1` Baseline (`Research Demo/Eval`)** | `MMASD ROMP2D` (`110` clips, `31` participants, `11` classes, `27` features) | Preserved (`SHA-256` intact); **live `video_upload` blocked server-side** (`HTTP 422`) |
| **Offline `v2` / `v3` Studies** | `MMASD ROMP2D` (`1,416` / `1,637` clips, isolated Stage 6.1B/6.1C) | Preserved locally offline (`PASS WITH CAVEATS`) |
| **Task 3/4 Temporal Benchmark (`Model Benchmark`)** | `MMASD ROMP2D` (`1,693` clips, `32` participants, `6` models, `3-fold` CV) | Read-only dashboard (`45/45` local checksums intact); **not live MediaPipe** |
| **Tasks 5A–5E MediaPipe Pipeline** | `MediaPipe Pose 33` (`15`-joint subset, `(64, 83)` sequences) | Code-hardened & synthetic-tested (`7/7`); **`0` real-person videos extracted** |
| **Tasks 6–7 Adult Pilot Governance** | Ethics pathway, protocol, and `D-01–D-10` decision register | Documentation complete; **all decisions `PENDING` institutional approval** |

---

## Key Implemented Features

- **Privacy-First Authentication & Security:** Local email/password registration & login (`scrypt` salted hashes, SHA-256 hashed session tokens in `HttpOnly; SameSite=Lax` cookies), double-submit CSRF protection, sliding-window auth rate limiting (`10` attempts / `60 s`), owner-scoped report isolation, and isolated local demo mode.
- **Zero-Retention Video Pipeline:** Magic-byte container verification (`.mp4`, `.mov`, `.avi`, `.webm`, `150 MB` cap), single-`VideoCapture` streaming decoding (`15 FPS` target, `O(1)` brightness/blur QA), per-check `PASS`/`WARN`/`FAIL` breakdown tables with remediation hints, real XHR upload progress bar, Cancel/Retry/Replace recovery, and `finally:`-guarded temp deletion.
- **Server-Side Domain Compatibility Guard:** `validate_research_activity_domain_compatibility()` in `research_activity.py` and `service.py` enforces **fail-closed rejection** (`HTTP 422`) for live MediaPipe `video_upload` analyses and missing/ambiguous provenance when querying the `MMASD ROMP2D` `v1` research model — even if requests bypass the frontend UI. Cross-user isolation runs first (`HTTP 403`).
- **Reporting & History:** Server-verified, XML/HTML-escaped PDF, standalone HTML, and JSON exports (`X-Report-Provenance: server_verified`), plus searchable/filterable `Previous Reports` with loading, empty, no-match (`Clear Filters`), and error-retry states.
- **Research Dashboards:**
  - `Research & Datasets`: Live local availability across 5 datasets (`0` raw RGB videos).
  - `Research Demo` & `Research Evaluation` (`v1`): Overfitting callout (`0.9956` vs `0.5122`, gap `0.4834`), 27-feature inspector, ROMP2D-vs-MediaPipe warning, uncalibrated probability labels, `11×11` confusion matrices.
  - `Model Benchmark (Task 4)`: 6-model comparison, metric-leader cards, bar chart, `11×6` per-class F1 heatmap, `sing_and_clap_sac ↔ drumming_dr` callout, interactive `11×11` confusion matrices, and **anonymized participant-level accuracy distribution (`N=32`, zero raw IDs)**.

---

## Application Screenshots (Genuine Live Chrome 159 QA — Task 12A)

Captured on `2026-12-30` in isolated headless `Chrome/159.0.8154.59` against `http://127.0.0.1:8000` using non-person synthetic test data (`0` console errors, `0` uncaught JS exceptions).

| Sign In Gate (`1440×900`) | Authenticated Dashboard (`1440×900`) |
| :---: | :---: |
| ![Sign In Gate](docs/presentation/screenshots/01_auth_gate_desktop.png) | ![Dashboard](docs/presentation/screenshots/02_dashboard_desktop.png) |

| Task 4 Per-Class F1 Heatmap (`1440×900`) | Task 4 Confusion Matrix & Anonymized `N=32` Spread |
| :---: | :---: |
| ![Task 4 Per-Class Heatmap](docs/presentation/screenshots/09_task4_heatmap_desktop.png) | ![Task 4 Confusion Matrix and Participant Distribution](docs/presentation/screenshots/10_task4_cm_and_participants_desktop.png) |

| Mobile Responsive Layout (`390×844`) | Mobile Navigation Drawer Open (`390×844`) |
| :---: | :---: |
| ![Mobile Benchmark](docs/presentation/screenshots/07_model_benchmark_mobile_390.png) | ![Mobile Drawer Open](docs/presentation/screenshots/08_mobile_menu_open_390.png) |

*(Additional captures in `docs/presentation/screenshots/`: `03_video_qa_desktop.png`, `04_results_desktop.png`, `05_research_demo_desktop.png`, `06_model_benchmark_task4_desktop.png`.)*

---

## Technical Stack

- **Backend:** Python `3.10.7`, `FastAPI 0.162.5`, `Uvicorn 0.54.0`, `pydantic 2.14.4`, `pydantic-settings 2.15.0`, `pyyaml 6.0.3`, local `SQLite`
- **Frontend:** Vanilla HTML5 / CSS3 / ES6 JavaScript SPA (responsive breakpoints `920px`, `900px`, `720px`, ARIA states, `:focus-visible` keyboard focus rings)
- **Vision & Signals:** `opencv-contrib-python 4.11.0.86`, `mediapipe 0.10.21` (FaceMesh+Iris, Pose, Hands)
- **ML & Explainability:** `numpy 1.26.4`, `pandas 2.3.3`, `scipy 1.15.3`, `scikit-learn 1.7.2`, `joblib 1.5.3`, `shap 0.49.1`, custom NumPy exact-backprop `GRU` and dilated `Temporal CNN`
- **Reporting & Visuals:** `reportlab 4.5.1`, `html.escape()`, `matplotlib 3.10.8`
- **QA & Tooling:** `pytest 9.2.0`, `httpx 0.28.1`, Node.js (`node --check` syntax verification), SHA-256 manifests

---

## System Architecture

```text
APPLICATION LANE (v0.4.0 Local Web Prototype · model_loaded=false)
  Web SPA (HTML/CSS/JS) ──► FastAPI (scrypt Auth, CSRF, Rate Limit, SQLite)
                        ──► Ephemeral Video QA (Magic Bytes + Streaming OpenCV)
                        ──► MediaPipe Landmarks & Behavioural Indicators (v1.0.0)
                        ──► Escaped PDF / HTML / JSON Reports  (finally: deletes raw media)
                        ──► Server-Side Domain Guard (blocks video_upload on ROMP2D v1)

ISOLATED OFFLINE RESEARCH LANE (Read-Only JSON · Never Live MediaPipe Predictions)
  ├── v1 Baseline (110 clips, 31 subj, SHA-256 pinned, tracked in Git)
  ├── v2 / v3 Isolated Studies (1,416 / 1,637 clips, local git-ignored)
  ├── Task 3 / 4 Temporal Benchmark (1,693 clips, 32 subj, 6 models, local git-ignored)
  └── Task 5A–5E MediaPipe Pose 33 Pipeline (15-joint, (64,83) seq, synthetic-tested)
```

---

## Dataset Overview (Local Audit)

Zero local datasets contain verified binary **ASD-versus-TD** labels or local **raw RGB video files**:

| Dataset | Local Status | Parsed Scope | Raw Videos | ASD vs. TD Labels? | Key Limitation |
| --- | --- | --- | :---: | :---: | --- |
| **`MMASD`** | Present (skeleton) | `1,693` ROMP2D clips / `32` participants / `11` classes | `0` | **No** | Activity labels only; `drumming_dr = 32.2%`; native FPS unverified |
| **`DREAM`** | Present (sessions) | `3,121` sessions / `61` users (ADOS-G M1 `n=55`, M2 `n=6`) | `0` | **No** | Therapy cohort only (no TD controls); omits hips; deferred |
| **`ChildPlay_Gaze`** | Metadata only | `401` clip CSVs (YouTube ID proxies) | `0` | **No** | Gaze labels only; no local media |
| **`SSBD`** | Metadata only | `133` XML intervals across `75` video-ID proxies | `0` | **No** | Behaviour tags only; no local media |
| **`MMDB_RTN`** | Empty directory | `0` files present | `0` | **No** | Requires external authorization |

---

## Machine Learning Methodology & Task 4 Six-Model Comparison

### Participant-Grouped Evaluation
- **Split strategy:** `StratifiedGroupKFold(groups=subject_id)` assigns **all** clips from a participant to a single fold (`5-fold` on `v1`, `3-fold` on `Task 4`) to eliminate identity and background leakage.
- **Training-fold-only fitting:** Scaling, imputation, hyperparameter selection (inner grouped CV), augmentation, and neural early stopping are fitted strictly inside outer training participants.
- **Metric selection:** Pooled out-of-fold **Macro-F1** and **Balanced Accuracy** prevent `drumming_dr` (`545` clips, `32.2%`) from masking minority-class errors (`102–130` clips each).
- **Calibration honesty:** `probabilities_calibrated: false` across all models; `SVC` runs with `probability=False`.

### Task 4 Offline Temporal Benchmark (`MMASD ROMP2D` · `1,693` clips · `32` participants · `11` classes)

> *Offline `ROMP2D (SMPL-24)` sequences only — **NOT** live MediaPipe predictions, **NOT** externally validated, and **NOT** ASD screening.*

| Model | OOF Macro-F1 | Balanced Acc | Weighted F1 | Accuracy | Train Macro-F1 | Train–OOF Gap | Fold Std | `sac` F1 | Prob. Calibrated |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`svm_rbf`** | **`0.7821`** | **`0.7753`** | **`0.7991`** | `0.7974` | `0.9834` | `0.2013` | `0.0166` | **`0.5323`** | No (`False`) |
| **`random_forest`** | `0.7773` | `0.7636` | `0.7976` | **`0.8009`** | `0.9922` | `0.2149` | `0.0168` | `0.5181` | No |
| **`hist_gradient_boosting`** | `0.7567` | `0.7432` | `0.7832` | `0.7850` | `1.0000` | `0.2433` | **`0.0037`** | `0.4954` | No |
| **`logistic_regression`** | `0.7442` | `0.7619` | `0.7509` | `0.7437` | `0.9371` | **`0.1929`** | `0.0176` | `0.4983` | No |
| **`temporal_cnn`** | `0.7407` | `0.7503` | `0.7598` | `0.7590` | `0.9658` | `0.2251` | `0.0306` | `0.5041` | No |
| **`gru_sequence`** | `0.7206` | `0.7282` | `0.7432` | `0.7383` | `0.9826` | `0.2620` | `0.0369` | `0.4345` | No |

- **Preserved `v1` Baseline (`110` clips, `31` participants, `5-fold`):** `random_forest` OOF Macro-F1 `0.5122`, Balanced Acc `0.5182`, Training Macro-F1 `0.9956` (gap `0.4834`).
- **Key weakness:** `sing_and_clap_sac` (`113` clips) is lowest across every model (`0.4345–0.5323` F1), confused heavily with seated rhythmic `drumming_dr` (`545` clips; `30–60` `sac→dr`, `30–96` `dr→sac`).
- **Participant spread (`N=32`):** Individual accuracy ranges widely (`min 0.0000` on `gru_sequence` to `max 1.0000` on `random_forest`; mean `0.7230–0.7945`).

---

## Installation & Local Execution (Windows, PowerShell 5.1)

```powershell
# 1. Clone and create Python 3.10 virtual environment
git clone https://github.com/PragyaNishi/ASDInsight.git
cd ASDInsight
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version  # Tested on Python 3.10.7

# 2. Install pinned dependencies
python -m pip install --upgrade pip
pip install -e ".[dev]"

# 3. Optional: copy safe example env overrides (no secrets)
Copy-Item .env.example .env

# 4. Start the local server (recommended without --reload for demos)
.\.venv\Scripts\uvicorn.exe asdinsight.web.app:app --host 127.0.0.1 --port 8000
```

- **Web UI:** `http://127.0.0.1:8000/` → click **Continue in Local Demo Mode** or create a local account.
- **Health Endpoint:** `http://127.0.0.1:8000/api/v1/health` → confirms `model_loaded: false`, `model_version: null`, `ephemeral_only: true`.
- **Zero-camera test:** Inside **Video Analysis**, expand *Advanced Research Mode: Analyze Pre-Extracted Skeleton Sequence JSON* → **Load Synthetic Verification Sequence** → **Analyze Skeleton JSON**.

*(Fresh clean-clone installation has **not** been separately executed during Task 13; steps match `pyproject.toml` and `.github/workflows/ci.yml`.)*

---

## Automated Testing & Artifact Requirements

```powershell
# Complete Python test suite (185/185 passing in this local workspace)
.\.venv\Scripts\python.exe -m pytest -q --tb=short

# JavaScript syntax check
node --check src\asdinsight\web\static\app.js

# Dependency consistency check
.\.venv\Scripts\python.exe -m pip check
```

> **Fresh-Clone / CI Reproducibility Note:** The repository tracks only the approved `v1` artifact (`artifacts/models/research_mmasd_activity_romp2d_110/`, SHA-256 `855c67cf5dc2457fd3d8cacecbfa8dd068798a9caa47458f933b2143f782f4b5`). The **Task 4** directory (`artifacts/models/research_mmasd_temporal_task4_v1/`, `45` files) and `data/raw/` are intentionally **git-ignored** and remain local only. Consequently, `tests/test_temporal_evaluation.py` (which loads real Task 4 JSON reports directly) requires those local Task 4 artifacts and **will fail on a fresh clone / GitHub Actions run** without them. Re-running offline `MMASD` training requires authorized local access to `data/raw/mmasd`.

---

## Research Limitations, Privacy & Ethics

- **Non-diagnostic & unvalidated:** No ASD-vs-TD diagnostic labels exist locally; no clinical validation has been performed.
- **ROMP2D ≠ MediaPipe:** Live `video_upload` uses `auto` torso-length normalization, `15 FPS` subsampling, `Pose 33` landmarks, and active face/iris features — incompatible with `MMASD ROMP2D` (`shoulder_width`, assumed `30 FPS`, `SMPL-24`, zero face/iris/audio).
- **Zero real-person MediaPipe training data:** `Tasks 5A–5E` are synthetic-test verified only.
- **Overfitting & uncalibrated probabilities:** `0.193–0.262` train-to-OOF gaps (`Task 4`), `0.4834` (`v1`), `probabilities_calibrated: false`.
- **Ethics pending:** All 10 supervisor decisions (`D-01–D-10`) in [task7_supervisor_decision_register.md](docs/research/task7_supervisor_decision_register.md) remain `PENDING`. No children, clinical cohorts, or unconsented videos may be processed.
- **Local-only hosting:** Single-process SQLite and in-memory rate limiting are for local demonstration only.

See [asdinsight_remaining_limitations.md](docs/release/asdinsight_remaining_limitations.md) for the complete A–F limitation matrix and [asdinsight_release_notes.md](docs/release/asdinsight_release_notes.md) for release notes.

---

## Future Research Roadmap (`[PROPOSED / PENDING]`)

1. **Governance & Protocol Freeze:** Resolve `D-01–D-10`, obtain IRB/REC ethics approval, official consent forms, encrypted storage, and separate pilot QA config (`6–8 s`, `pose ≥ 0.90`).
2. **Consented Adult-Volunteer Pilot:** Record `N = 12–16` healthy adults (`18+`, audio stripped, unmirrored `1280×720`, `30.00 fps` CFR, `2` trials × `11` classes) using pseudonymous IDs.
3. **MediaPipe-Native Training & Viewpoint Audit:** Extract `(64, 83)` sequences via `Tasks 5A–5E`, evaluate grouped CV baselines, frontal vs. oblique views, and `sing_and_clap_sac ↔ drumming_dr` separability.
4. **Calibration & External Validation:** Expand cohort size, add participant-grouped probability calibration, and conduct independent external validation before making broader generalization claims.

---

## Repository Structure

```text
ASDInsight/
├── .github/workflows/ci.yml                 # Python 3.10 + Node CI workflow
├── artifacts/models/
│   └── research_mmasd_activity_romp2d_110/  # Tracked v1 artifact (SHA-256 pinned, non-diagnostic)
├── configs/                                 # default.yaml, training.yaml, experiment configs
├── docs/
│   ├── presentation/                        # 14-slide PPTX, script, overview & Task 12A screenshots
│   ├── release/                             # Release notes, limitations, demo readiness & QA checklist
│   ├── research/                            # Task 6 supervisor package & Task 7 decision register
│   └── research_planning/                   # Task 5C adult motor-activity protocol
├── src/asdinsight/
│   ├── data/                                # Dataset adapters, temporal_mmasd.py, mediapipe_activity_dataset.py
│   ├── features/                            # Behavioural indicators (1.0.0) & isolated v2/v3 research modules
│   ├── landmarks/                           # MediaPipe wrapper, harmonization & normalization
│   ├── models/                              # research_activity.py, Task 4 temporal models & eval reader
│   ├── reporting/                           # XML/HTML-escaped PDF & HTML report generators
│   ├── video/                               # Container validation, streaming decode & O(1) QA
│   └── web/                                 # FastAPI app, SQLite store, CSRF/auth, static SPA
├── tests/                                   # 185 automated tests (unit, security, compatibility, UI contract)
├── .env.example                             # Safe example environment overrides (no secrets)
├── .gitignore                               # Protects .venv, .env, data/, tmp/, reports/, Task 4 artifacts
└── pyproject.toml                           # Pinned Python 3.10 dependencies
```
