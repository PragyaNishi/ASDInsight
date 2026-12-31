<div align="center">

# ASDInsight

### AI-Powered Human Movement Analysis & Motor Activity Recognition

*A research-oriented machine learning and computer vision platform for video-based movement analysis, participant-independent activity recognition, and interpretable behavioral measurements.*

<br>

[![CI](https://github.com/PragyaNishi/ASDInsight/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/PragyaNishi/ASDInsight/actions/workflows/ci.yml)
![Python 3.10](https://img.shields.io/badge/Python-3.10-0F172A?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.162.5-0F766E?logo=fastapi&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.21-0D9488)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-3730A3?logo=scikitlearn&logoColor=white)
![Macro-F1](https://img.shields.io/badge/RBF--SVM_Macro--F1-79.69%25-3730A3)
![Local Tests](https://img.shields.io/badge/Tests-209_passed-0F766E)

<br>

[Overview](#overview) · [Showcase](#application-showcase) · [Datasets](#six-dataset-ecosystem) · [Results](#verified-model-benchmark-results) · [Architecture](#system-architecture) · [Quick Start](#repository-structure--installation) · [Limitations](#limitations--future-research)

</div>

---

## Overview

**ASDInsight** integrates computer vision, temporal skeleton preprocessing, kinematic feature engineering, machine learning, interactive offline research inference, and structured reporting inside a unified web application.

It deliberately enforces **two separated workflows** so pose-tracking domains are never mixed:

1. **Video Analysis *(MediaPipe)*:** Upload a supported video, run quality checks, extract MediaPipe landmarks and interpretable movement measurements, and export structured PDF, HTML, or JSON reports.
2. **Offline Research Inference *(ROMP2D)*:** Select an authorized offline MMASD ROMP2D skeleton sample or submit compatible skeleton JSON to run checksum-verified trained activity-recognition models with calibrated uncertainty handling.

Live MediaPipe videos are **not** classified by the offline MMASD ROMP2D models — incompatible inputs are rejected server-side (`HTTP 422`).

> **Scope notice:** ASDInsight is a completed academic and portfolio research prototype for motor activity analysis only — not a diagnostic, screening, or clinically validated system. The diagnostic endpoint intentionally reports `model_loaded: false`.

### Research Highlights

| **1,693** | **32** | **11** | **6** | **6** | **79.69%** | **+3.38 pp** | **209** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MMASD Clips | Participants | Activity Classes | Benchmarked Models | Dataset Sources | Optimized RBF-SVM Mean Macro-F1 *(8 partitions)* | Macro-F1 Gain vs. Matched Baseline *(76.31%)* | Passing Local Automated Tests |

---

## Application Showcase

Primary visuals captured in headless Chrome using authorized offline MMASD samples *(training-cohort functional demonstrations, not independent test accuracy)* and non-person synthetic verification inputs.

### Primary Workspace

| Research Dashboard | Offline Research Inference Studio |
| :---: | :---: |
| ![ASDInsight authenticated Research Dashboard](docs/presentation/screenshots/task22c/02_dashboard_desktop_1440.png) | ![ASDInsight Offline Research Inference Studio](docs/presentation/screenshots/task22c/03_inference_studio_1440.png) |
| *Unified workspace separating Video Analysis from offline ROMP2D research inference with quick navigation and system status.* | *Model selector displaying SHA-256-verified candidates, compatibility guards, and opaque sample selection.* |

### Inference, Calibration & Evaluation

| RBF-SVM Decision Margins | Calibrated Random Forest & Abstention | Model Evaluation Dashboard |
| :---: | :---: | :---: |
| ![Optimized RBF-SVM prediction showing raw uncalibrated decision margins](docs/presentation/screenshots/task22c/04_svm_prediction_1440.png) | ![Calibrated Random Forest uncertainty abstention banner](docs/presentation/screenshots/task22c/06_rf_abstention_1440.png) | ![Model Evaluation dashboard with metric tabs and confusion matrix](docs/presentation/screenshots/task22c/07_model_eval_1440.png) |
| *Training-cohort smoke inference reporting raw uncalibrated RBF-SVM margins (never disguised as `%` confidence).* | *Temperature-scaled RF (`T = 0.6387`) abstaining when top probability (`78.11%`) falls below the `95%` threshold.* | *Interactive metric tabs, raw/row-normalized confusion matrix, 5-partition comparison, and reliability diagram.* |

### Datasets, Video QA & Mobile Layout

| Six-Source Dataset Explorer | Video Quality Check *(Synthetic MP4)* | Mobile Interface *(390 px)* |
| :---: | :---: | :---: |
| ![Dataset Explorer showing all six investigated dataset sources](docs/presentation/screenshots/task22c/08_dataset_explorer_1440.png) | ![Video quality check results on a disposable synthetic MP4](docs/presentation/screenshots/task22c/09_video_analysis_qa_1440.png) | ![Responsive mobile view of Research Inference Studio](docs/presentation/screenshots/task22c/10_mobile_390.png) |
| *Filterable catalog distinguishing training data, parsed session data, metadata-only sources, and pending access.* | *Per-check QA breakdown on a non-person synthetic clip (`640×480`, `11 s`, `15 FPS`) with temporary-file cleanup.* | *Responsive layout adapted for phone viewports.* |

<details>
<summary><strong>View additional screenshots (Sign-In, Calibrated RF Prediction, Video Results)</strong></summary>

<br>

| Viewport-Fit Sign-In | Calibrated RF Prediction | Analysis Results & Export |
| :---: | :---: | :---: |
| ![ASDInsight sign-in screen](docs/presentation/screenshots/task22c/01_auth_desktop_1440.png) | ![Calibrated Random Forest prediction at 99.88% confidence](docs/presentation/screenshots/task22c/05_rf_calibrated_prediction_1440.png) | ![Video analysis results view](docs/presentation/screenshots/task22c/11_video_results_1440.png) |
| *`100dvh` responsive authentication screen with local demo access.* | *Training-cohort Arm Swing sample returning calibrated RF probability (`99.88%`).* | *Structured movement measurements and escaped PDF/HTML/JSON report export.* |

</details>

---

## Core Application Features

| Category | Implemented Capabilities |
| :--- | :--- |
| **Video Ingestion & QA** | Container/magic-byte validation, OpenCV streaming decoding, brightness/blur/duration/framing quality checks, and automatic deletion of temporary uploaded videos. |
| **Pose & Temporal Processing** | MediaPipe Pose 33 / FaceMesh+Iris / Hands landmark extraction, movement measurements, canonical skeleton normalization, and mask-aware temporal preprocessing. |
| **Feature Engineering & ML** | Kinematic summary and bilateral rhythm features, six benchmarked classical and NumPy neural sequence models, participant-grouped CV, and targeted class optimization. |
| **Offline Research Inference** | Interactive Research Inference Studio, SHA-256-verified model registry, opaque sample identifiers, compatible skeleton JSON API, and uncertainty abstention. |
| **Evaluation & Calibration** | Interactive model comparison, per-class metrics, raw/row-normalized confusion matrices, repeated grouped-partition tables, and SVG reliability diagram for temperature-scaled RF. |
| **Data & Exploration** | Six-source Dataset Explorer with category filters separating usable training sequences from parsed, metadata-only, and pending resources. |
| **Accounts & Reporting** | Salted `scrypt` authentication, user profiles, local demo mode, account-scoped report history with search/filter/reopen/delete, and ReportLab PDF, HTML, and JSON exports. |
| **Responsive Interface** | Midnight Navy / Indigo / Teal design system, collapsible grouped sidebar, internal back navigation, keyboard focus states, and mobile-responsive layouts. |

---

## Six-Dataset Ecosystem

ASDInsight maintains a modular adapter architecture so heterogeneous formats, coordinate conventions, and annotation schemas are inspected independently rather than merged into one supervised dataset.

| Dataset | Project Usage | Verified Local Scope | Data Category |
| :--- | :--- | :--- | :--- |
| **MMASD** | Primary motor activity recognition training and evaluation | `1,693` ROMP2D clips, `32` participants, `11` activity classes | **Model-training data** *(sole benchmark source)* |
| **DREAM** | Parsed Kinect/session data and adapter integration | `3,121` session JSONs + `2` metadata JSONs (`3,123` JSON / `3,126` total files); `61` published participants | **Parsed & integrated** *(not used in training)* |
| **ChildPlay Gaze** | Metadata processing and exploratory research | `401` parsed clip records (`409` CSV / `414` total files; `0` frames) | **Metadata-only** |
| **SSBD** | Behavioral annotation parsing and exploration | `133` annotated intervals across `75` XML files (`80` total files; `0` frames) | **Metadata-only** |
| **MMDB / Response-to-Name** | Adapter preparation and future authorized access | `0` local files | **Access pending** |
| **Enhanced-MMASD (MMASD+)** | Potential MediaPipe research source pending permission and schema verification | `0` local files; fail-closed adapter ready (`ASD_Label` stripped) | **Authorization & schema pending** |

> Only **MMASD ROMP2D** supplies the supervised motor activity recognition benchmark results reported below. No raw MMASD participant videos exist locally, and no incompatible datasets or synthetic samples were merged to inflate training data.

<details>
<summary><strong>View the 11 MMASD motor activity classes (`1,693` clips · `32` participants)</strong></summary>

| # | Motor Activity | Code | # | Motor Activity | Code |
| :---: | :--- | :---: | :---: | :--- | :---: |
| 1 | Arm Swing | `arm_swing_as` | 7 | Maracas Shaking | `maracas_shaking_ms` |
| 2 | Body Swing | `body_swing_bs` | 8 | Sing and Clap | `sing_and_clap_sac` |
| 3 | Chest Expansion | `chest_expansion_ce` | 9 | Squat | `squat_sq` |
| 4 | Drumming | `drumming_dr` | 10 | Tree Pose | `tree_pose_tr` |
| 5 | Frog Pose | `frog_pose_fg` | 11 | Twist Pose | `twist_pose_tw` |
| 6 | Maracas Forward Shaking | `maracas_forward_shaking_mfs` | | | |

</details>

---

## Machine Learning Methodology

Every supervised experiment follows a participant-independent pipeline designed to avoid subject leakage and optimistic validation scores:

1. **Skeleton Sequence Ingestion:** Parse MMASD ROMP2D sequences while preserving participant, session, and clip identifiers.
2. **Missing-Joint Handling:** Track joint validity masks explicitly without fabricating missing detections.
3. **Subject Tracking:** Retain target-person continuity across clip frames.
4. **Coordinate Normalization:** Center and scale skeletons relative to body geometry to reduce position and camera-scale drift.
5. **Mask-Aware Temporal Resampling:** Normalize variable-length sequences onto a consistent temporal grid while respecting invalid frames.
6. **Kinematic Feature Engineering:** Compute joint angles, velocities, bilateral coordination, and rhythmic motion descriptors.
7. **Training-Fold-Only Preprocessing:** Fit scaling, feature filtering, hyperparameter tuning, augmentation, and early stopping strictly inside training participants.
8. **Participant-Grouped Validation:** Use `StratifiedGroupKFold` grouped by participant so no subject appears in both train and validation splits.
9. **Model Optimization & Research Inference:** Evaluate repeated distinct grouped partitions and serve checksum-verified offline models behind domain-compatibility checks.

### Representation Dimensions

| Representation | Dimensions | Purpose |
| :--- | :---: | :--- |
| Canonical temporal skeleton | `15` joints × `2D` coordinates | Shared joint topology across sequence models |
| Resampled sequence length | `64` temporal frames | Fixed temporal window for neural sequence classifiers |
| Per-step temporal features | `83` features / step | Input sequence representation `(64, 83)` for GRU & Temporal CNN |
| Classical summary features | `215` features | Initial comparative benchmark baseline |
| Extended kinematic features | `243` features | Bilateral coordination/rhythm features & calibrated RF candidate |
| Optimized activity features | `255` features | Final RBF-SVM with targeted activity discrimination |
| Common-joint research features | `102` features | Compact cross-domain source benchmark *(ROMP2D only)* |

*Both **GRU** and **Temporal CNN** are custom **NumPy** implementations with analytical backpropagation gradients — no PyTorch or TensorFlow runtime is used.*

---

## Verified Model Benchmark Results

### Initial Six-Model Comparative Benchmark

*Three-fold participant-grouped cross-validation on MMASD ROMP2D (`1,693` clips, `32` participants, `11` classes).*

| Model | Macro-F1 | Balanced Accuracy | Accuracy |
| :--- | :---: | :---: | :---: |
| **RBF-SVM** | **78.21%** | **77.53%** | 79.74% |
| **Random Forest** | 77.73% | 76.36% | **80.09%** |
| **Histogram Gradient Boosting** | 75.67% | 74.32% | 78.50% |
| **Logistic Regression** | 74.42% | 76.19% | 74.37% |
| **Temporal CNN** *(NumPy)* | 74.07% | 75.03% | 75.90% |
| **GRU** *(NumPy)* | 72.06% | 72.82% | 73.83% |

*Macro-F1 and balanced accuracy are emphasized over raw accuracy because `drumming_dr` represents `545` of `1,693` clips (`32.2%`). These initial single-split three-fold results are kept separate from the repeated eight-partition optimization study below.*

---

## Final Model Optimization

To test stability across different participant splits rather than one fixed partition, subsequent optimization evaluated **8 genuinely distinct** three-fold participant-grouped partitions (`5` control partitions + `3` unseen sensitivity partitions; mean pairwise Jaccard distance `0.7029`, zero participant overlap).

| Metric | Matched Baseline | Optimized RBF-SVM |
| :--- | :---: | :---: |
| **Mean Macro-F1** | 76.31% | **79.69%** |
| **Macro-F1 standard deviation** | 1.49 pp | **1.05 pp** |
| **Participant-grouped partitions** | 8 | 8 |

- **+3.38 percentage points** absolute Macro-F1 improvement over the matched baseline (`76.31% → 79.69%`; `76.25% → 79.57%` on the 5 control partitions).
- **255-dimensional** optimized kinematic representation paired with **tempered inverse-frequency class weighting** (`p = 0.5`) and targeted arm/wrist discrimination features.
- **~48.7% reduction** in `Drumming → Sing and Clap` false positives relative to the earlier oversampling SVM candidate (`68.5 → 35.12` mean errors across 8 partitions; `67.8 → 36.6` on the 5 control partitions).
- **Honest weak-class outcome:** `Sing and Clap` (`113` clips across `11/32` participants) remains difficult to separate from seated rhythmic drumming, and its F1 score (`55.27%` across 8 partitions; `55.02%` on 5 control partitions) did not consistently surpass the original baseline (`57.10%` / `57.70%`).

### Compact Common-Joint Research Representation (`102` Features)

Evaluated strictly on the **MMASD ROMP2D source domain** across the 5 control partitions:

- **79.43% ± 1.06%** mean Macro-F1 (`15.85 pp` train-to-OOF gap, down from `18.08 pp` for the 255-feature SVM).
- **60% feature reduction** relative to the 255-feature representation (`255 → 102` features).
- Does **not** establish independent external validation or live MediaPipe compatibility.

---

## Model Calibration & Offline Research Inference

Probability calibration is treated separately from classification margin scoring:

| Metric *(Temperature-Scaled Random Forest, 243 Features)* | Value |
| :--- | :---: |
| Learned median temperature (`T`, inner-OOF grouped CV) | **0.6387** |
| Expected Calibration Error (`ECE`, 10-bin) | **0.0419** *(down from `0.1743` raw)* |
| Brier Score | **0.3076** *(down from `0.3474` raw)* |
| Negative Log-Likelihood (`NLL`) | **0.7485** *(down from `0.8350` raw)* |
| Selective Accuracy *(vs. `80.10%` unfiltered)* | **85.93%** *(+5.83 pp)* |
| Coverage *(at `0.85` target coverage)* | **85.66%** |

- **RBF-SVM vs. Random Forest outputs:** Uncalibrated RBF-SVM decision margins are rendered as raw margin scores and never formatted as confidence percentages. Only the temperature-scaled Random Forest outputs calibrated probabilities alongside thresholded **uncertainty abstention**.
- **Offline research inference backend:**
  - Trusted model registry (`GET /api/v1/research/models`) with **SHA-256 checksum verification** before loading artifacts.
  - Opaque sample-token browser (`GET /api/v1/research/offline/samples`) and CSRF-protected prediction endpoint (`POST /api/v1/research/offline/predict`).
  - Strict input-schema, feature-order, and domain-compatibility validation returning safe unavailable/error responses when artifacts are missing or incompatible.

---

## System Architecture

```mermaid
flowchart TD
    UI["User Interface (HTML · CSS · JavaScript)"] --> AUTH["Authentication & CSRF · FastAPI"]
    AUTH --> WS["Research Workspace"]

    WS --> VU["Video Upload"]
    WS --> RS["Authorized ROMP2D Skeletons"]

    subgraph VIDEO["Video Analysis Workflow (MediaPipe)"]
        VU --> QA["Quality Assessment"]
        QA --> MP["MediaPipe Landmark Extraction"]
        MP --> MM["Movement Measurements"]
        MM --> AR["Analysis Results"]
        AR --> REP["Structured Reports (PDF · HTML · JSON)"]
    end

    subgraph OFFLINE["Offline Research Inference Workflow (ROMP2D)"]
        RS --> TP["Temporal Preprocessing"]
        TP --> KF["Kinematic Features"]
        KF --> VM["Verified Trained Models (SHA-256)"]
        VM --> AP["Activity Predictions"]
        AP --> EV["Evaluation & Uncertainty"]
    end

    DB[("SQLite Report Storage")]
    ART[("Research Artifact Storage")]
    GUARD["Server-Side Domain Compatibility Guard (HTTP 422)"]

    REP --> DB
    AR --> DB
    ART --> VM
    MP -. "Blocked from ROMP2D Classifier" .-> GUARD
```

The video-analysis workflow never feeds live MediaPipe landmarks into ROMP2D classifiers. Report persistence lives in SQLite, while fitted model binaries remain isolated in artifact storage and verified by SHA-256 before execution.

---

## Verified Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Languages** | Python `3.10`, JavaScript (ES6) |
| **Machine Learning & Numerics** | `scikit-learn 1.7.2`, `NumPy 1.26.4`, `pandas 2.3.3`, `SciPy 1.15.3`, `joblib 1.5.3`, `SHAP 0.49.1` |
| **Computer Vision** | `OpenCV 4.11.0.86` (`opencv-contrib-python`), `MediaPipe 0.10.21` |
| **Backend & Validation** | `FastAPI 0.162.5`, `Uvicorn 0.54.0`, `Pydantic 2.14.4`, `PyYAML 6.0.3` |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript |
| **Database** | SQLite |
| **Visualization & Reporting** | `Matplotlib 3.10.8`, interactive SVG visualizations, `ReportLab 4.5.1` |
| **Testing & CI** | `pytest 9.2.0`, FastAPI `TestClient` / `HTTPX 0.28.1`, Node.js syntax checks, Git, GitHub, GitHub Actions |

---

## Security & Software Engineering

- **Authentication & authorization:** Salted `scrypt` password hashing, `HttpOnly` cookie sessions with SHA-256 hashed tokens, double-submit `X-CSRF-Token` validation, auth rate limiting, and account-scoped report isolation.
- **Input & media safety:** Container/magic-byte video validation, strict skeleton JSON schema checks, and automatic deletion of temporary raw video files after processing.
- **Artifact & model integrity:** SHA-256 checksum verification, restricted allowlisted model-loading paths, fail-closed `HTTP 422` domain compatibility enforcement, and anonymized participant-level evaluation charts.

*These controls reflect responsible engineering for a local academic prototype — they do not represent production security certification, formal compliance, or clinical privacy certification.*

---

## Repository Structure & Installation

```text
ASDInsight/
├── .github/workflows/       GitHub Actions CI workflow (ci.yml)
├── configs/                 Application and experiment YAML configs
├── docs/
│   ├── presentation/        Overview, demo script, deck, and task22c screenshots
│   ├── release/             Proposed release notes and release docs
│   ├── research/            Experiment reports and progress metadata
│   └── research_planning/   Adult-volunteer pilot planning docs
├── src/asdinsight/
│   ├── data/                Dataset adapters and temporal preprocessing
│   ├── features/            Kinematic and pose feature engineering
│   ├── landmarks/           MediaPipe extraction and normalization
│   ├── models/              Benchmarks, calibration, explainability, and inference
│   ├── reporting/           PDF, HTML, and JSON report generators
│   ├── video/               Video loading, metadata, and quality checks
│   └── web/                 FastAPI routes, auth, SQLite store, and static SPA
├── tests/                   Unit, security, compatibility, and integration tests
├── artifacts/               Local research outputs (mostly git-ignored)
├── .env.example
├── CHANGELOG.md
├── pyproject.toml
└── README.md
```

### Setup

```bash
git clone https://github.com/PragyaNishi/ASDInsight.git
cd ASDInsight
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **Linux / macOS:** `source .venv/bin/activate`

Install dependencies and launch the application:

```bash
python -m pip install -e ".[dev]"
python -m uvicorn asdinsight.web.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` and choose **Continue in Local Demo Mode** or create a local account.

### Fresh Clone vs. Authorized Local Assets

| Feature | Fresh Clone | With Authorized Local Assets |
| :--- | :---: | :---: |
| Authentication, Profiles, Dashboard & Demo Mode | Available | Available |
| Video Upload, QA, Synthetic Verification Sequence & Reports | Available | Available |
| Legacy `v1` Research Baseline *(tracked artifact)* | Available | Available |
| Model Evaluation Benchmark & Calibration Views | Reported unavailable | Full interactive dashboard |
| Offline Research Inference Studio (SVM / Calibrated RF) | Reported unavailable | Live local offline inference |
| Live MediaPipe Video Activity Classification | Disabled (`HTTP 422`) | Disabled (`HTTP 422`) |

---

## Testing & Continuous Integration

| Verification Check | Latest Verified Result |
| :--- | :--- |
| Full local `pytest` suite | **`209 passed, 0 failed`** |
| Fresh-clone / Ubuntu CI `pytest` suite | **`206 passed, 3 expected optional-artifact skips, 0 failed`** |
| JavaScript syntax validation (`node --check`) | Passed |
| Dependency validation (`pip check`) | No broken requirements found |
| Protected artifact integrity (`SHA-256`) | Verified intact |
| Browser integration verification | Passed *(synthetic MP4 + local offline samples)* |
| GitHub Actions (`main`, Python `3.10`) | **Four consecutive green runs at project closure** (`1c3d0ac`, `467fa4b`, `da9dcfa`, `cf0e5f6`) |

```bash
python -m pytest -q --tb=short
python -m pip check
node --check src/asdinsight/web/static/app.js
```

---

## Limitations & Future Research

### Known Limitations

- **Small reused cohort:** All activity-recognition benchmarks derive from `32` MMASD participants; adaptive optimization on the reused cohort does not substitute for independent external validation.
- **Remaining overfitting:** Train-to-OOF Macro-F1 gaps remain notable (`18.12 pp` for the optimized 255-feature SVM across 8 partitions; `15.85 pp` for the 102-feature representation across 5 control partitions).
- **Hard-class confusion:** `Sing and Clap` (`55.27%` F1 across 8 partitions) still overlaps with seated rhythmic `Drumming`.
- **Missing MediaPipe-native training data:** Live video activity classification remains unavailable because authorized target-domain MediaPipe footage is not available locally.
- **Non-clinical scope:** No matched clinical diagnostic controls exist locally, and no clinical or diagnostic validity is claimed.

### Future Data-Dependent Research

The software engineering scope of the academic prototype is **complete**. Further scientific progress depends on new data and governance rather than additional application code:

- Obtaining verified license/schema access to **Enhanced-MMASD** or institutional ethics approval for consented adult-volunteer MediaPipe recordings.
- Training and calibrating a native MediaPipe activity classifier and testing it on an independent external cohort.
- Collecting larger, more diverse cohorts (and multimodal hand/audio cues) to address `Sing and Clap` ambiguity and cross-subject generalization.

---

## Documentation & Licensing

- **Project Overview & Slide Reference:** [docs/presentation/ASDInsight_Project_Overview.md](docs/presentation/ASDInsight_Project_Overview.md)
- **Demonstration Script (5–7 min):** [docs/presentation/ASDInsight_Demonstration_Script.md](docs/presentation/ASDInsight_Demonstration_Script.md)
- **Changelog:** [CHANGELOG.md](CHANGELOG.md)
- **Proposed Release Notes (`v0.5.0-demo` draft):** [docs/release/release_notes_v0.5.0-demo.md](docs/release/release_notes_v0.5.0-demo.md)
- **GitHub Actions CI:** [ci.yml workflow runs](https://github.com/PragyaNishi/ASDInsight/actions/workflows/ci.yml)

> **Licensing & release status:** The academic prototype is complete (package version `0.4.0` in `pyproject.toml`). This repository currently has **no root license file**, and redistribution permissions for the tracked legacy MMASD-derived model artifact remain unconfirmed. Formal release tag publication (`v0.5.0-demo`) remains pending licensing and redistribution confirmation.

---

## Author

**Pragya Nishi**  
B.Tech Computer Science and Engineering (AI/ML)  
Manipal University Jaipur

- GitHub: [https://github.com/PragyaNishi](https://github.com/PragyaNishi)
- LinkedIn: [https://www.linkedin.com/in/pragya-nishi](https://www.linkedin.com/in/pragya-nishi)

---

*Built as a research-oriented AI/ML and computer vision portfolio project, emphasizing reproducible experimentation, responsible data handling, and interpretable motor activity analysis.*
