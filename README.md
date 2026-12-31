<div align="center">

<img src="docs/presentation/assets/asdinsight_header.svg" alt="ASDInsight — AI-Powered Human Movement Analysis &amp; Motor Activity Recognition" width="100%">

<br>

# ASDInsight

### AI-Powered Human Movement Analysis &amp; Motor Activity Recognition

*A research-oriented machine learning and computer vision platform for video-based movement analysis, participant-independent activity recognition, and interpretable behavioral measurements.*

<br>

[![CI](https://github.com/PragyaNishi/ASDInsight/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/PragyaNishi/ASDInsight/actions/workflows/ci.yml)
![Python 3.10](https://img.shields.io/badge/Python-3.10-0F172A?logo=python&logoColor=F8FAFC)
![FastAPI](https://img.shields.io/badge/FastAPI-0.162.5-0D9488?logo=fastapi&logoColor=F8FAFC)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.21-0D9488)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-4F46E5?logo=scikitlearn&logoColor=F8FAFC)
![RBF-SVM Macro-F1](https://img.shields.io/badge/RBF--SVM_Macro--F1-79.69%25-4F46E5)
![Local Tests](https://img.shields.io/badge/Local_Tests-209_Passed-0D9488)
![Scope](https://img.shields.io/badge/Scope-Non--Diagnostic_Research-8B5CF6)

<br>

[Project Overview](#project-overview) · [Highlights](#research-highlights) · [Showcase](#application-showcase) · [ML Results](#machine-learning-results) · [Architecture](#system-architecture) · [Datasets](#dataset-ecosystem) · [Getting Started](#getting-started) · [Limitations](#research-limitations)

</div>

---

## Project Overview

**ASDInsight** integrates computer vision, temporal skeleton preprocessing, kinematic feature engineering, machine learning, interactive offline research inference, and structured reporting inside a unified web application.

To prevent pose-tracking domain mismatch, the platform enforces **two separate processing workflows**:

| Video Analysis *(MediaPipe)* | Offline Research Inference *(ROMP2D)* |
| :--- | :--- |
| Upload a supported video, run quality checks, extract MediaPipe landmarks and interpretable movement measurements, and export structured PDF, HTML, or JSON reports. | Select an authorized offline MMASD ROMP2D sample or submit compatible skeleton JSON to run checksum-verified trained models with calibrated uncertainty handling. |

Live MediaPipe videos are **not** classified by the offline MMASD ROMP2D models — incompatible inputs are rejected server-side (`HTTP 422`).

> **Scope notice:** ASDInsight is a completed academic and portfolio research prototype for motor activity analysis only — not a diagnostic, screening, or clinically validated system. The diagnostic endpoint intentionally reports `model_loaded: false`.

---

## Research Highlights

<div align="center">

![Macro-F1](https://img.shields.io/badge/Optimized_RBF--SVM_Macro--F1-79.69%25-4F46E5?style=for-the-badge)
![Matched Baseline](https://img.shields.io/badge/Matched_Baseline_Macro--F1-76.31%25-64748B?style=for-the-badge)
![Gain](https://img.shields.io/badge/Absolute_Gain-%2B3.38_pp-0D9488?style=for-the-badge)

</div>

<br>

| Metric | Value | Context |
| :--- | :---: | :--- |
| **Optimized RBF-SVM Mean Macro-F1** | **79.69% ± 1.05 pp** | 8 distinct participant-grouped partitions (`255` kinematic features) |
| **Matched Baseline Mean Macro-F1** | 76.31% ± 1.49 pp | Same 8 participant-grouped partitions (**+3.38 pp** gain) |
| **MMASD Training Corpus** | **1,693 clips** | **32 participants** · **11 motor activity classes** |
| **Benchmarked Models** | **6 models** | 4 classical ML + 2 custom NumPy sequence models |
| **Investigated Dataset Sources** | **6 sources** | Modular adapters keeping incompatible schemas separated |
| **Automated Test Suite** | **209 passed** | Full local suite (`206` passed + `3` optional-artifact skips on fresh clone) |

*Macro-F1 and balanced accuracy are reported separately from raw accuracy because `drumming_dr` accounts for `545` of `1,693` clips (`32.2%`).*

---

## Application Showcase

Captured in headless Chrome using authorized offline MMASD samples *(training-cohort functional demonstrations, not independent test accuracy)* and non-person synthetic verification inputs.

### Primary Workspace

| Research Dashboard | Offline Research Inference Studio |
| :---: | :---: |
| <img src="docs/presentation/screenshots/task22c/02_dashboard_desktop_1440.png" alt="ASDInsight authenticated Research Dashboard" width="100%"> | <img src="docs/presentation/screenshots/task22c/03_inference_studio_1440.png" alt="ASDInsight Offline Research Inference Studio" width="100%"> |
| *Unified workspace separating Video Analysis from offline ROMP2D inference with status indicators and quick navigation.* | *Model selector displaying SHA-256-verified candidates, compatibility guards, and opaque sample tokens.* |

### Inference, Evaluation & Datasets

| RBF-SVM Decision Margins | Calibrated RF & Abstention | Model Evaluation Dashboard |
| :---: | :---: | :---: |
| <img src="docs/presentation/screenshots/task22c/04_svm_prediction_1440.png" alt="Optimized RBF-SVM prediction showing raw uncalibrated decision margins" width="100%"> | <img src="docs/presentation/screenshots/task22c/06_rf_abstention_1440.png" alt="Calibrated Random Forest uncertainty abstention banner" width="100%"> | <img src="docs/presentation/screenshots/task22c/07_model_eval_1440.png" alt="Model Evaluation dashboard with metric tabs and confusion matrix" width="100%"> |
| *Raw uncalibrated RBF-SVM margins on an Arm Swing demo sample (never displayed as `%` confidence).* | *Temperature-scaled RF (`T = 0.6387`) abstaining when top probability (`78.11%`) falls below `95%`.* | *Metric selector, raw/row-normalized confusion matrix, 5-partition table, and reliability diagram.* |

| Six-Source Dataset Explorer | Video Quality Check *(Synthetic MP4)* | Mobile Interface *(390 px)* |
| :---: | :---: | :---: |
| <img src="docs/presentation/screenshots/task22c/08_dataset_explorer_1440.png" alt="Dataset Explorer showing all six investigated dataset sources" width="100%"> | <img src="docs/presentation/screenshots/task22c/09_video_analysis_qa_1440.png" alt="Video quality check results on a disposable synthetic MP4" width="100%"> | <img src="docs/presentation/screenshots/task22c/10_mobile_390.png" alt="Responsive mobile view of Research Inference Studio" width="210"> |
| *Filterable catalog separating training data, parsed session data, metadata-only sources, and pending access.* | *Per-check QA breakdown on a non-person synthetic clip (`640×480`, `11 s`, `15 FPS`) with temp cleanup.* | *Responsive layout adapted for phone viewports.* |

<details>
<summary><strong>More screenshots: Sign-In, Calibrated RF Prediction &amp; Video Results</strong></summary>

<br>

| Viewport-Fit Sign-In | Calibrated RF Prediction | Analysis Results &amp; Export |
| :---: | :---: | :---: |
| <img src="docs/presentation/screenshots/task22c/01_auth_desktop_1440.png" alt="ASDInsight sign-in screen" width="100%"> | <img src="docs/presentation/screenshots/task22c/05_rf_calibrated_prediction_1440.png" alt="Calibrated Random Forest prediction at 99.88% confidence" width="100%"> | <img src="docs/presentation/screenshots/task22c/11_video_results_1440.png" alt="Video analysis results view" width="100%"> |
| *`100dvh` responsive authentication screen with local demo access.* | *Training-cohort Arm Swing sample returning calibrated RF probability (`99.88%`).* | *Structured movement measurements and escaped PDF/HTML/JSON export.* |

</details>

---

## Machine Learning Results

### Initial Six-Model Comparative Benchmark

*Three-fold participant-grouped cross-validation on MMASD ROMP2D (`1,693` clips, `32` participants, `11` classes).*

| Model | Macro-F1 | Balanced Accuracy | Accuracy |
| :--- | :---: | :---: | :---: |
| **RBF-SVM** | **78.21%** | **77.53%** | 79.74% |
| Random Forest | 77.73% | 76.36% | **80.09%** |
| Histogram Gradient Boosting | 75.67% | 74.32% | 78.50% |
| Logistic Regression | 74.42% | 76.19% | 74.37% |
| Temporal CNN *(NumPy)* | 74.07% | 75.03% | 75.90% |
| GRU *(NumPy)* | 72.06% | 72.82% | 73.83% |

*Single-split three-fold baseline results are kept distinct from the repeated eight-partition optimization study below.*

### Final Model Optimization (`8` Distinct Participant-Grouped Partitions)

Evaluated across `5` control partitions plus `3` unseen sensitivity partitions (mean pairwise Jaccard distance `0.7029`, zero participant overlap).

| Metric | Matched Baseline | **Optimized RBF-SVM** |
| :--- | :---: | :---: |
| **Mean Macro-F1** | 76.31% | **79.69%** |
| **Macro-F1 Standard Deviation** | 1.49 pp | **1.05 pp** |
| **Participant-Grouped Partitions** | 8 | 8 |

- **+3.38 pp** absolute Macro-F1 gain over the matched baseline (`76.25% → 79.57%` on the 5 control partitions; `76.31% → 79.69%` across all 8).
- **255-dimensional** optimized kinematic features with **tempered inverse-frequency class weighting** (`p = 0.5`).
- **~48.7% reduction** in `Drumming → Sing and Clap` false positives relative to the earlier oversampling SVM candidate (`68.5 → 35.12` mean errors across 8 partitions; `67.8 → 36.6` on 5 control partitions).
- **Weak-class honesty:** `Sing and Clap` (`113` clips, `11/32` participants) remains hard to separate from seated rhythmic drumming; its F1 (`55.27%` across 8 partitions; `55.02%` on 5 control partitions) did not consistently surpass the original baseline (`57.10%` / `57.70%`).

### Calibration, Uncertainty &amp; Compact Representation

| Evaluation Focus | Key Verified Result |
| :--- | :--- |
| **Temperature-Scaled RF (`243` features)** | Median **`T = 0.6387`** (inner-OOF grouped CV) · **`ECE = 0.0419`** *(raw `0.1743`)* · **`Brier = 0.3076`** · **`NLL = 0.7485`** |
| **Selective Abstention** | **`85.93%` selective accuracy** *(+5.83 pp vs. `80.10%` unfiltered)* at **`85.66%` coverage** (`0.85` target) |
| **Compact Common-Joint Set (`102` features)** | **`79.43% ± 1.06%`** Macro-F1 across 5 control partitions · **`60%` fewer features** vs. `255` · **`15.85 pp`** train-to-OOF gap *(source-domain ROMP2D only)* |

*RBF-SVM outputs are raw uncalibrated decision margins and are never displayed as `%` confidence. Only the temperature-scaled Random Forest produces calibrated probabilities and thresholded abstention inside the **offline research inference** API.*

<details>
<summary><strong>Detailed ML Methodology &amp; Feature Dimensions</strong></summary>

<br>

1. **Skeleton Sequence Ingestion:** Parse MMASD ROMP2D sequences preserving participant, session, and clip IDs.
2. **Missing-Joint Handling:** Maintain explicit joint validity masks without fabricating missing detections.
3. **Subject Tracking:** Preserve target-person continuity across clip frames.
4. **Coordinate Normalization:** Center and scale skeletons relative to body geometry.
5. **Mask-Aware Temporal Resampling:** Project variable-length clips onto a fixed temporal grid while respecting invalid frames.
6. **Kinematic Feature Engineering:** Compute joint angles, velocities, bilateral coordination, and rhythmic motion descriptors.
7. **Training-Fold-Only Preprocessing:** Fit scaling, filtering, tuning, augmentation, and early stopping strictly inside training participants.
8. **Participant-Grouped Validation:** Apply `StratifiedGroupKFold` grouped by participant so no subject leaks across splits.
9. **Model Optimization &amp; Inference:** Evaluate distinct grouped partitions and serve SHA-256-verified models behind domain guards.

| Representation | Dimensions | Purpose |
| :--- | :---: | :--- |
| Canonical temporal skeleton | `15` joints × `2D` coordinates | Shared joint topology for sequence models |
| Resampled sequence length | `64` temporal frames | Fixed window for neural sequence classifiers |
| Per-step temporal features | `83` features / step | Input `(64, 83)` for GRU &amp; Temporal CNN |
| Classical summary features | `215` features | Initial comparative benchmark baseline |
| Extended kinematic features | `243` features | Bilateral coordination/rhythm &amp; calibrated RF candidate |
| Optimized activity features | `255` features | Final RBF-SVM with targeted activity discrimination |
| Common-joint research features | `102` features | Compact source-domain benchmark *(ROMP2D only)* |

*Both **GRU** and **Temporal CNN** are custom **NumPy** implementations with analytical backpropagation gradients — no PyTorch or TensorFlow runtime is used.*

</details>

---

## System Architecture

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'primaryColor': '#0F172A', 'primaryTextColor': '#F8FAFC', 'primaryBorderColor': '#4F46E5', 'lineColor': '#64748B', 'secondaryColor': '#1E293B', 'tertiaryColor': '#F8FAFC', 'fontFamily': 'system-ui, -apple-system, Segoe UI, sans-serif'}}}%%
flowchart TD
    UI["User Interface (HTML · CSS · JavaScript)"]:::navy
    AUTH["Authentication & CSRF · FastAPI"]:::indigo
    WS["Research Workspace"]:::navy

    UI --> AUTH --> WS
    WS --> VU["Video Upload"]:::teal
    WS --> RS["Authorized ROMP2D Skeletons"]:::indigo

    subgraph VIDEO["Video Analysis Workflow (MediaPipe)"]
        direction TB
        VU --> QA["Quality Assessment"]:::teal
        QA --> MP["MediaPipe Landmark Extraction"]:::teal
        MP --> MM["Movement Measurements"]:::teal
        MM --> AR["Analysis Results"]:::teal
        AR --> REP["Structured Reports (PDF · HTML · JSON)"]:::teal
    end

    subgraph OFFLINE["Offline Research Inference Workflow (ROMP2D)"]
        direction TB
        RS --> TP["Temporal Preprocessing"]:::indigo
        TP --> KF["Kinematic Features"]:::indigo
        KF --> VM["Verified Trained Models (SHA-256)"]:::violet
        VM --> AP["Activity Predictions"]:::violet
        AP --> EV["Evaluation & Uncertainty"]:::violet
    end

    DB[("SQLite Report Storage")]:::slate
    ART[("Research Artifact Storage")]:::slate
    GUARD["Domain Compatibility Guard (HTTP 422)"]:::guard

    AR --> DB
    REP --> DB
    ART --> VM
    MP -. "Blocked from ROMP2D Classifier" .-> GUARD

    classDef navy fill:#0F172A,stroke:#334155,color:#F8FAFC,stroke-width:1.5px;
    classDef indigo fill:#4F46E5,stroke:#3730A3,color:#F8FAFC,stroke-width:1.5px;
    classDef teal fill:#0D9488,stroke:#0F766E,color:#F8FAFC,stroke-width:1.5px;
    classDef violet fill:#8B5CF6,stroke:#6D28D9,color:#F8FAFC,stroke-width:1.5px;
    classDef slate fill:#F8FAFC,stroke:#64748B,color:#0F172A,stroke-width:1.5px;
    classDef guard fill:#1E293B,stroke:#8B5CF6,color:#F8FAFC,stroke-dasharray:4 3,stroke-width:1.5px;
    style VIDEO fill:#F0FDFA,stroke:#0D9488,stroke-width:1.5px,color:#0F172A
    style OFFLINE fill:#EEF2FF,stroke:#4F46E5,stroke-width:1.5px,color:#0F172A
```

The MediaPipe video-analysis workflow never routes live landmarks into ROMP2D classifiers. Model binaries remain isolated in artifact storage and are checked by SHA-256 inside the trusted registry (`GET /api/v1/research/models`, `GET /api/v1/research/offline/samples`, `POST /api/v1/research/offline/predict`).

---

## Dataset Ecosystem

Modular adapters keep heterogeneous formats, coordinate conventions, and annotation schemas separated rather than merged into one dataset.

| Dataset | Project Usage | Verified Local Scope | Category |
| :--- | :--- | :--- | :--- |
| **MMASD** | Primary motor activity recognition training and evaluation | `1,693` ROMP2D clips · `32` participants · `11` classes | **Model-training data** *(sole benchmark source)* |
| **DREAM** | Parsed Kinect/session data and adapter integration | `3,121` session JSONs + `2` metadata JSONs (`3,123` JSON / `3,126` total files); `61` published participants | **Parsed &amp; integrated** *(not trained)* |
| **ChildPlay Gaze** | Metadata processing and exploratory research | `401` parsed clip records (`409` CSV / `414` total files; `0` frames) | **Metadata-only** |
| **SSBD** | Behavioral annotation parsing and exploration | `133` annotated intervals across `75` XML files (`80` total files; `0` frames) | **Metadata-only** |
| **MMDB / Response-to-Name** | Adapter preparation and future authorized access | `0` local files | **Access pending** |
| **Enhanced-MMASD (MMASD+)** | Potential MediaPipe research source pending permission and schema verification | `0` local files; fail-closed adapter ready (`ASD_Label` stripped) | **Authorization &amp; schema pending** |

*Only **MMASD ROMP2D** drives the supervised benchmark metrics above. No raw MMASD participant videos exist locally.*

<details>
<summary><strong>View the 11 MMASD motor activity classes &amp; core platform capabilities</strong></summary>

<br>

| # | Motor Activity | Code | # | Motor Activity | Code |
| :---: | :--- | :---: | :---: | :--- | :---: |
| 1 | Arm Swing | `arm_swing_as` | 7 | Maracas Shaking | `maracas_shaking_ms` |
| 2 | Body Swing | `body_swing_bs` | 8 | Sing and Clap | `sing_and_clap_sac` |
| 3 | Chest Expansion | `chest_expansion_ce` | 9 | Squat | `squat_sq` |
| 4 | Drumming | `drumming_dr` | 10 | Tree Pose | `tree_pose_tr` |
| 5 | Frog Pose | `frog_pose_fg` | 11 | Twist Pose | `twist_pose_tw` |
| 6 | Maracas Forward Shaking | `maracas_forward_shaking_mfs` | | | |

**Key application capabilities:** video upload/validation · OpenCV streaming QA · MediaPipe landmark extraction &amp; movement measurements · temporal preprocessing &amp; kinematic features · interactive Research Inference Studio · evaluation &amp; calibration dashboards · Dataset Explorer · PDF/HTML/JSON reports · auth, profiles, account-scoped report history · responsive mobile UI.

</details>

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Languages** | Python `3.10`, JavaScript (ES6) |
| **ML &amp; Scientific Computing** | `scikit-learn 1.7.2`, `NumPy 1.26.4`, `pandas 2.3.3`, `SciPy 1.15.3`, `joblib 1.5.3`, `SHAP 0.49.1` |
| **Computer Vision** | `OpenCV 4.11.0.86` (`opencv-contrib-python`), `MediaPipe 0.10.21` |
| **Backend &amp; Validation** | `FastAPI 0.162.5`, `Uvicorn 0.54.0`, `Pydantic 2.14.4`, `PyYAML 6.0.3` |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript |
| **Database** | SQLite |
| **Visualization &amp; Reporting** | `Matplotlib 3.10.8`, interactive SVG visualizations, `ReportLab 4.5.1` |
| **Testing &amp; CI** | `pytest 9.2.0`, FastAPI `TestClient` / `HTTPX 0.28.1`, Node.js syntax checks, Git, GitHub, GitHub Actions |

---

## Getting Started

```bash
git clone https://github.com/PragyaNishi/ASDInsight.git
cd ASDInsight
python -m venv .venv
```

Activate the environment:

- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **Linux / macOS:** `source .venv/bin/activate`

Install dependencies and launch:

```bash
python -m pip install -e ".[dev]"
python -m uvicorn asdinsight.web.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` and select **Continue in Local Demo Mode** or create a local account.

### Fresh Clone vs. Authorized Local Assets

| Feature | Fresh Clone | With Authorized Local Assets |
| :--- | :---: | :---: |
| Authentication, Profiles, Dashboard &amp; Demo Mode | Available | Available |
| Video Upload, QA, Synthetic Verification Sequence &amp; Reports | Available | Available |
| Legacy `v1` Research Baseline *(tracked artifact)* | Available | Available |
| Model Evaluation Benchmark &amp; Calibration Views | Reported unavailable | Full interactive dashboard |
| Offline Research Inference Studio (SVM / Calibrated RF) | Reported unavailable | Local offline inference |
| Live MediaPipe Video Activity Classification | Disabled (`HTTP 422`) | Disabled (`HTTP 422`) |

<details>
<summary><strong>Repository Structure &amp; Security Engineering Safeguards</strong></summary>

<br>

```text
ASDInsight/
├── .github/workflows/       GitHub Actions CI workflow (ci.yml)
├── configs/                 Application and experiment YAML configs
├── docs/
│   ├── presentation/        Header asset, overview, demo script, deck, and task22c screenshots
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

**Security &amp; engineering safeguards:** salted `scrypt` password hashing · `HttpOnly` SHA-256 session cookies · double-submit `X-CSRF-Token` · auth rate limiting · account-scoped report isolation · magic-byte video checks · automatic temp raw-media cleanup · SHA-256 artifact checks · allowlisted model-loading paths · anonymized participant views · fail-closed `HTTP 422` domain compatibility guard. *(Local academic prototype — not production security or clinical privacy certification.)*

</details>

---

## Testing and Reliability

| Verification Check | Latest Verified Result |
| :--- | :--- |
| Full local `pytest` suite | **`209 passed, 0 failed`** |
| Fresh-clone / Ubuntu CI `pytest` suite | **`206 passed, 3 expected optional-artifact skips, 0 failed`** |
| JavaScript syntax (`node --check`) | Passed |
| Dependency consistency (`pip check`) | No broken requirements found |
| Protected artifact checksums (`SHA-256`) | Verified intact |
| Browser integration verification | Passed *(synthetic MP4 + local offline samples)* |
| GitHub Actions (`main`, Python `3.10`) | **Green** — four consecutive runs at closure (`1c3d0ac`, `467fa4b`, `da9dcfa`, `cf0e5f6`) plus the subsequent README update (`0ebd713`) |

```bash
python -m pytest -q --tb=short
python -m pip check
node --check src/asdinsight/web/static/app.js
```

---

## Research Limitations

### Known Limitations

- **Small reused cohort:** All supervised benchmarks come from `32` MMASD participants; adaptive optimization on a reused cohort is not independent external validation.
- **Remaining overfitting:** Train-to-OOF Macro-F1 gaps remain notable (`18.12 pp` for the optimized 255-feature SVM across 8 partitions; `15.85 pp` for the 102-feature representation across 5 control partitions).
- **Hard-class confusion:** `Sing and Clap` (`55.27%` F1 across 8 partitions) continues to overlap with seated rhythmic `Drumming`.
- **No MediaPipe-native training data:** Live video activity classification remains unavailable pending authorized target-domain footage.
- **Non-clinical scope:** Zero matched clinical diagnostic controls exist locally; no clinical or diagnostic validity is claimed.

### Future Data-Dependent Research

The software engineering scope of the academic prototype is **complete**. Further scientific progress depends on new data and governance rather than additional application code:

- Verified license/schema access to **Enhanced-MMASD** or institutional ethics approval for consented adult-volunteer MediaPipe recordings.
- Training, calibrating, and externally validating a native MediaPipe activity classifier on an independent cohort.
- Larger, more diverse participant cohorts (and multimodal hand/audio cues) to resolve `Sing and Clap` ambiguity.

---

## Documentation

- **Project Overview &amp; Slide Reference:** [docs/presentation/ASDInsight_Project_Overview.md](docs/presentation/ASDInsight_Project_Overview.md)
- **Demonstration Script (5–7 min):** [docs/presentation/ASDInsight_Demonstration_Script.md](docs/presentation/ASDInsight_Demonstration_Script.md)
- **Changelog:** [CHANGELOG.md](CHANGELOG.md)
- **Proposed Release Notes (`v0.5.0-demo` draft):** [docs/release/release_notes_v0.5.0-demo.md](docs/release/release_notes_v0.5.0-demo.md)
- **GitHub Actions CI:** [ci.yml workflow runs](https://github.com/PragyaNishi/ASDInsight/actions/workflows/ci.yml)

> **Licensing &amp; release status:** The academic prototype is complete (package version `0.4.0` in `pyproject.toml`). This repository currently has **no root license file**, and redistribution permissions for the tracked legacy MMASD-derived model artifact remain unconfirmed. Formal release tag publication (`v0.5.0-demo`) remains pending licensing and redistribution confirmation.

---

## Author

**Pragya Nishi**  
B.Tech Computer Science and Engineering (AI/ML)  
Manipal University Jaipur

- GitHub: [https://github.com/PragyaNishi](https://github.com/PragyaNishi)
- LinkedIn: [https://www.linkedin.com/in/pragya-nishi](https://www.linkedin.com/in/pragya-nishi)

---

*Built as a research-oriented AI/ML and computer vision portfolio project, emphasizing reproducible experimentation, responsible data handling, and interpretable motor activity analysis.*
