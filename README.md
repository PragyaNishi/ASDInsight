<div align="center">

# ASDInsight

### AI-Powered Video Analysis & Motor Activity Recognition

*A research platform for interpretable movement analysis, participant-aware machine learning, and reproducible activity recognition.*

[![CI](https://github.com/PragyaNishi/ASDInsight/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/PragyaNishi/ASDInsight/actions/workflows/ci.yml)
![Python 3.10](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.162-009688?logo=fastapi&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.21-0097A7)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7.2-F7931E?logo=scikitlearn&logoColor=white)
![Local Tests](https://img.shields.io/badge/Local_Tests-209%20passed-2EA44F)
![Research Prototype](https://img.shields.io/badge/Scope-Non--Diagnostic_Research-6A5ACD)

[Overview](#overview) · [Application](#application) · [Architecture](#system-architecture) · [Results](#machine-learning-results) · [Quick Start](#quick-start) · [Limitations](#limitations--responsible-use)

</div>

---

## Overview

**ASDInsight** is an end-to-end AI/ML research prototype that combines computer vision, a modular multi-dataset adapter architecture, temporal feature engineering, machine learning, and a web-based research interface.

The platform extracts interpretable movement measurements from videos, integrates heterogeneous human movement and behavioural research datasets without improperly merging incompatible schemas, and benchmarks non-diagnostic motor activity recognition using skeleton sequences.

The project addresses three important challenges in human movement analysis:

- **Participant-level data leakage:** preventing the same participant from appearing in both training and validation partitions.
- **Pose-tracking domain differences:** distinguishing offline ROMP2D skeleton representations from MediaPipe-derived video landmarks.
- **Limited-data generalization:** evaluating machine learning models transparently under small-cohort and class-imbalanced conditions.

<div align="center">

| **6** | **1,693** | **32** | **11** | **6** | **79.69%** |
| :---: | :---: | :---: | :---: | :---: | :---: |
| Dataset Sources Explored | MMASD Clips | Participants | Activity Classes | Benchmark Models | Best Task 18 Mean Macro-F1 |

</div>

> [!IMPORTANT]
> ASDInsight is a **non-diagnostic research prototype** — not an autism screening or diagnostic system, medical device, or clinically validated product. Its activity-recognition models are trained on offline MMASD ROMP2D skeleton sequences and must not be used to classify live MediaPipe videos. The diagnostic model remains intentionally disabled (`model_loaded: false`).

---

## Application

ASDInsight provides two deliberately separated processing workflows.

| Video Analysis *(MediaPipe)* | Offline Activity Recognition *(ROMP2D)* |
| :--- | :--- |
| Upload a supported video and inspect its quality, landmarks, and available movement measurements. Export supported analysis reports. | Select an authorized local ROMP2D research sample (opaque token) or supply a compatible skeleton sequence, then run a verified trained research model. |
| MediaPipe-based measurements | Genuine trained-model inference |
| Live activity classification is unavailable. | SVM decision margins and calibrated RF probabilities are distinguished. |

### Interface Preview

The screenshots below show the completed **Task 22** interface captured in headless Chrome using non-person synthetic inputs and authorized local offline MMASD research samples.

<table>
  <tr>
    <th align="center">Authentication</th>
    <th align="center">Research Dashboard</th>
  </tr>
  <tr>
    <td align="center"><img src="docs/presentation/screenshots/task22c/01_auth_desktop_1440.png" alt="ASDInsight sign-in screen" width="410"></td>
    <td align="center"><img src="docs/presentation/screenshots/task22c/02_dashboard_desktop_1440.png" alt="Authenticated ASDInsight dashboard" width="410"></td>
  </tr>
  <tr>
    <th align="center">Research Inference Studio</th>
    <th align="center">Abstention &amp; Uncertainty</th>
  </tr>
  <tr>
    <td align="center"><img src="docs/presentation/screenshots/task22c/03_inference_studio_1440.png" alt="Offline Research Inference Studio model selector" width="410"></td>
    <td align="center"><img src="docs/presentation/screenshots/task22c/06_rf_abstention_1440.png" alt="Calibrated Random Forest abstention state" width="410"></td>
  </tr>
  <tr>
    <th align="center">Dataset Explorer (6 Sources)</th>
    <th align="center">Mobile Interface</th>
  </tr>
  <tr>
    <td align="center"><img src="docs/presentation/screenshots/task22c/08_dataset_explorer_1440.png" alt="Six-source Dataset Explorer" width="410"></td>
    <td align="center"><img src="docs/presentation/screenshots/task22c/10_mobile_390.png" alt="Responsive mobile Research Inference Studio at 390px" width="210"></td>
  </tr>
</table>

---

## Key Capabilities

- **Multi-Dataset Adapter Infrastructure:** Modular dataset-specific adapters, heterogeneous annotation and format validation (skeleton JSON/NPZ, gaze CSV, event XML), landmark harmonization and normalization, local inventory auditing, and fail-closed authorization/schema guards for Enhanced-MMASD.
- **Computer Vision Pipeline:** Validated video upload and container inspection, OpenCV-based decoding, video-quality assessment, MediaPipe landmark extraction, interpretable movement measurements, and temporary raw-media cleanup.
- **Temporal Feature Engineering:** Canonical skeleton representations, coordinate normalization, joint-angle calculation, velocity and movement statistics, rhythmic motion descriptors, mask-aware temporal preprocessing, and targeted kinematic feature refinement.
- **Research Machine Learning:** Six classical and temporal model benchmarks, participant-grouped cross-validation, targeted class discrimination, regularized model optimization, verified local trained-model inference, and separate probability calibration with abstention support.
- **Research Evaluation:** Model performance comparison, per-class precision/recall/F1-score, interactive confusion matrices, anonymized participant-level results, train-to-validation generalization gaps, and repeated grouped validation.
- **Secure Application and Reporting:** Authenticated local accounts, secure password hashing, CSRF protection, authentication rate limiting, owner-scoped report isolation, server-generated PDF/HTML/JSON reports, searchable report history, and fresh-clone missing-artifact handling.

---

## System Architecture

The video and offline research workflows share an application layer while maintaining separate input-domain contracts.

```mermaid
flowchart TD
    UI["Web Application"] --> API["FastAPI · Authentication · SQLite"]
    API --> V["Video Upload"]
    API --> R["Offline Research Input"]

    subgraph VIDEO["Video Analysis — MediaPipe"]
        V --> QA["Input Validation & Quality Assessment"]
        QA --> MP["MediaPipe Landmarks"]
        MP --> F["Movement Measurements"]
        F --> REP["Analysis Reports"]
    end

    subgraph RESEARCH["Motor Activity Research — ROMP2D"]
        R --> G["Schema & Domain Validation"]
        G --> P["Training-Parity Preprocessing"]
        P --> M["Verified Research Model"]
        M --> OUT["Activity Prediction / Abstention"]
    end

    API --> E["Research Evaluation Dashboards"]
    V -. "Incompatible with ROMP2D Classifier" .-> B["HTTP 422 Rejection"]
```

The offline model registry verifies trusted artifacts, feature schemas, and class mappings before executing inference. Video-derived inputs cannot be routed to ROMP2D models by bypassing frontend restrictions. Missing local artifacts are reported as unavailable rather than replaced with simulated predictions.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Programming Language** | Python 3.10 |
| **Backend Framework** | FastAPI, Uvicorn, Pydantic |
| **Database** | SQLite |
| **Computer Vision** | OpenCV, MediaPipe |
| **Machine Learning** | scikit-learn, NumPy, SciPy, pandas, joblib |
| **Temporal Modeling** | Custom NumPy GRU and dilated Temporal CNN |
| **Interpretability** | SHAP |
| **Data Visualization** | Matplotlib |
| **Frontend** | HTML5, CSS3, Vanilla JavaScript |
| **Reporting** | ReportLab, HTML, JSON |
| **Testing** | pytest, HTTPX, Node.js syntax checks |
| **Model Integrity** | SHA-256 checksum verification |
| **Version Control** | Git, GitHub, GitHub Actions |

---

## Multi-Dataset Research Ecosystem

ASDInsight explores **six** publicly documented human movement, visual attention, and behavioural research datasets to investigate data compatibility, temporal movement representation, annotation quality, and reproducible machine learning.

The project incorporates a modular dataset-adapter architecture that separates dataset-specific formats from downstream feature extraction and evaluation.

### Dataset Portfolio

| Dataset | Modality | Available Scope *(Verified Locally)* | Research Contribution | Status |
| :--- | :--- | :--- | :--- | :--- |
| **MMASD** | ROMP2D skeleton sequences | `1,693` clips, `32` participants, `11` activity classes | Primary motor activity recognition, temporal feature engineering, and ML benchmarking | Training and evaluation |
| **DREAM** | Kinect v2 3D upper-body skeleton sessions (no hips), gaze vectors, ADOS pre-test metadata | `3,123` local JSON files (`3,126` total files on disk; `61` children in published cohort) | Skeleton-format compatibility and movement-data investigation | Locally integrated *(not used in MMASD scores)* |
| **ChildPlay Gaze** | Clip-level gaze target annotations | `401` parsed clip records (`409` CSV / `414` total files; `95` video-ID proxies; `0` frames) | Visual attention and gaze annotation research | Metadata available |
| **SSBD** | Temporal behavioural XML annotations | `133` annotated intervals across `75` video IDs (`75` XML / `80` total files; `0` frames) | Behavioural event annotation and temporal compatibility investigation | Metadata available |
| **MMDB / Response-to-Name** | Multimodal behavioural and response annotations | `0` local files (`empty_directory`) | Potential future response-to-name research | Access pending |
| **Enhanced-MMASD (MMASD+)** | MediaPipe-derived skeleton CSVs | `0` local files; dataset license & `75`-column coordinate schema unverified | Potential cross-domain evaluation and MediaPipe-native training | Authorization pending |

### Dataset Integration Architecture

```mermaid
flowchart TD
    A["MMASD Skeleton Sequences"] --> AD["Dataset-Specific Adapters"]
    B["DREAM Session Data"] --> AD
    C["ChildPlay Gaze Metadata"] --> AD
    D["SSBD Annotations"] --> AD

    E["MMDB / RTN"] -. "Access Pending" .-> FUT["Future Research"]
    F["Enhanced-MMASD"] -. "Authorization & Schema Pending" .-> FUT

    AD --> VAL["Schema & Data Quality Validation"]
    VAL --> INV["Dataset Inventory & Modality Assessment"]
    VAL --> M["Compatible MMASD Motor Activity Sequences"]
    M --> FE["Temporal Feature Engineering"]
    FE --> ML["ML Training & Grouped Evaluation"]
```

Dataset-specific representations are retained where necessary rather than incorrectly merging incompatible activity labels, coordinate conventions, or annotation formats.

### Dataset Engineering Contributions

- Implemented modular dataset-specific adapters across heterogeneous skeleton, gaze, and event formats.
- Validated dataset availability, empty-directory safeguards, and local file integrity.
- Preserved participant and session identifiers for leak-free grouped evaluation.
- Implemented landmark harmonization and body-relative coordinate normalization.
- Investigated missing-joint, hip-absence (DREAM), and coordinate-schema differences.
- Separated usable training sequences from metadata-only sources (`ChildPlay Gaze`, `SSBD`).
- Enforced cross-domain `ROMP2D ≠ MediaPipe` compatibility checks server-side.
- Implemented fail-closed authorization and schema-verification safeguards for Enhanced-MMASD (`ASD_Label` stripped, zero silent defaults).
- Established reproducible local dataset and model artifact checksum handling.

### Primary Machine Learning Dataset

**MMASD ROMP2D** is the sole source of the supervised motor activity recognition benchmark metrics reported below, because it offers locally available skeleton sequences with compatible 11-class activity labels and participant identifiers.

| Dataset Characteristic | Amount |
| :--- | :---: |
| Skeleton clips | 1,693 |
| Unique participants | 32 |
| Motor activity classes | 11 |
| Canonical joints | 15 |
| Temporal sequence length | 64 frames |

### Feature Representations

| Representation | Purpose |
| :--- | :--- |
| **SMPL-ROMP2D skeleton sequences** | Offline motor activity recognition |
| **Canonical 15-joint, 64-frame sequences** | Temporal neural-network experiments |
| **255-dimensional representation** | Task 18 optimized kinematic classifier |
| **243-dimensional representation** | Task 17 calibrated RF and regularized SVM candidates |
| **102-dimensional common pose representation** | Cross-domain compatibility investigation *(source-domain benchmark only)* |
| **MediaPipe Pose 33** | Video landmark extraction and future native model development |

### Dataset Compatibility and Scientific Boundaries

- The six-dataset portfolio is **not** merged into one supervised training dataset.
- **MMASD** alone drives all reported motor activity recognition benchmark scores.
- **DREAM**, **ChildPlay Gaze**, and **SSBD** contribute exclusively to dataset integration, format inspection, annotation research, and multimodal compatibility investigation.
- **MMDB / Response-to-Name** and **Enhanced-MMASD (MMASD+)** remain unavailable for verified local model training.
- Raw MMASD participant videos are not available locally; no incompatible labels, missing videos, synthetic participants, or invented samples are used to inflate training data.
- None of the current dataset integrations establish a clinically validated ASD-versus-typically-developing classification task.

<details>
<summary><strong>View the 11 MMASD motor activity classes</strong></summary>

| # | Motor Activity | Code |
| :---: | :--- | :---: |
| 1 | Arm Swing | `arm_swing_as` |
| 2 | Body Swing | `body_swing_bs` |
| 3 | Chest Expansion | `chest_expansion_ce` |
| 4 | Drumming | `drumming_dr` |
| 5 | Frog Pose | `frog_pose_fg` |
| 6 | Maracas Forward Shaking | `maracas_forward_shaking_mfs` |
| 7 | Maracas Shaking | `maracas_shaking_ms` |
| 8 | Sing and Clap | `sing_and_clap_sac` |
| 9 | Squat | `squat_sq` |
| 10 | Tree Pose | `tree_pose_tr` |
| 11 | Twist Pose | `twist_pose_tw` |

</details>

---

## Machine Learning Results

### Evaluation Protocol

All reported activity-recognition results are offline research results on the MMASD dataset:

- **Participant-grouped splitting:** clips belonging to the same participant are kept together using grouped cross-validation.
- **Training-only preprocessing:** scaling, feature selection, tuning, and augmentation are applied within the applicable training partitions.
- **Class-aware evaluation:** Macro-F1 and balanced accuracy complement accuracy because drumming is the dominant class (`545` of `1,693` clips).
- **Repeated validation:** later optimization experiments use distinct participant-grouped partitions rather than repeated evaluation of an identical split.

These procedures control participant overlap and reduce leakage risks. They do not establish independent external generalization.

### Six-Model Temporal Benchmark — Task 4

*1,693 clips · 32 participants · 11 classes · 3-fold participant-grouped cross-validation*

| Model | Macro-F1 | Balanced Accuracy | Weighted F1 | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **RBF-SVM** | **78.21%** | **77.53%** | **79.91%** | 79.74% |
| Random Forest | 77.73% | 76.36% | 79.76% | **80.09%** |
| Histogram Gradient Boosting | 75.67% | 74.32% | 78.32% | 78.50% |
| Logistic Regression | 74.42% | 76.19% | 75.09% | 74.37% |
| Temporal CNN | 74.07% | 75.03% | 75.98% | 75.90% |
| GRU | 72.06% | 72.82% | 74.32% | 73.83% |

> **Key finding:** RBF-SVM achieved the strongest Macro-F1 and balanced accuracy in the Task 4 benchmark, while Random Forest produced the highest overall accuracy. All six Task 4 models use uncalibrated outputs; the later calibrated Random Forest is a separate research candidate.

### Model Refinement — Tasks 17–19

| Experiment | Evaluation Scope | Mean Macro-F1 | Train–OOF Gap |
| :--- | :--- | :---: | :---: |
| Task 17 Matched SVM Baseline | Five grouped partitions | 76.25% | 22.02 pp |
| Task 17 Optimized SVM | Five grouped partitions | 78.83% | 18.16 pp |
| **Task 18 Targeted SVM — 255 Features** | **Five control partitions** | **79.57%** | 18.08 pp |
| **Task 18 Targeted SVM** | **Eight grouped partitions** | **79.69%** | 18.12 pp |
| Task 19 Common Pose Features — 102 Features | Five control partitions | 79.43% | **15.85 pp** |

#### Optimization Highlights

| Improvement | Result |
| :--- | :--- |
| Matched Macro-F1 improvement | `76.25% → 79.57%` (`+3.32` percentage points) |
| Generalization gap reduction | `22.02 → 15.85` percentage points |
| Feature dimensionality reduction | `255 → 102` features (`60%` reduction) |
| Probability calibration | Temperature-scaled Random Forest candidate (`T = 0.6387`) |
| Weak-class discrimination | Reduced drumming-to-sing-and-clap false positives (`67.8 → 36.6` on CTRL-5; `68.5 → 35.12` on ALL-8) |
| Validation robustness | Up to eight distinct participant-grouped partitions |

The Task 19 representation retained nearly the same mean Macro-F1 as the Task 18 full-feature classifier on the five control partitions, with substantially fewer features and a lower generalization gap. However, sing-and-clap remains difficult to distinguish from drumming (`55.02%` F1 in Task 18; `50.49%` in Task 19). Task 19 results support further cross-domain investigation — they do not demonstrate model compatibility with real MediaPipe video inputs.

### Probability Calibration

The Task 17 Random Forest candidate uses temperature scaling with a learned median temperature of `0.6387` (inner-OOF grouped CV). Its offline research workflow supports calibrated class probabilities, explicit uncertainty handling, selective abstention, and clear separation of calibrated and uncalibrated outputs. SVM decision margins are never presented as confidence percentages.

Calibration results apply only to the evaluated Random Forest candidate and its documented offline research domain.

---

## Functional Research Inference

Task 21 introduced a working, authenticated offline research inference backend.

### Research Model Registry

| Research Candidate | Input Domain | Local Availability | Prediction Output |
| :--- | :--- | :--- | :--- |
| **Task 18 Targeted SVM** | ROMP2D, 255 features | Ready with local artifact | Uncalibrated decision margins |
| **Task 17 Temperature-Scaled RF** | ROMP2D, 243 features | Ready with local artifact | Calibrated probabilities and abstention |
| Task 17 / Stage 14D SVM | ROMP2D, 243 features | Ready with local artifacts | Uncalibrated decision margins |
| Task 19 Common Pose Representation | Common 12-joint features | Benchmark only | No executable target-domain classifier |
| MediaPipe Live Video Classifier | MediaPipe Pose 33 | Unavailable | Classification disabled |

### Research Inference Workflow

```mermaid
flowchart LR
    A["Compatible Skeleton Input"] --> B["Input & Domain Validation"]
    B --> C["Feature Extraction"]
    C --> D["Verified Model Loading"]
    D --> E["Motor Activity Prediction"]
    E --> F["Result & Uncertainty"]
```

Implemented safeguards include a trusted model registry, SHA-256 artifact verification, schema and class-order validation, opaque sample identifiers, authentication and CSRF protection, domain compatibility enforcement, safe missing-artifact handling, and calibrated-probability vs. uncalibrated-margin distinction.

Task 21 smoke tests exercised actual locally trained models using compatible MMASD skeleton sequences. These samples came from the full-cohort training data and verify functioning end-to-end inference — not independent test accuracy.

---

## Quick Start

### Prerequisites

- Python 3.10
- Git
- Windows PowerShell for the commands below

### 1. Clone the Repository

```powershell
git clone https://github.com/PragyaNishi/ASDInsight.git
cd ASDInsight
```

### 2. Create a Virtual Environment

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Optional local environment configuration:

```powershell
Copy-Item .env.example .env
```

### 4. Launch the Application

```powershell
.\.venv\Scripts\python.exe -m uvicorn asdinsight.web.app:app --host 127.0.0.1 --port 8000
```

*(With the virtual environment activated, `python -m uvicorn asdinsight.web.app:app --host 127.0.0.1 --port 8000` is equivalent.)*

Open `http://127.0.0.1:8000` and sign in or use the available local demo mode.

### 5. Explore the Available Workflows

- Try the built-in synthetic skeleton verification sequence in **Video Analysis** to inspect processing and reporting without using a real person's video.
- Explore the research evaluation and model comparisons where the required local artifacts are available.
- With authorized ROMP2D data and trusted compatible model artifacts installed locally, use the authenticated offline research prediction API.

> [!NOTE]
> The core application starts even when restricted datasets or git-ignored research artifacts are missing. Advanced offline inference and some research results depend on authorized local assets and are reported as unavailable when absent. A fresh repository clone does not include all datasets and fitted research models.

---

## API Overview

| Method | Endpoint | Purpose |
| :---: | :--- | :--- |
| `GET` | `/api/v1/health` | Service health and diagnostic-model status |
| `GET` | `/api/v1/research/models` | Research model availability and compatibility |
| `GET` | `/api/v1/research/offline/samples` | Authorized local research samples using opaque tokens |
| `POST` | `/api/v1/research/offline/predict` | Compatible offline research-model prediction |

Research endpoints require authentication. Prediction also requires the application's CSRF protection (`X-CSRF-Token`).

The diagnostic health contract remains unchanged:

```json
{
  "model_loaded": false,
  "model_version": null
}
```

This intentionally disabled diagnostic status is separate from research-model availability.

---

## Testing and Reproducibility

<div align="center">

| **209** | **0** | **206 + 3 skipped** | **Green** |
| :---: | :---: | :---: | :---: |
| Local Tests Passed | Local Tests Failed | Fresh-Clone / CI Suite | Ubuntu CI (`main`) |

</div>

*Latest verified checkpoint: **Task 22C** (`da9dcfa`), with `3` consecutive passing Ubuntu GitHub Actions runs (`1c3d0ac`, `467fa4b`, `da9dcfa`).*

```powershell
# Run the test suite
python -m pytest -q --tb=short

# Verify dependency consistency
python -m pip check

# Verify JavaScript syntax
node --check src/asdinsight/web/static/app.js
```

### Testing Coverage

The automated suite covers video input and feature-processing validation, authentication and CSRF protection, user-level data isolation, schema compatibility, research-model checksum verification, missing-artifact and unavailable-dataset behavior, domain-restricted inference, calibrated vs. uncalibrated output semantics, offline inference, and application regression testing. Historical artifact checksum verification also passed.

Some genuine-inference tests require locally installed research assets and skip cleanly when those assets are absent on a fresh clone.

> **Remote CI status:** Ubuntu GitHub Actions (`ci.yml`, Python `3.10`) passed across three consecutive `main` commits: `1c3d0ac` (run `52949184558`), `467fa4b` (run `52954205353`), and `da9dcfa` (run `52977006703`). On a fresh clone without git-ignored local datasets/artifacts, `206` tests pass, `3` optional-artifact integration tests skip cleanly, and `0` fail.

---

## Repository Structure

```text
ASDInsight/
├── .github/
│   └── workflows/           CI configuration
├── configs/                 Application and experiment settings
├── docs/
│   ├── presentation/        Demo screenshots and presentations
│   ├── release/             Release notes and limitations
│   ├── research/            Experiment reports and project progress
│   └── research_planning/   Proposed data collection protocols
├── src/
│   └── asdinsight/
│       ├── data/            Dataset adapters and preprocessing
│       ├── features/        Movement and temporal features
│       ├── landmarks/       Pose extraction and normalization
│       ├── models/          Training, evaluation and inference
│       ├── reporting/       Structured report generation
│       ├── video/           Video ingestion and quality checks
│       └── web/             FastAPI, authentication and interface
├── tests/                   Automated and regression tests
├── artifacts/               Research artifacts (mostly local / git-ignored)
├── .env.example
├── .gitignore
├── pyproject.toml
└── README.md
```

---

## Limitations & Responsible Use

ASDInsight prioritizes transparent evaluation and responsible interpretation of model outputs.

| Research Limitation | Current Handling |
| :--- | :--- |
| Limited participant cohort | Repeated participant-grouped validation and transparent generalization-gap reporting |
| Activity imbalance | Class-aware metrics and targeted feature refinement |
| Sing-and-clap vs. drumming confusion | Targeted discrimination improvements, with remaining class-level limitations |
| ROMP2D–MediaPipe domain mismatch | Fail-closed server-side compatibility enforcement (`HTTP 422`) |
| No independent external evaluation cohort | Performance claims restricted to reported offline experiments |
| Enhanced-MMASD access and schema uncertainty | No acquisition or training until legitimate access and compatibility are established |
| Missing matched clinical controls | No diagnostic, clinical, or screening claims |
| Dataset and model redistribution restrictions | Keep restricted data and artifacts local; verify applicable rights before sharing |

The application is intended for local research demonstration rather than production or clinical deployment. Use only video data you are authorized to process, and obtain applicable institutional approvals before collecting human-subject research data.

---

## Development Roadmap

### Completed Milestones

- [x] Video ingestion and quality assessment
- [x] Landmark extraction and normalization
- [x] Temporal skeleton preprocessing
- [x] Classical machine learning benchmarks
- [x] GRU and Temporal CNN implementation
- [x] Participant-grouped evaluation and repeated grouped validation
- [x] Targeted model optimization and separate probability calibration
- [x] Common pose feature representation (source-domain benchmark)
- [x] MediaPipe extraction infrastructure
- [x] Enhanced-MMASD fail-closed adapter safeguards
- [x] Verified offline research inference backend (Task 21)
- [x] Authentication, reporting, and research evaluation dashboards

### Current Development

- [x] Interactive frontend redesign, Inference Studio, and final integration review — **Task 22**
- [x] Final documentation, release, and deployment preparation — **Task 23** *(pending tag/release approval)*

### Future Research

- [ ] Authorized MediaPipe-compatible training data
- [ ] Target-domain activity-recognition training
- [ ] Independent external validation
- [ ] Real-video model compatibility assessment

*Future target-domain research is separate from the planned completion of the current academic prototype.*

---

## Research References

- **MMASD:** [MMASD: A Multimodal Dataset for Autism Intervention Analysis](https://arxiv.org/abs/2306.08243) · [Official Repository](https://github.com/Li-Jicheng/MMASD-A-Multimodal-Dataset-for-Autism-Intervention-Analysis)
- **Enhanced-MMASD (MMASD+):** [MMASD+ Research Paper](https://arxiv.org/abs/2408.15077) · [Repository](https://github.com/pavanravva/Enhanced-MMASD)
- **DREAM:** [Billing et al., *PLOS ONE* (2020) — The DREAM Dataset](https://doi.org/10.1371/journal.pone.0236939)
- **ChildPlay Gaze:** [Idiap ChildPlay Gaze Dataset Portal](https://www.idiap.ch/en/dataset/childplay-gaze) · [Official GeomGaze Repository](https://github.com/idiap/geomgaze)
- **SSBD:** [Rajagopalan et al., ICCV (2013) — Official Dataset Page](https://rolandgoecke.net/research/datasets/ssbd/)
- **MMDB / Response-to-Name:** [Rehg et al., CVPR (2013) — Decoding Children's Social Behavior](https://doi.org/10.1109/CVPR.2013.438)

*These references acknowledge upstream research. They do not imply endorsement or permission to redistribute restricted human-subject data.*

---

## Author

**Pragya Nishi**  
B.Tech Computer Science and Engineering (AI/ML)  
Manipal University Jaipur

- GitHub: [https://github.com/PragyaNishi](https://github.com/PragyaNishi)
- LinkedIn: [https://www.linkedin.com/in/pragya-nishi](https://www.linkedin.com/in/pragya-nishi)

---

*Built as a research-oriented AI/ML and computer vision portfolio project, emphasizing reproducible experimentation, responsible data handling and interpretable motor activity analysis. Intended for academic research only — not for clinical diagnosis or screening.*
