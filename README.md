# ASDInsight

**AI-Based Early Screening of Autism Spectrum Indicators Using Video Behavioral Analysis**

> **Non-Diagnostic Disclaimer:** ASDInsight is a research and early behavioral-screening support prototype. It does **not** provide a medical or clinical diagnosis. All outputs represent quantitative behavioral observations and statistical indicators derived from video landmarks and should only be interpreted alongside qualified pediatric or clinical specialists.

---

## Project Overview

ASDInsight analyzes short behavioral videos through a modular, inspectable pipeline:

1. **Video Ingestion & Quality Assurance (`video`):** Validates format, duration, resolution, frame rate, brightness, sharpness, and subject detectability before running inference.
2. **Multimodal Landmark Extraction (`landmarks`):** Extracts Face, Pose, and Hand landmarks using MediaPipe with primary-subject tracking and coordinate normalization.
3. **Behavioral Indicator Engineering (`features`):** Computes interpretable kinematic and behavioral indicators across four domains:
   - Visual attention & head/gaze orientation proxies
   - Facial affect & expression dynamics
   - Motor & repetitive movement periodicity
   - Posture & communicative gestures
4. **Offline Training & Calibration (`datasets`, `ml`):** Harmonizes real behavioral datasets (`MMASD`, `SSBD`, `ChildPlay_Gaze`, `DREAM`, `MMDB_RTN`, subject to data access agreements) using strict participant-level (`subject_id`) cross-validation and probability calibration.
5. **Explainability & Reporting (`ml`, `reporting`):** Computes per-video SHAP feature attributions and exports a structured, downloadable PDF report.
6. **Web Application (`api`, `frontend`):** FastAPI backend and lightweight HTML/CSS/JS interface (to be implemented in later phases).

---

## Current Repository Structure (Phase 0)

```text
ASDInsight/
├── configs/
│   ├── default.yaml          # Runtime video, QA, landmark, feature, inference & PDF settings
│   └── training.yaml         # Reproducibility, dataset & participant-level CV settings
├── src/
│   └── asdinsight/
│       ├── __init__.py       # Package metadata
│       ├── config.py         # Pydantic-validated YAML + env configuration loader
│       └── schemas.py        # Shared typed contracts across all pipeline stages
├── tests/
│   ├── __init__.py
│   ├── test_config.py        # Configuration loading and validation tests
│   └── test_schemas.py       # Schema invariant and serialization tests
├── .gitignore
├── pyproject.toml            # Python 3.10 dependencies and pytest configuration
└── README.md
```

---

## Environment Setup (Windows, Python 3.10.7, CPU-First)

### 1. Create and Activate a Virtual Environment

Use the Python 3.10 interpreter (`py -3.10`) so global packages remain isolated:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
```

Expected output: `Python 3.10.7`.

### 2. Upgrade `pip` and Install Project Dependencies

```powershell
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### 3. Verify Package Imports and Run Tests

```powershell
python -c "import cv2, mediapipe, numpy, pandas, sklearn, shap, fastapi, reportlab; print('OK:', numpy.__version__, mediapipe.__version__, shap.__version__)"
pytest
```

---

## Development Rules & Data Governance

- **No Synthetic Patient Data:** Datasets (`data/raw/`, `data/processed/`) must come strictly from authorized sources under their respective data-use agreements.
- **Participant-Level Splitting:** Offline training enforces grouping by `subject_id` so clips from the same child never cross train/test splits.
- **Privacy First:** Uploaded videos and temporary files are excluded from Git and designed for ephemeral local processing.
