# ASDInsight — AI/ML Motor Activity Research Platform (`v0.5.0-demo`)

> **Proposed release tag:** `v0.5.0-demo` (package version in `pyproject.toml` remains `0.4.0`)  
> **Scope:** Exploratory, non-diagnostic academic and portfolio research prototype. Not clinically validated, not an autism diagnostic or screening tool, and not production-ready.

---

## Project Objective

**ASDInsight** is a privacy-first, locally runnable AI/ML research platform that separates:
1. **Ephemeral Video Analysis (`MediaPipe`)** — validated video upload, streaming quality assessment, landmark extraction, interpretable movement indicators, and server-generated PDF/HTML/JSON reports with automatic temporary-file deletion.
2. **Offline Motor Activity Recognition (`ROMP2D`)** — leak-free participant-grouped benchmarking across `MMASD` skeleton sequences and genuine checksum-verified offline research inference with explicit calibration/abstention semantics.

`GET /api/v1/health` intentionally preserves `model_loaded: false`, `model_version: null`, and `ephemeral_only: true`. Incompatible MediaPipe video-upload inputs are rejected server-side (`HTTP 422`) when routed to ROMP2D models.

---

## Key Capabilities

- **Six-dataset modular adapter ecosystem:** `MMASD` (`1,693` clips, `32` participants, `11` classes — sole supervised benchmark source), `DREAM` (`3,121` session JSONs + `2` metadata JSONs = `3,123` local JSON files / `3,126` total files on disk; Kinect v2 upper-body without hips; not trained), `ChildPlay Gaze` (`401` parsed records, `0` frames), `SSBD` (`133` intervals across `75` XML files, `0` frames), `MMDB / Response-to-Name` (`0` local files), and `Enhanced-MMASD / MMASD+` (`0` local files, fail-closed adapter pending license/schema verification).
- **End-to-end video QA & reporting:** OpenCV validation, brightness/blur/framing QA breakdown, MediaPipe extraction, owner-scoped Previous Reports with search/filter/reopen/delete, and escaped PDF/HTML/JSON exports.
- **Genuine offline research inference:** Trusted model registry (`GET /api/v1/research/models`), opaque-token sample browser (`GET /api/v1/research/offline/samples`), CSRF-protected inference (`POST /api/v1/research/offline/predict`), and SHA-256 artifact integrity checks.
- **Interactive research interface:** Responsive Midnight Navy/Indigo/Teal SPA (`100dvh` auth, Account Profile, Back navigation), **Offline Research Inference Studio**, **Model Evaluation** (5-metric selector, raw/normalized confusion matrix, 5-partition table, genuine **SVG Reliability Diagram**), and **6-source Dataset Explorer**.

---

## Benchmark Highlights (`MMASD ROMP2D` — Offline Only)

### Task 4 Six-Model Temporal Benchmark (`3-fold` participant-grouped CV, `1,693` clips, `32` participants, `11` classes)

| Model | Macro-F1 | Balanced Accuracy | Weighted F1 | Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| **RBF-SVM** | **78.21%** | **77.53%** | **79.91%** | 79.74% |
| Random Forest | 77.73% | 76.36% | 79.76% | **80.09%** |
| HistGradientBoosting | 75.67% | 74.32% | 78.32% | 78.50% |
| Logistic Regression | 74.42% | 76.19% | 75.09% | 74.37% |
| Temporal CNN | 74.07% | 75.03% | 75.98% | 75.90% |
| GRU | 72.06% | 72.82% | 74.32% | 73.83% |

### Repeated Distinct Grouped Validation & Optimization (Tasks 17–19)

| Model / Experiment | Scope | Mean Macro-F1 | Train–OOF Gap | Key Outcome |
| :--- | :--- | :---: | :---: | :--- |
| Matched SVM Baseline (Task 17 ref) | `CTRL-5` partitions | `76.25%` | `22.02 pp` | `76.31%` on `ALL-8` |
| Task 17 Optimized SVM (`243` dims) | `CTRL-5` partitions | `78.83%` | `18.16 pp` | `+2.58 pp` vs baseline |
| **Task 18 Targeted SVM (`255` dims, `p=0.5`)** | `CTRL-5` / `ALL-8` | **`79.57%`** / **`79.69%`** | `18.08` / `18.12 pp` | **`+3.32 pp` vs matched `CTRL-5` baseline**; `dr→sac` FP cut `67.8 → 36.6` (`CTRL-5`), `68.5 → 35.12` (`ALL-8`) |
| Task 19 Common Pose (`102` dims) | `CTRL-5` partitions | `79.43%` | **`15.85 pp`** | `60%` fewer features *(source-domain ROMP2D only)* |

### Calibration & Abstention
- **Task 17 Temperature-Scaled Random Forest (`T = 0.6387`):** `Brier 0.3076`, `NLL 0.7485`, `ECE 0.0419`; selective accuracy improves from `80.10%` to `85.93%` (`+5.83 pp`) at `85.7%` coverage.
- **Strict output separation:** Uncalibrated SVM decision margins are **never** displayed as confidence percentages; calibrated RF supports explicit thresholded abstention (e.g., abstains on uncertain `Sing and Clap` samples below `95%`).

---

## Verification & CI Status

| Check | Result |
| :--- | :--- |
| Full local `pytest` suite | **`209 passed, 0 failed`** |
| Fresh-clone / GitHub Actions `pytest` | **`206 passed, 3 expected optional-artifact skips, 0 failed`** |
| Ubuntu GitHub Actions (`ci.yml`, Python `3.10`) | **Green across 3 consecutive runs:** `1c3d0ac` (`52949184558`), `467fa4b` (`52954205353`), `da9dcfa` (`52977006703`) |
| JavaScript syntax (`node --check`) | Passed |
| Dependency check (`pip check`) | No broken requirements found |
| Protected checksums | `v1`, `stage14D`, `task4` (`45/45`), `task17` (`4/4`), `task18` (`2/2`), `task19` (`1/1`) intact |
| Live browser QA | Verified via headless Chrome using non-person synthetic MP4 + authorized local offline ROMP2D samples |

---

## Installation & Local Deployment

```powershell
git clone https://github.com/PragyaNishi/ASDInsight.git
cd ASDInsight
py -3.10 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m uvicorn asdinsight.web.app:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000`.

### Fresh-Clone vs. Local-Asset Behavior Matrix

| Feature | Fresh Clone (No Local Data/Artifacts) | With Authorized Local Datasets & Artifacts |
| :--- | :--- | :--- |
| Auth, Dashboard, Profile, Back Nav | Available | Available |
| Video Upload, QA, Synthetic Verification Sequence, PDF/HTML/JSON Reports | Available | Available |
| Legacy `v1` Research Demo | Available *(artifact tracked in Git)* | Available |
| Task 4 Model Benchmark & Evaluation | Gracefully reported unavailable | Full interactive dashboard |
| Task 17/18 Offline Research Inference Studio | Gracefully reported unavailable | Genuine SVM margins & calibrated RF probabilities |
| Live MediaPipe Activity Classification | Disabled (`HTTP 422`) | Disabled (`HTTP 422`) |

---

## Remaining Limitations & Responsible Use

1. **Non-diagnostic scope:** Zero verified ASD-vs-TD control datasets exist locally; ASDInsight does not diagnose or screen for autism.
2. **Offline domain only:** No authorized MediaPipe-native training footage exists locally yet; `ROMP2D ≠ MediaPipe Pose 33`.
3. **Small cohort & class overlap:** `N=32` participants (`18.08–18.12 pp` Task 18 gap; `15.85 pp` Task 19 gap); `sing_and_clap_sac` remains hardest (`55.02%` F1 in Task 18).
4. **Synthetic upload verification:** Browser upload QA used a disposable non-person synthetic MP4 (`640×480`, `11.0s`, `15 FPS`); real-person adult-volunteer footage requires ethics approval (`Task 7` `D-01–D-10` pending).
5. **Local prototype only:** Single-process SQLite and in-memory rate limiting are not intended for public multi-user production hosting.

### License & Redistribution Note
- This repository currently has **no root `LICENSE`** file. Choose and add an explicit license before granting external reuse rights.
- `artifacts/models/research_mmasd_activity_romp2d_110/research_model.joblib` is currently tracked in Git. Because upstream `MMASD` publishes software under Apache-2.0 without a separate human-subject data-use agreement, verify redistribution permissions before publishing or redistributing derived model artifacts publicly. No files were deleted and Git history was not rewritten.
