# ASDInsight — Project Overview (Academic & Portfolio Reference)

**Package Version:** `0.4.0` *(proposed prototype tag: `v0.5.0-demo`)*  
**Classification:** Exploratory, non-diagnostic academic research prototype  
**Diagnostic Endpoint Contract:** `GET /api/v1/health` → `model_loaded: false`, `model_version: null`, `ephemeral_only: true`  
**Latest Verified Checkpoint:** Task 22C (`da9dcfa`) — `209/209` local tests passed; `206 passed, 3 skipped, 0 failed` on fresh clone; `3` consecutive green Ubuntu CI runs (`1c3d0ac`, `467fa4b`, `da9dcfa`)  
**Presentation Deck:** [ASDInsight_Academic_Presentation.pptx](./ASDInsight_Academic_Presentation.pptx) *(Task 11 baseline binary; slide update guide below — `python-pptx` is not installed in `.venv`)*  
**Demonstration Script:** [ASDInsight_Demonstration_Script.md](./ASDInsight_Demonstration_Script.md)  
**Release Notes:** [release_notes_v0.5.0-demo.md](../release/release_notes_v0.5.0-demo.md)

---

## 1. Project Summary

**ASDInsight** is a privacy-first, locally runnable AI/ML research platform that combines computer vision, modular multi-dataset adapters, temporal feature engineering, participant-aware machine learning, and an interactive web interface across two strictly separated workflows:

1. **Ephemeral Video Analysis (`MediaPipe`):** Single-pass OpenCV streaming QA, MediaPipe landmark extraction, interpretable movement indicators, owner-scoped report history, and escaped PDF/HTML/JSON report generation — with automatic deletion of temporary uploaded videos.
2. **Offline Motor Activity Recognition (`MMASD ROMP2D`):** Leak-free participant-grouped benchmarking across `1,693` clips (`32` participants, `11` motor activity classes), targeted feature optimization (`Task 18`), probability calibration with selective abstention (`Task 17`), cross-domain common pose representation benchmarking (`Task 19`), and genuine checksum-verified offline inference (`Tasks 21–22C`).

A hardened `mediapipe_pose33_activity_v1` extraction pipeline (`Tasks 5A–5E`), fail-closed `Enhanced-MMASD` adapter (`Task 20`), and supervisor-ready ethics package (`Tasks 6–7`, `D-01–D-10` all `PENDING`) prepare future authorized target-domain work. ASDInsight is **not** clinically validated, **not** production-ready, and does **not** diagnose or screen for autism.

---

## 2. Six-Dataset Research Ecosystem

| Dataset | Modality | Verified Local Scope | Role in ASDInsight |
| :--- | :--- | :--- | :--- |
| **MMASD** | ROMP2D skeleton sequences | `1,693` clips, `32` participants, `11` classes | **Sole** supervised motor activity benchmark source |
| **DREAM** | Kinect v2 3D upper-body skeletons (no hips), gaze, metadata | `3,121` session JSONs + `2` metadata JSONs (`3,123` JSON / `3,126` total files); `61` published participants | Parsed session data integration *(not used in training)* |
| **ChildPlay Gaze** | Clip-level gaze annotations | `401` parsed clip records (`409` CSV / `414` total files; `0` frames) | Metadata & visual-attention schema research |
| **SSBD** | Temporal behavioural XML intervals | `133` intervals across `75` video IDs (`75` XML / `80` total files; `0` frames) | Event-annotation schema compatibility |
| **MMDB / Response-to-Name** | Multimodal behavioural annotations | `0` local files | Future research *(access pending)* |
| **Enhanced-MMASD (MMASD+)** | MediaPipe-derived skeleton CSVs | `0` local files; license & `75`-col schema unverified | Fail-closed adapter ready *(authorization pending)* |

---

## 3. Verified Machine Learning Results (Offline `MMASD ROMP2D` Only)

### Task 4 Six-Model Benchmark (`3-fold` participant-grouped CV, `1,693` clips, `32` participants, `11` classes)

| Model | OOF Macro-F1 | Balanced Acc | Weighted F1 | Accuracy | Train–OOF Gap |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **RBF-SVM** | **`0.7821`** | **`0.7753`** | **`0.7991`** | `0.7974` | `0.2013` |
| **Random Forest** | `0.7773` | `0.7636` | `0.7976` | **`0.8009`** | `0.2149` |
| **HistGradientBoosting** | `0.7567` | `0.7432` | `0.7832` | `0.7850` | `0.2433` |
| **Logistic Regression** | `0.7442` | `0.7619` | `0.7509` | `0.7437` | **`0.1929`** |
| **Temporal CNN** | `0.7407` | `0.7503` | `0.7598` | `0.7590` | `0.2251` |
| **GRU** | `0.7206` | `0.7282` | `0.7432` | `0.7383` | `0.2620` |

### Tasks 17–19 Repeated Distinct Grouped Validation (`CTRL-5` & `ALL-8` Partitions)

| Experiment | Scope | Mean Macro-F1 | Train–OOF Gap | Notes |
| :--- | :--- | :---: | :---: | :--- |
| Matched SVM Baseline (Task 17 ref) | `CTRL-5` / `ALL-8` | `0.7625` / `0.7631` | `0.2202` / `0.2196` | `d→s` FP: `47.6` (`CTRL-5`), `48.9` (`ALL-8`) |
| Task 17 Optimized SVM (`243` dims) | `CTRL-5` | `0.7883 ± 0.0103` | `0.1816` | Balanced Acc `0.7857`; `d→s` FP: `67.8` |
| **Task 18 Targeted SVM (`255` dims, `p=0.5`)** | `CTRL-5` / `ALL-8` | **`0.7957 ± 0.0076`** / **`0.7969 ± 0.0105`** | `0.1808` / `0.1812` | **`d→s` FP cut to `36.6` (`CTRL-5`) / `35.12` (`ALL-8`)**; `sac` F1 `0.5502` |
| Task 19 Common Pose (`102` dims) | `CTRL-5` | `0.7943 ± 0.0106` | **`0.1585`** | `60%` fewer features *(source-domain ROMP2D only)* |

- **Probability Calibration (`Task 17` RF-243, TempScale `T=0.6387`):** `Brier 0.3076`, `NLL 0.7485`, `ECE 0.0419`; selective accuracy `85.93%` vs `80.10%` at `85.7%` coverage (`+5.83 pp`).
- **Legacy `v1` Baseline (`110` clips, `31` participants, `5-fold`):** Train `99.56%`, OOF `51.22%`, gap `48.34 pp` (preserved unchanged, SHA-256 verified).

---

## 4. Application, Security & Verification Summary

- **Backend API:** `FastAPI`, `Uvicorn`, `Pydantic`, `SQLite`, salted `scrypt` passwords, SHA-256 session cookies (`HttpOnly; SameSite=Lax`), double-submit `X-CSRF-Token`, per-IP rate limiting, owner-scoped reports, server-side `HTTP 422` domain compatibility guard, and SHA-256 verified model registry (`GET /api/v1/research/models`, `GET /api/v1/research/offline/samples`, `POST /api/v1/research/offline/predict`).
- **Frontend SPA (`Tasks 22A–22C`):** Midnight Navy/Indigo/Teal design, viewport-fit `100dvh` auth, Account Profile dropdown/view, loop-free Back navigation, Offline Research Inference Studio (SVM margins vs calibrated RF probabilities + abstention banner), Model Evaluation (5 metrics, raw/normalized confusion matrix, SVG Reliability Diagram), 6-source Dataset Explorer, and Video Analysis QA/Reports workflow.
- **Verification:** `209/209` local tests passed; `206 passed, 3 expected optional-artifact skips, 0 failed` on fresh clone; `3` consecutive green Ubuntu GitHub Actions runs (`1c3d0ac`, `467fa4b`, `da9dcfa`); clean `pip check` & `node --check`; intact checksums (`v1`, `stage14D`, `task4` `45/45`, `task17` `4/4`, `task18` `2/2`, `task19` `1/1`); `11` verified final screenshots in `docs/presentation/screenshots/task22c/`.

---

## 5. Technical Limitations & Future Work

- **Non-diagnostic & offline only:** Zero verified ASD-vs-TD datasets and zero authorized local real-person MediaPipe videos; `model_loaded: false`.
- **Small cohort & weak class:** `N=32` participants; `sing_and_clap_sac` remains hardest (`55.02%` F1 in Task 18).
- **Local prototype only:** Not designed for public multi-worker production hosting.
- **License / redistribution:** No root `LICENSE` file yet; legacy `research_model.joblib` is tracked in Git (verify redistribution rights before public release).
- **Future research:** Resolve `Task 7` (`D-01–D-10`) ethics approvals, verify `Enhanced-MMASD` license/schema, collect authorized adult-volunteer MediaPipe footage, and evaluate independent external cohorts.

---

## 6. Slide Update Guide for `ASDInsight_Academic_Presentation.pptx`

`python-pptx` is not installed in `.venv`, so the existing binary deck remains at the **Task 11** version (`2.85 MB`). If refreshing the deck in PowerPoint before a live defense, update slides to match the verified Task 22C/23 state:

| Slides | Update Summary |
| :---: | :--- |
| **1–2** | Title `ASDInsight — AI/ML Motor Activity Research Platform`; tag `v0.5.0-demo` (`pyproject.toml` `0.4.0`); note `209/209` local & green Ubuntu CI. |
| **3–4** | Six-dataset ecosystem table (add **Enhanced-MMASD** fail-closed adapter & **DREAM** `3,121` session JSONs / `61` participants). |
| **5–7** | Keep Task 4 6-model benchmark; add **Tasks 17–19** (`76.25% → 79.57%` CTRL-5; `76.31% → 79.69%` ALL-8; `102`-dim gap `15.85 pp`; `dr→sac` cut `67.8 → 36.6`). |
| **8–9** | Calibration & abstention slide (**RF-243 `T=0.6387`, `ECE 0.0419`, `+5.83 pp` selective accuracy**; SVM raw margins ≠ `%`). |
| **10–13** | Swap screenshots to `docs/presentation/screenshots/task22c/` (`01_auth`, `02_dashboard`, `03_inference_studio`, `06_rf_abstention`, `08_dataset_explorer`, `10_mobile_390`). |
| **14–16** | Reliability (`3` green Ubuntu CI runs, `206 + 3 skipped` fresh clone), `HTTP 422` domain guard, honest limitations & future work. |
