# ASDInsight — Demonstration & Release-Readiness Guide (Task 9)

> **Release Verdict:** **`DEMO-READY ACADEMIC / PORTFOLIO RESEARCH PROTOTYPE`**
> **NOT** production-ready, **NOT** clinically validated, and **NOT** an autism diagnostic or screening system.
> The diagnostic classifier remains intentionally disabled (`GET /api/v1/health` → `model_loaded: false`, `model_version: null`).

---

## 1. Project Overview

**ASDInsight** is a privacy-first, locally runnable research prototype for:
1. **Ephemeral video quality assessment & behavioral indicator extraction** (OpenCV QA, MediaPipe landmark extraction, interpretable upper-body indicators, PDF/HTML/JSON reports).
2. **Transparent offline research benchmarking** of non-diagnostic 11-class motor activity recognition on derived **MMASD ROMP2D** skeleton sequences (`v1` 110-clip baseline and `Task 4` 1,693-clip temporal benchmark).
3. **Prepared, code-hardened MediaPipe Pose 33 infrastructure** (`mediapipe_pose33_activity_v1`) ready for a future authorized, ethically approved adult-volunteer pilot (`docs/research/`).

---

## 2. Implemented Features

- **Authentication & Privacy:** local email/password registration & login (`scrypt` salted hashes, HTTP-only session cookies, CSRF double-submit header, sliding-window rate limiting), local demo session mode, zero-retention temporary video deletion, and strict per-user report ownership.
- **Video Upload & Quality Assessment (Tasks 1–2):**
  - Visual byte-upload progress bar (`xhr.upload.onprogress`) distinctly separated from server-side processing (no fake percentages), plus Cancel / Retry / Choose Another Video recovery and duplicate-click guards.
  - Pre-analysis and post-analysis **per-check QA breakdown tables** (`PASS` / `WARN` / `FAIL`, measured value vs. expected threshold, plain-language remediation hints) plus container metadata (`Frames / Codec`, `File Size`).
- **Results & Report Exports (Task 2):**
  - Structured sections for Overview, QA Checks, Telemetry, Behavioral Indicators, and Warnings.
  - Reliable PDF, HTML, and JSON downloads via `fetch()` with inline error banners on `401`/`404`/`500` errors (no raw browser error pages) and duplicate-download guards.
- **Previous Reports (Task 2):**
  - Responsive search, QA status filter, input type filter, loading spinner, empty-account CTA, no-match Clear Filters state, error-with-Retry state, and delete/view/download actions.
- **Research & Dataset Views:**
  - `Research & Datasets`: honest local availability status (`MMASD`, `DREAM`, `ChildPlay_Gaze`, `SSBD`, empty `MMDB_RTN`).
  - `Research Demo` & `Research Evaluation` (`v1` 110-clip MMASD ROMP2D baseline — preserved intact).
  - **`Model Benchmark (Task 4)` (Task 8):** offline 6-model × 11-class evaluation dashboard loaded read-only from `artifacts/models/research_mmasd_temporal_task4_v1/` with metric-leader cards, grouped bar chart, full comparison table, `11×6` per-class F1 heatmap, `sing_and_clap_sac ↔ drumming_dr` callout, interactive `11×11` confusion matrix selector, anonymized participant-level accuracy distribution (**zero raw participant IDs**), and honest limitations.
- **Accessibility & Responsive Polish (Task 9):** `aria-current="page"` on active sidebar items, `aria-expanded` / `aria-controls` on mobile menu button, consistent `:focus-visible` keyboard rings, and `@media (max-width: 720px)` layouts.

---

## 3. Research Capabilities (Strict Offline Scope)

| Benchmark / Pipeline | Modality & Size | Status | Notes |
| --- | --- | --- | --- |
| **`v1` MMASD Activity Baseline** | ROMP2D, `110` clips, `31` participants | Preserved (`SHA-256` intact) | Experimental `Research Demo` & `Research Evaluation` pages; high overfitting gap (`0.4834`). |
| **`v2` & `v3` Isolated Studies** | ROMP2D, `1,416` / `1,637` clips | Preserved offline | Paired Stage 6.1B & forensic Stage 6.1C audit (`v3` significantly improved `v2` across 24/24 matched comparisons). |
| **Task 3/4 Temporal Benchmark** | ROMP2D, `1,693` clips, `32` participants, `3-fold` CV | Displayed in `Model Benchmark (Task 4)` | `SVM (RBF)` Macro-F1 `0.7821`, `Random Forest` `0.7773`, `HistGradientBoosting` `0.7567`, `Logistic Regression` `0.7442`, `Temporal CNN` `0.7407`, `GRU` `0.7206`. Exploratory on reused dataset. |
| **Task 5A–5E MediaPipe Pipeline** | MediaPipe Pose 33 (`15` landmarks, `(64, 83)` seq) | Code-hardened & synthetic-tested | Zero real participant videos extracted yet; awaiting ethics approval & adult volunteer pilot (`Task 6–7` docs). |

---

## 4. Supported Workflows

1. **Academic / Portfolio Walkthrough:** Register or enter Local Demo Mode → inspect `Dashboard` → explore `Research & Datasets` → inspect `Model Benchmark (Task 4)` (comparing 6 models, class F1 heatmap, confusion matrices, anonymized participant spread, and limitations) → inspect `Research Evaluation` (`v1`).
2. **Video Quality & Behavioral Indicator Check:** Upload an authorized non-sensitive clip (MP4/MOV/AVI/WEBM) → run **Video Quality Check** → inspect per-check pass/warn/fail table → run **Start Behavioral Analysis** → inspect **Results** → download PDF/HTML/JSON → manage via **Previous Reports**.
3. **Synthetic Verification Without Camera:** Inside `Video Analysis` → expand *Advanced Research Mode: Analyze Pre-Extracted Skeleton Sequence JSON* → click **Load Synthetic Verification Sequence** → **Analyze Skeleton JSON**.

---

## 5. Features Explicitly NOT Supported

- **Autism diagnosis, screening, risk scoring, or clinical severity prediction.**
- **Live MediaPipe activity-recognition predictions** (no MediaPipe-native trained model exists yet; ROMP2D results do **not** transfer).
- **Calibrated probability estimates** (`Task 4` probabilities are uncalibrated; `SVM (RBF)` emits decision scores only).
- **Multi-person pose tracking** (`MediaPipeSolutionsBackend` Pose is single-person only).
- **Public redistribution of datasets or raw videos** (blocked by upstream licences and privacy rules).

---

## 6. Known Limitations

- `N = 32` participants in MMASD (`drumming_dr` = `545/1,693`, `32.2%` class imbalance).
- Nonlinear train-to-OOF Macro-F1 gaps (`0.193–0.262`; `HistGradientBoosting` reaches `1.000` training F1).
- `sing_and_clap_sac` is the weakest class across all 6 Task 4 models (`0.434–0.532` F1).
- Unverified native MMASD recording FPS (`25–30 fps` range reported upstream).
- Zero authorized real-person MediaPipe Pose 33 footage tested to date.
- Local SQLite/in-memory rate limiter is designed for single-process local demonstration, not multi-instance production hosting.

---

## 7. Local Setup Instructions

```powershell
# From repository root (Python 3.10.7 tested)
.\.venv\Scripts\uvicorn asdinsight.web.app:app --reload
```
Open `http://127.0.0.1:8000`. Verify health status at `http://127.0.0.1:8000/api/v1/health` (`model_loaded: false`, `model_version: null`).

To run automated verification:
```powershell
.\.venv\Scripts\python.exe -m pytest -q --tb=short
node --check src\asdinsight\web\static\app.js
```

---

## 8. Verification Status: Automated vs. Manual Browser

| Check | Status | Evidence |
| --- | --- | --- |
| Full Python test suite (`pytest`) | **Automated — PASSED** | `183/183` passed (`FULL_EXIT=0`, Task 9 re-verified below) |
| JS syntax check (`node --check`) | **Automated — PASSED** | `NODE_EXIT=0` |
| DOM ID wiring (`getElementById`) | **Automated — PASSED** | `200/200` references verified, `0` missing |
| Task 8 ↔ Task 4 exact metric parity & zero participant ID leak | **Automated — PASSED** | Verified across all `6` models, `11` classes, `11×11` CMs, and `32` participants |
| Protected `v1` SHA-256 & Task 4 checksums (`45/45`) | **Automated — PASSED** | `v1`: `855C67CF5DC2457FD3D8CACECBFA8DD068798A9CAA47458F933B2143F782F4B5` |
| Visual browser walkthrough (desktop + `≤ 720px` mobile) | **Manual — OUTSTANDING** | Must be performed locally in Chrome/Edge using the checklist below |
| Real-person authorized video upload test | **Manual — OUTSTANDING** | Pending authorized non-sensitive adult clip (never use children's footage) |

---

## 9. Manual Demonstration Checklist

1. [ ] Open `http://127.0.0.1:8000`; verify non-diagnostic notice on Sign In page and test **Continue in Local Demo Mode** (and/or register a test account).
2. [ ] Check **Dashboard** KPIs, status pills (`ASD Diagnostic Model: Unavailable`), and navigation buttons (`Open Research Demonstration`, `Open Temporal Model Benchmark`).
3. [ ] Open **Video Analysis** → test **Load Synthetic Verification Sequence** → **Analyze Skeleton JSON** → verify **Results** renders cleanly and PDF/HTML/JSON downloads trigger without navigating to an error page.
4. [ ] Open **Previous Reports** → verify search box, QA status filter, input type filter, `Clear Filters`, `View`, `PDF`, `HTML`, and `Delete`.
5. [ ] Open **Model Benchmark (Task 4)** → verify all `6` models, `11` classes, `sing_and_clap_sac` callout, click each model tab to confirm confusion matrix & anonymized participant chart update cleanly, confirm zero participant IDs appear.
6. [ ] Resize browser to `≤ 720px` width → verify mobile menu button (`aria-expanded`), stacked toolbars, and horizontally scrollable matrices.
7. [ ] Test keyboard `Tab` focus rings across sidebar, tabs, and download links; click **Logout** and confirm dashboard/report/research state clears completely.

---

## 10. Remaining Release Blockers (Before Any Clinical or Production Claim)

1. Institutional ethics/IRB approval and approved adult-volunteer recordings (`docs/research/task7_protocol_freeze_checklist.md`).
2. Real-world MediaPipe Pose 33 technical validation & domain-shift testing.
3. Resolution of overfitting gaps (`0.19–0.26`), `sing_and_clap_sac` weakness, and uncalibrated probabilities.
4. Production deployment security review (HTTPS reverse proxy, persistent rate limiting, backups, institutional privacy governance).
