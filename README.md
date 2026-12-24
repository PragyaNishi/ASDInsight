# ASDInsight

**AI-Based Early Behavioural Indicator Analysis from Video (Non-Diagnostic Research Prototype)**Version: `0.4.0` | Python: `>=3.10,<3.11` (verified on Python `3.10.7`)

> **Important Non-Diagnostic Disclaimer:** ASDInsight is a research prototype for quantitative behavioural-indicator extraction and experimental motor activity recognition. It is **not** a medical device, **not** clinically validated, **not** production-ready, and does **not** diagnose or screen for Autism Spectrum Disorder (ASD). No local dataset contains verified binary ASD-versus-typically-developing (TD) labels, and no ASD-vs-TD diagnostic classifier is loaded in the web application (`model_loaded: false`, `model_version: null`).

---

## Project Purpose, Scope & Current Status

ASDInsight keeps four concerns strictly separated:

1. **Live User Video / Skeleton Analysis** — ephemeral container validation, single-pass OpenCV streaming QA, MediaPipe landmark extraction, and quantitative behavioural indicator computation (zero raw video retention).
2. **ASD Diagnostic Prediction** — **unavailable / intentionally disabled** (`model_loaded: false`, `model_version: null` on `/api/v1/health`).
3. **Experimental Motor Activity Recognition (`Research Demo`)** — isolated, explicitly non-diagnostic workflow loading ONLY the approved `MMASD` 11-class `romp_2d` research artifact (`SHA-256` + `non_diagnostic: true` + schema checked).
4. **Research Evaluation (`Research Evaluation`)** — read-only dashboard displaying verified offline metrics, 3-baseline comparison, 5-fold validation scores, genuine 11×11 out-of-fold confusion matrices, and mathematically derived per-class metrics from `evaluation_results.json`.

| Area | Status | Notes |
|---|---|---|
| FastAPI backend & multi-page web UI | Implemented | Ephemeral video upload, scrypt auth, CSRF, rate limiting, SQLite report history, escaped PDF/HTML/JSON exports |
| Video streaming & QA (`video/`) | Implemented (synthetic-verified) | Single-`VideoCapture` streaming, O(1) brightness/blur accumulation, container magic-byte validation |
| MediaPipe landmark extraction (`landmarks/`) | Implemented (**real-person pending**) | FaceMesh+Iris, Pose, Hands; cross-dataset `shoulder_width` normalization; see [mediapipe_validation_protocol.md](docs/mediapipe_validation_protocol.md) |
| Behavioural indicators (`features/`) | Implemented (unit-tested) | Core vs. optional/periodicity/conditional missingness gating; honest `lateral_head_shift_*` vs. yaw separation; corrected y-down wrist elevation |
| Participant-grouped ML & SHAP (`models/`) | Implemented | Leak-free `ParticipantGroupedCalibratedClassifier`, `average_precision`, regression metrics, SHA-256 artifact governance, calibrated SHAP, handcrafted temporal-summary proxies |
| Experiment A: `mmasd_activity` | **Evaluated & integrated (non-diagnostic)** | 11-class motor activity recognition on local `MMASD` `romp_2d` (110 balanced clips, 31 participants, 5-fold `StratifiedGroupKFold`) |
| Research Demo & Research Evaluation UI | Implemented | Isolated pages with eligibility checks, 27-feature inspector, overfitting callout, 11×11 CM heatmap, derived per-class metrics |
| Experiment B: `dream_ados_exploratory` | **Feasibility audited (deferred)** | 61 users / 3,121 sessions, ADOS-G mixed Module 1 (`n=55`) & Module 2 (`n=6`); training deferred pending module harmonization |
| Experiment C: `ChildPlay_Gaze`, `SSBD` | **Documented (metadata only)** | See [benchmark_tasks.md](docs/benchmark_tasks.md); no local RGB video files |
| `MMDB_RTN` | **Not present locally** | Empty directory (`0` files); requires external authorization |
| ASD-vs-TD diagnostic classifier | **Unavailable / intentionally refused** | Local datasets lack verified ASD vs. TD control labels |

---

## System Architecture

```text
ASDInsight/
├── artifacts/models/research_mmasd_activity_romp2d_110/
│   ├── manifest.json                         # SHA-256, task_name, schema & non_diagnostic=true governance metadata
│   ├── evaluation_results.json               # Verified offline 3-baseline CV/OOF metrics & 11x11 confusion matrices
│   └── research_model.joblib                 # Approved non-diagnostic sklearn Pipeline (SimpleImputer -> RandomForest)
├── configs/
│   ├── default.yaml                          # Runtime, security, video, QA, landmark, feature & inference config
│   ├── training.yaml                         # Offline CV, calibration, augmentation & selection config
│   └── experiments/
│       ├── mmasd_activity.yaml               # Experiment A: MMASD activity recognition
│       └── dream_ados_exploratory.yaml       # Experiment B: DREAM ADOS feasibility audit
├── docs/
│   ├── mediapipe_validation_protocol.md      # Authorized adult-volunteer technical test protocol
│   └── benchmark_tasks.md                    # Experiment C: ChildPlay_Gaze & SSBD scopes
├── src/asdinsight/
│   ├── __init__.py                           # Package version (0.4.0)
│   ├── config.py                             # Pydantic-validated YAML + env configuration
│   ├── schemas.py                            # Strict typed data contracts across all stages
│   ├── train.py                              # Offline reproducible research CLI (`python -m asdinsight.train`)
│   ├── video/                                # Container validation, single-pass streaming, O(1) QA
│   ├── landmarks/                            # MediaPipe backend, harmonization, cross-dataset normalization
│   ├── features/                             # Gaze/head, repetitive motion, gestures, conditional RTN, exploratory affect
│   ├── data/                                 # Dataset adapters, recursive inventory, registry, participant splits, E1/E2 checks
│   ├── models/
│   │   ├── research_activity.py              # Isolated SHA-256-pinned MMASD activity loader, predictor & eval reader
│   │   └── ...                               # Baselines, grouped calibration, augmentation, metrics, handcrafted proxies, SHAP
│   ├── reporting/                            # XML-escaped ReportLab PDF & standalone HTML report generators
│   └── web/                                  # FastAPI app, lazy ASGI entry, scrypt/SQLite store, rate limiter, CSRF, static UI
├── tests/                                    # 133 automated unit, integration, security & regression tests
├── .env.example                              # Safe example environment overrides (no secrets)
└── pyproject.toml                            # Pinned Python 3.10 dependencies and pytest settings
```

---

## Installation & Setup (Windows, Python 3.10.7)

> Use the `.venv` Python 3.10 interpreter explicitly if system `PATH` points to another Python version.

```powershell
# 1. Create and activate the virtual environment
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version  # Expected: Python 3.10.7

# 2. Install pinned dependencies
python -m pip install --upgrade pip
pip install -e ".[dev]"

# 3. Copy safe example env config (optional)
Copy-Item .env.example .env
```

### Start the Web Application

```powershell
.\.venv\Scripts\uvicorn.exe asdinsight.web.app:app --host 127.0.0.1 --port 8000
```

- Web UI: `http://127.0.0.1:8000/`
- Health endpoint: `http://127.0.0.1:8000/api/v1/health`
- API docs (OpenAPI): `http://127.0.0.1:8000/docs`

### Run Automated Tests & Checks

```powershell
# Full Python test suite (133 tests)
.\.venv\Scripts\python.exe -m pytest -q

# JavaScript syntax check
node --check src/asdinsight/web/static/app.js

# Dependency consistency check
.\.venv\Scripts\python.exe -m pip check
```

---

## Environment Variables & Security Considerations

All settings in `configs/default.yaml` can be overridden via `ASDINSIGHT_<SECTION>__<KEY>` environment variables (see [.env.example](.env.example)):

- **Persistent SQLite state:** `data/state/asdinsight_state.sqlite3` (outside `tmp/`, git-ignored). `purge_expired_temp_files()` explicitly protects `asdinsight_state.sqlite3`, sidecars, and any `.sqlite3`/`.sqlite`/`.db` files in `temp_dir`.
- **Lazy ASGI import:** Importing `asdinsight.web.app` does **not** initialize SQLite until traffic or `create_app()` runs.
- **Authentication & session hardening:**
  - Salted `scrypt` password hashing, SHA-256 hashed session tokens, `HttpOnly; SameSite=Lax` session cookie.
  - Set `ASDINSIGHT_APP__SESSION_COOKIE_SECURE=true` behind HTTPS.
  - Double-submit CSRF (`asdinsight_csrf` cookie + `X-CSRF-Token` header) on cookie-authenticated `POST`/`PUT`/`PATCH`/`DELETE` routes.
  - Per-IP sliding-window rate limiting on `/api/v1/auth/{register,login,demo}` (`429` + `Retry-After`).
  - Automatic cleanup of expired sessions and stale demo accounts (`demo_user_ttl_hours`); registered accounts (`is_demo = 0`) are never removed.
  - Auth-before-validation middleware returns `401` before Pydantic `422` on anonymous/expired `POST` requests to analysis, PDF, and research-prediction endpoints.
- **Report safety & provenance:** Dynamic ReportLab `Paragraph` text is XML-escaped; HTML reports use `html.escape()`. Saved report downloads enforce ownership and return `X-Report-Provenance: server_verified`. `POST /api/v1/reports/pdf` forces `X-Report-Provenance: client_supplied_unverified`.
- **Zero-retention uploads:** Container magic-byte validation, filename sanitization, 150 MB cap, isolated per-request temp dirs wiped in `finally:` blocks.

---

## Video Processing & Feature Engineering Pipeline

1. **Upload & Validation:** Extension allow-list (`.mp4`, `.mov`, `.avi`, `.webm`), file size limit (`150 MB`), container signature checks, filename sanitization.
2. **Streaming Decoding & O(1) QA:** Single-`VideoCapture` streaming (`15 FPS` target, `max_sampled_frames=2700`), incremental brightness/blur accumulation without buffering full video in RAM.
3. **MediaPipe Landmarks:** FaceMesh+Iris, Pose, and Hands with gap interpolation, smoothing, and cross-dataset `shoulder_width` normalization (handles missing hips explicitly without inventing coordinates). **Real-person validation is pending.**
4. **Behavioural Indicators (`schema_version: 1.0.0`):**
   - `gaze_head`, `motor_repetitive`, `posture_gesture`, conditional `response_to_name` (separates `lateral_head_shift_*` from rotational head yaw; never infers RTN without explicit audio cues), and exploratory `facial_affect` (excluded from ML scoring).
   - Quality gate separates core features from optional/periodicity/conditional features.

---

## Key API Endpoints

| Method & Path | Auth | Description |
|---|---|---|
| `GET /api/v1/health` | Public | Health, `model_loaded` (`false`), `model_version` (`null`), disclaimer |
| `POST /api/v1/auth/register` | Public (rate-limited) | Create local scrypt account, set session + CSRF cookies |
| `POST /api/v1/auth/login` | Public (rate-limited) | Sign in, set session + CSRF cookies |
| `POST /api/v1/auth/demo` | Public (rate-limited) | Create isolated temporary demo session |
| `POST /api/v1/auth/logout` | Cookie + CSRF | Revoke session and clear cookies |
| `GET /api/v1/auth/me` | Required | Current authenticated user profile |
| `PATCH /api/v1/auth/profile` | Required + CSRF | Update display name / preferred export |
| `GET /api/v1/dashboard` | Required | User-scoped summary, diagnostic model state, dataset count |
| `GET /api/v1/datasets` | Required | Live recursive local dataset availability & limitations |
| `GET /api/v1/research/activity/status` | Required | Approved MMASD research artifact status, metrics & schema (no server paths) |
| `GET /api/v1/research/activity/analyses` | Required | Owner-scoped analyses checked for MMASD 27-feature eligibility |
| `POST /api/v1/research/activity/predict` | Required + CSRF | Experimental 11-class motor activity prediction (never diagnostic) |
| `GET /api/v1/research/activity/evaluation` | Required | Verified offline 3-baseline CV/OOF evaluation & 11×11 confusion matrices |
| `POST /api/v1/analyze/video/quality-check` | Required + CSRF* | Streaming container + QA check (deletes temp file) |
| `POST /api/v1/analyze/video` | Required + CSRF* | Ephemeral video → QA → MediaPipe → features → optional ML |
| `POST /api/v1/analyze/skeleton` | Required + CSRF* | In-memory skeleton JSON analysis |
| `GET /api/v1/reports` | Required | User-scoped report history |
| `GET /api/v1/reports/{id}` | Owner required | Full saved analysis JSON |
| `DELETE /api/v1/reports/{id}` | Owner + CSRF | Delete one saved report |
| `DELETE /api/v1/reports` | Required + CSRF | Clear authenticated user's report history |
| `GET /api/v1/reports/{id}/{pdf,html,json}` | Owner required | Download server-verified report (`X-Report-Provenance: server_verified`) |
| `POST /api/v1/reports/pdf` | Required + CSRF* | Render client-supplied payload labeled `client_supplied_unverified` |

*\*Public anonymous access requires explicit `ASDINSIGHT_APP__ALLOW_PUBLIC_DEMO_ANALYSIS=true`.*

---

## Local Datasets & Limitations

Zero local datasets contain verified binary ASD-versus-TD labels or local raw RGB video files:

| Dataset | Local Status | Recursive Files | Parsed Scope | ASD vs. TD Labels? |
|---|---|---:|---|---|
| `MMASD` | `missing_annotations` | `565,756` | `romp_2d`: 1,693 clips / 11 classes / 32 subjects; `2d_openpose`: 1,374 non-empty clips / 10 classes (`frog_pose_fg` empty) | No (activity labels only) |
| `DREAM` | `missing_annotations` | `3,126` | 3,121 sessions / 61 users; ADOS-G pre-test Module 1 (`n=55`) + Module 2 (`n=6`); omits hips | No (therapy cohort only) |
| `ChildPlay_Gaze` | `metadata_only` | `414` | 401 clip CSVs, 0 videos, YouTube `video_id` proxies | No (gaze labels only) |
| `SSBD` | `metadata_only` | `80` | 133 XML behavior intervals across 75 video-ID proxies, 0 videos | No (behavior labels only) |
| `MMDB_RTN` | `empty_directory` | `0` | Empty folder; requires external authorization | No |

---

## MMASD Activity-Recognition Experiment & Reproducibility

**Task:** `mmasd_activity` (11-class motor activity recognition — **NOT** ASD diagnosis)
**Artifact:**`artifacts/models/research_mmasd_activity_romp2d_110/`
**SHA-256 (`research_model.joblib`):** `855c67cf5dc2457fd3d8cacecbfa8dd068798a9caa47458f933b2143f782f4b5`
**Config:**`MMASD` `romp_2d`, `110` balanced clips (`10`/class), `31` participants, `27` usable behavioral features (`facial_affect__*` excluded), `random_seed=42`, `StratifiedGroupKFold(n_splits=5, group=subject_id)`

| Baseline Model | Training Macro-F1 (seen) | CV Macro-F1 (5-fold) | OOF Macro-F1 (unseen) | OOF Balanced Acc | Train-to-OOF Gap |
|---|---:|---:|---:|---:|---:|
| **`random_forest` (selected)** | **`0.9956`** | **`0.4725 ± 0.0567`** | **`0.5122`** | **`0.5182`** | **`0.4834`** |
| `svm_rbf` | `0.7630` | `0.3638 ± 0.0596` | `0.4179` | `0.4091` | `0.3451` |
| `logistic_regression` | `0.7786` | `0.3682 ± 0.1387` | `0.4027` | `0.4000` | `0.3759` |

- **Overfitting limitation:** The `0.4834` gap between `random_forest` training Macro-F1 (`0.9956`) and unseen out-of-fold Macro-F1 (`0.5122`) indicates substantial overfitting on this small `110`-clip / `31`-participant sample. High training scores are **not** evidence of generalization.
- **Genuine saved confusion matrix:** Aggregated 11×11 out-of-fold confusion matrices are saved for all 3 baselines; per-class precision, recall, F1, and support are derived mathematically from them (verified `diff ≤ 1.11e-16` vs. saved macro averages).
- **Unavailable evaluation data (not fabricated):** Per-clip/per-participant prediction rows, out-of-fold predicted probabilities (no multi-class ROC-AUC, PR-AUC, log-loss, or calibration curves), per-fold confusion matrices, and external validation results.
- **Reproducibility notes:**
  - `python -m asdinsight.train --config configs/training.yaml --task mmasd_activity --modality romp_2d --max-clips 110 --output-dir artifacts/models/research_mmasd_activity_romp2d_110`
  - Exact selected clip IDs were not persisted in `evaluation_results.json`; exact re-training depends on identical local `data/raw/mmasd` ordering and pinned package versions.
  - `train.py` uses dedicated multiclass baseline hyperparameters (`RandomForestClassifier(n_estimators=200, max_depth=12)`, `SVC(C=2.0)`) rather than the binary-screening defaults in `configs/training.yaml`.
  - Diagnostic training (`--task asd_vs_td_screening`) is intentionally refused on local data.

---

## Known Limitations & Future Research Directions

- **Not clinically validated or production-ready:** No ASD-vs-TD control cohort exists locally; outputs must never guide clinical decisions.
- **Real-person MediaPipe testing pending:** Automated tests use synthetic/blank frames and mocked backends.
- **Manual browser visual check pending:** Automated Chrome DevTools walkthrough was unavailable in the development environment; desktop/mobile rendering should be verified interactively.
- **Single-process in-memory rate limiter:** Multi-worker deployments require a shared store (e.g., Redis) and HTTPS reverse proxy.
- **No CI workflow (`.github/workflows/`) yet:** Add automated pytest + `node --check` CI before public release.
- **Handcrafted sequence proxies:** `HandcraftedTemporalSummaryClassifier` and `HandcraftedGraphSummaryClassifier` are NumPy/scikit-learn proxies, not trainable neural CNN+GRU or ST-GCN models.
- **Future research:** Larger multi-site MMASD training with persisted clip-ID manifests and saved OOF probabilities, DREAM ADOS-G module harmonization, authorized adult-volunteer MediaPipe benchmarking, and genuine neural sequence modeling only after appropriate data governance.
