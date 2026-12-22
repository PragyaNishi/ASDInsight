# ASDInsight

**AI-Based Early Behavioural Indicator Analysis from Video (Non-Diagnostic Research & Screening-Support Prototype)**  
Version: `0.4.0` | Python: `>=3.10,<3.11` (verified on Python `3.10.7`)

> **Important Non-Diagnostic Disclaimer:** ASDInsight is a research and early behavioural-indicator analysis prototype. It does **not** provide a medical or clinical diagnosis of Autism Spectrum Disorder (ASD). No local dataset currently contains verified binary ASD-versus-typically-developing (TD) labels, and no ASD-vs-TD diagnostic classifier is loaded in the web application (`model_loaded: false`).

---

## Current Project Status

| Area | Status | Notes |
|---|---|---|
| FastAPI backend & 8-page web UI | Implemented | Ephemeral video upload, scrypt auth, CSRF protection, rate limiting, SQLite report history, PDF/HTML/JSON exports |
| Video streaming & QA (`video/`) | Implemented (synthetic-verified) | Single-`VideoCapture` streaming, O(1) brightness/blur accumulation, container magic-byte validation |
| MediaPipe landmark extraction (`landmarks/`) | Implemented (**real-person pending**) | FaceMesh+Iris, Pose, Hands; cross-dataset `shoulder_width` normalization; see [mediapipe_validation_protocol.md](docs/mediapipe_validation_protocol.md) |
| Behavioural indicators (`features/`) | Implemented (unit-tested) | Core vs. optional/periodicity/conditional missingness gating; honest `lateral_head_shift_*` vs. yaw separation; corrected y-down wrist elevation |
| Participant-grouped ML & SHAP (`models/`) | Implemented | Leak-free `ParticipantGroupedCalibratedClassifier`, `average_precision`, regression metrics, SHA-256 artifact governance, calibrated SHAP, handcrafted temporal-summary proxies |
| Experiment A: `mmasd_activity` | **Evaluated (real local data)** | 11-class **motor activity recognition only** (NOT ASD diagnosis) on local `MMASD` `romp_2d` (110 balanced clips, 31 participants, `StratifiedGroupKFold` 5-fold) |
| Experiment B: `dream_ados_exploratory` | **Feasibility audited (deferred)** | 61 users / 3,121 sessions, ADOS-G mixed Module 1 (`n=55`) & Module 2 (`n=6`); training deferred pending module harmonization |
| Experiment C: `ChildPlay_Gaze`, `SSBD` | **Documented (metadata only)** | See [benchmark_tasks.md](docs/benchmark_tasks.md); no local RGB video files |
| `MMDB_RTN` | **Not present locally** | Empty directory (`0` files); requires external authorization |
| ASD-vs-TD screening classifier | **Not trained / intentionally disabled** | Local datasets lack verified ASD vs. TD control labels |

---

## Repository Architecture

```text
ASDInsight/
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
│   ├── models/                               # Baselines, grouped calibration, augmentation, metrics, handcrafted temporal proxies, SHAP
│   ├── reporting/                            # Escaped ReportLab PDF & standalone HTML report generators
│   └── web/                                  # FastAPI app, lazy ASGI entry, scrypt/SQLite store, rate limiter, CSRF, static UI
├── tests/                                    # Automated unit, integration, security, and regression tests
├── .env.example                              # Safe example environment overrides
└── pyproject.toml                            # Python 3.10 dependencies and pytest settings
```

---

## Setup & Running (Windows, Python 3.10.7)

> **Note:** Use the `.venv` Python 3.10 interpreter explicitly if system `PATH` points to another Python version.

```powershell
# 1. Create and activate the virtual environment
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version  # Expected: Python 3.10.7

# 2. Install dependencies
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

### Run Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

---

## Configuration & Security Notes

All runtime settings in `configs/default.yaml` can be overridden with `ASDINSIGHT_<SECTION>__<KEY>` environment variables (see [.env.example](.env.example)):

- **Persistent SQLite State:** Default `data/state/asdinsight_state.sqlite3` (outside `tmp/` and git-ignored under `/data/`). Ephemeral video uploads live in per-request folders under `tmp/` and are deleted in `finally:` blocks.
- **Lazy Import:** Importing `asdinsight.web.app` does **not** initialize SQLite until ASGI traffic or `create_app()` runs.
- **Authentication & Privacy:**
  - Salted `scrypt` password hashing, SHA-256 hashed session tokens, `HttpOnly; SameSite=Lax` session cookie.
  - Set `ASDINSIGHT_APP__SESSION_COOKIE_SECURE=true` in HTTPS deployments.
  - Double-submit CSRF protection (`asdinsight_csrf` cookie + `X-CSRF-Token` header) on cookie-authenticated `POST`/`PUT`/`PATCH`/`DELETE` routes.
  - Per-IP sliding-window rate limiting on `/api/v1/auth/login`, `/api/v1/auth/register`, and `/api/v1/auth/demo`.
  - Automatic cleanup of expired sessions and stale demo accounts (`demo_user_ttl_hours`) on startup and periodic maintenance intervals; registered accounts are never purged.
  - Analysis and report endpoints fail closed (`401`) unless authenticated or `allow_public_demo_analysis=true`.
- **Report Safety & Provenance:**
  - All dynamic ReportLab `Paragraph` text is XML-escaped; HTML reports use `html.escape()`.
  - `GET /api/v1/reports/{analysis_id}/{pdf,html,json}` enforces user ownership and sets `X-Report-Provenance: server_verified`.
  - `POST /api/v1/reports/pdf` always marks output `client_supplied_unverified` with a prominent warning banner so client JSON cannot impersonate a server-verified analysis.

---

## Key API Endpoints

| Method & Path | Auth | Description |
|---|---|---|
| `GET /api/v1/health` | Public | Health, `model_loaded`, `model_version`, disclaimer |
| `POST /api/v1/auth/register` | Public (rate-limited) | Create local scrypt account, set session + CSRF cookies |
| `POST /api/v1/auth/login` | Public (rate-limited) | Sign in, set session + CSRF cookies |
| `POST /api/v1/auth/demo` | Public (rate-limited) | Create isolated temporary demo session |
| `POST /api/v1/auth/logout` | Cookie + CSRF | Revoke session and clear cookies |
| `GET /api/v1/auth/me` | Required | Current authenticated user profile |
| `PATCH /api/v1/auth/profile` | Required + CSRF | Update display name / preferred export |
| `GET /api/v1/dashboard` | Required | User-scoped stats, model state, dataset count |
| `GET /api/v1/datasets` | Required | Live recursive local dataset availability & limitations |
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

## Local Datasets & Offline Research Training

Zero local datasets contain verified binary ASD-versus-typically-developing labels or local raw RGB video files:

| Dataset | Local Status | Recursive Files | Parsed Scope | ASD vs. TD Labels? |
|---|---|---:|---|---|
| `MMASD` | `missing_annotations` | `565,756` | `romp_2d`: 1,693 clips / 11 classes / 32 subjects; `2d_openpose`: 1,374 non-empty clips / 10 classes (`frog_pose_fg` empty) | No (activity labels only) |
| `DREAM` | `missing_annotations` | `3,126` | 3,121 sessions / 61 users; ADOS-G pre-test Module 1 (`n=55`) + Module 2 (`n=6`); omits hips | No (therapy cohort only) |
| `ChildPlay_Gaze` | `metadata_only` | `414` | 401 clip CSVs, 0 videos, YouTube `video_id` proxies | No (gaze labels only) |
| `SSBD` | `metadata_only` | `80` | 133 XML behavior intervals across 75 video-ID proxies, 0 videos | No (behavior labels only) |
| `MMDB_RTN` | `empty_directory` | `0` | Empty folder; requires external authorization | No |

### Offline Research CLI (`python -m asdinsight.train`)

```powershell
# Experiment A: MMASD 11-class motor activity recognition (NOT ASD diagnosis)
.\.venv\Scripts\python.exe -m asdinsight.train --config configs/training.yaml --task mmasd_activity --modality romp_2d --max-clips 110 --output-dir artifacts/models/research_mmasd_activity_romp2d_110

# Experiment B: DREAM ADOS-G feasibility audit (defers training honestly)
.\.venv\Scripts\python.exe -m asdinsight.train --config configs/training.yaml --task dream_ados_exploratory --output-dir artifacts/experiments/dream_feasibility

# Diagnostic ASD-vs-TD training is intentionally refused on local data:
.\.venv\Scripts\python.exe -m asdinsight.train --task asd_vs_td_screening
```

Completed Phase 3 real local MMASD run (`romp_2d`, 110 balanced clips, 31 participants, 5-fold `StratifiedGroupKFold` — ordinary CV, NOT external validation, NOT ASD screening):
- `logistic_regression`: OOF Macro F1 `0.4027`, OOF Balanced Acc `0.4000`
- `random_forest` (selected): Train Macro F1 `0.9956`, CV Macro F1 `0.4725 ± 0.0567`, OOF Macro F1 `0.5122`, OOF Balanced Acc `0.5182`
- `svm_rbf`: OOF Macro F1 `0.4179`, OOF Balanced Acc `0.4091`

---

## Known Limitations

- **No clinical or screening validity:** No ASD-vs-TD model exists locally; do not use outputs for medical decisions.
- **Real-person MediaPipe testing pending:** Automated tests use synthetic/blank inputs and mocked backends.
- **Handcrafted sequence proxies:** `HandcraftedTemporalSummaryClassifier` and `HandcraftedGraphSummaryClassifier` are NumPy/scikit-learn proxies, not trainable PyTorch CNN+GRU or ST-GCN networks.
- **Single-process rate limiter:** In-memory sliding-window limiter is suitable for local/single-worker deployments; multi-worker production needs a shared store (e.g., Redis) and HTTPS reverse proxy.
- **Legacy DB migration:** If upgrading from the pre-Phase-1 path `tmp/asdinsight_state.sqlite3`, stop the server, back up both files, and copy the legacy DB to `data/state/asdinsight_state.sqlite3` manually.
