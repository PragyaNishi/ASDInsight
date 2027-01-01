# ASDInsight — Render Cloud Deployment Guide (`deploy/portfolio-demo`)

> **Scope:** Public, non-diagnostic **interactive portfolio demonstration** of ASDInsight on Render.  
> **Branch:** `deploy/portfolio-demo` *(keeps completed `main` untouched).*  
> **Strict exclusions:** No raw datasets (`MMASD`, `DREAM`, `ChildPlay`, `SSBD`), no personal video uploads, no personal account registration, and **no unverified `.joblib` model binaries** are included in the cloud image.

---

## 1. Architecture Summary

- **Single HTTPS origin:** FastAPI serves both the SPA frontend (`/` + `/static/*`) and the REST API (`/api/v1/*`) via Uvicorn.
- **Opt-in Portfolio Mode (`ASDINSIGHT_APP__PORTFOLIO_MODE=true`):**
  - Clean **"Get Started"** guest button creating isolated, temporary guest sessions (`is_demo=1`) in a disposable `/tmp/asdinsight_portfolio/portfolio_state.sqlite3` database.
  - Personal account registration and login blocked (`HTTP 403`).
  - Personal video uploads, video QA uploads, raw skeleton uploads, client-supplied PDF payloads, and restricted offline sample/prediction routes blocked server-side (`HTTP 403`).
  - Visitors can explore the Project Overview Dashboard, run the **built-in non-person 24-frame synthetic verification sequence** (`POST /api/v1/portfolio/analyze-synthetic`), download real escaped **PDF / HTML / JSON reports**, browse aggregate **Model Evaluation & Calibration summaries**, and inspect the **Dataset Explorer**.
- **Domain & integrity guards preserved:** `GET /api/v1/health` continues reporting `model_loaded: false`, `model_version: null`, `ephemeral_only: true`.

---

## 2. Exact Render Setup Instructions

1. Push `deploy/portfolio-demo` to GitHub (after reviewing and approving Task D1 changes).
2. Sign in to [Render](https://render.com) → **New +** → **Blueprint** (recommended) or **Web Service**.
3. Select repository `PragyaNishi/ASDInsight` and branch **`deploy/portfolio-demo`**.
4. Render automatically detects [`render.yaml`](./render.yaml) and [`Dockerfile`](./Dockerfile):
   - **Runtime:** Docker (`./Dockerfile`)
   - **Plan:** `free` *(see Section 5 for honest memory/cold-start findings)*
   - **Health Check Path:** `/api/v1/health`
   - **Auto-Deploy:** `true` (tracks `deploy/portfolio-demo` only)
5. Deploy and verify:
   - `https://<your-service>.onrender.com/api/v1/health` returns `200` with `model_loaded: false`.
   - `https://<your-service>.onrender.com/` displays **"Explore ASDInsight"** and **"Get Started"**.
   - Click **Get Started** → **Video Analysis** → **Run Built-In Synthetic Demo** → export **PDF / HTML / JSON**.

---

## 3. Environment Variables (`render.yaml`)

| Variable | Value | Purpose |
| :--- | :--- | :--- |
| `ASDINSIGHT_APP__ENVIRONMENT` | `prod` | Production runtime tag |
| `ASDINSIGHT_APP__LOG_LEVEL` | `INFO` | Concise structured logging |
| `ASDINSIGHT_APP__PORTFOLIO_MODE` | `true` | Enables safe public guest showcase & blocks personal uploads/unverified models |
| `ASDINSIGHT_APP__SESSION_COOKIE_SECURE` | `true` | HTTPS-only cookies + enables `Strict-Transport-Security` |
| `ASDINSIGHT_APP__CSRF_ENABLED` | `true` | Double-submit `X-CSRF-Token` validation |
| `ASDINSIGHT_APP__ALLOW_PUBLIC_DEMO_ANALYSIS` | `false` | Forces guest session cookie before running synthetic demo |
| `ASDINSIGHT_APP__ALLOWED_HOSTS` | `asdinsight-portfolio.onrender.com,localhost,127.0.0.1` | Exact Starlette `TrustedHostMiddleware` allowlist *(do NOT use Django-style leading-dot `.onrender.com`; Starlette rejects it with `400 Invalid host header`)* |
| `ASDINSIGHT_APP__DEMO_USER_TTL_HOURS` | `2` | Aggressive cleanup of stale guest accounts |
| `ASDINSIGHT_APP__SESSION_CLEANUP_INTERVAL_SEC` | `120` | Periodic cleanup cadence |
| `ASDINSIGHT_APP__AUTH_RATE_LIMIT_MAX_ATTEMPTS` | `20` | Per-IP rate limit on guest session creation |
| `ASDINSIGHT_APP__AUTH_RATE_LIMIT_WINDOW_SEC` | `60` | Rate-limit sliding window |
| `ASDINSIGHT_APP__MAX_REQUEST_BODY_KB` | `512` | Fast `HTTP 413` rejection of oversized bodies |
| `ASDINSIGHT_APP__TEMP_DIR` | `/tmp/asdinsight_portfolio/tmp` | Isolated ephemeral temp dir |
| `ASDINSIGHT_APP__REPORTS_DIR` | `/tmp/asdinsight_portfolio/reports` | Isolated ephemeral reports dir |
| `ASDINSIGHT_APP__DATABASE_PATH` | `/tmp/asdinsight_portfolio/portfolio_state.sqlite3` | Separate temporary demo SQLite DB |
| `WEB_CONCURRENCY` | `1` | Single Uvicorn worker for bounded RAM |
| `PYTHONUNBUFFERED` | `1` | Immediate log flushing |

*(Optional)* Set `FORWARDED_ALLOW_IPS` to your reverse proxy CIDR if self-hosting outside Render.

---

## 4. Docker Build & Startup Commands

```bash
# Build lean Python 3.11 portfolio image (excludes datasets, artifacts, tests, .env)
docker build -t asdinsight-portfolio .

# Run locally simulating Render environment (PORT=8000, HTTP cookie override for localhost)
docker run --rm -p 8000:8000 \
  -e PORT=8000 \
  -e ASDINSIGHT_APP__SESSION_COOKIE_SECURE=false \
  -e ASDINSIGHT_APP__ALLOWED_HOSTS=localhost,127.0.0.1 \
  asdinsight-portfolio
```

- **Runtime:** `python:3.11-slim` with `pillow==13.0.0` (eliminates `42/43` vulnerabilities reported in `pillow==12.3.0`; local research workflow remains on Python `3.10`).
- **Residual dependency advisory (documented, not suppressed):** `CVE-2026-137940` / `GHSA-rr9w-vmjp-9cg9` (`medium`, `Pillow ImageMath integer division and modulo can trigger a hardware exception`, `first_patched_version: null` as of `2026-10-16`). `ImageMath` is never imported or called in `src/asdinsight/`, `matplotlib`, or `reportlab`, and all untrusted image, TIFF, video, and raw skeleton uploads are blocked server-side (`HTTP 403`) in public portfolio mode. Temporary risk-acceptance record remains pending explicit owner approval before publication.
- **Why Pillow remains installed:** `matplotlib==3.10.8` (`pillow>=8`) and `reportlab==4.5.1` (`pillow>=9.0.0`) both require Pillow for server-side PDF chart export.
- **Non-root user:** `asdinsight` (UID `10001`).
- **Bind command:** `python -m uvicorn asdinsight.web.app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers --forwarded-allow-ips=${FORWARDED_ALLOW_IPS:-*} --no-access-log`.
- **Health check:** `GET /api/v1/health` (container `HEALTHCHECK` + Render `healthCheckPath`).

---

## 5. Resource Requirements & Render Free Plan Assessment

Measured on the local Windows environment (Python `3.10.7`) before and after decoupling heavy CV/ML imports:

| Stack | Cold Import + `create_app()` | Idle OS RSS | Fit for Render Free (`512 MB RAM`, `0.1 CPU`) |
| :--- | :---: | :---: | :--- |
| **Full local stack** (`mediapipe` + `opencv-contrib-python` + `shap` + `numba`/`llvmlite` + `jax`/`jaxlib`) | `3.63s` *(cold first import up to `18.2s`)* | **`236.3 MB`** *(idle, before any request)* | **HIGH RISK / NOT RECOMMENDED** — likely OOM under video decoding or concurrent requests |
| **Lean Portfolio stack** (`requirements-portfolio.txt`, lazy imports — zero `cv2`/`mediapipe`/`shap`/`numba`/`jax` loaded) | **`1.79s` import + `77 ms` app init** | **`134.2 MB` idle · `181.5 MB` RSS / `196.0 MB` peak** *(after synthetic analysis + ReportLab/Matplotlib PDF)* | **FEASIBLE** — leaves substantial headroom below `512 MB` for 1 worker |

**Measured demo request latencies (local Portfolio Mode):**
- `GET /api/v1/health`: `3.1 ms`
- `POST /api/v1/auth/demo` (guest session + `scrypt`): `49.9 ms`
- `POST /api/v1/portfolio/analyze-synthetic`: `10.3 ms`
- `GET /api/v1/reports/{id}/pdf` (`7,290 B` real PDF): `16.7 ms`
- Evaluation/Dataset dashboard (3 calls combined): `7.3 ms`

**Honest limitations of Render Free:**
- **Spin-down cold starts:** Services sleep after ~15 minutes of inactivity; first request after idle takes ~30–60s.
- **Ephemeral `/tmp` storage:** Guest sessions and synthetic reports reset on container restart/redeploy (intentional for privacy!).
- **Recommended upgrade if high traffic or live video uploads are ever enabled:** Render **Starter / Standard** (`≥1–2 GB RAM`, always-on) with explicit user consent governance and approved target-domain models.

---

## 6. Model Artifact Availability & Redistribution Permissions

| Artifact / Source | Packaged in Cloud Image? | Reason |
| :--- | :---: | :--- |
| `MMASD` / `DREAM` / `ChildPlay` / `SSBD` raw files | **No** | Restricted/upstream-governed datasets |
| `research_model.joblib` (legacy `v1`, `110` clips) | **No** | Upstream MMASD software license (Apache-2.0) lacks explicit human-subject data/model redistribution DUA |
| `Task 4 / 17 / 18 / 19` `.joblib` & `.npz` artifacts | **No** | Git-ignored research artifacts derived from MMASD |
| `portfolio_data.py` aggregate metrics | **Yes** | Publicly published, anonymized aggregate numbers only (`precomputed_summary`, zero participant IDs) |

To experience **genuine local offline ROMP2D inference**, clone the repo locally and supply authorized research artifacts as described in `README.md`.

---

## 7. Public Demo Limitations

- **Non-diagnostic only:** Not an autism screening or diagnostic system.
- **No personal video uploads:** Disabled (`HTTP 403`) on public cloud demo to prevent unauthorized collection of personal/minor video data.
- **No live ROMP2D model inference online:** Disabled (`HTTP 403`) until redistribution rights are verified.
- **Precomputed summaries omit raw confusion matrices & participant distributions:** Clearly marked in API responses and UI.
- **Synthetic demo sequence:** Uses a deterministic, mathematical 24-frame upper-body sine wave (zero human footage).

---

## 8. Troubleshooting & Rollback

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| `400 Invalid host header` | Custom domain missing from `ALLOWED_HOSTS` | Add domain to `ASDINSIGHT_APP__ALLOWED_HOSTS` in Render Environment |
| Cookies not sticking on local Docker HTTP | `SESSION_COOKIE_SECURE=true` over `http://` | Pass `-e ASDINSIGHT_APP__SESSION_COOKIE_SECURE=false` for local HTTP tests only |
| `403` on synthetic demo POST | Missing `X-CSRF-Token` header or stale cookie | Refresh page so session & CSRF cookies reset |
| `502` / OOM restart on Render | Extra workers or high Matplotlib concurrency | Confirm `WEB_CONCURRENCY=1` and `--workers 1`; verify `requirements-portfolio.txt` was used |

**Rollback:**
- In Render Dashboard → **Events** → select previous successful deploy → **Rollback to this deploy**.
- Because `main` is completely untouched by `deploy/portfolio-demo`, disabling or deleting the Render service leaves the completed repository baseline unaffected.
