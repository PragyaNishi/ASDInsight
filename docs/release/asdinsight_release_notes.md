# ASDInsight Release Notes — `v0.5.0-demo` (Baseline Freeze)

**Proposed Git Tag:** `v0.5.0-demo` *(no conflict with existing tags `v0.2-phase2`, `v0.3-phase3`, `v0.4-phase4`)*  
**Package Version (`pyproject.toml`):** `0.4.0` *(unchanged during Task 13 freeze)*  
**Date:** `2026-12-31`  
**Classification:** **`DEMO-READY ACADEMIC / PORTFOLIO RESEARCH PROTOTYPE`**  
**Diagnostic Endpoint Contract:** `GET /api/v1/health` → `model_loaded: false`, `model_version: null`, `ephemeral_only: true`

> This release freezes the verified ASDInsight application and documentation as a protected baseline before any further experimental machine learning work. It is **not** clinically validated, **not** production-ready, and **not** an autism diagnostic or screening system.

---

## 1. Release Overview

Following `v0.4-phase4`, this baseline adds:
- Polished upload-to-results and `Previous Reports` UX (`Tasks 1–2`), including per-check QA tables, real XHR upload progress, recovery actions, and reliable PDF/HTML/JSON downloads.
- Offline **Task 3/4** temporal skeleton dataset and 6-model benchmark (`MMASD ROMP2D`, `1,693` clips, `32` participants) plus the interactive, anonymized **Task 8** `Model Benchmark (Task 4)` dashboard.
- Hardened, synthetic-test-verified **Tasks 5A–5E** `MediaPipe Pose 33` extraction pipeline and **Tasks 6–7** supervisor review package & decision register (`D-01–D-10`, all `PENDING`).
- **Accessibility, live Chrome 159 QA (`Task 12A`), and genuine screenshots** — including fixing `.global-disclaimer` flex-column wrapping across desktop and `390px` mobile.
- **Server-side fail-closed ROMP 2D / MediaPipe domain compatibility enforcement** preventing live `video_upload` analyses from receiving predictions from the `MMASD ROMP2D` `v1` model even if API requests bypass the UI.
- Complete **Task 11** academic presentation package (updated with genuine Task 12A screenshots) and **Task 13** release documentation.

---

## 2. Implemented Features

- **Web Application & Auth:** FastAPI backend, vanilla SPA frontend, `scrypt` auth, HTTP-only cookies, CSRF double-submit header, sliding-window rate limiting (`10/60s`), local demo session, owner-scoped history, zero-retention temporary media deletion.
- **Video QA & Behavioural Indicators:** Magic-byte validation, single-pass OpenCV streaming (`15 FPS`, `O(1)` blur/brightness), per-check `PASS`/`WARN`/`FAIL` breakdown table, MediaPipe landmark extraction, interpretable upper-body indicators, XML/HTML-escaped PDF/HTML/JSON reports.
- **Research Integration & Safeguards:**
  - `GET /api/v1/research/activity/{status, evaluation, analyses}` and `POST /api/v1/research/activity/predict`.
  - Server-side `validate_research_activity_domain_compatibility()` blocks `video_upload` and missing/ambiguous provenance (`HTTP 422`); owner check executes first (`HTTP 403`).
  - Frontend clearly tags `video_upload` items `Incompatible Domain (MediaPipe ≠ ROMP 2D)` and labels probabilities `Uncalibrated Probability (Not Confidence)`.
  - `GET /api/v1/research/temporal-evaluation` serves Task 4 metrics with **zero raw participant IDs**.
- **Accessibility & Responsive Polish:** `aria-current="page"`, mobile drawer `aria-expanded` / `aria-controls`, `:focus-visible` keyboard rings (`2px solid #5B8991`), fixed `.global-disclaimer { display: block; }`.

---

## 3. Research Achievements (Offline `MMASD ROMP2D` Only)

- **Task 4 (`1,693` clips, `32` participants, `11` classes, `3-fold` `StratifiedGroupKFold`):**
  - `svm_rbf`: Macro-F1 `0.7821`, Bal. Acc `0.7753`, W-F1 `0.7991`, Acc `0.7974`, gap `0.2013`
  - `random_forest`: Macro-F1 `0.7773`, Bal. Acc `0.7636`, W-F1 `0.7976`, Acc `0.8009`, gap `0.2149`
  - `hist_gradient_boosting`: Macro-F1 `0.7567`, Bal. Acc `0.7432`, W-F1 `0.7832`, Acc `0.7850`, train `1.0000`, gap `0.2433`
  - `logistic_regression`: Macro-F1 `0.7442`, Bal. Acc `0.7619`, W-F1 `0.7509`, Acc `0.7437`, gap `0.1929`
  - `temporal_cnn`: Macro-F1 `0.7407`, Bal. Acc `0.7503`, W-F1 `0.7598`, Acc `0.7590`, gap `0.2251`
  - `gru_sequence`: Macro-F1 `0.7206`, Bal. Acc `0.7282`, W-F1 `0.7432`, Acc `0.7383`, gap `0.2620`
- **Preserved `v1` Baseline (`110` clips, `31` participants, `5-fold`):** `random_forest` OOF Macro-F1 `0.5122`, Bal. Acc `0.5182`, Training Macro-F1 `0.9956` (gap `0.4834`).

---

## 4. Verified Browser QA & Automated Regression Results

- **Live Chrome 159 QA (`Task 12A`, `2026-12-30`):** Executed over official CDP WebSocket against isolated `Chrome/159.0.8154.59` (`%TEMP%\asdinsight_chrome_qa_profile`, port `9222`, everyday profile untouched). All 10 QA areas verified (`0` console errors, `0` uncaught JS exceptions, `0` raw subject IDs leaked, `0` page-wide overflow across `1440`/`1280`/`768`/`720`/`390` px, `10` genuine screenshots saved in `docs/presentation/screenshots/`). Optional adult-volunteer upload: `NOT RUN` (no authorized video available).
- **Automated Suite (`Task 13` verification recorded in final report):** `pytest` (`185` tests locally), `node --check src/asdinsight/web/static/app.js`, `pip check`, `v1` SHA-256 (`855c67cf5dc2457fd3d8cacecbfa8dd068798a9caa47458f933b2143f782f4b5`), `45/45` Task 4 checksums, and `/api/v1/health` contract.

---

## 5. Supported vs. Unsupported Functionality

- **Supported:** Local auth & demo session, ephemeral video QA & indicator extraction, synthetic skeleton JSON analysis, escaped PDF/HTML/JSON reports, searchable `Previous Reports`, offline `v1` research demo/eval (excluding `video_upload`), read-only Task 4 dashboard.
- **Explicitly NOT Supported:** Autism diagnosis/screening/severity scoring, live MediaPipe activity recognition, calibrated probabilities, multi-person pose tracking, public hosting without security/privacy hardening, raw dataset redistribution.

---

## 6. Known Limitations & Environment Requirements

- **Environment:** Windows PowerShell 5.1 tested; Python `3.10.7` (`>=3.10,<3.11`), pinned deps in `pyproject.toml`, optional Node.js (`>=20` in CI) for `node --check`.
- **Fresh-clone caveat:** `artifacts/models/research_mmasd_temporal_task4_v1/` and `data/raw/` are **git-ignored**. On a fresh clone / GitHub Actions CI run without local Task 4 artifacts, `tests/test_temporal_evaluation.py` will fail.
- **Full limitations matrix:** See [asdinsight_remaining_limitations.md](./asdinsight_remaining_limitations.md).

---

## 7. Remaining Scientific Research Objectives

1. Resolve `Task 7` supervisor decisions (`D-01–D-10`) and obtain institutional ethics approval.
2. Collect authorized adult-volunteer RGB video (`N=12–16`, `18+`, `1280×720`, `30 fps` CFR, audio stripped).
3. Train and validate MediaPipe-native models with grouped probability calibration and hard-pair (`sing_and_clap_sac ↔ drumming_dr`) improvement.
4. Perform independent external validation before any broader generalization claims.
