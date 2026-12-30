# ASDInsight — Final Manual Demonstration Verification Checklist (Task 10)

> **Status:** `MANUAL VERIFICATION PENDING — NOT YET EXECUTED`  
> **Release Scope:** `DEMO-READY ACADEMIC / PORTFOLIO RESEARCH PROTOTYPE` (`v0.4.0`)  
> **Strict Boundary:** Not production-ready, not clinically validated, and not an autism diagnostic or screening tool.  
> **Health Contract:** `GET /api/v1/health` MUST return `model_loaded: false`, `model_version: null`, `ephemeral_only: true`.  
> **Related Guide:** [asdinsight_demo_readiness.md](./asdinsight_demo_readiness.md)

Every checkbox in Sections 4–8 below represents a **manual browser action** that has **not** been executed by automated agents. Do **not** mark any box `[x]` until you personally perform and observe it in a live browser.

---

## 1. Automated Pre-Flight & Environment Verification (Already Verified)

The following read-only checks were verified directly in this workspace before issuing this checklist:

| Check | Result | Verified Value / Evidence |
| --- | --- | --- |
| Python runtime | **VERIFIED** | `CPython 3.10.7` (`pyproject.toml` requires `>=3.10,<3.11`) |
| Server / ML packages | **VERIFIED** | `asdinsight 0.4.0`, `uvicorn 0.54.0`, `fastapi 0.162.5`, `mediapipe 0.10.21`, `cv2 4.11.0`, `sklearn 1.7.2`, `numpy 1.26.4` |
| Dependency consistency (`pip check`) | **VERIFIED** | `No broken requirements found.` |
| Node.js (optional JS syntax check) | **VERIFIED** | `v24.11.0` (`node --check src\asdinsight\web\static\app.js` exit `0`) |
| `.env` / `.env.example` | **VERIFIED** | `.env` not present (defaults load from `configs/default.yaml`); `.env.example` present with safe local overrides only |
| `GET /api/v1/health` (via `TestClient`) | **VERIFIED** | HTTP `200`, `status: "ok"`, `environment: "local"`, `model_loaded: false`, `model_version: null`, `ephemeral_only: true` |
| Protected `v1` artifact SHA-256 | **VERIFIED** | `855C67CF5DC2457FD3D8CACECBFA8DD068798A9CAA47458F933B2143F782F4B5` (`research_model.joblib`, unchanged) |
| Task 4 artifact checksums | **VERIFIED** | `45/45` intact under `artifacts/models/research_mmasd_temporal_task4_v1/` |
| Automated pytest suite (Task 9) | **VERIFIED** | `183/183` passed (`FULL_EXIT=0`) |
| Local raw video files | **VERIFIED** | `0` top-level videos across `data/raw/{mmasd,dream,childplay_gaze,ssbd,mmdb_rtn}` and `0` in `{docs,tests,artifacts,src}` |

> **Documentation Note (No Code Changed):** [README.md](../../README.md) still references `133` tests and states no CI workflow exists, whereas [asdinsight_demo_readiness.md](./asdinsight_demo_readiness.md) reflects the current `183/183` suite. Treat `183/183` as the current verified count.

---

## 2. Verified Startup Commands & Runtime Configuration

Run from the repository root (`c:\Users\nishi\ASDInsight`) in PowerShell 5.1:

```powershell
# Recommended stable command for live academic demonstration
.\.venv\Scripts\uvicorn.exe asdinsight.web.app:app --host 127.0.0.1 --port 8000
```

- **Alternative dev command** (from `asdinsight_demo_readiness.md`, enables auto-reload):  
  `.\.venv\Scripts\uvicorn asdinsight.web.app:app --reload`  
  *(Prefer omitting `--reload` during a presentation so file saves do not restart the server mid-demo.)*
- **Open UI:** `http://127.0.0.1:8000/`
- **Verify Health:** `http://127.0.0.1:8000/api/v1/health`
- **Verify OpenAPI (optional):** `http://127.0.0.1:8000/docs`
- **Key Local Defaults (`configs/default.yaml`):**
  - Upload allow-list: `.mp4`, `.mov`, `.avi`, `.webm` | Max size: `150 MB`
  - QA thresholds: `duration 10.0–180.0 s`, `width ≥ 320`, `height ≥ 240`, `fps ≥ 10.0`, `brightness 35–230`, `blur variance ≥ 40.0`, `subject coverage ≥ 0.60`, `face ≥ 0.45`, `pose ≥ 0.55`
  - Auth security: `csrf_enabled: true`, `auth_rate_limit_max_attempts: 10` per `60 s`, `session_cookie_secure: false` (local HTTP only), `allow_public_demo_analysis: false`, `demo_user_ttl_hours: 24`
  - Persistent SQLite DB: `data/state/asdinsight_state.sqlite3` | Temp dir: `tmp` (ephemeral raw videos deleted in `finally:` blocks)
- **Prerequisite:** Chromium-based browser (Chrome or Edge) or Firefox with DevTools Console (`F12`) open to check for JavaScript errors and unexpected failed network requests (`4xx`/`5xx` outside intentional negative tests).

---

## 3. Safe Demonstration Data & Test Media Guide (No Sensitive Data)

No real human video files exist in this repository. Use **only** the safe options below — **never** use children's footage, clinical/patient videos, unconsented recordings, or private dataset clips.

| Demo Need | Safe Source to Use | What It Demonstrates | Important Caveat |
| --- | --- | --- | --- |
| **Zero-camera end-to-end analysis (recommended)** | Built-in **Load Synthetic Verification Sequence** button (`Video Analysis` → *Advanced Research Mode: Analyze Pre-Extracted Skeleton Sequence JSON*) | Runs `synthetic-verification-seq` (24 canonical frames at 15 FPS, synthetic audio cue at `0.5 s`) through feature extraction, Results rendering, PDF/HTML/JSON report exports, and Previous Reports | Clearly labeled **synthetic**; verifies pipeline execution, not real-video pose accuracy |
| **Upload, QA, & failure-gating test without a person** | Locally generated non-person synthetic MP4 (see optional snippet below: `640×480`, `15 FPS`, `11 s` bright or dark frame) | Exercises browser drag-and-drop/file picker, XHR upload progress bar, metadata chips (`Frames / Codec`, `File Size`), per-check QA table (`PASS`/`WARN`/`FAIL`), and honest missing-person gating | Contains **no human**; MediaPipe will report low face/pose coverage — **do not** present it as human landmark validation |
| **Optional negative upload tests** | Any small renamed non-video file (e.g., `.png` copied as `fake.mp4`) or tiny corrupt `.mp4` | Verifies container magic-byte rejection (`400`) and inline error recovery (`Choose Another Video`) | Delete temporary test file after demo |
| **Research Demo (`v1`) JSON mode** | Built-in **Load Null Feature Template** button (`Research Demo` → *Paste Feature JSON*) | Displays all 27 expected MMASD features with `null` placeholders and zero fabricated values | Tests schema inspection/validation honestly; do not invent fake feature numbers to claim a prediction |
| **Optional real-person upload (only if approved)** | Your own short, consented adult-volunteer clip (well-lit, upper-body/full-body visible, `≥ 10 s`, `≥ 640×480`, neutral background, zero minors) | Exercises live OpenCV QA + MediaPipe detection + behavioral indicators on non-sensitive adult footage | Raw video is deleted immediately after processing; outputs remain **non-diagnostic** |

*(Optional one-liner to create a disposable **non-person** synthetic MP4 outside the repo, e.g. in `$env:TEMP`, if you want to rehearse file upload without a camera:)*
```powershell
.\.venv\Scripts\python.exe -c "import cv2, numpy as np, os, pathlib; p = pathlib.Path(os.environ['TEMP']) / 'asdinsight_demo_synthetic_11s.mp4'; w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*'mp4v'), 15.0, (640, 480)); [w.write(np.full((480, 640, 3), 120 + (i % 60), dtype=np.uint8)) for i in range(165)]; w.release(); print(p, p.stat().st_size)"
```

---

## 4. Core Functional Browser Checklist (Desktop — `≥ 1280px` Width)

Open DevTools (`F12` → **Console** & **Network**) before starting. Record `PASS` / `FAIL` and notes for each step.

### 4.1 Startup & Health Endpoint
- [ ] Navigate to `http://127.0.0.1:8000/api/v1/health` in a tab and confirm JSON shows `"status": "ok"`, `"model_loaded": false`, `"model_version": null`, `"ephemeral_only": true`.
- [ ] Navigate to `http://127.0.0.1:8000/` and confirm the Sign In gate (`#authPage`) renders cleanly with the **Important Non-Diagnostic Notice** visible and zero console errors.

### 4.2 Authentication (Registration, Invalid Login, Password Toggle, Demo Mode, Logout)
- [ ] Click the **eye toggle** (`#togglePasswordBtn`) on the Password input; verify `type` toggles between `password` and `text` and `aria-pressed` updates.
- [ ] **Invalid login error state:** Submit wrong credentials; confirm a clear inline error banner (`#authFeedback`) appears without crashing or reloading the page.
- [ ] Switch to **Create Account** tab (`#tabCreateAccount`); verify **Full Name** field appears. Register a disposable local test account (e.g., `demo.check@example.local`, password ≥ 8 chars) and confirm entry into the authenticated shell (`#appShell`).
- [ ] Click **Logout** (`#logoutBtn`); confirm return to `#authPage` and that previous dashboard/report views are hidden and cleared.
- [ ] Click **Continue in Local Demo Mode** (`#demoAuthBtn`); confirm entry into the dashboard with a demo indicator under the user pill (`#userAuthModeText`).

### 4.3 Dashboard & Sidebar Navigation
- [ ] On **Dashboard**, verify header status pills display **Ephemeral Storage Active** and diagnostic model unavailable status (never "ASD model loaded").
- [ ] Verify the **MMASD 11-Class Motor Activity Recognition** summary card displays `ASD Diagnostic Model: Unavailable` alongside the two navigation buttons:
  - **Open Research Demonstration →** navigates to **Research Demo**.
  - **Open Temporal Model Benchmark →** navigates to **Model Benchmark (Task 4)**.
- [ ] Click through every sidebar item and confirm each page loads cleanly with the active sidebar highlight matching the header title:
  - [ ] `Dashboard`
  - [ ] `Video Analysis`
  - [ ] `How It Works`
  - [ ] `Research & Datasets` (confirm `MMASD`, `DREAM`, `ChildPlay_Gaze`, `SSBD`, and empty `MMDB_RTN` display honest local statuses with `0` local raw videos)
  - [ ] `Research Demo`
  - [ ] `Research Evaluation`
  - [ ] `Model Benchmark (Task 4)`
  - [ ] `Previous Reports`
  - [ ] `About ASDInsight`
  - [ ] `Settings`

### 4.4 Video Analysis — Upload, Progress, QA Breakdown & Negative States
- [ ] On **Video Analysis**, confirm **Run Video Quality Check** (`#quickQaBtn`) and **Start Behavioral Analysis** (`#startAnalysisBtn`) start disabled until a file is selected.
- [ ] Select the synthetic MP4 (`asdinsight_demo_synthetic_11s.mp4`) or an approved adult clip; verify preview panel (`#selectedVideoPanel`), filename, file size, and **Remove / Replace Video** button appear.
- [ ] Click **Run Video Quality Check**; verify loading spinner (`#preQaLoadingRow`), then QA card (`#preQaResultBox`) showing status badge (`PASS`/`WARN`/`FAIL`), summary text, metadata chips (`Frames / Codec`, `File Size`), and the **per-check QA table** (`PASS`/`WARN`/`FAIL`, measured vs. expected threshold, remediation hints).
- [ ] Click **Start Behavioral Analysis**; verify:
  - [ ] Visual upload progress bar (`#uploadProgressWrap`, `#uploadPctBadge`) displays real upload progress (no fake processing percentage).
  - [ ] After upload completes, spinner row states server-side processing is running and buttons remain disabled against duplicate submission.
  - [ ] After completion (or expected rejection for no-human synthetic video), buttons return to valid enabled/disabled states.
- [ ] **Negative upload error state:** Try uploading a spoofed file (`fake.mp4` containing PNG bytes or text); verify a meaningful `400` inline error banner (`#videoUploadFeedback`) appears and **Choose Another Video** / **Remove / Replace Video** recovery works.
- [ ] **Zero-camera synthetic skeleton path:** Expand *Advanced Research Mode: Analyze Pre-Extracted Skeleton Sequence JSON* → click **Load Synthetic Verification Sequence** → click **Analyze Skeleton JSON**; verify navigation to **Results**.

### 4.5 Results Page & Report Downloads
- [ ] On **Results**, verify header line, **Section A** (Analysis Overview & QA), **Ephemeral Stage Telemetry**, **Section A.1** (if video QA checks exist), **Section G** (Explainable AI & Available ML Analysis honestly stating diagnostic model unavailable), **Sections B–F**, upper-body skeleton SVG (`#resSkeletonSvg`), and warnings/clinical callout.
- [ ] Click **Download PDF Report** (`#resDownloadPdfBtn`); verify `.pdf` downloads cleanly and opens with non-empty, legible, non-diagnostic content (no browser error page).
- [ ] Click **HTML Report** (`#resDownloadHtmlBtn`); verify standalone `.html` downloads and renders cleanly offline.
- [ ] Click **JSON Data** (`#resDownloadJsonBtn`); verify valid `.json` downloads cleanly.
- [ ] Confirm rapid double-clicking a download button does not trigger broken duplicate error states.

### 4.6 Previous Reports
- [ ] Open **Previous Reports**; verify newly created synthetic report appears in the table with accurate date, input type, and QA badge.
- [ ] Test **Search** (`#reportsSearchInput`) by filename/ID, **QA Status filter** (`#reportsQaFilter`), and **Input Type filter** (`#reportsTypeFilter`).
- [ ] Enter a nonsense search string (e.g., `zzzz-no-match`) and confirm the **no-match empty state** with **Clear Filters** action appears and restores the list when clicked.
- [ ] Test **View**, **PDF**, and **HTML** actions from a report row.
- [ ] Test **Delete** on a disposable report and verify the row is removed; refresh (`#refreshReportsBtn`) to confirm persistence.
- [ ] If testing with a fresh registered account before running any analysis, confirm the **empty-account state** displays a helpful CTA to **Video Analysis**.

### 4.7 Research Demo & Research Evaluation (`v1`, 110-Clip Baseline)
- [ ] On **Research Demo**, verify `ASD Diagnostic Model: Unavailable` pill, **Experimental Non-Diagnostic Notice**, `5-Fold StratifiedGroupKFold` badge, **Substantial Overfitting Gap** callout (`0.9956` vs. `0.5122`, gap `0.4834`), and 11 activity class chips.
- [ ] In **Select Saved Analysis** tab, choose the synthetic analysis and expand **Available & Missing Feature Status (27 expected MMASD features)**; confirm available/missing indicators and **Ground-Truth Label Status: Not attached**.
- [ ] In **Paste Feature JSON** tab, click **Load Null Feature Template**; verify all 27 keys load as `null`. Try submitting malformed JSON (e.g., `{bad`) and confirm an inline error banner appears cleanly without crashing.
- [ ] On **Research Evaluation**, verify `Section A`–`F` load, baseline comparison chart (`#reComparisonChart`) is legible, switching model tabs (`random_forest`, `svm_rbf`, `logistic_regression`) updates fold table, `11×11` confusion matrix (`#reCmWrap`), and derived per-class metrics (`#rePerClassWrap`).

### 4.8 Model Benchmark (Task 4 — 1,693-Clip Temporal Benchmark)
- [ ] Open **Model Benchmark (Task 4)**; verify status pills show `ASD Diagnostic: Unavailable` and `ROMP2D ≠ MediaPipe` (never presented as live MediaPipe predictions).
- [ ] Confirm **Section A (Research Overview)** reflects `1,693` clips, `32` participants, `11` classes, `3-fold` participant-grouped evaluation, and offline `ROMP2D (SMPL-24)` notice.
- [ ] Confirm **Section B (Model Comparison & Metric Leaders)** displays **all 6 models**:
  - `svm_rbf` (Macro-F1 `0.7821`, Balanced Acc `0.7753`, Weighted F1 `0.7991`, Acc `0.7974`, gap `0.2013`)
  - `random_forest` (Macro-F1 `0.7773`, Balanced Acc `0.7636`, Weighted F1 `0.7976`, Acc `0.8009`, gap `0.2149`)
  - `hist_gradient_boosting` (Macro-F1 `0.7567`, Balanced Acc `0.7432`, Weighted F1 `0.7832`, Acc `0.7850`, train F1 `1.0000`, gap `0.2433`)
  - `logistic_regression` (Macro-F1 `0.7442`, Balanced Acc `0.7619`, Weighted F1 `0.7509`, Acc `0.7437`, gap `0.1929`)
  - `temporal_cnn` (Macro-F1 `0.7407`, Balanced Acc `0.7503`, Weighted F1 `0.7598`, Acc `0.7590`, gap `0.2251`)
  - `gru_sequence` (Macro-F1 `0.7206`, Balanced Acc `0.7282`, Weighted F1 `0.7432`, Acc `0.7383`, gap `0.2620`)
- [ ] Confirm **Section C (Per-Class F1)** shows all **11 readable class names**, highlights `drumming_dr` imbalance (`545` clips, `32.2%`), and displays the `sing_and_clap_sac ↔ drumming_dr` callout (`sac` F1 range `0.4345–0.5323`).
- [ ] Click **each of the 6 model tabs** (`#teModelTabs`) and verify:
  - [ ] `11×11` confusion matrix (`#teCmWrap`) updates with readable labels and diagonal emphasis.
  - [ ] Anonymized participant-level accuracy distribution (`#teParticipantDistChart`, `N=32`) updates cleanly.
  - [ ] **Privacy check:** confirm **zero raw participant/subject IDs** appear anywhere on the page or chart tooltips.
- [ ] Confirm **Section F** lists research limitations and unavailable metrics honestly.

### 4.9 Settings, Session Expiry & Logout Cleanup
- [ ] Open **Settings**; update display name or preferred export format, click **Save Settings**, and confirm feedback banner + updated user pill.
- [ ] Click **Logout**; verify `#authPage` reappears and pressing the browser **Back** button does **not** restore authenticated data.
- [ ] **Expired-session error state (optional):** While logged in, delete session cookies in DevTools (`Application` → `Cookies` → `127.0.0.1`), then click **Refresh** in **Previous Reports** or attempt a report download; confirm a clean authentication/session-expired error message is shown (no raw JSON dump or broken page).

---

## 5. Chart, Table & Heatmap Readability Checklist

- [ ] **Research Evaluation (`v1`) bar chart (`#reComparisonChart`):** Training vs. CV vs. OOF bars are visually distinct, legend swatches match bars, labels do not clip or overlap.
- [ ] **Task 4 grouped bar chart (`#teComparisonChart`):** All 6 model names and Macro-F1 / Balanced Acc / Accuracy bars align cleanly with legend colors and readable numeric labels.
- [ ] **Task 4 per-class F1 heatmap (`#tePerClassMatrixWrap`):** All 11 class labels and 6 column headers stay readable; contrast between amber (`< 0.60`) and slate/teal cells preserves text legibility.
- [ ] **Confusion matrices (`#reCmWrap` and `#teCmWrap`):** Diagonal cells stand out clearly; row/column headers (`Actual` vs. `Predicted`) and small counts remain legible without overlapping borders.
- [ ] **Participant distribution chart (`#teParticipantDistChart`):** Bars/axis/min–max stats fit cleanly with no overflow and zero participant IDs.
- [ ] **Results skeleton SVG (`#resSkeletonSvg`):** Clean proportions, caption visible, no clipping.

---

## 6. Responsive Viewport Checks

Use DevTools **Device Toolbar** (`Ctrl+Shift+M`) matching the CSS breakpoints in `src/asdinsight/web/static/styles.css` (`920px`, `900px`, and `720px`):

- [ ] **Desktop (`1440×900` and `1280×720`):** Two-column grids align evenly; sidebar stays fixed and uncrowded; no unintended page-wide horizontal scrollbar.
- [ ] **Tablet (`768×1024`, below `920px` / `900px`):** Grids collapse gracefully; header pills wrap without colliding.
- [ ] **Mobile (`390×844` and `720×800`, `≤ 720px`):**
  - [ ] Mobile menu button (`#mobileMenuBtn`) appears; clicking it opens `#sidebar` and toggles `aria-expanded` between `"false"` and `"true"`.
  - [ ] Selecting a nav item closes the drawer and resets `aria-expanded="false"`.
  - [ ] Toolbars (Previous Reports search/filters, model tabs, action buttons) stack cleanly with usable tap targets.
  - [ ] Wide tables and `11×11` confusion matrices scroll horizontally *inside* `.table-wrap` without pushing the whole page sideways.

---

## 7. Keyboard & Accessibility Checklist

- [ ] Press `Tab` / `Shift+Tab` through the Sign In form, eye toggle, sidebar nav, Video Analysis controls, Results download links, and Task 4 model tabs; verify crisp visible focus outlines (`2px solid #5B8991`).
- [ ] Confirm active sidebar item carries `aria-current="page"` (inspect element in DevTools) and moves when navigating between pages.
- [ ] Verify buttons/tabs activate via `Enter` and `Space` and no modal/drawer traps keyboard focus permanently.
- [ ] Confirm disclaimers (`role="alert"`) and progress bar (`role="progressbar"`, `aria-valuenow`) expose semantic attributes cleanly.
- [ ] Check DevTools **Console**: `0` uncaught JS exceptions across the entire walkthrough.

---

## 8. Presenter Sign-Off Log (Fill In Only After Actual Execution)

> **Task 12A Live Browser QA (2026-12-30):** Executed in an **isolated headless Chrome 159** (`Chrome/159.0.8154.59`, dedicated temp profile `%TEMP%\asdinsight_chrome_qa_profile`, port `9222`, user's everyday Chrome profile untouched) driven over the official Chrome DevTools Protocol (CDP) WebSocket API (`node` built-in `WebSocket`). The `chrome_devtools` MCP bridge itself could not attach to port `9222` (hardcoded to look for default profile `DevToolsActivePort`). Zero console errors and zero uncaught JS exceptions observed; all `7` HTTP `≥400` responses corresponded strictly to intentional unauthenticated (`401`), invalid-login (`401`), spoofed-file (`400`), or post-logout (`401`) checks.
>
> **Defect Found & Fixed:** `.global-disclaimer` inherited `display: flex` from `.disclaimer-box`, splitting inline `<strong>` tags into 4 side-by-side columns (severe word-by-word vertical columns at `390px`). Fixed surgically in `src/asdinsight/web/static/styles.css` with `.global-disclaimer { display: block; line-height: 1.48; }` and re-verified visually in Chrome 159 (`02_dashboard_desktop.png`, `07_model_benchmark_mobile_390.png`). Minor non-blocking cosmetic note: `Task 4` displays `7` leader cards in a 6-column row, placing 1 card on row 2.

| Verification Area | Status (`PASS` / `FAIL` / `BLOCKED` / `NOT RUN`) | Tester / Tool | Date | Browser / Viewport | Observed Result / Notes |
| --- | --- | --- | --- | --- | --- |
| Startup & `/api/v1/health` | `PASS` | Task 12A Chrome CDP + HTTP | 2026-12-30 | `Chrome/159.0.8154.59` (`1440×900`) | HTTP `200`, `status: "ok"`, `model_loaded: false`, `model_version: null`, `ephemeral_only: true` |
| Auth (toggle, invalid login, unauth `401`, demo, logout) | `PASS` | Task 12A Chrome CDP | 2026-12-30 | `Chrome/159.0.8154.59` (`1440×900`) | Unauth `[401,401,401]`, eye toggle `password↔text` + `aria-pressed`, invalid login banner, demo login, logout cleared shell (`01_auth_gate_desktop.png`) |
| Dashboard & full sidebar navigation (`10` pages) | `PASS` | Task 12A Chrome CDP | 2026-12-30 | `Chrome/159.0.8154.59` (`1440×900`) | `Indicators Active · No Classifier Bundle`, `4 / 5 folders populated`, all `5` dataset cards rendered, shortcut → Task 4, all `10` nav pages + `aria-current="page"` (`02_dashboard_desktop.png`) |
| Video upload, QA table, negative test & synthetic JSON | `PASS` | Task 12A Chrome CDP | 2026-12-30 | `Chrome/159.0.8154.59` (`1440×900`) | Buttons start disabled; `fake_spoof.mp4` rejected (`400`); synthetic MP4 showed preview + `7`-row per-check QA table (`QA FAILED — REVIEW CHECKS`); analysis stepper progressed & completed (`03_video_qa_desktop.png`) |
| Results & PDF/HTML/JSON downloads | `PASS` | Task 12A Chrome CDP | 2026-12-30 | `Chrome/159.0.8154.59` (`1440×900`) | `synthetic-verification-seq` rendered sections A–G + `19` SVG elements + disabled-ML notice; PDF (`7,173` B), HTML (`7,828` B), JSON (`3,819` B) all HTTP `200`, `X-Report-Provenance: server_verified` (`04_results_desktop.png`) |
| Previous Reports (search/filter/no-match) | `PASS` | Task 12A Chrome CDP | 2026-12-30 | `Chrome/159.0.8154.59` (`1440×900`) | Listed `2` reports; `zzzz-no-match` showed empty state + `Clear Filters` restored `2`; `skeleton_json` filter returned `1` |
| Research Demo & Evaluation (`v1`, 110 clips) | `PASS` | Task 12A Chrome CDP | 2026-12-30 | `Chrome/159.0.8154.59` (`1440×900`) | Overfit callout (`0.9956` vs `0.5122`, gap `0.4834`), `11` classes, `27` `null` template keys, `{bad` JSON inline error; all `3` `v1` tabs updated `11×11` CM (`05_research_demo_desktop.png`) |
| Model Benchmark (`Task 4`, 6 models, 11 classes, no IDs) | `PASS` | Task 12A Chrome CDP | 2026-12-30 | `Chrome/159.0.8154.59` (`1440×900`) | `ROMP2D ≠ MediaPipe`, `1,693` clips / `32` participants, all `6` model tabs updated `11×11` CM + `32` anonymized bars, all `11` readable classes, `sac↔dr` callout, **`0` raw subject IDs leaked** (`06_model_benchmark_task4_desktop.png`, `09_task4_heatmap_desktop.png`, `10_task4_cm_and_participants_desktop.png`) |
| Desktop / Tablet / Mobile (`≤ 720px`) & charts | `PASS` | Task 12A Chrome CDP | 2026-12-30 | `1440`, `1280`, `768`, `720`, `390` px | Zero page-wide overflow across all `5` viewports; `#mobileMenuBtn` toggled `aria-expanded` `false→true→false` and closed on nav (`07_model_benchmark_mobile_390.png`, `08_mobile_menu_open_390.png`) |
| Keyboard `Tab` focus & ARIA states | `PASS` | Task 12A Chrome CDP | 2026-12-30 | `Chrome/159.0.8154.59` (`1440×900`) | Real `Tab` event focused `BUTTON` with computed `outline: 2px solid rgb(91, 137, 145)`; `:focus-visible` rule present; `aria-current="page"` & `aria-expanded` verified |
| Optional approved adult-volunteer video upload | `NOT RUN` | — | 2026-12-30 | — | No authorized adult-volunteer recording present locally |

---

## 9. Remaining Manual Actions Before Presenting

1. Start the server locally with `.\.venv\Scripts\uvicorn.exe asdinsight.web.app:app --host 127.0.0.1 --port 8000` and execute Sections 4–7 in Chrome/Edge with DevTools open.
2. Generate the disposable non-person synthetic MP4 (Section 3) if rehearsing file upload/QA without a camera, or prepare one short consented adult-volunteer clip (zero minors) if demonstrating real MediaPipe tracking.
3. Rehearse talking points around strict boundaries: `model_loaded: false`, offline ROMP2D ≠ live MediaPipe, `sing_and_clap_sac` weakness (`0.4345–0.5323` F1), `0.193–0.262` train-to-OOF gaps, and uncalibrated probabilities.
4. *(Optional post-demo cleanup)* Delete any disposable test accounts or temporary MP4 files outside the repo, and leave `docs/release/asdinsight_final_demo_checklist.md` updated with actual observed `PASS`/`FAIL` notes.
