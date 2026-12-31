# ASDInsight — 5–7 Minute Demonstration Script & Supervisor Q&A

> **Target Duration:** 5–7 minutes (plus Q&A)  
> **Release Baseline:** Package `0.4.0` / proposed tag `v0.5.0-demo` (Task 22C verified)  
> **Companion Overview:** [ASDInsight_Project_Overview.md](./ASDInsight_Project_Overview.md) · **Release Notes:** [release_notes_v0.5.0-demo.md](../release/release_notes_v0.5.0-demo.md)  
> **Framing:** Exploratory, non-diagnostic academic research prototype. Never present ASDInsight as an autism diagnosis, screening tool, or clinically validated product.

---

## Startup Checklist (1 Minute Before Presenting)

1. Start locally from the repository root (`ASDInsight/`) in PowerShell 5.1 (no `--reload`):
   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn asdinsight.web.app:app --host 127.0.0.1 --port 8000
   ```
2. Verify `http://127.0.0.1:8000/api/v1/health` returns `model_loaded: false`, `model_version: null`, `ephemeral_only: true`.
3. Open `http://127.0.0.1:8000/` (Sign In screen).
4. **Non-person caveat:** If demonstrating file upload/QA, use a disposable **synthetic non-person MP4** (e.g., `640×480`, `11s`, `15 FPS`) or the built-in **synthetic 24-frame skeleton verification sequence**. Never use children's footage, clinical videos, or unconsented recordings.
5. Confirm authorized local MMASD artifacts are present if showing live offline Inference Studio predictions.

---

## Timed 12-Step Live Walkthrough (5–7 Minutes)

| Time | Step | Screen / Action | Exact Talking Points |
| :--- | :--- | :--- | :--- |
| **0:00–0:30** | **1. Health & Scope** | Show `/api/v1/health` | State clearly: motor activity **research prototype**, not diagnosis. Point out `model_loaded: false`, `model_version: null`, `ephemeral_only: true`. |
| **0:30–0:55** | **2. Sign In** | Show `100dvh` auth screen → **Continue in Local Demo Mode** | Note clean viewport fit, concise research disclaimer, `scrypt` hashing, `HttpOnly` cookie session, CSRF header, and rate limiting. |
| **0:55–1:25** | **3. Dashboard & Nav** | Tour Dashboard, Account dropdown, Profile, and Back nav | Highlight two separated lanes: **Video Analysis (MediaPipe)** vs **Offline Activity Research (ROMP2D)**. |
| **1:25–1:55** | **4. Dataset Explorer** | Open **Dataset Explorer**, click filter pills | Walk through **6** investigated sources: `MMASD` (sole benchmark, `1,693` clips / `32` participants / `11` classes), `DREAM` (`3,121` session JSONs parsed, not trained), `ChildPlay Gaze` / `SSBD` metadata, `MMDB` & `Enhanced-MMASD` pending. |
| **1:55–2:30** | **5. Model Evaluation** | Open **Model Evaluation** → switch metric tabs | Show Task 4 6-model benchmark (`RBF-SVM 78.21%` Macro-F1; `RF 80.09%` Acc), raw vs row-normalized `%` confusion matrix, and Task 17–19 5-partition table (`76.25% → 79.57%` CTRL-5; `76.31% → 79.69%` ALL-8). |
| **2:30–2:55** | **6. Calibration Diagram** | Scroll to **SVG Reliability Diagram** | Explain Task 17 RF-243 temperature scaling (`T=0.6387`, `ECE 0.0419`, selective acc `85.93%` vs `80.10%` at `85.7%` coverage). Note SVM scores are uncalibrated. |
| **2:55–3:25** | **7. Inference Studio (SVM)** | Select **Optimized RBF-SVM** + opaque Arm Swing sample → Run | Emphasize this runs the **genuine** SHA-256-verified model locally and reports **raw decision margins** (zero `%` confidence symbols). |
| **3:25–3:55** | **8. Inference Studio (RF)** | Switch to **Calibrated Random Forest** on Arm Swing | Contrast real calibrated probability (e.g., `99.88%`) with the SVM margin view. |
| **3:55–4:25** | **9. Uncertainty Abstention** | Run Calibrated RF on uncertain `Sing and Clap` sample at `95%` threshold | Show real **Abstained** state (`78.11% < 95%`) — refusing overconfident guesses on the hardest class (`drumming ↔ sing-and-clap`). |
| **4:25–5:10** | **10. Video QA & Reports** | Open **Video Analysis** → run synthetic skeleton JSON *(or synthetic MP4 QA)* | Highlight honest zero-coverage / non-person caveat, `TEMP VIDEO WIPED`, server-side `HTTP 422` block against ROMP2D classifier, and escaped PDF/HTML/JSON export. |
| **5:10–5:35** | **11. Previous Reports** | Open **Previous Reports**, filter, reopen one report | Show owner-scoped report persistence, search/filter recovery, and clean deletion. |
| **5:35–6:10** | **12. Close, Tests & Logout** | Briefly mention tests/CI → click **Logout** | Close with `209/209` local tests, `206 + 3 skipped` fresh clone, `3` green Ubuntu CI runs (`1c3d0ac`, `467fa4b`, `da9dcfa`), honest limitations, and sign out cleanly. |

---

## High-Value Supervisor & Interview Q&A

- **Why not classify live uploaded videos with the MMASD model?**  
  `MMASD` uses offline `ROMP2D` pixel coordinates with unverified native FPS, whereas live uploads use `MediaPipe Pose 33`. Matching feature names do not imply compatible distributions, so the backend enforces a fail-closed `HTTP 422` guard until authorized MediaPipe-native data exist (`Enhanced-MMASD` license/schema or `Task 7` adult-volunteer pilot).
- **What did Tasks 17–19 actually improve?**  
  Across five genuinely distinct participant-grouped partitions (`CTRL-5`), `RBF-SVM` Macro-F1 rose from **`76.25%` → `79.57%`** (`ALL-8`: `76.31%` → **`79.69%`**), generalization gap dropped from **`22.02 pp` → `18.08 pp`** (and **`15.85 pp`** with the 102-dim common pose representation), and `drumming → sing-and-clap` false positives were nearly halved (`67.8 → 36.6` `CTRL-5`, `68.5 → 35.12` `ALL-8`).
- **Why keep `sing_and_clap_sac` prominent instead of hiding it?**  
  It is the weakest class (`55.02%` F1 in Task 18; `50.49%` in Task 19) because only `11/32` participants perform it and it shares seated rhythmic wrist motion with `drumming_dr` (`545` clips). Surfacing per-class weaknesses and abstaining below `95%` shows honest evaluation.
- **How are probabilities kept honest?**  
  SVM margins are explicitly uncalibrated and never shown as `%`. Only the temperature-scaled Random Forest (`T=0.6387`, inner-OOF grouped CV) displays probabilities, alongside its reliability diagram and selective abstention threshold.
- **Does a fresh clone work without private datasets?**  
  Yes. The web app, auth, video QA, synthetic verification sequence, PDF/HTML/JSON reporting, and `206` unit/integration tests pass out of the box (`3` optional-artifact tests skip cleanly on Ubuntu CI).
