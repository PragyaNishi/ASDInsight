# Changelog

All notable changes in **ASDInsight** are documented in this file.

- **Package version (`pyproject.toml`):** `0.4.0` *(preserved unchanged)*
- **Proposed academic prototype release tag:** `v0.5.0-demo` — *ASDInsight — AI/ML Motor Activity Research Platform*
- **Scope:** Exploratory, non-diagnostic research prototype only. Not clinically validated, not a diagnostic or screening tool, and not production-ready.

---

## [v0.5.0-demo] *(Proposed Tag — Task 23 Release Preparation)*

### Data Engineering
- Explored and documented **6** public research dataset sources through a modular adapter layer (`MMASD`, `DREAM`, `ChildPlay Gaze`, `SSBD`, `MMDB / Response-to-Name`, and `Enhanced-MMASD / MMASD+`), keeping incompatible schemas strictly separated rather than merging them into one dataset.
- Verified local inventory counts: `MMASD` (`1,693` ROMP2D clips, `32` participants, `11` classes), `DREAM` (`3,121` session JSONs + `2` metadata JSONs = `3,123` local JSON files / `3,126` total files on disk, `61` published participants, Kinect v2 upper-body without hips), `ChildPlay Gaze` (`401` parsed clip records, `0` frames), `SSBD` (`133` annotated intervals across `75` XML files, `0` frames), `MMDB / RTN` (`0` local files), and `Enhanced-MMASD` (`0` local files, pending authorization and schema verification).
- Built and tested the isolated canonical 15-joint, 64-frame temporal skeleton dataset pipeline (`temporal_mmasd.py`), the `mediapipe_pose33_activity_v1` extraction/preprocessing pipeline with strict pre-decode metadata, `session_id`, consent, and finite-FPS validation, and the fail-closed `Enhanced-MMASD` adapter (`ASD_Label` stripped, zero silent defaults).
- Documented adult-volunteer pilot ethics and governance materials (`Task 5C` protocol, `Task 6` supervisor package, `Task 7` decision register `D-01–D-10`, all `PENDING`).

### Machine Learning
- Benchmarked **6** classical and custom NumPy temporal models on `MMASD ROMP2D` under strict participant-grouped 3-fold `StratifiedGroupKFold` (`Task 4`): `RBF-SVM` (`0.7821` Macro-F1 / `0.7753` Bal. Acc), `Random Forest` (`0.7773` / `0.8009` Acc), `HistGradientBoosting` (`0.7567` / `±0.0037` std), `Logistic Regression` (`0.7442` / `0.1929` gap), `Temporal CNN` (`0.7407`), and `GRU` (`0.7206`).
- Corrected repeated grouped validation to use **genuinely distinct** participant-grouped partitions (`CTRL-5` seeds `[11, 29, 47, 73, 101]` + `SENS-3` seeds `[131, 179, 211]`; mean pairwise Jaccard distance `0.7029`, zero participant/session/clip overlap).
- **Task 17** (`243` features): improved `RBF-SVM` `CTRL-5` mean Macro-F1 from `76.25%` (`22.02 pp` gap) to `78.83%` (`18.16 pp` gap); added temperature-scaled `Random Forest` (`T=0.6387`, `Brier 0.3076`, `NLL 0.7485`, `ECE 0.0419`, selective accuracy `85.93%` vs `80.10%` at `85.7%` coverage).
- **Task 18** (`255` features, sqrt-tempered class weights `p=0.5`): improved `RBF-SVM` to **`79.57% ± 0.76%`** Macro-F1 on `CTRL-5` (`18.08 pp` gap) and **`79.69% ± 1.05%`** on `ALL-8` (`18.12 pp` gap; matched baseline `76.31%`), cutting drumming-to-sing-and-clap false positives from `67.8 → 36.6` (`CTRL-5`) and `68.5 → 35.12` (`ALL-8`).
- **Task 19** (`common_pose_features_v1`, `102` dims): retained **`79.43% ± 1.06%`** Macro-F1 on `CTRL-5` with a **`15.85 pp`** generalization gap (`60%` fewer features than `255`; **source-domain ROMP2D benchmark only**).
- Preserved legacy `v1` baseline (`110` clips, `31` participants, `99.56%` train / `51.22%` OOF / `48.34 pp` gap; SHA-256 unchanged) and all Task 4/17/18/19 artifact checksums.

### Application Engineering
- **Task 21** offline research inference backend: checksum-verified model registry (`GET /api/v1/research/models`), opaque-token sample browser (`GET /api/v1/research/offline/samples`), and CSRF-protected prediction route (`POST /api/v1/research/offline/predict`) distinguishing uncalibrated SVM decision margins from calibrated RF probabilities with selective abstention.
- Enforced server-side domain compatibility (`HTTP 422` rejection when incompatible MediaPipe video-upload inputs target ROMP2D models) while keeping `GET /api/v1/health` at `model_loaded: false`, `model_version: null`, `ephemeral_only: true`.
- **Tasks 22A & 22A.1** responsive redesign: Midnight Navy / Indigo / Teal design system, viewport-fit `100dvh` authentication (`1920×1080` to `1024×768` zero vertical scroll), collapsible grouped sidebar, clickable account menu and Profile view, loop-free internal Back navigation, concise research disclaimers, and logout session-generation race guard.
- **Task 22B** interactive research experience: Offline Research Inference Studio (genuine SVM margins, calibrated RF probabilities, real abstention banner), Model Evaluation (5-metric selector, raw/row-normalized confusion matrix, 5-partition table, genuine SVG reliability diagram), and 6-source Dataset Explorer with category filter pills.
- **Task 22C** end-to-end polish: live Chrome synthetic MP4 upload → QA → report export (PDF/HTML/JSON) → temp cleanup verification, Previous Reports reopen/delete check, direct skeleton JSON API validation (`200` valid + `8` rejected `422`), 7-viewport responsive/accessibility sweep, `DREAM` badge accuracy fix (`Parsed session data (not trained)`), and 11 final screenshots in `docs/presentation/screenshots/task22c/`.

### Reliability & CI
- Decoupled ordinary tests from git-ignored local datasets/artifacts and fixed CI environment override handling.
- Resolved Ubuntu/Linux IEEE-754 floating-point drift in `src/asdinsight/features/pose_activity_v2.py` (`_split_and_resample_joint()` exact constant-channel short-circuit, commit `1c3d0ac`).
- Achieved **`209/209` passing local tests** (`0` failed), **`206 passed, 3 expected optional-artifact skips, 0 failed`** on fresh clones, clean `pip check`, clean `node --check`, and **3 consecutive green Ubuntu GitHub Actions runs** (`1c3d0ac`, `467fa4b`, `da9dcfa`).

### Remaining Limitations
- Not clinically validated, not a diagnostic/screening tool, and **not** production-ready (single-process SQLite, in-memory rate limiter, local HTTP demo setup).
- Live MediaPipe video activity classification remains **unavailable** (`0` real-person adult videos extracted; `Enhanced-MMASD` license and `75`-column schema unverified; `Task 7` decisions `D-01–D-10` pending).
- `sing_and_clap_sac` remains the hardest class (`55.02%` F1 in Task 18; `50.49%` in Task 19) and generalization gaps (`15.85–18.12 pp`) reflect the small `N=32` cohort.
- **License & redistribution notice:** No root `LICENSE` file exists yet, and the legacy `artifacts/models/research_mmasd_activity_romp2d_110/research_model.joblib` file is currently tracked in Git (see release notes before public redistribution).

---

## Earlier Tagged Milestones
- **`v0.4-phase4`** — Phase 4 web application, authentication, security hardening, and research evaluation baseline (`pyproject.toml` version `0.4.0`).
- **`v0.3-phase3`** — Phase 3 feature engineering and dataset harmonization milestones.
- **`v0.2-phase2`** — Phase 2 video QA, landmark extraction, and core reporting foundation.
