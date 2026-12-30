# ASDInsight — Remaining Limitations & Resolution Matrix (`v0.5.0-demo`)

Every known limitation is classified across six categories (`A–F`) with evidence, severity, prototype blocker status, resource feasibility, proposed resolution, and objective completion criteria.

> **Legend:** `Prototype Blocker` refers to the **local academic/portfolio prototype** (`v0.5.0-demo`), **not** clinical or production deployment (for which ALL `High`/`Critical` items below are blockers).

---

## A. Software Engineering Limitations

| Limitation | Current Evidence | Severity | Prototype Blocker? | Solvable w/ Existing Resources? | Proposed Resolution | Objective Completion Criteria |
| --- | --- | :---: | :---: | :---: | --- | --- |
| **Fresh-clone / CI dependency on git-ignored Task 4 artifacts** | `tests/test_temporal_evaluation.py` reads `artifacts/models/research_mmasd_temporal_task4_v1/`, which `.gitignore` excludes from Git. | **High** | No (local workspace passes); **Yes for clean CI** | **Yes** | Switch CI/unit tests to committed minimal synthetic fixtures or `pytest.mark.skipif` when ignored local artifacts are absent, keeping real-artifact verification as an explicit local test. | Clean clone + GitHub Actions CI passes `pytest -q` with `0` failures and no private files committed. |
| **Direct `features` API provenance caveat** | `POST /api/v1/research/activity/predict` accepts raw `features` JSON dicts (required by existing contracts/tests); backend cannot cryptographically verify whether copied JSON originated from MediaPipe. | Medium | No | Partially | Add explicit opt-in provenance manifest / signed extraction token when real MediaPipe models exist; keep unverified-provenance warnings active. | Direct raw-feature endpoint either enforces signed provenance or remains explicitly labeled unverified research sandbox only. |
| **Single-process SQLite & in-memory rate limiter** | `data/state/asdinsight_state.sqlite3` and `_AuthRateLimiter` run per-process in memory. | Medium | No | No (infra needed for prod) | Replace with PostgreSQL + Redis-backed rate limiting only if moving to multi-worker hosting. | Multi-worker load test verifies shared rate limiting and zero SQLite lock errors. |
| **Minor cosmetic wrap on Task 4 metric-leader cards** | Live screenshot `06_model_benchmark_task4_desktop.png`: `7` cards sit in a 6-column row, placing 1 card on row 2. | Low | No | **Yes** | Adjust grid template (e.g., `repeat(auto-fit, minmax(180px, 1fr))` or balanced 4+3 layout) during a future UI polish task. | Balanced card rows verified at `1440px` and `1280px` with zero orphan card. |
| **App QA vs. Pilot QA duration mismatch** | `configs/default.yaml` enforces `min_duration_sec: 10.0`, `pose ≥ 0.55`; proposed pilot uses `6–8 s`, `pose ≥ 0.90`. | Low | No | **Yes** (post-`D-03`/`D-04`) | Add standalone `configs/pilot_qa_profile.yaml` for offline pilot extraction only; leave `configs/default.yaml` untouched. | Both configs documented, tested independently, and supervisor-confirmed. |
| **Browser QA tool version note (`chrome_devtools` MCP)** | Built-in `chrome_devtools` MCP required default profile `DevToolsActivePort`; isolated Chrome 159 ran cleanly via Node CDP WebSocket instead. | Low | No | External harness | Reconfigure MCP bridge with `--browserUrl=http://127.0.0.1:9222` if native MCP attachment is desired later. | MCP attaches cleanly to isolated temp profile. |

---

## B. Machine Learning Limitations

| Limitation | Current Evidence | Severity | Prototype Blocker? | Solvable w/ Existing Resources? | Proposed Resolution | Objective Completion Criteria |
| --- | --- | :---: | :---: | :---: | --- | --- |
| **Overfitting (large train-to-OOF Macro-F1 gaps)** | `Task 4`: `0.1929–0.2620` gaps (`hist_gradient_boosting` reaches `1.0000` train F1); `v1`: `0.4834` gap (`0.9956` vs `0.5122`). | **High** | No | Partially | Stronger regularization, reduced feature/model complexity, augmentation strictly inside train folds, and larger participant count (`N > 50` long-term). | Train-to-OOF Macro-F1 gap reduced below pre-specified target (e.g., `< 0.12`) on untouched grouped folds. |
| **Class imbalance** | `MMASD ROMP2D`: `drumming_dr` = `545/1,693` (`32.2%`), other 10 classes = `102–130` clips each. | **High** | No | Partially | Use class-weighted loss, balanced sampling inside train folds only, and balanced pilot design (`2+` trials/class/participant). | Balanced per-class support in pilot; Macro-F1 and Balanced Acc remain primary metrics. |
| **Weak `sing_and_clap_sac` recognition** | Lowest F1 across all 6 Task 4 models (`0.4345–0.5323`); bidirectional confusion with `drumming_dr` (`30–60` `sac→dr`, `30–96` `dr→sac`). | **High** | No | Partially | Add hand/wrist spatial-configuration features, standardize seated thigh-tap (`D-07`), and test higher-resolution pose sequences on MediaPipe data. | `sing_and_clap_sac` F1 improves meaningfully (e.g., `≥ 0.70`) with reduced `sac↔dr` off-diagonal counts on grouped CV. |
| **Uncalibrated probabilities** | `probabilities_calibrated: false` on all 6 Task 4 models; `SVC` runs `probability=False`; `v1` probabilities are uncalibrated. | **High** | No | **Yes** (offline grouped calib.) | Implement participant-grouped nested calibration (Platt/isotonic on inner grouped folds only) and report Brier score + ECE. | Held-out ECE / Brier score documented with reliability diagrams from leak-free grouped OOF predictions. |
| **Grouped evaluation stability (small `N`)** | Only `32` participants in `MMASD` (`3-fold` Task 4 CV; `0.0000–1.0000` individual accuracy spread; `v1` fold std `±0.0567`). | **High** | No | No (needs more participants) | Report participant-clustered bootstrap CIs, expand cohort size, and run repeated grouped CV audits. | Narrow participant-clustered 95% CIs across `N ≥ 50` (or documented pilot sufficiency stop criteria). |
| **ROMP2D vs. MediaPipe domain incompatibility** | `train.py` uses `shoulder_width`, assumed `30 FPS`, `SMPL-24`, zero face/iris/audio; live `video_upload` uses `auto` torso-length, `15 FPS`, `Pose 33`, active face/iris. Blocked server-side (`HTTP 422`). | **Critical** | No (safely blocked) | No (needs MediaPipe videos) | Train a dedicated native `MediaPipe Pose 33` model on consented adult footage via `Tasks 5A–5E` shared preprocessing. | Native MediaPipe model evaluated on held-out MediaPipe participants; zero ROMP2D weights reused on live video. |

---

## C. Dataset Limitations

| Limitation | Current Evidence | Severity | Prototype Blocker? | Solvable w/ Existing Resources? | Proposed Resolution | Objective Completion Criteria |
| --- | --- | :---: | :---: | :---: | --- | --- |
| **Absence of real-person MediaPipe training data** | `0` local raw RGB videos across all 5 dataset directories; `MMASD`/`MMASD+` withhold videos upstream. | **Critical** | No (research planned) | No (requires ethics + recording) | Execute consented adult-volunteer pilot (`Task 5C–7`) after institutional approval. | Verified, checksum-pinned `mediapipe_adult_pilot_v1` dataset extracted from approved recordings. |
| **Absence of valid ASD-vs-TD classification labels** | `0/5` local datasets contain verified binary ASD-vs-TD control cohorts (`MMASD` = activity only; `DREAM` = therapy cohort only). | **Critical** | No (`model_loaded: false`) | No (clinical governance required) | Do **not** build an ASD-vs-TD classifier unless an ethically approved, clinically gold-standard matched cohort becomes available. | Signed institutional clinical dataset agreement with ADOS/expert-confirmed labels and TD controls. |
| **Unverified native `MMASD` recording FPS** | Upstream documentation reports `25–30 fps` range without per-clip frame timing metadata. | Medium | No | No (upstream metadata absent) | Preserve explicit `SESSION_INFERRED` / `GLOBAL_25` / `GLOBAL_30` sensitivity tracking; record future pilots at verified `30.00 fps` CFR. | Pilot recordings pass automated CFR timing verification before extraction. |
| **Reused offline dataset & upstream redistribution limits** | `Task 4` evaluates on reused `MMASD` data; raw datasets are git-ignored and cannot be publicly redistributed. | Medium | No | No | Keep raw datasets local-only; do not upload `data/raw/` or derived `.npz` sequences to GitHub. | `.gitignore` verified; zero restricted dataset files in Git history or releases. |

---

## D. Scientific Validation Limitations

| Limitation | Current Evidence | Severity | Prototype Blocker? | Solvable w/ Existing Resources? | Proposed Resolution | Objective Completion Criteria |
| --- | --- | :---: | :---: | :---: | --- | --- |
| **No independent external validation** | All `v1`, `v2/v3`, and `Task 4` results are internal CV on one dataset (`MMASD`, single-site). | **Critical** | No | No (needs separate cohort) | Evaluate frozen model without retuning on an independent external cohort / recording environment. | Pre-registered external evaluation report with zero overlap in site, camera, or participants. |
| **No clinical validation** | Zero clinical trials, clinician inter-rater comparisons, or real-world developmental screening studies performed. | **Critical** | No (non-diagnostic scope) | No | Keep all outputs strictly non-diagnostic; formal clinical studies require institutional clinical partnerships. | Peer-reviewed, IRB-approved clinical validation study (out of current prototype scope). |
| **Adult-to-child domain gap (future pilot)** | Proposed `Task 5C–7` pilot uses healthy consenting adults (`18+`), not children. | High | No | No | Treat adult pilot strictly as a **technical feasibility & pipeline study**; never generalize adult accuracy to children. | Written pilot report explicitly scoped to adult non-clinical motor tasks. |

---

## E. Ethics & Institutional Approval Requirements

| Limitation | Current Evidence | Severity | Prototype Blocker? | Solvable w/ Existing Resources? | Proposed Resolution | Objective Completion Criteria |
| --- | --- | :---: | :---: | :---: | --- | --- |
| **All `Task 7` decisions (`D-01–D-10`) remain `PENDING`** | Ethics pathway, `N=12` vs `16`, duration, coverage, mirroring, props, storage, retention, and skeleton-visual permission are unconfirmed. | **Critical** (for data collection) | No (blocks recruitment) | No (requires supervisor/IRB) | Complete supervisor review meeting using `docs/research/task7_supervisor_decision_register.md`. | Written confirmation for `D-01–D-10` + formal IRB/REC approval/exemption letter. |
| **No official institutional consent template or DPO sign-off** | Proposed checklist exists (`task6_institutional_approval_checklist.md`); zero signed approvals exist. | **Critical** (for data collection) | No (blocks recruitment) | No | Obtain official institutional consent form, encrypted storage approval, and deletion deadline before recording. | Signed institutional approvals archived outside public repository. |

---

## F. Production Deployment Limitations

| Limitation | Current Evidence | Severity | Prototype Blocker? | Solvable w/ Existing Resources? | Proposed Resolution | Objective Completion Criteria |
| --- | --- | :---: | :---: | :---: | --- | --- |
| **Local HTTP & missing production security infra** | `session_cookie_secure: false` for localhost HTTP; no TLS reverse proxy, MFA, centralized logging, backup/DR, or penetration test. | **Critical** (for prod) | No | No (deployment infra needed) | Deploy only behind HTTPS reverse proxy with `SESSION_COOKIE_SECURE=true`, secrets manager, external rate store, MFA, audit logs, and security review. | Passing external security audit, TLS enforcement, automated backups, and incident-response plan. |
| **Single-person pose detector constraint** | MediaPipe Pose 33 lacks multi-person tracking ID selection in uncontrolled multi-person scenes. | Medium | No | Partially | Enforce single-person recording protocol in pilots; evaluate multi-person tracking only if required in future work. | Verified rejection/warning on multi-person frames or validated multi-person tracker integration. |
| **Untested fresh-environment installation** | Verified only inside the existing Windows `.venv` (`Python 3.10.7`), not on a fresh clean machine during Task 13. | Low | No | **Yes** | Fix CI Task 4 artifact dependency (above) so clean Ubuntu CI validates fresh install automatically. | Green GitHub Actions `verify` workflow on `main`. |
