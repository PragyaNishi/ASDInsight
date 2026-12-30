# ASDInsight — Backend & Machine Learning Completion Report (Stages 13A–16)

**Date:** `2026-12-31`  
**Repository:** `C:\Users\nishi\ASDInsight` (`main` @ `ce66aff77e48008ba88981d9f9ff87b23011bc7b`, proposed baseline tag `v0.5.0-demo`)  
**Machine:** AMD Ryzen 7 5800HS (`8` cores / `16` logical), `15.4 GB` RAM, `187.9 GB` free disk, Python `3.10.7` (`.venv`)  
**Execution Checkpoint:** [backend_completion_progress.json](./backend_completion_progress.json)  
**Isolated Experiment Outputs:** `artifacts/models/research_mmasd_backend_completion_v1/` *(all git-ignored)*

> **Strict Non-Diagnostic Notice:** ASDInsight remains an exploratory, non-diagnostic academic research prototype (`GET /api/v1/health` → `model_loaded: false`, `model_version: null`, `ephemeral_only: true`). No ASD-vs-TD diagnostic model, clinical validation, live MediaPipe activity classifier, or external validation is claimed.

---

## 1. Stage-by-Stage Execution Status

| Stage | Status | Classification | Summary |
| --- | :---: | --- | --- |
| **13A** | **`PASS`** | `COMPLETED AND VERIFIED` | Decoupled `tests/test_temporal_evaluation.py` from git-ignored Task 4 artifacts with schema-faithful synthetic fixtures; fixed hidden `.github/workflows/ci.yml` env-override bug breaking `test_config.py`. Fresh-clone simulation: **`187 passed, 1 skipped, 0 failed`**. |
| **13B** | **`PASS`** | `COMPLETED AND VERIFIED` | Recorded non-destructive local snapshot (`baseline_snapshot.json`): Git HEAD, working tree, package versions, `v1` SHA-256, `45/45` Task 4 checksums, dataset hashes, and baseline metrics. |
| **14A** | **`PASS_WITH_LIMITATIONS`** | `INVESTIGATED BUT NOT IMPROVED` (pure reg.) | Nested participant-grouped regularization reduced gaps (`0.2021 → 0.1466` PCA-SVM; `0.2393 → 0.1150` PCA-LogReg) at slight F1 cost (`0.7824 → 0.7648–0.7753`). `HGB` stayed overfit (`train=1.0000`). |
| **14B** | **`PASS_WITH_LIMITATIONS`** | `COMPLETED AND VERIFIED` (target partial) | Added **28 genuine bilateral coordination & rhythm features** (`X_ext`, `243` dims). **`svm_reg_ext243_bal`** jumped to Macro-F1 **`0.8119` (`+0.0295`)**, Bal Acc **`0.8036` (`+0.0282`)**, Gap **`0.1723` (`−0.0298`)**, `sac` F1 **`0.5858` (`+0.0595`)** — **`9/11` classes improved**. Aspirational `sac ≥ 0.65` not yet reached. |
| **14C** | **`PASS_WITH_LIMITATIONS`** | `COMPLETED AND VERIFIED` | Strictly leak-free inner-OOF calibration: **`rf_reg_ext243` + Temperature Scaling** cut ECE **`0.1813 → 0.0622`** (Brier `0.3476 → 0.3041`, NLL `0.7305`) and boosted selective accuracy `+3.8%` to `+9.5%`. `logreg_l2_ext243` raw was already well calibrated (`ECE 0.0554`). SVM softmax remained poorly calibrated (`ECE 0.1713`). |
| **14D** | **`PASS_WITH_LIMITATIONS`** | `IMPLEMENTED BUT NOT VALIDATED` (externally) | `0` participant/session/clip-ID/row leakage across `15` checked splits. Participant-clustered 95% CIs (`N=32`, `B=1,000`): `svm_reg_ext243_bal` **`[0.7516, 0.8535]`** vs. baseline **`[0.7134, 0.8309]`**. Candidate offline artifact saved (isolated). External validation `BLOCKED`; unshuffled `SGKF` seed caveat noted honestly below. |
| **15A** | **`BLOCKED`** | `BLOCKED BY DATA OR APPROVAL` | `tests/test_mediapipe_activity_dataset.py` passed **`7/7`**, confirming pipeline readiness, **but `0` local raw videos** exist across all 5 `data/raw/` dirs and `D-01–D-10` ethics decisions remain `PENDING`. |
| **15B** | **`BLOCKED`** | `BLOCKED BY DATA OR APPROVAL` | Skipped per stopping rule (no authorized MediaPipe-native training data). Non-predictive live video workflow and server-side `video_upload` guard preserved intact. |
| **16** | **`PASS`** | `COMPLETED AND VERIFIED` | `188/188` local pytest, `node --check` exit `0`, `pip check` clean, `v1` SHA-256 match, `45/45` Task 4 checksums, `/api/v1/health` unchanged. |

*(Diagnostic ASD-vs-TD classification: **`NOT APPLICABLE TO THE CURRENT PROTOTYPE`** — zero matched control datasets exist locally.)*

---

## 2. Backend Defects Resolved

1. **Fresh-clone / CI dependency on git-ignored Task 4 artifacts (`tests/test_temporal_evaluation.py`):** Replaced hard dependency with a deterministic schema-faithful synthetic fixture builder covering all 6 models, 11 classes, confusion matrices, anonymization checks, auth `401`, and graceful `unavailable` HTTP `200` state. Preserved the real-artifact check behind `@pytest.mark.skipif(not _HAS_REAL_TASK4, ...)`.
2. **Hidden `.github/workflows/ci.yml` env-override bug:** Removed global `ASDINSIGHT_APP__DATABASE_PATH` and `ASDINSIGHT_APP__TEMP_DIR` env vars from the `pytest` step in CI, which broke `tests/test_config.py::test_default_database_path_outside_temp_and_auth_fail_closed` on fresh runs.
3. **Prior verified fixes preserved:** Server-side fail-closed `ROMP2D ≠ MediaPipe` guard (`HTTP 422` for `video_upload` & ambiguous provenance, `HTTP 403` owner check first), uncalibrated probability labeling, and `.global-disclaimer { display: block; }` mobile fix.

---

## 3. Before-vs-After ML Metrics (Matched Task 4 3-Fold `StratifiedGroupKFold`)

| Model / Experiment | Features | Macro-F1 | Bal. Acc | Train F1 | Gap | `sac` F1 | `sac→dr` / `dr→sac` | Elapsed |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`svm_rbf` (Task 4 baseline)** | `215` | `0.7821` | `0.7753` | `0.9834` | `0.2013` | `0.5323` | `38 / 63` | `11.7s` |
| **`svm_rbf_baseline_ref` (reproduced)** | `215` | `0.7824` | `0.7754` | `0.9845` | `0.2021` | `0.5263` | — | `1.3s` |
| `svm_rbf_reg_nested` (14A) | `215` | `0.7753` | `0.7761` | `0.9464` | `0.1711` | `0.5074` | — | `16.6s` |
| `svm_rbf_pca92_nested` (14A) | `215` | `0.7648` | `0.7750` | `0.9115` | `0.1466` | `0.5016` | — | `11.0s` |
| `svm_rbf_k120_nested` (14A) | `215` | `0.7670` | `0.7754` | `0.9301` | `0.1631` | `0.5270` | — | `7.7s` |
| `logreg_baseline_C1` (14A) | `215` | `0.7452` | `0.7572` | `0.9844` | `0.2393` | `0.5421` | — | `1.2s` |
| `logreg_l2_nested` (14A) | `215` | `0.7411` | `0.7628` | `0.9215` | `0.1804` | `0.5246` | — | `8.5s` |
| `logreg_pca90_nested` (14A) | `215` | `0.7091` | `0.7443` | `0.8240` | **`0.1150`** | `0.4762` | — | `8.0s` |
| `rf_reg_nested` (14A) | `215` | `0.7732` | `0.7611` | `0.9826` | `0.2094` | `0.5217` | — | `38.4s` |
| `hgb_reg_nested` (14A) | `215` | `0.7525` | `0.7438` | `1.0000` | `0.2475` | `0.4732` | — | `214.8s` |
| **`svm_reg_ext243_bal` (14B ★)** | **`243`** | **`0.8119`** | **`0.8036`** | `0.9842` | `0.1723` | **`0.5858`** | **`34 / 54`** | `16.2s` |
| **`svm_reg_ext243_os_sac` (14B)** | `243` | **`0.8127`** | **`0.8077`** | `0.9797` | `0.1670` | `0.5714` | `32 / 62` | `12.8s` |
| `svm_reg_ext243_cap200` (14B) | `243` | `0.8056` | `0.8051` | `0.9741` | `0.1685` | `0.5726` | `32 / 60` | `10.8s` |
| `svm_reg_base215_cap200` (14B) | `215` | `0.7814` | `0.7844` | `0.9545` | `0.1731` | `0.5333` | `33 / 74` | `10.7s` |
| `svm_unweighted_ext243` (14B) | `243` | `0.8045` | `0.7884` | `0.9847` | `0.1802` | `0.5072` | `52 / 40` | `8.1s` |
| **`logreg_l2_ext243` (14B)** | `243` | `0.7866` | `0.8040` | `0.9438` | **`0.1572`** | `0.5625` | `23 / 82` | `8.0s` |
| `rf_reg_ext243` (14B) | `243` | `0.7841` | `0.7746` | `0.9777` | `0.1936` | `0.5185` | `54 / 45` | `41.2s` |
| `hgb_reg_ext243_bal` (14B) | `243` | `0.7819` | `0.7751` | `0.9997` | `0.2178` | `0.4862` | `57 / 43` | `229.4s` |
| `hgb_reg_ext243_unw` (14B) | `243` | `0.7898` | `0.7737` | `1.0000` | `0.2102` | `0.4712` | `65 / 26` | `231.5s` |

---

## 4. Matched-Baseline Per-Class Comparison (`svm_reg_ext243_bal` vs. `svm_rbf_baseline_ref`)

**`9 / 11` classes improved** (including **`drumming_dr`** and **`sing_and_clap_sac`** simultaneously!), with two negligible dips (`< 0.01`):

- `chest_expansion_ce`: `0.7511 → 0.8349` (**`+0.0838`**)
- `body_swing_bs`: `0.7382 → 0.8136` (**`+0.0754`**)
- `sing_and_clap_sac`: `0.5263 → 0.5858` (**`+0.0595`**)
- `arm_swing_as`: `0.8021 → 0.8615` (**`+0.0594`**)
- `maracas_shaking_ms`: `0.8261 → 0.8478` (**`+0.0217`**)
- `maracas_forward_shaking_mfs`: `0.8229 → 0.8377` (**`+0.0148`**)
- `tree_pose_tr`: `0.8898 → 0.9035` (**`+0.0137`**)
- `drumming_dr`: `0.8413 → 0.8533` (**`+0.0120`**)
- `twist_pose_tw`: `0.8534 → 0.8571` (**`+0.0037`**)
- `squat_sq`: `0.7192 → 0.7100` (`−0.0092`)
- `frog_pose_fg`: `0.8356 → 0.8261` (`−0.0095`)

---

## 5. Overfitting Reduction Findings (Stage 14A)

- **Feature audit (`X_summary`, fold 0 train):** `n = 1,693`, `p = 215` (`n/p = 7.87` overall; `5.21` in fold 0 train), **`15` constant mask features**, **`112` highly correlated pairs (`|r| > 0.95`)**, `0` NaN/Inf.
- **Finding:** Pure regularization/PCA on `215` features lowered gaps (`svm_rbf`: `0.2021 → 0.1466`; `logreg`: `0.2393 → 0.1150`) but traded away Macro-F1. **Adding informative coordination/rhythm geometry (`+28` features)** simultaneously **increased Macro-F1 `+0.0295` AND reduced the gap `−0.0298`** (`0.2021 → 0.1723`). `HistGradientBoosting` remained near `1.000` train F1 even with `max_depth=3–4, min_samples_leaf=30–45, l2=5.0`.

---

## 6. Class Imbalance & Weak-Class Diagnostics (Stage 14B)

- **Domain diagnostics (`sac` vs. `dr`):** Nearly identical oblique-view rates (`5.31%` vs `5.87%`) and median lengths (`210` vs `180` frames), **but clear kinematic separation in the new features**:
  - `inter_wrist_dist_mean`: `0.5718` (`sac`) vs `0.4475` (`dr`)
  - `wrist_vy_corr_mean`: `0.5945` (`sac`, more synchronous!) vs `0.4393` (`dr`, more alternating!)
  - `wrist_vx_corr_mean`: `0.3592` (`sac`) vs `0.2689` (`dr`)
- **Imbalance ablation:** `class_weight="balanced"` strongly outperformed unweighted SVM on `sac` (`0.5858` vs `0.5072`). Train-fold-only `oversample_sac_2x` nudged overall Macro-F1 slightly (`0.8127`) and Balanced Acc (`0.8077`) with lower gap (`0.1670`).

---

## 7. Probability Calibration & Selective Abstention (Stage 14C)

All calibration and abstention thresholds were fitted strictly on **inner 4-fold participant-grouped OOF scores** inside outer training folds:

| Candidate | Method | Brier | NLL | ECE (10-bin) | Verdict |
| --- | --- | :---: | :---: | :---: | --- |
| **`rf_reg_ext243`** | Raw | `0.3476` | — | `0.1813` | Under-confident |
| **`rf_reg_ext243`** | **Temperature (`T = 0.60–0.71`)** | **`0.3041`** | **`0.7305`** | **`0.0622`** | **Best calibration (`−65.7%` ECE)** |
| `rf_reg_ext243` | Platt OvR | `0.3697` | — | `0.1679` | Overfit on `N=32` |
| **`logreg_l2_ext243`** | **Raw** | **`0.3238`** | — | **`0.0554`** | Already well calibrated |
| `logreg_l2_ext243` | Temperature (`T = 1.01–1.06`) | `0.3258` | `0.7526` | `0.0641` | Neutral |
| `svm_reg_ext243_bal` | Raw softmax (`decision_function`) | `0.3607` | — | `0.1773` | Poor calibration |
| `svm_reg_ext243_bal` | Temperature (`T = 0.94–1.07`) | `0.3588` | `0.9090` | `0.1713` | Slightly better, still poor |

- **Selective prediction (`rf_reg_ext243` + Temperature, threshold picked on inner-OOF for ~85% target coverage):**
  - Fold 0: `cov=88.6%`, acc **`0.8024 → 0.8402`** (`+3.8%`)
  - Fold 1: `cov=78.6%`, acc **`0.7387 → 0.8337`** (`+9.5%`)
  - Fold 2: `cov=84.6%`, acc **`0.8556 → 0.9136`** (`+5.8%`)

---

## 8. Grouped Stability & Participant-Clustered CIs (Stage 14D)

- **`svm_reg_ext243_bal`:** Macro-F1 `0.8127`, Bal `0.8052`, Gap `0.1684`, `sac` `0.5892`, **95% participant-cluster CI `[0.7516, 0.8535]`**.
- **`rf_reg_ext243`:** Macro-F1 `0.7927`, Bal `0.7780`, Gap `0.2000`, `sac` `0.5158`, 95% CI `[0.7332, 0.8452]`.
- **`logreg_l2_ext243`:** Macro-F1 `0.7866`, Bal `0.8040`, Gap `0.1572`, `sac` `0.5625`, 95% CI `[0.7301, 0.8223]`.
- **`svm_rbf_baseline_ref_215`:** Macro-F1 `0.7822`, Bal `0.7754`, Gap `0.2023`, `sac` `0.5281`, 95% CI `[0.7134, 0.8309]`.
- **Methodological caveat (honesty disclosure):** `sklearn`'s `StratifiedGroupKFold(n_splits=3)` without `shuffle=True` greedily produced identical fold partitions across the 5 subject-order permutations, so reported `±0.0000` std does **not** measure multi-split variance.

---

## 9. Leakage Verification

- **Participant overlap across all `15` checked splits:** **`0`**
- **Session overlap:** **`0`**
- **Duplicate `clip_id` overlap:** **`0`**
- **Exact duplicate `X_summary` rows:** **`0`**
- **Transform fitting:** `VarianceThreshold`, `StandardScaler`, `PCA`, `SelectKBest`, resampling, hyperparameter tuning, temperature/Platt/isotonic calibrators, and abstention thresholds ALL fit strictly inside outer training participants.

---

## 10. MediaPipe Compatibility Status (Stage 15A)

- `tests/test_mediapipe_activity_dataset.py`: **`7/7` passed** (`mediapipe_pose33_activity_v1`, isotropic `(x*W, y*H)`, `visibility ≥ 0.50`, `(64, 83)` seq, pre-decode consent/ID/NaN-FPS rejection).
- Local raw videos across `data/raw/{mmasd,dream,childplay_gaze,ssbd,mmdb_rtn}`: **`0`**.
- **Verdict:** **`BLOCKED`** — awaiting supervisor/IRB decisions (`D-01–D-10`) and consented adult-volunteer recordings.

---

## 11. Live Prediction Integration Status (Stage 15B)

- **`BLOCKED` / Skipped** — No ROMP2D model (`v1`, Task 4, or the new offline `candidate_svm_reg_ext243_romp2d_ONLY.joblib`) was integrated into the live MediaPipe video pipeline.
- Existing server-side fail-closed `video_upload` guard (`HTTP 422`) and disabled diagnostic contract (`model_loaded: false`, `model_version: null`) remain untouched.

---

## 12. Automated Regression Results (Stage 16)

- **Local full `pytest -q --tb=short`:** **`188/188` passed, `0` failed** (`PYTEST_EXIT=0`, 2 upstream deprecation warnings only).
- **Fresh-clone-equivalent simulation (Stage 13A, no `data/` or Task 4 artifacts):** **`187 passed, 1 skipped, 0 failed` (`FRESH_CLONE_PYTEST_EXIT=0`)**.
- **`node --check src\asdinsight\web\static\app.js`:** `NODE_EXIT=0`.
- **`pip check`:** `No broken requirements found.`
- **`GET /api/v1/health`:** HTTP `200`, `model_loaded: false`, `model_version: null`, `ephemeral_only: true`.
- *(Remote GitHub Actions CI has **not** run yet because no push occurred.)*

---

## 13. Artifact Integrity

- **Protected `v1` (`research_model.joblib`):** `855C67CF5DC2457FD3D8CACECBFA8DD068798A9CAA47458F933B2143F782F4B5` (**MATCH**).
- **Task 4 checksums (`research_mmasd_temporal_task4_v1/`):** **`45/45` intact**.
- **New isolated candidate (`artifacts/models/research_mmasd_backend_completion_v1/candidate_svm_reg_ext243_romp2d_ONLY.joblib`):** SHA-256 `e8a202c6d123bf7fe4033229200990d0359fd28507199f4e0ba11be4c790efb7` *(offline ROMP2D only, git-ignored, not integrated into web app)*.

---

## 14. Files Modified and Created in This Program

- **Modified:** `tests/test_temporal_evaluation.py`, `.github/workflows/ci.yml`
- **Created (tracked-eligible):**
  - `src/asdinsight/models/backend_completion_experiments.py`
  - `docs/research/backend_completion_progress.json`
  - `docs/research/asdinsight_backend_completion_report.md`
- **Created (git-ignored local outputs):**
  - `artifacts/models/research_mmasd_backend_completion_v1/baseline_snapshot.json`
  - `artifacts/models/research_mmasd_backend_completion_v1/stages_14abcd_results.json`
  - `artifacts/models/research_mmasd_backend_completion_v1/candidate_svm_reg_ext243_romp2d_ONLY.joblib`

---

## 15. Remaining Scientific Limitations

1. Reused single-site cohort (`N = 32` participants) — no independent external validation cohort.
2. `sing_and_clap_sac` improved to `0.5858` F1 (`+0.0595`), still short of the aspirational `0.65` target.
3. Generalization gap reduced to `0.1684–0.1723` (`svm_reg_ext243_bal`) and `0.1572` (`logreg_l2_ext243`), still slightly above `0.10–0.15`.
4. Unshuffled `StratifiedGroupKFold` prevented true multi-seed split variance estimation in Stage 14D.
5. `ROMP2D` native FPS remains unverified (`25–30 fps` range upstream).
6. SVM decision scores remain poorly calibrated (`ECE 0.1713`), whereas `rf_reg_ext243` + Temperature (`ECE 0.0622`) and `logreg_l2_ext243` (`ECE 0.0554`) provide much better calibrated offline probabilities.
7. Zero real-person MediaPipe data; zero verified ASD-vs-TD diagnostic controls.

---

## 16. Remaining External Prerequisites

- Written supervisor/IRB decisions for **`D-01–D-10`** (`docs/research/task7_supervisor_decision_register.md`).
- Authorized adult-volunteer recordings (`18+`, `1280×720`, `30.00 fps` CFR, audio stripped, unmirrored).
- Independent external cohort for non-exploratory generalization validation.
- Production security/TLS/MFA/DPO review prior to any public hosting.

---

## 17. Proposed Git Commands (Awaiting Approval — NOT Executed)

```powershell
git add .github/workflows/ci.yml README.md configs/pose_activity_v2_experiments.yaml docs/presentation docs/release docs/research docs/research_planning src tests
git status --short  # confirm zero data/, .env, *.sqlite3, or git-ignored artifacts staged
git commit -m "Complete backend hardening, CI fixture decoupling, and offline ROMP2D ML experiments (v0.5.0-demo)"
git tag -a v0.5.0-demo -m "ASDInsight v0.5.0-demo: verified non-diagnostic research prototype baseline"
git push origin main
git push origin v0.5.0-demo
```

---

## 18. Final Backend Readiness Verdict

**Verdict: `BACKEND & CI READY FOR ACADEMIC PROTOTYPE BASELINE (v0.5.0-demo) — LIVE MEDIAPIPE ML & CLINICAL DIAGNOSTICS REMAIN BLOCKED`**

All technically achievable backend, reproducibility, CI decoupling, server-side domain enforcement, overfitting/imbalance/calibration experimentation, and automated verification objectives are complete and verified (`188/188` local tests, `187 passed / 1 skipped` fresh-clone simulation, `v1` SHA-256 intact, `45/45` Task 4 checksums intact, `model_loaded: false`). Offline `MMASD ROMP2D` modeling improved meaningfully (**Macro-F1 `0.7821 → 0.8119`**, **Bal Acc `0.7753 → 0.8036`**, **`sac` F1 `0.5323 → 0.5858`**, **RF Temperature ECE `0.1813 → 0.0622`**) without altering any protected artifact or diagnostic boundary. Stopping cleanly here — ready for your separate instruction before beginning creative frontend redesign or approving Git publication.
