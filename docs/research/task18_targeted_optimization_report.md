# Task 18 — Targeted Overfitting Reduction & Sing-and-Clap Discrimination Report

**Date:** `2026-12-31`  
**Repository:** `ASDInsight` (`main` @ `34ca8ec1660820a2a135fe5c6feb24c725ec5f0a`)  
**Dataset:** Offline `MMASD ROMP2D` (`1,693` clips, `32` participants, `11` classes; `11` participants perform `sing_and_clap_sac`, `21` perform `drumming_dr`)  
**Artifact Directory:** `artifacts/models/research_mmasd_targeted_optimization_v1/` (`2/2` checksums verified, git-ignored)

> **Non-Diagnostic & Domain Boundary Notice:** Strictly offline, exploratory, non-diagnostic `MMASD ROMP2D` research only. Live `MediaPipe` video prediction remains blocked server-side (`HTTP 422`), and `GET /api/v1/health` preserves `model_loaded: false`, `model_version: null`, `ephemeral_only: true`.

---

## 1. Root-Cause Analysis of Weak `sing_and_clap_sac` Recognition

1. **Over-aggressive class weighting & oversampling drove `dr→sac` false positives:**
   - Verified Task 17 metrics: `task4_svm_rbf_baseline` (`sac`: `P=0.5703, R=0.5858, F1=0.5770, d→s=47.6`) vs. `svm_reg_ext243_bal` (`sac`: `P=0.4827, R=0.5965, F1=0.5307, d→s=71.4`) vs. `svm_reg_ext243_os_sac` (`sac`: `P=0.4982, R=0.6071, F1=0.5442, d→s=67.8`).
   - Full `class_weight="balanced"` creates a `~4.8:1` penalty ratio (`dr=545` vs. `sac=113`), pushing the RBF boundary deep into `drumming_dr` and collapsing `sac` **precision**.
2. **Severe participant sparsity in `sac`:** Only **`11 / 32` participants** perform `sing_and_clap_sac` (vs. `21 / 32` for `drumming_dr`), leaving only `3–4` unseen `sac` participants per validation fold.
3. **Missing landmarks are NOT the cause:** Wrist landmark validity was **`1.0000`** for both `sac` and `dr`.
4. **Unused genuine ROMP2D kinematic discriminators identified:**
   - `elbow_angle_mean (L+R)/2`: **`sac = 0.5242`** (`~94°`, bent elbows) vs. **`dr = 0.6046`** (`~109°`, more extended arms)
   - `inter_wrist_vel_std` (clap-pulse speed variance): **`sac = 0.1149`** vs. **`dr = 0.0810`** (`+42%`)
   - `inter_wrist_zcr_clap_pulse` (open/close cycles): **`sac = 0.3047`** vs. **`dr = 0.2597`** (`+17%`)
   - `wrist_dist_to_head_y`: `sac = 0.7939 ± 0.132` vs. `dr = 0.8425 ± 0.202`

---

## 2. Predeclared Experiments Performed (`8` Distinct 3-Fold Grouped Partitions)

- **Controlled Task 17 partitions (`CTRL-5`):** seeds `[11, 29, 47, 73, 101]`
- **New sensitivity partitions (`SENS-3`):** seeds `[131, 179, 211]`
- **Mean pairwise Jaccard distance across all 8 partitions:** **`0.7029`** (`0` participant/session/clip overlap, all `11` classes in every fold).
- **12 genuine refinement features (`243 → 255`):** `wrist_dist_to_{head,hip}_y_{mean,std}`, `wrist_above_sh_frac`, `inter_wrist_dist_range`, `inter_wrist_vel_std`, `inter_wrist_zcr_clap_pulse`, `inter_wrist_crest_factor`, `elbow_angle_lr_{mean,std,asym_mean}` — zero fabricated landmarks or modalities.
- **Tempered class weights:** `w_c = (N / (K · n_c))^power` (`power = 0.5` = sqrt inverse-frequency; tuned `∈ {0.35, 0.5, 0.7}` strictly inside inner 3-fold `StratifiedGroupKFold` for `targeted_combined_svm`).

---

## 3. Before-vs-After Performance (`CTRL-5` Task 17 Partitions & `ALL-8`)

| Candidate | Dims | `CTRL-5` Macro-F1 | Bal. Acc | W-F1 | Acc | Train F1 | Gap | `sac` P / R / F1 | `dr` P / R / F1 | `s→d / d→s` | `ALL-8` Macro-F1 | `ALL-8` `d→s` | Fit |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `task4_svm_rbf_baseline` | `200` | `0.7625±0.0128` | `0.7553` | `0.7813` | `0.7816` | `0.9827` | `0.2202±0.0142` | `.570/.586/.577` | `.811/.852/.831` | `39.0 / 47.6` | `0.7631±0.0149` | `48.9` | `0.15s` |
| `task17_svm_reg_ext243_bal` | `228` | `0.7860±0.0150` | `0.7839` | `0.7934` | `0.7910` | `0.9694` | `0.1834±0.0118` | `.483/.597/.531` | `.818/.806/.811` | `38.4 / 71.4` | `0.7843±0.0149` | `72.1` | `0.21s` |
| `task17_svm_reg_ext243_os_sac` | `228` | `0.7883±0.0103` | **`0.7857`** | `0.7972` | `0.7949` | `0.9700` | `0.1816±0.0122` | `.498/.607/.544` | `.823/.816/.819` | `35.8 / 67.8` | `0.7861±0.0125` | `68.5` | `0.21s` |
| `targeted_reg_svm_pruned` *(RobustScaler + `|r|>0.95`)* | `141.9` | `0.7600±0.0080` | `0.7593` | `0.7714` | `0.7687` | `0.9570` | `0.1970±0.0156` | `.433/.561/.488` | `.809/.788/.798` | `39.4 / 77.6` | `0.7594±0.0105` | `83.0` | `0.24s` |
| **`targeted_sac_disc_svm` ★** *(255 + `p=0.5`)* | **`240`** | **`0.7957±0.0076`** | `0.7812` | **`0.8092`** | **`0.8110`** | `0.9765` | `0.1808±0.0088` | **`.607/.504/.550`** | `.802/.893/.845` | **`50.0 / 36.6`** | **`0.7969±0.0105`** | **`35.1`** | **`0.14s`** |
| **`targeted_combined_svm`** *(pruned 153 + tuned `p`)* | `153.3` | `0.7947±0.0049` | `0.7816` | `0.8074` | `0.8085` | `0.9731` | **`0.1784±0.0160`** | `.589/.524/.552` | `.804/.882/.841` | `47.6 / 41.0` | `0.7956±0.0126` | `40.0` | `0.19s` |

- **Participant-level accuracy (`CTRL-5`, `N=32`):** `targeted_sac_disc_svm` achieved **`0.7971 ± 0.1646`** (up from `0.7682` baseline and `0.7780` Task 17 `os_sac`).
- **Sensitivity check (`SENS-3`, brand-new unseen seeds `[131, 179, 211]`):**
  - `targeted_sac_disc_svm`: **`0.7990 ± 0.0139`**, **`d→s = 32.7`** (vs. Task 17 `0.7823`, `d→s = 69.7`)
  - `targeted_combined_svm`: **`0.7970 ± 0.0194`**, **Gap `0.1654`**, **`d→s = 38.3`**

---

## 4. Statistical Uncertainty (Paired Participant-Clustered Bootstrap, `B=1,000`)

| Candidate | `Δ Macro-F1` vs. Task 4 `[95% CI]` (`P>0`) | `Δ Macro-F1` vs. Task 17 `os_sac` `[95% CI]` (`P>0`) | `Δ sac F1` vs. Task 17 `[95% CI]` |
| --- | :---: | :---: | :---: |
| **`targeted_sac_disc_svm` ★** | **`+0.0344`** `[+0.0226, +0.0457]` (`1.000`) | **`+0.0080`** **`[+0.0001, +0.0157]`** (`0.976`) | `+0.0084` `[−0.0400, +0.0677]` |
| `targeted_combined_svm` | **`+0.0334`** `[+0.0192, +0.0479]` (`1.000`) | `+0.0070` `[−0.0037, +0.0170]` (`0.888`) | `+0.0097` `[−0.0554, +0.0759]` |
| `targeted_reg_svm_pruned` | `−0.0016` `[−0.0213, +0.0184]` (`0.423`) | `−0.0280` `[−0.0429, −0.0135]` (`0.000`) | `−0.0563` `[−0.0880, −0.0250]` |

---

## 5. Final Candidate Recommendation

- **Recommended offline `ROMP2D` classification candidate:** **`targeted_sac_disc_svm`** (`255` features, `VarianceThreshold(0.0)` → `StandardScaler` → `SVC(rbf)` with **sqrt tempered class weights `power=0.5`** and nested `C/gamma`).
  - **Met predeclared acceptance criteria:** Beat Task 17 `os_sac` in **both** Macro-F1 (`0.7883 → 0.7957`, paired CI strictly `> 0`, `P=0.976`) AND **`dr→sac` false positives (`67.8 → 36.6`, `−46.0%` on `CTRL-5`; `68.5 → 35.1`, `−48.7%` on `ALL-8`)**, while cutting fit time to `0.14s` and confirming identically strong gains on the 3 new sensitivity partitions (`0.7990`).
  - **Calibration pairing:** Remember SVM decision scores are **not** calibrated; retain Task 17's **`rf_reg_ext243` + Temperature Scaling** (`ECE 0.0419`, `Brier 0.3076`) whenever calibrated offline probabilities or selective abstention are required.
- **Negative finding documented honestly:** `RobustScaler` + `|r|>0.95` pruning **with** full `balanced` weights (`targeted_reg_svm_pruned`) hurt performance significantly (`0.7600`, `d→s=77.6`). Pure pruning works *only* when paired with tempered class weights (`targeted_combined_svm`, `0.7947`, `153.3` dims, Gap `0.1784` / `0.1654` on `SENS-3`).
- **Saved isolated artifact (git-ignored, NOT wired into live video):** `artifacts/models/research_mmasd_targeted_optimization_v1/fullcohort_targeted_sac_disc_svm_romp2d_ONLY.joblib` (distinct from eval-fold models).

---

## 6. Remaining Limitations (Aspirational Targets Honestly Assessed)

- **Generalization gap:** Reduced from `0.2202` (Task 4) → `0.1808 ± 0.0088` (`CTRL-5`; `0.1735` for `targeted_combined_svm` on `ALL-8`), still slightly above the aspirational `0.10–0.15` target due to `N=32` participants.
- **`sing_and_clap_sac` F1:** `dr→sac` false positives were nearly halved (`68.5 → 35.1`) and precision jumped **`0.498 → 0.607`**, **but** recall shifted down (`0.607 → 0.504`, `s→d: 35.8 → 50.0`), leaving `sac` F1 at `0.5502` (`ALL-8: 0.5527`) — still below the aspirational `0.65` target without finger/hand-shape or audio cues.
- **External validation / live MediaPipe / ASD-vs-TD:** Still **BLOCKED** pending `D-01–D-10` ethics approvals, authorized adult-volunteer RGB footage, and independent external cohorts.

---

## 7. Automated Verification & Protected Artifact Integrity

- **Focused `tests/test_task18_optimization.py`:** **`3/3` passed** (`FOCUSED_EXIT=0`).
- **Full `pytest` suite:** **`192/192` passed**, `0` failed (`FULL_EXIT=0`; 2 pre-existing deprecation warnings from `fastapi`/`starlette`).
- **`pip check`:** `No broken requirements found.`
- **`node --check src\asdinsight\web\static\app.js`:** `NODE_EXIT=0`.
- **Protected `v1` SHA-256:** **`MATCH`** (`855C67CF5DC2457FD3D8CACECBFA8DD068798A9CAA47458F933B2143F782F4B5`).
- **Task 4 checksums:** **`45/45` intact**.
- **Stage 14D candidate SHA-256:** **`MATCH`** (`e8a202c6d123bf7fe4033229200990d0359fd28507199f4e0ba11be4c790efb7`).
- **Task 17 checksums:** **`4/4` intact**.
- **Task 18 checksums:** **`2/2` intact**.
- **`GET /api/v1/health`:** HTTP **`200`**, `model_loaded: false`, `model_version: null`, `ephemeral_only: true`.

---

## 8. Files Created/Modified & Recommended Git Checkpoint (NOT Executed)

- **Created:**
  - `src/asdinsight/models/task18_targeted_optimization.py`
  - `tests/test_task18_optimization.py`
  - `docs/research/task18_targeted_optimization_report.md`
- **Modified:**
  - `docs/research/backend_completion_progress.json`
- **Git-ignored outputs:** `artifacts/models/research_mmasd_targeted_optimization_v1/`
- **Recommended Git commands (awaiting approval):**
  ```powershell
  git add src/asdinsight/models/task18_targeted_optimization.py tests/test_task18_optimization.py docs/research/task18_targeted_optimization_report.md docs/research/backend_completion_progress.json
  git commit -m "feat: targeted SVM optimization cutting dr-to-sac false positives across 8 grouped partitions"
  git push origin main
  ```
*(Stopping cleanly after Task 18 — no Task 19 or frontend redesign started.)*
