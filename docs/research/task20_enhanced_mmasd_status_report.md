# Task 20 — Enhanced-MMASD (MMASD+) Access, Schema Compatibility & Status Report

**Date:** `2026-12-31`  
**Repository:** `ASDInsight` (`main` @ `8e2da6f518d6f213c7a482dcf4d1f0a857eac73b`)  
**Status:** **`PHASE 1 COMPLETE · PHASES 2–6 REAL-DATA EXECUTION BLOCKED ON LICENSE & SCHEMA VERIFICATION`**

> **Non-Diagnostic & Data-Governance Notice:** Zero Enhanced-MMASD data and zero raw children's RGB videos were downloaded. No synthetic data was used for training. `GET /api/v1/health` (`model_loaded: false`, `model_version: null`, `ephemeral_only: true`) and server-side `HTTP 422` (`ROMP2D ≠ MediaPipe`) protection remain strictly intact.

---

## 1. Enhanced-MMASD Access, License & Governance Findings (Phase 1)

Inspected official public sources (read-only):
- **Repository:** https://github.com/pavanravva/Enhanced-MMASD (`default_branch: main`, updated `2026-08-11`)
- **Paper:** https://arxiv.org/abs/2408.15077 (*"MMASD+: A Novel Dataset for Privacy-Preserving Behavior Analysis of Children with Autism Spectrum Disorder"*, Ravva, Kiafar, Kullu, Li, Bhat, Barmaki)
- **Upstream Original MMASD:** https://github.com/Li-Jicheng/MMASD-A-Multimodal-Dataset-for-Autism-Intervention-Analysis (`Apache-2.0` software `LICENSE`, no separate human-subject DUA)

### Verified Findings & Blockers
1. **Missing Dataset / Repository License (PRIMARY BLOCKER):**
   - `pavanravva/Enhanced-MMASD` has **NO root `LICENSE` file** (`license: null`, HTTP `404` on `/main/LICENSE`).
   - The `CC BY 4.0` license displayed on `arXiv:2408.15077` governs the **article**, **NOT** automatically the human-subject Google Drive dataset (`1_riwTPPj4UxNqEGdyXqpXzjU7EhlC8N1`).
   - No explicit model-redistribution or derived-feature license is published in the repository README or `Sample_Data/readme` (1 byte, empty).
2. **Schema Discrepancy (`input_size = 75`, NOT MediaPipe Pose 33):**
   - `Code/lstm.py`, `Code/proposed_model.py`, and `Code/lstm_3d_cnn.py` **all declare `input_size = 75`** — **NOT** standard MediaPipe Pose 33 (`33 × 3 = 99` or `33 × 4 = 132`).
   - CSV files contain `Unnamed: 0`, `75` coordinate columns, **`ASD_Label`** *(diagnostic column — MUST be dropped!)*, and **`Action_Label`**.
   - **Coordinate space unverified** (image-normalized vs. pixel vs. world-metric 3D cannot be proven without inspecting an authorized CSV header).
3. **Conflicting Upstream Label Maps & Silent Fallback Bug:**
   - `Code/proposed_model.py` (`action_to_label`): `0:Arm, 1:bs, 2:ce, 3:dr, 4:fg, 5:mfs, 6:ms, 7:sq, 8:tw, 9:sac, 10:tr` — and silently falls back unknown prefixes to `0` (`action_to_label.get(video_action, 0)`).
   - `Code/lstm.py` (`target_names`): `0:Arm_Swing, 1:Body_pose, 2:Drumming, 3:Frog_Pose, 4:Marcas_Forward, 5:Marcas_Shaking, 6:Sing_Clap, 7:Squat_Pose, 8:Tree_Pose, 9:Twist_Pose, 10:chest_expansion`.
4. **Published Baseline Data Leakage:**
   - `Code/lstm.py` uses **`torch.utils.data.random_split` (80/10/10 clip-level random split)** — NOT participant-grouped splitting! Therefore, the published `0.81–0.989` accuracy/F1 claims cannot be compared directly to ASDInsight's strict participant-grouped Macro-F1.
5. **Exact Class-Count Reconciliation (`1,315` vs. `1,693` local `ROMP2D`):**

| MMASD Class | Local `ROMP2D` | `Enhanced-MMASD` Table 1 | `Δ` |
| --- | :---: | :---: | :---: |
| `arm_swing_as` | `105` | `105` | `0` |
| `body_swing_bs` | `119` | `119` | `0` |
| `chest_expansion_ce` | `114` | `114` | `0` |
| **`drumming_dr`** | **`545`** | **`168`** | **`−377`** |
| `frog_pose_fg` | `113` | `113` | `0` |
| `maracas_forward_shaking_mfs` | `103` | `103` | `0` |
| `maracas_shaking_ms` | `130` | `130` | `0` |
| `sing_and_clap_sac` | `113` | `113` | `0` |
| `squat_sq` | `102` | `101` | `−1` |
| `tree_pose_tr` | `129` | `129` | `0` |
| `twist_pose_tw` | `120` | `120` | `0` |
| **Total** | **`1,693`** | **`1,315`** | **`−378`** |

- **`9/11` classes match to the exact clip!** `drumming_dr` accounts for `377/378` (`99.7%`) of the total difference, confirming Enhanced-MMASD is the **same underlying 32-child MMASD cohort** (NOT independent external validation).
- **Public sample archive available (NOT downloaded):** `Sample_Data/3D-Skeleton-Data.zip` (`6,441,855` bytes ≈ `6.14 MB`).

---

## 2. Fail-Closed Adapter Implemented (Phase 2 Contract Only)

Created isolated `src/asdinsight/data/enhanced_mmasd_adapter.py` and synthetic contract suite `tests/test_enhanced_mmasd_adapter.py`:
- `license_authorized=False` default gate — refuses ingestion until data-use permission is confirmed.
- `coordinate_space="unknown_75d_csv"` fail-closed guard — refuses unverified `75`-col CSVs when `schema_verified=False`.
- Mandatory stripping of `ASD_Label` / diagnostic columns (`_FORBIDDEN_DIAGNOSTIC_COLS`).
- Explicit `label_scheme` (`proposed_model_py` vs. `lstm_py_alpha` vs. `explicit_prefix`) with zero silent fallback to class `0`.
- `Unnamed: 0` dropping, `NaN`/non-finite masking, SHA-256 duplicate detection, basename-only rejection errors, and `match_enhanced_mmasd_to_romp2d()` clip-stem matcher.

---

## 3. Phases 3–6 Status (Not Executed — Blocked Honestly)

- **Phase 3 (Paired Cross-Domain Evaluation):** **BLOCKED** (no authorized Enhanced-MMASD CSV files on disk).
- **Phase 4 (MediaPipe-Native Model Training):** **BLOCKED** (no authorized target-domain data; zero synthetic training performed).
- **Phase 5 (Weak-Class / Generalization Study):** **BLOCKED** (no real MediaPipe data).
- **Phase 6 (Target-Domain Calibration & Artifact):** **BLOCKED** (Task 17 RF calibration NOT reused for MediaPipe).

---

## 4. External Actions Required to Unblock Phases 2–6

1. **Author/Supervisor Data-Use Confirmation:** Confirm in writing with the `MMASD+` authors (or supervisor/ethics review) whether non-commercial academic training and local evaluation on `Enhanced-MMASD` skeleton CSVs are permitted (since no GitHub root `LICENSE` exists).
2. **Authorize Sample Inspection:** Explicitly approve downloading `Sample_Data/3D-Skeleton-Data.zip` (`6.14 MB`, skeleton CSVs only — no RGB videos) into git-ignored `data/raw/enhanced_mmasd_sample/` so we can empirically inspect exact column headers (`75` cols vs. MediaPipe `33`), coordinate units, visibility fields, and filename `subject_id`/`session_id` match rate against local `ROMP_2D_Coordinates.zip`.
3. **Parallel Independent Real-Video Path:** Resolve `D-01–D-10` in `docs/research/task7_supervisor_decision_register.md` for consented adult-volunteer RGB validation.

---

## 5. Automated Verification & Protected Artifact Integrity

- **Focused `tests/test_enhanced_mmasd_adapter.py`:** **`4/4` passed** in `2.73s` (`FOCUSED_EXIT=0`).
- **Full `pytest` suite:** **`201/201` passed**, `0` failed (`FULL_EXIT=0`; `2` pre-existing `fastapi`/`starlette` deprecation warnings).
- **`pip check`:** `No broken requirements found.` | **`node --check src\asdinsight\web\static\app.js`:** `NODE_EXIT=0`.
- **JSON validity (`backend_completion_progress.json`):** `True` (Stage `"20"` present).
- **Protected hashes:** `v1` **`MATCH`** (`855C67CF5DC2457FD3D8CACECBFA8DD068798A9CAA47458F933B2143F782F4B5`) | Task 4 **`45/45`** | Stage 14D **`MATCH`** | Task 17 **`4/4`** | Task 18 **`2/2`** | Task 19 **`1/1`**.
- **`GET /api/v1/health`:** HTTP **`200`** (`model_loaded: False`, `model_version: None`, `ephemeral_only: True`).

---

## 6. Files Created/Modified & Proposed Git Checkpoint (NOT Executed)

- **Created:**
  - `src/asdinsight/data/enhanced_mmasd_adapter.py`
  - `tests/test_enhanced_mmasd_adapter.py`
  - `docs/research/task20_enhanced_mmasd_status_report.md`
- **Modified:**
  - `docs/research/backend_completion_progress.json` (Stage `"20"` added)

```powershell
git add src/asdinsight/data/enhanced_mmasd_adapter.py tests/test_enhanced_mmasd_adapter.py docs/research/task20_enhanced_mmasd_status_report.md docs/research/backend_completion_progress.json
git commit -m "feat: add fail-closed Enhanced-MMASD CSV contract and Task 20 license/schema status report"
git push origin main
```

*(Stopped cleanly after Task 20 — no automatic commit/push and no Task 21 started.)*
