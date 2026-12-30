# Task 22 — Frontend Integration Contract (Backend API Spec)

**Prepared by:** Task 21 Backend Completion  
**Notice:** This contract documents the exact backend APIs for future frontend work (**Task 22**). No frontend redesign was performed in Task 21.

---

## 1. Two Strictly Separate Workflows

- **Workflow A — Offline `MMASD ROMP2D` Motor Activity Research (READY when local artifacts exist):**
  `GET /api/v1/research/models` → `GET /api/v1/research/offline/samples` → `POST /api/v1/research/offline/predict`
- **Workflow B — Live / Uploaded Video Analysis (`MediaPipe Pose 33` — QA & Metrics ONLY):**
  `POST /api/v1/analyze/video/quality-check` → `POST /api/v1/analyze/video` → `GET /api/v1/reports/{analysis_id}` *(activity classification stays **blocked `HTTP 422`**!)*

All authenticated `POST` calls require session cookie **`asdinsight_session`** + CSRF header **`X-CSRF-Token`** (matching cookie `asdinsight_csrf`).

---

## 2. Diagnostic Health Invariant (`GET /api/v1/health`, public)

```json
{
  "status": "ok",
  "app_name": "ASDInsight",
  "model_loaded": false,
  "model_version": null,
  "ephemeral_only": true
}
```
Always render ASD screening/diagnostic model as **Unavailable** — never conflate with Workflow A research models.

---

## 3. Research Model Registry (`GET /api/v1/research/models`, auth required)

Returns `ResearchModelsRegistryResponse`:
- `workflow_a_offline_romp2d_status`: `"ready" | "unavailable"`
- `workflow_b_live_mediapipe_classification_status`: `"unavailable"` *(always until target-domain validation completes)*
- `models[]`: each entry has:
  - `model_id`, `display_name`, `version`, `role`
  - `input_domain`, `feature_schema`, `feature_count`, `required_preprocessing`
  - `availability`: `"ready" | "artifact_missing" | "integrity_failed" | "benchmark_only" | "unavailable"`
  - `supports_offline_predict`, `calibrated`, `calibration_method`
  - `mediapipe_compatible`, `romp2d_offline_only`, `checksum_verified`, `artifact_sha256_prefix`
  - `classes` (`11` MMASD tokens), `evaluation_metrics`, `limitations`

**Recommended UI badge mapping:**
- `ready` + `calibrated=false` → *"Offline ROMP2D — Uncalibrated SVM Margin"*
- `ready` + `calibrated=true` → *"Offline ROMP2D — Calibrated Probability (T=0.6387)"*
- `artifact_missing` → *"Local Artifact Not Installed (Fresh Clone)"*
- `benchmark_only` → *"Representation Benchmark Only"*
- `unavailable` (`mediapipe_live_video_classifier`) → *"Blocked — Target-Domain Data Required"*

---

## 4. Opaque Offline Sample List (`GET /api/v1/research/offline/samples?per_class=2`, auth required)

Returns `OfflineSampleListResponse`:
- `available`: `boolean`
- `status`: `"ready" | "dataset_unavailable" | "malformed"`
- `total_dataset_clips`, `returned_count`
- `samples[]`: `{ sample_token, dataset_reference_label, display_label, raw_num_frames, is_oblique_view, valid_joint_ratio, compatible_model_ids, source_domain }`
- **Privacy guarantee:** Zero raw participant IDs, session IDs, clip filenames, or server paths.

---

## 5. Offline Research Prediction (`POST /api/v1/research/offline/predict`, auth + CSRF required)

**Request body (`OfflineResearchPredictionRequest`):**
```json
{
  "model_id": "task18_targeted_sac_disc_svm",
  "sample_token": "smp_xxxxxxxxxxxx",
  "abstention_threshold": 0.55
}
```
*(Or supply `"source_domain": "romp2d_smpl24"` + `"romp2d_coords_15x2": [[[x,y], ...], ...]` instead of `sample_token`.)*

**Response body (`OfflineResearchPredictionResponse`):**
- `predicted_class`, `predicted_label`, `dataset_reference_label` *(null for custom JSON)*
- `score_type`: `"svm_decision_margin_uncalibrated"` **or** `"temperature_scaled_probability"`
- `calibrated`: `boolean`
- `temperature_T`: `number | null` *(e.g. `0.6387` for RF)*
- `top_probability`: `number | null` *(null for SVM! Never label SVM margin as `%` confidence!)*
- `top_margin_gap`: `number | null` *(SVM only)*
- `abstained`: `boolean`, `abstention_threshold`: `number | null`
- `uncertainty_status`: machine-readable string
- `class_scores[]`: sorted descending `{ class_name, display_label, score }`
- `input_quality`: `{ raw_num_frames, valid_joint_ratio, is_oblique_view, feature_count_expected, feature_count_finite, warnings[] }`
- `provenance`: `{ model_id, model_version, feature_schema, input_domain, input_source, artifact_sha256_prefix, checksum_verified, non_diagnostic, romp2d_offline_only, mediapipe_compatible, dataset_source }`
- `limitations[]`, `disclaimer`

**HTTP Error States to Handle:**
- `401` → Session missing/expired → redirect to login
- `403` → Missing/invalid CSRF token or cross-user `analysis_id`
- `404` → Unknown `model_id` or `sample_token`
- `422` → Incompatible domain (`video_upload` / `mediapipe_pose33`), unsupported model (`common102` / `mediapipe_live_video_classifier` / legacy `v1`), or malformed skeleton input
- `503` → Optional local artifact/dataset absent or checksum verification failed

---

## 6. Model Evaluation & Video Analysis Endpoints (Unchanged)

- `GET /api/v1/research/activity/status` · `GET /api/v1/research/activity/evaluation` *(legacy v1 27-feature workflow)*
- `GET /api/v1/research/temporal-evaluation` *(Task 4 6-model benchmark)*
- `GET /api/v1/research/final-validation` *(Task 17 5-partition validation & calibration)*
- `POST /api/v1/analyze/video/quality-check` · `POST /api/v1/analyze/video` · `GET /api/v1/reports` · `GET /api/v1/reports/{analysis_id}/{pdf|html|json}`
