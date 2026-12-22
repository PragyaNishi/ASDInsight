# ASDInsight — MediaPipe Landmark Extraction Validation Protocol

**Status:** Real-person verification is **PENDING** (current automated tests verify synthetic/blank frames and mocked backends only).

> **Clinical Scope Notice:** Testing MediaPipe landmark extraction on a consenting adult volunteer validates **technical pipeline reliability only** (decoding, coordinate normalization, schema integrity, and CPU latency). It does **not** validate ASD-related behavioural indicators or clinical screening accuracy.

---

## 1. Ethics & Consent Requirements

- Use **only** an authorized test clip with documented informed consent (e.g., an adult volunteer performing neutral head turns, arm waving, and pointing).
- Do **not** download, store, or process identifiable children's videos without institutional approval, verified guardian consent, and data-use agreement compliance.
- Store any test clip strictly outside Git (e.g., temporary local path) and delete immediately after verification.

## 2. Technical Verification Procedure

1. Run inside the project virtual environment (`.venv`, Python `3.10.7`):
   ```powershell
   .\.venv\Scripts\python.exe -c "
   import time
   from pathlib import Path
   from asdinsight.config import load_app_config
   from asdinsight.landmarks.extractor import extract_landmarks_from_video

   cfg = load_app_config()
   t0 = time.perf_counter()
   outcome, qa, ext = extract_landmarks_from_video(Path(r'C:\path\to\authorized_adult_test.mp4'), config=cfg)
   dt = time.perf_counter() - t0
   print(f'ok={ext.success} elapsed={dt:.2f}s frames={ext.total_frames} fps_proc={ext.total_frames/max(dt,1e-6):.1f}')
   print(f'coverage: subj={ext.subject_coverage_ratio:.2f} face={ext.face_coverage_ratio:.2f} pose={ext.pose_coverage_ratio:.2f}')
   print(f'hands: L={ext.frames_with_left_hand} R={ext.frames_with_right_hand} qa_passed={qa.passed}')
   print('warnings:', ext.warnings)
   "
   ```
2. Delete the local test video immediately after inspecting the printed diagnostics.
3. Also verify through the authenticated web endpoint (`POST /api/v1/analyze/video`) and confirm `privacy.raw_media_deleted == True` and `tmp/` contains zero leftover video directories.

## 3. Pass / Fail Criteria (Technical Only)

| Criterion | Expected |
|---|---|
| No crash / native resource leak | Completes cleanly, `VideoCapture` and MediaPipe graphs closed. |
| Schema & coordinate validity | `LandmarkExtractionResult` validates; all coordinates finite; confidences in `[0.0, 1.0]`. |
| Coverage reporting | Reports honest `face`, `pose`, `left_hand`, `right_hand` ratios and warnings when occluded. |
| Single-person frontal clip | Reasonable face & pose coverage (`>= 0.55` pose, `>= 0.45` face) under normal lighting. |
| Multi-person scene | Document any adult/caregiver pose or hand swapping (known limitation of independent MediaPipe Solutions graphs). |
| Ephemeral cleanup | Zero raw media files remain in `tmp/` after completion or error. |

## 4. Known Limitations

- `MediaPipeSolutionsBackend` runs `FaceMesh`, `Pose`, and `Hands` independently rather than unified `Holistic`; multi-person tracking currently tracks faces only.
- Handedness labels can mirror between front-facing and rear-facing cameras.
- Real-person verification on both adult technical samples and properly consented pediatric cohorts remains **pending**.
