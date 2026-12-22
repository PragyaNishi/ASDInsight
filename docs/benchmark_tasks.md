# Experiment C — Independent Benchmark Tasks (ChildPlay_Gaze & SSBD)

> **Research Governance Rule:** Neither `ChildPlay_Gaze` nor `SSBD` may be merged with `MMASD` or `DREAM` labels, and neither dataset supports ASD-versus-TD clinical diagnostic classification.

## 1. ChildPlay_Gaze — Independent Gaze-Direction Benchmark

- **Local Status:** `metadata_only` (`414` files recursively, `401` clip CSVs, `0` local RGB video files).
- **Available Labels:** Frame-level 2D head bounding boxes and gaze target classes (`inside_visible`, `outside_frame`, `gaze_shift`).
- **Valid Research Use (once authorized videos are available):**
  - Benchmark `features/gaze.py` head-orientation/gaze-cone agreement against human-annotated gaze targets.
  - Evaluate gaze-shift detection rate independently of any ASD screening claim.
- **Constraints:**
  - Uses source YouTube `video_id` as a grouping proxy (not verified unique participant identity).
  - Contains **no** clinical ASD diagnostic labels.

## 2. SSBD — Independent Repetitive-Behaviour Benchmark

- **Local Status:** `metadata_only` (`80` files recursively, `133` XML behavior-interval records across `75` video-ID proxies, `0` local RGB video files).
- **Available Labels:** Event start/end timestamps, repetitive behavior categories (`armflapping`, `headbanging`, `spinning`), intensity, and body part.
- **Valid Research Use (once authorized videos are available):**
  - Benchmark `features/repetitive_movement.py` FFT spectral peak ratio and autocorrelation periodicity detection against annotated repetitive-behavior intervals vs. non-behavior segments within the same video corpus.
- **Constraints:**
  - Video-level IDs are proxies; cross-video child identity is unknown.
  - Contains **no** verified ASD vs. TD diagnosis or ADOS ground truth.
