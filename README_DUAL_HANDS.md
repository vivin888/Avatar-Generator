# Dual-Hand Detection & Symmetry Module (V8)

## Overview
This module detects whether a sign is **one-handed (`single`)** or **two-handed** and classifies bimanual symmetry into **`hamsymmlr`** (mirror/symmetric) or **`hamparbegin`** (asymmetric / base-hand reference).

### Key Improvements (V8)
- **Deduplicated Simultaneous 2-Hand Detection (`min_hand_detection_confidence=0.25`):** Filters out duplicate detections on the same hand (wrist distance `< 0.04`) and counts genuine simultaneous 2-hand frames (`n_frames_two >= 2` and `two_ratio >= 0.10`).
- **75th-Percentile Secondary Elevation (`p75_elev >= 0.12`):** Replaces `mean(left_elev) > 0.30` so waist/stomach-level non-dominant hands and signs with resting edges are still detected accurately.
- **Trajectory Correlation & Variance-Ratio Symmetry:** Uses vertical displacement correlation (`y_corr < 0.15`) and hand variance ratio (`var_ratio < 0.20`) to separate `hamparbegin` from `hamsymmlr`.

---

## Included Files
- `evaluate_two_hand.py` — Standalone two-hand & symmetry evaluator (supports `--video-dir`, `--limit`, `--csv`)
- `heuristics/dual_hand_classifier.py` — Bimanual trajectory correlation & symmetry classifier
- `heuristics/shared_landmarks.py` — Shared MediaPipe landmark utilities
- `pipeline_engine/local_hamer_pipeline.py` — Full pipeline integrating the updated V8 2-hand & symmetry logic
- `weights/hand_landmarker.task` — MediaPipe HandLandmarker model
- `evaluation/ground_truth.csv` — Combined 5-language HamNoSys ground truth (4,543 rows)

---

## Prerequisites
```bash
pip install numpy pandas opencv-python mediapipe
```

## How to Run Dual-Hand Evaluation
Place your `.mp4` videos in `evaluation/sample_videos/` (or under `videos/<lang>_videos/`) and run from the repository root:

```bash
# Default (evaluates videos in evaluation/sample_videos/)
python evaluate_two_hand.py

# Evaluate each sign language dataset (first 200 videos)
python evaluate_two_hand.py --video-dir videos/dgs_videos --limit 200
python evaluate_two_hand.py --video-dir videos/bsl_videos --limit 200
python evaluate_two_hand.py --video-dir videos/gsl_videos --limit 200
python evaluate_two_hand.py --video-dir videos/lsf_videos --limit 200
python evaluate_two_hand.py --video-dir videos/isl_videos --limit 200
```
