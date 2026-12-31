# Movement Recognition Module (V8 Attention-BiGRU)

## Overview
This module classifies 3D sign language hand trajectories into **19 HamNoSys movement classes** using an **18-D Spatiotemporal Attention-BiGRU (`AttentionBiGRU_V6`)** paired with **Neuro-Symbolic Kinematic Fusion** and **5-view Test-Time Augmentation (TTA)**.

### Key Improvements (V8)
- **Temporal Tracking (`RunningMode.VIDEO`):** Tracks hands continuously across frames with monotonic timestamps instead of static per-frame detection.
- **Hand-Swap & Spike Masking + PCHIP Interpolation:** Masks handedness swaps/glitches and fills gaps with shape-preserving PCHIP curves so circular/curved signs retain their geometry.
- **Savitzky-Golay Smoothing + Adaptive Resting-Baseline Trimming:** Removes tracking jitter and slices out idle lap-raise/drop edges (`[s_idx:e_idx]`).
- **Scale-Floor Normalization (`0.10`):** Prevents stationary tremors (`hamnomotion`) from being scaled up to `[-1, 1]`.
- **Multilingual Training & 5-View TTA:** Trained across DGS, BSL, GSL, and LSF with `WeightedRandomSampler`, kinematic augmentation, and 25% Z-channel dropout (`weights/v8_movement_attention_bigru-augmented.pth`).

---

## Included Files
- `evaluate_movement.py` — Standalone movement evaluator (supports `--video-dir`, `--limit`, `--weights`, `--csv`)
- `evaluate_isl_movement.py` / `evaluate_polish_movement.py` — Dataset-specific wrappers
- `pipeline_engine/local_hamer_pipeline.py` — Core `AttentionBiGRU_V6`, TTA, and Neuro-Symbolic Fusion engine
- `heuristics/movement_model1.py`, `movement_model2.py`, `temporal_utils.py` — Auxiliary movement heuristics
- `notebooks/retrain_movement_v8.ipynb` & `notebooks/retrain_movement_v8_multilingual.ipynb` — Kaggle retraining notebooks
- `weights/v8_movement_attention_bigru-augmented.pth` — Trained 19-class V8 movement weights
- `weights/v7_encoders.json`, `weights/hand_landmarker.task` — Class encoders & MediaPipe HandLandmarker
- `evaluation/ground_truth.csv` — Combined 5-language HamNoSys ground truth (4,543 rows)

---

## Prerequisites
```bash
pip install torch numpy pandas scipy opencv-python mediapipe
```

## How to Run Movement Evaluation
Place your `.mp4` videos in `evaluation/sample_videos/` (or under `videos/<lang>_videos/`) and run from the repository root:

```bash
# Default (evaluates videos in evaluation/sample_videos/)
python evaluate_movement.py

# Evaluate each sign language dataset (first 200 videos)
python evaluate_movement.py --video-dir videos/dgs_videos --limit 200
python evaluate_movement.py --video-dir videos/bsl_videos --limit 200
python evaluate_movement.py --video-dir videos/gsl_videos --limit 200
python evaluate_movement.py --video-dir videos/lsf_videos --limit 200
python evaluate_movement.py --video-dir videos/isl_videos --limit 200

# Optional: test with a custom weights checkpoint
python evaluate_movement.py --weights weights/v8_movement_attention_bigru-augmented.pth --video-dir videos/dgs_videos --limit 200
```
