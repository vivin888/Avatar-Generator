# Pointing Direction (`hamextfinger*`) — Random Forest

Predicts the HamNoSys extended-finger pointing direction tag (`hamextfinger*`) from a single `.mp4` sign-language video using MediaPipe 3D hand landmarks and a trained Random Forest classifier.

## Files
- `pointing_rf.joblib` — Trained multilingual Random Forest model (`180-D` features, `n_estimators=500`, `max_depth=5`, `class_weight=None`), trained on normal videos from **BSL, DGS, GSL, ISL, and LSF** (300 stratified signs).
- `predict_pointing.py` — Standalone inference script that takes one `.mp4` video and outputs its predicted `hamextfinger*` tag.

## Feature Vector (`180-D`, ablation winner)
Concatenates **Apex frame (`90-D`)** + **Median frame (`90-D`)** across 3 sampled frames in `[22%, 78%]`:
- `63-D`: 21 wrist-centered, palm-scaled 3D world landmarks
- `15-D`: 5 finger unit direction vectors (`MCP -> TIP`, thumb to pinky)
- `12-D`: 2D image-space foreshortening ratios & `dz` for palm, index, and middle fingers

## Usage
```bash
# Simple output (prints just the predicted hamextfinger* tag)
python predict_pointing.py path/to/video.mp4

# JSON output with confidence and top-3 predictions
python predict_pointing.py path/to/video.mp4 --json --top-k 3

# Specify MediaPipe hand_landmarker.task location if not in default path
python predict_pointing.py path/to/video.mp4 --hand-model path/to/hand_landmarker.task
```

## Dependencies
```bash
pip install opencv-python mediapipe numpy scikit-learn joblib
```
