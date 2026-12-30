# Palm Orientation Module (`SignPhono v15` — Execution Only)

Self-contained runtime for **HamNoSys Palm Orientation** prediction (`hampalml`, `hampalmul`, `hampalmu`, `hampalmur`, `hampalmr`, `hampalmdr`, `hampalmd`, `hampalmdl`) from raw `.mp4` sign videos.

## Folder Structure

```text
palm_orientation/
├── README.md
├── requirements.txt
├── predict_palm_v15.py                    # Main CLI & Python execution entrypoint
├── hamer/                                 # HaMeR 3D hand reconstruction + MediaPipe hand_landmarker.task + MANO data
└── signphono_v2/
    ├── hamnosys_geometry.py               # Fixed v15 3D HamNoSys geometry & empirical wrist angles
    ├── video_preprocessor.py              # Border stripping, upper-body crop & lighting cleanup
    ├── extract_multimodal.py              # MediaPipe pose/hand tracker + FP16 HaMeR 3D hand extractor
    ├── extract_rgb_crops.py               # Hand/body crop helpers
    ├── v15_runtime.py                     # SignPhono v15 model architectures & calibrated fusion runtime
    └── checkpoints/
        ├── download_v15_weights.py        # 1-command downloader for the 4 large (>100 MB) v15 checkpoints
        ├── signphono_pure3d_trans_v15.pt  # Included directly in Git (24.5 MB)
        ├── signphono_single_v15_super_meta.joblib
        └── signphono_single_v15_final_calibrated.joblib
```

## Setup & Execution

```bash
# 1. Install dependencies
pip install -r palm_orientation/requirements.txt

# 2. Download the 4 large (>100 MB) SignPhono v15 trained weights into checkpoints/
python palm_orientation/signphono_v2/checkpoints/download_v15_weights.py

# 3. Place official HaMeR checkpoint (`hamer.ckpt`) in:
#    palm_orientation/hamer/_DATA/hamer_ckpts/checkpoints/hamer.ckpt

# 4. Run prediction on a sign video (CLI)
python palm_orientation/predict_palm_v15.py path/to/video.mp4 --lang DGS
```

### Python Integration (For Merging With Other Modules)

```python
from palm_orientation.predict_palm_v15 import PalmOrientationV15Pipeline

pipeline = PalmOrientationV15Pipeline()
result = pipeline.predict_video("path/to/video.mp4", lang="DGS")
# result -> {"palm_tag": "hampalml", "confidence": 0.87, "top2": [...], "efd_tag": "...", "probabilities": {...}}
```
