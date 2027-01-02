# Handshape Module (`handshape-v7`: V7 Skeletal Hand-ResNet + HaMeR 3D Pipeline)

HamNoSys **Handshape** module with V7 128-D Skeletal Hand-ResNet, **CWASA `h2s.xsl`-aligned geometric bend modifiers**, full HaMeR 3D pipeline (`pipeline_engine/local_hamer_pipeline.py`), and lightweight 3D MANO support files.

## Folder Structure

```text
.
├── handshape/
│   ├── README.md
│   ├── requirements.txt
│   ├── predict_handshape_v7.py              # Standalone V7 Hand-ResNet + fixed h2s.xsl bend modifiers
│   ├── Handshape_Model.py                   # V3 Heuristic Handshape classifier (NODE_A, NODE_C, NODE_D, NODE_E)
│   └── weights/
│       ├── v7_dgs_handshape_resnet.pth      # Trained V7 Hand-ResNet weights (1.79 MB, 12 DGS classes)
│       ├── v7_encoders.json                 # 12-class HamNoSys handshape encoder (feature_dim_hs=128)
│       └── hand_landmarker.task             # MediaPipe hand landmark model (7.46 MB)
├── pipeline_engine/
│   └── local_hamer_pipeline.py              # Full V8 Hybrid HaMeR 3D + Model A pipeline (incl. 2026-12-28 fixes)
├── weights/
│   └── MANO_RIGHT.pkl                       # MANO right-hand 3D mesh template (3.64 MB)
└── hamer_3d_engine/
    └── _DATA/data/mano_mean_params.npz      # MANO mean parameters for HaMeR 3D inference (1 KB)
```

*(Note: `hamer.ckpt` is **`2.56 GB`** and excluded by `.gitignore`. Place `hamer.ckpt` under `hamer_3d_engine/_DATA/hamer_ckpts/checkpoints/hamer.ckpt` and copy `weights/MANO_RIGHT.pkl` to `hamer_3d_engine/_DATA/data/mano/MANO_RIGHT.pkl` if running full HaMeR 3D ViT inference.)*

## What Was Fixed (`handshape-v7`)
1. **Fixed `hamfingerstraightmod` semantics bug** in both `handshape/predict_handshape_v7.py` and `pipeline_engine/local_hamer_pipeline.py` to match CWASA `h2s.xsl`:
   - `hamfingerstraightmod` → `mainbend="bent"` (`400`: MCP bent, PIP & DIP straight — previously falsely emitted for completely straight fingers via `avg_cos > 0.88`)
   - `hamfingerbendmod` → `mainbend="round"` (`222`)
   - `hamfingerhookmod` → `mainbend="hooked"` (`044`)
   - `hamdoublebent` → `mainbend="dblbent"` (`440`)
   - `hamdoublehooked` → `mainbend="dblhooked"` (`444`)
   - Straight fingers (`MCP/PIP/DIP ≈ 0°`) emit **no** bend modifier.
2. **Added `pipeline_engine/local_hamer_pipeline.py`** (also includes `hamextfingeril`/`hamextfingerir` vectors, `hamarcl`/`hamarcr`, torso `hamclose` substitution, and balanced block delimiters).
3. **Added optional 3D MANO files** (`weights/MANO_RIGHT.pkl`, `hamer_3d_engine/_DATA/data/mano_mean_params.npz`).

## Latest Verified Handshape Accuracies (12 DGS Base Classes)

| Evaluation Run | Scope | Handshape Acc | Per-Language |
| :--- | :---: | :---: | :--- |
| **Baseline (`ACCURACY_REPORT.md`)** | `321` *(DGS+ISL)* | **`60.75%`** | DGS `75.2%`, ISL `36.1%` |
| **Tier 3 Live (`n=443`, unseen)** | `443` *(5 langs)* | **`50.34%`** | DGS `75.0%`, LSF `60.0%`, BSL `44.0%`, ISL `43.4%`, GSL `43.0%` |
| **DGS Extra (`extra_videos/`, unseen)** | `56` *(DGS)* | **`66.07%`** | DGS `66.1%` |
| **DGS Combined (`44 ref + 56 extra`)** | `100` *(DGS)* | **`70.00%`** | DGS `70.0%` |
| **Balanced 5-Lang Live (`n=499`, unseen)** | `499` *(5 langs)* | **`52.10%`** | DGS `70.0%`, LSF `60.0%`, BSL `44.0%`, ISL `43.4%`, GSL `43.0%` |

*(Known limitation: `v7_dgs_handshape_resnet.pth` covers only the 12 base classes present in DGS.)*

## Quickstart

```bash
pip install -r handshape/requirements.txt

# Standalone MediaPipe + V7 Hand-ResNet predictor (no hamer.ckpt needed)
python handshape/predict_handshape_v7.py path/to/video.mp4
```

### Python API

```python
from handshape.predict_handshape_v7 import HandshapeV7Predictor

predictor = HandshapeV7Predictor()
result = predictor.predict_video("path/to/video.mp4")
# result -> {"handshape": "hamflathand", "modifiers": ["hamthumboutmod"], "confidence": 0.91, "top3": [...]}
```
