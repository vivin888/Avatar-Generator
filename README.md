# SiGML-Generator

Multilingual Sign Language Video-to-HamNoSys/SiGML Generator Pipeline integrating all **6 HamNoSys phonetic modules** into one unified single-MP4 execution flow:

1. **Two-Handed / Symmetry** (`dual_hands/` — from `dual-hands` branch)
2. **Handshape** (`handshape/` — V7 128-D Skeletal Hand-ResNet + geometric modifiers, from `handshape` branch)
3. **Extended Finger Direction** (`pointing_direction/` — 180-D Random Forest, from `pointing-direction` branch)
4. **Palm Orientation** (`palm_orientation/` — SignPhono v15 3D + Vision ensemble, from `palm-orientation` branch)
5. **Location** (`location/` — V8 Tier 3 4-Model Ensemble: TemporalLocationNet + RegLocationMLP + RF + XGBoost, from `location-improvements` branch)
6. **Movement (Actions)** (`movement/` — V8 Attention-BiGRU + Movement 1 & Movement 2, from `movement` branch)

## Setup & Execution

```bash
# 1. Clone and install dependencies
git clone https://github.com/vivin888/SiGML-Generator.git
cd SiGML-Generator
pip install -r requirements.txt

# 2. Download the 4 large (>100 MB) SignPhono v15 Palm Orientation checkpoints
python palm_orientation/signphono_v2/checkpoints/download_v15_weights.py

# 3. Place the official HaMeR checkpoint (`hamer.ckpt`, 2.66 GB) at:
#    palm_orientation/hamer/_DATA/hamer_ckpts/checkpoints/hamer.ckpt

# 4. Run the full integrated pipeline on any single .mp4 sign video
python run_sigml_generator.py path/to/sign_video.mp4 --lang DGS --out-sigml output.sigml
```

## Example Output

```text
===== MODULE OUTPUTS =====
Two-Handed       : {'final': 'hamsymmlr', ...}
Handshape        : {'handshape': 'hamflathand', 'modifiers': ['hamthumboutmod'], ...}
Extended Finger  : {'ext_finger': 'hamextfingero', 'confidence': 0.84, ...}
Palm Orientation : {'palm_tag': 'hampalml', 'confidence': 0.89, ...}
Location         : {'location': 'hamchest', 'confidence': 0.78, ...}
Movement (V8)    : hammoveo
Movement 1       : hammoveo hamslow ...
Movement 2       : {...}

========== FINAL HAMNOSYS ==========
hamsymmlr hamflathand hamthumboutmod hamextfingero hampalml hamchest hammoveo ...
```
