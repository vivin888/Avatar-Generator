# SiGML-Generator

Multilingual Sign Language Video-to-HamNoSys/SiGML Generator Pipeline integrating all **6 HamNoSys phonetic modules** and the **Formal ANTLR Ham4Parser / CWASA CFG Grammar Linter** into one unified single-MP4 execution flow following the official SiGML phonetic structure:

1. **Handshape** (`handshape/` — V7 128-D Skeletal Hand-ResNet + geometric modifiers, plus `dual_hands/` Two-Handed Symmetry operator)
2. **Hand Orientation**
   - **Extended Finger Direction** (`pointing_direction/` — 180-D Random Forest)
   - **Palm Orientation** (`palm_orientation/` — SignPhono v15 3D + Vision ensemble)
3. **Location** (`location/` — V8 Tier 3 4-Model Ensemble: TemporalLocationNet + RegLocationMLP + RF + XGBoost)
4. **Movement (Actions)** (`movement/` — V8 Attention-BiGRU + Movement 1 & Movement 2)
5. **CFG Grammar & CWASA Validation** (`grammar/sigml_grammar_linter.py` + `grammar/cwasa_token_map.json`)

### Formal CFG Grammar Rule (CWASA / ANTLR Ham4Parser)
```text
Sign ::= [Symmetry] Handshape [ThumbMod] [BendMod]
         ExtFingerOri PalmOri [Location [SideRel] [Contact | DistanceMod]]
         [Movement [PathShape*] [MovementSize] [MovementMod] [Repetition]]
         [hamreplace ...]
```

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
#    (or pass --hamer-dir path/to/hamer)

# 4. Run the full integrated pipeline on any single .mp4 sign video
python run_sigml_generator.py path/to/sign_video.mp4 --lang DGS --out-sigml output.sigml
```
