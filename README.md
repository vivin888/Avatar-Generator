# SiGML-Generator

Convert any single sign language `.mp4` video into **HamNoSys** phonetic tags and a **CWASA-valid SiGML XML** file for 3D signing avatars.

This repository integrates all **6 HamNoSys phonetic modules** plus the **Formal CFG Grammar Linter** in the official SiGML phonetic order:

1. **Handshape** (`handshape/` — V7 128-D Skeletal Hand-ResNet on HaMeR 3D MANO, plus `dual_hands/` Two-Handed Symmetry classifier)
2. **Hand Orientation**
   - **Extended Finger Direction** (`pointing_direction/` — 180-D Random Forest)
   - **Palm Orientation** (`palm_orientation/` — SignPhono v15 3D + Vision Ensemble)
3. **Location** (`location/` — V8 4-Model Ensemble: TemporalLocationNet + RegLocationMLP + RF + XGBoost)
4. **Movement** (`movement/` — V8 Attention-BiGRU + Movement 1 & Movement 2)
5. **CFG Grammar & CWASA Validation** (`grammar/sigml_grammar_linter.py` + `grammar/cwasa_token_map.json`)

---

## Quick Start (Fresh Laptop Setup)

**Requirements:** Python **3.10–3.12** (NVIDIA GPU with CUDA is recommended for speed, but CPU also works).

### Step 1: Clone the repository
```bash
git clone https://github.com/vivin888/SiGML-Generator.git
cd SiGML-Generator
```

### Step 2: Create a virtual environment & install packages
```bash
python -m venv venv

# On Windows (PowerShell):
.\venv\Scripts\Activate.ps1
# On macOS / Linux:
# source venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```
*(If `chumpy` fails to install on Python 3.12, run `pip install --no-build-isolation chumpy`.)*

### Step 3: Download the large model weights (One-Time Setup)
All smaller trained weights, MANO files (`MANO_RIGHT.pkl`, `MANO_LEFT.pkl`), MediaPipe models, and HaMeR YAML configs are **already included** in this repository.

Run this single command to automatically download the two large weight bundles (`SignPhono v15` ~618 MB + official `hamer.ckpt` ~2.69 GB):
```bash
python setup_weights.py
```

### Step 4: Run on a sample video
6 ready-to-test `.mp4` videos (with ground-truth `.sigml` files) are included in `sample_videos/`:
```bash
python run_sigml_generator.py sample_videos/1000_WAAGE1A.mp4 --lang DGS --out-sigml output.sigml
```
To run on your own video:
```bash
python run_sigml_generator.py path/to/your_video.mp4 --lang DGS --out-sigml output.sigml
```
*(Optional flags: `--lang` can be `DGS`, `GSL`, `LSF`, `BSL`, or omitted; `--palm-ckpt-dir` and `--hamer-dir` override default weight paths if stored elsewhere.)*

---

## Full Dataset (`FYP-DataSet`)

Because the full multilingual dataset is **3.84 GB (11,017 files)** — larger than GitHub's single-repo limit — it is hosted in its own public dataset repository and Zenodo archive and augmented dataset which is used for training for movement module is hosted in Hugging Face:

- **GitHub Dataset Repo:** https://github.com/SaiSriSatvic2005/FYP-DataSet
- **Zenodo DOI Archive:** https://doi.org/10.5281/zenodo.23642173
- **Augmented Dataset Repo:** https://huggingface.co/datasets/VijaySaravana/SignAtlas-Augmented/tree/main/FYP-DataSet-main

To download the full dataset into your project folder:
```bash
git clone https://github.com/SaiSriSatvic2005/FYP-DataSet.git
```

---

## Formal CFG Grammar Rule Applied

Every predicted sequence is validated and ordered by `grammar/sigml_grammar_linter.py` using `grammar/cwasa_token_map.json`:
```text
Sign ::= [Symmetry] Handshape [ThumbMod] [BendMod]
         ExtFingerOri PalmOri [Location [SideRel] [Contact | DistanceMod]]
         [Movement [PathShape*] [MovementSize] [MovementMod] [Repetition]]
         [hamreplace ...]
```
