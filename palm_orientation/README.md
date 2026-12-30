# Palm Orientation Module (`SignPhono v15` + Continuous `v10–v13`)

Multilingual 3D + Visual HamNoSys Palm Orientation recognition across all 8 palm tags (`hampalml`, `hampalmul`, `hampalmu`, `hampalmur`, `hampalmr`, `hampalmdr`, `hampalmd`, `hampalmdl`).

## Folder Structure

```text
palm_orientation/
├── signphono_v2/
│   ├── hamnosys_geometry.py              # Fixed v15 inward-EFD 3D geometry, empirical angles & SO(3) axial roll
│   ├── video_preprocessor.py             # Border stripping, upper-body framing & lighting cleanup
│   ├── stage1_pose_and_hands.py          # Stage 1 body + hand landmark tracking
│   ├── stage2_hamer_gpu.py               # Stage 2 FP16 HaMeR 3D hand reconstruction
│   ├── extract_holdcore_rgb_v15.py       # Crisp 160x160 active hold-core RGB frame extraction
│   ├── build_clean_corpus_v15.py         # Clean 4-language corpus builder + fixed MeineDGS two-handed parser
│   ├── generate_hamer_mano_v15.py        # HaMeR-verified equal-balanced 3D-MANO hand generator (160/tag)
│   ├── train_pure3d_transformer_v15.py   # Zero-visual-shortcut 3D Hand Transformer (real + MANO + SO(3))
│   ├── train_vision3d_v15.py             # 100% real-only ConvNeXt-Tiny & Swin-Tiny 160x160 backbones
│   ├── train_geo3d_v15.py                # Multi-family 3D ensemble + Circular SVR + 16-pair rerankers
│   ├── train_continuous_v10..v13*.py     # Continuous multi-tag rotating palm sequence models
│   ├── eval_single_v15_final_super.py    # Strict zero-leakage calibration & blind test evaluation
│   ├── inference.py                      # End-to-end video-to-SiGML palm orientation inference
│   └── manifests/                        # Clean dataset split & audit JSON manifests (no videos)
└── docs/
    ├── clean_4lang_evaluation_report.md
    ├── single_tag_v15_evaluation_report.md
    ├── multilingual_continuous_palm_orientation_evaluation_report.md
    ├── hamnosys_modules_tag_counts_and_imbalance.md
    └── assets/hamnosys_modules.png
```

## Latest Verified Blind Unseen Results (Zero Train/Val/Test Overlap)

- **Clean 4-Language Balanced All-8-Tag (`DGS`, `GSL`, `LSF`, `BSL` — 236 blind unseen):** **`58.9%` Exact** | **`89.8%` Within-±45°** | **`80.1%` Top-2** (`DGS 66.7% / 95.0% W45`, `GSL 63.8% / 89.7% W45`, `LSF 51.7% / 86.2% W45`, `BSL 53.3% / 88.3% W45`)
- **Natural Everyday Unseen (`DGS + GSL + LSF`, 156 clips):** **`75.6%` Exact** | **`92.9%` Within-±45°** | **`91.0%` Top-2**
- **Continuous Multi-Tag Rotating Signs (5 languages, 150 blind unseen):** **`27.3%` Exact** | **`46.0%` Within-±45°**

See [`docs/clean_4lang_evaluation_report.md`](docs/clean_4lang_evaluation_report.md) for the full breakdown.

*(Note: Training/testing videos, feature caches, and `>100 MB` trained model checkpoints are excluded from Git via `.gitignore`.)*
