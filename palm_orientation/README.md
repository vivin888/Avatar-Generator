# Palm Orientation Module (`SignPhono v15`)

Clean 4-Language (`DGS`, `GSL`, `LSF`, `BSL`) 3D + Visual HamNoSys Palm Orientation pipeline covering all 8 palm tags (`hampalml`, `hampalmul`, `hampalmu`, `hampalmur`, `hampalmr`, `hampalmdr`, `hampalmd`, `hampalmdl`).

## Folder Structure

```text
palm_orientation/
├── README.md
├── hamer/                                # HaMeR 3D hand reconstruction package, MediaPipe hand_landmarker.task & MANO data
└── signphono_v2/
    ├── hamnosys_geometry.py              # Fixed v15 inward-EFD 3D geometry, empirical angles & SO(3) axial roll
    ├── video_preprocessor.py             # Border stripping, upper-body framing & lighting normalization
    ├── stage1_pose_and_hands.py          # Stage 1 pose & hand tracking
    ├── stage2_hamer_gpu.py               # Stage 2 FP16 HaMeR 3D hand reconstruction
    ├── extract_rgb_crops.py              # Hand/body crop utilities
    ├── extract_holdcore_rgb_v15.py       # Crisp 160x160 active hold-core RGB frame extraction
    ├── build_clean_corpus_v15.py         # Clean 4-language corpus builder + fixed MeineDGS parser
    ├── generate_hamer_mano_v15.py        # HaMeR-verified equal-balanced 3D-MANO hand generator (160/tag)
    ├── train_geo3d_v15.py                # Multi-family 3D hand-pose ensemble + Circular SVR + 16-pair rerankers
    ├── train_pure3d_transformer_v15.py   # Zero-visual-shortcut Pure-3D Hand Transformer (real + MANO + SO(3))
    ├── train_vision3d_v15.py             # 100% real-only ConvNeXt-Tiny & Swin-Tiny 160x160 backbones
    ├── eval_single_v15_final_super.py    # Zero-leakage calibration & blind evaluation
    ├── checkpoints/                      # Small v15 weights (<100 MB) + Release v15-weights download guide for large weights
    └── manifests/                        # Clean v15 split & corpus manifests (no videos)
```

## Latest Blind Unseen Results (Clean 4-Language, 236 Unseen Videos)

- **Exact Match:** `58.9%` (`139/236`)
- **Within-±45°:** `89.8%` (`212/236`)
- **Top-2 Accuracy:** `80.1%` (`189/236`)
