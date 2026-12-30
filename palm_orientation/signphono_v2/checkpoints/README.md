# SignPhono v15 Trained Weights

## Included Directly in Git (`< 100 MB`)
- `signphono_pure3d_trans_v15.pt` (`24.5 MB`) — 3-seed Zero-Visual-Shortcut Pure-3D Hand Transformer
- `signphono_single_v15_final_calibrated.joblib` — Final zero-leakage calibrated fusion weights
- `signphono_single_v15_super_meta.joblib` — Super-fusion metadata
- `signphono_single_v15_grand_meta.joblib` — Grand-fusion metadata

## Hosted in GitHub Release `v15-weights` (`> 100 MB` each)
Because GitHub blocks individual Git blobs larger than 100 MB, the 4 large v15 trained checkpoints are attached to the **`v15-weights`** release:
- `signphono_vision3d_v15_convnext_real.pt` (`169.6 MB`) — 100% Real-Only ConvNeXt-Tiny + ResNet18 (`160x160`)
- `signphono_vision3d_v15_convnext.pt` (`169.6 MB`) — ConvNeXt-Tiny + ResNet18 (`160x160`)
- `signphono_vision3d_v15_swinhand.pt` (`125.4 MB`) — 100% Real-Only Swin-Tiny Pure-Hand ViT (`160x160`)
- `signphono_geo3d_v15.joblib` (`115.6 MB`) — Multi-Family 3D Hand-Pose Ensemble + Circular SVR + 16-Pair Rerankers

Download all 4 weights into this folder in one command:
```bash
gh release download v15-weights -R vivin888/Avatar-Generator-FYP--Active_Hybrid_Pipeline -D palm_orientation/signphono_v2/checkpoints
```
Or download manually from:
https://github.com/vivin888/Avatar-Generator-FYP--Active_Hybrid_Pipeline/releases/tag/v15-weights
