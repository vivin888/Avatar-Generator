# Anatomical Location Improvements (`location-improvements`)

Production **Anatomical Location** module and evaluation results for the **Active Hybrid Pipeline** (`V8`), achieving **`45.49%`** live end-to-end accuracy across **`499` strictly unseen 5-language clips** (up from **`25.55%`** baseline rules — **`+19.94%`** overall, **`59.0%`** on DGS, **`54.0%`** on LSF).

---

## Chronological Progression (Highlights)

| Stage | Scope (Unseen) | Location Acc | Key Change |
| :--- | :---: | :---: | :--- |
| **Baseline (V8 Rules)** | `321` *(DGS+ISL)* | `25.55%` | Raw 2D screen thresholds |
| **Pre-Tier-1 (`38-D` MLP+RF)** | `430` *(4 langs)* | `26.74%` | Pose norm; lap-rest override dropped BSL |
| **Tier 1 (Apex/Linter/Eval Fixes)** | `443` *(5 langs)* | `38.83%` | 2D wrist apex gate + gated `synced_nd_dists` |
| **Tier 2 (`46-D`, Offline)** | `750` *(5 langs)* | `43.07%` | Adaptive active segmentation + ISL `702×702` crop |
| **Tier 3 (`54-D + TCN`, Offline)** | `750` *(5 langs)* | `43.47%` *(strict: `54.67%`)* | Dilated `1D-TCN` + MLP + RF + XGBoost blend |
| **Tier 3 Live (`n=443`)** | `443` *(5 langs)* | `44.24%` | Full live HaMeR + Pose pipeline |
| **DGS Extra (`extra_videos/`)** | `56` *(never cached)* | `55.36%` | Unseen out-of-cache DGS generalization |
| **Balanced 5-Lang Live (Latest)** | **`499`** *(5 langs)* | **`45.49%`** | `443` held-out + `56` extra (`0` train overlap) |

---

## What Is Included on This Branch

### 3 Final Chronological Docs
1. [`ANATOMICAL_LOCATION_FIXES.md`](ANATOMICAL_LOCATION_FIXES.md) — Plain-English explanation, root causes, and complete Phase 0 → Phase 7 history.
2. [`evaluation/location_training_report.md`](evaluation/location_training_report.md) — Training report: 5-Fold CV, Leave-One-Language-Out (LOLO), per-class F1, and latest `499`-clip live breakdown.
3. [`test_results/accuracies_all_tiers.md`](test_results/accuracies_all_tiers.md) — Consolidated cross-tier benchmark table across all evaluations.

### Code (8 files)
- `train_location_cache.py` — MediaPipe Pose+Hands `54-D` + `(24×45)` feature extractor *(updated 2026-12-28 to discover `DGS/extra_videos/`)*
- `train_location_model.py` — Tier 3 trainer (`TemporalLocationNet` + `RegLocationMLP` + `RandomForest_400` + `XGBoost` OOF blend)
- `test_dgs_extra.py` — Live evaluator for unseen DGS `extra_videos/`
- `pipeline_engine/local_hamer_pipeline.py` — Production pipeline with Tier 3 location *(includes 2026-12-28 `il/ir`, `hamfingerstraightmod`, `hamarcl/r`, torso `hamclose` fixes)*
- `heuristics/sigml_grammar_linter.py` — Required dependency providing `LOCATION_BODY_ARM_TOKENS` (V4 structure-preserving linter)
- `run_bulk_testing.py` — 5-language / `--split test` / `--per_lang` evaluator *(includes `extra_videos/`, ISL `two_handed`, exact-match fixes)*
- `calculate_accuracy.py` — Accuracy report generator (`--report-name`)
- `run_pipeline.py` — Single-video diagnostic CLI

### Weights & Training Cache (6 files, `~105 MB`)
- `weights/v8_location_meta.json` (`0.03 MB`) — Scalers, 20 class labels, blend weights, `750` test-split keys
- `weights/v8_location_mlp.pth` (`0.07 MB`) — `RegLocationMLP` (`54-D`)
- `weights/v8_location_seq.pth` (`0.48 MB`) — `TemporalLocationNet` (`24×45` dilated `1D-TCN`)
- `weights/v8_location_xgb.joblib` (`3.75 MB`) — `XGBoost` classifier
- `weights/v8_location_rf.joblib` (`58.73 MB`) — `RandomForest_400`
- `weights/location_features_cache.npz` (`42.10 MB`) — Cached `3,780`-clip Pose+Hands vectors & sequences for fast retraining

---

## Reproducing / Retraining

External assets intentionally excluded via `.gitignore`: `FYP-DataSet/` (videos + `.sigml`), `weights/hamer.ckpt` (`2.56 GB`), `weights/hand_landmarker.task`, `weights/MANO_RIGHT.pkl`, `weights/v7_dgs_*`, and `hamer_3d_engine/`.

```powershell
# Retrain immediately from the included 3,780-clip cache (no video extraction needed)
python train_location_model.py

# Re-extract cache on the expanded 4,601-clip corpus (requires FYP-DataSet/)
python train_location_cache.py --overwrite
python train_location_model.py

# Evaluate strictly unseen held-out split
python run_bulk_testing.py --dataset all --split test --per_lang 100 --seed 42 --overwrite -o test_results --json_name batch_predictions_tier3_test.json --report_name accuracies_tier3_test.md
```
