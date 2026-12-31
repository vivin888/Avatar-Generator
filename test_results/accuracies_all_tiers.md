# V8 Hybrid Pipeline Accuracy & Evaluation Report — All Tiers Consolidated

This file consolidates all evaluation runs and benchmark tiers in chronological order using the standard `accuracies_tier3_interim.md` / `accuracies_tier3_test.md` format. *(Note: `accuracies_tier3_interim.md` and `accuracies_tier3_test.md` are byte-for-byte identical completed 443-clip Tier 3 live reports.)*

---

## Cross-Tier Progression Overview

| Tier / Milestone | Eval Mode | Scope | Avg Time | Handshape | Movement | Palm Ori | Pointing Dir | **Location** | Contact | Symmetry | Compound | XML Valid | Source Report |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Baseline (V8 Rules)** | Live End-to-End | `321` *(DGS+ISL)* | `251.71s` | `60.75%` | `14.02%` | `38.01%` | `33.64%` | **`25.55%`** | `51.40%` | `78.82%` | `2.49%` | `100.00%` | `ACCURACY_REPORT.md` |
| **Pre-Tier-1 (Initial 38-D)** | Live End-to-End | `430` MD / `432` JSON *(4 langs)* | `56.93s` | `51.63%` | `15.58%` | `29.07%` | `25.35%` | **`26.74%`** | `55.12%` | `53.02%` | `1.86%` | `100.00%` | `accuracies_updated_location.md` |
| **Tier 1 (Pipeline & Apex Fixes)** | Live End-to-End | `443` *(5 langs, unseen)* | `41.30s` | `52.14%` | `18.51%` | `32.51%` | `30.02%` | **`38.83%`** | `60.05%` | `49.21%` | `4.29%` | `100.00%` | `accuracies_tier1_test_5lang.md` |
| **Tier 1 + ISL `702×702` Crop** *(pre-retrain)* | Live End-to-End | `99` *(ISL only)* | `69.49s` | `45.45%` | `15.15%` | `35.35%` | `19.19%` | **`28.28%`** | `61.62%` | `17.17%` | `1.01%` | `100.00%` | `accuracies_isl_cropped.md` |
| **Tier 2 (`46-D` `unified`)** | Offline Cached | `750` *(5 langs, unseen)* | — | — | — | — | — | **`43.07%`** | — | — | — | — | `LOCATION_TIER2_REVIEW_AND_PLAN.txt` |
| **Tier 3 Offline (`54-D + TCN`, `unified`)** | Offline Cached | `750` *(5 langs, unseen)* | — | — | — | — | — | **`43.47%`** | — | — | — | — | [`location_training_report.md`](../evaluation/location_training_report.md) |
| **Tier 3 Offline (`54-D + TCN`, `strict`)** | Offline Cached | `750` *(5 langs, unseen)* | — | — | — | — | — | **`54.67%`** | — | — | — | — | CLI `--target strict --no-save` |
| **Tier 3 Live (`54-D + TCN`, `unified`)** | Live End-to-End | `443` *(5 langs, unseen)* | `51.64s` | `50.34%` | `14.22%` | `31.15%` | `25.96%` | **`44.24%`** | `60.72%` | `34.99%` | `4.29%` | `100.00%` | `accuracies_tier3_test.md` |
| **Tier 3 Live — DGS Extra (`extra_videos/`)** | Live End-to-End | `56` *(DGS, never cached)* | `68.75s` | `66.07%` | `14.29%` | `51.79%` | `32.14%` | **`55.36%`** | `46.43%` | `82.14%` | `5.36%` | `100.00%` | `accuracies_dgs_extra_56.md` |
| **Tier 3 Live — DGS Combined (`44 ref + 56 extra`)** | Live End-to-End | `100` *(DGS, unseen)* | `61.51s` | `70.00%` | `16.00%` | `49.00%` | `34.00%` | **`59.00%`** | `54.00%` | `86.00%` | `8.00%` | `100.00%` | `accuracies_dgs_100.md` |
| **Tier 3 Live — Balanced 5-Lang (Latest)** | Live End-to-End | **`499`** *(5 langs, unseen)* | `53.56s` | `52.10%` | `14.23%` | `33.47%` | `26.65%` | **`45.49%`** | `59.12%` | `40.28%` | `4.41%` | `100.00%` | `accuracies_tier3_balanced_5lang.md` |

---

## Tier 0 — Baseline (Original V8 2D Threshold Rules)

**Total Videos Evaluated:** 321 (`202` DGS + `119` ISL)  
**Average Processing Time:** 251.71 seconds per video  
**XML Syntactic Validity Rate:** 100.0%  
**Source:** `ACCURACY_REPORT.md` / `batch_predictions.json`

### 1. Modular & Overall Accuracy Summary

| Module Component | Architecture / Method | Accuracy | Status |
| :--- | :--- | :--- | :--- |
| **Handshape** (Model A) | Neural (128-D Skeletal Hand-ResNet) | **60.75%** | Verified |
| **Movement** (Model B) | Neural (18-D Spatiotemporal Attention-BiGRU) | **14.02%** | Verified |
| **Palm Orientation** | Heuristic (3D Metric Cross-Product) | **38.01%** | Verified |
| **Pointing Direction** | Heuristic (Longitudinal Vector Cosine) | **33.64%** | Verified |
| **Anatomical Location** | Heuristic (3D Bounding Spatial Intervals) | **25.55%** | Verified |
| **Contact / Torso Clearance** | Heuristic (Depth Offset & Mesh Collision Gating) | **51.40%** | Verified |
| **Two-Hand Symmetry** | Heuristic (Bimanual Trajectory Correlation) | **78.82%** | Verified |
| **SiGML XML Syntax** | Grammar Linter (Ham4Parser ANTLR Compliance) | **100.00%** | 100% Avatar Valid |
| **Compound Full Sign Match** | Complete End-to-End Joint Match | **2.49%** | Full Sequence |

### 2. Dataset Performance Breakdown

| Dataset | Count | Handshape Acc | Movement Acc | Palm Ori Acc | Pointing Dir Acc | Location Acc | Contact Acc | Symmetry Acc | Compound Acc | XML Valid |
|:----------|--------:|:----------------|:---------------|:---------------|:-------------------|:---------------|:--------------|:---------------|:---------------|:------------|
| DGS | 202 | 75.2% | 17.3% | 45.0% | 40.1% | 26.2% | 43.1% | 84.7% | 2.5% | 100.0% |
| ISL | 119 | 36.1% | 8.4% | 26.1% | 22.7% | 24.4% | 65.5% | 68.9% | 2.5% | 100.0% |

---

## Pre-Tier-1 — Initial Learned Location (`38-D` `MLP+RF`, Before Tier 1 Pipeline Fixes)

**Total Videos Evaluated:** 430 in `.md` report (`432` in JSON: `+2` LSF clips finished right after report dump)  
**Average Processing Time:** 56.93 seconds per video  
**XML Syntactic Validity Rate:** 100.0%  
**Source:** `accuracies_updated_location.md` / `batch_predictions_updated_location.json`

### 1. Modular & Overall Accuracy Summary *(430-Video `.md` Snapshot)*

| Module Component | Architecture / Method | Accuracy | Status |
| :--- | :--- | :--- | :--- |
| **Handshape** (Model A) | Neural (128-D Skeletal Hand-ResNet) | **51.63%** | Verified |
| **Movement** (Model B) | Neural (18-D Spatiotemporal Attention-BiGRU) | **15.58%** | Verified |
| **Palm Orientation** | Heuristic (3D Metric Cross-Product) | **29.07%** | Verified |
| **Pointing Direction** | Heuristic (Longitudinal Vector Cosine) | **25.35%** | Verified |
| **Anatomical Location** | Hybrid (Pose-Normalized Body Geometry + 34-D/38-D RegLocationMLP) | **26.74%** *(26.85% on 432 JSON)* | Verified |
| **Contact / Torso Clearance** | Heuristic (Depth Offset & Mesh Collision Gating) | **55.12%** | Verified |
| **Two-Hand Symmetry** | Heuristic (Bimanual Trajectory Correlation) | **53.02%** | Verified |
| **SiGML XML Syntax** | Grammar Linter (Ham4Parser ANTLR Compliance) | **100.00%** | 100% Avatar Valid |
| **Compound Full Sign Match** | Complete End-to-End Joint Match | **1.86%** | Full Sequence |

### 2. Dataset Performance Breakdown *(All 432 Saved JSON Clips)*

| Dataset | Count | Handshape Acc | Movement Acc | Palm Ori Acc | Pointing Dir Acc | Location Acc | Contact Acc | Symmetry Acc | Compound Acc | XML Valid |
|:----------|--------:|:----------------|:---------------|:---------------|:-------------------|:---------------|:--------------|:---------------|:---------------|:------------|
| BSL | 191 | 48.7% | 14.1% | 19.4% | 20.9% | 14.1% | 48.7% | 50.8% | 1.0% | 100.0% |
| DGS | 44 | 77.3% | 18.2% | 52.3% | 45.5% | 61.4% | 81.8% | 90.9% | 6.8% | 100.0% |
| ISL | 99 | 40.4% | 16.2% | 34.3% | 16.2% | 25.3% | 54.5% | 62.6% | 1.0% | 100.0% |
| LSF | 98 | 57.1% | 16.3% | 31.6% | 33.7% | 37.8% | 56.1% | 31.6% | 2.0% | 100.0% |

---

## Tier 1 — Pipeline, 2D Elevation-Gated Apex, `synced_nd_dists` Gate & Canonicalized Evaluation

**Total Videos Evaluated:** 443 *(strict unseen 5-language held-out split, `--per_lang 100 --seed 42`)*  
**Average Processing Time:** 41.30 seconds per video  
**XML Syntactic Validity Rate:** 100.0%  
**Source:** `accuracies_tier1_test_5lang.md`

### 1. Modular & Overall Accuracy Summary

| Module Component | Architecture / Method | Accuracy | Status |
| :--- | :--- | :--- | :--- |
| **Handshape** (Model A) | Neural (128-D Skeletal Hand-ResNet) | **52.14%** | Verified |
| **Movement** (Model B) | Neural (18-D Spatiotemporal Attention-BiGRU) | **18.51%** | Verified |
| **Palm Orientation** | Heuristic (3D Metric Cross-Product) | **32.51%** | Verified |
| **Pointing Direction** | Heuristic (Longitudinal Vector Cosine) | **30.02%** | Verified |
| **Anatomical Location** | Hybrid (Pose-Normalized Body Geometry + 38-D RegLocationMLP + RF) | **38.83%** | Verified |
| **Contact / Torso Clearance** | Heuristic (Depth Offset & Mesh Collision Gating) | **60.05%** | Verified |
| **Two-Hand Symmetry** | Heuristic (Bimanual Trajectory Correlation) | **49.21%** | Verified |
| **SiGML XML Syntax** | Grammar Linter (Ham4Parser ANTLR Compliance) | **100.00%** | 100% Avatar Valid |
| **Compound Full Sign Match** | Complete End-to-End Joint Match | **4.29%** | Full Sequence |

### 2. Dataset Performance Breakdown

| Dataset | Count | Handshape Acc | Movement Acc | Palm Ori Acc | Pointing Dir Acc | Location Acc | Contact Acc | Symmetry Acc | Compound Acc | XML Valid |
|:----------|--------:|:----------------|:---------------|:---------------|:-------------------|:---------------|:--------------|:---------------|:---------------|:------------|
| BSL | 100 | 43.0% | 16.0% | 21.0% | 27.0% | 35.0% | 51.0% | 48.0% | 6.0% | 100.0% |
| DGS | 44 | 77.3% | 18.2% | 47.7% | 43.2% | 61.4% | 68.2% | 90.9% | 6.8% | 100.0% |
| GSL | 100 | 51.0% | 19.0% | 36.0% | 37.0% | 37.0% | 63.0% | 33.0% | 3.0% | 100.0% |
| ISL | 99 | 41.4% | 16.2% | 34.3% | 17.2% | 30.3% | 63.6% | 62.6% | 0.0% | 100.0% |
| LSF | 100 | 62.0% | 23.0% | 32.0% | 33.0% | 43.0% | 59.0% | 35.0% | 7.0% | 100.0% |

---

## Tier 1 + ISL `702×702` Crop Check *(Pre-Retrain Framing Test on Cropped ISL)*

**Total Videos Evaluated:** 99 *(unseen ISL test clips after `702×864 → 702×702` upper-body crop, evaluated before location retraining)*  
**Average Processing Time:** 69.49 seconds per video  
**XML Syntactic Validity Rate:** 100.0%  
**Source:** `accuracies_isl_cropped.md`

### 1. Modular & Overall Accuracy Summary

| Module Component | Architecture / Method | Accuracy | Status |
| :--- | :--- | :--- | :--- |
| **Handshape** (Model A) | Neural (128-D Skeletal Hand-ResNet) | **45.45%** | Verified |
| **Movement** (Model B) | Neural (18-D Spatiotemporal Attention-BiGRU) | **15.15%** | Verified |
| **Palm Orientation** | Heuristic (3D Metric Cross-Product) | **35.35%** | Verified |
| **Pointing Direction** | Heuristic (Longitudinal Vector Cosine) | **19.19%** | Verified |
| **Anatomical Location** | Hybrid (Pre-Retrain 38-D RegLocationMLP + RF on `702×702` Crop) | **28.28%** | Verified |
| **Contact / Torso Clearance** | Heuristic (Depth Offset & Mesh Collision Gating) | **61.62%** | Verified |
| **Two-Hand Symmetry** | Heuristic (Bimanual Trajectory Correlation) | **17.17%** | Verified |
| **SiGML XML Syntax** | Grammar Linter (Ham4Parser ANTLR Compliance) | **100.00%** | 100% Avatar Valid |
| **Compound Full Sign Match** | Complete End-to-End Joint Match | **1.01%** | Full Sequence |

### 2. Dataset Performance Breakdown

| Dataset | Count | Handshape Acc | Movement Acc | Palm Ori Acc | Pointing Dir Acc | Location Acc | Contact Acc | Symmetry Acc | Compound Acc | XML Valid |
|:----------|--------:|:----------------|:---------------|:---------------|:-------------------|:---------------|:--------------|:---------------|:---------------|:------------|
| ISL | 99 | 45.5% | 15.2% | 35.4% | 19.2% | 28.3% | 61.6% | 17.2% | 1.0% | 100.0% |

---

## Tier 2 *(Offline Location Benchmark Only)* — `46-D` Active-Stroke + `neck`/`underchin` Features

*(Evaluated offline on `750` held-out cached Pose+HandLandmarker clips across `20` classes under `--target unified`; no standalone live HaMeR run was saved before upgrading to Tier 2.5 + Tier 3.)*  
**Source:** `evaluation/LOCATION_TIER2_REVIEW_AND_PLAN.txt`

| Benchmark Scope | Architecture / Method | Accuracy | Status |
| :--- | :--- | :---: | :--- |
| **5-Fold Pooled CV** (`n=3,002`) | `46-D RegLocationMLP + RandomForest` | **40.84%** *(Macro-F1 `25.29%`)* | Verified Offline |
| **Held-Out 20% Test** (`n=750`) | `46-D RegLocationMLP + RandomForest` | **43.07%** *(DGS `54.55%`, LSF `52.43%`, GSL `41.90%`, ISL `37.37%`, BSL `34.55%`)* | Verified Offline |

---

## Tier 3 *(Offline Location Benchmarks)* — `54-D + (24×45) Dilated 1D-TCN + MLP + RF + XGBoost`

*(Evaluated offline on `750` held-out cached clips across `20` classes under both `--target unified` and `--target strict`.)*  
**Source:** [`evaluation/location_training_report.md`](../evaluation/location_training_report.md) & CLI `--target strict --no-lolo --no-save`

### A. Offline `--target unified` *(Production Weights Active in `weights/`)*

| Benchmark Scope | Model / Blend | Held-Out / CV Acc | Per-Language / Notes |
| :--- | :--- | :---: | :--- |
| **5-Fold Pooled CV** (`n=3,002`) | `Blend(Seq*0.2+MLP*0.1+RF*0.5+XGB*0.2)` | **42.97%** | `Macro-F1 26.48%`, `Weighted-F1 39.78%` |
| **Held-Out 20% Test** (`n=750`) | `Blend(Seq*0.2+MLP*0.1+RF*0.5+XGB*0.2)` | **43.47%** | **DGS `63.64%`**, **LSF `56.80%`**, **GSL `39.52%`**, **BSL `34.03%`**, **ISL `33.33%`** (`Macro-F1 29.80%`) |

### B. Offline `--target strict` *(Unifies Close-Only Torso → `hamneutralspace`; Benchmark Only `--no-save`)*

| Benchmark Scope | Model / Blend | Held-Out / CV Acc | Per-Language / Notes |
| :--- | :--- | :---: | :--- |
| **5-Fold Pooled CV** (`n=3,002`) | `Blend(Seq*0.2+RF*0.7+XGB*0.1)` | **53.03%** | `Macro-F1 24.33%`, `Weighted-F1 47.06%` |
| **Held-Out 20% Test** (`n=750`) | `Blend(Seq*0.2+RF*0.7+XGB*0.1)` | **54.67%** | **DGS `68.89%`**, **GSL `62.38%`**, **LSF `60.78%`**, **ISL `49.00%`**, **BSL `39.27%`** (`Single-loc 58.90%`, `Multi-loc 42.02%`) |

---

## Tier 3 Live — Final End-to-End HaMeR Pipeline (`54-D + TemporalLocationNet Dilated 1D-TCN + MLP + RF + XGBoost`)

**Total Videos Evaluated:** 443 *(exact same Tier-1 unseen 5-language held-out split, `--per_lang 100 --seed 42`)*  
**Average Processing Time:** 51.64 seconds per video  
**XML Syntactic Validity Rate:** 100.0%  
**Source:** `accuracies_tier3_test.md` / `accuracies_tier3_interim.md`

### 1. Modular & Overall Accuracy Summary

| Module Component | Architecture / Method | Accuracy | Status |
| :--- | :--- | :--- | :--- |
| **Handshape** (Model A) | Neural (128-D Skeletal Hand-ResNet) | **50.34%** | Verified |
| **Movement** (Model B) | Neural (18-D Spatiotemporal Attention-BiGRU) | **14.22%** | Verified |
| **Palm Orientation** | Heuristic (3D Metric Cross-Product) | **31.15%** | Verified |
| **Pointing Direction** | Heuristic (Longitudinal Vector Cosine) | **25.96%** | Verified |
| **Anatomical Location** | Hybrid (Pose-Normalized Geometry + TemporalLocationNet + 54-D RF/XGB/MLP) | **44.24%** | Verified |
| **Contact / Torso Clearance** | Heuristic (Depth Offset & Mesh Collision Gating) | **60.72%** | Verified |
| **Two-Hand Symmetry** | Heuristic (Bimanual Trajectory Correlation) | **34.99%** | Verified |
| **SiGML XML Syntax** | Grammar Linter (Ham4Parser ANTLR Compliance) | **100.00%** | 100% Avatar Valid |
| **Compound Full Sign Match** | Complete End-to-End Joint Match | **4.29%** | Full Sequence |

### 2. Dataset Performance Breakdown

| Dataset | Count | Handshape Acc | Movement Acc | Palm Ori Acc | Pointing Dir Acc | Location Acc | Contact Acc | Symmetry Acc | Compound Acc | XML Valid |
|:----------|--------:|:----------------|:---------------|:---------------|:-------------------|:---------------|:--------------|:---------------|:---------------|:------------|
| BSL | 100 | 44.0% | 10.0% | 19.0% | 25.0% | 36.0% | 56.0% | 40.0% | 4.0% | 100.0% |
| DGS | 44 | 75.0% | 18.2% | 45.5% | 36.4% | 63.6% | 63.6% | 90.9% | 11.4% | 100.0% |
| GSL | 100 | 43.0% | 8.0% | 31.0% | 31.0% | 45.0% | 57.0% | 28.0% | 0.0% | 100.0% |
| ISL | 99 | 43.4% | 17.2% | 26.3% | 14.1% | 33.3% | 69.7% | 17.2% | 3.0% | 100.0% |
| LSF | 100 | 60.0% | 20.0% | 42.0% | 29.0% | 54.0% | 59.0% | 30.0% | 7.0% | 100.0% |

---

## Tier 3 Live Extended — DGS Extra (`56`), DGS Combined (`100`) & Balanced 5-Lang (`499`)

All **`499`** clips are verified **100% strictly unseen** by the Tier 3 weights (`443` from `test_split_video_keys` + `56` DGS `extra_videos/` clips with `0` overlap in `weights/location_features_cache.npz`).

### 1. DGS Extra (`56` Never-Cached Clips) & DGS Combined (`100` Unseen Clips)

| Subset | Count | Avg Time | Handshape | Movement | Palm Ori | Pointing Dir | **Location** | Contact | Symmetry | Compound | XML Valid |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **DGS Extra (`extra_videos/`)** | `56` | `68.75s` | `66.07%` | `14.29%` | `51.79%` | `32.14%` | **`55.36%`** | `46.43%` | `82.14%` | `5.36%` | `100.0%` |
| **DGS Combined (`44 ref + 56 extra`)** | `100` | `61.51s` | `70.00%` | `16.00%` | `49.00%` | `34.00%` | **`59.00%`** | `54.00%` | `86.00%` | `8.00%` | `100.0%` |

### 2. Balanced 5-Language Live Summary (`499` Unseen Clips, `53.56s/video`, `100.0%` XML Valid)

| Dataset | Count | Handshape Acc | Movement Acc | Palm Ori Acc | Pointing Dir Acc | **Location Acc** | Contact Acc | Symmetry Acc | Compound Acc | XML Valid |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| BSL | 100 | 44.0% | 10.0% | 19.0% | 25.0% | 36.0% | 56.0% | 40.0% | 4.0% | 100.0% |
| DGS (`44 ref + 56 extra`) | 100 | 70.0% | 16.0% | 49.0% | 34.0% | 59.0% | 54.0% | 86.0% | 8.0% | 100.0% |
| GSL | 100 | 43.0% | 8.0% | 31.0% | 31.0% | 45.0% | 57.0% | 28.0% | 0.0% | 100.0% |
| ISL | 99 | 43.4% | 17.2% | 26.3% | 14.1% | 33.3% | 69.7% | 17.2% | 3.0% | 100.0% |
| LSF | 100 | 60.0% | 20.0% | 42.0% | 29.0% | 54.0% | 59.0% | 30.0% | 7.0% | 100.0% |
| **Overall (`n=499`)** | **499** | **52.10%** | **14.23%** | **33.47%** | **26.65%** | **45.49%** | **59.12%** | **40.28%** | **4.41%** | **100.00%** |
