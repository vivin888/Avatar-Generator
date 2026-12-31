# Anatomical Location Model Training & Benchmark Report

- **Target Label Convention:** `unified` (`20` classes, `min_count=12`)
- **Features:** `54-D` active-stroke tabular + `(24×45)` active-stroke temporal sequence
- **Dataset Size (Offline Cache):** `3,752` filtered clips across 5 languages (`Train+CV=3,002`, `Held-Out Test=750`; `3,780` extracted into `weights/location_features_cache.npz`)
- **Selected Production Model:** `Blend(Seq*0.2+MLP*0.1+RF*0.5+XGB*0.2)`
- **Offline Held-Out Test (`n=750`):** Acc=`43.47%`, Macro-F1=`29.80%` *(benchmark-only `--target strict`: `54.67%`)*
- **Latest Live End-to-End Unseen Evaluation (`n=499`, balanced 5-lang):** Location Acc=**`45.49%`** (`Handshape=52.10%`, `Contact=59.12%`, `Compound=4.41%`, `XML Valid=100.0%`)

---

## 1. Chronological Progression Summary (Baseline → Latest Live)

| Stage / Milestone | Eval Mode | Scope (Unseen) | Overall Location | Per-Language Location | Notes |
| :--- | :--- | :---: | :---: | :--- | :--- |
| **Baseline (V8 Rules)** | Live End-to-End | `321` *(DGS+ISL)* | **`25.55%`** | DGS `26.2%`, ISL `24.4%` | Raw 2D screen thresholds; `Compound 2.49%` |
| **Pre-Tier-1 (`38-D` MLP+RF)** | Live End-to-End | `430` *(4 langs)* | **`26.74%`** | DGS `61.4%`, LSF `37.5%`, ISL `25.3%`, BSL `14.1%` | Lap-rest `synced_nd_dists` override dropped BSL |
| **Tier 1 (Apex/Linter/Eval Fixes)** | Live End-to-End | `443` *(5 langs)* | **`38.83%`** | DGS `61.4%`, LSF `43.0%`, GSL `37.0%`, BSL `35.0%`, ISL `30.3%` | `+12.09%` live gain; `Compound 4.29%` |
| **Tier 1 + ISL `702×702` Crop** | Live End-to-End | `99` *(ISL only)* | **`28.28%`** | ISL `28.3%` *(pre-retrain)* | Handshape improved `41.4% → 45.5%` |
| **Tier 2 (`46-D`, `unified`)** | Offline Cached | `750` *(5 langs)* | **`43.07%`** | DGS `54.55%`, LSF `52.43%`, GSL `41.90%`, ISL `37.37%`, BSL `34.55%` | CV `40.84%`; ISL `+7.07%` after crop |
| **Tier 3 (`54-D + TCN`, `unified`)** | Offline Cached | `750` *(5 langs)* | **`43.47%`** | DGS `63.64%`, LSF `56.80%`, GSL `39.52%`, BSL `34.03%`, ISL `33.33%` | CV `42.97%`; active production weights |
| **Tier 3 (`54-D + TCN`, `strict`)** | Offline Cached | `750` *(5 langs)* | **`54.67%`** | DGS `68.89%`, GSL `62.38%`, LSF `60.78%`, ISL `49.00%`, BSL `39.27%` | Close-only torso → `hamneutralspace` (`--no-save`) |
| **Tier 3 Live (`54-D + TCN`)** | Live End-to-End | `443` *(5 langs)* | **`44.24%`** | DGS `63.6%`, LSF `54.0%`, GSL `45.0%`, BSL `36.0%`, ISL `33.3%` | `51.64s/clip`, `Compound 4.29%` |
| **DGS Extra (`extra_videos/`)** | Live End-to-End | `56` *(never cached)* | **`55.36%`** | DGS `55.4%` *(100% unseen)* | `HS 66.07%`, `Symm 82.14%`, `Compound 5.36%` |
| **DGS Combined (`44 ref + 56 extra`)** | Live End-to-End | `100` *(DGS unseen)* | **`59.00%`** | DGS `59.0%` *(100% unseen)* | `HS 70.00%`, `Symm 86.00%`, `Compound 8.00%` |
| **Balanced 5-Lang Live (Latest)** | Live End-to-End | **`499`** *(5 langs)* | **`45.49%`** | DGS `59.0%`, LSF `54.0%`, GSL `45.0%`, BSL `36.0%`, ISL `33.3%` | `443` test + `56` extra (`0` train overlap), `53.56s/clip` |

---

## 2. Pooled 5-Fold Stratified CV (Zero Leakage, `n=3,002`)

| Model | Accuracy | Macro-F1 | Weighted-F1 |
| :--- | :---: | :---: | :---: |
| RegLocationMLP | 33.48% | 19.77% | 33.33% |
| RandomForest_400 | 40.77% | 24.62% | 36.75% |
| TemporalLocationNet | 36.68% | 22.85% | 36.35% |
| XGBoost | 40.51% | 24.49% | 37.49% |
| Blend(Seq*0.2+MLP*0.1+RF*0.5+XGB*0.2) | 42.97% | 26.48% | 39.78% |

## 3. Leave-One-Language-Out (LOLO) Cross-Lingual CV

| Unseen Language | Test Clips | Seq Acc | MLP Acc | RF(400) Acc | Blend Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| BSL | 953 | 26.86% | 26.76% | 32.63% | 33.16% |
| DGS | 228 | 33.77% | 42.54% | 49.56% | 52.19% |
| GSL | 1042 | 27.93% | 29.56% | 32.05% | 33.49% |
| ISL | 493 | 23.12% | 26.57% | 22.92% | 27.18% |
| LSF | 1036 | 29.15% | 31.37% | 40.15% | 37.26% |

## 4. Offline Held-Out 20% Test Breakdown by Language (`n=750`)

| Language | Test Clips | Accuracy | Macro-F1 |
| :--- | :---: | :---: | :---: |
| BSL | 191 | 34.03% | 12.30% |
| DGS | 44 | 63.64% | 37.52% |
| GSL | 210 | 39.52% | 28.68% |
| ISL | 99 | 33.33% | 14.38% |
| LSF | 206 | 56.80% | 46.36% |

- **Compound Breakdown:** Single-loc=`46.27%` (`n=549`) | Multi-loc=`35.82%` (`n=201`)

## 5. Offline Held-Out 20% Test Per-Class Report (`n=750`)
```
                 precision    recall  f1-score   support

       hamcheek       0.60      0.40      0.48        15
       hamchest       0.39      0.33      0.36       101
        hamchin       0.43      0.26      0.32        23
         hamear       0.31      0.36      0.33        11
        hameyes       0.50      0.20      0.29        10
    hamforehead       0.49      0.62      0.55        53
    hamhandback       0.38      0.21      0.27        14
     hamheadtop       0.50      0.20      0.29         5
        hamlips       0.44      0.56      0.49        32
        hamneck       0.33      0.10      0.15        21
hamneutralspace       0.49      0.65      0.56       229
        hamnose       0.43      0.25      0.32        12
        hampalm       0.36      0.40      0.38        45
   hamshoulders       0.38      0.38      0.38       101
 hamshouldertop       0.18      0.13      0.15        30
     hamstomach       0.36      0.25      0.30        16
   hamthumbball       0.00      0.00      0.00         2
   hamthumbside       0.00      0.00      0.00        13
   hamunderchin       0.50      0.10      0.17        10
   hamwristback       0.25      0.14      0.18         7

       accuracy                           0.43       750
      macro avg       0.37      0.28      0.30       750
   weighted avg       0.42      0.43      0.41       750
```

## 6. Latest Live End-to-End Unseen Evaluation (`499` Balanced 5-Lang Clips)

All `499` clips are verified strictly unseen by the Tier 3 weights (`443` from `test_split_video_keys` + `56` DGS `extra_videos/` clips with `0` overlap in `weights/location_features_cache.npz`). Avg runtime: **`53.56s/video`**, XML valid: **`100.00%`**.

| Dataset | Count | Handshape | Movement | Palm Ori | Pointing Dir | **Location** | Contact | Symmetry | Compound | XML Valid |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BSL** | `100` | `44.0%` | `10.0%` | `19.0%` | `25.0%` | **`36.0%`** | `56.0%` | `40.0%` | `4.0%` | `100.0%` |
| **DGS** (`44 ref + 56 extra`) | `100` | `70.0%` | `16.0%` | `49.0%` | `34.0%` | **`59.0%`** | `54.0%` | `86.0%` | `8.0%` | `100.0%` |
| **GSL** | `100` | `43.0%` | `8.0%` | `31.0%` | `31.0%` | **`45.0%`** | `57.0%` | `28.0%` | `0.0%` | `100.0%` |
| **ISL** | `99` | `43.4%` | `17.2%` | `26.3%` | `14.1%` | **`33.3%`** | `69.7%` | `17.2%` | `3.0%` | `100.0%` |
| **LSF** | `100` | `60.0%` | `20.0%` | `42.0%` | `29.0%` | **`54.0%`** | `59.0%` | `30.0%` | `7.0%` | `100.0%` |
| **Overall (`n=499`)** | **`499`** | **`52.10%`** | **`14.23%`** | **`33.47%`** | **`26.65%`** | **`45.49%`** | **`59.12%`** | **`40.28%`** | **`4.41%`** | **`100.00%`** |

### Subset Note: DGS `extra_videos/` (`56` Never-Cached Clips)
- `DGS Extra (n=56, 68.75s/clip)`: **Location `55.36%`**, Handshape `66.07%`, Movement `14.29%`, Palm Ori `51.79%`, Pointing Dir `32.14%`, Contact `46.43%`, Symmetry `82.14%`, Compound `5.36%`, XML `100.00%`.
- `DGS Reference Held-Out (n=44)`: **Location `63.6%`**, Handshape `75.0%`, Movement `18.2%`, Palm Ori `45.5%`, Pointing Dir `36.4%`, Contact `63.6%`, Symmetry `90.9%`, Compound `11.4%`, XML `100.00%`.
- `DGS Combined (n=100, 61.51s/clip)`: **Location `59.00%`**, Handshape `70.00%`, Movement `16.00%`, Palm Ori `49.00%`, Pointing Dir `34.00%`, Contact `54.00%`, Symmetry `86.00%`, Compound `8.00%`, XML `100.00%`.

> **Note:** On **2026-12-28**, `train_location_cache.py` was updated to include `DGS/extra_videos/` (`+818` real DGS clips total with `57` newly downloaded Dicta-Sign clips) and dataset CSV labels were cleaned across all 5 languages (`4,601` total paired clips on disk after recovering `BSL 350`). The weights and benchmark metrics above correspond to the **`3,780`-clip cache** (`2026-12-10/11`); re-running `train_location_cache.py --overwrite` and `train_location_model.py` will train on the expanded corpus.
