# 4-Language Palm Orientation — Blind Unseen Evaluation Report

**Dataset Folder:** [`signphono_v2/`](signphono_v2/) (`clean_corpus_v15.json`, `meinedgs_v15_clean_manifest.json`, `cache_rgb_holdcore_v15/`, `cache_hamer_mano_v15/`, `checkpoints/signphono_single_v15_final_calibrated.joblib`)  
**Previous Baselines Compared Against:** [`multilingual_continuous_palm_orientation_evaluation_report.md`](multilingual_continuous_palm_orientation_evaluation_report.md) (`v14`: 54.7% Exact / 88.6% Within-45° on the same 236 blind videos) and [`balanced_8tag_evaluation_report.md`](balanced_8tag_evaluation_report.md) (101 clips, 50.5% Exact / 86.1% Within-45°)  
**Current Blind Test Set:** **236 balanced unseen single-tag videos across 4 clean sign languages (`DGS`, `GSL`, `LSF`, `BSL`) covering ALL 8 HamNoSys palm tags** (`0` overlap with training or validation, zero test-set tuning; Overall Within-45° = **89.8% (212/236)**, Top-2 Accuracy = **80.1% (189/236)**)

> **Why Clean 4-Language Training + Upgraded ML Classifiers Matter (Same 236 Blind Unseen Videos):**
> - **Best Achieved with 3D Heuristics / Pure Geometry Alone (No ML):** `44.5%` Exact (`105/236`) | `81.8%` Within-45° (`193/236`) | `67.2%` of non-exact misses within 45° (`88/131`)
> - **Previous Mixed-Language Baseline (`v14`):** `54.7%` Exact (`129/236`) | `88.6%` Within-45° (`209/236`) | `74.8%` of non-exact misses within 45° (`80/107`)
> - **After Clean 4-Language Upgrades (Now):** **`58.9%` Exact (`139/236`, `+14.4%` vs Pure Geometry / `+4.2%` vs `v14`)** | **`89.8%` Within-45° (`212/236`)** | **`75.3%` of non-exact misses within 45° (`73/97`)** | **`80.1%` Top-2 (`189/236`)**

---

## 1. Tag-Wise Accuracy Comparison: Before (`v14`) vs. Now (236 Blind Unseen Videos)

| Palm Tag | Before Exact (`v14`) | Exact (236 Blind) | Exact Improvement | Non-Exact Misses Within-45° |
| :--- | :---: | :---: | :---: | :---: |
| `hampalml` | 70.0% (28/40) | **67.5%** (27/40) | -2.5% | **61.5%** (8/13) |
| `hampalmul` | 37.2% (16/43) | **32.6%** (14/43) | -4.7% | **100.0%** (29/29) |
| `hampalmu` | 89.7% (26/29) | **89.7%** (26/29) | 0.0% | 0.0% (0/3) |
| `hampalmur` | 66.7% (2/3) | **66.7%** (2/3) | 0.0% | **100.0%** (1/1) |
| `hampalmr` | 21.1% (4/19) | **26.3%** (5/19) | **+5.3%** | 21.4% (3/14) |
| `hampalmdr` | 22.2% (4/18) | **44.4%** (8/18) | **+22.2%** | **90.0%** (9/10) |
| `hampalmd` | 80.5% (33/41) | **82.9%** (34/41) | **+2.4%** | **71.4%** (5/7) |
| `hampalmdl` | 37.2% (16/43) | **53.5%** (23/43) | **+16.3%** | **90.0%** (18/20) |
| **All 8 Tags Total** | 54.7% (129/236) | **58.9%** (139/236) | **+4.2%** | **75.3%** (73/97) |

---

## 2. Testing Evaluation

| Tag | Test N | Exact Match | Overall Within-45° | Non-Exact Misses Within-45° | Top-2 Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `hampalml` | 40 | **67.5%** (27/40) | **87.5%** (35/40) | **61.5%** (8/13) | 85.0% (34/40) |
| `hampalmul` | 43 | **32.6%** (14/43) | **100.0%** (43/43) | **100.0%** (29/29) | 65.1% (28/43) |
| `hampalmu` | 29 | **89.7%** (26/29) | **89.7%** (26/29) | 0.0% (0/3) | 93.1% (27/29) |
| `hampalmur` | 3 | **66.7%** (2/3) | **100.0%** (3/3) | **100.0%** (1/1) | **100.0%** (3/3) |
| `hampalmr` | 19 | **26.3%** (5/19) | 42.1% (8/19) | 21.4% (3/14) | 47.4% (9/19) |
| `hampalmdr` | 18 | **44.4%** (8/18) | **94.4%** (17/18) | **90.0%** (9/10) | 83.3% (15/18) |
| `hampalmd` | 41 | **82.9%** (34/41) | **95.1%** (39/41) | **71.4%** (5/7) | 92.7% (38/41) |
| `hampalmdl` | 43 | **53.5%** (23/43) | **95.3%** (41/43) | **90.0%** (18/20) | 81.4% (35/43) |
| **All 8 Tags Total** | **236** | **58.9%** (139/236) | **89.8%** (212/236) | **75.3%** (73/97) | **80.1%** (189/236) |

### Language-Wise Breakdown (236 Blind Unseen Videos)

| Sign Language | Test N | Before Exact (`v14`) | New Exact | Exact Improvement | Overall Within-45° | Top-2 Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DGS`** (German) | 60 | 61.7% (37/60) | **66.7%** (40/60) | **+5.0%** | **95.0%** (57/60) | **90.0%** (54/60) |
| **`GSL`** (Greek) | 58 | 55.2% (32/58) | **63.8%** (37/58) | **+8.6%** | **89.7%** (52/58) | **81.0%** (47/58) |
| **`LSF`** (French) | 58 | 48.3% (28/58) | **51.7%** (30/58) | **+3.4%** | **86.2%** (50/58) | **75.9%** (44/58) |
| **`BSL`** (British) | 60 | 53.3% (32/60) | **53.3%** (32/60) | 0.0% | **88.3%** (53/60) | 73.3% (44/60) |
| **All 4 Languages Total** | **236** | **54.7%** (129/236) | **58.9%** (139/236) | **+4.2%** | **89.8%** (212/236) | **80.1%** (189/236) |

---

## 3. Improvements Made (Heuristics, Model Changes & Classifiers)

### 3.1 Hand-Tracking, Dataset Cleanup & 3D Geometry Improvements (Heuristics)
- **Focused training on the 4 clean European sign languages:** A 3D alignment audit showed that `DGS`, `MeineDGS`, `GSL`, `LSF`, and cleaned `BSL` follow consistent HamNoSys 4.0 standards, whereas `ISL` had `43%` mismatched `.sigml` files and `ASL_WLASL` used coarse 3-class labels. Removing `ISL`, `ASL_WLASL`, and the 60 worst lap-corrupted `BSL` training clips stopped the models from learning wrong palm tags.
- **Fixed the `MeineDGS` two-handed label bug (purged 205 poisoned clips):** Previously, our label reader accidentally attached the left (helper) hand's palm tag onto the dominant right hand on two-handed `MeineDGS` signs, injecting 119 false `hampalmr`, 50 false `hampalmur`, and 36 false `hampalmdr` labels (off by ~135°–140°). Re-parsing properly removed every poisoned label while recovering **986 clean single-tag videos** plus **563 physics-verified real multi-tag holds**.
- **Fixed the inward-pointing finger 3D flip bug:** When fingers point back toward the signer's chest (`ui`, `il`, `di`, `ir`), earlier geometry flipped both reference axes instead of only the sideways axis. Fixing this single sign error cut 3D angle errors sharply on inward signs (`hamextfingeril`: `48.6° → 32.8°`; `hamextfingerui`: `61.9° → 31.5°`; `hamextfingerdi`: `168.3° → 11.7°`).
- **Tuned angles to real human wrists instead of robotic 90° steps:** Measuring real signers on clean training clips showed people naturally rotate upward palms to around `+66°` (`u`) and downward palms to around `-71°` (`d`) rather than rigid `±90°`. Centering our 3D angle reference on natural human wrist posture reduced systematic diagonal drift.
- **Switched to crisp, higher-resolution active hold-core frames:** Instead of sampling uniform frames that include idle lap ramp-up and motion blur, we deterministically pick the sharpest, stillest active signing frames and crop them cleanly at `160×160` across all 4,557 cached clips.

### 3.2 Model Changes & Classifiers Used (Explained Simply)

**Trained on:** **3,315 clean single-tag real human videos** (`DGS`, `MeineDGS`, `GSL`, `LSF`, and cleaned `BSL`) + **563 physics-verified real holds** + **1,280 HaMeR-verified 3D-MANO hand poses** (`160` per tag) + **1,528 rotated 3D rare-direction poses** (`0` overlap with validation or the 236 blind test videos).

Instead of mixing rendered synthetic images directly into camera-based networks (which caused earlier models to spot synthetic skin textures as a shortcut), our upgraded system separates **pure 3D hand geometry** from **100%-real camera vision** and lets **five complementary decision makers** vote together:

1. **Pure-3D Hand Transformer (Zero Visual Shortcut):**
   - Reads only the 3D hand skeleton sequence over time — no RGB pixels at all — trained on real signs, 1,280 HaMeR-verified 3D-MANO hands, and 1,528 rotated 3D rare poses.
   - Because it only sees 3D joint positions and hand angles, synthetic and rotated rare-direction examples (`dr`, `r`, `ur`) transfer cleanly to real human signers without any synthetic appearance gap.
2. **Real-Only Dual-Stream Visual + 3D Backbones (`ConvNeXt-Tiny` & `Swin-Tiny` at `160×160`):**
   - Two different vision architectures — a convolutional hand+body network (`ConvNeXt-Tiny + ResNet-18`) and a pure hand Vision Transformer (`Swin-Tiny`) — trained strictly on **100% real human clips** so they never overfit to rendered hands.
   - Both average their top 3 training checkpoints (Model Soup) for steadier predictions and inspect each test video from 6 slightly shifted views at inference time.
3. **Multi-Family 3D Hand-Pose Ensemble:**
   - Combines six diverse classifiers (`SVM`, `LightGBM`, `CatBoost`, `XGBoost`, `ExtraTrees`, and a margin-aware `ResMLP`) across three specialized feature views: full real-video features, real + 3D-MANO hand features, and rotatable pure-3D features.
   - Averaging across different model families keeps single-classifier mistakes from swinging borderline poses.
4. **Perspective Angle Corrector (Circular SVR):**
   - Predicts the palm's continuous twist angle smoothly around the full 360° circle using finger direction and hand position in front of the body, pulling slightly off-angle poses back into the right 45° sector.
5. **16-Pair Boundary Tie-Breakers & Fair Prior Rebalancing:**
   - Sixteen small specialist yes/no classifiers settle the tightest neighboring pairs (such as `dl` vs `d` or `ul` vs `u`) whenever the main vote is close.
   - Finally, a single validation-fitted prior balance factor stops broad, common directions (`l`, `u`, `d`) from squeezing out narrower diagonal directions (`ul`, `dl`, `dr`, `r`) — driving the biggest exact jumps on **`hampalmdr` (`+22.2%`)**, **`hampalmdl` (`+16.3%`)**, and **`hampalmr` (`+5.3%`)** with zero test-set tuning.

---

## 4. Next Changes to Jump Accuracy Further

Seven of the 8 palm tags now sit between **`87.5%` and `100.0%` Within-45°** (with **`hampalmul` and `hampalmur` already at `100.0%` Within-45°**, and **Top-2 accuracy already at `80.1%`**). Five concrete next steps will push per-tag exact accuracy toward 70–80% and Within-45° toward 95–100%:

1. **Resolve the `hampalmr` upward-finger ambiguity (`26.3%` Exact, `42.1%` Within-45°):** This single tag accounts for nearly half of all remaining >45° errors. Almost half of failing `hampalmr` test clips have fingers pointing nearly straight up (`u`/`ul`) with the palm facing forward, where tilting fingers just ~15° flips the HamNoSys label by 90° (`d` ↔ `r`), while training has only 26 real single-tag `hampalmr` videos versus 875 `hampalmd`. Collecting **80–100 clean real `hampalmr` recordings** across upward and horizontal finger poses is the single highest-impact change.
2. **Convert `hampalmul` near-misses into exact hits (`32.6%` Exact, `100.0%` Within-45°):** Every single miss on `hampalmul` (`29/29`) is already strictly one 45° step away (`l` or `u`), because `ul` sits in a narrow `~27°–38°` band between them. Adding a dedicated `l / ul / u` fine-grained boundary model with forearm wrist-to-elbow cues will convert a large share of those 45° neighbors into exact matches.
3. **Convert `hampalmdr` and `hampalmdl` near-misses (`44.4%` & `53.5%` Exact, `94.4%` & `95.3%` Within-45°):** `90.0%` of misses on both downward diagonals already land directly next door (`d` or `l`/`r`). Adding 50–80 more real signer recordings of `hampalmdr` and `hampalmdl` across varied camera heights will lock in their exact boundaries.
4. **Expand real `hampalmur` coverage (`66.7%` Exact, `100.0%` Within-45° & `100.0%` Top-2):** Because `hampalmur` has very few natural test and training clips (`3` test clips), recording 20–30 real dominant-hand `hampalmur` clips will make its exact accuracy statistically rock-solid alongside its 100% Within-45° score.
5. **Audit mismatched datasets before re-adding & extend to rotating signs:** Fixing the mismatched `.sigml` annotations in `ISL` and expanding `ASL_WLASL` beyond coarse 3-class labels will allow those corpora to add clean signer diversity later — and pairing this upgraded single-tag model with our continuous multi-tag decoder will carry these gains over to rotating signs.
