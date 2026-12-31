# Anatomical Location Fixes: Chronological History, Simple Explanations, Results & Roadmap

> **Note:** This document is the single source of truth for everything related to the **Anatomical Location** module in `Active_Hybrid_Pipeline`. It explains **how the module works in plain English**, tracks every bug found, and records all training benchmarks and live test results in strict chronological order.
>
> For changes **outside** anatomical location (Handshape, Movement, Palm/Pointing, SiGML Grammar Linter, G-SiGML 3D Avatar Browser playback, runtime speedups, and balanced evaluation), see `OVERALL_PERFORMANCE_IMPROVEMENTS.md`.

---

## Plain-English Guide: What Changed & Why (Easy Overview)

**What is Anatomical Location?**  
It answers one question: *"Where on (or in front of) the signer's body does the main hand perform the sign?"* — for example `hamforehead` (forehead), `hamlips` (lips), `hamchest` (chest), `hamneutralspace` (air in front of torso), or `hampalm` (on the other hand's palm).

**Why did the original code get only `25.55%`?**
1. **Fixed screen boxes broke when cameras zoomed or moved:** It checked fixed coordinates like `y < 0.22 = forehead`, so zoomed-in or cropped videos missed the target completely.
2. **It looked at the wrist instead of the fingertips:** When fingertips touch the forehead, the wrist hangs down near the chin — so `hamforehead` got mislabeled as `hamchin`.
3. **Lap-rest hands hijacked predictions:** Most signers start and end videos with hands resting together in their lap. Because the old code looked at all frames (and had no elevation gate), a stationary lap-rest frame frequently beat the actual raised sign and falsely triggered `hampalm` / `hamthumbball`.
4. **Different datasets use different names for the same spot:** DGS calls non-touching chest signs `hamneutralspace`, while ISL/BSL/LSF/GSL often tag them `hamchest`/`hamshoulders` without `hamtouch` — plus aliases like `hamhead → hamforehead` or `hamteeth → hamlips`.

**How the latest Tier 2.5 + Tier 3 system solves this (step by step):**
1. **Build a signer-invariant body ruler (`Pose + HandLandmarker`):** Instead of raw screen pixels, distances are measured relative to the signer's own `shoulder_width`, `torso_height`, and `face_scale`. Every major body anchor is probed using **all 5 fingertips** as well as the palm/wrist.
2. **Lock ONE dominant hand across the whole video (`select_video_dominant_side()`):** Prevents the tracker from flipping mid-sign between left and right hand, and keeps the partner hand even when MediaPipe accidentally tags both hands with the same `"Right"`/`"Left"` label.
3. **Find the real sign apex & strip lap-rest frames (`compute_kinetic_apex()` + `segment_active_body_frames()`):** Only frames where the hand actually lifts above resting posture (`+0.12` elevation gate + `y_torso` / `rest_elev` active filter) are used as the active sign.
4. **Look at both a `54-D` snapshot AND a `24 × 45` motion sequence:**
   - **Tabular snapshot (`54-D`):** Captures apex pose geometry, minimum fingertip clearances across *all* active stroke frames (so early/late touches are never cut off), dedicated fingertip-only `neck`/`underchin` probes (so chin/lips stops impersonating neck), and start-to-end vertical trajectory progression.
   - **Temporal sequence (`24 × 45`):** Feeds `24` evenly spaced frames (`43` normalized coordinates/distances + `2` motion-velocity channels `dx, dy`) so signs that move between two locations can be understood over time.
5. **Blend 4 different classifiers (`TemporalLocationNet` + `RegLocationMLP` + `RandomForest` + `XGBoost`):** Uses a fast **Dilated `1D-TCN` + Multi-Pool** network for sequence patterns plus a residual MLP and two tree ensembles for tabular geometry, choosing blend weights strictly by leak-free 5-fold Cross-Validation.

---

## Chronological Summary at a Glance

| Date / Stage | Milestone | Scope & Key Metric | Report / Artifact |
| :--- | :--- | :--- | :--- |
| **Baseline (2026-11-30)** | Raw 2D threshold rules in V8 | **25.55%** (`82/321` DGS+ISL) | `test_results/ACCURACY_REPORT.md` |
| **Audit (2026-12-01)** | Deep root-cause diagnosis | Identified 9 code & geometry flaws | `ANATOMICAL_LOCATION_ANALYSIS.md` |
| **Phase 1 (2026-12-03)** | Linter + Pose Norm + 34-D MLP (DGS) | **45.08%** MLP / **55.74%** RF (DGS 5-fold CV, `n=122`) | Initial `RegLocationMLP` (`48-hidden`) |
| **Phase 2 (2026-12-06 AM)** | 5-Language Expansion (BSL/LSF/GSL) + 38-D + Blend | `3,782` paired clips (`3,780` cached) | [`weights/location_features_cache.npz`](weights/location_features_cache.npz) |
| **Phase 3 (2026-12-06 PM)** | Finger-Modifier Label Fix + Held-Out Eval | **41.60%** offline 5-lang test (`n=750`; **61.36%** DGS, **51.94%** LSF, **38.57%** GSL, **35.08%** BSL, **30.30%** ISL) | [`evaluation/location_training_report.md`](evaluation/location_training_report.md) |
| **Phase 4 (2026-12-06 Night)** | Live End-to-End HaMeR Run (Partial `test` split) | **26.74%** (`115/430`; `26.85%` on `432` JSON clips) — **DGS jumped `26.2% → 61.4%`, but BSL crashed `35.08% → 14.1%`** due to 6 verified bugs | `test_results/accuracies_updated_location.md` |
| **Phase 5 (2026-12-07)** | Tier 1 Pipeline, Apex & Evaluator Fixes *(Verified Live)* | **38.83%** live across **`443` unseen clips** (**BSL `14.1% → 35.0%`**, DGS `61.4%`, LSF `43.0%`, GSL `37.0%`, ISL `30.3%`) | `accuracies_tier1_test_5lang.md` |
| **Phase 6 (2026-12-10)** | ISL `702×702` Crop + Tier 2 (`46-D`) Trained + Audit | **43.07%** offline held-out test (`n=750`, **ISL `+7.07%` → `37.37%`**, **GSL `41.90%`**, DGS dipped `54.55%`); root causes & `fit_rf`/`dom_side` bugs fixed | `evaluation/LOCATION_TIER2_REVIEW_AND_PLAN.txt`, `accuracies_isl_cropped.md` |
| **Phase 7 (2026-12-10 – 12-12)** | **Tier 2.5 (`54-D`) + Tier 3 (`24×45` Dilated `1D-TCN` + 4-Model Ensemble) & Balanced 5-Lang Eval** | **`44.24%` live** (`n=443`) / **`45.49%` balanced 5-lang live** (`n=499`: DGS `59.0%` [44 ref `63.6%` + 56 extra `55.4%`], LSF `54.0%`, GSL `45.0%`, BSL `36.0%`, ISL `33.3%`); offline **`43.47%`** (`unified`) / **`54.67%`** (`strict`) | [`location_training_report.md`](evaluation/location_training_report.md), [`accuracies_all_tiers.md`](test_results/accuracies_all_tiers.md) |

---

## Stage 0 — Baseline (2026-11-30): Why the Original V8 Code Got `25.55%`

**Anatomical Location** answers: *"Where on (or in front of) the signer's body is the dominant hand articulating?"* (`hamforehead`, `hamchin`, `hamchest`, `hamshoulders`, `hamneutralspace`, `hampalm`, etc.).

In `test_results/ACCURACY_REPORT.md` (`321` videos: `202` DGS at `26.2%` + `119` ISL at `24.4%` = **`25.55%`** overall, `2.49%` compound sign match), the original V8 engine ([`pipeline_engine/local_hamer_pipeline.py`](pipeline_engine/local_hamer_pipeline.py)) had **9 concrete flaws** (detailed in `ANATOMICAL_LOCATION_ANALYSIS.md`):

1. **The modular `heuristics/` location files were dead code:** Despite log messages in [`run_pipeline.py`](run_pipeline.py), V8 never called `heuristics/upper_body_location.py`, `heuristics/head_face_location.py`, or `heuristics/hand_location.py`. It ran a 25-line raw-coordinate `if/elif` method without face or body detection.
2. **Fixed screen `(x, y)` cutoffs broke across camera framing:** Static thresholds (`y < 0.22`, `0.38 <= y < 0.52`, `|x - 0.5| > 0.22`) assumed studio framing (`nose_y ≈ 0.27`, `shoulder_y ≈ 0.41`, `mid_x ≈ 0.51`), failing on zoomed `DGS_vid/102_Bier.mp4` (`shoulder_y = 0.771`), off-center `DGS_vid/103_Bildtelefon.mp4` (`mid_x = 0.727`), and `ASL_WLASL` (`shoulder_y` up to `0.543`).
3. **Tracked only the wrist (`lms[0]`), ignoring fingertips:** When signing at `hamforehead` (`y ≈ 0.20`), the wrist sits at `y ≈ 0.34` → predicted as `hamchin` (`0/10` recall). Signing at `hamchin` put the wrist at `y ≈ 0.45` → `hamchest` (`13/15` failed).
4. **No Z-depth or clearance check collapsed `hamneutralspace` into `hamchest`:** `66/131` `hamneutralspace` signs became `hamchest`, inflating `hamchest` to **`168/321` (`52.3%`)** of all predictions with **`14.9%` precision**.
5. **Impossible `hamshoulders` box:** Requiring `y < 0.42 and abs(x - 0.5) > 0.22` excluded real shoulders (`|x - mid_x| ≈ 0.12–0.14`, `shoulder_y ≈ 0.40–0.42`), yielding **`5.7%` recall (`2/35`)**.
6. **16 of 23 GT labels were unreachable (`82/321 = 25.5%` guaranteed wrong):** The old `if/elif` block could output only 7 labels, missing all 36 hand-part signs (`hampalm`, `hamthumbside`, `hamwristback`, `hamhandback`, `hamthumbball`) and 11 head/body zones (`hamshouldertop`, `hamlips`, `hamstomach`, `hameyes`, `hamneck`, etc.).
7. **Four bugs in bimanual `hampalm` / `has_touch`:** Unsynchronized left/right wrist lists, strict `< 0.06` wrist-to-wrist threshold, contradictory `symmetry_type != "hamsymmlr"` blocker, and `process_video()` returning pre-override `pred_loc` instead of `final_loc`.
8. **Missing `"lms"` key in `hands_data`:** `dominant_hand.get("lms", detection_result.hand_landmarks[0])` always fell back to `hand_landmarks[0]`.
9. **Grammar linter overwrote `hamneutralspace` with `hamshoulders`:** [`heuristics/sigml_grammar_linter.py`](heuristics/sigml_grammar_linter.py) injected `if not loc: loc = "hamshoulders"` whenever neutral space was omitted (`90/90` corrupted) and dropped `hampalm`, `hamhandback`, `hamthumbball`, `hamthumbside`, `hamtongue`, `hamteeth`.

---

## Phase 1 (2026-12-03): Core Architecture, Pose Normalization & 34-D DGS Model

### 1.1 Changes Made & Reasons

1. **Fixed Grammar Linter ([`heuristics/sigml_grammar_linter.py`](heuristics/sigml_grammar_linter.py)):**
   - Added `weights/cwasa_token_map.json` fallback path (lines 20–24).
   - Added non-dominant hand and mouth locations (`hampalm`, `hamhandback`, `hamthumbball`, `hamthumbside`, `hampinkyside`, `hamtongue`, `hamteeth`) to `LOCATION_BODY_ARM_TOKENS` (lines 70–83).
   - Removed the fake `hamshoulders` injection when `loc` is absent / `hamneutralspace` (lines 248–256), preserving authentic CWASA/HamNoSys neutral-space omission.
2. **Added Body-Centric Normalization via MediaPipe Pose ([`pipeline_engine/local_hamer_pipeline.py`](pipeline_engine/local_hamer_pipeline.py)):**
   - Initialized `self.pose_detector = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=0, min_detection_confidence=0.4)` (lines 622–630; `static_image_mode=True` prevents cross-video tracking state leaks during batch runs, and `320px` resize keeps CPU overhead low).
   - Built body-normalized coordinates (`x_norm`, `y_torso` with `1.65 * shoulder_width` hip-crop fallback, `y_head`, and 12 anchor distances `dists_12` scaled by `face_scale` or `shoulder_width`).
3. **Tracked Active Fingertips, Fixed `"lms"` Key & Synced Both Hands (`local_hamer_pipeline.py`):**
   - Stored `"lms"` in `hands_data` (line 1067) and synchronized `lms` + `nondom_lms` per frame (lines 1077–1103), switching dominant hand to Left if Right rests low (`y > 0.70`) while Left is raised (`left_y + 0.12 < right_y`).
   - Replaced wrist-only coordinates with `act = 0.6 * furthest_tip + 0.4 * middle_mcp` plus multi-point probes `[wrist, mcp, thumb_tip, index_tip, middle_tip]`.
   - Fixed `process_video()` return dictionary & explainability to output `final_loc` and `final_rel` (lines 1535–1554), and updated [`run_pipeline.py`](run_pipeline.py) Stage 5 logging.
4. **Trained Initial 34-D `RegLocationMLP` on Clean DGS:**
   - Sampled a stratified `225`-video subset across 23 classes from the 321 baseline clips and extracted `34` scale-invariant features (`apex`, `onset`, `elbow/palm/pointing`, `dists_12`, bimanual distances, `path_span`).
   - Trained `RegLocationMLP` (`34 → 48 → Residual(48) → 13`, `LayerNorm`, `SiLU`, `Dropout(0.35/0.30)`, `RobustScaler` clipped to `[-5, 5]`, `AdamW`, `label_smoothing=0.08`, Gaussian input noise `σ=0.08`) using 5-fold Stratified CV on classes with `≥ 3` samples (`n=122` DGS, `13` classes; `n=219` DGS+ISL, `18` classes).

### 1.2 Phase 1 Results & Key Discovery (DGS vs. ISL Label Contradiction)

Checking ground-truth labels against `gt_touch` exposed why mixing raw DGS and raw ISL degraded accuracy:

| Dataset | `hamneutralspace` Share | `hamchest` (`gt_touch=True`) | `hamshoulders` (`gt_touch=True`) | `hamshouldertop` (`gt_touch=True`) | Impact |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **DGS** (`n=202`) | `50.5%` | `3.5%` (**`100%` touch**) | `9.4%` (`47.4%` touch) | `0.5%` | Non-touching frontal signs cleanly labeled `hamneutralspace`. |
| **ISL** (`n=119`) | `24.4%` | `22.7%` (**`48.1%` touch**) | `13.4%` (**`12.5%` touch**) | `10.1%` (**`8.3%` touch**) | Non-touching frontal signs often labeled `hamchest` / `hamshoulders` / `hamshouldertop`. |

**5-Fold Stratified CV Results (Phase 1):**

| Model Tested | DGS-Only (`n=122`, 13 classes) | Combined DGS+ISL (`n=219`, 18 classes) | Notes |
| :--- | :---: | :---: | :--- |
| **Old Raw Thresholds (Baseline)** | `13.18%` | `19.11%` (Macro-F1: `4.05%`) | Collapsed into `hamchest` |
| **Body-Norm Rules (Unlearned)** | `18.60%` (Macro-F1: `10.16%`) | `16.00%` (Macro-F1: `4.64%`) | Hard cutoffs miss borderline regions |
| **Logistic Regression** | — | `28.31%` (Macro-F1: `26.35%`) | Linear boundaries underfit |
| **Naive MLP (`128 → 64`)** | — | `29.68%` (Macro-F1: `26.68%`) | Overfit on ~175 train samples |
| **`RegLocationMLP (34 → 48 → 48)`** | **`45.08%`** (Macro-F1: `40.87%`) | `30.59%` (Macro-F1: `23.85%`) | `3.4×` DGS baseline (`hamchin` `0.75`, `hameyes` `0.67`, `hampalm` `0.61`) |
| **HistGradientBoosting** | `38.52%` (Macro-F1: `28.21%`) | `36.53%` (Macro-F1: `29.71%`) | Strong on larger combined set |
| **XGBoost (`depth=3, reg=2`)** | `48.36%` (Macro-F1: `41.06%`) | `35.62%` (Macro-F1: `22.38%`) | Beat MLP on small DGS |
| **ExtraTrees (`400` trees)** | `54.10%` (Macro-F1: `47.18%`) | `31.96%` (Macro-F1: `26.16%`) | Strong on small tabular set |
| **`RandomForest (400)`** | **`55.74%`** (Macro-F1: **`47.30%`**) | `32.88%` (Macro-F1: `25.62%`) | Best single model on DGS (`hamforehead` `0.92` F1) |
| **Hybrid Blend (`MLP + RF + XGB`)** | `48.36%` (Macro-F1: `43.15%`) | **`36.99%`** (Macro-F1: **`29.74%`**) | Best on mixed DGS+ISL |

**Verified single-video trace (`21_EINVERSTANDEN1.mp4`, GT `hamforehead`, `has_touch=True`):**
- *Before:* Wrist `Elevation=0.658` → `wrist_y=0.342` → **`hamchin`**, `has_touch=False`.
- *After (Phase 1):* Active fingertips + `d_forehead` + `RegLocationMLP` → **`hamforehead` + `hamtouch`** (`SiGML Valid XML: True`).

---

## Phase 2 (2026-12-06 Morning): 5-Language Dataset Expansion, Label Unification & `38-D` Ensemble

*(Consolidating the corpus expansion and pipeline plan originally tracked in `LOCATION_IMPROVEMENT_PLAN.md`.)*

### 2.1 Corpus Inventory & Why GSL Was Selected (`FYP-DataSet/`)

To overcome the small `n=122` DGS bottleneck, word-level paired `.mp4` + HamNoSys `.sigml` dictionaries were downloaded from the University of Hamburg **Dicta-Sign Basic Lexicon** portal:

| Language | `.mp4` Videos | `.sigml` Files | Paired Cache Clips | Cleaning & Key Characteristics |
| :--- | :---: | :---: | :---: | :--- |
| **DGS (German)** | `730` (`500` `videos/` + `230` `reference_videos/`) | `989` | `228` | Cleanest `hamneutralspace` vs. touching `hamchest`; small rare-zone counts (`< 10`). |
| **ISL (Indian)** | `711` (`619` + `92` `testing/`) | `848` | `498` | Diverse signers; non-touching frontal signs often labeled `hamchest`/`hamshoulders`/`hamshouldertop`. |
| **BSL (British)** | **`964`** | **`964`** | `964` | Dropped `22` broken `0–1` frame placeholders, trimmed every clip before its front-to-sideways shot cut (`ratio ≥ 4×`, median `5.88s → 3.08s`), renumbered `1..964`. Rich in `hamneck` (`52`), `hamunderchin` (`20`), `hampalm` (`51`), but torso tags have `has_touch=True` only `35%–54%` (`hamshouldertop` `35%`, `hamshoulders` `39%`, `hamchest` `54%`). |
| **LSF (French)** | **`1,045`** | **`1,045`** | `1,044` | Clean single-angle clips (`1.56s–4.12s`, median `2.40s`); `hamforehead` `58`, `hamlips` `45`, `hampalm` `50`; torso `has_touch=True` only `20%–39%` (`hamshouldertop` `20%`, `hamchest` `38%`, `hamshoulders` `39%`). |
| **GSL (Greek)** | **`1,046`** | **`1,046`** | `1,046` | Selected over Spanish `LSE` (no public URL) and `BOBSL`/`Auslan`/`Corpus NGT` (gloss-only, no HamNoSys `.sigml`). Same Dicta-Sign HamNoSys format (`~75.8 KB`/clip), completing the 5-language corpus. |
| **ASL (`WLASL`)** | `278` | `0` | `0` | No `.sigml` ground truth; used only for framing/handshape tests. |

- **Total Paired Discovery:** `3,782` video + SiGML pairs across DGS, ISL, BSL, LSF, and GSL (`3,780` extracted cleanly into [`weights/location_features_cache.npz`](weights/location_features_cache.npz), `2` skipped).

### 2.2 Architecture, Unification & `34-D → 38-D` Upgrade

1. **Shared `compute_body_frame_features_from_landmarks()` & `build_location_feature_vector(..., target_dim=38)` ([`local_hamer_pipeline.py`](pipeline_engine/local_hamer_pipeline.py#L251-L426)):**
   - Added 4 features (`34-D → 38-D`): `pose_lr_wrist_dist` & `min_pose_lr_wrist_dist` (normalized distance between Pose wrists `plm[15]` and `plm[16]`), plus `world_wrist_z_rel` & `min_world_wrist_z_rel` (Pose world-landmark wrist Z relative to shoulder midpoint).
   - Shared feature code between [`train_location_cache.py`](train_location_cache.py) and live inference while keeping backwards compatibility for `34-D` checkpoints.
2. **Unified Torso Label Convention (`unified`) in `train_location_cache.py`:**
   - Parsed `<hamnosys_manual>` skipping the non-dominant branch inside `hamparbegin ... hamplus ... hamparend`.
   - Mapped non-touching torso zones (`hamchest`, `hamshoulders`, `hamshouldertop`, `hamstomach`, `hambelly` without `hamtouch` or `hamclose`) into `hamneutralspace` (`12/228` DGS `5.3%`, `110/498` ISL `22.1%`, `159/964` BSL `16.5%`, `224/1,044` LSF `21.5%`, `164/1,046` GSL `15.7%` unified).
3. **Scaled Classifier & Ensemble ([`train_location_model.py`](train_location_model.py)):**
   - Scaled `RegLocationMLP` from `48 → 96` hidden units (`38 → 96 → Residual(96) → 20`) with inverse-square-root class weighting and `K=2` precomputed training augmentations (`±8%` scale, `±5°` tilt, small landmark jitter) inside training folds only.
   - Loaded [`weights/v8_location_rf.joblib`](weights/v8_location_rf.joblib) alongside [`weights/v8_location_mlp.pth`](weights/v8_location_mlp.pth) via [`weights/v8_location_meta.json`](weights/v8_location_meta.json) (`mlp_weight = 0.2`, RF weight `0.8`).

---

## Phase 3 (2026-12-06 Afternoon): Finger-Modifier Label Pollution Fix & Offline Verification

### 3.1 Diagnostic Catch & Fix (`+5.99%` Offline Gain)

In the initial `3,736`-clip benchmark (`23` classes, `35.61%`), inspection showed `KNOWN_LOC_TAGS` in [`train_location_cache.py`](train_location_cache.py) accidentally included **finger handshape tokens** (`hamindexfinger`, `hammiddlefinger`, `hamringfinger`, `hampinky`, `hamthumb`). Signs like `104_PAUSE1.mp4` (`hamfist hamindexfinger hamfingerhookmod ...`) were mislabeled as `hamindexfinger` across ~`645+` clips.
- **Fix:** Switched `KNOWN_LOC_TAGS` in `train_location_cache.py` (line 72) to reuse `LOCATION_BODY_ARM_TOKENS` from `sigml_grammar_linter.py` and re-extracted `weights/location_features_cache.npz`.

| Offline Benchmark (`38-D` Unified, `min_count=12`) | Classes | `RegLocationMLP (96)` | `RandomForest (400)` | `Blend (0.2*MLP + 0.8*RF)` |
| :--- | :---: | :---: | :---: | :---: |
| **Before Label Fix** *(with finger tokens)* | `23` | `27.98%` *(F1 `19.96%`)* | `34.14%` *(F1 `23.40%`)* | `35.61%` *(Macro-F1 `26.13%`)* |
| **After Label Fix** *(clean body/arm locations)* | `20` | **`34.00%`** *(F1 `23.66%`)* | **`39.73%`** *(F1 `25.33%`)* | **`41.60%`** *(Macro-F1 `27.64%`, Weighted-F1 `39%`)* |

### 3.2 Strict Zero-Leakage Offline Results (`3,752` Clips, `20` Classes)

Recorded in [`evaluation/location_training_report.md`](evaluation/location_training_report.md) (`Train+CV = 3,002` clips, `Held-Out Test = 750` clips):

- **5-Fold Pooled CV (`n=3,002`):** `RegLocationMLP` = `34.51%`, `XGBoost` = `38.77%`, `HistGradientBoosting` = `38.87%`, `RandomForest (400)` = `39.37%`, **`Blend (MLP*0.2 + RF*0.8)` = `39.84%`** (Macro-F1: `25.99%`).
- **Leave-One-Language-Out (LOLO) Cross-Lingual Generalization (`Blend`):**
  - Unseen **DGS** (`n=228`): **`47.37%`** | **LSF** (`n=1,036`): **`37.45%`** *(RF `37.74%`)* | **BSL** (`n=953`): **`30.01%`** | **GSL** (`n=1,042`): **`29.65%`** | **ISL** (`n=493`): **`25.56%`**.
- **Unseen 20% Held-Out Test Split (`n=750`, cached features):**

| Language | Unseen Test Clips | Baseline (`ACCURACY_REPORT.md`) | Offline `RegLocationMLP (96)` | Offline `RandomForest (400)` | Offline `Blend (0.2/0.8)` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DGS** | `44` | `26.2%` | `40.91%` | `59.09%` | **`61.36%`** |
| **LSF** | `206` | — | `41.75%` | `50.49%` | **`51.94%`** |
| **GSL** | `210` | — | `36.67%` | `34.76%` | **`38.57%`** |
| **BSL** | `191` | — | `27.75%` | `34.55%` | **`35.08%`** |
| **ISL** | `99` | `24.4%` | `21.21%` | `29.29%` | **`30.30%`** |
| **Overall (5 Langs)** | **`750`** | `25.55%` *(DGS+ISL only)* | `34.00%` | `39.73%` | **`41.60%`** *(Weighted-F1 `39%`)* |

- Also updated [`run_bulk_testing.py`](run_bulk_testing.py) (`--split {all,test,baseline}`, `--json_name`, `--report_name`, BSL/LSF/GSL loaders) and [`calculate_accuracy.py`](calculate_accuracy.py) (`--report-name`).

---

## Phase 4 (2026-12-06 Night): Live End-to-End Test Results & Why Accuracy Showed Only `~1%` Gain (`25.55% → 26.74%`)

### 4.1 What Actually Happened in `test_results/accuracies_updated_location.md`

Running `run_bulk_testing.py --dataset all --split test` averaged **`56.93s` per video** (~`6.8` hours for 430 clips; `432` saved in `test_results/batch_predictions_updated_location.json` before stopping ahead of GSL and the remaining `108` LSF clips).

**Direct Comparison: Baseline vs. Offline Cached Model vs. Live End-to-End Run (on the Exact Same `432` Clips):**

| Dataset | Clips in Updated Run | Baseline (`ACCURACY_REPORT.md`) | Offline Cached (`Blend 0.2/0.8`) | Live Pipeline (`batch_predictions_updated_location.json`) | Live Drop vs. Offline |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **DGS** | `44` | `26.2%` *(202 clips; `22.5%` on 40 overlapping)* | **`61.36%`** | **`61.36%`** *(61.4% in MD)* | **`0.00%`** (`+35.2%` vs. baseline!) |
| **LSF** | `98` *(`96` in MD)* | — | **`51.02%`** | `37.76%` *(`37.5%` in MD)* | **`-13.26%`** (`14` offline-correct failed) |
| **ISL** | `99` | `24.4%` *(119 clips; `14.3%` on 21 overlapping)* | **`30.30%`** | `25.25%` *(`25.3%` in MD)* | **`-5.05%`** (`12` offline-correct failed) |
| **BSL** | **`191`** *(44% of run!)* | — | **`35.08%`** | **`14.14%`** *(`14.1%` in MD)* | **`-20.94%`** (`47` offline-correct failed!) |
| **Overall** | **`432`** *(`430` in MD)* | `25.55%` *(DGS+ISL only)* | **`40.28%`** | **`26.85%`** *(`26.74%` at 430)* | **`-13.43%`** |

> [!IMPORTANT]
> **Key Reality Check:** On **DGS**, live accuracy actually surged from **`26.2% → 61.4%`** (and on DGS+ISL combined `n=143`, from **`25.55% → 36.36%`**). The headline report appeared to show only `+1.19%` (`25.55% → 26.74%`) for **two compounding reasons**:
> 1. **140 non-handpart predictions were corrupted into `hampalm`/`hamthumbball`/`hamwristback` at live runtime**, dropping overall accuracy on those 432 clips from **`40.28%` → `26.85%`** (`-13.43%`), and
> 2. **44% of the 430 evaluated clips were BSL (`n=191`)**, where BSL crashed **`35.08% → 14.14%`**.

---

### 4.2 All Verified Mistakes in the Codebase (Root Causes of the `26.74%` Live Output & `41.60%` Offline Ceiling)

#### A. Critical Live-Pipeline & Evaluation Bugs (Explaining the `40.28% → 26.85%` Crash)

1. **Mistake #1 (`-13.43%` Overall / `-20.94%` BSL): Unfiltered `synced_nd_dists` Post-Hoc Override Reads Lap-Rest Frames (`local_hamer_pipeline.py:1419-1441`)**
   - *Code bug:* `_predict_location_mlp()` computes features using `active = [b for b in valid if b["y_torso"] < 0.75]`. Immediately afterward, lines `1420-1441` gather `synced_nd_dists = [bf for bf in frame_body_feats if bf is not None and bf["has_nd"] > 0.5]` **across ALL frames with ZERO `y_torso` or stroke-window filter**, and whenever `min_nd_wri < 0.65`, `min_nd_thumb < 0.60`, or `min_nd_palm < 0.85`, unconditionally overwrite `hamneutralspace` / `hamchest` → `hamwristback` / `hamthumbball` / `hamthumbside` / `hampalm`.
   - *Why it broke:* In BSL/LSF/ISL videos, signers begin and end clips with hands clasped/resting together at the lap/waist (`Elevation = 0.10–0.18`). Even though `live32_mlp` correctly predicted `hamneutralspace` on `BSL::21_air_n_2`, `58_bad_a_1`, `82_large_a_1`, `158_color_n_1`, `27_already_r_1`, `109_but_c_1`, `DGS::101_AST3`, and `LSF::125_VOITURE`, `synced_nd_dists` saw the lap rest frames (`BSL_58_bad_a_1_trace.txt` frames 01–03 & 18–32; `LSF_501_HABITER_trace.txt` frames 07–08 & 27–28) and overwrote them to `hampalm`/`hamthumbball`. Furthermore, the `38-D` `MLP+RF` ensemble *already* uses `min_nd_palm`, `min_nd_wri`, `min_nd_thumb`, and `pose_lr_wrist_dist` as inputs, making this hard-coded override redundant and destructive.
   - *Measured impact across 432 live clips:*
     - **`BSL` (`n=191`):** **`111` (`58.1%`)** predicted as hand-parts (`80 hampalm`, `16 hamthumbball`, `12 hamwristback`, etc.), **`97` false positives** (`75` shifted directly from offline `hamneutralspace`: `55 → hampalm`, `10 → hamthumbball`, `10 → hamwristback`).
     - **`LSF` (`n=98`):** **`30` (`30.6%`)** predicted as hand-parts, **`24` false positives** (`22` shifted from offline non-handpart predictions).
     - **`ISL` (`n=99`):** **`21` (`21.2%`)** predicted as hand-parts, **`19` false positives** (`18` shifted from offline non-handpart predictions).
     - **`DGS` (`n=44`):** **`7` (`15.9%`)** predicted as hand-parts, **`3` false positives** (`4` shifted from offline non-handpart predictions).
     - **Total across 432 clips:** **`140`** offline non-handpart predictions shifted to hand-parts at live runtime (`143` false hand-part predictions vs. ground truth: `97` BSL + `24` LSF + `19` ISL + `3` DGS).

2. **Mistake #2: HaMeR Root-Centered `kps_3d[0]` Used for Apex Velocity (`local_hamer_pipeline.py:1137, 1157, 1196, 1221-1228`)**
   - *Code bug:* `raw_wrist_trajectories` stores `kps_3d[0]` from HaMeR `out['pred_keypoints_3d']`. In `hamer/models/hamer.py#L129` and `mano_wrapper.py`, `pred_keypoints_3d` is in **local wrist-centered MANO space** without `pred_cam_t` translation. Thus `kps_3d[0]` only shifts by tiny ~1–2 cm offsets under `global_orient` hand rotation, NOT arm translation through space! Dividing `velocities` by `max(velocities)` turns wrist-rotation jitter into `norm_vel = 1.0`, whereas `train_location_cache.py:324-328` computes velocity from **2D MediaPipe `wrist_2d_list`**.
   - *Secondary effect:* Because `Score(t) = elevations[t] - 1.2 * norm_vel[t]` has no minimum elevation gate, a stationary lap rest frame (`Elevation = 0.107, Velocity = 0.030 → Score = 0.071`) beat the actual shoulder sign (`Elevation = 0.375, Velocity = 0.296 → Score = 0.020`) in `BSL_27_already_r_1_trace.txt` (Frame 18/32 selected instead of Frame 09–10!) and `BSL_109_but_c_1_trace.txt` (Frame 13/32 selected at `Elevation = 0.226`). This also corrupts `detect_trajectory_curvature()` (line 1373) and `hamsmallmod` `max_displacement` (line 1458).

3. **Mistake #3: 32-Frame `np.linspace` Subsampling Mismatch (`train_location_cache.py:232` vs. `local_hamer_pipeline.py:1118-1120`)**
   - *Code bug:* `train_location_cache.py:232` uses `stride = max(1, total_frames // 32) if total_frames > 36 else 1` and keeps **all** frames after striding (`37–62` frames for `37–71`-frame BSL/LSF/GSL clips). `local_hamer_pipeline.py:1118-1120` additionally caps `frame_items` via `np.linspace(..., 32)`.
   - *Measured impact:* Even with 2D velocity matched, this changes `T`, `apex_idx`, `onset_slice`, and `min_*` statistics, producing `max_feat_diff = 6.325` on `BSL::27_already_r_1.mp4` and `5.961` on `LSF::125_VOITURE.mp4`.

4. **Mistake #4 (`-3.7%` Artificial Evaluation Penalty): `run_bulk_testing.py` Skips `canonicalize_location()` & Dominant `.sigml` Parsing (`run_bulk_testing.py:308-315`)**
   - *Code bug:* `train_location_cache.py:52-135` canonicalizes aliases (`hamhead → hamforehead`, `hamearlobe → hamear`, `hameyebrows → hameyes`, `hamteeth/hamtongue/hammouth → hamlips`, `hamnostrils → hamnose`, `hambelowstomach → hamstomach`) and extracts the dominant branch from `.sigml`. `run_bulk_testing.py:308-315` only merges non-touching torso zones and reads raw CSV `location` strings.
   - *Measured impact:* **`50`** of `432` ground-truth labels in `batch_predictions_updated_location.json` differed from cache `y_unified`, and **`16` correct canonical predictions** (`3.7%` of the 432 clips; e.g., `LSF::372_FILLE.mp4`: GT `hameyebrows`, Pred `hameyes`; `BSL::146_cigarette_n_1.mp4`: GT `hamteeth`, Pred `hamlips`) were scored `loc_match = False`! Simply canonicalizing GT aliases alone raises the live 432-clip score from **`26.85%` (`116/432`) → `28.47%` (`123/432`)**, and aligning `.sigml` dominant-branch parsing recovers the remaining mismatches. Also `gt_loc in pred_loc` at line 315 is an unsafe substring check (`"hamhead" in "hamheadtop"` evaluates `True`).

5. **Mistake #5: `n_jobs=-1` RandomForest Overhead During Single-Sample Inference (`train_location_model.py:116`, `local_hamer_pipeline.py:662, 866`)**
   - `fit_rf()` saves a **63.7 MB** `v8_location_rf.joblib` (`400` unpruned depth trees fitted on `9,006` augmented rows) with `n_jobs=-1`, causing thread-pool spawn overhead on every single video in `run_bulk_testing.py`.

---

#### B. Deeper Feature, Landmark & Dataset Mistakes (Explaining Why Offline Model Capped at `41.60%`)

6. **Mistake #6: `y_torso < 0.75` Filter Still Leaks Lap-Rest Frames into `build_location_feature_vector()` (`local_hamer_pipeline.py:391-405`)**
   - *Measured evidence:* In `BSL::58_bad_a_1.mp4`, clasped hands resting in the lap (`wy = 0.893`) yield **`y_torso = +0.730` and `+0.732`**, which **pass `< 0.75`**!
   - Across `location_features_cache.npz`:
     - **`70.7%` of BSL clips** and **`37.5%` of LSF clips** have `onset_y_torso > 0.35` (BSL median `onset_yt = +0.575`), meaning `onset_slice` captures **lap rest**, not sign onset.
     - Because `min_dists_12` and `min_nd_palm` take global minimums across all `active` frames, **`85.6%` of BSL `hamneutralspace` clips** in the training cache have `min_nd_palm < 0.85` (and `36.4%` have `min_nd_wri < 0.65`) vs. `16.8%` / `0.8%` in DGS — directly explaining why BSL offline accuracy was only `35.08%` vs. DGS `61.36%`.
     - **`30.2%` of BSL clips** in the cache even have `apex_y_torso > 0.35`.

7. **Mistake #7: Handedness Collision Drops Second Hand & Per-Frame Selection Flips Dominant Hand (`local_hamer_pipeline.py:1077-1093`, `train_location_cache.py:272-284`)**
   - When MediaPipe labels **both** detected hands `"Right"` (observed in `DGS::101_AST3.mp4` frames 22, 23, 26, 31, 32, 34, 36), `elif right_hands: dominant_hand = max(...); nondom_hand = None` **discards the second hand (`has_nd = 0.0`)**.
   - Conversely, in one-handed BSL signs where the non-signing hand sits visible in the lap (`BSL::58_bad_a_1`), `mean_has_nd` stays `0.889`, and per-frame switching causes `dom_is_right` to oscillate mid-clip.

8. **Mistake #8: `world_wrist_z_rel` Cannot Separate `hamchest` Touch vs. `hamneutralspace` Hover (`local_hamer_pipeline.py:322-333`) + Cross-Corpus Unification Leakage (`train_location_cache.py:128`)**
   - *Measured evidence across `3,780` clips:* Median `world_wrist_z_rel` is `-0.892` (`hamneutralspace`), `-0.886` (`hamchest`), and `-0.874` (`hamshoulders`) — only `0.006` separation (`0.6%` of shoulder width), while HaMeR's `pred_cam_t` (`tz`) is discarded (`line 1137`).
   - *Unification leak:* `train_location_cache.py:128` checks `("hamtouch" in dom_tags) or ("hamtouch" in all_tags)`, so if Phase 2 or two-hand contact has `hamtouch`, a non-touching Phase 1 `hamchest`/`hamshoulders` stays un-unified. Meanwhile, `hamneutralspace` still makes up `52.2%` of DGS vs. only `20.1%` of GSL and `28.4%` of LSF — leaving cross-lingual labeling conflict across the `57%` torso subset (`2,133 / 3,752` clips).

9. **Mistake #9: Missing Neck/Underchin Anchors, Ring/Pinky Probes & 3D Hand Separation (`local_hamer_pipeline.py:288-303, 348-365`)**
   - `dists_12` has **no `neck` anchor** (`0.5*(chin + sh_mid)`) and **no `underchin` anchor**, despite `hamneck` (`79` clips in cache, `52` in BSL) being a major class (`19%` offline recall).
   - `pts_probe` omits ring (`16`) and pinky (`20`) fingertips, and `d_chest` / `d_stomach` only check `act` instead of `min_d(anchor, sh_w)`.
   - `nd_palm_d` is purely 2D `(x, y)` distance, causing hands separated in Z-depth to trigger false `< 0.85` palm overlaps.

10. **Mistake #10: Sequential Compound Signs (`<hamplus/>` at `par_depth==0` & `hamreplace <loc2>`) + Stale Logs/Hardcoded Rules:**
    - `parse_sigml_dominant_location()` only splits parallel branches inside `<hamparbegin/>` and picks `dom_locs[0]`, whereas **`21.5%–36.5%` of non-DGS `.sigml` files contain multiple distinct locations** (`GSL: 382/1,046 = 36.5%`, including `226` (`21.6%`) sequential `<hamplus/>` compounds at `par_depth==0`; `BSL: 236/964 = 24.5%`; `LSF: 233/1,045 = 22.3%`; `ISL: 182/848 = 21.5%` — vs. only **`44/989 = 4.4%`** in `DGS`!). Because `apex_idx` maximizes elevation across the whole clip, sequential compounds (e.g., `LSF::2_OU_ETRANGER`: Phase 1 `hamchest` → Phase 2 `hamheadtop`) pair a Phase-1 label with Phase-2 (`hamforehead`) features.
    - [`run_pipeline.py#L118`](run_pipeline.py#L118) still prints `"34-D RegLocationMLP"` instead of `38-D + RF blend`, and `local_hamer_pipeline.py:1270` hardcodes `has_touch = True` from predicted class name alone.
    - `train_location_model.py:353` only compares `Blend` vs. `MLP` (never allowing standalone `RF`, `XGBoost`, or a `RF+XGB+HGB+MLP` blend) and passes duplicated `X_aug` rows to `RandomForest`, bloating `v8_location_rf.joblib` to `63.7 MB`.

---

## Phase 5 (2026-12-07): Tier 1 Pipeline, Apex, Evaluator & Balanced Sampling Fixes Applied

### 5.1 Changes Implemented & Reasons
1. **Gated `synced_nd_dists` Post-Hoc Override ([`local_hamer_pipeline.py`](pipeline_engine/local_hamer_pipeline.py#L1460-L1486)):**
   - Guarded the `synced_nd_dists` contact rewrite with `if mlp_loc is None:` and constrained it to `[apex_idx-2 : apex_idx+3]` with `y_torso < 0.45` and `elev > 0.25`. When the trained `LocationMLP+RF` ensemble is active, lap-rest frames no longer overwrite `hamneutralspace`/`hamchest` into false hand-parts (`hampalm`/`hamthumbball`/`hamwristback`).
2. **2D Wrist Apex Velocity + Full-Stride Location Parity Without Slowing HaMeR ([`local_hamer_pipeline.py`](pipeline_engine/local_hamer_pipeline.py#L381-L404), [`#L1142-L1208`](pipeline_engine/local_hamer_pipeline.py#L1142-L1208), [`#L1260-L1270`](pipeline_engine/local_hamer_pipeline.py#L1260-L1270)):**
   - Added `compute_kinetic_apex()` computing velocity from 2D screen-space `raw_wrist_2d` (replacing HaMeR root-centered `kps_3d[0]`) with a minimum elevation gate (`elev > min(elev) + 0.12`, with fallback when flat).
   - Computed `loc_body_feats` via MediaPipe Pose on all strided frames before capping `frame_items` to `32` frames for HaMeR ViT (reusing `item["body_feats"]` so Pose runs once per frame and HaMeR CPU runtime stays unchanged), while matching [`train_location_cache.py`](train_location_cache.py) sampling.
   - Set `self.location_rf.n_jobs = 1` at load time ([`local_hamer_pipeline.py#L685-L687`](pipeline_engine/local_hamer_pipeline.py#L685-L687)) to eliminate per-video thread-pool spawn overhead, and updated [`run_pipeline.py`](run_pipeline.py#L117-L118) Stage 5 log text to `38-D RegLocationMLP + RandomForest`.
3. **Evaluation Canonicalization & Balanced `--per_lang` Sampling ([`run_bulk_testing.py`](run_bulk_testing.py)):**
   - Added `_resolve_sigml_path()` and reused `parse_sigml_dominant_location()`, `canonicalize_location()`, and `TORSO_ZONES` from `train_location_cache.py` plus exact equality (`gt_loc == pred_loc`).
   - Added comma-separated `--dataset` support (e.g., `dgs,isl,bsl,lsf`), `--per_lang N`, and deterministic seeded sampling (`--seed 42`) applied after `--split` filtering.

### 5.2 Phase 5 Verification Results
- **Syntax & Import Compilation (`py_compile`):** Passed for `local_hamer_pipeline.py`, `run_pipeline.py`, and `run_bulk_testing.py`.
- **Ground-Truth Canonicalization Parity (`3,780` cached clips):** **`0` mismatches** (`3,780/3,780` exact match with `y_unified` in `weights/location_features_cache.npz`).
- **26-Clip MediaPipe Feature Parity Check:** `diff = 0.00000` vs. cached un-gated features on all `26/26` clips; elevation gate fixed lap-rest apex leaks (`12/26` vs `11/26` un-gated).
- **Sampling Modes Verified:** `--dataset dgs,isl,bsl,lsf --split all --per_lang 100` → **`400`** (`100` each); `--dataset all --split all --per_lang 100` → **`500`** (`100` each); `--dataset dgs,isl,bsl,lsf --split test --per_lang 100` → **`343`** (`44 DGS, 99 ISL, 100 BSL, 100 LSF`); `--dataset all --split test --per_lang 100` → **`443`** (`+100 GSL`).
- **4-Video End-to-End Live HaMeR Smoke Test (`--dataset dgs,isl,bsl,lsf --split test --per_lang 1`, `seed=42`):** Completed all 4 clips in **`247.78s`** (`~61.9s/video`), `100.00%` valid SiGML XML, `50.00%` Location (`2/4`, `ISL::Carrot` & `LSF::616_COMMANDER` exact match; zero lap-rest hand-part false positives on `BSL::217_hash_out_v_1`).
- **Full `443`-Video Unseen Live Evaluation (`--dataset all --split test --per_lang 100` in `accuracies_tier1_test_5lang.md`):**
  - **Location Accuracy jumped `26.74% → 38.83%`** (`BSL: 14.1% → 35.0%`, `DGS: 61.4%`, `GSL: 37.0%`, `ISL: 30.3%`, `LSF: 43.0%`).
  - Full modular breakdown: Handshape **`52.14%`**, Movement **`18.51%`**, Palm Ori **`32.51%`**, Pointing Dir **`30.02%`**, Contact **`60.05%`**, Symmetry **`49.21%`**, XML **`100.00%`**, Compound **`4.29%`**.

---

## Phase 6 (2026-12-10): ISL `702×702` Crop, Tier 2 (`46-D`) Training & Root-Cause Audit

### 6.1 ISL Dataset `1:1` Upper-Body Crop (`702×864 → 702×702`)
- **In simple words:** Raw ISL videos included extra space below the waist, shrinking the upper body and hands compared to DGS/BSL/LSF/GSL. Cropping `702×864 → 702×702` (`x=[0:702], y=[16:718]`) zoomed cleanly onto the signer's torso and face.
- Cropped all **`710` valid ISL clips** (`Man.mp4` `0`-byte skipped, originals backed up under `FYP-DataSet/ISL/videos_uncropped_backup/`), shifting Pose medians (`n=21`) from `nose_y=0.265, sh_y=0.409, hip_y=0.724` → **`nose_y=0.311, sh_y=0.468, hip_y=0.855`**.
- **Pre-retraining live ISL test (`99` unseen clips in `accuracies_isl_cropped.md`):** Handshape jumped **`41.4% → 45.5%`**, Pointing Dir **`17.2% → 19.2%`**, Palm Ori **`34.3% → 35.4%`**, while Location dipped **`30.3% → 28.3%`** before re-training on the new crop.

### 6.2 Tier 2 (`46-D`) Changes & Offline Benchmark Results
1. **Adaptive Active-Stroke Segmentation (`y_torso < 0.55 & elev > rest_elev + 0.08`):** Dynamically strips resting lap frames instead of using fixed `< 0.75`.
2. **Video-Level Dominant Hand & Same-Handedness Collision Recovery (`select_video_dominant_side()`, `pick_dom_and_nondom_hand()`):** Picks one dominant hand per clip instead of flipping frame by frame, and keeps the partner hand even if MediaPipe labels both hands identically.
3. **`38-D → 46-D` Feature Expansion:** Added ring/pinky fingertips (`16`, `20`), `min_d` on `d_chest`/`d_stomach`, plus 8 new features (`min_d_neck`, `min_d_underchin`, `apex_d_neck`, `apex_d_underchin`, `hand_face_scale`, `forearm_ratio`, `world_lr_z_diff`, `apex_d_chest`).
4. **Phase-1 Dominant-Phase Touch Isolation:** Restricted `hamtouch`/`hamclose` checks in `_parse_sigml_internal()` to the first dominant phase so sequential compound signs don't leak Phase-2 touches back onto Phase 1.

**What happened when `46-D` was trained (`3,752` clips, `20` classes — detailed in `evaluation/LOCATION_TIER2_REVIEW_AND_PLAN.txt`):**

| Metric (`38-D` Phase 3 → `46-D` Tier 2) | Phase 3 (`38-D`) | Tier 2 (`46-D`) | Delta / Explanation |
| :--- | :---: | :---: | :--- |
| **5-Fold Pooled CV (`n=3,002`)** | `39.84%` *(F1 `25.99%`)* | **`40.84%`** *(F1 `25.29%`)* | `+1.00%` CV Acc |
| **Held-Out 20% Test (`n=750`, Blend)** | `41.60%` | **`43.07%`** | **`+1.47%` Acc, `+3.27%` Macro-F1** |
| **Held-Out ISL (`n=99`)** | `30.30%` | **`37.37%`** | **`+7.07%`** (`702×702` crop worked!) |
| **Held-Out GSL (`n=210`)** | `38.57%` | **`41.90%`** | **`+3.33%`** |
| **Held-Out LSF (`n=206`)** | `51.94%` | **`52.43%`** | `+0.49%` |
| **Held-Out BSL (`n=191`)** | `35.08%` | `34.55%` | `-0.53%` (LOLO improved **`+2.52%`**, `30.01% → 32.53%`) |
| **Held-Out DGS (`n=44`)** | **`61.36%`** | `54.55%` | **`-6.81%` regression** (DGS LOLO also dropped `-5.70%`) |

### 6.3 Why the `46-D` Gain Looked Small & Minor Fixes Applied Immediately
Investigating [`evaluation/location_training_report.md`](evaluation/location_training_report.md) revealed **three immediate bugs** (fixed cleanly right after audit) and **three deeper feature/sequence limits**:
- **Immediate Bug Fix A (`fit_rf` `max_depth`):** `max_depth=18` underfit small DGS (`54.55%`); raising `max_depth=24` (`min_samples_leaf=2`) recovered DGS (`42.67%` overall, DGS Test `56.82%`, DGS LOLO `46.93%`, ISL `36.36%`).
- **Immediate Bug Fix B (No More Test-Set Peeking):** Replaced `use_ensemble` check on `test_idx` with strict **5-Fold CV OOF weight selection** across `[0.0..0.7, 1.0]`.
- **Immediate Bug Fix C (`select_video_dominant_side()` Minority Flip):** Sparse high Left frames could flip the whole video (`BSL::4_lodge_v_4.mp4` flipped `False 23/12`); added symmetric frame-coverage guard (`BSL::4_lodge_v_4.mp4` verified `dom_R_video=True, 28/35`) and `> 0.03` wrist distance check in `pick_dom_and_nondom_hand()`.
- **Deeper Root Causes Left Over (`→ led directly to Phase 7`):**
  1. **Narrow `±4` apex window clipped early/late contacts:** Signs that touch first and move upward (`DGS::95_BOMBE1.mp4`) peaked *after* contact ended (`min_nd_palm` worsened from `0.49` across active frames → `3.07` inside `±4`).
  2. **Wrist/palm polluted `d_neck` & `d_underchin`:** Across `3,780` clips, median `min_d_neck` was closer for `hamlips`/`hamchin` (`0.36`) than for `hamneck` (`0.83`), giving `0%`–`13%` recall on `hamunderchin`/`hamneck`.
  3. **Compound signs & `hamclose` overlap:** `26.9%` of held-out clips (`202/750`) visit `> 1` location (RF `34.16%` vs `45.62%` single-location), and `579` `hamclose` torso clips overlap heavily with `hamneutralspace` (`unifying close-only torso → hamneutralspace` lifts RF Test Acc `41.47% → 54.00%`).

---

## Phase 7 (2026-12-10 – 12-11): Tier 2.5 (`54-D`), Tier 3 Temporal Sequence (`Dilated 1D-TCN`) & CPU Stall Fix

> **In simple words:** Instead of freezing a sign down to one apex frame and missing early/late touches or two-step movements, **Tier 2.5** scans the full active stroke using pure fingertip probes (`54-D`), and **Tier 3** watches how the hand moves across `24` frames (`TemporalLocationNet`) before combining 4 diverse models.

### 7.1 Tier 2.5 Feature & SiGML Parsing Fixes (`46-D → 54-D`)
Implemented in [`local_hamer_pipeline.py`](pipeline_engine/local_hamer_pipeline.py) and [`train_location_cache.py`](train_location_cache.py) (while keeping `34-D`/`38-D`/`46-D` backwards compatibility via `target_dim`):
1. **Scan ALL Active Non-Rest Frames (`pool_frames = active` for `54-D`):** Fixes contact clipping on touch-then-move signs (`DGS::95_BOMBE1` preserved `active_nd_palm=0.49` instead of `3.07`). Also appends narrow-window `nd_palm_d` (`[ap_pos - 4 : ap_pos + 5]`) and vertical stroke delta (`median(late_y) - onset_y`) cleanly in features `53` and `54`.
2. **Fingertip-Only Clearances & Side-Neck Anchors:** Computes separate fingertip-only `min_tip_d()` probes (`tip_d_underchin`, `tip_d_neck` including left/right neck sides `neck_l`/`neck_r`, `tip_d_lips`, `tip_d_chin`, `tip_d_shtop`, `tip_d_chest`) so the wrist resting over the throat during `hamlips`/`hamchin` no longer confuses neck/underchin classes.
3. **Improved `.sigml` Phase-1 Parser & Metadata (`_parse_sigml_internal()`):** Cleanly tracks `hamparbegin ... hamplus ... hamparend` depth and Phase-1 sequential `<hamplus/>` boundaries, saving `has_touch`, `has_close`, and `is_multi_loc` flags in the cache so `train_location_model.py` supports `--target {unified,raw,strict}`.
4. **Full-Stride Apex Match at Live Inference (`loc_apex_idx`):** `process_video()` now runs `compute_kinetic_apex(loc_wrist_2d)` on the full un-capped Pose stride (`loc_body_feats`) for exact parity with `train_location_cache.py`.

### 7.2 Tier 3 Temporal Modeling & 4-Model Ensemble (`train_location_model.py`)
1. **`(24 × 45)` Active-Stroke Motion Tensor (`build_location_sequence_tensor()`):** Resamples all segmented active non-rest frames to `24` steps with `43` scale-invariant channels (coordinates, fingertip clearances, bimanual & depth cues, elevation) plus `2` temporal motion channels (`dx`, `dy`), with on-the-fly sequence augmentation (`±2`-frame shift, `0.04` jitter, `8%` channel dropout).
2. **`TemporalLocationNet` (Dilated `1D-TCN` + Multi-Pool):** Processes the `(24, 45)` sequence through a projection layer + 3 residual dilated `1D` convolutions (`dilation=1, 2, 4`) + **Attention + Max + Mean pooling** + MLP head.
3. **4-Model OOF Ensemble:** Blends `TemporalLocationNet` + `RegLocationMLP` + `RandomForest_400` (`max_depth=24, min_samples_leaf=2`) + `XGBoost` (`320` trees, `max_depth=5`), choosing simplex weights strictly via **5-Fold CV Out-Of-Fold (`0.5*Acc + 0.5*Macro-F1`)** with zero test-set peeking.

### 7.3 Diagnosing & Fixing the CPU Training Stall
- **What stalled the first Tier 3 run:** After `train_location_cache.py` finished cleanly (`106.28 min`, `3,780` clips saved), `train_location_model.py` crawled in Fold 1 due to three stacked CPU bottlenecks:
  1. `DataLoader(TensorDataset)` + 10-thread PyTorch contention made `RegLocationMLP` alone take **`183.54s/fold`** (vs **`1.97s` for 10 epochs** with vectorized batching).
  2. An initial 2-layer `BiGRU` inside `TemporalLocationNet` took ~`15+ min/fold` on CPU.
  3. `HistGradientBoostingClassifier` added **`102.98s` per split** without entering the final blend.
- **Fixes applied & verified:**
  - Switched `TemporalLocationNet` from `BiGRU` to **Dilated `1D-TCN` + Multi-Pool** (measured at **`1.39s/epoch`** on CPU with `torch.set_num_threads(2)`).
  - Replaced `DataLoader` with vectorized `torch.randperm` mini-batches (`batch_size=256`), set `torch.set_num_threads(2)` & `LOKY_MAX_CPU_COUNT`, defaulted `--seq-epochs 50`, made `HistGB` opt-in (`--include-hgb`), and added per-fold timing logs.
  - Verified all checks via `verify_tcn_fix.py` (`py_compile` on all 6 scripts, read-only cache check, 5-fold CV + save/load smoke test in `18.5s`, `TemporalLocationNet` batch `1`/`2` forward pass, `46-D`/`54-D` compatibility, and `_predict_location_mlp()` inference).

### 7.4 Final Tier 3 Results (Offline Training + Live End-to-End Evaluation)

#### A. Offline Cached Benchmarks (`3,752` clips, `20` classes, `Train+CV=3,002` / `Held-Out Test=750`)
- **Feature Cache (`weights/location_features_cache.npz`, `44,141,160` bytes):** Extracted `3,780` clips (`2` skipped out of `3,782` discovered) in `106.28 min`.
- **Saved Production Run (`--target unified`, `Blend(Seq*0.2+MLP*0.1+RF*0.5+XGB*0.2)` in [`location_training_report.md`](evaluation/location_training_report.md)):**
  - **5-Fold Pooled CV:** **`42.97%`** (`Macro-F1 26.48%`, `Weighted-F1 39.78%` — up `+2.13%` over Tier 2 `40.84%` & `+3.13%` over Phase 3 `39.84%`). Individual models: `TemporalLocationNet` `36.68%` (beat `RegLocationMLP` `33.48%`), `XGBoost` `40.51%`, `RandomForest_400` `40.77%`.
  - **LOLO Unseen-Language Generalization (all 5 languages improved vs. Tier 2):** DGS **`52.19%`** (`+10.52%`), LSF **`37.26%`** (RF `40.15%`), GSL **`33.49%`** (`+2.59%`), BSL **`33.16%`** (`+0.63%`), ISL **`27.18%`** (`+1.62%`).
  - **Held-Out 20% Test (`n=750`):** **`43.47%`** (`Macro-F1 29.80%`; **DGS `63.64%`**, **LSF `56.80%`**, **GSL `39.52%`**, **BSL `34.03%`**, **ISL `33.33%`**; `Single-loc 46.27%` `n=549` vs. `Multi-loc 35.82%` `n=201`).
  - **Recovered previously failing classes:** `hamunderchin` (`0.00 → 0.17` F1, `50%` P), `hamneck` (`0.13 → 0.15` F1, `33%` P), `hamhandback` (`0.20 → 0.27` F1, `38%` P), `hamforehead` (`0.55`), `hamlips` (`0.49`), `hamcheek` (`0.48`), `hamneutralspace` (`0.56`).
- **`--target strict` Benchmark (`--no-lolo --no-save`, unifies close-only torso → `hamneutralspace`):**
  - **5-Fold Pooled CV:** **`53.03%`** (`Weighted-F1 47.06%`) | **Held-Out 20% Test (`n=750`):** **`54.67%`** (**DGS `68.89%`**, **GSL `62.38%`**, **LSF `60.78%`**, **ISL `49.00%`**, **BSL `39.27%`**; `Single-loc 58.90%`, `Multi-loc 42.02%`, `hamthumbside 0.00 → 0.24` F1).
  - Confirms the ~`11.2%` offline gap under `--target unified` comes from `579` non-touching `hamclose` torso clips overlapping with `hamneutralspace`.

#### B. Final Live End-to-End HaMeR Pipeline Evaluation (`443` Unseen Clips)
Evaluated cleanly via `accuracies_tier3_test.md` (`51.64s/video`, `100.0%` XML valid, exact same 5-language split as Tier 1; consolidated across all tiers in [`accuracies_all_tiers.md`](test_results/accuracies_all_tiers.md)):

| Milestone | Overall Live Location | BSL (`n=100`) | DGS (`n=44`) | GSL (`n=100`) | ISL (`n=99`) | LSF (`n=100`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (V8 Rules, `n=321`)** | `25.55%` | — | `26.2%` | — | `24.4%` | — |
| **Pre-Tier-1 (`38-D` Before Pipeline Fixes, `n=430`)** | `26.74%` | `14.1%` | `61.4%` | — | `25.3%` | `37.5%` |
| **Tier 1 (`38-D` + Apex/Linter/Eval Fixes, `n=443`)** | `38.83%` | `35.0%` | `61.4%` | `37.0%` | `30.3%` | `43.0%` |
| **Tier 3 Live (`54-D` + `TemporalLocationNet` TCN Blend, `n=443`)** | **`44.24%`** | **`36.0%`** | **`63.6%`** *(11.4% Comp)* | **`45.0%`** | **`33.3%`** *(`+5.0%` vs crop)* | **`54.0%`** |
| **Tier 3 Live — DGS Extra (`extra_videos/`, `n=56` never cached)** | **`55.36%`** | — | `55.4%` *(5.4% Comp)* | — | — | — |
| **Tier 3 Live — Balanced 5-Lang (`n=499`, `443` test + `56` extra)** | **`45.49%`** | **`36.0%`** | **`59.0%`** *(n=100, 8.0% Comp)* | **`45.0%`** | **`33.3%`** *(n=99)* | **`54.0%`** |

- **Total live progression:** **`25.55%` → `38.83%` (Tier 1) → `44.24%` (Tier 3, `n=443`) → `45.49%` (Balanced 5-Lang, `n=499`)** (**`+19.94%`** over Baseline, **`+6.66%`** over Tier 1), with all `499` clips verified 100% unseen (`0` overlap in `location_features_cache.npz` for the `56` extra DGS clips). *(Note: on 2026-12-28, `train_location_cache.py` was also updated to discover `DGS/extra_videos/` for future retraining on the cleaned `4,601`-clip 5-language corpus.)*

---

## Stage 5 — Prioritized Improvement Roadmap

- **[DONE — Phase 5] Tier 1 Pipeline Fixes:** Gated `synced_nd_dists` lap-rest override, switched apex velocity to 2D wrist + `+0.12` elevation gate, full-stride `loc_body_feats`, `rf.n_jobs=1`, and canonicalized `--per_lang` evaluator (`26.74% → 38.83%` live).
- **[DONE — Phase 6] Tier 2 (`46-D`) + ISL Crop:** Cropped `710` ISL clips `702×702`, locked video-level dominant hand + collision recovery, added `neck`/`underchin`/ring/pinky probes, raised `fit_rf` `max_depth=24`, and fixed test-set peeking (`41.60% → 43.07%` offline; ISL `+7.07%`).
- **[DONE — Phase 7] Tier 2.5 (`54-D`) + Tier 3 (`24×45` Dilated `1D-TCN`) + Live Verification:** Active-stroke pooling without clipping early/late touch, fingertip-only neck/underchin probes, sequential `.sigml` Phase-1 parser, Dilated `1D-TCN` + MLP + RF + XGBoost 4-way blend, CPU stall fix, full production training (`43.47%` offline `unified` / `54.67%` `strict`), and `443`-clip live evaluation (**`44.24%`** Location live).
- **[OPTIONAL FUTURE WORK]:**
  1. Add a 4-line `--target strict` evaluation branch in [`run_bulk_testing.py`](run_bulk_testing.py) if switching production weights from `unified` to `strict`.
  2. Integrate 3D camera depth (e.g., HaMeR `pred_cam_t` Z) to better separate `hamclose` vs. `hamneutralspace` without sacrificing torso recall.
  3. Compress or lower `RandomForest` depth (`max_depth=18`) only if deploying `v8_location_rf.joblib` (`61.6 MB`) into a tight cloud container limit.

---

## Stage 6 — Commands to Run & Verify

Run from `d:\academics\Hybrid_V7\Active_Hybrid_Pipeline` in PowerShell:

### A. Single-Video Step-by-Step Diagnostic Trace
```powershell
cd d:\academics\Hybrid_V7\Active_Hybrid_Pipeline
python run_pipeline.py -v FYP-DataSet\DGS\reference_videos\21_EINVERSTANDEN1.mp4
python run_pipeline.py -v FYP-DataSet\DGS\reference_videos\43_ABMACHEN1.mp4 --brief
python run_pipeline.py -v FYP-DataSet\DGS\reference_videos\11_ADRESSE1A.mp4 --brief
python run_pipeline.py -v FYP-DataSet\BSL\videos\58_bad_a_1.mp4 --brief
```

### B. Train Tier 3 Location Models *(Cache Is Already Extracted — Skip `train_location_cache.py`)*
```powershell
cd d:\academics\Hybrid_V7\Active_Hybrid_Pipeline

# Full benchmark (5-Fold CV + 5-Language LOLO + Final 80/20 Production Weights & Report)
python train_location_model.py

# Faster run (5-Fold CV + Final 80/20 Production Weights & Report, skipping LOLO)
python train_location_model.py --no-lolo

# Optional strict-touch comparison without overwriting weights (unifies close-only torso -> hamneutralspace)
python train_location_model.py --target strict --no-lolo --no-save
```
*(Only re-run `python train_location_cache.py --overwrite` if feature code or dataset videos change later.)*

### C. Live End-to-End Evaluation (`400`-Video Balanced Run & Unseen Held-Out Split)
Keeps original `test_results/ACCURACY_REPORT.md` (`25.55%`) & `test_results/accuracies_updated_location.md` (`26.74%`) intact (drop `--overwrite` to resume if interrupted):
```powershell
cd d:\academics\Hybrid_V7\Active_Hybrid_Pipeline

# 1. Strict zero-leakage unseen held-out test split (up to 100 clips per language)
python run_bulk_testing.py --dataset all --split test --per_lang 100 --seed 42 --overwrite -o test_results --json_name batch_predictions_tier3_test.json --report_name accuracies_tier3_test.md

# 2. Exact 400 videos (100 in each of DGS, ISL, BSL, LSF)
python run_bulk_testing.py --dataset dgs,isl,bsl,lsf --split all --per_lang 100 --seed 42 --overwrite -o test_results --json_name batch_predictions_tier3_400.json --report_name accuracies_tier3_400.md

# 3. Exact baseline-matched 321-video comparison (DGS + ISL)
python run_bulk_testing.py --dataset all --split baseline --overwrite -o test_results --json_name batch_predictions_tier3_baseline.json --report_name accuracies_tier3_baseline.md

# 4. Regenerate Markdown report from saved JSON anytime
python calculate_accuracy.py --json test_results\batch_predictions_tier3_test.json --report-name accuracies_tier3_test.md
```

### D. Launch the 3D Avatar Web App
```powershell
cd d:\academics\Hybrid_V7\Active_Hybrid_Pipeline\webapp
python app.py
```
Then open `http://127.0.0.1:5000` in your browser to preview predicted G-SiGML animations on the 3D avatar.
