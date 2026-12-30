# Balanced All-8-Tag Palm Orientation — Blind Unseen Evaluation Report

**Dataset Folder:** [`balanced_8tag_dataset/`](balanced_8tag_dataset/) (`videos/`, `sigml/`, `manifest.json`, `balanced_test_101_manifest.json`, `cache_hamer/`)  
**Previous Baseline Compared Against:** [`hamer_48_results.md`](hamer_48_results.md) (48 videos, 33.3% Exact / 77.1% Within-45°)  
**Current Blind Test Set:** **101 balanced unseen single-tag videos covering ALL 8 HamNoSys palm tags** (`0` overlap with training, zero test-set tuning, multi-tag excluded for now; Overall Within-45° = **86.1% (87/101)**)

> **Why We Moved From Pure Heuristics to ML Classifiers (Same 101 Blind Unseen Videos):**
> - **Best Achieved with 3D Heuristics / Pure Geometry Alone (No ML):** `41.6%` Exact (`42/101`) | `73.3%` Within-45° (`74/101`) | `54.2%` of non-exact misses within 45°
> - **After Adding Our ML Classifiers:** **`50.5%` Exact (`51/101`, `+8.9%`)** | **`86.1%` Within-45° (`87/101`, `+12.8%`)** | **`72.0%` of non-exact misses within 45° (`+17.8%`)**

---

## 1. Tag-Wise Accuracy Comparison: Before (`hamer_48_results.md`) vs. Now (101 Blind Unseen Videos)

| Palm Tag | Before Exact ([`hamer_48_results.md`](hamer_48_results.md)) | Exact (101 Blind) | Exact Improvement | Non-Exact Misses Within-45° |
| :--- | :---: | :---: | :---: | :---: |
| `hampalml` | 16.7% (1/6) | **78.6%** (11/14) | **+61.9%** | **100.0%** (3/3) |
| `hampalmul` | 50.0% (3/6) | **50.0%** (7/14) | 0.0% | **100.0%** (7/7) |
| `hampalmu` | 16.7% (1/6) | **71.4%** (10/14) | **+54.8%** | **25.0%** (1/4) |
| `hampalmur` | 33.3% (2/6) | **0.0%** (0/3) | -33.3% | **100.0%** (3/3) |
| `hampalmr` | 50.0% (3/6) | **7.1%** (1/14) | -42.9% | **38.5%** (5/13) |
| `hampalmdr` | 0.0% (0/6) | **21.4%** (3/14) | **+21.4%** | **81.8%** (9/11) |
| `hampalmd` | 66.7% (4/6) | **71.4%** (10/14) | **+4.8%** | **75.0%** (3/4) |
| `hampalmdl` | 33.3% (2/6) | **64.3%** (9/14) | **+31.0%** | **100.0%** (5/5) |
| **All 8 Tags Total** | 33.3% (16/48) | **50.5%** (51/101) | **+17.2%** | **72.0%** (36/50) |

---

## 2. Testing Evaluation

| Tag | Test N | Exact Match | Overall Within-45° | Non-Exact Misses Within-45° | Top-2 Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `hampalml` | 14 | **78.6%** (11/14) | **100.0%** (14/14) | **100.0%** (3/3) | 92.9% (13/14) |
| `hampalmul` | 14 | **50.0%** (7/14) | **100.0%** (14/14) | **100.0%** (7/7) | 85.7% (12/14) |
| `hampalmu` | 14 | **71.4%** (10/14) | **78.6%** (11/14) | **25.0%** (1/4) | 71.4% (10/14) |
| `hampalmur` | 3 | **0.0%** (0/3) | **100.0%** (3/3) | **100.0%** (3/3) | 0.0% (0/3) |
| `hampalmr` | 14 | **7.1%** (1/14) | **42.9%** (6/14) | **38.5%** (5/13) | 7.1% (1/14) |
| `hampalmdr` | 14 | **21.4%** (3/14) | **85.7%** (12/14) | **81.8%** (9/11) | 57.1% (8/14) |
| `hampalmd` | 14 | **71.4%** (10/14) | **92.9%** (13/14) | **75.0%** (3/4) | 85.7% (12/14) |
| `hampalmdl` | 14 | **64.3%** (9/14) | **100.0%** (14/14) | **100.0%** (5/5) | 92.9% (13/14) |
| **All 8 Tags Total** | **101** | **50.5%** (51/101) | **86.1%** (87/101) | **72.0%** (36/50) | **68.3%** (69/101) |

---

## 3. Improvements Made (Heuristics, Model Changes & Classifiers)

### 3.1 Hand-Tracking & Geometry Improvements (Heuristics)
- **Fixed the 3D angle alignment and left-right mirror bug:** Earlier, our palm angles were tuned using an older 2D-based hand tracker, which caused left-facing and right-facing palms to flip and shifted several direction boundaries off by a step. We rebuilt the angle reference directly around HaMeR's true 3D hand skeleton and normalized both left and right hands into one consistent coordinate frame so every direction matches what the signer is actually doing.
- **Smoothed out angle jumps from forearm tilt:** Measuring palm twist against a single fixed axis can suddenly jump when a signer tilts their forearm diagonally. We switched to a smooth multi-direction reference that blends across all six main 3D directions (up, down, left, right, forward, backward) so the angle changes smoothly instead of glitching.
- **Stopped curled fingers from causing false flips:** When fingers point straight back toward the signer's chest, the twist direction reverses. Previously, even slightly curled fingers triggered that reversal by mistake. Now the flip only happens when both the back of the hand and the extended fingertips clearly point inward horizontally.
- **Focused on the real signing pose instead of noise:** Sign videos start and end with the hand resting on the lap, and move quickly in between. We filter out resting lap frames using wrist height, drop single-frame tracking glitches, lock firmly onto the main signing hand (ignoring helper-hand labels), and read the palm orientation from the stillest core frames of the sign along with the highest hand-elevation frames.

### 3.2 Model Changes & Classifiers Used (Explained Simply)

**Trained on:** 343 real sign-language videos + 20 rotated 3D `hampalmur` poses (zero overlap with the 101 test videos).

Relying on just one twist angle isn't enough because two different signs can produce almost the same angle when fingers point straight up or inward toward the chest. So instead of one guesser, our model combines **three different decision makers** that vote together to pick the best palm direction:

1. **Physical 3D Angle Model (Geometry Branch):**
   - Takes the 3D hand rebuilt by HaMeR, checks how much the palm is twisted around the fingers, and gives higher scores to the palm directions closest to that physical angle.
   - Think of this as the baseline ruler—it is great on clear, standard hand poses.

2. **Perspective Angle Corrector (Circular SVR):**
   - Sometimes a signer's arm tilt or hand position in front of the camera slightly bends the raw angle.
   - This model looks at *which way the fingers are pointing* and *where the hand is in front of the body*, then gently adjusts the angle back to where it should be around the full circle.

3. **5-Model 3D Hand-Pose Ensemble (Learning from Real Signs):**
   Rather than trusting a single machine-learning algorithm, we combine five simple, complementary classifiers that each look at the 3D hand in a slightly different way and average their votes:
   - **Linear Discriminant Classifier (LDA):** Groups all 8 palm directions into distinct 3D pose clusters and checks which cluster the new hand sits closest to.
   - **Logistic Regression:** Weighs every 3D hand clue (palm facing direction, finger direction, thumb angle, wrist height) directly to estimate a clean probability for each of the 8 tags.
   - **Support Vector Classifier (SVM):** Draws flexible, curved boundaries between neighboring hand poses—especially useful when two diagonal directions sit very close to each other in 3D space.
   - **3D Hand-Shape Matcher (Nearest Neighbors on Hand Joints):** Compares the full 3D shape of all 21 hand joints against previously seen signs and lets the most similar real hand shapes vote.
   - **3D Direction Matcher (Nearest Neighbors on Orientation):** Compares the hand's overall palm-and-finger direction against past signs so familiar signing poses are recognized immediately.

4. **Extra Specialists for the Trickiest Rare Directions:**
   - **Upward-Only Down-Right (`hampalmdr`) Checker:** Because almost all `hampalmdr` signs happen with fingers pointing straight up (where `dr` looks nearly identical to straight-down `d` in a single twist angle), we trained a dedicated checker strictly on upward-finger signs. This spots real down-right signs cleanly without horizontal-sign noise or false alarms.
   - **Two-Regime Right (`hampalmr`) Checker:** Right-facing palms appear in two completely opposite 3D poses (horizontal fingers pointing left with palm facing inward, versus upward fingers with palm facing outward). Splitting the `hampalmr` checker into two separate detectors—one for horizontal poses and one for upward poses—prevents those opposite patterns from canceling each other out and lifted `hampalmr` Within-45° to **42.9%**.
   - **Up-Right (`hampalmur`) 3D Training Examples:** Because almost no natural sign-language videos exist for up-right main-hand palms, we created realistic 3D training examples by gently rotating real upward-palm 3D hand poses one step around the fingers into the up-right direction, preserving natural finger shapes and wrist positions.

---

## 4. Next Changes to Jump Accuracy Further

Looking directly at the performance table above, five targeted changes will give the biggest boost in exact accuracy:

1. **Strengthen `hampalmr` (`7.1%` Exact, `42.9%` Within-45°):** This is currently the single biggest drag on overall exact accuracy. Expanding real `hampalmr` training clips and refining the inward-finger flip check using the 3D palm-facing direction will convert many of its near-misses into exact hits.
2. **Convert `hampalmdr` near-misses into exact hits (`21.4%` Exact, `85.7%` Within-45°):** Over 81% of `hampalmdr` misses already land just one step away at `hampalmd` or `hampalmr`. Adding forearm direction (wrist-to-elbow angle) as an extra cue will sharpen the borderline `dr` vs `d` decision.
3. **Add real `hampalmur` recordings (`0.0%` Exact, `100.0%` Within-45°):** All unseen `hampalmur` clips already land directly next door at `hampalmu`. Recording 15–20 real dominant-hand `hampalmur` clips will let the model separate exact `ur` from `u`.
4. **Tighten diagonal boundaries on `hampalmul` (`50.0%` Exact, `100.0%` Within-45°):** Every single miss on `ul` is just one 45° step off (`l` or `u`). Using extended finger orientation alongside wrist-to-elbow angle will sharpen borderline diagonal decisions.
5. **Expand training diversity & re-validate Multi-Tag signs:** Training on more varied signers and camera angles will raise exact accuracy across all 8 tags, and pairing this upgraded classifier with the 2-hold rotation decoder will carry these gains over to rotating multi-tag signs.
