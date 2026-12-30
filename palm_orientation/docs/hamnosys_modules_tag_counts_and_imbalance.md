# HamNoSys 6-Module Tag Counts & Class Imbalance Across Languages

![HamNoSys 6 Modules](assets/hamnosys_modules.png)

**Dataset Covered:** [`FYP-DataSet-main/`](FYP-DataSet-main/) across all **5 SiGML Sign Languages** (`DGS`, `BSL`, `GSL`, `LSF`, and `ISL` — **4,656 paired valid videos**)  
**How Counts Are Measured:** Every number below shows **how many paired valid videos in that language contain the tag at least once**. For **Handshape, Orientation, Movement 1, and Movement 2**, counts strictly measure the **main (dominant) signing hand only** (excluding left helper-hand tags inside `<hamparbegin>...<hamplus/>...</hamparend>` so helper-hand mirror angles do not inflate rare right-hand counts). For **Location** and **Two-handed**, counts cover the full sign.  
**Shared Helper Tags:** A few utility symbols (such as `hambetween` and finger names like `hamthumb`–`hampinky`) appear on multiple tabs in the official HamNoSys editor for convenience; they are listed under every module tab where they appear so each module is complete.

---

## Dataset & Module Overview

| Language | Full Name | Paired Valid Videos (`.sigml`) |
| :--- | :--- | :---: |
| **DGS** | German Sign Language | **989** |
| **BSL** | British Sign Language | **964** |
| **GSL** | Greek Sign Language | **1,046** |
| **LSF** | French Sign Language | **1,045** |
| **ISL** | Indian Sign Language | **612** |
| **Total** | **5 Sign Languages** | **4,656** |

### Quick Imbalance Snapshot Across All 6 Modules

| Module (From Image) | Total Tags Listed | Tags With `0` Signs Everywhere | Very Rare Tags (`1–9` Signs Total) | Tags Missing (`0`) in `>= 1` Language | Most Common Tag vs. Rarest Present Tag |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Handshape** | 33 | **0** | **0** | **4** | `hamthumboutmod` (1,682) vs. `hamceeopen` (20) — **84 : 1** |
| **Orientation** | 28 | **0** | **3** | **7** | `hampalml` (2,092) vs. `hamextfingerir` (4) — **523 : 1** |
| **Location** | 55 | **1** | **4** | **18** | `hamtouch` (2,076) vs. `hamwristpulse` (5) — **415 : 1** |
| **Movement 1** | 46 | **2** | **4** | **12** | `hamsmallmod` (1,619) vs. `hammovecross` (1) — **1,619 : 1** |
| **Movement 2** | 35 | **1** | **16** | **23** | `hamreplace` (2,065) vs. `hamcircleuo` (1) — **2,065 : 1** |
| **Two-handed** | 30 | **11** | **2** | **15** | `hamparbegin` (2,730) vs. `hamnondominant` (5) — **546 : 1** |

---

## 1. Handshape (33 Tags)

Describes the shape of the fingers and thumb (closed fist, flat hand, pointing finger, curved/hooked fingers, and specific finger parts).

| HamNoSys Tag | Plain-English Meaning | DGS (`989`) | BSL (`964`) | GSL (`1046`) | LSF (`1045`) | ISL (`612`) | **Total** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hamthumboutmod` | Thumb sticking out to the side | 182 | 467 | 397 | 416 | 220 | **1,682** |
| `hambetween` | Halfway blend between two symbols | 91 | 427 | 590 | 238 | 75 | **1,421** |
| `hamthumbacrossmod` | Thumb folded across palm/fingers | 55 | 337 | 399 | 388 | 174 | **1,353** |
| `hamflathand` | Flat open hand (fingers together) | 213 | 278 | 337 | 230 | 176 | **1,234** |
| `hamfinger2` | Index finger extended (pointing) | 196 | 254 | 309 | 267 | 174 | **1,200** |
| `hamfingerstraightmod` | Selected finger held straight | 224 | 141 | 300 | 257 | 58 | **980** |
| `hamfinger2345` | All four fingers spread open (5-hand) | 174 | 225 | 245 | 195 | 124 | **963** |
| `hamfist` | Closed fist | 191 | 156 | 218 | 166 | 109 | **840** |
| `hamindexfinger` | Index finger reference | 82 | 90 | 179 | 172 | 49 | **572** |
| `hamfingerbendmod` | Selected finger bent at base knuckle | 160 | 98 | 156 | 89 | 68 | **571** |
| `hammiddlefinger` | Middle finger reference | 21 | 73 | 153 | 154 | 34 | **435** |
| `hamfingertip` | Tip of the finger | 16 | 62 | 158 | 154 | 19 | **409** |
| `hamfingerhookmod` | Selected finger hooked/curved | 54 | 68 | 145 | 91 | 39 | **397** |
| `hamthumbopenmod` | Thumb held parallel/open | 60 | 69 | 156 | 79 | 17 | **381** |
| `hamfinger23spread` | Index + middle fingers spread (V-shape) | 76 | 49 | 77 | 107 | 34 | **343** |
| `hampinchall` | Thumb pinched against all fingertips | 73 | 56 | 88 | 69 | 30 | **316** |
| `hamthumb` | Thumb (specific finger reference) | 22 | 41 | 66 | 103 | 16 | **248** |
| `hampinch12open` | Open pinch (thumb & index near-touching) | 57 | 49 | 70 | 66 | 1 | **243** |
| `hamfinger23` | Index + middle fingers together | 30 | 54 | 78 | 53 | 23 | **238** |
| `hampinky` | Pinky (little) finger reference | 21 | 68 | 60 | 56 | 32 | **237** |
| `hamfingermidjoint` | Middle finger joint (knuckle) | 9 | 23 | 50 | 69 | 15 | **166** |
| `hamfingerpad` | Soft pad of the fingertip | 11 | 32 | 31 | 82 | 10 | **166** |
| `hampinch12` | Thumb & index pinched closed | 14 | 29 | 55 | 30 | 22 | **150** |
| `hamcee12` | Thumb & index in C-shape | 35 | 35 | 27 | 12 | 24 | **133** |
| `hamringfinger` | Ring finger reference | 6 | 37 | 31 | 20 | 16 | **110** |
| `hamceeall` | All fingers & thumb in C-shape | 39 | 15 | 17 | 28 | 7 | **106** |
| `hamfingernail` | Fingernail surface | 1 | 18 | 33 | 22 | 9 | **83** |
| `hamfingerside` | Side edge of the finger | 23 | 9 | 4 | 28 | 13 | **77** |
| `hamfingerbase` | Base knuckle of the finger | **0** | 13 | 20 | 22 | 3 | **58** |
| `hamdoublehooked` | Fingers tightly hooked/clawed | **0** | 7 | 30 | 6 | 2 | **45** |
| `hamdoublebent` | Fingers sharply bent at two joints | **0** | 1 | 23 | 3 | 4 | **31** |
| `hampinchopen` | Open pinch variant *(corpus variant)* | **0** | **0** | **0** | **0** | 21 | **21** |
| `hamceeopen` | Wide open C-shape | 3 | 1 | 7 | 6 | 3 | **20** |

---

## 2. Orientation (28 Tags)

Describes **which way the fingers point** (`hamextfinger*`, 18 directions) and **which way the palm faces** (`hampalm*`, 8 directions) on the **main (dominant) signing hand** (left helper-hand tags after `<hamplus/>` are excluded). *Note: Counts include both steady signs and mid-sign wrist-rotating signs (`<hamreplace/>`); for steady single-direction signs alone, rare tags are even smaller (`hampalmur`: 6, `hampalmr`: 36, `hampalmdr`: 63 across all 5 languages).*

| HamNoSys Tag | Plain-English Meaning | DGS (`989`) | BSL (`964`) | GSL (`1046`) | LSF (`1045`) | ISL (`612`) | **Total** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hampalml` | Palm facing Left (inward for right hand) | 398 | 468 | 513 | 464 | 249 | **2,092** |
| `hampalmd` | Palm facing Down | 278 | 385 | 391 | 407 | 248 | **1,709** |
| `hamextfingeru` | Fingers pointing Up | 156 | 374 | 353 | 409 | 218 | **1,510** |
| `hambetween` | Halfway blend between two symbols | 91 | 427 | 590 | 238 | 75 | **1,421** |
| `hamextfingero` | Fingers pointing Out (forward) | 188 | 276 | 311 | 262 | 156 | **1,193** |
| `hamextfingerol` | Fingers pointing Out-Left | 325 | 231 | 287 | 173 | 75 | **1,091** |
| `hamextfingerul` | Fingers pointing Up-Left | 192 | 246 | 258 | 199 | 76 | **971** |
| `hampalmdl` | Palm facing Down-Left | 231 | 108 | 205 | 156 | 70 | **770** |
| `hamextfingeruo` | Fingers pointing Up-Out (up & forward) | 264 | 106 | 262 | 79 | 31 | **742** |
| `hampalmu` | Palm facing Up | 73 | 194 | 149 | 144 | 124 | **684** |
| `hamextfingerl` | Fingers pointing Left | 66 | 157 | 170 | 146 | 140 | **679** |
| `hampalmul` | Palm facing Up-Left | 148 | 78 | 157 | 91 | 29 | **503** |
| `hampalmdr` | Palm facing Down-Right | 45 | 40 | 39 | 34 | 9 | **167** |
| `hamextfingeror` | Fingers pointing Out-Right | 34 | 54 | 42 | 17 | 6 | **153** |
| `hamextfingerdo` | Fingers pointing Down-Out (down & forward) | 40 | 16 | 43 | 24 | 3 | **126** |
| `hamextfingerui` | Fingers pointing Up-In (up & toward body) | 31 | 4 | 55 | 21 | 7 | **118** |
| `hampalmr` | Palm facing Right (outward for right hand) | 4 | 28 | 41 | 31 | 8 | **112** |
| `hamextfingerdl` | Fingers pointing Down-Left | 15 | 24 | 24 | 38 | 8 | **109** |
| `hamextfingerd` | Fingers pointing Down | 6 | 23 | 7 | 33 | 22 | **91** |
| `hamextfingerur` | Fingers pointing Up-Right | 31 | 15 | 11 | 29 | 4 | **90** |
| `hamextfingeril` | Fingers pointing In-Left | 20 | 6 | 38 | 7 | 8 | **79** |
| `hampalmur` | Palm facing Up-Right | **0** | 13 | 3 | 10 | 6 | **32** |
| `hamextfingeri` | Fingers pointing In (toward body) | **0** | 6 | 7 | 5 | 10 | **28** |
| `hamorirelative` | Orientation kept relative to path/body | 9 | 2 | 3 | 2 | **0** | **16** |
| `hamextfingerr` | Fingers pointing Right | **0** | 6 | 2 | 1 | 4 | **13** |
| `hamextfingerdr` | Fingers pointing Down-Right | **0** | 5 | 1 | 1 | 1 | **8** |
| `hamextfingerdi` | Fingers pointing Down-In (down & toward body) | 1 | 1 | **0** | 2 | **0** | **4** |
| `hamextfingerir` | Fingers pointing In-Right | **0** | **0** | 3 | **0** | 1 | **4** |

---

## 3. Location (55 Tags)

Describes **where on or near the body** the sign takes place (head, face, torso, arms, hands, open space) and **how close** the hand gets (touching, hovering close, brushing, or crossing).

| HamNoSys Tag | Plain-English Meaning | DGS (`989`) | BSL (`964`) | GSL (`1046`) | LSF (`1045`) | ISL (`612`) | **Total** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hamtouch` | Touching the target | 434 | 473 | 450 | 512 | 207 | **2,076** |
| `hamclose` | Close to target (hovering, no touch) | 256 | 246 | 544 | 362 | 256 | **1,664** |
| `hamlrat` | Offset to left/right side at target | 159 | 277 | 523 | 430 | 120 | **1,509** |
| `hambetween` | Halfway blend between two symbols | 95 | 446 | 619 | 261 | 83 | **1,504** |
| `hamchest` | Chest | 71 | 209 | 415 | 331 | 254 | **1,280** |
| `hamshoulders` | Shoulder height / front of shoulder | 80 | 293 | 407 | 347 | 107 | **1,234** |
| `hamindexfinger` | Index finger reference | 85 | 126 | 212 | 186 | 76 | **685** |
| `hamfingertip` | Tip of the finger | 19 | 90 | 190 | 172 | 46 | **517** |
| `hammiddlefinger` | Middle finger reference | 21 | 95 | 184 | 161 | 49 | **510** |
| `hampalm` | Palm of the hand (as target surface) | 94 | 98 | 122 | 95 | 70 | **479** |
| `hamshouldertop` | Top of the shoulder | 3 | 82 | 138 | 115 | 29 | **367** |
| `hamlrbeside` | To the side of the body part | **0** | 86 | 126 | 59 | 43 | **314** |
| `hamthumb` | Thumb (specific finger reference) | 25 | 46 | 68 | 109 | 21 | **269** |
| `hampinky` | Pinky (little) finger reference | 21 | 78 | 75 | 58 | 35 | **267** |
| `hamstomach` | Stomach / belly | 17 | 54 | 75 | 48 | 62 | **256** |
| `hamfingerpad` | Soft pad of the fingertip | 13 | 48 | 57 | 94 | 19 | **231** |
| `hamforehead` | Forehead | 49 | 34 | 47 | 64 | 18 | **212** |
| `hamfingermidjoint` | Middle finger joint (knuckle) | 11 | 32 | 62 | 82 | 19 | **206** |
| `hamchin` | Chin | 54 | 36 | 31 | 41 | 22 | **184** |
| `hamhandback` | Back of the hand | 35 | 32 | 40 | 50 | 25 | **182** |
| `hamlips` | Lips / mouth | 22 | 41 | 48 | 52 | 11 | **174** |
| `hamhead` | Head (general) | 27 | 55 | 34 | 41 | 14 | **171** |
| `hamneck` | Neck / throat | 8 | 63 | 39 | 39 | 15 | **164** |
| `hamthumbside` | Thumb-side edge of the hand | 37 | 25 | 18 | 34 | 18 | **132** |
| `hamringfinger` | Ring finger reference | 6 | 46 | 35 | 21 | 20 | **128** |
| `hamcheek` | Cheek | 29 | 31 | 29 | 25 | 13 | **127** |
| `hampinkyside` | Pinky-side edge of the hand | 8 | 30 | 26 | 24 | 22 | **110** |
| `hamfingernail` | Fingernail surface | 1 | 29 | 41 | 22 | 15 | **108** |
| `hamfingerbase` | Base knuckle of the finger | **0** | 21 | 27 | 25 | 5 | **78** |
| `hamunderchin` | Under the chin | 4 | 29 | 18 | 16 | 10 | **77** |
| `hamwristback` | Back of the wrist | 6 | 16 | 13 | 25 | 11 | **71** |
| `hameyes` | Eyes | 14 | 21 | 10 | 13 | 6 | **64** |
| `hamear` | Ear | 6 | 11 | 24 | 3 | 16 | **60** |
| `hamnose` | Nose | 14 | 7 | 17 | 14 | 8 | **60** |
| `hambrushing` | Brushing / grazing past target | 21 | 5 | 17 | 5 | 1 | **49** |
| `hamheadtop` | Top of the head | 3 | 13 | 11 | 16 | 4 | **47** |
| `hamdoublehooked` | Fingers tightly hooked/clawed | **0** | 7 | 30 | 6 | 2 | **45** |
| `hamthumbball` | Base pad of the thumb (heel of palm) | 5 | 19 | 14 | 5 | 2 | **45** |
| `hamarmextended` | Arm extended far out from body | **0** | 16 | 6 | 3 | 10 | **35** |
| `hambelowstomach` | Below stomach / waist-hip | **0** | 12 | 13 | 4 | 5 | **34** |
| `hamdoublebent` | Fingers sharply bent at two joints | **0** | 1 | 23 | 3 | 4 | **31** |
| `haminterlock` | Fingers/hands interlocking | 8 | 10 | **0** | 4 | **0** | **22** |
| `hamnostrils` | Nostrils / tip of nose | 3 | 6 | 4 | 3 | 5 | **21** |
| `hamearlobe` | Earlobe | **0** | 3 | 6 | 3 | 6 | **18** |
| `hamteeth` | Teeth | **0** | 9 | **0** | **0** | 9 | **18** |
| `hamtongue` | Tongue | 1 | 2 | 4 | 8 | 3 | **18** |
| `hamlowerarm` | Forearm / lower arm | 3 | 4 | 4 | 5 | **0** | **16** |
| `hamelbow` | Elbow *(corpus variant)* | 3 | 3 | 9 | **0** | **0** | **15** |
| `hamcross` | Hands/fingers crossing over each other | 1 | 3 | **0** | 7 | **0** | **11** |
| `hamupperarm` | Upper arm | 3 | 2 | 3 | 3 | **0** | **11** |
| `hamelbowinside` | Inside crook of the elbow | 1 | 1 | **0** | 3 | 2 | **7** |
| `hambehind` | Positioned behind the target | 2 | **0** | 3 | **0** | 1 | **6** |
| `hameyebrows` | Eyebrows | **0** | 1 | 2 | 3 | **0** | **6** |
| `hamwristpulse` | Inside of the wrist *(corpus variant)* | 1 | 4 | **0** | **0** | **0** | **5** |
| `hamneutralspace` | Open neutral signing space in front | **0** | **0** | **0** | **0** | **0** | **0** |

---

## 4. Movement 1 (46 Tags)

Describes **straight-line paths** (`hammove*`, 18 directions), **curves/arcs/waves/zigzags**, and **how the motion feels** (small vs. large, fast vs. slow, repeated vs. held still).

| HamNoSys Tag | Plain-English Meaning | DGS (`989`) | BSL (`964`) | GSL (`1046`) | LSF (`1045`) | ISL (`612`) | **Total** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hamsmallmod` | Small / short movement size | 323 | 277 | 532 | 368 | 119 | **1,619** |
| `hambetween` | Halfway blend between two symbols | 91 | 427 | 590 | 238 | 75 | **1,421** |
| `hamrepeatfromstart` | Repeat motion once from start | 305 | 232 | 232 | 278 | 107 | **1,154** |
| `hammoved` | Move Down | 209 | 173 | 191 | 186 | 88 | **847** |
| `hammoveo` | Move Out (forward) | 105 | 123 | 147 | 119 | 83 | **577** |
| `hammover` | Move Right | 105 | 116 | 151 | 114 | 59 | **545** |
| `hamlargemod` | Large / wide movement size | 64 | 105 | 136 | 127 | 54 | **486** |
| `hamrepeatfromstartseveral` | Repeat motion several times from start | 75 | 33 | 166 | 140 | 30 | **444** |
| `hammoveu` | Move Up | 53 | 85 | 92 | 94 | 43 | **367** |
| `hammovel` | Move Left | 67 | 75 | 101 | 90 | 30 | **363** |
| `hamfast` | Fast movement speed | 7 | 28 | 177 | 94 | 19 | **325** |
| `hamarcu` | Curved arc bowing Up | 54 | 55 | 92 | 69 | 18 | **288** |
| `hammovedo` | Move Down-Out | 65 | 55 | 57 | 57 | 20 | **254** |
| `hammovei` | Move In (toward body) | 51 | 47 | 50 | 71 | 26 | **245** |
| `hammoveor` | Move Out-Right | 85 | 27 | 47 | 47 | 8 | **214** |
| `hamhalt` | Abrupt stop at end of motion | 6 | 19 | 153 | 7 | 1 | **186** |
| `hamarcd` | Curved arc bowing Down | 33 | 36 | 43 | 53 | 19 | **184** |
| `hammovedl` | Move Down-Left | 53 | 37 | 39 | 22 | 10 | **161** |
| `hamarcr` | Curved arc bowing Right | 35 | 30 | 41 | 24 | 13 | **143** |
| `hamtense` | Tense / sharp / emphatic movement | **0** | 12 | 93 | 28 | **0** | **133** |
| `hammoveol` | Move Out-Left | 22 | 24 | 56 | 15 | 10 | **127** |
| `hammoveur` | Move Up-Right | 17 | 31 | 28 | 22 | 8 | **106** |
| `hamarcl` | Curved arc bowing Left | 11 | 22 | 37 | 20 | 9 | **99** |
| `hammoveuo` | Move Up-Out | 33 | 18 | 20 | 16 | 6 | **93** |
| `hammovedr` | Move Down-Right | 31 | 18 | 17 | 17 | 6 | **89** |
| `hamslow` | Slow movement speed | 2 | 18 | 22 | 34 | 9 | **85** |
| `hammoveil` | Move In-Left | 34 | 13 | 17 | 13 | 5 | **82** |
| `hamrepeatreverse` | Repeat motion back-and-forth (reverse) | 9 | 3 | 56 | 4 | **0** | **72** |
| `hammoveir` | Move In-Right | 17 | 15 | 22 | 5 | 5 | **64** |
| `hammoveui` | Move Up-In | 8 | 9 | 23 | 9 | 11 | **60** |
| `hamwavy` | Wavy undulating path | 12 | 7 | 9 | 10 | 19 | **57** |
| `hammoveul` | Move Up-Left | 5 | 8 | 18 | 6 | 2 | **39** |
| `hamrepeatcontinue` | Repeat motion continuing forward once | 1 | 14 | 8 | 11 | 3 | **37** |
| `hamrepeatcontinueseveral` | Repeat motion continuing forward several times | 2 | 7 | 4 | 19 | 3 | **35** |
| `hammovedi` | Move Down-In | 4 | 7 | 8 | 5 | 1 | **25** |
| `hamzigzag` | Sharp zigzag path | 2 | 5 | 1 | 2 | 14 | **24** |
| `hamnomotion` | Hold completely still (no movement) | **0** | 7 | 7 | **0** | 9 | **23** |
| `hamellipseh` | Horizontal oval/ellipse path | 10 | 1 | 9 | 1 | **0** | **21** |
| `hamrest` | Brief pause / hold | **0** | 2 | 14 | 2 | 1 | **19** |
| `hamellipsev` | Vertical oval/ellipse path | 3 | 2 | 3 | 4 | **0** | **12** |
| `hamdecreasing` | Shrinking smaller during repetition | **0** | 3 | **0** | 5 | **0** | **8** |
| `hamincreasing` | Growing larger during repetition | 2 | **0** | 1 | **0** | 3 | **6** |
| `hamellipseur` | Diagonal oval tilted Up-Right | 1 | 1 | **0** | **0** | **0** | **2** |
| `hammovecross` | Crossing path move *(corpus variant)* | **0** | 1 | **0** | **0** | **0** | **1** |
| `hamellipseul` | Diagonal oval tilted Up-Left | **0** | **0** | **0** | **0** | **0** | **0** |
| `hamspace` | Spacing separator between elements | **0** | **0** | **0** | **0** | **0** | **0** |

---

## 5. Movement 2 (35 Tags)

Describes **circular paths** (`hamcircle*`, 18 planes), **in-place wrist/finger actions** (nodding, twisting, finger-wiggling, changing handshape/palm mid-sign via `hamreplace`), and **clockface start/end points** (`hamclock*`).

| HamNoSys Tag | Plain-English Meaning | DGS (`989`) | BSL (`964`) | GSL (`1046`) | LSF (`1045`) | ISL (`612`) | **Total** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hamreplace` | Change handshape or orientation mid-sign | 380 | 404 | 540 | 526 | 215 | **2,065** |
| `hambetween` | Halfway blend between two symbols | 91 | 427 | 590 | 238 | 75 | **1,421** |
| `hamfingerplay` | Fingers wiggling / fluttering | 25 | 31 | 52 | 21 | 15 | **144** |
| `hamswinging` | Wrist swinging side to side | 5 | 25 | 47 | 5 | 30 | **112** |
| `hamcircleu` | Circle facing Up (horizontal plane) | 20 | 24 | 30 | 25 | 9 | **108** |
| `hamcirclei` | Circle facing In (toward signer) | 11 | 20 | 23 | 33 | 11 | **98** |
| `hamcirclel` | Circle facing Left (side vertical plane) | 30 | 23 | 24 | 13 | 7 | **97** |
| `hamcircleo` | Circle facing Out (front vertical plane) | 7 | 5 | 27 | 14 | 27 | **80** |
| `hamnodding` | Wrist nodding up and down | **0** | 13 | 35 | 8 | 16 | **72** |
| `hamtwisting` | Forearm/wrist twisting back and forth | 6 | 9 | 31 | 6 | 6 | **58** |
| `hamcircled` | Circle facing Down (horizontal plane) | 7 | 4 | 13 | 13 | 3 | **40** |
| `hamstircw` | Small clockwise stirring twist | 2 | 6 | 20 | 2 | 6 | **36** |
| `hamclockfull` | Full 360° circle modifier | **0** | **0** | 23 | 7 | **0** | **30** |
| `hamcircler` | Circle facing Right (side vertical plane) | 3 | 10 | 4 | 10 | **0** | **27** |
| `hamcircleol` | Circle tilted Out-Left | 6 | 2 | 15 | **0** | 2 | **25** |
| `hamclocku` | Circle start/end at 12 o'clock (top) | 1 | 4 | 4 | 5 | 1 | **15** |
| `hamcircleir` | Circle tilted In-Right | 6 | 3 | 3 | **0** | **0** | **12** |
| `hamclockl` | Circle start/end at 9 o'clock (left) | **0** | 1 | 2 | 7 | **0** | **10** |
| `hamclockdr` | Circle start/end at 4:30 (bottom-right) | 1 | **0** | 3 | 1 | 1 | **6** |
| `hamclockur` | Circle start/end at 1:30 (top-right) | **0** | 1 | 2 | 2 | 1 | **6** |
| `hamcircleil` | Circle tilted In-Left | 1 | 2 | 1 | **0** | 1 | **5** |
| `hamcircledl` | Circle tilted Down-Left | 1 | 2 | **0** | 1 | **0** | **4** |
| `hamclockd` | Circle start/end at 6 o'clock (bottom) | **0** | 2 | 1 | **0** | 1 | **4** |
| `hamcircleui` | Circle tilted Up-In | **0** | 1 | **0** | **0** | 2 | **3** |
| `hamcircleul` | Circle tilted Up-Left | 1 | 2 | **0** | **0** | **0** | **3** |
| `hamcircleur` | Circle tilted Up-Right | **0** | 2 | **0** | **0** | 1 | **3** |
| `hamclockdl` | Circle start/end at 7:30 (bottom-left) | **0** | **0** | 3 | **0** | **0** | **3** |
| `hamclockr` | Circle start/end at 3 o'clock (right) | **0** | **0** | **0** | 3 | **0** | **3** |
| `hamstirccw` | Small counter-clockwise stirring twist | **0** | **0** | 1 | 2 | **0** | **3** |
| `hamcircledo` | Circle tilted Down-Out | **0** | **0** | **0** | 2 | **0** | **2** |
| `hamcircleor` | Circle tilted Out-Right | **0** | 1 | **0** | 1 | **0** | **2** |
| `hamcircledi` | Circle tilted Down-In | **0** | **0** | **0** | 1 | **0** | **1** |
| `hamcircledr` | Circle tilted Down-Right | **0** | **0** | **0** | 1 | **0** | **1** |
| `hamcircleuo` | Circle tilted Up-Out | **0** | **0** | 1 | **0** | **0** | **1** |
| `hamclockul` | Circle start/end at 10:30 (top-left) | **0** | **0** | **0** | **0** | **0** | **0** |

---

## 6. Two-handed (30 Tags)

Describes **how both hands work together** (mirrored, parallel, alternating, or helper-hand separation via `hamparbegin`/`hamplus`/`hamparend`), plus sequence/grouping brackets and phrase markers. *(Note: Row 1 of the HamNoSys editor also includes one 3-tag shortcut button combining `hamsymmlr` + `hamfingerstraightmod` + `hamlargemod`.)*

| HamNoSys Tag | Plain-English Meaning | DGS (`989`) | BSL (`964`) | GSL (`1046`) | LSF (`1045`) | ISL (`612`) | **Total** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `hamparbegin` | Start simultaneous block (two hands / parallel actions) | 493 | 524 | 733 | 688 | 292 | **2,730** |
| `hamparend` | End simultaneous block | 493 | 524 | 733 | 688 | 292 | **2,730** |
| `hamplus` | Separator between dominant & helper hand inside parallel block | 237 | 355 | 535 | 455 | 206 | **1,788** |
| `hamsymmlr` | Both hands mirror left-to-right | 335 | 378 | 543 | 342 | 155 | **1,753** |
| `hamfingerstraightmod` | Selected finger held straight | 226 | 143 | 304 | 258 | 59 | **990** |
| `hamseqbegin` | Start sequential block (one action after another) | 99 | 69 | 231 | 302 | 18 | **719** |
| `hamseqend` | End sequential block | 99 | 69 | 231 | 302 | 18 | **719** |
| `hamindexfinger` | Index finger reference | 85 | 126 | 212 | 186 | 76 | **685** |
| `hammiddlefinger` | Middle finger reference | 21 | 95 | 184 | 161 | 49 | **510** |
| `hamlargemod` | Large / wide movement size | 64 | 106 | 139 | 127 | 55 | **491** |
| `hamsymmpar` | Both hands move parallel (same direction) | 65 | 85 | 41 | 77 | 36 | **304** |
| `hamthumb` | Thumb (specific finger reference) | 25 | 46 | 68 | 109 | 21 | **269** |
| `hampinky` | Pinky (little) finger reference | 21 | 78 | 75 | 58 | 35 | **267** |
| `hamringfinger` | Ring finger reference | 6 | 46 | 35 | 21 | 20 | **128** |
| `hamalternatingmotion` | Both hands alternate back and forth | 6 | 29 | 61 | 6 | 20 | **122** |
| `hamfusionbegin` | Start fused/blended movement block | 6 | **0** | 11 | **0** | **0** | **17** |
| `hamfusionend` | End fused/blended movement block | 6 | **0** | 11 | **0** | **0** | **17** |
| `hametc` | Etc. / continuing similar movement | 5 | **0** | **0** | **0** | **0** | **5** |
| `hamnondominant` | Explicitly marks non-dominant hand action | 3 | **0** | 2 | **0** | **0** | **5** |
| `hamaltbegin` | Start alternative-variant block | **0** | **0** | **0** | **0** | **0** | **0** |
| `hamaltend` | End alternative-variant block | **0** | **0** | **0** | **0** | **0** | **0** |
| `hamcomma` | Brief phrase pause (comma) | **0** | **0** | **0** | **0** | **0** | **0** |
| `hamcorefref` | Link back to anchored reference | **0** | **0** | **0** | **0** | **0** | **0** |
| `hamcoreftag` | Reference anchor tag (for cross-referencing) | **0** | **0** | **0** | **0** | **0** | **0** |
| `hamexclaim` | Exclamatory emphasis marker | **0** | **0** | **0** | **0** | **0** | **0** |
| `hamfullstop` | End of sign phrase (period) | **0** | **0** | **0** | **0** | **0** | **0** |
| `hammetaalt` | Alternative-form separator | **0** | **0** | **0** | **0** | **0** | **0** |
| `hammime` | Pantomime / gestural depiction marker | **0** | **0** | **0** | **0** | **0** | **0** |
| `hamnonipsi` | Non-dominant hand on opposite side | **0** | **0** | **0** | **0** | **0** | **0** |
| `hamquery` | Question / uncertain notation marker | **0** | **0** | **0** | **0** | **0** | **0** |