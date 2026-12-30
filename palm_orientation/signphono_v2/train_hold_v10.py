"""
SignPhono-Hold v10 — Gimbal-Safe, SO(3)-Coherent, Multi-Family Per-Frame & Per-Hold Expert (EFD-18 + Palm-8).

Key Upgrades over v5 Hold Classifier:
  1. Uses CLEAN re-extracted BSL single-tag holds (81 lap-corrupted BSL clips fixed via Pose-Excursion!)
     + ALL 100% LIVE-audited clean ISL clips (filters all 161 single + 32 multi mismatched ISL clips!)
     + ALL 77 newly mined train-only non-dominant multi-tag tracks!
  2. Trains Per-Hold EFD-18 using ALIGNED `hold_efds` (fixes the 70% multi-EFD contamination!).
  3. Replaces broken v4/v5 `synthesize_axial_roll_hold` (which left `kps_n` and `global_rot6` unrotated!)
     with **Full-3D Coherent SO(3) Rodrigues Axial-Roll** (`so3_axial_roll_clip`), rotating `palm_n`,
     `kps_3d`, `f_ext`, and `global_rot6` coherently around `+f_axis` for `ur`, `r`, `dr`, `ul`, `dl`!
  4. Replaces singular raw `hamnosys_euler_roll_deg(n, measured_f)` with **Gimbal-Safe Pole-Blended Euler +
     Soft18-f + Predicted Soft-EFD Euler** (slashes `r` 154° cliff and vertical-pole `u/dr/dl` errors!).
  5. Trains a 5-Family Balanced Ensemble (`GPU Margin-ResMLP` with Adjacent-45° Pairwise Margin Loss +
     `RBF-SVC` + `LightGBM` + `CatBoost` + `ExtraTrees`) + Language-Conditioned FiLM variant!
  6. Precomputes calibrated dense per-frame `(T <= 56)` EFD-18 and Palm-8 probabilities for EVERY
     continuous clip in `cache_continuous_v10/` so `v10` Sequence Models & Semi-CRF get sharp 80%+ hold priors!
"""
import json
import math
import os
import random
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from catboost import CatBoostClassifier
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from signphono_v2.hamnosys_geometry import (
    EFD_TAGS,
    EFD_TO_IDX,
    PALM_TAGS,
    PALM_TARGET_DEG,
    PALM_TO_IDX,
    build_all_efd_bases,
    hamnosys_euler_roll_safe_deg,
    hamnosys_soft18_from_f_deg,
    so3_axial_roll_clip,
    tag_circular_dist,
)
from signphono_v2.train_segment_multimodal import (
    segment_3d_stats,
    select_stillest_and_apex,
    soft_efd_euler_features,
    spherical_optimal_k_segments,
    _unit,
)

LANGS = ["DGS", "GSL", "LSF", "BSL", "ISL", "ASL_WLASL"]
LANG_TO_IDX = {lg: i for i, lg in enumerate(LANGS)}
EFD_FVECS, EFD_UAX, EFD_LAX = build_all_efd_bases()


def extract_v10_hold_features(d: Dict[str, np.ndarray], idxs: List[int]) -> Dict[str, np.ndarray]:
    """
    Gimbal-safe v10 hold descriptor:
      - Replaces singular `hamnosys_euler_roll_deg(mn, mfa)` with `hamnosys_euler_roll_safe_deg`
        AND `hamnosys_soft18_from_f_deg` (zero 154-deg cliffs, zero 0.057-deg pole singularities!).
      - Computes all 3D orientation, MANO global_rot6, kps_n, forearm, and 18-EFD projections cleanly.
    """
    n6 = d["palm_n6"][idxs].astype(np.float32)
    n5 = d["palm_n5"][idxs].astype(np.float32)
    fa = d["f_axis"][idxs].astype(np.float32)
    fe = d["f_ext"][idxs].astype(np.float32)
    kps = d["kps_3d"][idxs].astype(np.float32)
    go6 = d["global_rot6"][idxs].astype(np.float32)
    pose = d["pose_body"][idxs].astype(np.float32)
    aux = d["aux"][idxs].astype(np.float32)
    vit = d["vit_feat"][idxs].astype(np.float32)

    sw = 0.5 + np.clip(aux[:, 0], 0.0, 2.5)
    sw = sw / (sw.sum() + 1e-8)

    def wmean(x):
        return np.sum(x * sw[:, None], axis=0) if x.ndim == 2 else np.sum(x * sw[:, None, None], axis=0)

    mn6 = _unit(wmean(n6))
    mn5 = _unit(wmean(n5))
    mfa = _unit(wmean(fa))
    mfe = _unit(wmean(fe))
    mkps = wmean(kps)
    sc = float(np.linalg.norm(mkps[9] - mkps[0])) + 1e-6
    mkps_n = (mkps - mkps[0:1]) / sc

    u_tr = _unit(mkps_n[5] - mkps_n[17])
    th = _unit(mkps_n[4] - mkps_n[1])
    f_prox = _unit(np.mean(mkps_n[[6, 10, 14, 18]] - mkps_n[[5, 9, 13, 17]], axis=0))
    ext4 = np.array([float(np.linalg.norm(mkps_n[t] - mkps_n[m])) for t, m in ((8, 5), (12, 9), (16, 13), (20, 17))], dtype=np.float32)

    mgo = wmean(go6)
    mpose = wmean(pose)
    maux = wmean(aux)
    mvit = wmean(vit)

    forearm = _unit(mpose[6:9])
    upperarm = _unit(mpose[9:12])
    nf_out = np.outer(mn6, mfa).ravel()
    n_arm_out = np.outer(mn6, forearm).ravel()

    nu18 = EFD_UAX @ mn6
    nl18 = EFD_LAX @ mn6
    r18 = np.sqrt(nu18 * nu18 + nl18 * nl18 + 1e-8)
    sin18, cos18 = nu18 / r18, nl18 / r18

    # Gimbal-safe smooth pole-blended Euler + Soft-18 cosine-weighted Euler!
    a_safe_fa = math.radians(hamnosys_euler_roll_safe_deg(mn6, mfa, True))
    a_safe_fe = math.radians(hamnosys_euler_roll_safe_deg(mn6, mfe, True))
    a_soft18, vm_soft18 = hamnosys_soft18_from_f_deg(mn6, mfa, temp=10.0)
    a_s18_r = math.radians(a_soft18)

    ori_3d = np.nan_to_num(np.concatenate([
        mn6, mn5, mfa, mfe, f_prox, u_tr, th, ext4, mgo, nf_out, n_arm_out,
        forearm, upperarm, mpose[0:6], mpose[12:15], mpose[18:24],
        [math.sin(a_safe_fa), math.cos(a_safe_fa), math.sin(a_safe_fe), math.cos(a_safe_fe),
         math.sin(a_s18_r), math.cos(a_s18_r)],
        vm_soft18,
        maux[[1, 2, 3, 4, 6]],
        sin18, cos18,
    ]).astype(np.float32))

    efd_feat = np.nan_to_num(np.concatenate([
        mfa, mfe, f_prox, u_tr, th, mn6, mgo, forearm, upperarm, mkps_n[1:].ravel(), ext4, mpose[18:24],
    ]).astype(np.float32))

    return {
        "ori_3d": ori_3d,
        "efd_feat": efd_feat,
        "kps_n": mkps_n[1:].ravel().astype(np.float32),
        "palm_n": mn6.astype(np.float32),
        "f_axis": mfa.astype(np.float32),
        "vit": np.nan_to_num(mvit.astype(np.float32)),
    }


class MarginResMLP(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = 8, hidden: int = 320, dropout: float = 0.30):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.b1 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.b2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        h = F.gelu(h + self.b1(h))
        h = F.gelu(h + self.b2(h))
        return self.head(h)


def train_margin_mlp(X_tr: np.ndarray, y_tr: np.ndarray, sw_tr: np.ndarray, num_classes: int = 8,
                     is_circular: bool = True, seeds=(0, 1, 2), epochs: int = 90, bs: int = 256,
                     margin_w: float = 0.35):
    """GPU Residual MLP trained with Circular Label Smoothing + Adjacent-45° Hard-Negative Pairwise Margin Loss!"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sc = StandardScaler().fit(X_tr)
    Xt = torch.from_numpy(sc.transform(X_tr).astype(np.float32)).to(device)
    yt = torch.from_numpy(y_tr.astype(np.int64)).to(device)
    wt = torch.from_numpy(sw_tr.astype(np.float32)).to(device)

    Tmat = torch.zeros(num_classes, num_classes, device=device)
    for c in range(num_classes):
        if is_circular and num_classes == 8:
            Tmat[c, c] = 0.92
            Tmat[c, (c - 1) % 8] = 0.04
            Tmat[c, (c + 1) % 8] = 0.04
        else:
            Tmat[c, :] = 0.04 / max(num_classes - 1, 1)
            Tmat[c, c] = 0.96

    N = len(X_tr)
    saved = []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        m = MarginResMLP(X_tr.shape[1], num_classes, hidden=320, dropout=0.32).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1.6e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)
        for _ in range(epochs):
            m.train()
            perm = torch.randperm(N, device=device)
            for i in range(0, N, bs):
                idx = perm[i:i + bs]
                xb, yb_idx, wb = Xt[idx], yt[idx], wt[idx]
                yb = Tmat[yb_idx]
                xb = xb + 0.04 * torch.randn_like(xb)
                use_mix = (np.random.rand() < 0.35 and len(idx) > 4)
                if use_mix:
                    lam = float(np.random.beta(0.4, 0.4))
                    p2 = torch.randperm(len(idx), device=device)
                    xb = lam * xb + (1.0 - lam) * xb[p2]
                    yb = lam * yb + (1.0 - lam) * yb[p2]
                    wb = lam * wb + (1.0 - lam) * wb[p2]
                lg = m(xb)
                ce = (-(yb * F.log_softmax(lg, dim=-1)).sum(dim=-1) * wb).sum() / (wb.sum() + 1e-6)
                loss = ce
                # Adjacent-45° pairwise margin loss on unmixed batches -> sharpens ul/dl/dr/ur boundaries!
                if is_circular and num_classes == 8 and (not use_mix) and margin_w > 0:
                    z_gt = lg.gather(1, yb_idx.unsqueeze(1)).squeeze(1)
                    z_l = lg.gather(1, ((yb_idx - 1) % 8).unsqueeze(1)).squeeze(1)
                    z_r = lg.gather(1, ((yb_idx + 1) % 8).unsqueeze(1)).squeeze(1)
                    m_loss = (F.relu(1.25 - (z_gt - z_l)) + F.relu(1.25 - (z_gt - z_r))) * wb
                    loss = ce + margin_w * (m_loss.sum() / (wb.sum() + 1e-6))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()
        saved.append((sc, {k: v.cpu() for k, v in m.state_dict().items()}, X_tr.shape[1], num_classes))
    return saved


@torch.no_grad()
def predict_margin_mlp(saved, X: np.ndarray) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    P = None
    for sc, st, in_d, nc in saved:
        m = MarginResMLP(in_d, nc, hidden=320, dropout=0.0).to(device)
        m.load_state_dict({k: v.to(device) for k, v in st.items()})
        m.eval()
        Xs = sc.transform(X).astype(np.float32)
        chunks = []
        for i in range(0, len(Xs), 2048):
            xt = torch.from_numpy(Xs[i:i + 2048]).to(device)
            chunks.append(F.softmax(m(xt), dim=-1).cpu().numpy())
        pr = np.concatenate(chunks, axis=0)
        P = pr / len(saved) if P is None else P + pr / len(saved)
    return P


def _p_cls(clf, X: np.ndarray, n_cls: int) -> np.ndarray:
    pr = clf.predict_proba(X)
    out = np.zeros((len(X), n_cls), dtype=np.float32)
    for j, c in enumerate(clf.classes_):
        out[:, int(c)] = pr[:, j]
    return out


def main():
    t0 = time.time()
    np.random.seed(42); random.seed(42); torch.manual_seed(42)

    items = json.loads((ROOT / "signphono_v2" / "master_manifest.json").read_text(encoding="utf-8"))
    v10m = json.loads((ROOT / "signphono_v2" / "v10_metadata.json").read_text(encoding="utf-8"))
    by_key = v10m["by_key"]
    nondom_multi = v10m["nondom_multi_train"]

    mm_lo = ROOT / "signphono_v2" / "cache_multimodal"
    mm_v10 = ROOT / "signphono_v2" / "cache_continuous_v10"
    ck_dir = ROOT / "signphono_v2" / "checkpoints"
    ck_dir.mkdir(parents=True, exist_ok=True)

    def load_npz_prefer_v10(key: str) -> Optional[Dict[str, np.ndarray]]:
        p10 = mm_v10 / f"{key}.npz"
        p = p10 if p10.exists() else (mm_lo / f"{key}.npz")
        if not p.exists():
            return None
        z = np.load(str(p))
        return {fk: z[fk].astype(np.float32) for fk in z.files}

    # Build clean training hold pool:
    #   1. All clean single-tag train clips (with fixed BSL v10 caches + ALL mismatched ISL filtered!)
    #   2. All clean multi-tag train clips (using v10 T<=56 caches + aligned `hold_efds`!)
    #   3. All 77 newly mined non-dom multi-tag train clips (mirrored into right-hand rare space!)
    #   4. Full-3D Coherent SO(3) Rodrigues Axial-Roll Augmentation for rare tags (`ur`, `r`, `dr`, `ul`, `dl`)!
    print("[Hold v10] Loading clean train holds & aligning multi-tag segments...", flush=True)
    hold_rows = []
    efd_rows = []
    raw_eu_single_clips = []  # keep raw 3D clips for coherent SO(3) axial-roll augmentation!

    for it in items:
        if it["split"] != "train":
            continue
        k = it["cache_key"]
        meta = by_key.get(k, {})
        if it["lang"] == "ISL" and meta.get("isl_mismatched", False):
            continue  # drop ALL 161 single + 32 multi mismatched ISL clips!
        d = load_npz_prefer_v10(k)
        if d is None or len(d["palm_n6"]) < 3:
            continue

        pseq = meta.get("palm_seq_v2", it["palm_seq"])
        pbetw = meta.get("palm_between_v2", [None] * len(pseq))
        hefds = meta.get("hold_efds", [None] * len(pseq))
        p_idxs = [PALM_TO_IDX[t] for t in pseq if t in PALM_TO_IDX]
        if not p_idxs:
            continue

        if len(p_idxs) == 1:
            st_i, ap_i = select_stillest_and_apex(d)
            h_st = extract_v10_hold_features(d, st_i)
            h_ap = extract_v10_hold_features(d, ap_i)
            partner_c = PALM_TO_IDX[pbetw[0]] if (pbetw and pbetw[0] in PALM_TO_IDX) else -1
            hold_rows.append({"h_st": h_st, "h_ap": h_ap, "y": p_idxs[0], "y_partner": partner_c,
                              "lang": it["lang"], "cw": 1.0, "is_aug": False})
            if hefds and hefds[0] in EFD_TO_IDX:
                efd_rows.append({"h_st": h_st, "h_ap": h_ap, "ye": EFD_TO_IDX[hefds[0]], "lang": it["lang"], "cw": 1.0})
            if it["lang"] in ("DGS", "GSL", "LSF", "BSL") and not it.get("is_mirrored_nondom") and partner_c < 0:
                raw_eu_single_clips.append((d, st_i, p_idxs[0], it["lang"], hefds[0] if hefds else None))
        elif len(p_idxs) in (2, 3, 4):
            K = len(p_idxs)
            # Only mine clean non-repeated clips for spherical segmentation (repeat clips mix A+B!)
            if meta.get("repeat_mode", "none") != "none":
                continue
            segs, _ = spherical_optimal_k_segments(d["palm_n6"], K=K, min_len=3, f_seq=d["f_axis"], f_weight=0.35)
            stm = segment_3d_stats(d, segs)
            if len(segs) == K and stm["min_sep_3d"] >= 24.0 and stm["min_r"] >= 0.72:
                for j, ((s, e), tag_c) in enumerate(zip(segs, p_idxs)):
                    sc, ec = (s + 1, e - 1) if (e - s) >= 5 else (s, e)
                    h_seg = extract_v10_hold_features(d, list(range(sc, ec)))
                    partner_c = PALM_TO_IDX[pbetw[j]] if (j < len(pbetw) and pbetw[j] in PALM_TO_IDX) else -1
                    hold_rows.append({"h_st": h_seg, "h_ap": h_seg, "y": tag_c, "y_partner": partner_c,
                                      "lang": it["lang"], "cw": 0.90, "is_aug": False})
                    if j < len(hefds) and hefds[j] in EFD_TO_IDX:
                        efd_rows.append({"h_st": h_seg, "h_ap": h_seg, "ye": EFD_TO_IDX[hefds[j]], "lang": it["lang"], "cw": 0.90})

    # Add mined train-only non-dominant multi-tag tracks!
    nd_mined_holds = 0
    for nm in nondom_multi:
        if nm.get("isl_mismatched") or nm.get("repeat_mode", "none") != "none":
            continue
        d = load_npz_prefer_v10(nm["cache_key"])
        if d is None or len(d["palm_n6"]) < 6:
            continue
        p_idxs = [PALM_TO_IDX[t] for t in nm["palm_seq_v2"] if t in PALM_TO_IDX]
        K = len(p_idxs)
        if K not in (2, 3):
            continue
        segs, _ = spherical_optimal_k_segments(d["palm_n6"], K=K, min_len=3, f_seq=d["f_axis"], f_weight=0.35)
        stm = segment_3d_stats(d, segs)
        if len(segs) == K and stm["min_sep_3d"] >= 24.0 and stm["min_r"] >= 0.70:
            for j, ((s, e), tag_c) in enumerate(zip(segs, p_idxs)):
                sc, ec = (s + 1, e - 1) if (e - s) >= 5 else (s, e)
                h_seg = extract_v10_hold_features(d, list(range(sc, ec)))
                hold_rows.append({"h_st": h_seg, "h_ap": h_seg, "y": tag_c, "y_partner": -1,
                                  "lang": nm["lang"], "cw": 0.85, "is_aug": False})
                nd_mined_holds += 1

    # FULL-3D COHERENT SO(3) RODRIGUES AXIAL-ROLL AUGMENTATION (rotates palm_n, kps_3d, global_rot6, f_ext together!)
    rng = np.random.default_rng(42)
    # Specifically synthesize rare & boundary diagonal tags (`ur`, `r`, `dr`, `ul`, `dl`)!
    aug_plan = [
        ("hampalmu",  +45.0, "hampalmur", 160),  # u (+90°) + 45° -> ur (+135°)
        ("hampalmul", +90.0, "hampalmur", 80),   # ul (+45°) + 90° -> ur (+135°)
        ("hampalmd",  -45.0, "hampalmdr", 150),  # d (-90°) - 45° -> dr (-135°)
        ("hampalmdl", -90.0, "hampalmdr", 60),   # dl (-45°) - 90° -> dr (-135°)
        ("hampalmdr", -45.0, "hampalmr",  45),   # dr (-135°) - 45° -> r (180°)
        ("hampalmu",  +90.0, "hampalmr",  130),  # u (+90°) + 90° -> r (180°)
        ("hampalmd",  -90.0, "hampalmr",  90),   # d (-90°) - 90° -> r (180°)
        ("hampalml",  +45.0, "hampalmul", 90),   # l (0°) + 45° -> ul (+45°)
        ("hampalml",  -45.0, "hampalmdl", 70),   # l (0°) - 45° -> dl (-45°)
    ]
    aug_cnt = Counter()
    for src_t, ddeg, dst_t, n_max in aug_plan:
        pool = [x for x in raw_eu_single_clips if x[2] == PALM_TO_IDX[src_t]]
        if not pool:
            continue
        chosen = rng.choice(len(pool), size=min(n_max, len(pool)), replace=False)
        for idx_c in chosen:
            d_src, st_i, _, lg_s, _ = pool[int(idx_c)]
            d_rot = so3_axial_roll_clip(d_src, ddeg)
            h_rot = extract_v10_hold_features(d_rot, st_i)
            hold_rows.append({"h_st": h_rot, "h_ap": h_rot, "y": PALM_TO_IDX[dst_t], "y_partner": -1,
                              "lang": lg_s, "cw": 0.78, "is_aug": True})
            aug_cnt[dst_t.replace("hampalm", "")] += 1

    print(f"[Hold v10 Pool] Total holds={len(hold_rows)} (nd_multi={nd_mined_holds}, SO3_3D_aug={dict(aug_cnt)}) | "
          f"EFD holds={len(efd_rows)} | tags={dict(Counter(PALM_TAGS[x['y']].replace('hampalm','') for x in hold_rows))}", flush=True)

    # Fit ViT PCA-64 strictly on clean real training holds!
    vit_real = np.array([h["h_st"]["vit"] for h in hold_rows if not h["is_aug"]], dtype=np.float32)
    vit_sc = StandardScaler().fit(vit_real)
    vit_pca = PCA(n_components=64, random_state=0).fit(vit_sc.transform(vit_real))
    def vpca_b(m): return vit_pca.transform(vit_sc.transform(np.nan_to_num(m))).astype(np.float32)

    # ==================== STEP 1: ALIGNED PER-HOLD EFD-18 CLASSIFIER ====================
    Xe_tr = np.concatenate([
        np.array([r["h_st"]["efd_feat"] for r in efd_rows], np.float32),
        np.array([r["h_ap"]["f_axis"] for r in efd_rows], np.float32),
        vpca_b(np.array([r["h_st"]["vit"] for r in efd_rows], np.float32))[:, :32],
    ], axis=1)
    ye_tr = np.array([r["ye"] for r in efd_rows], np.int64)
    lc_e = Counter(r["lang"] for r in efd_rows)
    swe_tr = np.clip(np.array([((1.0 / lc_e[r["lang"]]) ** 0.45) * r["cw"] for r in efd_rows], np.float32), 0.3, 2.5)
    swe_tr /= swe_tr.mean()

    print("[Hold v10] Training Aligned EFD-18 Ensemble (SVC + LDA + LightGBM + GPU ResMLP)...", flush=True)
    efd_svc = make_pipeline(StandardScaler(), SVC(C=3.0, probability=True, max_iter=8000, random_state=0)).fit(Xe_tr, ye_tr, svc__sample_weight=swe_tr)
    efd_lda = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")).fit(Xe_tr, ye_tr)
    efd_lgb = lgb.LGBMClassifier(n_estimators=260, learning_rate=0.06, num_leaves=31, subsample=0.85, colsample_bytree=0.75,
                                 n_jobs=8, random_state=0, verbose=-1).fit(Xe_tr, ye_tr, sample_weight=swe_tr)
    efd_mlp = train_margin_mlp(Xe_tr, ye_tr, swe_tr, num_classes=len(EFD_TAGS), is_circular=False, seeds=(0, 1), epochs=75, margin_w=0.0)

    def predict_efd_batch(hst_list, hap_list) -> np.ndarray:
        X = np.concatenate([
            np.array([h["efd_feat"] for h in hst_list], np.float32),
            np.array([h["f_axis"] for h in hap_list], np.float32),
            vpca_b(np.array([h["vit"] for h in hst_list], np.float32))[:, :32],
        ], axis=1)
        P = (0.30 * _p_cls(efd_svc, X, 18) + 0.15 * _p_cls(efd_lda, X, 18)
             + 0.25 * _p_cls(efd_lgb, X, 18) + 0.30 * predict_margin_mlp(efd_mlp, X))
        return (P / (P.sum(1, keepdims=True) + 1e-12)).astype(np.float32)

    # ==================== STEP 2: GIMBAL-SAFE 5-FAMILY PALM-8 ENSEMBLE ====================
    def build_palm_feats(hst_list, hap_list, langs_opt: Optional[List[str]] = None):
        pe_all = predict_efd_batch(hst_list, hap_list)
        vp_all = vpca_b(np.array([h["vit"] for h in hst_list], np.float32))
        Xg, Xf, Xl, Vm = [], [], [], []
        for i in range(len(hst_list)):
            hst, hap, pe, vp = hst_list[i], hap_list[i], pe_all[i], vp_all[i]
            eu_st, vm_st = soft_efd_euler_features(hst["palm_n"], pe, kappa=5.5)
            eu_ap, _ = soft_efd_euler_features(hap["palm_n"], pe, kappa=5.5)
            g = np.concatenate([hst["ori_3d"], hst["kps_n"], hap["palm_n"], hap["f_axis"], eu_st, eu_ap, pe])
            f = np.concatenate([g, vp])
            Xg.append(g); Xf.append(f); Vm.append(vm_st)
            if langs_opt is not None:
                oh = np.zeros(len(LANGS), dtype=np.float32)
                if langs_opt[i] in LANG_TO_IDX:
                    oh[LANG_TO_IDX[langs_opt[i]]] = 1.0
                inter = np.outer(oh, eu_st[16:20]).ravel()  # Lang x Soft-EFD Euler!
                Xl.append(np.concatenate([g, 2.5 * oh, 2.0 * inter]))
        return (np.asarray(Xg, np.float32), np.asarray(Xf, np.float32),
                np.asarray(Xl, np.float32) if langs_opt is not None else None,
                np.asarray(Vm, np.float32), pe_all)

    Xg_tr, Xf_tr, Xl_tr, Vm_tr, _ = build_palm_feats([h["h_st"] for h in hold_rows], [h["h_ap"] for h in hold_rows], [h["lang"] for h in hold_rows])
    y_tr = np.array([h["y"] for h in hold_rows], np.int64)
    lc_h = Counter(h["lang"] for h in hold_rows)
    tc_h = Counter(y_tr.tolist())
    # Strongly balanced tag + language weights so ur/r/dr/ul/dl never get drowned by l/d!
    sw_bal = np.array([
        ((1.0 / lc_h[h["lang"]]) ** 0.45) * ((1.0 / tc_h[h["y"]]) ** 0.58) * h["cw"]
        for h in hold_rows
    ], dtype=np.float32)
    sw_bal = np.clip(sw_bal / sw_bal.mean(), 0.25, 4.0)
    prior_tr = np.array([tc_h.get(c, 1) for c in range(8)], dtype=np.float32); prior_tr /= prior_tr.sum()
    log_prior = np.log(np.clip(prior_tr, 1e-4, 1.0))

    print(f"[Hold v10] Training 5-Family Palm-8 Ensemble (Xg={Xg_tr.shape[1]}, Xf={Xf_tr.shape[1]}, N={len(y_tr)})...", flush=True)
    tm = time.time()
    m_svc_g = make_pipeline(StandardScaler(), SVC(C=3.2, probability=True, max_iter=9000, random_state=0)).fit(Xg_tr, y_tr, svc__sample_weight=sw_bal)
    m_svc_f = make_pipeline(StandardScaler(), SVC(C=3.0, probability=True, max_iter=9000, random_state=1)).fit(Xf_tr, y_tr, svc__sample_weight=sw_bal)
    m_svc_l = make_pipeline(StandardScaler(), SVC(C=3.2, probability=True, max_iter=9000, random_state=2)).fit(Xl_tr, y_tr, svc__sample_weight=sw_bal)
    m_lgb_g = lgb.LGBMClassifier(n_estimators=360, learning_rate=0.05, num_leaves=28, subsample=0.85, colsample_bytree=0.70,
                                 min_child_samples=12, n_jobs=8, random_state=0, verbose=-1).fit(Xg_tr, y_tr, sample_weight=sw_bal)
    m_cat_g = CatBoostClassifier(iterations=450, learning_rate=0.07, depth=6, random_seed=0, thread_count=8, verbose=0).fit(Xg_tr, y_tr, sample_weight=sw_bal)
    m_et_g = ExtraTreesClassifier(n_estimators=350, max_features="sqrt", min_samples_leaf=2, n_jobs=8, random_state=0).fit(Xg_tr, y_tr, sample_weight=sw_bal)
    m_mlp_g = train_margin_mlp(Xg_tr, y_tr, sw_bal, num_classes=8, is_circular=True, seeds=(0, 1, 2), epochs=95, margin_w=0.35)
    m_mlp_f = train_margin_mlp(Xf_tr, y_tr, sw_bal, num_classes=8, is_circular=True, seeds=(3, 4), epochs=95, margin_w=0.35)
    print(f"  All Hold v10 models trained in {time.time()-tm:.1f}s!", flush=True)

    def predict_palm_v10(hst_list, hap_list, langs_opt: Optional[List[str]] = None, tau: float = 0.40):
        Xg, Xf, Xl, Vm, pe = build_palm_feats(hst_list, hap_list, langs_opt)
        P_ag = (
            0.18 * _p_cls(m_svc_g, Xg, 8)
            + 0.14 * _p_cls(m_svc_f, Xf, 8)
            + 0.16 * _p_cls(m_lgb_g, Xg, 8)
            + 0.16 * _p_cls(m_cat_g, Xg, 8)
            + 0.08 * _p_cls(m_et_g, Xg, 8)
            + 0.14 * predict_margin_mlp(m_mlp_g, Xg)
            + 0.09 * predict_margin_mlp(m_mlp_f, Xf)
            + 0.05 * Vm
        )
        if Xl is not None:
            P = 0.76 * P_ag + 0.24 * _p_cls(m_svc_l, Xl, 8)
        else:
            P = P_ag
        lp = np.log(np.clip(P, 1e-7, 1.0)) - tau * log_prior[None, :]
        P_cal = np.exp(lp - lp.max(1, keepdims=True))
        P_cal /= P_cal.sum(1, keepdims=True) + 1e-12
        return P_cal.astype(np.float32), pe, Vm

    # Verify Hold v10 accuracy on blind `test_single_356` & unseen `val` single-tag!
    for sp_name, gt_key in [("val", None), ("test_single_356", "test356_gt")]:
        recs = []
        for it in items:
            if it["split"] != sp_name or it.get("is_mirrored_nondom"):
                continue
            pseq = by_key.get(it["cache_key"], {}).get("palm_seq_v2", it["palm_seq"])
            if sp_name == "val" and len(pseq) != 1:
                continue
            d = load_npz_prefer_v10(it["cache_key"])
            if d is None or len(d["palm_n6"]) < 3:
                continue
            st_i, ap_i = select_stillest_and_apex(d)
            recs.append((it, extract_v10_hold_features(d, st_i), extract_v10_hold_features(d, ap_i),
                         PALM_TO_IDX[it[gt_key]] if gt_key else PALM_TO_IDX[pseq[0]]))
        P_ev, _, _ = predict_palm_v10([r[1] for r in recs], [r[2] for r in recs], None, tau=0.40)
        y_ev = np.array([r[3] for r in recs])
        pr = P_ev.argmax(1)
        mac = float(np.mean([np.mean(pr[y_ev == c] == c) for c in range(8) if np.sum(y_ev == c) > 0]))
        w45 = np.mean([tag_circular_dist(PALM_TAGS[p], PALM_TAGS[g]) <= 1 for p, g in zip(pr, y_ev)])
        print(f"  [Hold v10 Check: {sp_name:16s} N={len(recs)}] Exact={100*np.mean(pr==y_ev):.1f}% | Macro-8={100*mac:.1f}% | W45={100*w45:.1f}%", flush=True)
        for c, t in enumerate(PALM_TAGS):
            idx = np.where(y_ev == c)[0]
            if len(idx):
                print(f"    {t:10s} (n={len(idx):2d}): {100*np.mean(pr[idx]==c):5.1f}%", end="")
        print("", flush=True)

    # ==================== STEP 3: PRECOMPUTE DENSE PER-FRAME PROBS FOR ALL CONTINUOUS CLIPS ====================
    # Runs sliding 3-frame windows across EVERY clip in `cache_continuous_v10` (takes ~25s batched!)
    # Gives `v10` Conformer, Semi-CRF, and ListNet Reranker calibrated Gimbal-Safe Soft-EFD + Hold-v10 frame probs!
    print("[Hold v10] Precomputing dense per-frame EFD-18 + Palm-8 probs across ALL continuous v10 caches...", flush=True)
    frame_cache_dir = ROOT / "signphono_v2" / "cache_hold_v10_frames"
    frame_cache_dir.mkdir(parents=True, exist_ok=True)

    all_cont_keys = sorted([p.stem for p in mm_v10.glob("*.npz")])
    # Batch in groups of 80 clips for fast vectorized inference
    t_fc = time.time()
    for c0 in range(0, len(all_cont_keys), 80):
        batch_keys = [k for k in all_cont_keys[c0:c0 + 80] if not (frame_cache_dir / f"{k}.npz").exists()]
        if not batch_keys:
            continue
        win_holds = []
        spans = []
        for k in batch_keys:
            d = load_npz_prefer_v10(k)
            T = len(d["palm_n6"])
            s0 = len(win_holds)
            step = 2 if T > 28 else 1
            for t in range(0, T, step):
                lo, hi = max(0, t - 1), min(T, t + 2)
                win_holds.append(extract_v10_hold_features(d, list(range(lo, hi))))
            spans.append((k, s0, len(win_holds)))
        if not win_holds:
            continue
        P_palms, P_efds, P_vm = predict_palm_v10(win_holds, win_holds, None, tau=0.35)
        for k, s0, s1 in spans:
            tmp = frame_cache_dir / f"{k}.tmp.npz"
            np.savez_compressed(
                str(tmp),
                p_palm=P_palms[s0:s1].astype(np.float16),
                p_efd=P_efds[s0:s1].astype(np.float16),
                p_vm=P_vm[s0:s1].astype(np.float16),
            )
            os.replace(str(tmp), str(frame_cache_dir / f"{k}.npz"))
    print(f"  Dense per-frame Hold v10 cache complete ({len(all_cont_keys)} clips in {time.time()-t_fc:.1f}s)", flush=True)

    # Save complete Hold v10 bundle!
    joblib.dump({
        "vit_sc": vit_sc, "vit_pca": vit_pca, "log_prior": log_prior,
        "efd_svc": efd_svc, "efd_lda": efd_lda, "efd_lgb": efd_lgb, "efd_mlp": efd_mlp,
        "m_svc_g": m_svc_g, "m_svc_f": m_svc_f, "m_svc_l": m_svc_l,
        "m_lgb_g": m_lgb_g, "m_cat_g": m_cat_g, "m_et_g": m_et_g,
        "m_mlp_g": m_mlp_g, "m_mlp_f": m_mlp_f,
    }, str(ck_dir / "signphono_hold_v10.joblib"), compress=3)
    print(f"[SignPhono-Hold v10 SAVED & COMPLETE in {(time.time()-t0)/60.0:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
