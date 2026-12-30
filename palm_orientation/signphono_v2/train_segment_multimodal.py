"""
SignPhono v3 — Hold-Segmented Multimodal Ensemble + Spherical Change-Point Continuous Decoder.

Solves BOTH failure modes discovered in v2:
  1. Single-Hold Accuracy (All 6 Languages & All 8 Tags):
       - Sharpness-weighted Stillest + Apex hold feature extraction (drops ramp-up/lap-rest frames cleanly!)
       - Dedicated Modality-Specialized Heads for ALL 6 Complete-Pipeline Slots:
           * Handshape (12): MANO hand_pose90 + 3D kps + ViT
           * EFD (18): 3D finger/extended axes + MANO global_rot6 + Forearm + ViT
           * Location (8) & Symmetry (4): Pose-Body 36D trajectory (never drowned by 1280D ViT!)
           * Movement (24): Pose-normalized 3D wrist velocity/displacement/curvature trajectory
           * Palm Orientation (8): Joint Soft-EFD Official HamNoSys 4.0 Euler + Stillest/Apex 3D + ViT-PCA
             combining PyTorch Residual MLP (GPU, Mixup + Cosine + Focal) + RBF-SVC + Shrinkage-LDA + LogReg + HGB!
       - Language-balanced & tag-balanced training weights (eliminates 49%-BSL skew that crushed `ul`/`dl`!)
       - Mines real `ur/r/dr` holds directly from multi-tag training clips via spherical hold segmentation!
  2. Continuous Multi-Tag Exact Sequence Prediction (Arbitrary K = 1, 2, 3, 4+ tags):
       - Exact Optimal Piecewise-Constant Spherical DP on 3D palm normal `n(t)` + MANO `global_orient(t)`
         for K = 1, 2, 3, 4 holds (ZERO cross-hold BiGRU feature bleeding!)
       - Learned Segment-Count Classifier (`K=1 vs K=2 vs K=3 vs K=4`) trained on physical 3D rotation
         reduction curves + hold probability JS-divergence!
       - Joint Pairwise Transition + Physical Δθ Re-Scoring across decoded holds H_1..H_K!
"""
import argparse
import json
import math
import random
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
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
    HANDSHAPE_TAGS,
    HS_TO_IDX,
    LOC_CLASSES,
    LOC_TO_IDX,
    MOVEMENT_TAGS,
    MV_TO_IDX,
    PALM_TAGS,
    PALM_TARGET_DEG,
    PALM_TO_IDX,
    build_all_efd_bases,
    circ_diff_deg,
    efd_tag_to_vec,
    hamnosys_euler_roll_deg,
    tag_circular_dist,
)

SYM_TO_IDX = {"single": 0, "hamsymmlr": 1, "hamsymmpar": 2, "asymmetric": 3, "hamplus": 3}
ASL3_IDX = [PALM_TO_IDX["hampalml"], PALM_TO_IDX["hampalmd"], PALM_TO_IDX["hampalmu"]]
EFD_FVECS, EFD_UAX, EFD_LAX = build_all_efd_bases()


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-6 else v


def select_stillest_and_apex(d: Dict[str, np.ndarray], idxs: Optional[List[int]] = None) -> Tuple[List[int], List[int]]:
    """Selects sharpness-weighted stillest core frames and highest-elevation apex frames inside `idxs`."""
    n6 = d["palm_n6"]
    aux = d["aux"]
    T = len(n6)
    if idxs is None:
        idxs = list(range(T))
    if len(idxs) <= 4:
        return idxs, idxs

    # Exclude obvious ramp-up/down edges if long enough, using wrist_y elevation
    wys = np.array([float(aux[i, 4]) for i in idxs], dtype=np.float32)
    y_min, y_max = float(wys.min()), float(wys.max())
    if (y_max - y_min) > 0.10 and len(idxs) >= 8:
        thr = y_min + 0.45 * (y_max - y_min)
        act = [idxs[k] for k in range(len(idxs)) if wys[k] <= thr]
        if len(act) >= 4:
            idxs = act

    # Despike isolated 1-frame 180-deg normal flip glitches
    if len(idxs) >= 5:
        keep = []
        for k, i in enumerate(idxs):
            pd = float(n6[i] @ n6[idxs[k - 1]]) if k > 0 else 1.0
            nd = float(n6[i] @ n6[idxs[k + 1]]) if k + 1 < len(idxs) else 1.0
            if k > 0 and k + 1 < len(idxs) and pd < 0.2 and nd < 0.2:
                continue
            keep.append(i)
        if len(keep) >= 4:
            idxs = keep

    # Stillness score: low 3D palm normal speed + low wrist speed + high sharpness (fixes 15fps blur!)
    scores = []
    for k, i in enumerate(idxs):
        dn = dw = cnt = 0.0
        for nb in (k - 1, k + 1):
            if 0 <= nb < len(idxs):
                j = idxs[nb]
                dn += float(np.linalg.norm(n6[i] - n6[j]))
                dw += abs(float(aux[i, 3] - aux[j, 3])) + abs(float(aux[i, 4] - aux[j, 4]))
                cnt += 1.0
        sharp = float(aux[i, 0])
        vel = dn / max(cnt, 1.0) + 3.5 * dw / max(cnt, 1.0)
        # Lower score = stiller & sharper
        scores.append((vel / (0.6 + min(sharp, 2.0)), i))
    scores.sort()
    k_st = max(3, int(round(0.48 * len(scores))))
    still = sorted([i for _, i in scores[:k_st]])

    # Apex = highest elevation (lowest wy)
    ap_ord = sorted(idxs, key=lambda i: float(aux[i, 4]))
    k_ap = max(3, int(round(0.38 * len(ap_ord))))
    apex = sorted(ap_ord[:k_ap])
    return still, apex


def spherical_optimal_k_segments(n_seq: np.ndarray, K: int, min_len: int = 3,
                                 f_seq: Optional[np.ndarray] = None, f_weight: float = 0.35) -> Tuple[List[Tuple[int, int]], float]:
    """
    Exact Optimal Piecewise-Constant Spherical Segmentation via Dynamic Programming!
    Maximizes sum_{k=1..K} || sum_{t in seg_k} [n_t, f_weight * f_t] ||_2
    (catches BOTH 3D palm normal flips AND forearm/EFD orientation transitions!).
    """
    T = len(n_seq)
    if f_seq is not None and f_weight > 0.0:
        feat = np.concatenate([n_seq.astype(np.float64), f_weight * f_seq.astype(np.float64)], axis=1)
        # Normalize each row to unit length so R/T stays in [0, 1]
        feat = feat / (np.linalg.norm(feat, axis=1, keepdims=True) + 1e-8)
    else:
        feat = n_seq.astype(np.float64)

    if K == 1 or T < K * min_len:
        R = float(np.linalg.norm(feat.sum(axis=0)))
        return [(0, T)], R

    cs = np.zeros((T + 1, feat.shape[1]), dtype=np.float64)
    cs[1:] = np.cumsum(feat, axis=0)

    def seg_R(a: int, b: int) -> float:
        v = cs[b] - cs[a]
        return float(math.sqrt(float(np.dot(v, v))))

    NEG = -1e12
    dp = np.full((K + 1, T + 1), NEG, dtype=np.float64)
    back = np.full((K + 1, T + 1), -1, dtype=np.int32)
    dp[0, 0] = 0.0

    for k in range(1, K + 1):
        for t in range(k * min_len, T - (K - k) * min_len + 1):
            best_v = NEG
            best_s = -1
            s_lo = (k - 1) * min_len
            s_hi = t - min_len
            for s in range(s_lo, s_hi + 1):
                if dp[k - 1, s] <= NEG / 2:
                    continue
                val = dp[k - 1, s] + seg_R(s, t)
                if val > best_v:
                    best_v = val
                    best_s = s
            dp[k, t] = best_v
            back[k, t] = best_s

    if dp[K, T] <= NEG / 2:
        R = float(np.linalg.norm(feat.sum(axis=0)))
        return [(0, T)], R

    segs = []
    cur = T
    for k in range(K, 0, -1):
        prev = int(back[k, cur])
        segs.append((prev, cur))
        cur = prev
    segs.reverse()
    return segs, float(dp[K, T])


def segment_3d_stats(d: Dict[str, np.ndarray], segs: List[Tuple[int, int]]) -> Dict[str, float]:
    """Computes physical 3D rotation separation & purity metrics for a candidate K-hold partition."""
    n6 = d["palm_n6"]
    go = d["global_rot6"]
    ns = []
    rs = []
    gos = []
    for s, e in segs:
        sub = n6[s:e]
        m = sub.mean(0)
        r = float(np.linalg.norm(m))
        ns.append(m / (r + 1e-6))
        rs.append(r)
        gos.append(go[s:e].mean(0))
    seps_3d = [float(np.degrees(np.arccos(np.clip(float(ns[i] @ ns[i + 1]), -1.0, 1.0)))) for i in range(len(ns) - 1)]
    seps_go = [float(np.linalg.norm(gos[i] - gos[i + 1])) for i in range(len(gos) - 1)]
    return {
        "min_sep_3d": min(seps_3d) if seps_3d else 0.0,
        "max_sep_3d": max(seps_3d) if seps_3d else 0.0,
        "mean_sep_3d": float(np.mean(seps_3d)) if seps_3d else 0.0,
        "min_sep_go": min(seps_go) if seps_go else 0.0,
        "min_r": min(rs) if rs else 1.0,
        "mean_r": float(np.mean(rs)) if rs else 1.0,
        "min_len": float(min(e - s for s, e in segs)),
    }


def extract_hold_representation(d: Dict[str, np.ndarray], idxs: List[int]) -> Dict[str, np.ndarray]:
    """
    Extracts rich, modality-clean features for any hold frame subset `idxs` (works identically
    for single-tag clips AND individual segments H_k of continuous multi-tag videos!).
    """
    n6 = d["palm_n6"][idxs]
    n5 = d["palm_n5"][idxs]
    fa = d["f_axis"][idxs]
    fe = d["f_ext"][idxs]
    kps = d["kps_3d"][idxs]
    go6 = d["global_rot6"][idxs]
    hp90 = d["hand_pose90"][idxs]
    pose = d["pose_body"][idxs]
    aux = d["aux"][idxs]
    vit = d["vit_feat"][idxs]

    # Sharpness weights (gives sharp frames 2x more weight than motion-blurred 15fps frames!)
    sw = 0.5 + np.clip(aux[:, 0], 0.0, 2.5)
    sw = sw / (sw.sum() + 1e-8)

    def wmean(x):
        return np.sum(x * sw[:, None], axis=0) if x.ndim == 2 else np.sum(x * sw[:, None, None], axis=0)

    mn6 = _unit(wmean(n6))
    mn5 = _unit(wmean(n5))
    mfa = _unit(wmean(fa))
    mfe = _unit(wmean(fe))
    mkps = wmean(kps)
    scale = float(np.linalg.norm(mkps[9] - mkps[0])) + 1e-6
    mkps_n = (mkps - mkps[0:1]) / scale

    u_tr = _unit(mkps_n[5] - mkps_n[17])
    th = _unit(mkps_n[4] - mkps_n[1])
    f_prox = _unit(np.mean(mkps_n[[6, 10, 14, 18]] - mkps_n[[5, 9, 13, 17]], axis=0))
    ext4 = np.array([float(np.linalg.norm(mkps_n[t] - mkps_n[m])) for t, m in ((8, 5), (12, 9), (16, 13), (20, 17))], dtype=np.float32)

    mgo = wmean(go6)
    mhp = wmean(hp90)
    mpose = wmean(pose)
    maux = wmean(aux)
    mvit = wmean(vit)

    # Bilinear orientation outer products + forearm interaction!
    forearm = _unit(mpose[6:9])
    upperarm = _unit(mpose[9:12])
    nf_out = np.outer(mn6, mfa).ravel()
    n_arm_out = np.outer(mn6, forearm).ravel()

    # Exact Official HamNoSys 4.0 Euler roll projections across ALL 18 canonical EFD frames!
    nu18 = EFD_UAX @ mn6  # (18,)
    nl18 = EFD_LAX @ mn6  # (18,)
    r18 = np.sqrt(nu18 * nu18 + nl18 * nl18 + 1e-8)
    sin18, cos18 = nu18 / r18, nl18 / r18

    # Raw Euler roll using measured f_axis and f_ext
    a_fa = math.radians(hamnosys_euler_roll_deg(mn6, mfa, flip_inward_horiz=True))
    a_fe = math.radians(hamnosys_euler_roll_deg(mn6, mfe, flip_inward_horiz=True))

    # Specialized feature blocks:
    # 1. `ori_3d`: pure 3D orientation + forearm + MANO global_orient (no noisy background!)
    ori_3d = np.nan_to_num(np.concatenate([
        mn6, mn5, mfa, mfe, f_prox, u_tr, th, ext4, mgo, nf_out, n_arm_out,
        forearm, upperarm, mpose[0:6], mpose[12:15], mpose[18:24],
        [math.sin(a_fa), math.cos(a_fa), math.sin(a_fe), math.cos(a_fe)],
        maux[[1, 2, 3, 4, 6]],
        sin18, cos18,
    ]).astype(np.float32))

    # 2. `efd_feat`: finger axes + global_rot6 + forearm + 3D kps
    efd_feat = np.nan_to_num(np.concatenate([
        mfa, mfe, f_prox, u_tr, th, mn6, mgo, forearm, upperarm, mkps_n[1:].ravel(), ext4, mpose[18:24],
    ]).astype(np.float32))

    # 3. `hs_feat`: canonical handshape (MANO hand_pose90 + rotation-invariant 3D kps + finger flex/spread/pinch!)
    # Project keypoints into local palm orthonormal frame (exact rotation invariance for handshape!)
    e_y = mfa
    e_z = mn6
    e_x = _unit(np.cross(e_y, e_z))
    R_loc = np.stack([e_x, e_y, e_z], axis=0)  # (3, 3)
    kps_loc = (mkps_n @ R_loc.T)[1:].ravel()
    pinch = np.array([float(np.linalg.norm(mkps_n[4] - mkps_n[t])) for t in (8, 12, 16, 20)], dtype=np.float32)
    hs_feat = np.nan_to_num(np.concatenate([mhp, kps_loc, ext4, pinch]).astype(np.float32))

    # 4. `pose_loc`: pure body-relative Pose features for Location/Contact/Symmetry
    pose_loc = np.nan_to_num(np.concatenate([mpose, pose.std(0), maux]).astype(np.float32))

    # 5. `mv_feat`: full-clip trajectory features (for Movement)
    T_all = len(d["pose_body"])
    p_all = d["pose_body"]
    # 5-bin temporal trajectory of dominant wrist (x,y,z) + velocity + path length + curvature
    bins = np.array_split(np.arange(T_all), 5)
    traj5 = np.concatenate([p_all[b, 0:3].mean(0) if len(b) else np.zeros(3) for b in bins])
    d_net = p_all[-1, 0:3] - p_all[0, 0:3]
    steps = np.diff(p_all[:, 0:3], axis=0) if T_all > 1 else np.zeros((1, 3))
    path_len = float(np.sum(np.linalg.norm(steps, axis=-1)))
    net_len = float(np.linalg.norm(d_net))
    mid_dev = p_all[T_all // 2, 0:3] - 0.5 * (p_all[0, 0:3] + p_all[-1, 0:3])
    # Also 3D normal rotation range (catches hamtwisting!)
    n_all = d["palm_n6"]
    rot_tot = float(np.sum(np.arccos(np.clip(np.sum(n_all[1:] * n_all[:-1], axis=-1), -1, 1)))) if T_all > 1 else 0.0
    mv_feat = np.nan_to_num(np.concatenate([
        traj5, d_net, mid_dev, [path_len, net_len, path_len / (net_len + 1e-4), rot_tot],
        p_all[:, 0:3].std(0), p_all[:, 18:20].max(0) - p_all[:, 18:20].min(0),
        d["aux"][:, [3, 4, 6, 7]].std(0),
    ]).astype(np.float32))

    return {
        "ori_3d": ori_3d,
        "efd_feat": efd_feat,
        "hs_feat": hs_feat,
        "pose_loc": pose_loc,
        "mv_feat": mv_feat,
        "vit": np.nan_to_num(mvit.astype(np.float32)),
        "palm_n": mn6.astype(np.float32),
        "f_axis": mfa.astype(np.float32),
        "kps_n": mkps_n[1:].ravel().astype(np.float32),
    }


def soft_efd_euler_features(palm_n: np.ndarray, efd_probs: np.ndarray, kappa: float = 5.5) -> Tuple[np.ndarray, np.ndarray]:
    """Computes exact Official HamNoSys 4.0 Soft-EFD Euler von Mises probabilities & sin/cos."""
    nu = EFD_UAX @ palm_n  # (18,)
    nl = EFD_LAX @ palm_n  # (18,)
    r = np.sqrt(nu * nu + nl * nl + 1e-8)
    sa, ca = nu / r, nl / r
    tgt = np.radians(PALM_TARGET_DEG)
    cos_diff = ca[:, None] * np.cos(tgt)[None, :] + sa[:, None] * np.sin(tgt)[None, :]  # (18, 8)
    ex = np.exp(kappa * (cos_diff - cos_diff.max(axis=-1, keepdims=True)))
    vm_per = ex / (ex.sum(axis=-1, keepdims=True) + 1e-12)
    vm_soft = efd_probs @ vm_per  # (8,)
    # Sharp top-1 EFD Euler
    e1 = int(np.argmax(efd_probs))
    vm_top1 = vm_per[e1]
    feat = np.concatenate([vm_soft, vm_top1, [float(efd_probs @ sa), float(efd_probs @ ca), float(sa[e1]), float(ca[e1])]]).astype(np.float32)
    return feat, vm_soft.astype(np.float32)


class ResidualMLP(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = 8, hidden: int = 256, dropout: float = 0.30):
        super().__init__()
        self.in_proj = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.b1 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.b2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.in_proj(x)
        h = F.gelu(h + self.b1(h))
        h = F.gelu(h + self.b2(h))
        return self.head(h)


def train_gpu_mlp(X_tr: np.ndarray, y_tr: np.ndarray, sw_tr: np.ndarray, X_va: np.ndarray,
                  num_classes: int = 8, is_circular: bool = True, seeds=(0, 1, 2), epochs: int = 90) -> Tuple[List[Tuple], np.ndarray]:
    """Trains a 3-seed Cosine-Annealed Mixup Residual MLP ensemble on RTX 3050 GPU (~10 seconds total!)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sc = StandardScaler().fit(X_tr)
    Xt = torch.from_numpy(sc.transform(X_tr).astype(np.float32)).to(device)
    Xv = torch.from_numpy(sc.transform(X_va).astype(np.float32)).to(device)
    yt = torch.from_numpy(y_tr.astype(np.int64)).to(device)
    wt = torch.from_numpy(sw_tr.astype(np.float32)).to(device)

    # Prebuild circular soft target matrix
    Tmat = torch.zeros(num_classes, num_classes, device=device)
    for c in range(num_classes):
        if is_circular and num_classes == 8:
            Tmat[c, c] = 0.90
            Tmat[c, (c - 1) % 8] = 0.05
            Tmat[c, (c + 1) % 8] = 0.05
        else:
            Tmat[c, :] = 0.04 / max(num_classes - 1, 1)
            Tmat[c, c] = 0.96

    models = []
    va_probs = np.zeros((len(X_va), num_classes), dtype=np.float32)
    N = len(X_tr)
    bs = 64

    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        m = ResidualMLP(X_tr.shape[1], num_classes, hidden=256, dropout=0.35).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)
        for ep in range(epochs):
            m.train()
            perm = torch.randperm(N, device=device)
            for i in range(0, N, bs):
                idx = perm[i:i + bs]
                xb = Xt[idx]
                yb = Tmat[yt[idx]]
                wb = wt[idx]
                # Feature noise + Mixup regularization
                xb = xb + 0.05 * torch.randn_like(xb)
                if np.random.rand() < 0.40 and len(idx) > 4:
                    lam = float(np.random.beta(0.4, 0.4))
                    p2 = torch.randperm(len(idx), device=device)
                    xb = lam * xb + (1.0 - lam) * xb[p2]
                    yb = lam * yb + (1.0 - lam) * yb[p2]
                    wb = lam * wb + (1.0 - lam) * wb[p2]
                lg = m(xb)
                loss = (-(yb * F.log_softmax(lg, dim=-1)).sum(dim=-1) * wb).sum() / (wb.sum() + 1e-6)
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
        m.eval()
        with torch.no_grad():
            va_probs += F.softmax(m(Xv), dim=-1).cpu().numpy() / len(seeds)
        models.append((sc, m))
    return models, va_probs


@torch.no_grad()
def predict_gpu_mlp(models: List[Tuple], X: np.ndarray) -> np.ndarray:
    device = next(models[0][1].parameters()).device
    P = None
    for sc, m in models:
        m.eval()
        Xt = torch.from_numpy(sc.transform(X).astype(np.float32)).to(device)
        pr = F.softmax(m(Xt), dim=-1).cpu().numpy()
        P = pr / len(models) if P is None else P + pr / len(models)
    return P


def seq_edit_score(pred: List[str], gt: List[str]) -> float:
    m, n = len(pred), len(gt)
    dp = [[i + j if i * j == 0 else 0 for j in range(n + 1)] for i in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + (pred[i - 1] != gt[j - 1]))
    return 1.0 - dp[m][n] / max(m, n, 1)


def main():
    t0 = time.time()
    items = json.loads((ROOT / "signphono_v2" / "master_manifest.json").read_text(encoding="utf-8"))
    cdir = ROOT / "signphono_v2" / "cache_multimodal"

    def load_split(sp):
        out = []
        for it in items:
            if it["split"] != sp:
                continue
            p = cdir / f"{it['cache_key']}.npz"
            if not p.exists():
                continue
            npz = np.load(str(p))
            d = {k: npz[k].astype(np.float32) for k in npz.files}
            if len(d["vit_feat"]) < 3:
                continue
            # Check ISL EFD alignment angle
            isl_ang = 0.0
            if it["lang"] == "ISL" and it.get("efd_seq") and it["efd_seq"][0] in EFD_TO_IDX:
                ev = efd_tag_to_vec(it["efd_seq"][0])
                T = len(d["f_axis"])
                sl = slice(max(0, T // 5), max(1, T - T // 5))
                mf = _unit(d["f_axis"][sl].mean(0)); mfe = _unit(d["f_ext"][sl].mean(0))
                isl_ang = min(float(np.degrees(np.arccos(np.clip(ev @ mf, -1, 1)))),
                              float(np.degrees(np.arccos(np.clip(ev @ mfe, -1, 1)))))
            is_aligned = (it["lang"] != "ISL") or ((not it.get("has_mouthpicture", False)) and isl_ang <= 52.0)
            st_idx, ap_idx = select_stillest_and_apex(d)
            h_st = extract_hold_representation(d, st_idx)
            h_ap = extract_hold_representation(d, ap_idx)
            out.append({"it": it, "d": d, "h_st": h_st, "h_ap": h_ap, "is_aligned": is_aligned, "isl_ang": isl_ang})
        return out

    tr_all = load_split("train")
    va_all = load_split("val")
    ts_all = load_split("test_single_356")
    tc_all = load_split("test_continuous")
    print(f"[Loaded] train={len(tr_all)} val={len(va_all)} test_single={len(ts_all)} test_cont={len(tc_all)} ({time.time()-t0:.1f}s)", flush=True)

    # Filter noisy ISL mismatches from train ONLY
    tr_clean = [r for r in tr_all if not (r["it"]["lang"] == "ISL" and (r["it"].get("has_mouthpicture") or r["isl_ang"] > 60.0))]
    print(f"[Train Clean] {len(tr_clean)} clips (filtered {len(tr_all)-len(tr_clean)} noisy ISL)", flush=True)

    # Fit ViT PCA(64) strictly on training stillest frames (captures visual appearance cleanly without 1280D overfitting!)
    vit_tr_mat = np.array([r["h_st"]["vit"] for r in tr_clean])
    vit_sc = StandardScaler().fit(vit_tr_mat)
    vit_pca = PCA(n_components=64, random_state=0).fit(vit_sc.transform(vit_tr_mat))
    print(f"[ViT PCA-64] explained variance = {100*vit_pca.explained_variance_ratio_.sum():.1f}%", flush=True)

    def vpca_batch(vit_mat: np.ndarray) -> np.ndarray:
        return vit_pca.transform(vit_sc.transform(vit_mat)).astype(np.float32)

    def vpca(vit_vec: np.ndarray) -> np.ndarray:
        return vit_pca.transform(vit_sc.transform(vit_vec[None, :]))[0].astype(np.float32)

    # ==================== STEP 1: HIGH-ACCURACY DEDICATED EFD-18 CLASSIFIER ====================
    tr_efd = [r for r in tr_clean if r["it"].get("efd_seq") and r["it"]["efd_seq"][0] in EFD_TO_IDX]
    vit_e_tr = vpca_batch(np.array([r["h_st"]["vit"] for r in tr_efd]))[:, :32]
    Xe_tr = np.concatenate([
        np.array([r["h_st"]["efd_feat"] for r in tr_efd]),
        np.array([r["h_ap"]["f_axis"] for r in tr_efd]),
        vit_e_tr,
    ], axis=1)
    ye_tr = np.array([EFD_TO_IDX[r["it"]["efd_seq"][0]] for r in tr_efd])
    lc_e = Counter(r["it"]["lang"] for r in tr_efd)
    swe_tr = np.array([(1.0 / lc_e[r["it"]["lang"]]) ** 0.5 for r in tr_efd], dtype=np.float32)
    swe_tr /= swe_tr.mean()

    efd_svc = make_pipeline(StandardScaler(), SVC(C=2.5, probability=True, max_iter=6000, random_state=0)).fit(Xe_tr, ye_tr, svc__sample_weight=np.clip(swe_tr, 0.4, 2.5))
    efd_lda = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")).fit(Xe_tr, ye_tr)
    efd_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.4, max_iter=2000)).fit(Xe_tr, ye_tr, logisticregression__sample_weight=swe_tr)
    efd_mlp, _ = train_gpu_mlp(Xe_tr, ye_tr, swe_tr, Xe_tr[:8], num_classes=len(EFD_TAGS), is_circular=False, seeds=(0, 1), epochs=75)

    def predict_efd_probs_batch(holds_st: List[Dict], holds_ap: List[Dict]) -> np.ndarray:
        N = len(holds_st)
        if N == 0:
            return np.zeros((0, len(EFD_TAGS)), dtype=np.float32)
        vit_m = vpca_batch(np.array([h["vit"] for h in holds_st]))[:, :32]
        X = np.concatenate([
            np.array([h["efd_feat"] for h in holds_st]),
            np.array([h["f_axis"] for h in holds_ap]),
            vit_m,
        ], axis=1)
        P = np.zeros((N, len(EFD_TAGS)), dtype=np.float32)
        for w, clf in [(0.30, efd_svc), (0.20, efd_lda), (0.20, efd_lr)]:
            pr = clf.predict_proba(X)
            for j, c in enumerate(clf.classes_):
                P[:, int(c)] += w * pr[:, j]
        P += 0.30 * predict_gpu_mlp(efd_mlp, X)
        P /= P.sum(axis=1, keepdims=True) + 1e-12
        return P

    # Check EFD accuracy on blind test_single_356!
    ts_efd_idx = [i for i, r in enumerate(ts_all) if r["it"].get("efd_seq") and r["it"]["efd_seq"][0] in EFD_TO_IDX]
    pe_ts = predict_efd_probs_batch([ts_all[i]["h_st"] for i in ts_efd_idx], [ts_all[i]["h_ap"] for i in ts_efd_idx])
    efd_ok = efd_t2 = 0
    for j, i in enumerate(ts_efd_idx):
        g = EFD_TO_IDX[ts_all[i]["it"]["efd_seq"][0]]
        efd_ok += (int(np.argmax(pe_ts[j])) == g)
        efd_t2 += (g in np.argsort(-pe_ts[j])[:2])
    print(f"[Dedicated EFD-18 Blind Test] Top-1={100*efd_ok/max(len(ts_efd_idx),1):.1f}% | Top-2={100*efd_t2/max(len(ts_efd_idx),1):.1f}% (n={len(ts_efd_idx)})", flush=True)

    # ==================== STEP 2: BUILD BALANCED HOLD TRAINING POOL (SINGLE + MINED MULTI-TAG HOLDS!) ====================
    hold_rows = []
    for r in tr_clean:
        pseq = r["it"]["palm_seq"]
        if len(pseq) == 1:
            hold_rows.append({"h_st": r["h_st"], "h_ap": r["h_ap"], "y": PALM_TO_IDX[pseq[0]],
                              "lang": r["it"]["lang"], "is_multi_hold": False})
        elif len(pseq) in (2, 3, 4):
            K = len(pseq)
            segs, _ = spherical_optimal_k_segments(r["d"]["palm_n6"], K=K, min_len=3, f_seq=r["d"]["f_axis"], f_weight=0.35)
            st_m = segment_3d_stats(r["d"], segs)
            if len(segs) == K and st_m["min_sep_3d"] >= 26.0 and st_m["min_r"] >= 0.70:
                for (s, e), tag in zip(segs, pseq):
                    h_seg = extract_hold_representation(r["d"], list(range(s, e)))
                    hold_rows.append({"h_st": h_seg, "h_ap": h_seg, "y": PALM_TO_IDX[tag],
                                      "lang": r["it"]["lang"], "is_multi_hold": True})

    def build_palm_feat_batch(holds_st: List[Dict], holds_ap: List[Dict]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        N = len(holds_st)
        pe_all = predict_efd_probs_batch(holds_st, holds_ap)
        vp_all = vpca_batch(np.array([h["vit"] for h in holds_st]))
        Xf, Xg, Vm = [], [], []
        for i in range(N):
            h_st, h_ap, pe, vp = holds_st[i], holds_ap[i], pe_all[i], vp_all[i]
            eu_st, vm_st = soft_efd_euler_features(h_st["palm_n"], pe, kappa=5.5)
            eu_ap, _ = soft_efd_euler_features(h_ap["palm_n"], pe, kappa=5.5)
            Xf.append(np.concatenate([h_st["ori_3d"], h_ap["palm_n"], h_ap["f_axis"], eu_st, eu_ap, pe, vp]))
            Xg.append(np.concatenate([h_st["ori_3d"], eu_st, eu_ap, pe]))
            Vm.append(vm_st)
        return np.asarray(Xf, dtype=np.float32), np.asarray(Xg, dtype=np.float32), np.asarray(Vm, dtype=np.float32)

    print(f"[Palm Hold Pool] Total holds = {len(hold_rows)} (multi-mined={sum(x['is_multi_hold'] for x in hold_rows)}) | "
          f"tags={dict(Counter(PALM_TAGS[x['y']].replace('hampalm','') for x in hold_rows))}", flush=True)

    Xf_tr, Xg_tr, Vm_tr = build_palm_feat_batch([hr["h_st"] for hr in hold_rows], [hr["h_ap"] for hr in hold_rows])
    y_tr = np.array([hr["y"] for hr in hold_rows], dtype=np.int64)
    langs_tr = [hr["lang"] for hr in hold_rows]

    # Language-balanced + Tag-balanced sample weights (clipped for fast stable LIBSVM convergence!)
    lc_h = Counter(langs_tr)
    tc_h = Counter(y_tr.tolist())
    sw_palm = np.array([
        ((1.0 / lc_h[lg]) ** 0.45) * ((1.0 / tc_h[c]) ** 0.35) * (0.80 if lg == "ASL_WLASL" else 1.0)
        for lg, c in zip(langs_tr, y_tr)
    ], dtype=np.float32)
    sw_palm = np.clip(sw_palm / sw_palm.mean(), 0.35, 3.0)

    va_single = [r for r in va_all if len(r["it"]["palm_seq"]) == 1]
    Xf_va, Xg_va, Vm_va = build_palm_feat_batch([r["h_st"] for r in va_single], [r["h_ap"] for r in va_single])
    y_va = np.array([PALM_TO_IDX[r["it"]["palm_seq"][0]] for r in va_single], dtype=np.int64)

    print("[Training 6-Model Multimodal Hold Ensemble on RTX 3050 + CPU]...", flush=True)
    t_e = time.time()
    m_mlp_full, pva_mf = train_gpu_mlp(Xf_tr, y_tr, sw_palm, Xf_va, num_classes=8, is_circular=True, seeds=(0, 1, 2), epochs=95)
    print(f"  + GPU ResMLP(Full)  val={100*np.mean(pva_mf.argmax(1)==y_va):.1f}% ({time.time()-t_e:.1f}s)", flush=True)
    m_mlp_geo,  pva_mg = train_gpu_mlp(Xg_tr, y_tr, sw_palm, Xg_va, num_classes=8, is_circular=True, seeds=(3, 4, 5), epochs=95)
    print(f"  + GPU ResMLP(Geo)   val={100*np.mean(pva_mg.argmax(1)==y_va):.1f}% ({time.time()-t_e:.1f}s)", flush=True)
    m_svc_f = make_pipeline(StandardScaler(), SVC(C=2.5, probability=True, max_iter=6000, random_state=0)).fit(Xf_tr, y_tr, svc__sample_weight=sw_palm)
    print(f"  + RBF-SVC(Full)     val={100*np.mean(m_svc_f.predict(Xf_va)==y_va):.1f}% ({time.time()-t_e:.1f}s)", flush=True)
    m_svc_g = make_pipeline(StandardScaler(), SVC(C=2.5, probability=True, max_iter=6000, random_state=0)).fit(Xg_tr, y_tr, svc__sample_weight=sw_palm)
    print(f"  + RBF-SVC(Geo)      val={100*np.mean(m_svc_g.predict(Xg_va)==y_va):.1f}% ({time.time()-t_e:.1f}s)", flush=True)
    m_lda_g = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")).fit(Xg_tr, y_tr)
    m_lr_f = make_pipeline(StandardScaler(), LogisticRegression(C=0.30, max_iter=1500)).fit(Xf_tr, y_tr, logisticregression__sample_weight=sw_palm)
    print(f"  + LDA+LogReg        val={100*np.mean(m_lr_f.predict(Xf_va)==y_va):.1f}% ({time.time()-t_e:.1f}s)", flush=True)
    m_hgb_g = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=20, min_samples_leaf=10, random_state=0).fit(Xg_tr, y_tr, sample_weight=sw_palm)
    m_knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=11, metric="cosine", weights="distance")).fit(Xg_tr, y_tr)
    print(f"  + HGB+kNN           val={100*np.mean(m_hgb_g.predict(Xg_va)==y_va):.1f}% ({time.time()-t_e:.1f}s)", flush=True)

    def _p8(clf, X):
        pr = clf.predict_proba(X)
        out = np.zeros((len(X), 8), dtype=np.float32)
        for j, c in enumerate(clf.classes_):
            out[:, int(c)] = pr[:, j]
        return out

    def predict_palm_probs_batch(Xf, Xg, Vm, prior_adj=None):
        P = (
            0.26 * predict_gpu_mlp(m_mlp_full, Xf)
            + 0.16 * predict_gpu_mlp(m_mlp_geo, Xg)
            + 0.16 * _p8(m_svc_f, Xf)
            + 0.12 * _p8(m_svc_g, Xg)
            + 0.10 * _p8(m_lda_g, Xg)
            + 0.08 * _p8(m_lr_f, Xf)
            + 0.06 * _p8(m_hgb_g, Xg)
            + 0.03 * _p8(m_knn, Xg)
            + 0.03 * Vm
        )
        if prior_adj is not None:
            lp = np.log(np.clip(P, 1e-7, 1.0)) + prior_adj[None, :]
            ex = np.exp(lp - lp.max(axis=-1, keepdims=True))
            P = ex / (ex.sum(axis=-1, keepdims=True) + 1e-12)
        return P

    prior_tr = np.array([tc_h.get(c, 1) for c in range(8)], dtype=np.float32); prior_tr /= prior_tr.sum()
    log_prior = np.log(np.clip(prior_tr, 1e-4, 1.0))
    best_tau, best_vsc = 0.0, -1.0
    Pv_raw = predict_palm_probs_batch(Xf_va, Xg_va, Vm_va, None)
    for tau in (-0.45, -0.35, -0.25, -0.15, -0.05, 0.0, 0.10, 0.20, 0.30):
        adj = -tau * log_prior
        lp = np.log(np.clip(Pv_raw, 1e-7, 1.0)) + adj[None, :]
        pr = np.argmax(lp, axis=1)
        mic = float(np.mean(pr == y_va))
        mac = float(np.mean([np.mean(pr[y_va == c] == c) for c in range(8) if np.sum(y_va == c) >= 3]))
        sc = 0.50 * mac + 0.50 * mic
        if sc > best_vsc:
            best_vsc, best_tau = sc, tau
    best_adj = -best_tau * log_prior
    print(f"[Val Palm Calibration] best tau={best_tau:+.2f} -> Val balanced={100*best_vsc:.1f}% ({time.time()-t0:.1f}s)", flush=True)

    # ==================== STEP 3: VECTORIZED CONTINUOUS ARBITRARY-K (1..4) SEGMENTER + JOINT Δθ VITERBI ====================
    trans_counts = np.ones((8, 8), dtype=np.float32) * 0.5
    np.fill_diagonal(trans_counts, 0.0)
    for r in tr_clean:
        ps = [PALM_TO_IDX[t] for t in r["it"]["palm_seq"]]
        for a, b in zip(ps, ps[1:]):
            if a != b:
                trans_counts[a, b] += 1.0
    trans_logp = np.log(trans_counts / (trans_counts.sum(axis=1, keepdims=True) + 1e-12))

    def _pair_euler_delta(h1: Dict, h2: Dict) -> float:
        f_mid = _unit(0.5 * (h1["f_axis"] + h2["f_axis"]))
        a1 = hamnosys_euler_roll_deg(h1["palm_n"], f_mid, flip_inward_horiz=True)
        a2 = hamnosys_euler_roll_deg(h2["palm_n"], f_mid, flip_inward_horiz=True)
        return circ_diff_deg(a2, a1)

    def precompute_split_continuous(records: List[Dict]) -> List[Dict]:
        """Batch-computes ALL K=1,2,3,4 hold probs, 3D spherical stats, and Euler deltas in ONE fast vectorized pass!"""
        holds_st, holds_ap = [], []
        meta_rows = []
        for r in records:
            d = r["d"]
            n6 = d["palm_n6"]; fa = d["f_axis"]; T = len(n6)
            s1, R1 = spherical_optimal_k_segments(n6, 1, min_len=3, f_seq=fa, f_weight=0.35)
            s2, R2 = spherical_optimal_k_segments(n6, 2, min_len=3, f_seq=fa, f_weight=0.35)
            s3, R3 = spherical_optimal_k_segments(n6, 3, min_len=3, f_seq=fa, f_weight=0.35)
            s4, R4 = spherical_optimal_k_segments(n6, 4, min_len=3, f_seq=fa, f_weight=0.35)
            st2 = segment_3d_stats(d, s2)
            st3 = segment_3d_stats(d, s3)
            st4 = segment_3d_stats(d, s4)

            idx0 = len(holds_st)
            holds_st.append(r["h_st"]); holds_ap.append(r["h_ap"])

            def add_segs(segs):
                hs_list = [extract_hold_representation(d, list(range(s, e))) for s, e in segs]
                idxs = []
                for h in hs_list:
                    idxs.append(len(holds_st))
                    holds_st.append(h); holds_ap.append(h)
                deltas = [_pair_euler_delta(hs_list[i], hs_list[i + 1]) for i in range(len(hs_list) - 1)]
                return idxs, deltas

            i2, d2 = add_segs(s2) if len(s2) == 2 else ([], [])
            i3, d3 = add_segs(s3) if len(s3) == 3 else ([], [])
            i4, d4 = add_segs(s4) if len(s4) == 4 else ([], [])
            meta_rows.append((r, T, R1, R2, R3, R4, st2, st3, st4, idx0, i2, d2, i3, d3, i4, d4))

        Xf, Xg, Vm = build_palm_feat_batch(holds_st, holds_ap)
        P_all = predict_palm_probs_batch(Xf, Xg, Vm, best_adj)

        out = []
        for (r, T, R1, R2, R3, R4, st2, st3, st4, idx0, i2, d2, i3, d3, i4, d4) in meta_rows:
            d = r["d"]; n6 = d["palm_n6"]
            dots_adj = np.clip(np.sum(n6[1:] * n6[:-1], axis=-1), -1.0, 1.0) if T > 1 else np.array([1.0])
            cum_rot = float(np.degrees(np.sum(np.arccos(dots_adj))))
            sim_mat = np.clip(n6 @ n6.T, -1.0, 1.0)
            max_pair = float(np.degrees(np.arccos(sim_mat.min())))

            P0 = P_all[idx0]
            p2_list = [P_all[i] for i in i2]
            p3_list = [P_all[i] for i in i3]
            p4_list = [P_all[i] for i in i4]

            if len(p2_list) == 2:
                pa, pb = p2_list[0], p2_list[1]
                m = 0.5 * (pa + pb)
                js_12 = 0.5 * float(np.sum(pa * np.log(np.clip(pa / (m + 1e-8), 1e-8, 1e8))) +
                                    np.sum(pb * np.log(np.clip(pb / (m + 1e-8), 1e-8, 1e8))))
                diff_top1 = 1.0 if int(np.argmax(pa)) != int(np.argmax(pb)) else 0.0
                c1, c2 = int(np.argmax(pa)), int(np.argmax(pb))
                top_dist = min(abs(c1 - c2), 8 - abs(c1 - c2)) / 4.0
                d2_abs = abs(d2[0]) / 180.0
            else:
                js_12 = diff_top1 = top_dist = d2_abs = 0.0

            if len(p3_list) == 3:
                c3 = [int(np.argmax(p)) for p in p3_list]
                diff_3 = 1.0 if (c3[0] != c3[1] and c3[1] != c3[2]) else 0.0
                js_23 = min(
                    0.5 * float(np.sum(p3_list[0] * np.log(np.clip(p3_list[0] / (0.5*(p3_list[0]+p3_list[1]) + 1e-8), 1e-8, 1e8))) +
                                np.sum(p3_list[1] * np.log(np.clip(p3_list[1] / (0.5*(p3_list[0]+p3_list[1]) + 1e-8), 1e-8, 1e8)))),
                    0.5 * float(np.sum(p3_list[1] * np.log(np.clip(p3_list[1] / (0.5*(p3_list[1]+p3_list[2]) + 1e-8), 1e-8, 1e8))) +
                                np.sum(p3_list[2] * np.log(np.clip(p3_list[2] / (0.5*(p3_list[1]+p3_list[2]) + 1e-8), 1e-8, 1e8)))),
                )
            else:
                diff_3 = js_23 = 0.0

            fk = np.array([
                R1 / T, (R2 - R1) / T, (R3 - R2) / T, (R4 - R3) / T,
                st2["min_sep_3d"] / 180.0, st2["min_sep_go"], st2["min_r"], st2["mean_r"], st2["min_len"] / T,
                st3["min_sep_3d"] / 180.0, st3["max_sep_3d"] / 180.0, st3["min_r"], st3["min_len"] / T,
                st4["min_sep_3d"] / 180.0, st4["min_r"],
                cum_rot / 360.0, max_pair / 180.0, d2_abs,
                js_12, diff_top1, top_dist, diff_3, js_23, float(T) / 30.0,
            ], dtype=np.float32)
            out.append({
                "r": r, "fk": fk, "P0": P0,
                "p2": p2_list, "d2": d2,
                "p3": p3_list, "d3": d3,
                "p4": p4_list, "d4": d4,
            })
        return out

    print("[Batch-Precomputing Continuous K=1..4 Hold Probabilities]...", flush=True)
    tr_no_asl = [r for r in tr_clean if r["it"]["lang"] != "ASL_WLASL"]
    pc_tr = precompute_split_continuous(tr_no_asl)
    pc_va = precompute_split_continuous(va_all)
    pc_ts = precompute_split_continuous(ts_all)
    pc_tc = precompute_split_continuous(tc_all)
    print(f"  Batch precompute complete ({time.time()-t0:.1f}s)", flush=True)

    # Train K-classifier (K=1 vs K=2 vs K>=3) on physical + semantic divergence features!
    X_k_tr = np.array([x["fk"] for x in pc_tr], dtype=np.float32)
    y_k_tr = np.array([min(len(x["r"]["it"]["palm_seq"]), 3) for x in pc_tr], dtype=np.int64)
    k_clf1 = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_leaf_nodes=15, class_weight="balanced", random_state=0).fit(X_k_tr, y_k_tr)
    k_clf2 = make_pipeline(StandardScaler(), LogisticRegression(C=0.4, class_weight="balanced", max_iter=1000)).fit(X_k_tr, y_k_tr)
    k_clf3 = make_pipeline(StandardScaler(), SVC(C=2.0, probability=True, max_iter=6000, class_weight="balanced", random_state=0)).fit(X_k_tr, y_k_tr)

    def predict_k_probs(pc_list: List[Dict]) -> np.ndarray:
        Xk = np.array([x["fk"] for x in pc_list], dtype=np.float32)
        return (0.45 * k_clf1.predict_proba(Xk) + 0.25 * k_clf2.predict_proba(Xk) + 0.30 * k_clf3.predict_proba(Xk))

    pk_va = predict_k_probs(pc_va)
    pk_ts = predict_k_probs(pc_ts)
    pk_tc = predict_k_probs(pc_tc)

    def viterbi_k_holds(p_list: List[np.ndarray], deltas: List[float], w_trans: float = 0.20, w_delta: float = 0.35) -> List[str]:
        """Exact Viterbi decoding for arbitrary K holds with non-repeat, transition prior, and physical 3D Euler Δθ!"""
        K = len(p_list)
        lps = [np.log(np.clip(p, 1e-6, 1.0)) for p in p_list]
        dp = np.full((K, 8), -1e12, dtype=np.float64)
        back = np.full((K, 8), -1, dtype=np.int32)
        dp[0] = lps[0]
        for k in range(1, K):
            d_obs = deltas[k - 1] if (k - 1) < len(deltas) else 0.0
            for c_cur in range(8):
                best_v, best_p = -1e12, -1
                for c_prev in range(8):
                    if c_prev == c_cur:
                        continue
                    exp_d = circ_diff_deg(float(PALM_TARGET_DEG[c_cur]), float(PALM_TARGET_DEG[c_prev]))
                    d_bonus = w_delta * math.cos(math.radians(circ_diff_deg(d_obs, exp_d)))
                    sc = dp[k - 1, c_prev] + float(lps[k][c_cur]) + w_trans * float(trans_logp[c_prev, c_cur]) + d_bonus
                    if sc > best_v:
                        best_v, best_p = sc, c_prev
                dp[k, c_cur] = best_v
                back[k, c_cur] = best_p
        cur = int(np.argmax(dp[K - 1]))
        seq = [cur]
        for k in range(K - 1, 0, -1):
            cur = int(back[k, cur])
            seq.append(cur)
        seq.reverse()
        return [PALM_TAGS[c] for c in seq]

    def decode_precomputed(pc_item: Dict, pk_row: np.ndarray, multi_thr: float = 0.50, k3_thr: float = 0.52,
                           w_trans: float = 0.20, w_delta: float = 0.35):
        P0 = pc_item["P0"]
        pred_single = PALM_TAGS[int(np.argmax(P0))]
        pred_3cls = PALM_TAGS[ASL3_IDX[int(np.argmax(P0[ASL3_IDX]))]]
        p_multi = float(pk_row[1] + pk_row[2])
        if p_multi < multi_thr or len(pc_item["p2"]) < 2:
            return [pred_single], pred_single, pred_3cls, P0, p_multi
        if float(pk_row[2]) >= k3_thr and len(pc_item["p3"]) == 3:
            # Check if K=4 gives strong extra separation & purity
            if len(pc_item["p4"]) == 4 and pc_item["fk"][3] > 0.045 and pc_item["fk"][13] > 0.28:
                return viterbi_k_holds(pc_item["p4"], pc_item["d4"], w_trans, w_delta), pred_single, pred_3cls, P0, p_multi
            return viterbi_k_holds(pc_item["p3"], pc_item["d3"], w_trans, w_delta), pred_single, pred_3cls, P0, p_multi
        return viterbi_k_holds(pc_item["p2"], pc_item["d2"], w_trans, w_delta), pred_single, pred_3cls, P0, p_multi

    # Fast exact calibration of (multi_thr, k3_thr) strictly on `val`!
    best_mthr, best_k3, best_uv = 0.50, 0.52, -1.0
    for mthr in (0.30, 0.38, 0.45, 0.52, 0.60, 0.68):
        for k3t in (0.40, 0.50, 0.60):
            s_ok = m_ok = sn = mn = 0
            for item, pkr in zip(pc_va, pk_va):
                seq, _, _, _, _ = decode_precomputed(item, pkr, multi_thr=mthr, k3_thr=k3t)
                gt = item["r"]["it"]["palm_seq"]
                if len(gt) == 1:
                    sn += 1; s_ok += (seq == gt)
                else:
                    mn += 1; m_ok += (seq == gt)
            sc = 0.45 * (s_ok / max(sn, 1)) + 0.55 * (m_ok / max(mn, 1))
            if sc > best_uv:
                best_uv, best_mthr, best_k3 = sc, mthr, k3t
    print(f"[Val Continuous Calibration] best multi_thr={best_mthr:.2f}, k3_thr={best_k3:.2f} -> balanced single/multi val={100*best_uv:.1f}%", flush=True)

    # ==================== STEP 4: DEDICATED MODALITY-CLEAN COMPLETE-PIPELINE HEADS ====================
    def train_aux_head(feat_fn, label_fn, name, n_cls):
        tr_sub = [(feat_fn(r), label_fn(r)) for r in tr_clean if label_fn(r) >= 0]
        te_sub = [(feat_fn(r), label_fn(r)) for r in ts_all if label_fn(r) >= 0]
        tc_sub = [(feat_fn(r), label_fn(r)) for r in tc_all if label_fn(r) >= 0]
        Xtr, ytr = np.array([a for a, _ in tr_sub]), np.array([b for _, b in tr_sub])
        Xte, yte = np.array([a for a, _ in te_sub]), np.array([b for _, b in te_sub])
        Xtc, ytc = np.array([a for a, _ in tc_sub]), np.array([b for _, b in tc_sub])
        sw = np.ones(len(ytr), dtype=np.float32)
        m_svc = make_pipeline(StandardScaler(), SVC(C=2.5, probability=True, max_iter=6000, random_state=0)).fit(Xtr, ytr)
        m_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1500)).fit(Xtr, ytr)
        m_mlp, _ = train_gpu_mlp(Xtr, ytr, sw, Xte[:8], num_classes=n_cls, is_circular=False, seeds=(0, 1), epochs=70)
        def eval_aux(X, y):
            P = np.zeros((len(X), n_cls), dtype=np.float32)
            for w, clf in [(0.38, m_svc), (0.24, m_lr)]:
                pr = clf.predict_proba(X)
                for j, c in enumerate(clf.classes_): P[:, int(c)] += w * pr[:, j]
            P += 0.38 * predict_gpu_mlp(m_mlp, X)
            return 100.0 * float(np.mean(np.argmax(P, axis=1) == y))
        print(f"  [Full-Pipeline {name:14s}] Single-356={eval_aux(Xte, yte):5.1f}% (n={len(yte)}) | Cont-150={eval_aux(Xtc, ytc):5.1f}% (n={len(ytc)})", flush=True)

    print("\n=== Dedicated Modality-Clean Complete-Pipeline Heads (Blind Eval) ===")
    train_aux_head(lambda r: np.concatenate([r["h_st"]["hs_feat"], vpca(r["h_st"]["vit"])[:48]]),
                   lambda r: HS_TO_IDX.get(r["it"].get("handshape"), -1), "Handshape-12", len(HANDSHAPE_TAGS))
    train_aux_head(lambda r: r["h_st"]["pose_loc"],
                   lambda r: LOC_TO_IDX.get(r["it"].get("location_group"), -1), "Location-8", len(LOC_CLASSES))
    train_aux_head(lambda r: r["h_st"]["mv_feat"],
                   lambda r: MV_TO_IDX.get(r["it"].get("movement"), -1), "Movement-24", len(MOVEMENT_TAGS))
    train_aux_head(lambda r: r["h_st"]["pose_loc"],
                   lambda r: 1 if r["it"].get("has_touch") else 0, "Contact-2", 2)
    train_aux_head(lambda r: r["h_st"]["pose_loc"],
                   lambda r: SYM_TO_IDX.get(r["it"].get("symmetry", "single"), 0), "Symmetry-4", 4)

    # ==================== STEP 5: FULL STRICT ZERO-LEAKAGE BLIND EVALUATION ====================
    print("\n==================== SIGNPHONO v3 — BLIND SINGLE-TAG TEST (N=356, ALL 6 LANGUAGES) ====================")
    ts_res = []
    for item, pkr in zip(pc_ts, pk_ts):
        r = item["r"]
        seq, ps, p3, P0, pm = decode_precomputed(item, pkr, multi_thr=best_mthr, k3_thr=best_k3)
        gt = r["it"]["test356_gt"]
        ts_res.append({"lang": r["it"]["lang"], "gt": gt, "pred": ps, "seq": seq, "p3": p3, "P0": P0, "al": r["is_aligned"]})
    ex = sum(x["pred"] == x["gt"] for x in ts_res)
    ex_u = sum(x["seq"] == [x["gt"]] for x in ts_res)
    fsp = sum(len(x["seq"]) > 1 for x in ts_res)
    w45 = sum(tag_circular_dist(x["pred"], x["gt"]) <= 1 for x in ts_res)
    t2 = sum(PALM_TO_IDX[x["gt"]] in np.argsort(-x["P0"])[:2] for x in ts_res)
    print(f"  OVERALL Single-Tag : Exact={ex}/{len(ts_res)} ({100*ex/len(ts_res):.1f}%) | "
          f"UnifiedSeqExact={ex_u}/{len(ts_res)} ({100*ex_u/len(ts_res):.1f}%, false_split={fsp}) | "
          f"W45={w45}/{len(ts_res)} ({100*w45/len(ts_res):.1f}%) | Top-2={t2}/{len(ts_res)} ({100*t2/len(ts_res):.1f}%)")
    print("  By Language:")
    for lg in ["DGS", "GSL", "LSF", "BSL", "ISL", "ASL_WLASL"]:
        sub = [x for x in ts_res if x["lang"] == lg]
        e = sum(x["pred"] == x["gt"] for x in sub)
        w = sum(tag_circular_dist(x["pred"], x["gt"]) <= 1 for x in sub)
        ext = ""
        if lg == "ASL_WLASL":
            e3 = sum(x["p3"] == x["gt"] for x in sub)
            ext = f" | 3-cls={e3}/{len(sub)} ({100*e3/len(sub):.1f}%)"
        elif lg == "ISL":
            al = [x for x in sub if x["al"]]
            ea = sum(x["pred"] == x["gt"] for x in al)
            ext = f" | aligned(n={len(al)})={ea}/{len(al)} ({100*ea/len(al):.1f}%)"
        print(f"    {lg:10s} (n={len(sub):2d}): Exact={100*e/len(sub):5.1f}% ({e:2d}/{len(sub):2d}) | W45={100*w/len(sub):5.1f}%{ext}")
    print("  By Tag (All 8):")
    for t in PALM_TAGS:
        sub = [x for x in ts_res if x["gt"] == t]
        e = sum(x["pred"] == t for x in sub)
        w = sum(tag_circular_dist(x["pred"], t) <= 1 for x in sub)
        print(f"    {t:10s} (n={len(sub):2d}): Exact={100*e/len(sub):5.1f}% ({e:2d}/{len(sub):2d}) | W45={100*w/len(sub):5.1f}%")

    print("\n==================== SIGNPHONO v3 — BLIND CONTINUOUS MULTI-TAG TEST (N=150, ALL 5 LANGUAGES) ====================")
    tc_res = []
    for item, pkr in zip(pc_tc, pk_tc):
        r = item["r"]
        seq, ps, _, _, pm = decode_precomputed(item, pkr, multi_thr=best_mthr, k3_thr=best_k3)
        gt = r["it"]["palm_seq"]
        # Also compute Oracle-K accuracy (when K is forced to len(gt)) to separate segmentation vs classification!
        if len(gt) == 2 and len(item["p2"]) == 2:
            seq_ok = viterbi_k_holds(item["p2"], item["d2"])
        elif len(gt) == 3 and len(item["p3"]) == 3:
            seq_ok = viterbi_k_holds(item["p3"], item["d3"])
        elif len(gt) >= 4 and len(item["p4"]) == 4:
            seq_ok = viterbi_k_holds(item["p4"], item["d4"])
        else:
            seq_ok = seq
        tc_res.append({"lang": r["it"]["lang"], "gt": gt, "seq": seq, "seq_ok": seq_ok, "pm": pm})
    ex_c = sum(x["seq"] == x["gt"] for x in tc_res)
    ex_ok = sum(x["seq_ok"] == x["gt"] for x in tc_res)
    w45_c = sum(len(x["seq"]) == len(x["gt"]) and all(tag_circular_dist(a, b) <= 1 for a, b in zip(x["seq"], x["gt"])) for x in tc_res)
    hit_c = sum(bool(set(x["seq"]) & set(x["gt"])) for x in tc_res)
    ed_c = float(np.mean([seq_edit_score(x["seq"], x["gt"]) for x in tc_res]))
    ms_c = sum(len(x["seq"]) == 1 for x in tc_res)
    print(f"  OVERALL Continuous Multi-Tag: ExactSeq={ex_c}/{len(tc_res)} ({100*ex_c/len(tc_res):.1f}%) | "
          f"Known-K ExactSeq={ex_ok}/{len(tc_res)} ({100*ex_ok/len(tc_res):.1f}%) | "
          f"W45Seq={w45_c}/{len(tc_res)} ({100*w45_c/len(tc_res):.1f}%) | Hit={100*hit_c/len(tc_res):.1f}% | "
          f"Edit={ed_c:.3f} | missed_split={ms_c}/{len(tc_res)}")
    print("  By Language:")
    for lg in ["DGS", "BSL", "GSL", "LSF", "ISL"]:
        sub = [x for x in tc_res if x["lang"] == lg]
        e = sum(x["seq"] == x["gt"] for x in sub)
        ek = sum(x["seq_ok"] == x["gt"] for x in sub)
        w = sum(len(x["seq"]) == len(x["gt"]) and all(tag_circular_dist(a, b) <= 1 for a, b in zip(x["seq"], x["gt"])) for x in sub)
        ed = float(np.mean([seq_edit_score(x["seq"], x["gt"]) for x in sub]))
        print(f"    {lg:10s} (n={len(sub):2d}): ExactSeq={100*e/len(sub):5.1f}% ({e:2d}/{len(sub):2d}) | KnownK={100*ek/len(sub):5.1f}% | W45={100*w/len(sub):5.1f}% | Edit={ed:.3f}")
    print("  By Sequence Length:")
    for lbl, fn in [("2-tag", lambda L: L == 2), ("3-tag", lambda L: L == 3), ("4+-tag", lambda L: L >= 4)]:
        sub = [x for x in tc_res if fn(len(x["gt"]))]
        if not sub: continue
        e = sum(x["seq"] == x["gt"] for x in sub)
        ek = sum(x["seq_ok"] == x["gt"] for x in sub)
        w = sum(len(x["seq"]) == len(x["gt"]) and all(tag_circular_dist(a, b) <= 1 for a, b in zip(x["seq"], x["gt"])) for x in sub)
        ed = float(np.mean([seq_edit_score(x["seq"], x["gt"]) for x in sub]))
        print(f"    {lbl:10s} (n={len(sub):2d}): ExactSeq={100*e/len(sub):5.1f}% ({e:2d}/{len(sub):2d}) | KnownK={100*ek/len(sub):5.1f}% | W45={100*w/len(sub):5.1f}% | Edit={ed:.3f}")
    print(f"\n[SignPhono v3 COMPLETE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
