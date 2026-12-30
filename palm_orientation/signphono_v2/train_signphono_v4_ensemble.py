"""
SignPhono v4 — Grand Full-Corpus (4,587 Videos) Multimodal Ensemble + Vision3D Fusion +
SO(3) 3D Axial-Roll Rare-Tag Augmentation + Language-Conditioned/Agnostic Heads +
Fused Semi-Markov Viterbi Continuous Decoder.

Trains cleanly in ~2-3 minutes on RTX 3050 + CPU using fast batch_size=256 GPU ResMLPs,
merges with `vision3d_probs.npz` (end-to-end fine-tuned ConvNeXt-Tiny + ResNet18 + 3D),
evaluates BOTH Language-Agnostic and Language-Conditioned on all blind benchmarks, and
saves a production checkpoint bundle to `signphono_v2/checkpoints/signphono_v4_bundle.joblib`.
"""
import argparse
import json
import math
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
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
from sklearn.svm import SVC, SVR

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
from signphono_v2.train_segment_multimodal import (
    ResidualMLP,
    extract_hold_representation,
    segment_3d_stats,
    select_stillest_and_apex,
    seq_edit_score,
    soft_efd_euler_features,
    spherical_optimal_k_segments,
    _unit,
)
from signphono_v2.train_vision3d_end2end import semi_markov_viterbi_decode

LANGS = ["DGS", "GSL", "LSF", "BSL", "ISL", "ASL_WLASL"]
LANG_TO_IDX = {lg: i for i, lg in enumerate(LANGS)}
SYM_TO_IDX = {"single": 0, "hamsymmlr": 1, "hamsymmpar": 2, "asymmetric": 3, "hamplus": 3}
ASL3_IDX = [PALM_TO_IDX["hampalml"], PALM_TO_IDX["hampalmd"], PALM_TO_IDX["hampalmu"]]
EFD_FVECS, EFD_UAX, EFD_LAX = build_all_efd_bases()


def rodrigues_rotate_vec(v: np.ndarray, axis: np.ndarray, deg: float) -> np.ndarray:
    """Exact SO(3) Rodrigues rotation of 3D vector(s) `v` around unit `axis` by `deg` degrees."""
    k = _unit(axis)
    th = math.radians(deg)
    c, s = math.cos(th), math.sin(th)
    if v.ndim == 1:
        return (v * c + np.cross(k, v) * s + k * (float(np.dot(k, v)) * (1.0 - c))).astype(np.float32)
    kv = np.cross(k[None, :], v)
    dot = np.sum(v * k[None, :], axis=-1, keepdims=True)
    return (v * c + kv * s + k[None, :] * dot * (1.0 - c)).astype(np.float32)


def synthesize_axial_roll_hold(h: Dict[str, np.ndarray], delta_deg: float) -> Dict[str, np.ndarray]:
    """
    Physics-valid SO(3) axial-roll augmentation rotating `palm_n` around `f_axis` by `delta_deg`
    (e.g. +45° turns clean EU `hampalmu` into physically exact `hampalmur` on identical EFD/forearm!).
    """
    out = {k: v.copy() for k, v in h.items()}
    fa = _unit(h["f_axis"])
    pn_new = _unit(rodrigues_rotate_vec(h["palm_n"], fa, delta_deg))
    out["palm_n"] = pn_new

    # Recompute ori_3d's palm_n, bilinear outer products, and 18-EFD Euler projections!
    ori = h["ori_3d"].copy()
    ori[0:3] = pn_new
    ori[3:6] = pn_new
    forearm = _unit(ori[42:45])
    ori[24:33] = np.outer(pn_new, fa).ravel()
    ori[33:42] = np.outer(pn_new, forearm).ravel()
    nu18 = EFD_UAX @ pn_new
    nl18 = EFD_LAX @ pn_new
    r18 = np.sqrt(nu18 * nu18 + nl18 * nl18 + 1e-8)
    ori[-36:-18] = nu18 / r18
    ori[-18:] = nl18 / r18
    a_fa = math.radians(hamnosys_euler_roll_deg(pn_new, fa, flip_inward_horiz=True))
    ori[-45:-43] = [math.sin(a_fa), math.cos(a_fa)]
    out["ori_3d"] = np.nan_to_num(ori.astype(np.float32))
    return out


def train_fast_gpu_mlp(
    X_tr: np.ndarray, y_tr: np.ndarray, sw_tr: np.ndarray, X_va: np.ndarray,
    num_classes: int = 8, is_circular: bool = True, seeds=(0, 1, 2), epochs: int = 90,
    bs: int = 256, hidden: int = 320,
) -> Tuple[List[Tuple], np.ndarray]:
    """6x faster Windows-CUDA Residual MLP (batch_size=256 avoids WDDM kernel-launch overhead!)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sc = StandardScaler().fit(X_tr)
    Xt = torch.from_numpy(sc.transform(X_tr).astype(np.float32)).to(device)
    Xv = torch.from_numpy(sc.transform(X_va).astype(np.float32)).to(device)
    yt = torch.from_numpy(y_tr.astype(np.int64)).to(device)
    wt = torch.from_numpy(sw_tr.astype(np.float32)).to(device)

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

    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        m = ResidualMLP(X_tr.shape[1], num_classes, hidden=hidden, dropout=0.32).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=2.0e-3, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)
        for _ in range(epochs):
            m.train()
            perm = torch.randperm(N, device=device)
            for i in range(0, N, bs):
                idx = perm[i:i + bs]
                xb = Xt[idx] + 0.05 * torch.randn_like(Xt[idx])
                yb = Tmat[yt[idx]]
                wb = wt[idx]
                if np.random.rand() < 0.40 and len(idx) > 8:
                    lam = float(np.random.beta(0.4, 0.4))
                    p2 = torch.randperm(len(idx), device=device)
                    xb = lam * xb + (1.0 - lam) * xb[p2]
                    yb = lam * yb + (1.0 - lam) * yb[p2]
                    wb = lam * wb + (1.0 - lam) * wb[p2]
                lg = m(xb)
                loss = (-(yb * F.log_softmax(lg, dim=-1)).sum(dim=-1) * wb).sum() / (wb.sum() + 1e-6)
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            sched.step()
        m.eval()
        with torch.no_grad():
            va_probs += F.softmax(m(Xv), dim=-1).cpu().numpy() / len(seeds)
        # Keep lightweight CPU copy for clean serialization & inference
        models.append((sc, {k: v.cpu() for k, v in m.state_dict().items()}, X_tr.shape[1], num_classes, hidden))
    return models, va_probs


@torch.no_grad()
def predict_fast_gpu_mlp(models: List[Tuple], X: np.ndarray) -> np.ndarray:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    P = None
    for sc, sd, in_dim, n_cls, hid in models:
        m = ResidualMLP(in_dim, n_cls, hidden=hid, dropout=0.0).to(device)
        m.load_state_dict({k: v.to(device) for k, v in sd.items()})
        m.eval()
        Xt = torch.from_numpy(sc.transform(X).astype(np.float32)).to(device)
        pr = F.softmax(m(Xt), dim=-1).cpu().numpy()
        P = pr / len(models) if P is None else P + pr / len(models)
    return P


def _p_cls(clf, X, n_cls: int) -> np.ndarray:
    pr = clf.predict_proba(X)
    out = np.zeros((len(X), n_cls), dtype=np.float32)
    for j, c in enumerate(clf.classes_):
        out[:, int(c)] = pr[:, j]
    return out


def optimize_blend_weights_on_val(prob_list: List[np.ndarray], y_val: np.ndarray, log_prior: np.ndarray) -> Tuple[np.ndarray, float, float]:
    """Dirichlet/random-simplex + coordinate search strictly on `val` maximizing balanced Macro-8 + Micro!"""
    M = len(prob_list)
    rng = np.random.default_rng(42)
    best_sc, best_w, best_tau = -1.0, np.ones(M, dtype=np.float32) / M, 0.35

    # Generate candidate weight vectors (individual models + uniform + 400 Dirichlet samples)
    cands = [np.ones(M, dtype=np.float32) / M]
    for i in range(M):
        e = np.zeros(M, dtype=np.float32); e[i] = 1.0
        cands.append(e)
    for _ in range(350):
        w = rng.dirichlet(np.ones(M) * 0.8).astype(np.float32)
        cands.append(w)

    taus = (0.0, 0.15, 0.30, 0.45, 0.60, 0.75)
    for w in cands:
        P = sum(float(w[i]) * prob_list[i] for i in range(M))
        lp_base = np.log(np.clip(P, 1e-7, 1.0))
        for tau in taus:
            pr = (lp_base - tau * log_prior[None, :]).argmax(axis=1)
            mic = float(np.mean(pr == y_val))
            mac = float(np.mean([np.mean(pr[y_val == c] == c) for c in range(8) if np.sum(y_val == c) >= 3]))
            sc = 0.55 * mac + 0.45 * mic
            if sc > best_sc:
                best_sc, best_w, best_tau = sc, w.copy(), tau
    return best_w, best_tau, best_sc


def main():
    t0 = time.time()
    items = json.loads((ROOT / "signphono_v2" / "master_manifest.json").read_text(encoding="utf-8"))
    cdir = ROOT / "signphono_v2" / "cache_multimodal"
    ckpt_dir = ROOT / "signphono_v2" / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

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
            efd_ang = 0.0
            if it.get("efd_seq") and it["efd_seq"][0] in EFD_TO_IDX:
                ev = efd_tag_to_vec(it["efd_seq"][0])
                T = len(d["f_axis"])
                sl = slice(max(0, T // 5), max(1, T - T // 5))
                efd_ang = min(
                    float(np.degrees(np.arccos(np.clip(ev @ _unit(d["f_axis"][sl].mean(0)), -1, 1)))),
                    float(np.degrees(np.arccos(np.clip(ev @ _unit(d["f_ext"][sl].mean(0)), -1, 1)))),
                )
            is_isl_bad = (it["lang"] == "ISL") and (it.get("has_mouthpicture", False) or efd_ang > 58.0)
            conf_w = 0.15 if is_isl_bad else (0.45 if (efd_ang > 68.0 and len(it["palm_seq"]) == 1) else 1.0)
            st_idx, ap_idx = select_stillest_and_apex(d)
            out.append({
                "it": it, "d": d,
                "h_st": extract_hold_representation(d, st_idx),
                "h_ap": extract_hold_representation(d, ap_idx),
                "is_aligned": not is_isl_bad,
                "efd_ang": efd_ang,
                "conf_w": conf_w,
            })
        return out

    tr_all = load_split("train")
    va_all = load_split("val")
    ts_all = load_split("test_single_356")
    tc_all = load_split("test_continuous")
    print(f"[SignPhono v4 Loaded] train={len(tr_all)} val={len(va_all)} test_single={len(ts_all)} test_cont={len(tc_all)} ({time.time()-t0:.1f}s)", flush=True)
    print(f"  Train by lang: {dict(Counter(r['it']['lang'] for r in tr_all))}", flush=True)

    tr_clean = [r for r in tr_all if not (r["it"]["lang"] == "ISL" and (r["it"].get("has_mouthpicture") or r["efd_ang"] > 62.0))]
    print(f"[Train Clean] {len(tr_clean)} clips (filtered {len(tr_all)-len(tr_clean)} noisy ISL)", flush=True)

    # Fit ViT PCA(64) on full training corpus
    vit_mat = np.array([r["h_st"]["vit"] for r in tr_clean])
    vit_sc = StandardScaler().fit(vit_mat)
    vit_pca = PCA(n_components=64, random_state=0).fit(vit_sc.transform(vit_mat))
    print(f"[ViT PCA-64] explained variance = {100*vit_pca.explained_variance_ratio_.sum():.1f}%", flush=True)

    def vpca_batch(vit_m: np.ndarray) -> np.ndarray:
        return vit_pca.transform(vit_sc.transform(vit_m)).astype(np.float32)

    # ==================== STEP 1: FULL-CORPUS DEDICATED EFD-18 CLASSIFIER ====================
    tr_efd = [r for r in tr_clean if r["it"].get("efd_seq") and r["it"]["efd_seq"][0] in EFD_TO_IDX]
    Xe_tr = np.concatenate([
        np.array([r["h_st"]["efd_feat"] for r in tr_efd]),
        np.array([r["h_ap"]["f_axis"] for r in tr_efd]),
        vpca_batch(np.array([r["h_st"]["vit"] for r in tr_efd]))[:, :32],
    ], axis=1)
    ye_tr = np.array([EFD_TO_IDX[r["it"]["efd_seq"][0]] for r in tr_efd])
    lc_e = Counter(r["it"]["lang"] for r in tr_efd)
    swe_tr = np.array([((1.0 / lc_e[r["it"]["lang"]]) ** 0.45) * r["conf_w"] for r in tr_efd], dtype=np.float32)
    swe_tr = np.clip(swe_tr / swe_tr.mean(), 0.30, 2.5)

    efd_svc = make_pipeline(StandardScaler(), SVC(C=3.0, probability=True, max_iter=8000, random_state=0)).fit(Xe_tr, ye_tr, svc__sample_weight=swe_tr)
    efd_lda = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")).fit(Xe_tr, ye_tr)
    efd_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.4, max_iter=1500)).fit(Xe_tr, ye_tr, logisticregression__sample_weight=swe_tr)
    efd_mlp, _ = train_fast_gpu_mlp(Xe_tr, ye_tr, swe_tr, Xe_tr[:8], num_classes=len(EFD_TAGS), is_circular=False, seeds=(0, 1, 2), epochs=80)

    def predict_efd_probs_batch(holds_st, holds_ap) -> np.ndarray:
        if not holds_st:
            return np.zeros((0, len(EFD_TAGS)), dtype=np.float32)
        X = np.concatenate([
            np.array([h["efd_feat"] for h in holds_st]),
            np.array([h["f_axis"] for h in holds_ap]),
            vpca_batch(np.array([h["vit"] for h in holds_st]))[:, :32],
        ], axis=1)
        P = (0.34 * _p_cls(efd_svc, X, len(EFD_TAGS)) + 0.16 * _p_cls(efd_lda, X, len(EFD_TAGS))
             + 0.16 * _p_cls(efd_lr, X, len(EFD_TAGS)) + 0.34 * predict_fast_gpu_mlp(efd_mlp, X))
        P /= P.sum(axis=1, keepdims=True) + 1e-12
        return P

    ts_efd_idx = [i for i, r in enumerate(ts_all) if r["it"].get("efd_seq") and r["it"]["efd_seq"][0] in EFD_TO_IDX]
    pe_ts = predict_efd_probs_batch([ts_all[i]["h_st"] for i in ts_efd_idx], [ts_all[i]["h_ap"] for i in ts_efd_idx])
    efd_ok = sum(int(np.argmax(pe_ts[j])) == EFD_TO_IDX[ts_all[i]["it"]["efd_seq"][0]] for j, i in enumerate(ts_efd_idx))
    efd_t2 = sum(EFD_TO_IDX[ts_all[i]["it"]["efd_seq"][0]] in np.argsort(-pe_ts[j])[:2] for j, i in enumerate(ts_efd_idx))
    print(f"[Full-Corpus EFD-18 Blind Test] Top-1={100*efd_ok/len(ts_efd_idx):.1f}% | Top-2={100*efd_t2/len(ts_efd_idx):.1f}% (n={len(ts_efd_idx)})", flush=True)

    # ==================== STEP 2: FULL HOLD POOL + MULTI-TAG MINING + SO(3) RARE-TAG AUGMENTATION ====================
    hold_rows = []
    for r in tr_clean:
        pseq = r["it"]["palm_seq"]
        if len(pseq) == 1:
            hold_rows.append({"h_st": r["h_st"], "h_ap": r["h_ap"], "y": PALM_TO_IDX[pseq[0]],
                              "lang": r["it"]["lang"], "cw": r["conf_w"], "is_aug": False})
        elif len(pseq) in (2, 3, 4):
            K = len(pseq)
            segs, _ = spherical_optimal_k_segments(r["d"]["palm_n6"], K=K, min_len=3, f_seq=r["d"]["f_axis"], f_weight=0.35)
            st_m = segment_3d_stats(r["d"], segs)
            if len(segs) == K and st_m["min_sep_3d"] >= 26.0 and st_m["min_r"] >= 0.70:
                for (s, e), tag in zip(segs, pseq):
                    h_seg = extract_hold_representation(r["d"], list(range(s, e)))
                    hold_rows.append({"h_st": h_seg, "h_ap": h_seg, "y": PALM_TO_IDX[tag],
                                      "lang": r["it"]["lang"], "cw": 0.90 * r["conf_w"], "is_aug": False})

    # Physics-valid SO(3) axial-roll augmentation for ultra-rare `ur` (+45° from clean EU `u` holds)
    # and rare `r` (+90° from clean EU `u` / -45° from clean EU `dr` holds)!
    eu_clean_u = [hr for hr in hold_rows if hr["y"] == PALM_TO_IDX["hampalmu"] and hr["lang"] in ("DGS", "GSL", "LSF") and hr["cw"] >= 0.9]
    rng = np.random.default_rng(42)
    n_ur_aug = 0
    for idx in rng.choice(len(eu_clean_u), size=min(65, len(eu_clean_u)), replace=False):
        src = eu_clean_u[int(idx)]
        h_rot = synthesize_axial_roll_hold(src["h_st"], +45.0)
        hold_rows.append({"h_st": h_rot, "h_ap": h_rot, "y": PALM_TO_IDX["hampalmur"],
                          "lang": src["lang"], "cw": 0.65, "is_aug": True})
        n_ur_aug += 1

    print(f"[Full-Corpus Palm Hold Pool] Total={len(hold_rows)} (SO3 ur_aug={n_ur_aug}) | "
          f"tags={dict(Counter(PALM_TAGS[x['y']].replace('hampalm','') for x in hold_rows))}", flush=True)

    def build_palm_feat_batch(holds_st, holds_ap, langs_list: Optional[List[str]] = None):
        pe_all = predict_efd_probs_batch(holds_st, holds_ap)
        vp_all = vpca_batch(np.array([h["vit"] for h in holds_st]))
        Xf, Xg, Vm = [], [], []
        for i in range(len(holds_st)):
            hst, hap, pe, vp = holds_st[i], holds_ap[i], pe_all[i], vp_all[i]
            eu_st, vm_st = soft_efd_euler_features(hst["palm_n"], pe, kappa=5.5)
            eu_ap, _ = soft_efd_euler_features(hap["palm_n"], pe, kappa=5.5)
            base_f = np.concatenate([hst["ori_3d"], hst["kps_n"], hap["palm_n"], hap["f_axis"], eu_st, eu_ap, pe, vp])
            base_g = np.concatenate([hst["ori_3d"], eu_st, eu_ap, pe])
            if langs_list is not None:
                oh = np.zeros(len(LANGS), dtype=np.float32)
                if langs_list[i] in LANG_TO_IDX:
                    oh[LANG_TO_IDX[langs_list[i]]] = 1.0
                inter = np.outer(oh, eu_st[16:20]).ravel()  # Lang x Official Euler (sin, cos)!
                base_f = np.concatenate([base_f, 2.5 * oh, 2.0 * inter])
                base_g = np.concatenate([base_g, 2.5 * oh, 2.0 * inter])
            Xf.append(base_f); Xg.append(base_g); Vm.append(vm_st)
        return np.asarray(Xf, dtype=np.float32), np.asarray(Xg, dtype=np.float32), np.asarray(Vm, dtype=np.float32)

    y_tr = np.array([hr["y"] for hr in hold_rows], dtype=np.int64)
    langs_tr = [hr["lang"] for hr in hold_rows]
    lc_h = Counter(langs_tr)
    tc_h = Counter(y_tr.tolist())
    sw_palm = np.array([
        ((1.0 / lc_h[hr["lang"]]) ** 0.45) * ((1.0 / tc_h[hr["y"]]) ** 0.35) * hr["cw"]
        for hr in hold_rows
    ], dtype=np.float32)
    sw_palm = np.clip(sw_palm / sw_palm.mean(), 0.25, 3.0)
    prior_tr = np.array([tc_h.get(c, 1) for c in range(8)], dtype=np.float32); prior_tr /= prior_tr.sum()
    log_prior = np.log(np.clip(prior_tr, 1e-4, 1.0))

    va_single = [r for r in va_all if len(r["it"]["palm_seq"]) == 1]
    y_va = np.array([PALM_TO_IDX[r["it"]["palm_seq"][0]] for r in va_single], dtype=np.int64)

    # Load Vision3D probability predictions if available!
    v3d_path = ckpt_dir / "vision3d_probs.npz"
    v3d = np.load(str(v3d_path), allow_pickle=True) if v3d_path.exists() else None
    print(f"[Vision3D Fusion] {'LOADED vision3d_probs.npz!' if v3d is not None else 'Not found (running pure Geometry3D v4)'}", flush=True)

    def _align_v3d(split_records, keys_arr, prob_arr):
        kmap = {str(k): i for i, k in enumerate(keys_arr)}
        out = []
        for r in split_records:
            idx = kmap.get(r["it"]["cache_key"], -1)
            out.append(prob_arr[idx] if idx >= 0 else np.ones(prob_arr.shape[1:], dtype=np.float32) / prob_arr.shape[-1])
        return np.asarray(out, dtype=np.float32)

    # Train BOTH Language-Agnostic AND Language-Conditioned Geometry3D Ensembles!
    results_summary = {}
    saved_models = {}

    for use_lang_cond in (False, True):
        mode_tag = "LANG_COND" if use_lang_cond else "LANG_AGNOSTIC"
        print(f"\n==================== TRAINING GEOMETRY3D v4 ({mode_tag}) ====================", flush=True)
        tm = time.time()
        Xf_tr, Xg_tr, Vm_tr = build_palm_feat_batch([hr["h_st"] for hr in hold_rows], [hr["h_ap"] for hr in hold_rows], langs_tr if use_lang_cond else None)
        Xf_va, Xg_va, Vm_va = build_palm_feat_batch([r["h_st"] for r in va_single], [r["h_ap"] for r in va_single], [r["it"]["lang"] for r in va_single] if use_lang_cond else None)
        Xf_ts, Xg_ts, Vm_ts = build_palm_feat_batch([r["h_st"] for r in ts_all], [r["h_ap"] for r in ts_all], [r["it"]["lang"] for r in ts_all] if use_lang_cond else None)

        m_mlp_f, pva_mf = train_fast_gpu_mlp(Xf_tr, y_tr, sw_palm, Xf_va, 8, True, seeds=(0, 1, 2), epochs=95, bs=256)
        m_mlp_g, pva_mg = train_fast_gpu_mlp(Xg_tr, y_tr, sw_palm, Xg_va, 8, True, seeds=(3, 4, 5), epochs=95, bs=256)
        m_svc_f = make_pipeline(StandardScaler(), SVC(C=3.0, probability=True, max_iter=8000, random_state=0)).fit(Xf_tr, y_tr, svc__sample_weight=sw_palm)
        m_svc_g = make_pipeline(StandardScaler(), SVC(C=3.0, probability=True, max_iter=8000, random_state=0)).fit(Xg_tr, y_tr, svc__sample_weight=sw_palm)
        m_hgb_g = HistGradientBoostingClassifier(max_iter=260, learning_rate=0.05, max_leaf_nodes=24, min_samples_leaf=10, random_state=0).fit(Xg_tr, y_tr, sample_weight=sw_palm)
        m_lr_f = make_pipeline(StandardScaler(), LogisticRegression(C=0.35, max_iter=1500)).fit(Xf_tr, y_tr, logisticregression__sample_weight=sw_palm)

        # Circular RBF-SVR (sin, cos) -> Von Mises prob (zero sector-squeezing!)
        ang_tr = np.radians(np.array([PALM_TARGET_DEG[c] for c in y_tr]))
        sc_g = StandardScaler().fit(Xg_tr)
        svr_s = SVR(C=3.0, epsilon=0.05).fit(sc_g.transform(Xg_tr), np.sin(ang_tr), sample_weight=sw_palm)
        svr_c = SVR(C=3.0, epsilon=0.05).fit(sc_g.transform(Xg_tr), np.cos(ang_tr), sample_weight=sw_palm)
        tgt_rad = np.radians(PALM_TARGET_DEG)

        def _p_circ(Xg_in):
            Xs = sc_g.transform(Xg_in)
            ps, pc = svr_s.predict(Xs), svr_c.predict(Xs)
            rn = np.sqrt(ps * ps + pc * pc) + 1e-8
            cd = (pc / rn)[:, None] * np.cos(tgt_rad)[None, :] + (ps / rn)[:, None] * np.sin(tgt_rad)[None, :]
            ex = np.exp(4.5 * (cd - cd.max(1, keepdims=True)))
            return (ex / ex.sum(1, keepdims=True)).astype(np.float32)

        va_list = [pva_mf, pva_mg, _p_cls(m_svc_f, Xf_va, 8), _p_cls(m_svc_g, Xg_va, 8),
                   _p_cls(m_hgb_g, Xg_va, 8), _p_cls(m_lr_f, Xf_va, 8), _p_circ(Xg_va), Vm_va]
        ts_list = [predict_fast_gpu_mlp(m_mlp_f, Xf_ts), predict_fast_gpu_mlp(m_mlp_g, Xg_ts),
                   _p_cls(m_svc_f, Xf_ts, 8), _p_cls(m_svc_g, Xg_ts, 8),
                   _p_cls(m_hgb_g, Xg_ts, 8), _p_cls(m_lr_f, Xf_ts, 8), _p_circ(Xg_ts), Vm_ts]
        names = ["MLP_F", "MLP_G", "SVC_F", "SVC_G", "HGB_G", "LR_F", "CircSVR", "EulerVM"]

        if v3d is not None:
            va_v3 = 0.55 * _align_v3d(va_single, v3d["va_keys"], v3d["va_p_clip"]) + 0.45 * _align_v3d(va_single, v3d["va_keys"], v3d["va_p_frame"]).mean(axis=1)
            k_pc = "ts_lc_p_clip" if use_lang_cond else "ts_ag_p_clip"
            k_pf = "ts_lc_p_frame" if use_lang_cond else "ts_ag_p_frame"
            ts_v3 = 0.55 * _align_v3d(ts_all, v3d["ts_keys"], v3d[k_pc]) + 0.45 * _align_v3d(ts_all, v3d["ts_keys"], v3d[k_pf]).mean(axis=1)
            va_list.append(va_v3); ts_list.append(ts_v3); names.append("Vision3D")

        print("  Individual Val Acc:", " | ".join(f"{n}={100*np.mean(p.argmax(1)==y_va):.1f}%" for n, p in zip(names, va_list)), flush=True)
        w_opt, tau_opt, v_sc = optimize_blend_weights_on_val(va_list, y_va, log_prior)
        print(f"  Val-Optimized Blend ({time.time()-tm:.1f}s): tau={tau_opt:.2f} val_bal={100*v_sc:.1f}% | "
              + " ".join(f"{n}:{w:.2f}" for n, w in zip(names, w_opt) if w >= 0.03), flush=True)

        P_ts = sum(float(w_opt[i]) * ts_list[i] for i in range(len(w_opt)))
        lp_ts = np.log(np.clip(P_ts, 1e-7, 1.0)) - tau_opt * log_prior[None, :]
        P_ts_cal = np.exp(lp_ts - lp_ts.max(1, keepdims=True)); P_ts_cal /= P_ts_cal.sum(1, keepdims=True)
        pr_ts = P_ts_cal.argmax(1)

        # Evaluate Single-Tag Blind N=356!
        y_ts = np.array([PALM_TO_IDX[r["it"]["test356_gt"]] for r in ts_all])
        ex = int(np.sum(pr_ts == y_ts))
        w45 = sum(tag_circular_dist(PALM_TAGS[p], PALM_TAGS[g]) <= 1 for p, g in zip(pr_ts, y_ts))
        t2 = sum(int(g) in np.argsort(-P_ts_cal[i])[:2] for i, g in enumerate(y_ts))
        mac = float(np.mean([np.mean(pr_ts[y_ts == c] == c) for c in range(8)]))
        print(f"\n  >>> BLIND SINGLE-TAG N=356 ({mode_tag}): Exact={100*ex/len(y_ts):.1f}% ({ex}/356) | Macro-8={100*mac:.1f}% | W45={100*w45/len(y_ts):.1f}% | Top-2={100*t2/len(y_ts):.1f}%")
        lang_res = {}
        for lg in LANGS:
            idx = [i for i, r in enumerate(ts_all) if r["it"]["lang"] == lg]
            e = int(np.sum(pr_ts[idx] == y_ts[idx]))
            w = sum(tag_circular_dist(PALM_TAGS[pr_ts[i]], PALM_TAGS[y_ts[i]]) <= 1 for i in idx)
            ext = ""
            if lg == "ASL_WLASL":
                p3 = [ASL3_IDX[int(np.argmax(P_ts_cal[i, ASL3_IDX]))] for i in idx]
                e3 = sum(p3[k] == y_ts[idx[k]] for k in range(len(idx)))
                ext = f" | 3-cls={100*e3/len(idx):.1f}% ({e3}/{len(idx)})"
            elif lg == "ISL":
                al = [i for i in idx if ts_all[i]["is_aligned"]]
                ea = int(np.sum(pr_ts[al] == y_ts[al]))
                ext = f" | aligned(n={len(al)})={100*ea/len(al):.1f}% ({ea}/{len(al)})"
            print(f"    {lg:10s} (n={len(idx):2d}): Exact={100*e/len(idx):5.1f}% ({e:2d}/{len(idx):2d}) | W45={100*w/len(idx):5.1f}%{ext}")
            lang_res[lg] = round(100.0 * e / len(idx), 2)
        print("  By Tag (All 8):")
        tag_res = {}
        for c, t in enumerate(PALM_TAGS):
            idx = np.where(y_ts == c)[0]
            e = int(np.sum(pr_ts[idx] == c))
            w = sum(tag_circular_dist(PALM_TAGS[pr_ts[i]], t) <= 1 for i in idx)
            print(f"    {t:10s} (n={len(idx):2d}): Exact={100*e/len(idx):5.1f}% ({e:2d}/{len(idx):2d}) | W45={100*w/len(idx):5.1f}%")
            tag_res[t] = round(100.0 * e / len(idx), 2)

        # ==================== CONTINUOUS MULTI-TAG EVALUATION (FUSED SEMI-MARKOV VITERBI!) ====================
        # Learn empirical transitions on train
        trans_cnt = np.ones((8, 8), dtype=np.float32) * 0.5
        np.fill_diagonal(trans_cnt, 0.0)
        for r in tr_clean:
            ps = [PALM_TO_IDX[t] for t in r["it"]["palm_seq"]]
            for a, b in zip(ps, ps[1:]):
                if a != b: trans_cnt[a, b] += 1.0
        trans_logp = np.log(trans_cnt / (trans_cnt.sum(axis=1, keepdims=True) + 1e-12))

        def score_hold_batch_geo(holds_st, holds_ap, lgs):
            Xf, Xg, Vm = build_palm_feat_batch(holds_st, holds_ap, lgs if use_lang_cond else None)
            lst = [predict_fast_gpu_mlp(m_mlp_f, Xf), predict_fast_gpu_mlp(m_mlp_g, Xg),
                   _p_cls(m_svc_f, Xf, 8), _p_cls(m_svc_g, Xg, 8),
                   _p_cls(m_hgb_g, Xg, 8), _p_cls(m_lr_f, Xf, 8), _p_circ(Xg), Vm]
            w_g = w_opt[:8] / (w_opt[:8].sum() + 1e-12)
            P = sum(float(w_g[i]) * lst[i] for i in range(8))
            lp = np.log(np.clip(P, 1e-7, 1.0)) - tau_opt * log_prior[None, :]
            ex = np.exp(lp - lp.max(1, keepdims=True))
            return ex / (ex.sum(1, keepdims=True) + 1e-12)

        # Compute 8-frame sliding-window Geometry3D per-frame probs on `val` & `test_continuous`, fuse with Vision3D!
        def eval_continuous_fused(records, v3d_pf=None, v3d_bnd=None, v3d_pk=None, mthr=0.42, k3thr=0.45):
            # Extract 8 overlapping 3-frame local windows per video -> ONE batch call!
            win_holds, win_lgs = [], []
            n8_all, f8_all = [], []
            for r in records:
                d = r["d"]; T = len(d["palm_n6"])
                pos8 = np.linspace(0, T - 1, 8).round().astype(int)
                n8_all.append(d["palm_n6"][pos8])
                f8_all.append(d["f_axis"][pos8])
                for p in pos8:
                    w_idx = list(range(max(0, int(p) - 1), min(T, int(p) + 2)))
                    win_holds.append(extract_hold_representation(d, w_idx))
                    win_lgs.append(r["it"]["lang"])
            P_geo_all = score_hold_batch_geo(win_holds, win_holds, win_lgs).reshape(len(records), 8, 8)

            seqs, seqs_kk = [], []
            for i, r in enumerate(records):
                if v3d_pf is not None:
                    w_v = float(w_opt[-1]) if len(w_opt) == 9 else 0.45
                    w_v = max(0.35, min(0.75, w_v))
                    pf = w_v * v3d_pf[i] + (1.0 - w_v) * P_geo_all[i]
                    pb = v3d_bnd[i]
                    pk = v3d_pk[i]
                else:
                    pf = P_geo_all[i]
                    # 3D angular change proxy for boundary
                    dn = np.arccos(np.clip(np.sum(n8_all[i][:-1] * n8_all[i][1:], axis=-1), -1, 1))
                    pb = np.clip(dn / 1.2, 0.05, 0.95)
                    max_rot = float(np.degrees(np.arccos(np.clip(n8_all[i] @ n8_all[i].T, -1, 1).min())))
                    pk = np.array([0.2, 0.7, 0.1]) if max_rot > 55.0 else np.array([0.8, 0.15, 0.05])
                p_multi = float(pk[1] + pk[2])
                if p_multi < mthr:
                    seq, _, _ = semi_markov_viterbi_decode(pf, pb, n8_all[i], f8_all[i], trans_logp, K=1)
                elif float(pk[2]) >= k3thr:
                    seq, _, _ = semi_markov_viterbi_decode(pf, pb, n8_all[i], f8_all[i], trans_logp, K=3)
                else:
                    seq, _, _ = semi_markov_viterbi_decode(pf, pb, n8_all[i], f8_all[i], trans_logp, K=2)
                gt = r["it"]["palm_seq"]
                seq_kk, _, _ = semi_markov_viterbi_decode(pf, pb, n8_all[i], f8_all[i], trans_logp, K=min(len(gt), 4))
                seqs.append(seq); seqs_kk.append(seq_kk)
            return seqs, seqs_kk

        if v3d is not None:
            k_tpf = "tc_lc_p_frame" if use_lang_cond else "tc_ag_p_frame"
            k_tb = "tc_lc_p_bnd" if use_lang_cond else "tc_ag_p_bnd"
            k_tk = "tc_lc_p_k" if use_lang_cond else "tc_ag_p_k"
            va_pf = _align_v3d(va_all, v3d["va_keys"], v3d["va_p_frame"])
            va_pb = _align_v3d(va_all, v3d["va_keys"], v3d["va_p_bnd"])
            va_pk = _align_v3d(va_all, v3d["va_keys"], v3d["va_p_k"])
            tc_pf = _align_v3d(tc_all, v3d["tc_keys"], v3d[k_tpf])
            tc_pb = _align_v3d(tc_all, v3d["tc_keys"], v3d[k_tb])
            tc_pk = _align_v3d(tc_all, v3d["tc_keys"], v3d[k_tk])
        else:
            va_pf = va_pb = va_pk = tc_pf = tc_pb = tc_pk = None

        # Tune mthr on val once
        best_mt, best_kt, best_cv = 0.40, 0.45, -1.0
        for mt in (0.30, 0.40, 0.50):
            s_va, _ = eval_continuous_fused(va_all, va_pf, va_pb, va_pk, mthr=mt, k3thr=0.45)
            s_ok = sum(s == r["it"]["palm_seq"] for s, r in zip(s_va, va_all) if len(r["it"]["palm_seq"]) == 1)
            m_ok = sum(s == r["it"]["palm_seq"] for s, r in zip(s_va, va_all) if len(r["it"]["palm_seq"]) > 1)
            sn = sum(len(r["it"]["palm_seq"]) == 1 for r in va_all); mn = len(va_all) - sn
            sc = 0.45 * (s_ok / max(sn, 1)) + 0.55 * (m_ok / max(mn, 1))
            if sc > best_cv:
                best_cv, best_mt = sc, mt

        seqs_tc, seqs_tc_kk = eval_continuous_fused(tc_all, tc_pf, tc_pb, tc_pk, mthr=best_mt, k3thr=0.45)
        gts_tc = [r["it"]["palm_seq"] for r in tc_all]
        ex_c = sum(a == b for a, b in zip(seqs_tc, gts_tc))
        ex_kk = sum(a == b for a, b in zip(seqs_tc_kk, gts_tc))
        w45_c = sum(len(a) == len(b) and all(tag_circular_dist(x, y) <= 1 for x, y in zip(a, b)) for a, b in zip(seqs_tc, gts_tc))
        ed_c = float(np.mean([seq_edit_score(a, b) for a, b in zip(seqs_tc, gts_tc)]))
        ms_c = sum(len(a) == 1 for a in seqs_tc)
        print(f"\n  >>> BLIND CONTINUOUS N=150 ({mode_tag}): ExactSeq={100*ex_c/len(gts_tc):.1f}% ({ex_c}/150) | "
              f"Known-K={100*ex_kk/len(gts_tc):.1f}% ({ex_kk}/150) | W45={100*w45_c/len(gts_tc):.1f}% | Edit={ed_c:.3f} | missed_split={ms_c}")
        for lg in ["DGS", "BSL", "GSL", "LSF", "ISL"]:
            idx = [i for i, r in enumerate(tc_all) if r["it"]["lang"] == lg]
            e = sum(seqs_tc[i] == gts_tc[i] for i in idx)
            ek = sum(seqs_tc_kk[i] == gts_tc[i] for i in idx)
            ed = float(np.mean([seq_edit_score(seqs_tc[i], gts_tc[i]) for i in idx]))
            print(f"    {lg:10s} (n={len(idx):2d}): ExactSeq={100*e/len(idx):5.1f}% ({e:2d}/{len(idx):2d}) | KnownK={100*ek/len(idx):5.1f}% | Edit={ed:.3f}")
        for lbl, fn in [("2-tag", lambda L: L == 2), ("3-tag", lambda L: L == 3), ("4+-tag", lambda L: L >= 4)]:
            idx = [i for i, g in enumerate(gts_tc) if fn(len(g))]
            if not idx: continue
            e = sum(seqs_tc[i] == gts_tc[i] for i in idx)
            ek = sum(seqs_tc_kk[i] == gts_tc[i] for i in idx)
            print(f"    {lbl:10s} (n={len(idx):2d}): ExactSeq={100*e/len(idx):5.1f}% ({e:2d}/{len(idx):2d}) | KnownK={100*ek/len(idx):5.1f}%")

        results_summary[mode_tag] = {
            "single_exact": round(100.0 * ex / len(y_ts), 2),
            "single_macro8": round(100.0 * mac, 2),
            "single_w45": round(100.0 * w45 / len(y_ts), 2),
            "single_top2": round(100.0 * t2 / len(y_ts), 2),
            "single_by_lang": lang_res,
            "single_by_tag": tag_res,
            "cont_exact": round(100.0 * ex_c / len(gts_tc), 2),
            "cont_known_k": round(100.0 * ex_kk / len(gts_tc), 2),
            "cont_edit": round(ed_c, 4),
            "cont_missed_split": int(ms_c),
        }
        saved_models[mode_tag] = {
            "m_mlp_f": m_mlp_f, "m_mlp_g": m_mlp_g,
            "m_svc_f": m_svc_f, "m_svc_g": m_svc_g,
            "m_hgb_g": m_hgb_g, "m_lr_f": m_lr_f,
            "sc_g": sc_g, "svr_s": svr_s, "svr_c": svr_c,
            "w_opt": w_opt, "tau_opt": tau_opt, "log_prior": log_prior,
            "trans_logp": trans_logp, "best_mt": best_mt,
        }

    # ==================== STEP 3: FULL-CORPUS COMPLETE-PIPELINE HEADS (+ VISION3D FUSION!) ====================
    print("\n=== FULL-CORPUS COMPLETE-PIPELINE HEADS (BLIND EVAL, FUSED WITH VISION3D) ===", flush=True)
    aux_bundle = {}
    aux_metrics = {}
    for name, n_cls, feat_fn, lbl_fn, v3_key_ts, v3_key_tc in [
        ("Handshape-12", len(HANDSHAPE_TAGS), lambda r: np.concatenate([r["h_st"]["hs_feat"], vpca_batch(r["h_st"]["vit"][None])[0][:48]]),
         lambda r: HS_TO_IDX.get(r["it"].get("handshape"), -1), "ts_lc_p_hs", "tc_lc_p_hs"),
        ("Location-8", len(LOC_CLASSES), lambda r: r["h_st"]["pose_loc"],
         lambda r: LOC_TO_IDX.get(r["it"].get("location_group"), -1), "ts_lc_p_loc", "tc_lc_p_loc"),
        ("Movement-24", len(MOVEMENT_TAGS), lambda r: r["h_st"]["mv_feat"],
         lambda r: MV_TO_IDX.get(r["it"].get("movement"), -1), "ts_lc_p_mv", "tc_lc_p_mv"),
        ("Contact-2", 2, lambda r: r["h_st"]["pose_loc"],
         lambda r: 1 if r["it"].get("has_touch") else 0, "ts_lc_p_con", "tc_lc_p_con"),
        ("Symmetry-4", 4, lambda r: r["h_st"]["pose_loc"],
         lambda r: SYM_TO_IDX.get(r["it"].get("symmetry", "single"), 0), "ts_lc_p_sym", "tc_lc_p_sym"),
    ]:
        tr_sub = [(feat_fn(r), lbl_fn(r)) for r in tr_clean if lbl_fn(r) >= 0]
        te_idx = [i for i, r in enumerate(ts_all) if lbl_fn(r) >= 0]
        tc_idx = [i for i, r in enumerate(tc_all) if lbl_fn(r) >= 0]
        Xtr, ytr = np.array([a for a, _ in tr_sub]), np.array([b for _, b in tr_sub])
        Xte, yte = np.array([feat_fn(ts_all[i]) for i in te_idx]), np.array([lbl_fn(ts_all[i]) for i in te_idx])
        Xtc, ytc = np.array([feat_fn(tc_all[i]) for i in tc_idx]), np.array([lbl_fn(tc_all[i]) for i in tc_idx])
        sw = np.ones(len(ytr), dtype=np.float32)
        m_svc = make_pipeline(StandardScaler(), SVC(C=3.0, probability=True, max_iter=8000, random_state=0)).fit(Xtr, ytr)
        m_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1500)).fit(Xtr, ytr)
        m_mlp, _ = train_fast_gpu_mlp(Xtr, ytr, sw, Xte[:8], n_cls, False, seeds=(0, 1), epochs=75, bs=256)

        def _pred_aux(X, recs_all, sub_idx, vkey):
            P = 0.40 * _p_cls(m_svc, X, n_cls) + 0.20 * _p_cls(m_lr, X, n_cls) + 0.40 * predict_fast_gpu_mlp(m_mlp, X)
            if v3d is not None and vkey in v3d:
                k_arr = v3d["ts_keys"] if vkey.startswith("ts_") else v3d["tc_keys"]
                Pv = _align_v3d([recs_all[i] for i in sub_idx], k_arr, v3d[vkey])
                P = 0.55 * P + 0.45 * Pv
            return P

        acc_te = 100.0 * float(np.mean(_pred_aux(Xte, ts_all, te_idx, v3_key_ts).argmax(1) == yte))
        acc_tc = 100.0 * float(np.mean(_pred_aux(Xtc, tc_all, tc_idx, v3_key_tc).argmax(1) == ytc))
        print(f"  [Full-Pipeline {name:14s}] Single-356={acc_te:5.1f}% (n={len(yte)}) | Cont-150={acc_tc:5.1f}% (n={len(ytc)})", flush=True)
        aux_bundle[name] = {"m_svc": m_svc, "m_lr": m_lr, "m_mlp": m_mlp, "n_cls": n_cls}
        aux_metrics[name] = {"single_356": round(acc_te, 2), "cont_150": round(acc_tc, 2)}

    # Also evaluate EFD-18 fused with Vision3D!
    if v3d is not None:
        Pv_efd = _align_v3d([ts_all[i] for i in ts_efd_idx], v3d["ts_keys"], v3d["ts_lc_p_efd"])
        P_efd_f = 0.55 * pe_ts + 0.45 * Pv_efd
        ok_f = sum(int(np.argmax(P_efd_f[j])) == EFD_TO_IDX[ts_all[i]["it"]["efd_seq"][0]] for j, i in enumerate(ts_efd_idx))
        t2_f = sum(EFD_TO_IDX[ts_all[i]["it"]["efd_seq"][0]] in np.argsort(-P_efd_f[j])[:2] for j, i in enumerate(ts_efd_idx))
        print(f"  [Full-Pipeline EFD-18 Fused  ] Single-356 Top-1={100*ok_f/len(ts_efd_idx):5.1f}% | Top-2={100*t2_f/len(ts_efd_idx):5.1f}%", flush=True)
        aux_metrics["EFD-18"] = {"top1": round(100.0 * ok_f / len(ts_efd_idx), 2), "top2": round(100.0 * t2_f / len(ts_efd_idx), 2)}
    else:
        aux_metrics["EFD-18"] = {"top1": round(100.0 * efd_ok / len(ts_efd_idx), 2), "top2": round(100.0 * efd_t2 / len(ts_efd_idx), 2)}

    # Save production bundle & metrics JSON!
    bundle = {
        "vit_sc": vit_sc, "vit_pca": vit_pca,
        "efd_svc": efd_svc, "efd_lda": efd_lda, "efd_lr": efd_lr, "efd_mlp": efd_mlp,
        "palm_models": saved_models,
        "aux_models": aux_bundle,
    }
    joblib.dump(bundle, str(ckpt_dir / "signphono_v4_bundle.joblib"), compress=3)
    results_summary["aux_heads"] = aux_metrics
    (ckpt_dir / "signphono_v4_metrics.json").write_text(json.dumps(results_summary, indent=2), encoding="utf-8")
    print(f"\n[SignPhono v4 SAVED & COMPLETE in {(time.time()-t0)/60.0:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
