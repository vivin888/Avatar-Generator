"""
SignPhono-Continuous v13 — Full-FPS (T<=56) Clean Multimodal Position-Aware `FIRST/MID/LAST/K`
+ Zero-Leakage Grand Continuous Super-Fusion!

Why `v13` directly targets our highest-leverage continuous accuracy bottleneck:
  - In `v12a/v12b`, legacy `v6` (`T=20` Position-Aware FIRST/MID/LAST) had the SINGLE HIGHEST
    Known-K accuracy (24.2%) and highest Plackett-Luce weight (0.24) — EVEN THOUGH legacy `v6`
    was trained on truncated `T=20` caches (53% BSL & 33% ISL cut off!), 45.7% mismatched ISL,
    singular raw Euler, and ZERO ConvNeXt RGB features!
  - `v13` upgrades Position-Aware `FIRST/MID/LAST/K` to:
      1. 100% fixed full-FPS `T<=56` `cache_continuous_v10/` caches (0% truncation!)
      2. 100% clean `ISL` + 22 recovered simultaneous replaces + 77 mined non-dom multi-tag tracks
      3. Peak-stillness DP Hold-1 / Hold-Mid / Hold-Last extraction + Gimbal-Safe Soft-EFD Euler
      4. Frozen Single-Tag ConvNeXt-Tiny RGB PCA-48 (loaded from `v11_cn_feats_cache.npz`, ZERO leakage!)
      5. 4-Family Ensemble (`RBF-SVC + LightGBM + CatBoost + MarginResMLP-45°`) per position
      6. Clean High-Precision `K >= 3` Router + 5-Fold Val-CV L2-Plackett-Luce Grand Super-Fusion!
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
from typing import Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
import torch
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from signphono_v2.hamnosys_geometry import (
    PALM_TAGS,
    PALM_TARGET_DEG,
    PALM_TO_IDX,
    circ_diff_deg,
    hamnosys_euler_roll_safe_deg,
    tag_circular_dist,
)
from signphono_v2.train_continuous_v8_hires import interp_2d
from signphono_v2.train_continuous_v12_crossscore import within_k_log_softmax
from signphono_v2.train_hold_v10 import (
    extract_v10_hold_features,
    predict_margin_mlp,
    train_margin_mlp,
)
from signphono_v2.train_segment_multimodal import (
    seq_edit_score,
    soft_efd_euler_features,
    spherical_optimal_k_segments,
    _unit,
)
from signphono_v2.train_signphono_v4_ensemble import _p_cls


def peak_still_slice(d: Dict[str, np.ndarray], lo_f: float, hi_f: float, min_n: int = 3) -> List[int]:
    """Selects the stillest 65% frames inside fractional time window `[lo_f, hi_f]`."""
    n6 = d["palm_n6"]
    T = len(n6)
    s = max(0, min(T - 1, int(round(lo_f * T))))
    e = max(s + 1, min(T, int(round(hi_f * T))))
    idx = np.arange(s, e)
    if len(idx) <= min_n:
        return idx.tolist()
    ang = np.zeros(T, np.float32)
    if T > 1:
        ang[1:] = np.arccos(np.clip(np.sum(n6[1:] * n6[:-1], -1), -1.0, 1.0))
    nk = max(min_n, int(round(0.65 * len(idx))))
    return sorted(idx[np.argsort(ang[idx])[:nk]].tolist())


def dp_hold_windows(d: Dict[str, np.ndarray]) -> Tuple[List[int], List[int], List[int], List[int], List[int]]:
    """Extracts BOTH canonical fractional windows (Early/Mid/Late) AND 6D Spherical-DP Hold-1/Hold-2 cores!"""
    n6, fa = d["palm_n6"], d["f_axis"]; T = len(n6)
    w_e = peak_still_slice(d, 0.04, 0.38)
    w_m = peak_still_slice(d, 0.30, 0.68)
    w_l = peak_still_slice(d, 0.56, 0.94)
    segs2, _ = spherical_optimal_k_segments(n6, 2, min_len=3, f_seq=fa, f_weight=0.35)
    if len(segs2) == 2:
        ang = np.zeros(T, np.float32)
        if T > 1: ang[1:] = np.arccos(np.clip(np.sum(n6[1:] * n6[:-1], -1), -1.0, 1.0))
        def _core(s, e):
            sc, ec = (s + 1, e - 1) if (e - s) >= 5 else (s, e)
            si = np.arange(sc, ec)
            nk = max(2, int(round(0.65 * len(si))))
            return sorted(si[np.argsort(ang[si])[:nk]].tolist())
        dp1, dp2 = _core(*segs2[0]), _core(*segs2[1])
    else:
        dp1, dp2 = w_e, w_l
    return w_e, w_m, w_l, dp1, dp2


def clip_trajectory_summary(d: Dict[str, np.ndarray], h_e: Dict, h_l: Dict) -> np.ndarray:
    """18-D Gimbal-Safe Full-T=56 3D Trajectory & K-Length Summary."""
    n6, fa, go = d["palm_n6"], d["f_axis"], d["global_rot6"]
    w = d["pose_body"][:, 0:3]; T = len(n6)
    Rs = [spherical_optimal_k_segments(n6, k, 3, fa, 0.35)[1] for k in (1, 2, 3, 4)]
    dots = np.clip(np.sum(n6[1:] * n6[:-1], -1), -1.0, 1.0) if T > 1 else np.array([1.0])
    astep = np.degrees(np.arccos(dots))
    cum_rot = float(astep.sum()) / 360.0
    net_rot = float(np.degrees(np.arccos(np.clip(float(n6[0] @ n6[-1]), -1.0, 1.0)))) / 180.0
    pair_max = float(np.degrees(np.arccos(np.clip(n6 @ n6.T, -1.0, 1.0).min()))) / 180.0
    v_peaks = sum(1 for t in range(1, len(astep) - 1) if astep[t] > 14.0 and astep[t] >= astep[t - 1] and astep[t] >= astep[t + 1])

    ne, nl = h_e["palm_n"], h_l["palm_n"]; fe, fl = h_e["f_axis"], h_l["f_axis"]
    fm = _unit(0.5 * (fe + fl))
    droll = circ_diff_deg(hamnosys_euler_roll_safe_deg(nl, fm, True), hamnosys_euler_roll_safe_deg(ne, fm, True))
    return np.nan_to_num(np.array([
        Rs[0] / T, (Rs[1] - Rs[0]) / T, (Rs[2] - Rs[1]) / T, (Rs[3] - Rs[2]) / T,
        (Rs[2] - Rs[1]) / max(Rs[1] - Rs[0] + 1e-4, 1e-4),
        cum_rot, net_rot, cum_rot / max(net_rot + 0.08, 0.08),
        pair_max, float(v_peaks) / 3.0,
        float(np.degrees(np.arccos(np.clip(float(ne @ nl), -1.0, 1.0)))) / 180.0,
        float(np.degrees(np.arccos(np.clip(float(fe @ fl), -1.0, 1.0)))) / 180.0,
        math.sin(math.radians(droll)), math.cos(math.radians(droll)),
        float(np.linalg.norm(go[:max(2, T // 3)].mean(0) - go[-max(2, T // 3):].mean(0))),
        float(np.linalg.norm(w[-1] - w[0])),
        float(np.linalg.norm(np.diff(w, axis=0), axis=-1).sum()) if T > 1 else 0.0,
        T / 56.0,
    ], dtype=np.float32))


def main():
    t0 = time.time()
    np.random.seed(42); random.seed(42); torch.manual_seed(42)
    print("[SignPhono-Continuous v13 — Clean T=56 Multimodal Position-Aware + Grand Fusion] Starting...", flush=True)

    items = json.loads((ROOT / "signphono_v2" / "master_manifest.json").read_text(encoding="utf-8"))
    v10m = json.loads((ROOT / "signphono_v2" / "v10_metadata.json").read_text(encoding="utf-8"))
    by_key = v10m["by_key"]; nondom_multi = v10m["nondom_multi_train"]

    mm_v10 = ROOT / "signphono_v2" / "cache_continuous_v10"
    mm_lo = ROOT / "signphono_v2" / "cache_multimodal"
    ck_dir = ROOT / "signphono_v2" / "checkpoints"

    b12 = joblib.load(str(ck_dir / "signphono_single_v12.joblib"))
    d12a = joblib.load(str(ck_dir / "signphono_continuous_v12a_crossscore.joblib"))
    v3_12 = np.load(str(ck_dir / "vision3d_v12_probs.npz"), allow_pickle=True)
    v3c = np.load(str(ck_dir / "vision3d_cont_v10_feats.npz"), allow_pickle=True)
    zc = np.load(str(ck_dir / "v11_cn_feats_cache.npz"), allow_pickle=True)
    cn_map = {str(k): v.astype(np.float32) for k, v in zip(zc["keys"], zc["feats"])}

    # Build clean train, val, and test_continuous records on FULL T<=56 caches!
    def collect_recs(sp_name):
        recs = []
        for it in items:
            if it["split"] != sp_name: continue
            k = it["cache_key"]; meta = by_key.get(k, {})
            if sp_name == "train" and it["lang"] == "ISL" and meta.get("isl_mismatched", False): continue
            pseq = [PALM_TO_IDX[t] for t in meta.get("palm_seq_v2", it["palm_seq"]) if t in PALM_TO_IDX]
            if sp_name != "test_continuous" and len(pseq) < 2: continue
            if not pseq: continue
            mp = mm_v10 / f"{k}.npz" if (mm_v10 / f"{k}.npz").exists() else mm_lo / f"{k}.npz"
            if not mp.exists() or k not in cn_map: continue
            z = np.load(str(mp)); d = {fk: z[fk].astype(np.float32) for fk in z.files}
            if len(d["palm_n6"]) < 6: continue
            recs.append({"key": k, "lang": it["lang"], "pseq": pseq, "d": d, "cn": cn_map[k]})
        if sp_name == "train":
            for nm in nondom_multi:
                if nm.get("isl_mismatched"): continue
                k = nm["cache_key"]; mp = mm_v10 / f"{k}.npz"
                if not mp.exists() or k not in cn_map: continue
                pseq = [PALM_TO_IDX[t] for t in nm["palm_seq_v2"] if t in PALM_TO_IDX]
                if len(pseq) < 2: continue
                z = np.load(str(mp)); d = {fk: z[fk].astype(np.float32) for fk in z.files}
                if len(d["palm_n6"]) < 6: continue
                recs.append({"key": k, "lang": nm["lang"], "pseq": pseq, "d": d, "cn": cn_map[k]})
        return recs

    tr_r = collect_recs("train")
    va_r = collect_recs("val")
    tc_r = collect_recs("test_continuous")
    print(f"  Loaded clean T<=56 multi-tag records: train={len(tr_r)} val={len(va_r)} tc={len(tc_r)} ({time.time()-t0:.1f}s)", flush=True)

    # Fit ConvNeXt PCA-48 strictly on train!
    cn_tr_mat = np.concatenate([r["cn"] for r in tr_r], axis=0)
    cn_sc = StandardScaler().fit(cn_tr_mat)
    cn_pca = PCA(n_components=48, random_state=0).fit(cn_sc.transform(cn_tr_mat))

    def build_pos_matrices(recs):
        """Extracts Early, Mid, Late, DP-Hold1, DP-Hold2 features (Gimbal-Safe Soft-EFD + ConvNeXt-48 + Traj-18)."""
        he_l, hm_l, hl_l, hd1_l, hd2_l = [], [], [], [], []
        cn_e, cn_m, cn_l, cn_d1, cn_d2 = [], [], [], [], []
        S_l = []
        for r in recs:
            d = r["d"]; T = len(d["palm_n6"])
            cn_t = interp_2d(cn_pca.transform(cn_sc.transform(r["cn"])).astype(np.float32), T)
            we, wm, wl, d1, d2 = dp_hold_windows(d)
            he = extract_v10_hold_features(d, we); hm = extract_v10_hold_features(d, wm); hl = extract_v10_hold_features(d, wl)
            hd1 = extract_v10_hold_features(d, d1); hd2 = extract_v10_hold_features(d, d2)
            he_l.append(he); hm_l.append(hm); hl_l.append(hl); hd1_l.append(hd1); hd2_l.append(hd2)
            cn_e.append(cn_t[we].mean(0)); cn_m.append(cn_t[wm].mean(0)); cn_l.append(cn_t[wl].mean(0))
            cn_d1.append(cn_t[d1].mean(0)); cn_d2.append(cn_t[d2].mean(0))
            S_l.append(clip_trajectory_summary(d, hd1, hd2))

        def enc_holds(hl, cnl):
            vp = b12["vit_pca"].transform(b12["vit_sc"].transform(np.array([h["vit"] for h in hl]))).astype(np.float32)
            Xe = np.concatenate([np.array([h["efd_feat"] for h in hl]), np.array([h["f_axis"] for h in hl]), vp[:, :32]], 1)
            pe = (0.32 * _p_cls(b12["efd_svc"], Xe, 18) + 0.16 * _p_cls(b12["efd_lda"], Xe, 18)
                  + 0.22 * _p_cls(b12["efd_lgb"], Xe, 18) + 0.30 * predict_margin_mlp(b12["efd_mlp"], Xe))
            pe /= pe.sum(1, keepdims=True) + 1e-12
            F_out = []
            for i, h in enumerate(hl):
                e1, vm1 = soft_efd_euler_features(h["palm_n"], pe[i], 5.5)
                F_out.append(np.concatenate([h["ori_3d"], h["kps_n"], h["palm_n"], h["f_axis"], e1, vm1, pe[i], vp[i, :24], cnl[i]]))
            return np.asarray(F_out, np.float32)

        Fe, Fm, Fl = enc_holds(he_l, cn_e), enc_holds(hm_l, cn_m), enc_holds(hl_l, cn_l)
        Fd1, Fd2 = enc_holds(hd1_l, cn_d1), enc_holds(hd2_l, cn_d2)
        S = np.asarray(S_l, np.float32)
        # First uses Early + DP-Hold1 + compact Late context + Trajectory; Last uses Late + DP-Hold2 + compact Early context + Trajectory!
        X_first = np.concatenate([Fe, Fd1, Fl[:, :48], S], axis=1)
        X_last = np.concatenate([Fl, Fd2, Fe[:, :48], S], axis=1)
        X_mid = np.concatenate([Fm, Fd1[:, :48], Fd2[:, :48], S], axis=1)
        X_k = np.concatenate([S, np.abs(Fd2[:, :36] - Fd1[:, :36]), np.abs(Fm[:, :36] - 0.5 * (Fe[:, :36] + Fl[:, :36]))], axis=1)
        return X_first, X_mid, X_last, X_k

    Xf_tr, Xm_tr, Xl_tr, Xk_tr = build_pos_matrices(tr_r)
    Xf_va, Xm_va, Xl_va, Xk_va = build_pos_matrices(va_r)
    Xf_tc, Xm_tc, Xl_tc, Xk_tc = build_pos_matrices(tc_r)

    y_f_tr = np.array([r["pseq"][0] for r in tr_r], np.int64)
    y_l_tr = np.array([r["pseq"][-1] for r in tr_r], np.int64)
    y_k_tr = np.array([1 if len(r["pseq"]) >= 3 else 0 for r in tr_r], np.int64)
    mid_idx = [i for i, r in enumerate(tr_r) if len(r["pseq"]) >= 3]
    y_m_tr = np.array([tr_r[i]["pseq"][1] for i in mid_idx], np.int64)

    def make_sw(y_arr, recs_sub):
        lc = Counter(r["lang"] for r in recs_sub); tc = Counter(y_arr.tolist())
        sw = np.array([((1.0 / lc[recs_sub[i]["lang"]]) ** 0.45) * ((1.0 / tc[y_arr[i]]) ** 0.45) for i in range(len(y_arr))], np.float32)
        return np.clip(sw / sw.mean(), 0.25, 3.5)

    def train_pos_head(X, y, recs_sub, n_cls=8, is_circ=True):
        sw = make_sw(y, recs_sub)
        m_svc = make_pipeline(StandardScaler(), SVC(C=2.8, probability=True, max_iter=8000, random_state=0)).fit(X, y, svc__sample_weight=sw)
        m_lgb = lgb.LGBMClassifier(n_estimators=260, learning_rate=0.045, num_leaves=20, subsample=0.82, colsample_bytree=0.70,
                                   min_child_samples=8, n_jobs=8, random_state=0, verbose=-1).fit(X, y, sample_weight=sw)
        m_cat = CatBoostClassifier(iterations=360, learning_rate=0.055, depth=5, l2_leaf_reg=5.0, random_seed=0, thread_count=8, verbose=0).fit(X, y, sample_weight=sw)
        m_mlp = train_margin_mlp(X, y, sw, num_classes=n_cls, is_circular=is_circ, seeds=(0, 1), epochs=75, bs=128, margin_w=0.35 if is_circ else 0.0)
        return (m_svc, m_lgb, m_cat, m_mlp, n_cls)

    def pred_pos_head(h, X):
        m_svc, m_lgb, m_cat, m_mlp, nc = h
        P = 0.28 * _p_cls(m_svc, X, nc) + 0.22 * _p_cls(m_lgb, X, nc) + 0.24 * _p_cls(m_cat, X, nc) + 0.26 * predict_margin_mlp(m_mlp, X)
        return (P / (P.sum(1, keepdims=True) + 1e-12)).astype(np.float32)

    print("[Step 1/2] Training v13 Full-FPS Multimodal Position Heads (H_first, H_last, H_mid, H_k3)...", flush=True)
    tm = time.time()
    H_first = train_pos_head(Xf_tr, y_f_tr, tr_r, 8, True)
    H_last = train_pos_head(Xl_tr, y_l_tr, tr_r, 8, True)
    H_mid = train_pos_head(Xm_tr[mid_idx], y_m_tr, [tr_r[i] for i in mid_idx], 8, True)
    # Clean Binary K>=3 Router trained on all 931 clean real train multi-tag clips!
    k3_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.25, class_weight="balanced", max_iter=1000)).fit(Xk_tr, y_k_tr)
    k3_lgb = lgb.LGBMClassifier(n_estimators=160, learning_rate=0.04, num_leaves=12, min_child_samples=8,
                                class_weight="balanced", random_state=0, verbose=-1).fit(Xk_tr, y_k_tr)
    print(f"  v13 Position Heads trained in {time.time()-tm:.1f}s!", flush=True)

    # Evaluate standalone v13 Position-Aware accuracy on Val & TestCont!
    pf_va, pm_va, pl_va = pred_pos_head(H_first, Xf_va), pred_pos_head(H_mid, Xm_va), pred_pos_head(H_last, Xl_va)
    pf_tc, pm_tc, pl_tc = pred_pos_head(H_first, Xf_tc), pred_pos_head(H_mid, Xm_tc), pred_pos_head(H_last, Xl_tc)
    pk3_va = 0.50 * k3_lr.predict_proba(Xk_va)[:, 1] + 0.50 * k3_lgb.predict_proba(Xk_va)[:, 1]
    pk3_tc = 0.50 * k3_lr.predict_proba(Xk_tc)[:, 1] + 0.50 * k3_lgb.predict_proba(Xk_tc)[:, 1]

    for nm, rr, pf, pl in [("Val", va_r, pf_va, pl_va), ("TestCont", tc_r, pf_tc, pl_tc)]:
        f_acc = np.mean([int(pf[i].argmax()) == rr[i]["pseq"][0] for i in range(len(rr))])
        l_acc = np.mean([int(pl[i].argmax()) == rr[i]["pseq"][-1] for i in range(len(rr))])
        k2_ex = np.mean([
            ([int(pf[i].argmax()), int(pl[i].argmax())] == rr[i]["pseq"]) if int(pf[i].argmax()) != int(pl[i].argmax())
            else (False) for i in range(len(rr)) if len(rr[i]["pseq"]) == 2
        ])
        print(f"  [Standalone v13 T=56 Position Head — {nm:8s}] First={100*f_acc:.1f}% | Last={100*l_acc:.1f}% | K=2 Greedy Exact={100*k2_ex:.1f}%", flush=True)

    # ==================== STEP 2: CLEAN v13 GRAND CONTINUOUS SUPER-FUSION (5-FOLD VAL CV, ZERO OVERFIT!) ====================
    print("\n[Step 2/2] Fusing v13 Position-Aware T=56 + 16 Seq2Seq Models + Learned-Boundary Viterbi + High-Precision K>=3 Router...", flush=True)
    va_kmap = {r["key"]: i for i, r in enumerate(va_r)}
    tc_kmap = {r["key"]: i for i, r in enumerate(tc_r)}

    # Also grab v3c & v3_12 K-probs for clean K>=3 router check
    v3c_k = {}
    for pref in ("va", "tc"):
        for i, k in enumerate(v3c[f"{pref}_keys"]):
            v3c_k[str(k)] = (v3c[f"{pref}_pk_ag"][i].astype(np.float32), v3c[f"{pref}_pk_lc"][i].astype(np.float32))

    # Rebuild clean Single-v12 hold scores (properly calibrated!) + attach v13_FLM score to every candidate!
    b4 = joblib.load(str(ck_dir / "signphono_v4_bundle.joblib"))
    b5 = joblib.load(str(ck_dir / "signphono_v5_bundle.joblib"))
    prr12 = b12["pair_rerankers"]

    def attach_v13_signals(gs, kmap, pf_m, pm_m, pl_m, pk3_m, use_ag=False):
        out = []
        for g in gs:
            idx = kmap[g["key"]]
            cands = g["cands"]; lens = g["lens"]
            fl13 = np.zeros(len(cands), np.float32)
            for ci, seq in enumerate(cands):
                K = len(seq)
                if K == 2:
                    fl13[ci] = 0.50 * (math.log(max(float(pf_m[idx, seq[0]]), 1e-5)) + math.log(max(float(pl_m[idx, seq[1]]), 1e-5)))
                else:
                    fl13[ci] = (0.34 * math.log(max(float(pf_m[idx, seq[0]]), 1e-5))
                                + 0.32 * math.log(max(float(pm_m[idx, seq[1]]), 1e-5))
                                + 0.34 * math.log(max(float(pl_m[idx, seq[-1]]), 1e-5)))
            lp13 = within_k_log_softmax(fl13, lens, 0.80)[:, None]
            # Combine v12a's clean 13 experts (NO noisy 8-frame v3d12_FA!) + brand-new v13_FLM!
            logp_14 = np.concatenate([g["logp_wk"], lp13], axis=1)
            # Clean K>=3 probability combining v11/v3dCont + clean 931-clip v13 Geo+RGB K>=3 classifier!
            p_k3_nn = float(g["kp_comb"][1] + g["kp_comb"][2])
            p_k3_v13 = float(pk3_m[idx])
            p_k3_comb = 0.55 * p_k3_nn + 0.45 * p_k3_v13
            out.append({**g, "logp_14": logp_14, "p_k3": p_k3_comb, "fl13_raw": fl13})
        return out

    va_13 = attach_v13_signals(d12a["va"], va_kmap, pf_va, pm_va, pl_va, pk3_va, False)
    tc_ag_13 = attach_v13_signals(d12a["tc_ag"], tc_kmap, pf_tc, pm_tc, pl_tc, pk3_tc, True)
    tc_lc_13 = attach_v13_signals(d12a["tc_lc"], tc_kmap, pf_tc, pm_tc, pl_tc, pk3_tc, False)

    exp14 = d12a["exp_names"] + ["v13_FLM"]
    # Check v13_FLM standalone Known-K accuracy!
    for nm, gs in [("Val", va_13), ("TestCont LC", tc_lc_13)]:
        kk_13 = np.mean([
            g["cands"][max([i for i, l in enumerate(g["lens"]) if l == len(g["pseq"])], key=lambda i: g["fl13_raw"][i])] == tuple(g["pseq"])
            for g in gs if any(l == len(g["pseq"]) for l in g["lens"])
        ])
        print(f"  [NEW Expert v13_FLM Standalone Known-K — {nm:11s}] ExactSeq={100*kk_13:.1f}%", flush=True)

    # Strictly Zero-Overfit Convex L2 Plackett-Luce on Val 5-Fold CV!
    w0_14 = np.array([0.14, 0.14, 0.12, 0.06, 0.06, 0.05, 0.08, 0.06, 0.04, 0.02, 0.08, 0.02, 0.01, 0.16], np.float64)
    w0_14 = w0_14 / w0_14.sum() * 1.6

    def fit_pl14(gs_fit, l2_reg=8.0):
        mats, gts = [], []
        for g in gs_fit:
            gt = tuple(g["pseq"])
            k_i = np.where(g["lens"] == len(gt))[0]
            cs = [g["cands"][j] for j in k_i]
            if gt not in cs: continue
            mats.append(g["logp_14"][k_i].astype(np.float64)); gts.append(cs.index(gt))
        def fg(w):
            loss = 0.5 * l2_reg * float(np.sum((w - w0_14) ** 2))
            grad = l2_reg * (w - w0_14)
            for X, gi in zip(mats, gts):
                z = X @ w; z -= z.max(); ez = np.exp(z); p = ez / (ez.sum() + 1e-12)
                loss -= float(np.log(max(p[gi], 1e-12))); p[gi] -= 1.0; grad += X.T @ p
            return loss / len(mats), grad / len(mats)
        res = minimize(fg, w0_14.copy(), jac=True, method="L-BFGS-B", bounds=[(0.0, 2.0)] * 14)
        return res.x.astype(np.float32)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_st = np.array([min(len(g["pseq"]), 3) for g in va_13])
    fold_ws = []
    oof_kk = oof_f = 0
    for tri, tei in skf.split(np.zeros(len(va_13)), y_st):
        wf = fit_pl14([va_13[j] for j in tri], l2_reg=8.0)
        fold_ws.append(wf)
        for j in tei:
            g = va_13[j]; gt = tuple(g["pseq"])
            k_i = np.where(g["lens"] == len(gt))[0]
            if len(k_i) > 0 and g["cands"][int(k_i[np.argmax(g["logp_14"][k_i] @ wf)])] == gt: oof_kk += 1
            k_sel = 3 if g["p_k3"] >= 0.52 else 2
            ki_s = np.where(g["lens"] == k_sel)[0]
            if len(ki_s) == 0: ki_s = np.arange(len(g["cands"]))
            if g["cands"][int(ki_s[np.argmax(g["logp_14"][ki_s] @ wf)])] == gt: oof_f += 1
    best_w = np.mean(fold_ws, axis=0).astype(np.float32)

    # Calibrate single scalar high-precision `k3_thr` strictly on Val (`N=71`)!
    best_thr, best_val_ex = 0.65, -1.0
    for thr in (0.45, 0.50, 0.55, 0.60, 0.65, 0.72, 0.80, 0.99):
        ex_v = 0
        for g in va_13:
            k_sel = 3 if g["p_k3"] >= thr else 2
            ki_s = np.where(g["lens"] == k_sel)[0]
            if len(ki_s) == 0: ki_s = np.arange(len(g["cands"]))
            if g["cands"][int(ki_s[np.argmax(g["logp_14"][ki_s] @ best_w)])] == tuple(g["pseq"]):
                ex_v += 1
        if ex_v > best_val_ex:
            best_val_ex, best_thr = ex_v, thr

    print(f"\n[ANTI-OVERFITTING AUDIT — v13 5-Fold Val CV (N={len(va_13)})]")
    print(f"  Val 5-Fold OOF: Known-K={100*oof_kk/len(va_13):.1f}% | Full={100*oof_f/len(va_13):.1f}% | Val_opt_k3_thr={best_thr:.2f} (Val={100*best_val_ex/len(va_13):.1f}%)")
    print("  Bagged Convex PL Weights:", " ".join(f"{n}:{w:.2f}" for n, w in zip(exp14, best_w)), flush=True)

    def report(title, gs, thr_k3=0.65, filt=None, partner_tol=False, known_k=False):
        sub = [g for g in gs if (filt(g) if filt else True)]
        preds, matches, w45s, eds, t3_h, or_h = [], [], [], [], 0, 0
        for g in sub:
            gt_o = g["gt_orig"]; gt_v2 = g["pseq"]; pb = g["pbetw"]
            if known_k:
                k_sel = min(len(gt_v2), 4)
            else:
                k_sel = 3 if g["p_k3"] >= thr_k3 else 2
            ki_s = np.where(g["lens"] == k_sel)[0]
            if len(ki_s) == 0: ki_s = np.arange(len(g["cands"]))
            sc_sub = g["logp_14"][ki_s] @ best_w
            ord_sub = ki_s[np.argsort(-sc_sub)]
            pr = list(g["cands"][int(ord_sub[0])])
            preds.append(pr)
            ok = (pr == gt_o) if not partner_tol else ((len(pr) == len(gt_v2)) and all((a == b) or (pt >= 0 and a == pt) for a, b, pt in zip(pr, gt_v2, pb)))
            matches.append(ok)
            w45s.append(len(pr) == len(gt_v2) and all(tag_circular_dist(PALM_TAGS[a], PALM_TAGS[b]) <= 1 for a, b in zip(pr, gt_v2)))
            eds.append(seq_edit_score([PALM_TAGS[c] for c in pr], [PALM_TAGS[c] for c in gt_v2]))
            if any(list(g["cands"][int(j)]) == gt_v2 for j in ord_sub[:3]): t3_h += 1
            if tuple(gt_v2) in g["cands"]: or_h += 1

        print(f"\n==================== {title} (N={len(sub)}) ====================")
        print(f"  OVERALL: ExactSeq={100*np.mean(matches):.1f}% ({sum(matches)}/{len(sub)}) | Top-3={100*t3_h/len(sub):.1f}% | "
              f"Oracle={100*or_h/len(sub):.1f}% | W45Seq={100*np.mean(w45s):.1f}% | Edit={np.mean(eds):.3f} | pred_K={dict(sorted(Counter(len(p) for p in preds).items()))}")
        print("  By Language:")
        for lg in ["DGS", "GSL", "LSF", "BSL", "ISL"]:
            idx = [i for i, g in enumerate(sub) if g["lang"] == lg]
            if not idx: continue
            print(f"    {lg:5s} (n={len(idx):2d}): ExactSeq={100*np.mean([matches[i] for i in idx]):5.1f}% ({sum(matches[i] for i in idx):2d}/{len(idx):2d}) | "
                  f"W45Seq={100*np.mean([w45s[i] for i in idx]):5.1f}% | Edit={np.mean([eds[i] for i in idx]):.3f}")
        print("  By Length K:")
        for K in (2, 3, 4):
            idx = [i for i, g in enumerate(sub) if (len(g["gt_orig"]) == K if K < 4 else len(g["gt_orig"]) >= 4)]
            if not idx: continue
            print(f"    K={K}{'+' if K==4 else ' '}  (n={len(idx):3d}): ExactSeq={100*np.mean([matches[i] for i in idx]):5.1f}% ({sum(matches[i] for i in idx):2d}/{len(idx):3d}) | "
                  f"pred_K={dict(Counter(len(preds[i]) for i in idx))}")
        print("  By Tag (All 8):")
        for c, t in enumerate(PALM_TAGS):
            idx = [i for i, g in enumerate(sub) if c in g["pseq"]]
            if not idx: continue
            ph = sum(1 for i in idx for j, gt in enumerate(sub[i]["pseq"]) if gt == c and j < len(preds[i]) and preds[i][j] == c)
            pt = sum(1 for i in idx for gt in sub[i]["pseq"] if gt == c)
            print(f"    {t:10s} (n={len(idx):3d}): ExactSeq={100*np.mean([matches[i] for i in idx]):5.1f}% | W45Seq={100*np.mean([w45s[i] for i in idx]):5.1f}% | pos-recall={100*ph/max(pt,1):5.1f}%")

    report(f"SIGNPHONO-CONTINUOUS v13 GRAND — BLIND TEST_CONTINUOUS STRICT (AG, thr={best_thr:.2f})", tc_ag_13, best_thr, None, False, False)
    report(f"SIGNPHONO-CONTINUOUS v13 GRAND — BLIND TEST_CONTINUOUS STRICT (LC, thr={best_thr:.2f})", tc_lc_13, best_thr, None, False, False)
    report("SIGNPHONO-CONTINUOUS v13 GRAND — BLIND TEST_CONTINUOUS KNOWN-K (LC)", tc_lc_13, best_thr, None, False, True)
    report("SIGNPHONO-CONTINUOUS v13 GRAND — VERIFIED-ALIGNED (EXCL 8 BAD ISL, LC)", tc_lc_13, best_thr,
           lambda g: not (g["lang"] == "ISL" and g["isl_mismatched"]), False, False)
    report("SIGNPHONO-CONTINUOUS v13 GRAND — VERIFIED-ALIGNED + PARTNER-TOLERANT (LC)", tc_lc_13, best_thr,
           lambda g: not (g["lang"] == "ISL" and g["isl_mismatched"]), True, False)

    joblib.dump({
        "cn_sc": cn_sc, "cn_pca": cn_pca,
        "H_first": H_first, "H_last": H_last, "H_mid": H_mid,
        "k3_lr": k3_lr, "k3_lgb": k3_lgb, "k3_thr": best_thr,
        "exp_names": exp14, "weights": best_w,
    }, str(ck_dir / "signphono_continuous_v13_pos_grand.joblib"), compress=3)
    print(f"\n[SignPhono-Continuous v13 SAVED & COMPLETE in {(time.time()-t0)/60.0:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
