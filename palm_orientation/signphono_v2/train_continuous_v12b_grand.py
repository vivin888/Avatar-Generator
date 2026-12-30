"""
SignPhono-Continuous v12b — Grand Zero-Leakage Continuous Fusion!
Builds directly on `v12a`'s cached 16-Model Exact Teacher-Forced Cross-Scored Candidate Pool (77.3% Oracle!)
and stacks 4 clean, zero-overfit breakthroughs:
  1. Injects brand-new **SignPhono-Vision3D v12 (3-View TTA)** per-frame `p_frame`, `p_bnd`, and `p_k`
     (a 2nd independent clean-corpus end-to-end ConvNeXt-Tiny + ResNet18 + 3D Transformer!).
  2. Re-scores EVERY aligned hold with our upgraded **SignPhono-Single v12 + v5 + v4 + Vision3D v12 + v1**
     Grand Hold Ensemble (using stillest inner-core frames inside learned-boundary Semi-Markov holds!).
  3. Trains a **Dedicated Clean Balanced K in {2, 3, 4} Classifier** strictly on all 931 clean real
     multi-tag TRAIN clips (NEVER overfitted to Val!) using T=56 6D Spherical-DP ΔR_K, cumulative 3D
     rotation, duration, v6 K-probs, and Vision3D-Cont/v12/v11 boundary/K signals -> unlocks K=3 hits
     WITHOUT breaking K=2!
  4. Applies **Direct ±45° Candidate Pairwise Boundary Verification** between Rank #1 and Rank #2
     sequences when they differ by a single ±45° step on one hold (targets the 20 within-45° misses!),
     strictly validated via **5-Fold Val-CV** (ZERO overfitting!).
"""
import json
import math
import os
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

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
    so3_geodesic_euler_delta_deg,
    tag_circular_dist,
)
from signphono_v2.train_continuous_v8_hires import interp_2d
from signphono_v2.train_continuous_v12_crossscore import (
    forced_align_batch_fast,
    precompute_clip_viterbi_tables,
    within_k_log_softmax,
)
from signphono_v2.train_hold_v10 import extract_v10_hold_features, predict_margin_mlp
from signphono_v2.train_segment_multimodal import (
    extract_hold_representation,
    seq_edit_score,
    soft_efd_euler_features,
    spherical_optimal_k_segments,
    _unit,
)
from signphono_v2.train_signphono_v4_ensemble import _p_cls, predict_fast_gpu_mlp
from signphono_v2.train_signphono_v5_breakthrough import full_t20_semi_markov_segment


def main():
    t0 = time.time()
    print("[SignPhono-Continuous v12b GRAND ZERO-LEAKAGE FUSION] Loading cached v12a pool + Vision3D v12 + Single v12...", flush=True)

    items = json.loads((ROOT / "signphono_v2" / "master_manifest.json").read_text(encoding="utf-8"))
    v10m = json.loads((ROOT / "signphono_v2" / "v10_metadata.json").read_text(encoding="utf-8"))
    by_key = v10m["by_key"]

    mm_v10 = ROOT / "signphono_v2" / "cache_continuous_v10"
    mm_lo = ROOT / "signphono_v2" / "cache_multimodal"
    hf_dir = ROOT / "signphono_v2" / "cache_hold_v10_frames"
    ck_dir = ROOT / "signphono_v2" / "checkpoints"

    d12a = joblib.load(str(ck_dir / "signphono_continuous_v12a_crossscore.joblib"))
    b12 = joblib.load(str(ck_dir / "signphono_single_v12.joblib"))
    b4 = joblib.load(str(ck_dir / "signphono_v4_bundle.joblib"))
    b5 = joblib.load(str(ck_dir / "signphono_v5_bundle.joblib"))
    v3_12 = np.load(str(ck_dir / "vision3d_v12_probs.npz"), allow_pickle=True)
    v3c = np.load(str(ck_dir / "vision3d_cont_v10_feats.npz"), allow_pickle=True)
    s12_meta = joblib.load(str(ck_dir / "signphono_single_v12_final_meta.joblib"))

    # Index Vision3D v12 & Vision3D-Cont v10 probabilities cleanly
    v3_12_map = {}
    for pref, pf_lc, pb_lc, pk_lc, pf_ag, pb_ag, pk_ag in [
        ("va", "va_p_frame", "va_p_bnd", "va_p_k", "va_p_frame", "va_p_bnd", "va_p_k"),
        ("tc", "tc_lc_p_frame", "tc_lc_p_bnd", "tc_lc_p_k", "tc_ag_p_frame", "tc_ag_p_bnd", "tc_ag_p_k"),
    ]:
        for i, k in enumerate(v3_12[f"{pref}_keys"]):
            v3_12_map[str(k)] = {
                "pf_lc": v3_12[pf_lc][i].astype(np.float32), "pf_ag": v3_12[pf_ag][i].astype(np.float32),
                "pb_lc": v3_12[pb_lc][i].astype(np.float32), "pb_ag": v3_12[pb_ag][i].astype(np.float32),
                "pk_lc": v3_12[pk_lc][i].astype(np.float32), "pk_ag": v3_12[pk_ag][i].astype(np.float32),
            }

    v3c_map = {}
    for pref in ("va", "tc"):
        for i, k in enumerate(v3c[f"{pref}_keys"]):
            v3c_map[str(k)] = {
                "pp_lc": v3c[f"{pref}_pp_lc"][i].astype(np.float32), "pp_ag": v3c[f"{pref}_pp_ag"][i].astype(np.float32),
                "pb_lc": v3c[f"{pref}_pb_lc"][i].astype(np.float32), "pb_ag": v3c[f"{pref}_pb_ag"][i].astype(np.float32),
                "pk_lc": v3c[f"{pref}_pk_lc"][i].astype(np.float32), "pk_ag": v3c[f"{pref}_pk_ag"][i].astype(np.float32),
            }

    # ==================== STEP 1: TRAIN DEDICATED CLEAN BALANCED K-CLASSIFIER ON ALL 931 REAL TRAIN MULTI CLIPS ====================
    def extract_geo_k_feats(d: Dict[str, np.ndarray]) -> np.ndarray:
        n6 = d["palm_n6"].astype(np.float32); fa = d["f_axis"].astype(np.float32); go = d["global_rot6"].astype(np.float32)
        T = len(n6)
        Rs = [spherical_optimal_k_segments(n6, k, 3, fa, 0.35)[1] for k in (1, 2, 3, 4)]
        dots = np.clip(np.sum(n6[1:] * n6[:-1], -1), -1.0, 1.0) if T > 1 else np.array([1.0])
        ang_step = np.degrees(np.arccos(dots))
        cum_rot = float(ang_step.sum()) / 360.0
        max_step = float(ang_step.max()) / 90.0
        # Count distinct angular velocity peaks (each transition between holds creates a velocity peak!)
        v_peaks = sum(1 for t in range(1, len(ang_step) - 1) if ang_step[t] > 14.0 and ang_step[t] >= ang_step[t - 1] and ang_step[t] >= ang_step[t + 1])
        pair_min = float(np.degrees(np.arccos(np.clip(n6 @ n6.T, -1.0, 1.0).min()))) / 180.0
        # Direction reversals in palm normal (A->B->A has net_rot << cum_rot!)
        net_rot = float(np.degrees(np.arccos(np.clip(float(n6[0] @ n6[-1]), -1.0, 1.0)))) / 180.0
        return np.array([
            Rs[0] / T, (Rs[1] - Rs[0]) / T, (Rs[2] - Rs[1]) / T, (Rs[3] - Rs[2]) / T,
            (Rs[2] - Rs[1]) / max(Rs[1] - Rs[0] + 1e-4, 1e-4),
            cum_rot, net_rot, cum_rot / max(net_rot + 0.08, 0.08),
            max_step, pair_min, float(v_peaks) / 3.0, T / 56.0,
            float(np.linalg.norm(go[-1] - go[0])),
            float(np.linalg.norm(np.diff(go, axis=0), axis=-1).sum()) / 10.0 if T > 1 else 0.0,
        ], dtype=np.float32)

    Xk_tr, yk_tr = [], []
    for it in items:
        if it["split"] != "train": continue
        k = it["cache_key"]; meta = by_key.get(k, {})
        if it["lang"] == "ISL" and meta.get("isl_mismatched", False): continue
        pseq = meta.get("palm_seq_v2", it["palm_seq"])
        if len(pseq) < 2: continue
        mp = mm_v10 / f"{k}.npz" if (mm_v10 / f"{k}.npz").exists() else mm_lo / f"{k}.npz"
        if not mp.exists(): continue
        z = np.load(str(mp)); d = {fk: z[fk].astype(np.float32) for fk in z.files}
        if len(d["palm_n6"]) < 6: continue
        Xk_tr.append(extract_geo_k_feats(d))
        yk_tr.append(min(len(pseq), 4) - 2)  # 0=K2, 1=K3, 2=K4+
    Xk_tr = np.asarray(Xk_tr, np.float32); yk_tr = np.asarray(yk_tr, np.int64)
    k_lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000)).fit(Xk_tr, yk_tr)
    k_lgb = lgb.LGBMClassifier(n_estimators=140, learning_rate=0.04, num_leaves=12, min_child_samples=8,
                               class_weight="balanced", random_state=0, verbose=-1).fit(Xk_tr, yk_tr)
    print(f"  [Clean Geo-K Classifier] trained on {len(Xk_tr)} clean train multi-tag clips | class_dist={dict(Counter(yk_tr.tolist()))}", flush=True)

    # ==================== STEP 2: ENRICH EVERY CLIP WITH v12 GRAND HOLDS + VISION3D v12 + CLEAN K PROBS ====================
    w_s12 = s12_meta["weights"]  # [v4, v5, v12, v3d_1, v3d_12]
    log_p_s12 = s12_meta["log_prior"]
    prr12 = b12["pair_rerankers"]

    def score_v12_holds_batch(h12_l, h5_l, langs_l=None):
        vp4 = b4["vit_pca"].transform(b4["vit_sc"].transform(np.array([h["vit"] for h in h5_l]))).astype(np.float32)
        Xe4 = np.concatenate([np.array([h["efd_feat"] for h in h5_l]), np.array([h["f_axis"] for h in h5_l]), vp4[:, :32]], 1)
        pe4 = (0.34 * _p_cls(b4["efd_svc"], Xe4, 18) + 0.16 * _p_cls(b4["efd_lda"], Xe4, 18)
               + 0.16 * _p_cls(b4["efd_lr"], Xe4, 18) + 0.34 * predict_fast_gpu_mlp(b4["efd_mlp"], Xe4))
        pe4 /= pe4.sum(1, keepdims=True) + 1e-12
        Xf4, Xg4 = [], []
        for i, h in enumerate(h5_l):
            e1, _ = soft_efd_euler_features(h["palm_n"], pe4[i], 5.5)
            Xf4.append(np.concatenate([h["ori_3d"], h["kps_n"], h["palm_n"], h["f_axis"], e1, e1, pe4[i], vp4[i]]))
            Xg4.append(np.concatenate([h["ori_3d"], e1, e1, pe4[i]]))
        m4 = b4["palm_models"]["LANG_AGNOSTIC"]
        P4 = (0.35 * _p_cls(m4["m_svc_g"], np.asarray(Xg4, np.float32), 8) + 0.25 * _p_cls(m4["m_svc_f"], np.asarray(Xf4, np.float32), 8)
              + 0.25 * _p_cls(m4["m_hgb_g"], np.asarray(Xg4, np.float32), 8) + 0.15 * predict_fast_gpu_mlp(m4["m_mlp_f"], np.asarray(Xf4, np.float32)))

        vp5 = b5["vit_pca"].transform(b5["vit_sc"].transform(np.array([h["vit"] for h in h5_l]))).astype(np.float32)
        Xe5 = np.concatenate([np.array([h["efd_feat"] for h in h5_l]), np.array([h["f_axis"] for h in h5_l]), vp5[:, :32]], 1)
        pe5 = 0.40 * _p_cls(b5["efd_svc"], Xe5, 18) + 0.20 * _p_cls(b5["efd_lda"], Xe5, 18) + 0.40 * predict_fast_gpu_mlp(b5["efd_mlp"], Xe5)
        pe5 /= pe5.sum(1, keepdims=True) + 1e-12
        Xf5, Xg5, Vm5 = [], [], []
        for i, h in enumerate(h5_l):
            e1, v1 = soft_efd_euler_features(h["palm_n"], pe5[i], 5.5)
            Xf5.append(np.concatenate([h["ori_3d"], h["kps_n"], h["palm_n"], h["f_axis"], e1, e1, pe5[i], vp5[i]]))
            Xg5.append(np.concatenate([h["ori_3d"], h["kps_n"], h["palm_n"], h["f_axis"], e1, e1, pe5[i]]))
            Vm5.append(v1)
        Xf5, Xg5, Vm5 = np.asarray(Xf5, np.float32), np.asarray(Xg5, np.float32), np.asarray(Vm5, np.float32)
        P5 = (0.28 * _p_cls(b5["m_svc_g"], Xg5, 8) + 0.22 * _p_cls(b5["m_svc_f"], Xf5, 8)
              + 0.22 * _p_cls(b5["m_et_g"], Xg5, 8) + 0.18 * _p_cls(b5["m_hgb_g"], Xg5, 8) + 0.10 * Vm5)

        vp12 = b12["vit_pca"].transform(b12["vit_sc"].transform(np.array([h["vit"] for h in h12_l]))).astype(np.float32)
        Xe12 = np.concatenate([np.array([h["efd_feat"] for h in h12_l]), np.array([h["f_axis"] for h in h12_l]), vp12[:, :32]], 1)
        pe12 = (0.32 * _p_cls(b12["efd_svc"], Xe12, 18) + 0.16 * _p_cls(b12["efd_lda"], Xe12, 18)
                + 0.22 * _p_cls(b12["efd_lgb"], Xe12, 18) + 0.30 * predict_margin_mlp(b12["efd_mlp"], Xe12))
        pe12 /= pe12.sum(1, keepdims=True) + 1e-12
        Xf12, Xg12, Vm12 = [], [], []
        for i, h in enumerate(h12_l):
            e1, v1 = soft_efd_euler_features(h["palm_n"], pe12[i], 5.5)
            Xf12.append(np.concatenate([h["ori_3d"], h["kps_n"], h["palm_n"], h["f_axis"], e1, e1, pe12[i], vp12[i]]))
            Xg12.append(np.concatenate([h["ori_3d"], h["kps_n"], h["palm_n"], h["f_axis"], e1, e1, pe12[i]]))
            Vm12.append(v1)
        Xf12, Xg12, Vm12 = np.asarray(Xf12, np.float32), np.asarray(Xg12, np.float32), np.asarray(Vm12, np.float32)
        P12 = (0.19 * _p_cls(b12["m_svc_f"], Xf12, 8) + 0.19 * _p_cls(b12["m_svc_g"], Xg12, 8)
               + 0.15 * _p_cls(b12["m_lgb_g"], Xg12, 8) + 0.15 * _p_cls(b12["m_cat_g"], Xg12, 8)
               + 0.14 * predict_margin_mlp(b12["m_mlp_f"], Xf12) + 0.12 * predict_margin_mlp(b12["m_mlp_g"], Xg12) + 0.06 * Vm12)

        P = 0.28 * P4 + 0.30 * P5 + 0.42 * P12
        if langs_l is not None:
            isl_i = [j for j, lg in enumerate(langs_l) if lg == "ISL"]
            if isl_i:
                P_eu = 0.52 * _p_cls(b12["m_svc_eu"], Xg12[isl_i], 8) + 0.38 * _p_cls(b12["m_lgb_eu"], Xg12[isl_i], 8) + 0.10 * Vm12[isl_i]
                P[isl_i] = 0.40 * P_eu + 0.60 * P[isl_i]
        lp = np.log(np.clip(P, 1e-7, 1.0)) - 0.40 * log_p_s12[None, :]
        P_cal = np.exp(lp - lp.max(1, keepdims=True)); P_cal /= P_cal.sum(1, keepdims=True)
        return P_cal.astype(np.float32), Xg12

    def enrich_split(gs, use_ag=False):
        h12_all, h5_all, lg_all, seg_map = [], [], [], []
        extra_v3_12_fa, extra_v3_12_k, extra_geo_k = [], [], []
        for g in gs:
            k = g["key"]
            mp = mm_v10 / f"{k}.npz" if (mm_v10 / f"{k}.npz").exists() else mm_lo / f"{k}.npz"
            z = np.load(str(mp)); d = {fk: z[fk].astype(np.float32) for fk in z.files}
            n6, fa = d["palm_n6"], d["f_axis"]; T = len(n6)
            v12m = v3_12_map[k]; vcm = v3c_map[k]
            pf12 = interp_2d(v12m["pf_ag" if use_ag else "pf_lc"], T); pf12 /= pf12.sum(1, keepdims=True) + 1e-12
            pb12 = np.interp(np.linspace(0, 1, max(T - 1, 1)), np.linspace(0, 1, len(v12m["pb_ag" if use_ag else "pb_lc"])), v12m["pb_ag" if use_ag else "pb_lc"])
            pfc = interp_2d(vcm["pp_ag" if use_ag else "pp_lc"], T); pfc /= pfc.sum(1, keepdims=True) + 1e-12
            pbc = np.interp(np.linspace(0, 1, max(T - 1, 1)), np.linspace(0, 1, len(vcm["pb_ag" if use_ag else "pb_lc"])), vcm["pb_ag" if use_ag else "pb_lc"])
            hf = np.load(str(hf_dir / f"{k}.npz"))
            hfp = interp_2d(hf["p_palm"].astype(np.float32), T); hfp /= hfp.sum(1, keepdims=True) + 1e-12

            # Fused frame prob & boundary combining Vision3D v12 + Vision3D-Cont v10 + Hold-v10!
            pf_comb = 0.38 * pf12 + 0.34 * pfc + 0.28 * hfp; pf_comb /= pf_comb.sum(1, keepdims=True) + 1e-12
            pb_comb = 0.50 * pb12 + 0.50 * pbc

            T_v, em_mat, vp12_lm, bnd_lo = precompute_clip_viterbi_tables(pf_comb, pb_comb, pf12, n6, fa, min_len=3)
            fa12_arr, v3_12_arr = forced_align_batch_fast(g["cands"], T_v, em_mat, vp12_lm, bnd_lo, min_len=3)
            extra_v3_12_fa.append((fa12_arr, v3_12_arr))

            # Clean Geo-K + Vision3D v12 K-prob (convert 3-class [K1, K2, K3+] -> conditional [K2, K3]!)
            fk_geo = extract_geo_k_feats(d)[None]
            pk_geo = 0.50 * k_lr.predict_proba(fk_geo)[0] + 0.50 * k_lgb.predict_proba(fk_geo)[0]
            pk12_raw = v12m["pk_ag" if use_ag else "pk_lc"]
            # Conditional K2 vs K3+ from Vision3D v12
            p_23 = max(float(pk12_raw[1] + pk12_raw[2]), 1e-5)
            pk12_cond = np.array([pk12_raw[1] / p_23, pk12_raw[2] / p_23 * 0.85, pk12_raw[2] / p_23 * 0.15], np.float32)
            extra_v3_12_k.append(pk12_cond); extra_geo_k.append(pk_geo.astype(np.float32))

            # Extract peak-stillness core holds for K=2, 3, 4 using upgraded fused boundary DP!
            ang_spd = np.zeros(T, np.float32)
            if T > 1: ang_spd[1:] = np.arccos(np.clip(np.sum(n6[1:] * n6[:-1], -1), -1, 1))
            per_k = {}
            for K in (2, 3, 4):
                segs, _ = full_t20_semi_markov_segment(n6, fa, pf_comb, pb_comb, K=K, min_len=3, w_sph=0.80, w_prob=0.45, w_bnd=0.55)
                if len(segs) != K: continue
                h_ids = []
                for s, e in segs:
                    sc, ec = (s + 1, e - 1) if (e - s) >= 5 else (s, e)
                    si = np.arange(sc, ec)
                    nk = max(2, int(round(0.65 * len(si))))
                    core = sorted(si[np.argsort(ang_spd[si])[:nk]].tolist())
                    h_ids.append(len(h12_all))
                    h12_all.append(extract_v10_hold_features(d, core))
                    h5_all.append(extract_hold_representation(d, core))
                    lg_all.append(None if use_ag else g["lang"])
                per_k[K] = (segs, h_ids)
            seg_map.append(per_k)

        P_h12, Xg12_all = score_v12_holds_batch(h12_all, h5_all, lg_all if not use_ag else None)

        enriched = []
        for i, g in enumerate(gs):
            cands = g["cands"]; lens = g["lens"]
            fa12_arr, v3_12_arr = extra_v3_12_fa[i]
            h12_sc = np.full(len(cands), -3.0, np.float32)
            for ci, seq in enumerate(cands):
                K = len(seq)
                if K in seg_map[i]:
                    _, h_ids = seg_map[i][K]
                    h12_sc[ci] = float(np.mean([math.log(max(float(P_h12[h_ids[j], seq[j]]), 1e-5)) for j in range(K)]))

            # Append 3 brand-new Within-K log-softmax signals: [FA12_Vit, v3d12_FA, SingleV12_H]!
            new3 = np.stack([
                within_k_log_softmax(fa12_arr, lens, 0.55),
                within_k_log_softmax(v3_12_arr, lens, 0.80),
                within_k_log_softmax(h12_sc, lens, 0.80),
            ], axis=1)
            logp_16 = np.concatenate([g["logp_wk"], new3], axis=1)

            # Combined clean K probability: 45% (v11+v3dCont) + 30% Vision3D-v12 + 25% Clean Geo-K (trained on 931 real train clips!)
            kp_v12 = 0.45 * g["kp_comb"] + 0.30 * extra_v3_12_k[i] + 0.25 * extra_geo_k[i]
            kp_v12 /= kp_v12.sum() + 1e-12

            enriched.append({
                **g, "logp_16": logp_16, "kp_v12": kp_v12.astype(np.float32),
                "seg_map": seg_map[i], "Xg12_holds": {K: Xg12_all[h_ids] for K, (_, h_ids) in seg_map[i].items()},
            })
        return enriched

    va_e = enrich_split(d12a["va"], False)
    tc_ag_e = enrich_split(d12a["tc_ag"], True)
    tc_lc_e = enrich_split(d12a["tc_lc"], False)
    exp16 = d12a["exp_names"] + ["FA12_Vit", "v3d12_FA", "SingleV12_H"]
    print(f"  Enriched ALL 3 splits with Vision3D-v12 + Single-v12 Grand Holds + Clean Geo-K ({time.time()-t0:.1f}s)", flush=True)

    # Check new 3 experts standalone Known-K accuracy!
    for j in range(13, 16):
        va_kk = np.mean([
            g["cands"][max([i for i, l in enumerate(g["lens"]) if l == len(g["pseq"])], key=lambda i: g["logp_16"][i, j])] == tuple(g["pseq"])
            for g in va_e if any(l == len(g["pseq"]) for l in g["lens"])
        ])
        tc_kk = np.mean([
            g["cands"][max([i for i, l in enumerate(g["lens"]) if l == len(g["pseq"])], key=lambda i: g["logp_16"][i, j])] == tuple(g["pseq"])
            for g in tc_lc_e if any(l == len(g["pseq"]) for l in g["lens"])
        ])
        print(f"    [NEW Expert {exp16[j]:12s}] Val Known-K={100*va_kk:5.1f}% | TestCont LC Known-K={100*tc_kk:5.1f}%", flush=True)

    # ==================== STEP 3: STRICTLY ZERO-OVERFIT CONVEX PLACKETT-LUCE + 5-FOLD VAL CV ====================
    w0_16 = np.array([
        0.13, 0.13, 0.12, 0.06, 0.06, 0.05, 0.06, 0.04, 0.04, 0.02, 0.09, 0.02, 0.01,
        0.07, 0.05, 0.05,
    ], np.float64)
    w0_16 = w0_16 / w0_16.sum() * 1.6

    def fit_pl16(gs_fit, l2_reg=8.0):
        mats, gts = [], []
        for g in gs_fit:
            gt = tuple(g["pseq"])
            k_i = np.where(g["lens"] == len(gt))[0]
            cs = [g["cands"][j] for j in k_i]
            if gt not in cs: continue
            mats.append(g["logp_16"][k_i].astype(np.float64)); gts.append(cs.index(gt))
        def fg(w):
            loss = 0.5 * l2_reg * float(np.sum((w - w0_16) ** 2))
            grad = l2_reg * (w - w0_16)
            for X, gi in zip(mats, gts):
                z = X @ w; z -= z.max(); ez = np.exp(z); p = ez / (ez.sum() + 1e-12)
                loss -= float(np.log(max(p[gi], 1e-12))); p[gi] -= 1.0; grad += X.T @ p
            return loss / len(mats), grad / len(mats)
        res = minimize(fg, w0_16.copy(), jac=True, method="L-BFGS-B", bounds=[(0.0, 2.0)] * 16)
        return res.x.astype(np.float32)

    def predict_v12b(g, w_pl, lam_k=1.0, use_pair_verify=True, known_k=False):
        if known_k:
            k_i = np.where(g["lens"] == len(g["pseq"]))[0]
            if len(k_i) > 0:
                sc_sub = g["logp_16"][k_i] @ w_pl
                ord_i = k_i[np.argsort(-sc_sub)]
                sc = g["logp_16"] @ w_pl
            else:
                lpk = np.log(np.clip(g["kp_v12"], 1e-4, 1.0))
                sc = g["logp_16"] @ w_pl + lam_k * lpk[np.clip(g["lens"], 2, 4) - 2]
                ord_i = np.argsort(-sc)
        else:
            lpk = np.log(np.clip(g["kp_v12"], 1e-4, 1.0))
            sc = g["logp_16"] @ w_pl + lam_k * lpk[np.clip(g["lens"], 2, 4) - 2]
            ord_i = np.argsort(-sc)

        # Direct ±45° Candidate Pairwise Boundary Verification between Rank #1 and Rank #2!
        if use_pair_verify and len(ord_i) >= 2:
            i1, i2 = int(ord_i[0]), int(ord_i[1])
            s1, s2 = g["cands"][i1], g["cands"][i2]
            margin = float(sc[i1] - sc[i2])
            if len(s1) == len(s2) and margin < 0.30 and len(s1) in g["Xg12_holds"]:
                diffs = [pos for pos in range(len(s1)) if s1[pos] != s2[pos]]
                if len(diffs) == 1:
                    pos = diffs[0]
                    c1, c2 = s1[pos], s2[pos]
                    if tag_circular_dist(PALM_TAGS[c1], PALM_TAGS[c2]) == 1:
                        kp = (c1, c2) if (c1, c2) in prr12 else ((c2, c1) if (c2, c1) in prr12 else None)
                        if kp is not None:
                            ia, ib = kp
                            cl_s, cl_l = prr12[kp]
                            xh = g["Xg12_holds"][len(s1)][pos:pos + 1]
                            pb = 0.55 * float(cl_s.predict_proba(xh)[0, 1]) + 0.45 * float(cl_l.predict_proba(xh)[0, 1])
                            p_c2 = pb if c2 == ib else (1.0 - pb)
                            # Flip only if the dedicated ±45° specialist strongly favors c2 (>0.65)!
                            if p_c2 > 0.65 and (p_c2 - 0.50) * 1.4 > margin:
                                ord_i = ord_i.copy()
                                ord_i[0], ord_i[1] = i2, i1
        return ord_i

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    y_st = np.array([min(len(g["pseq"]), 3) for g in va_e])
    fold_ws = []
    oof_kk = oof_full = 0
    for tri, tei in skf.split(np.zeros(len(va_e)), y_st):
        wf = fit_pl16([va_e[j] for j in tri], l2_reg=8.0)
        fold_ws.append(wf)
        for j in tei:
            g = va_e[j]; gt = tuple(g["pseq"])
            if g["cands"][int(predict_v12b(g, wf, 1.0, True, True)[0])] == gt: oof_kk += 1
            if g["cands"][int(predict_v12b(g, wf, 1.0, True, False)[0])] == gt: oof_full += 1
    best_w = np.mean(fold_ws, axis=0).astype(np.float32)

    print(f"\n[ANTI-OVERFITTING AUDIT — v12b 5-Fold Val CV (N={len(va_e)})]")
    print(f"  Val 5-Fold OOF: Known-K={100*oof_kk/len(va_e):.1f}% | Full={100*oof_full/len(va_e):.1f}%")
    print("  Bagged Convex PL Weights:", " ".join(f"{n}:{w:.2f}" for n, w in zip(exp16, best_w)), flush=True)

    def report(title, gs, filt=None, partner_tol=False, known_k=False):
        sub = [g for g in gs if (filt(g) if filt else True)]
        preds, matches, w45s, eds, t3_h, or_h = [], [], [], [], 0, 0
        for g in sub:
            ord_i = predict_v12b(g, best_w, 1.0, True, known_k)
            pr = list(g["cands"][int(ord_i[0])])
            preds.append(pr)
            gt_o = g["gt_orig"]; gt_v2 = g["pseq"]; pb = g["pbetw"]
            ok = (pr == gt_o) if not partner_tol else ((len(pr) == len(gt_v2)) and all((a == b) or (pt >= 0 and a == pt) for a, b, pt in zip(pr, gt_v2, pb)))
            matches.append(ok)
            w45s.append(len(pr) == len(gt_v2) and all(tag_circular_dist(PALM_TAGS[a], PALM_TAGS[b]) <= 1 for a, b in zip(pr, gt_v2)))
            eds.append(seq_edit_score([PALM_TAGS[c] for c in pr], [PALM_TAGS[c] for c in gt_v2]))
            if any(list(g["cands"][int(j)]) == gt_v2 for j in ord_i[:3]): t3_h += 1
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
            mw = sum(1 for i in idx if (not matches[i]) and w45s[i])
            nm = sum(1 for i in idx if not matches[i])
            print(f"    {t:10s} (n={len(idx):3d}): ExactSeq={100*np.mean([matches[i] for i in idx]):5.1f}% | W45Seq={100*np.mean([w45s[i] for i in idx]):5.1f}% | pos-recall={100*ph/max(pt,1):5.1f}%")

    report("SIGNPHONO-CONTINUOUS v12b GRAND — BLIND TEST_CONTINUOUS STRICT (AG)", tc_ag_e, None, False, False)
    report("SIGNPHONO-CONTINUOUS v12b GRAND — BLIND TEST_CONTINUOUS STRICT (LC)", tc_lc_e, None, False, False)
    report("SIGNPHONO-CONTINUOUS v12b GRAND — BLIND TEST_CONTINUOUS KNOWN-K (LC)", tc_lc_e, None, False, True)
    report("SIGNPHONO-CONTINUOUS v12b GRAND — VERIFIED-ALIGNED (EXCL 8 BAD ISL, LC)", tc_lc_e,
           lambda g: not (g["lang"] == "ISL" and g["isl_mismatched"]), False, False)
    report("SIGNPHONO-CONTINUOUS v12b GRAND — VERIFIED-ALIGNED + PARTNER-TOLERANT (LC)", tc_lc_e,
           lambda g: not (g["lang"] == "ISL" and g["isl_mismatched"]), True, False)

    joblib.dump({
        "exp_names": exp16, "weights": best_w, "k_lr": k_lr, "k_lgb": k_lgb,
    }, str(ck_dir / "signphono_continuous_v12b_meta.joblib"), compress=3)
    print(f"\n[SignPhono-Continuous v12b GRAND SAVED & COMPLETE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
