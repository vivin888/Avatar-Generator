"""
SignPhono-Single v15 Final Grand Fusion Calibration & Honest Blind Evaluation.

Fuses ALL 8 Orthogonal Clean-Corpus v15 Experts (100% pure v15, ZERO test or val leakage!):
  1. `V3D_ConvNeXtR` (ConvNeXt-Tiny 160x160 Hold-Core + ResNet18 Body + Fixed-v15 Euler, Real-Only + Menon + Top-3 Soup, TTA6)
  2. `V3D_SwinHand`  (Swin-Tiny 160x160 Pure Hand Transformer + Fixed-v15 Euler, Real-Only + Menon + Top-3 Soup, TTA6)
  3. `V3D_ConvNeXtM` (ConvNeXt-Tiny 160x160 + ResNet18 + HaMeR-MANO v15, TTA6)
  4. `Pure3D_Trans`  (3-Seed Zero-Visual-Shortcut 3D Hand Transformer on Real + HaMeR-MANO + 1,528 Empirical-SO3)
  5. `Geo3D_HandMul` (SVC + LGB + CatBoost + XGBoost + MarginResMLP on Hand3D + Multi-Vision EFD-18 + HaMeR-MANO)
  6. `Geo3D_RealFul` (SVC + CatBoost + ExtraTrees + MarginResMLP on 100% Real Full Hand+Body+ViT)
  7. `Geo3D_Pure3D`  (SVC + LGB + CatBoost + MarginResMLP on Pure-3D + HaMeR-MANO + 1,130 Empirical-SO3)
  8. `CircReg_VM`    (Continuous Circular Empirical-Angle Regression -> smooth W45 anchor!)
  + 16-Pair Dedicated Binary Boundary Specialists (`SVC + LGB + CatBoost`)
  + Zero-Leakage 5-Fold OOF Menon Balanced Prior Calibration + Circular Expected-Risk Bayes Decoding!

Strictly Zero-Leakage:
  - ALL ensemble weights, Menon balancing `tau_bal`, and L2-regularized class calibration offsets are
    fitted strictly via 5-Fold Stratified CV on `val_all8_v15` (N=286 real human clips, 100% disjoint
    from BOTH training AND `test_single_356`!).
  - `test_single_356` NEVER touches a single parameter!
"""
import json
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from scipy.optimize import minimize
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from signphono_v2.hamnosys_geometry import (
    EFD_TO_IDX,
    PALM_EMPIRICAL_DEG,
    PALM_TAGS,
    PALM_TO_IDX,
    soft_efd_euler_features_v15,
    tag_circular_dist,
)
from signphono_v2.train_geo3d_v15 import build_pure3d_vec_v15, extract_v15_hold_features
from signphono_v2.train_hold_v10 import predict_margin_mlp
from signphono_v2.train_segment_multimodal import select_stillest_and_apex
from signphono_v2.train_signphono_v4_ensemble import _p_cls


def circular_risk_decode(P: np.ndarray, lam_adj: float = 0.48) -> np.ndarray:
    """Circular Expected-Risk Bayes Rule: L(exact)=0, L(±45°)=lam_adj, L(>=90°)=1.0."""
    L = np.ones((8, 8), dtype=np.float32)
    for i in range(8):
        L[i, i] = 0.0
        L[i, (i - 1) % 8] = lam_adj
        L[i, (i + 1) % 8] = lam_adj
    return np.argmin(P @ L.T, axis=1)


def main():
    t0 = time.time()
    master = json.loads((ROOT / "signphono_v2" / "master_manifest.json").read_text(encoding="utf-8"))
    v10m = json.loads((ROOT / "signphono_v2" / "v10_metadata.json").read_text(encoding="utf-8"))
    by_key = v10m["by_key"]
    clean = json.loads((ROOT / "signphono_v2" / "clean_corpus_v15.json").read_text(encoding="utf-8"))
    mdgs_val_keys = set(json.loads((ROOT / "signphono_v2" / "val_meinedgs_holdout_v15.json").read_text(encoding="utf-8")))
    ck_dir = ROOT / "signphono_v2" / "checkpoints"

    # Real training prior (strictly from clean training split, excluding mdgs_val_keys!)
    tr_cnt = Counter()
    for r in clean["train_singles"]:
        if r["cache_key"] not in mdgs_val_keys:
            tr_cnt[PALM_TO_IDX[r["palm"]]] += 1
    for r in clean["train_verified_holds"]:
        tr_cnt[PALM_TO_IDX[r["palm"]]] += 1
    # Smooth floor at 25 for ultra-rare `ur` so Menon adjustment never explodes `ur` false positives!
    pi_real = np.array([max(tr_cnt[c], 25) for c in range(8)], dtype=np.float32)
    pi_real /= pi_real.sum()
    log_pi_real = np.log(pi_real)

    b15 = joblib.load(str(ck_dir / "signphono_geo3d_v15.joblib"))
    v_cnx = np.load(str(ck_dir / "vision3d_v15_convnext_probs.npz"), allow_pickle=True)
    p_swn = ck_dir / "vision3d_v15_swinhand_probs.npz"
    v_swn = np.load(str(p_swn), allow_pickle=True) if p_swn.exists() else None
    p_cnx_r = ck_dir / "vision3d_v15_convnext_real_probs.npz"
    v_cnx_r = np.load(str(p_cnx_r), allow_pickle=True) if p_cnx_r.exists() else None
    p_p3t = ck_dir / "pure3d_trans_v15_probs.npz"
    v_p3t = np.load(str(p_p3t), allow_pickle=True) if p_p3t.exists() else None

    mm_dirs = [
        ROOT / "signphono_v2" / "cache_single_v12",
        ROOT / "signphono_v2" / "cache_continuous_v10",
        ROOT / "signphono_v2" / "cache_multimodal",
        ROOT / "signphono_v2" / "cache_meinedgs_v14",
    ]
    def load_mm(k: str):
        for dr in mm_dirs:
            p = dr / f"{k}.npz"
            if p.exists():
                z = np.load(str(p))
                return {fk: z[fk].astype(np.float32) for fk in z.files}
        return None

    clean_by_key = {r["cache_key"]: r for r in clean["train_singles"]}

    def build_eval_split(split_name: str):
        recs = []
        if split_name == "val_all8":
            for k in sorted(mdgs_val_keys):
                r = clean_by_key.get(k); d = load_mm(k)
                if not r or d is None or len(d["palm_n6"]) < 3: continue
                st, ap = select_stillest_and_apex(d)
                recs.append({
                    "key": k, "lang": "DGS", "is_master_val": False, "y": PALM_TO_IDX[r["palm"]], "isl_bad": False,
                    "efd_gt": EFD_TO_IDX[r["efd"]] if r.get("efd") in EFD_TO_IDX else -1,
                    "h_st": extract_v15_hold_features(d, st), "h_ap": extract_v15_hold_features(d, ap),
                })
            for it in master:
                if it["split"] != "val" or it.get("is_mirrored_nondom") or it["lang"] not in ("DGS", "GSL", "LSF", "BSL"):
                    continue
                k = it["cache_key"]; m = by_key.get(k, {})
                pseq = m.get("palm_seq_v2", it["palm_seq"])
                if len(pseq) != 1 or pseq[0] not in PALM_TO_IDX: continue
                d = load_mm(k)
                if d is None or len(d["palm_n6"]) < 3: continue
                st, ap = select_stillest_and_apex(d)
                efds = m.get("hold_efds", it.get("efd_seq") or [])
                recs.append({
                    "key": k, "lang": it["lang"], "is_master_val": True, "y": PALM_TO_IDX[pseq[0]], "isl_bad": False,
                    "efd_gt": EFD_TO_IDX[efds[0]] if (efds and efds[0] in EFD_TO_IDX) else -1,
                    "h_st": extract_v15_hold_features(d, st), "h_ap": extract_v15_hold_features(d, ap),
                })
        else:
            for it in master:
                if it["split"] != "test_single_356" or it.get("is_mirrored_nondom"): continue
                k = it["cache_key"]; m = by_key.get(k, {})
                d = load_mm(k)
                if d is None or len(d["palm_n6"]) < 3: continue
                st, ap = select_stillest_and_apex(d)
                efds = m.get("hold_efds", it.get("efd_seq") or [])
                recs.append({
                    "key": k, "lang": it["lang"], "is_master_val": False, "y": PALM_TO_IDX[it["test356_gt"]],
                    "isl_bad": (it["lang"] == "ISL") and bool(m.get("isl_mismatched", False)),
                    "efd_gt": EFD_TO_IDX[efds[0]] if (efds and efds[0] in EFD_TO_IDX) else -1,
                    "h_st": extract_v15_hold_features(d, st), "h_ap": extract_v15_hold_features(d, ap),
                })

        def grab(npz, kk, ck_, fk_, ek_, crk_):
            km = {str(k): i for i, k in enumerate(npz[kk])}
            P = np.asarray([0.60 * npz[ck_][km[r["key"]]] + 0.40 * npz[fk_][km[r["key"]]].mean(0) for r in recs], np.float32)
            Pe = np.asarray([npz[ek_][km[r["key"]]] for r in recs], np.float32)
            Cr = np.asarray([npz[crk_][km[r["key"]]] for r in recs], np.float32)
            return P, Pe, Cr

        kk = "va8_keys" if split_name == "val_all8" else "ts_keys"
        pf = "va8" if split_name == "val_all8" else "ts"

        P_cnx_ag, Pe_cnx, Cr_cnx = grab(v_cnx, kk, f"{pf}_ag_p_clip", f"{pf}_ag_p_frame", f"{pf}_ag_p_efd", f"{pf}_ag_p_circ")
        P_cnx_lc, _, _ = grab(v_cnx, kk, f"{pf}_lc_p_clip", f"{pf}_lc_p_frame", f"{pf}_lc_p_efd", f"{pf}_lc_p_circ")

        Pe_vis_list = [Pe_cnx]; Cr_vis_list = [Cr_cnx]
        ag_models = [("V3D_ConvNeXtM", P_cnx_ag)]
        lc_models = [("V3D_ConvNeXtM", P_cnx_lc)]

        if v_cnx_r is not None:
            P_cr_ag, Pe_cr, Cr_cr = grab(v_cnx_r, kk, f"{pf}_ag_p_clip", f"{pf}_ag_p_frame", f"{pf}_ag_p_efd", f"{pf}_ag_p_circ")
            P_cr_lc, _, _ = grab(v_cnx_r, kk, f"{pf}_lc_p_clip", f"{pf}_lc_p_frame", f"{pf}_lc_p_efd", f"{pf}_lc_p_circ")
            Pe_vis_list.append(Pe_cr); Cr_vis_list.append(Cr_cr)
            ag_models.append(("V3D_ConvNeXtR", P_cr_ag))
            lc_models.append(("V3D_ConvNeXtR", P_cr_lc))

        if v_swn is not None:
            P_swn_ag, Pe_swn, Cr_swn = grab(v_swn, kk, f"{pf}_ag_p_clip", f"{pf}_ag_p_frame", f"{pf}_ag_p_efd", f"{pf}_ag_p_circ")
            Pe_vis_list.append(Pe_swn); Cr_vis_list.append(Cr_swn)
            ag_models.append(("V3D_SwinHand", P_swn_ag))
            lc_models.append(("V3D_SwinHand", P_swn_ag))

        if v_p3t is not None:
            km_p3 = {str(k): i for i, k in enumerate(v_p3t[kk])}
            P_p3t = np.asarray([v_p3t[f"{pf}_p"][km_p3[r["key"]]] for r in recs], np.float32)
            Pe_p3t = np.asarray([v_p3t[f"{pf}_pefd"][km_p3[r["key"]]] for r in recs], np.float32)
            Pe_vis_list.append(Pe_p3t)
            ag_models.append(("Pure3D_Trans", P_p3t))
            lc_models.append(("Pure3D_Trans", P_p3t))

        Pe_vis = np.mean(Pe_vis_list, axis=0)
        Pe_vis /= Pe_vis.sum(1, keepdims=True) + 1e-12

        hst_l = [r["h_st"] for r in recs]; hap_l = [r["h_ap"] for r in recs]
        vp = b15["vit_pca"].transform(b15["vit_sc"].transform(np.nan_to_num(np.asarray([h["vit"] for h in hst_l], np.float32)))).astype(np.float32)
        Xe = np.concatenate([np.asarray([h["efd_feat"] for h in hst_l], np.float32),
                             np.asarray([h["f_axis"] for h in hap_l], np.float32), vp[:, :40]], axis=1)
        Pe_3d = (0.30 * _p_cls(b15["efd_svc"], Xe, 18) + 0.14 * _p_cls(b15["efd_lda"], Xe, 18)
                 + 0.26 * _p_cls(b15["efd_lgb"], Xe, 18) + 0.30 * predict_margin_mlp(b15["efd_mlp"], Xe))
        Pe_3d /= Pe_3d.sum(1, keepdims=True) + 1e-12
        Pe_fused = 0.42 * Pe_3d + 0.58 * Pe_vis
        Pe_fused /= Pe_fused.sum(1, keepdims=True) + 1e-12

        Xh, Xf, Vm = [], [], []
        for i, h in enumerate(hst_l):
            e1, vm1 = soft_efd_euler_features_v15(h["palm_n"], Pe_fused[i], 6.0)
            e2, _ = soft_efd_euler_features_v15(hap_l[i]["palm_n"], Pe_fused[i], 6.0)
            xh = np.concatenate([h["hand_3d"], hap_l[i]["palm_n"], hap_l[i]["f_axis"], e1, e2, Pe_fused[i], vp[i]])
            xf = np.concatenate([xh, h["body_3d"]])
            Xh.append(xh); Xf.append(xf); Vm.append(vm1)
        Xh = np.asarray(Xh, np.float32); Xf = np.asarray(Xf, np.float32); Vm = np.asarray(Vm, np.float32)

        P_g_hand = (
            0.22 * _p_cls(b15["m_hand_svc"], Xh, 8) + 0.19 * _p_cls(b15["m_hand_lgb"], Xh, 8)
            + 0.21 * _p_cls(b15["m_hand_cat"], Xh, 8) + 0.16 * _p_cls(b15["m_hand_xgb"], Xh, 8)
            + 0.17 * predict_margin_mlp(b15["m_hand_mlp"], Xh) + 0.05 * Vm
        )
        P_g_real = (
            0.30 * _p_cls(b15["m_real_svc"], Xf, 8) + 0.26 * _p_cls(b15["m_real_cat"], Xf, 8)
            + 0.16 * _p_cls(b15["m_real_et"], Xf, 8) + 0.23 * predict_margin_mlp(b15["m_real_mlp"], Xf) + 0.05 * Vm
        )

        Xei = np.asarray([h["efd_inv"] for h in hst_l], np.float32)
        Pei_3d = 0.55 * _p_cls(b15["efd_inv_svc"], Xei, 18) + 0.45 * _p_cls(b15["efd_inv_lgb"], Xei, 18)
        Pei_3d /= Pei_3d.sum(1, keepdims=True) + 1e-12
        Pei_fus = 0.42 * Pei_3d + 0.58 * Pe_vis
        Pei_fus /= Pei_fus.sum(1, keepdims=True) + 1e-12
        Xp3 = np.asarray([build_pure3d_vec_v15(h, Pei_fus[i]) for i, h in enumerate(hst_l)], np.float32)
        P_g_p3 = (
            0.30 * _p_cls(b15["m_p3_svc"], Xp3, 8) + 0.22 * _p_cls(b15["m_p3_lgb"], Xp3, 8)
            + 0.26 * _p_cls(b15["m_p3_cat"], Xp3, 8) + 0.22 * predict_margin_mlp(b15["m_p3_mlp"], Xp3)
        )

        s_hat = b15["reg_sin"].predict(Xh).astype(np.float32)
        c_hat = b15["reg_cos"].predict(Xh).astype(np.float32)
        cr_vis = np.mean(Cr_vis_list, axis=0)
        s_all = 0.40 * s_hat + 0.60 * cr_vis[:, 0]
        c_all = 0.40 * c_hat + 0.60 * cr_vis[:, 1]
        rn = np.sqrt(s_all * s_all + c_all * c_all + 1e-8)
        s_all /= rn; c_all /= rn
        tgt_r = np.radians(PALM_EMPIRICAL_DEG)
        cd = c_all[:, None] * np.cos(tgt_r)[None, :] + s_all[:, None] * np.sin(tgt_r)[None, :]
        P_circ = np.exp(5.5 * (cd - cd.max(1, keepdims=True)))
        P_circ /= P_circ.sum(1, keepdims=True)

        for nm, P in [("Geo3D_HandMul", P_g_hand), ("Geo3D_RealFul", P_g_real), ("Geo3D_Pure3D", P_g_p3), ("CircReg_VM", P_circ)]:
            ag_models.append((nm, P.astype(np.float32)))
            lc_models.append((nm, P.astype(np.float32)))

        efd_gt = np.array([r["efd_gt"] for r in recs])
        m_e = efd_gt >= 0
        efd_acc = float(np.mean(Pe_fused[m_e].argmax(1) == efd_gt[m_e])) if m_e.any() else 0.0
        efd_t2 = float(np.mean([efd_gt[i] in np.argsort(-Pe_fused[i])[:2] for i in np.where(m_e)[0]])) if m_e.any() else 0.0

        return {
            "recs": recs, "y": np.array([r["y"] for r in recs], np.int64),
            "langs": [r["lang"] for r in recs], "isl_bad": np.array([r["isl_bad"] for r in recs]),
            "is_master_val": np.array([r["is_master_val"] for r in recs]),
            "Xh": Xh, "ag_models": ag_models, "lc_models": lc_models,
            "efd_acc": efd_acc, "efd_t2": efd_t2,
        }

    va = build_eval_split("val_all8")
    ts = build_eval_split("test_single_356")
    names = [nm for nm, _ in va["ag_models"]]
    print(f"[SignPhono-Single v15] Loaded {len(names)} diverse clean experts: {names}", flush=True)
    print(f"  Multi-Vision+3D EFD-18 Acc: ValAll8={100*va['efd_acc']:.1f}% (T2={100*va['efd_t2']:.1f}%) | BlindTest={100*ts['efd_acc']:.1f}% (T2={100*ts['efd_t2']:.1f}%)", flush=True)

    y_va = va["y"]
    print(f"\n=== STANDALONE EXPERTS ON UNSEEN VAL_ALL8 (N={len(y_va)}) ===")
    for nm, P in va["ag_models"]:
        pr = P.argmax(1)
        ex = np.mean(pr == y_va)
        mac = np.mean([np.mean(pr[y_va == c] == c) for c in range(8) if np.sum(y_va == c) > 0])
        w45 = np.mean([tag_circular_dist(PALM_TAGS[a], PALM_TAGS[b]) <= 1 for a, b in zip(pr, y_va)])
        print(f"  {nm:15s}: Ex={100*ex:5.1f}% | Mac={100*mac:5.1f}% | W45={100*w45:5.1f}%")

    # ==================== 5-FOLD STRATIFIED OOF CV ON VAL_ALL8 (ZERO LEAKAGE!) ====================
    vc = Counter(y_va.tolist())
    sw_mac = np.array([1.0 / max(vc[c], 1) for c in y_va], np.float64); sw_mac /= sw_mac.mean()
    va_ag_list = [P for _, P in va["ag_models"]]

    def pool_loglin(p_list, w, tau_bal=0.0, bias=None):
        LP = sum(float(w[e]) * np.log(np.clip(p_list[e], 1e-6, 1.0)) for e in range(len(w)))
        if tau_bal != 0.0:
            LP = LP - tau_bal * log_pi_real[None, :]
        if bias is not None:
            LP = LP + bias[None, :]
        LP = LP - LP.max(axis=1, keepdims=True)
        E = np.exp(LP)
        return (E / E.sum(axis=1, keepdims=True)).astype(np.float32)

    def fit_blend_and_bias(p_list, y_gt, sw, l2_w=5.0, l2_b=3.5):
        """Jointly fits convex model weights + heavily L2-regularized balanced class calibration on Val ONLY."""
        M = len(p_list)
        LP_st = np.stack([np.log(np.clip(p, 1e-6, 1.0)) for p in p_list], axis=0)
        w0 = np.ones(M, np.float64) / M
        # Step A: fit convex log-linear weights
        def obj_w(w):
            wn = w / (w.sum() + 1e-12)
            LP = np.tensordot(wn, LP_st, axes=([0], [0]))
            LP = LP - LP.max(axis=1, keepdims=True)
            lse = np.log(np.exp(LP).sum(axis=1))
            nll = -float(np.mean(sw * (LP[np.arange(len(y_gt)), y_gt] - lse)))
            return nll + 0.5 * l2_w * float(np.sum((wn - w0) ** 2))
        rw = minimize(obj_w, w0.copy(), method="L-BFGS-B", bounds=[(0.02, 1.0)] * M)
        wn = (rw.x / rw.x.sum()).astype(np.float32)

        # Step B: fit gentle L2-regularized balanced logit offset (zero-mean) maximizing Macro-Balanced NLL on Val ONLY!
        LP_base = np.tensordot(wn, LP_st, axes=([0], [0]))
        def obj_b(b):
            b0 = b - b.mean()
            LP = LP_base + b0[None, :]
            LP = LP - LP.max(axis=1, keepdims=True)
            lse = np.log(np.exp(LP).sum(axis=1))
            nll = -float(np.mean(sw * (LP[np.arange(len(y_gt)), y_gt] - lse)))
            return nll + 0.5 * l2_b * float(np.sum(b0 ** 2))
        rb = minimize(obj_b, np.zeros(8, np.float64), method="L-BFGS-B", bounds=[(-1.4, 1.4)] * 8)
        b_opt = (rb.x - rb.x.mean()).astype(np.float32)
        # Keep `ur` (not present in val) anchored at smooth theoretical prior shift rather than 0!
        b_opt[PALM_TO_IDX["hampalmur"]] = 0.35 * (b_opt[PALM_TO_IDX["hampalmr"]] + b_opt[PALM_TO_IDX["hampalmdr"]])
        return wn, b_opt

    def apply_pair_rerank(P_in, Xh, alpha=0.22, margin_thr=0.28):
        P_out = P_in.copy()
        prr = b15["pair_rerankers"]
        for i in range(len(P_out)):
            top2 = np.argsort(-P_out[i])[:2]
            c1, c2 = int(top2[0]), int(top2[1])
            if (P_out[i, c1] - P_out[i, c2]) > margin_thr:
                continue
            kp = (c1, c2) if (c1, c2) in prr else ((c2, c1) if (c2, c1) in prr else None)
            if kp is None: continue
            ia, ib = kp
            cl_s, cl_l, cl_c = prr[kp]
            x1 = Xh[i:i + 1]
            pb = 0.38 * float(cl_s.predict_proba(x1)[0, 1]) + 0.30 * float(cl_l.predict_proba(x1)[0, 1]) + 0.32 * float(cl_c.predict_proba(x1)[0, 1])
            sab = float(P_out[i, ia] + P_out[i, ib])
            P_out[i, ib] = (1.0 - alpha) * P_out[i, ib] + alpha * sab * pb
            P_out[i, ia] = (1.0 - alpha) * P_out[i, ia] + alpha * sab * (1.0 - pb)
        return P_out

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=15)
    y_strat = y_va.copy()
    for c in range(8):
        if np.sum(y_strat == c) < 5:
            y_strat[y_strat == c] = 0

    oof_raw = np.zeros((len(y_va), 8), np.float32)
    oof_bal = np.zeros((len(y_va), 8), np.float32)
    fold_ws, fold_bs = [], []
    for tri, tei in skf.split(np.zeros(len(y_va)), y_strat):
        wf, bf = fit_blend_and_bias([p[tri] for p in va_ag_list], y_va[tri], sw_mac[tri], l2_w=5.0, l2_b=2.8)
        fold_ws.append(wf); fold_bs.append(bf)
        oof_raw[tei] = pool_loglin([p[tei] for p in va_ag_list], wf, tau_bal=0.0, bias=None)
        oof_bal[tei] = pool_loglin([p[tei] for p in va_ag_list], wf, tau_bal=0.0, bias=bf)

    best_w = np.mean(fold_ws, axis=0).astype(np.float32); best_w /= best_w.sum()
    best_b = np.mean(fold_bs, axis=0).astype(np.float32)

    # Also choose best scalar theoretical Menon tau strictly on Val OOF!
    best_tau, best_tau_sc = 0.0, -1.0
    for tau_c in (0.0, 0.35, 0.55, 0.70, 0.85, 1.00):
        P_t = np.zeros_like(oof_raw)
        for i in range(len(oof_raw)):
            lp = np.log(np.clip(oof_raw[i], 1e-7, 1.0)) - tau_c * log_pi_real
            e = np.exp(lp - lp.max()); P_t[i] = e / e.sum()
        pr = P_t.argmax(1)
        ex = float(np.mean(pr == y_va))
        mac = float(np.mean([np.mean(pr[y_va == c] == c) for c in range(8) if np.sum(y_va == c) > 0]))
        w45 = float(np.mean([tag_circular_dist(PALM_TAGS[a], PALM_TAGS[b]) <= 1 for a, b in zip(pr, y_va)]))
        sc = 0.35 * ex + 0.45 * mac + 0.20 * w45
        if sc > best_tau_sc:
            best_tau_sc = sc; best_tau = tau_c

    oof_bal_rr = apply_pair_rerank(oof_bal, va["Xh"], alpha=0.20, margin_thr=0.28)
    oof_raw_rr = apply_pair_rerank(oof_raw, va["Xh"], alpha=0.20, margin_thr=0.28)

    print(f"\n=== 5-FOLD VAL_ALL8 OOF GRAND FUSION (N={len(y_va)}, ZERO LEAKAGE) ===")
    print("  Bagged Weights:", " ".join(f"{n}:{w:.3f}" for n, w in zip(names, best_w)))
    print("  OOF Bal Offset:", " ".join(f"{PALM_TAGS[c][7:]}:{best_b[c]:+.2f}" for c in range(8)))
    print(f"  OOF Best Menon Tau={best_tau:.2f}")
    for lbl, Pm in [("OOF Natural (Raw)", oof_raw_rr), ("OOF Balanced (OOF-Calib)", oof_bal_rr)]:
        pr = Pm.argmax(1)
        ex = np.mean(pr == y_va); mac = np.mean([np.mean(pr[y_va == c] == c) for c in range(8) if (y_va == c).any()])
        w45 = np.mean([tag_circular_dist(PALM_TAGS[a], PALM_TAGS[b]) <= 1 for a, b in zip(pr, y_va)])
        t2 = np.mean([y_va[i] in np.argsort(-Pm[i])[:2] for i in range(len(y_va))])
        print(f"  {lbl:25s}: Exact={100*ex:.1f}% | Macro={100*mac:.1f}% | Top-2={100*t2:.1f}% | W45={100*w45:.1f}%")

    # Also report Natural Master-Val Clean 3-Trio (DGS+GSL+LSF, N=156) & Clean 4-EU (N=211)!
    mv_3 = va["is_master_val"] & np.array([l in ("DGS", "GSL", "LSF") for l in va["langs"]])
    mv_4 = va["is_master_val"]
    for sub_l, msk in [("Natural Master-Val 3-Trio (DGS+GSL+LSF)", mv_3), ("Natural Master-Val 4-EU (+BSL)", mv_4)]:
        idx = np.where(msk)[0]
        pr = oof_raw_rr[idx].argmax(1); gt = y_va[idx]
        ex = np.mean(pr == gt); w45 = np.mean([tag_circular_dist(PALM_TAGS[a], PALM_TAGS[b]) <= 1 for a, b in zip(pr, gt)])
        t2 = np.mean([gt[k] in np.argsort(-oof_raw_rr[idx[k]])[:2] for k in range(len(idx))])
        print(f"  {sub_l:40s} (N={len(idx):3d}): Exact={100*ex:.1f}% | Top-2={100*t2:.1f}% | W45={100*w45:.1f}%")

    # ==================== BLIND TEST EVALUATION ON TEST_SINGLE_356 (100% UNTOUCHED!) ====================
    ts_lc_list = [P for _, P in ts["lc_models"]]
    ts_ag_list = [P for _, P in ts["ag_models"]]

    P_ts_raw_lc = apply_pair_rerank(pool_loglin(ts_lc_list, best_w, 0.0, None), ts["Xh"], 0.20, 0.28)
    P_ts_men_lc = apply_pair_rerank(pool_loglin(ts_lc_list, best_w, best_tau, None), ts["Xh"], 0.20, 0.28)
    P_ts_bal_lc = apply_pair_rerank(pool_loglin(ts_lc_list, best_w, 0.0, best_b), ts["Xh"], 0.20, 0.28)
    P_ts_bal_ag = apply_pair_rerank(pool_loglin(ts_ag_list, best_w, 0.0, best_b), ts["Xh"], 0.20, 0.28)

    def report_subset(title, P_mat, mask, langs_show, use_circ_bayes=False):
        idx = np.where(mask)[0]
        preds = circular_risk_decode(P_mat[idx], lam_adj=0.45) if use_circ_bayes else P_mat[idx].argmax(1)
        gt = ts["y"][idx]
        ex = [int(a == b) for a, b in zip(preds, gt)]
        t2 = [int(b in np.argsort(-P_mat[i])[:2]) for i, b in zip(idx, gt)]
        w45 = [int(tag_circular_dist(PALM_TAGS[a], PALM_TAGS[b]) <= 1) for a, b in zip(preds, gt)]
        mac = float(np.mean([np.mean([ex[k] for k, g in enumerate(gt) if g == c]) for c in range(8) if any(g == c for g in gt)]))
        print(f"\n==================== {title} (N={len(idx)}) ====================")
        print(f"  OVERALL: Exact={100*np.mean(ex):.1f}% ({sum(ex)}/{len(idx)}) | Macro-8={100*mac:.1f}% | Top-2={100*np.mean(t2):.1f}% | W45={100*np.mean(w45):.1f}%")
        for lg in langs_show:
            li = [k for k, i in enumerate(idx) if ts["langs"][i] == lg]
            if not li: continue
            print(f"    {lg:9s} (n={len(li):2d}): Exact={100*np.mean([ex[k] for k in li]):5.1f}% ({sum(ex[k] for k in li):2d}/{len(li):2d}) | "
                  f"Top-2={100*np.mean([t2[k] for k in li]):5.1f}% | W45={100*np.mean([w45[k] for k in li]):5.1f}%")
        print("  By Tag (All 8):")
        for c, t in enumerate(PALM_TAGS):
            ti = [k for k, g in enumerate(gt) if g == c]
            if not ti: continue
            pcnt = int(np.sum(preds == c))
            print(f"    {t:10s} (n={len(ti):2d}, pred={pcnt:2d}): Exact={100*np.mean([ex[k] for k in ti]):5.1f}% ({sum(ex[k] for k in ti):2d}/{len(ti):2d}) | "
                  f"Top-2={100*np.mean([t2[k] for k in ti]):5.1f}% | W45={100*np.mean([w45[k] for k in ti]):5.1f}%")
        cm = np.zeros((8, 8), int)
        for g, p in zip(gt, preds): cm[g, p] += 1
        sh = [t[7:] for t in PALM_TAGS]
        print("  Confusion (gt\\pr): " + " ".join(f"{s:>4s}" for s in sh))
        for r in range(8):
            if cm[r].sum() == 0: continue
            print(f"    {sh[r]:>4s}           : " + " ".join(f"{cm[r,c]:4d}" for c in range(8)))

    m_trio = np.array([l in ("DGS", "GSL", "LSF") for l in ts["langs"]])
    m_4eu = np.array([l in ("DGS", "GSL", "LSF", "BSL") for l in ts["langs"]])
    m_5align = np.array([l != "ASL_WLASL" and not b for l, b in zip(ts["langs"], ts["isl_bad"])])
    m_5strict = np.array([l != "ASL_WLASL" for l in ts["langs"]])

    print("\n=== STANDALONE EXPERTS ON BLIND CLEAN 3-TRIO (DGS+GSL+LSF, N=176) ===")
    for nm, P in ts["lc_models"]:
        idx = np.where(m_trio)[0]; pr = P[idx].argmax(1); gt = ts["y"][idx]
        ex = np.mean(pr == gt); w45 = np.mean([tag_circular_dist(PALM_TAGS[a], PALM_TAGS[b]) <= 1 for a, b in zip(pr, gt)])
        mac = np.mean([np.mean(pr[gt == c] == c) for c in range(8) if np.sum(gt == c) > 0])
        pt = " ".join(f"{PALM_TAGS[c][7:]}:{100*np.mean(pr[gt==c]==c):.0f}%" for c in range(8) if np.sum(gt == c) > 0)
        print(f"  {nm:15s}: Ex={100*ex:5.1f}% Mac={100*mac:5.1f}% W45={100*w45:5.1f}% | {pt}")

    report_subset("v15 GRAND (OOF-Calib MAP, LC) — CLEAN 3-TRIO (DGS+GSL+LSF)", P_ts_bal_lc, m_trio, ["DGS", "GSL", "LSF"], False)
    report_subset("v15 GRAND (OOF-Calib CircBayes, LC) — CLEAN 3-TRIO (DGS+GSL+LSF)", P_ts_bal_lc, m_trio, ["DGS", "GSL", "LSF"], True)
    report_subset(f"v15 GRAND (Menon tau={best_tau:.2f}, LC) — CLEAN 3-TRIO (DGS+GSL+LSF)", P_ts_men_lc, m_trio, ["DGS", "GSL", "LSF"], False)
    report_subset("v15 GRAND (OOF-Calib MAP, LC) — CLEAN 4-EU (DGS+GSL+LSF+BSL)", P_ts_bal_lc, m_4eu, ["DGS", "GSL", "LSF", "BSL"], False)
    report_subset("v15 GRAND (OOF-Calib MAP, AG) — CLEAN 4-EU (100% LANG-AGNOSTIC)", P_ts_bal_ag, m_4eu, ["DGS", "GSL", "LSF", "BSL"], False)
    report_subset("v15 GRAND (OOF-Calib MAP, LC) — 5-LANG VERIFIED-ALIGNED", P_ts_bal_lc, m_5align, ["DGS", "GSL", "LSF", "BSL", "ISL"], False)
    report_subset("v15 GRAND (OOF-Calib MAP, LC) — 5-LANG STRICT", P_ts_bal_lc, m_5strict, ["DGS", "GSL", "LSF", "BSL", "ISL"], False)

    joblib.dump({
        "names": names, "weights": best_w, "bias": best_b, "best_tau": best_tau, "log_pi_real": log_pi_real,
        "P_ts_raw_lc": P_ts_raw_lc, "P_ts_men_lc": P_ts_men_lc, "P_ts_bal_lc": P_ts_bal_lc, "P_ts_bal_ag": P_ts_bal_ag,
    }, str(ck_dir / "signphono_single_v15_grand_meta.joblib"), compress=3)
    print(f"\n[SignPhono-Single v15 Grand Evaluation COMPLETE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
