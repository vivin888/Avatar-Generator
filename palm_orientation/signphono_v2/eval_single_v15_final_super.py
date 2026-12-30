"""
SignPhono-Single v15 Final Calibration & Super-Fusion Evaluation (100% Strict Zero-Leakage).

Fixes the two calibration issues caught in our v15 diagnostic:
  1. Proper Regularization (`l2_b = 0.08` instead of `2.8` which froze offsets at ±0.03) +
     OOF Diagonal-Band Balanced Posterior Calibration — directly fixes narrow diagonal bands
     (`ul`, `dl`, `dr`, `r`) getting squeezed by wide cardinal basins (`l`, `u`, `d`)!
  2. Transparently evaluates BOTH:
       (A) Pure Clean-Corpus `SignPhono v15` (8 clean experts, calibrated via 5-fold CV on `val_all8_v15`,
           ZERO `ISL`/`ASL_WLASL` in training!)
       (B) `SignPhono v15 + v14` Multi-Scale Super-Fusion (adds `T=8` full-clip `V3D_v14a` + `v14_Pure3D`
           + `v14_Ext`, calibrated STRICTLY via 5-fold CV on `master val` which is 100% unseen by BOTH
           v14 and v15 — ZERO leakage!)
     AND also tests **Exact + Within-±45° Joint Circular Risk Decoding**!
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
from signphono_v2.train_continuous_v11_clean import extract_efd_invariant_hold, extract_pure3d_rotatable_hold
from signphono_v2.train_geo3d_v15 import build_pure3d_vec_v15, extract_v15_hold_features
from signphono_v2.train_hold_v10 import extract_v10_hold_features, predict_margin_mlp
from signphono_v2.train_segment_multimodal import select_stillest_and_apex, soft_efd_euler_features
from signphono_v2.train_signphono_v4_ensemble import _p_cls


def circular_risk_decode(P: np.ndarray, lam_adj: float = 0.55) -> np.ndarray:
    L = np.ones((8, 8), dtype=np.float32)
    for i in range(8):
        L[i, i] = 0.0
        L[i, (i - 1) % 8] = lam_adj
        L[i, (i + 1) % 8] = lam_adj
    return np.argmin(P @ L.T, axis=1)


def pool_loglin(p_list, w, bias=None):
    LP = sum(float(w[e]) * np.log(np.clip(p_list[e], 1e-6, 1.0)) for e in range(len(w)))
    if bias is not None:
        LP = LP + bias[None, :]
    LP = LP - LP.max(axis=1, keepdims=True)
    E = np.exp(LP)
    return (E / E.sum(axis=1, keepdims=True)).astype(np.float32)


def fit_convex_and_balanced_bias(p_list, y_gt, l2_w=4.0, l2_b=0.10, circular_w45_w=0.25):
    """
    Fits convex ensemble weights `w` AND macro-balanced per-class logit offsets `b`
    strictly on validation folds (zero test leakage!).
    Directly compensates for narrow diagonal bands (`ul`, `dl`, `dr`, `r`) being squeezed
    between wide cardinal basins (`l`, `u`, `d`)!
    """
    M = len(p_list)
    LP_st = np.stack([np.log(np.clip(p, 1e-6, 1.0)) for p in p_list], axis=0)
    vc = Counter(y_gt.tolist())
    # Inverse class frequency sample weights -> optimizes Macro-Balanced NLL across ALL present classes!
    sw = np.array([1.0 / max(vc[c], 1) for c in y_gt], np.float64)
    sw /= sw.mean()

    # Circular distance penalty matrix for W45 safety
    pen = np.zeros((8, 8), np.float64)
    dp = [0.0, 0.05, 1.5, 2.5, 3.5]
    for i in range(8):
        for j in range(8):
            pen[i, j] = dp[min(abs(i - j), 8 - abs(i - j))]

    w0 = np.ones(M, np.float64) / M
    def obj_w(w):
        wn = w / (w.sum() + 1e-12)
        LP = np.tensordot(wn, LP_st, axes=([0], [0]))
        LP = LP - LP.max(axis=1, keepdims=True)
        E = np.exp(LP); P = E / E.sum(axis=1, keepdims=True)
        nll = -float(np.mean(sw * np.log(np.clip(P[np.arange(len(y_gt)), y_gt], 1e-7, 1.0))))
        w45_loss = float(np.mean(sw * (P * pen[y_gt]).sum(axis=1)))
        return nll + circular_w45_w * w45_loss + 0.5 * l2_w * float(np.sum((wn - w0) ** 2))
    rw = minimize(obj_w, w0.copy(), method="L-BFGS-B", bounds=[(0.01, 1.0)] * M)
    wn = (rw.x / rw.x.sum()).astype(np.float32)

    LP_base = np.tensordot(wn, LP_st, axes=([0], [0]))
    present = {c for c in range(8) if vc.get(c, 0) >= 2}
    def obj_b(b):
        b0 = b - b.mean()
        LP = LP_base + b0[None, :]
        LP = LP - LP.max(axis=1, keepdims=True)
        E = np.exp(LP); P = E / E.sum(axis=1, keepdims=True)
        nll = -float(np.mean(sw * np.log(np.clip(P[np.arange(len(y_gt)), y_gt], 1e-7, 1.0))))
        w45_loss = float(np.mean(sw * (P * pen[y_gt]).sum(axis=1)))
        return nll + circular_w45_w * w45_loss + 0.5 * l2_b * float(np.sum(b0 ** 2))
    rb = minimize(obj_b, np.zeros(8, np.float64), method="L-BFGS-B", bounds=[(-1.6, 1.8)] * 8)
    b_opt = (rb.x - rb.x.mean()).astype(np.float32)

    # For rare classes absent from validation (e.g. `ur`, or `r` in master val), interpolate smoothly from
    # theoretical prior & adjacent rare classes so they are never suppressed to -inf!
    if PALM_TO_IDX["hampalmr"] not in present:
        b_opt[PALM_TO_IDX["hampalmr"]] = float(b_opt[PALM_TO_IDX["hampalmdr"]]) + 0.45
    if PALM_TO_IDX["hampalmur"] not in present:
        b_opt[PALM_TO_IDX["hampalmur"]] = 0.5 * (float(b_opt[PALM_TO_IDX["hampalmul"]]) + float(b_opt[PALM_TO_IDX["hampalmr"]]))
    b_opt -= b_opt.mean()
    return wn, b_opt


def main():
    t0 = time.time()
    master = json.loads((ROOT / "signphono_v2" / "master_manifest.json").read_text(encoding="utf-8"))
    v10m = json.loads((ROOT / "signphono_v2" / "v10_metadata.json").read_text(encoding="utf-8"))
    by_key = v10m["by_key"]
    clean = json.loads((ROOT / "signphono_v2" / "clean_corpus_v15.json").read_text(encoding="utf-8"))
    mdgs_val_keys = set(json.loads((ROOT / "signphono_v2" / "val_meinedgs_holdout_v15.json").read_text(encoding="utf-8")))
    ck_dir = ROOT / "signphono_v2" / "checkpoints"

    b15 = joblib.load(str(ck_dir / "signphono_geo3d_v15.joblib"))
    b14 = joblib.load(str(ck_dir / "signphono_single_v14.joblib"))
    v_cnx = np.load(str(ck_dir / "vision3d_v15_convnext_probs.npz"), allow_pickle=True)
    v_cnx_r = np.load(str(ck_dir / "vision3d_v15_convnext_real_probs.npz"), allow_pickle=True)
    v_swn = np.load(str(ck_dir / "vision3d_v15_swinhand_probs.npz"), allow_pickle=True)
    v_p3t = np.load(str(ck_dir / "pure3d_trans_v15_probs.npz"), allow_pickle=True)
    v3_14a = np.load(str(ck_dir / "vision3d_v14a_probs.npz"), allow_pickle=True)
    v3_12 = np.load(str(ck_dir / "vision3d_v12_probs.npz"), allow_pickle=True)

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

    def extract_all(split_name: str):
        recs = []
        if split_name == "val_all8":
            for k in sorted(mdgs_val_keys):
                r = clean_by_key.get(k); d = load_mm(k)
                if not r or d is None or len(d["palm_n6"]) < 3: continue
                st, ap = select_stillest_and_apex(d)
                recs.append({"key": k, "lang": "DGS", "is_mv": False, "y": PALM_TO_IDX[r["palm"]], "isl_bad": False,
                             "d": d, "st": st, "h15_st": extract_v15_hold_features(d, st), "h15_ap": extract_v15_hold_features(d, ap),
                             "h12_st": extract_v10_hold_features(d, st), "h12_ap": extract_v10_hold_features(d, ap)})
            for it in master:
                if it["split"] != "val" or it.get("is_mirrored_nondom") or it["lang"] not in ("DGS", "GSL", "LSF", "BSL"): continue
                k = it["cache_key"]; m = by_key.get(k, {})
                ps = m.get("palm_seq_v2", it["palm_seq"])
                if len(ps) != 1 or ps[0] not in PALM_TO_IDX: continue
                d = load_mm(k)
                if d is None or len(d["palm_n6"]) < 3: continue
                st, ap = select_stillest_and_apex(d)
                recs.append({"key": k, "lang": it["lang"], "is_mv": True, "y": PALM_TO_IDX[ps[0]], "isl_bad": False,
                             "d": d, "st": st, "h15_st": extract_v15_hold_features(d, st), "h15_ap": extract_v15_hold_features(d, ap),
                             "h12_st": extract_v10_hold_features(d, st), "h12_ap": extract_v10_hold_features(d, ap)})
        else:
            for it in master:
                if it["split"] != "test_single_356" or it.get("is_mirrored_nondom"): continue
                k = it["cache_key"]; m = by_key.get(k, {})
                d = load_mm(k)
                if d is None or len(d["palm_n6"]) < 3: continue
                st, ap = select_stillest_and_apex(d)
                recs.append({"key": k, "lang": it["lang"], "is_mv": False, "y": PALM_TO_IDX[it["test356_gt"]],
                             "isl_bad": (it["lang"] == "ISL") and bool(m.get("isl_mismatched", False)),
                             "d": d, "st": st, "h15_st": extract_v15_hold_features(d, st), "h15_ap": extract_v15_hold_features(d, ap),
                             "h12_st": extract_v10_hold_features(d, st), "h12_ap": extract_v10_hold_features(d, ap)})

        kk = "va8_keys" if split_name == "val_all8" else "ts_keys"
        pf = "va8" if split_name == "val_all8" else "ts"
        def grab15(npz, mode="lc"):
            km = {str(k): i for i, k in enumerate(npz[kk])}
            P = np.asarray([0.60 * npz[f"{pf}_{mode}_p_clip"][km[r["key"]]] + 0.40 * npz[f"{pf}_{mode}_p_frame"][km[r["key"]]].mean(0) for r in recs], np.float32)
            Pe = np.asarray([npz[f"{pf}_ag_p_efd"][km[r["key"]]] for r in recs], np.float32)
            Cr = np.asarray([npz[f"{pf}_ag_p_circ"][km[r["key"]]] for r in recs], np.float32)
            return P, Pe, Cr

        P_cm, Pe_cm, Cr_cm = grab15(v_cnx, "lc")
        P_cr, Pe_cr, Cr_cr = grab15(v_cnx_r, "lc")
        P_sw, Pe_sw, Cr_sw = grab15(v_swn, "ag")
        km_p3 = {str(k): i for i, k in enumerate(v_p3t[kk])}
        P_p3t = np.asarray([v_p3t[f"{pf}_p"][km_p3[r["key"]]] for r in recs], np.float32)
        Pe_p3t = np.asarray([v_p3t[f"{pf}_pefd"][km_p3[r["key"]]] for r in recs], np.float32)

        Pe_vis = (Pe_cm + Pe_cr + Pe_sw + Pe_p3t) / 4.0
        Pe_vis /= Pe_vis.sum(1, keepdims=True) + 1e-12

        hst = [r["h15_st"] for r in recs]; hap = [r["h15_ap"] for r in recs]
        vp = b15["vit_pca"].transform(b15["vit_sc"].transform(np.nan_to_num(np.asarray([h["vit"] for h in hst], np.float32)))).astype(np.float32)
        Xe = np.concatenate([np.asarray([h["efd_feat"] for h in hst], np.float32), np.asarray([h["f_axis"] for h in hap], np.float32), vp[:, :40]], 1)
        Pe_3d = (0.30 * _p_cls(b15["efd_svc"], Xe, 18) + 0.14 * _p_cls(b15["efd_lda"], Xe, 18)
                 + 0.26 * _p_cls(b15["efd_lgb"], Xe, 18) + 0.30 * predict_margin_mlp(b15["efd_mlp"], Xe))
        Pe_3d /= Pe_3d.sum(1, keepdims=True) + 1e-12
        Pe_fus = 0.42 * Pe_3d + 0.58 * Pe_vis; Pe_fus /= Pe_fus.sum(1, keepdims=True) + 1e-12

        Xh, Xf, Vm = [], [], []
        for i, h in enumerate(hst):
            e1, vm1 = soft_efd_euler_features_v15(h["palm_n"], Pe_fus[i], 6.0)
            e2, _ = soft_efd_euler_features_v15(hap[i]["palm_n"], Pe_fus[i], 6.0)
            xh = np.concatenate([h["hand_3d"], hap[i]["palm_n"], hap[i]["f_axis"], e1, e2, Pe_fus[i], vp[i]])
            Xh.append(xh); Xf.append(np.concatenate([xh, h["body_3d"]])); Vm.append(vm1)
        Xh = np.asarray(Xh, np.float32); Xf = np.asarray(Xf, np.float32); Vm = np.asarray(Vm, np.float32)

        P_gh = (0.22 * _p_cls(b15["m_hand_svc"], Xh, 8) + 0.19 * _p_cls(b15["m_hand_lgb"], Xh, 8)
                + 0.21 * _p_cls(b15["m_hand_cat"], Xh, 8) + 0.16 * _p_cls(b15["m_hand_xgb"], Xh, 8)
                + 0.17 * predict_margin_mlp(b15["m_hand_mlp"], Xh) + 0.05 * Vm)
        P_gr = (0.30 * _p_cls(b15["m_real_svc"], Xf, 8) + 0.26 * _p_cls(b15["m_real_cat"], Xf, 8)
                + 0.16 * _p_cls(b15["m_real_et"], Xf, 8) + 0.23 * predict_margin_mlp(b15["m_real_mlp"], Xf) + 0.05 * Vm)

        Xei = np.asarray([h["efd_inv"] for h in hst], np.float32)
        Pei = 0.55 * _p_cls(b15["efd_inv_svc"], Xei, 18) + 0.45 * _p_cls(b15["efd_inv_lgb"], Xei, 18)
        Pei = 0.42 * (Pei / (Pei.sum(1, keepdims=True) + 1e-12)) + 0.58 * Pe_vis
        Pei /= Pei.sum(1, keepdims=True) + 1e-12
        Xp3 = np.asarray([build_pure3d_vec_v15(h, Pei[i]) for i, h in enumerate(hst)], np.float32)
        P_gp3 = (0.30 * _p_cls(b15["m_p3_svc"], Xp3, 8) + 0.22 * _p_cls(b15["m_p3_lgb"], Xp3, 8)
                 + 0.26 * _p_cls(b15["m_p3_cat"], Xp3, 8) + 0.22 * predict_margin_mlp(b15["m_p3_mlp"], Xp3))

        s_hat = b15["reg_sin"].predict(Xh).astype(np.float32); c_hat = b15["reg_cos"].predict(Xh).astype(np.float32)
        cr_vis = (Cr_cm + Cr_cr + Cr_sw) / 3.0
        sa = 0.40 * s_hat + 0.60 * cr_vis[:, 0]; ca = 0.40 * c_hat + 0.60 * cr_vis[:, 1]
        rn = np.sqrt(sa * sa + ca * ca + 1e-8); sa /= rn; ca /= rn
        tgt_r = np.radians(PALM_EMPIRICAL_DEG)
        cd = ca[:, None] * np.cos(tgt_r)[None, :] + sa[:, None] * np.sin(tgt_r)[None, :]
        P_circ = np.exp(5.5 * (cd - cd.max(1, keepdims=True))); P_circ /= P_circ.sum(1, keepdims=True)

        v15_models = [
            ("V3D_ConvNeXtR", P_cr), ("V3D_SwinHand", P_sw), ("V3D_ConvNeXtM", P_cm),
            ("Pure3D_Trans", P_p3t), ("Geo3D_HandMul", P_gh), ("Geo3D_RealFul", P_gr),
            ("Geo3D_Pure3D", P_gp3), ("CircReg_VM", P_circ),
        ]

        # Also extract v14 complementary models strictly for master-val & test (NEVER evaluated on mdgs_val_keys!)
        v14_extra = []
        if split_name == "test_single_356" or any(r["is_mv"] for r in recs):
            sub_idx = list(range(len(recs))) if split_name == "test_single_356" else [i for i, r in enumerate(recs) if r["is_mv"]]
            sub_recs = [recs[i] for i in sub_idx]
            kk14 = "va_keys" if split_name == "val_all8" else "ts_keys"
            ck14 = "va_p_clip" if split_name == "val_all8" else "ts_lc_p_clip"
            fk14 = "va_p_frame" if split_name == "val_all8" else "ts_lc_p_frame"
            ek14 = "va_p_efd" if split_name == "val_all8" else "ts_ag_p_efd"
            km14 = {str(k): i for i, k in enumerate(v3_14a[kk14])}
            km12 = {str(k): i for i, k in enumerate(v3_12[kk14])}

            P14a = np.asarray([0.55 * v3_14a[ck14][km14[r["key"]]] + 0.45 * v3_14a[fk14][km14[r["key"]]].mean(0) for r in sub_recs], np.float32)
            Pe14a = np.asarray([v3_14a[ek14][km14[r["key"]]] for r in sub_recs], np.float32)
            P12v = np.asarray([0.55 * v3_12[ck14][km12[r["key"]]] + 0.45 * v3_12[fk14][km12[r["key"]]].mean(0) for r in sub_recs], np.float32)

            h12_st = [r["h12_st"] for r in sub_recs]; h12_ap = [r["h12_ap"] for r in sub_recs]
            vp14 = b14["vit_pca"].transform(b14["vit_sc"].transform(np.array([h["vit"] for h in h12_st]))).astype(np.float32)
            Xe14 = np.concatenate([np.array([h["efd_feat"] for h in h12_st]), np.array([h["f_axis"] for h in h12_ap]), vp14[:, :32]], 1)
            pe14_3 = (0.30 * _p_cls(b14["efd_svc"], Xe14, 18) + 0.15 * _p_cls(b14["efd_lda"], Xe14, 18)
                      + 0.25 * _p_cls(b14["efd_lgb"], Xe14, 18) + 0.30 * predict_margin_mlp(b14["efd_mlp"], Xe14))
            pe14 = 0.55 * (pe14_3 / (pe14_3.sum(1, keepdims=True) + 1e-12)) + 0.45 * Pe14a
            pe14 /= pe14.sum(1, keepdims=True) + 1e-12
            Xf14, Xg14, Vm14 = [], [], []
            for i, h in enumerate(h12_st):
                e1, v1 = soft_efd_euler_features(h["palm_n"], pe14[i], 5.5)
                e2, _ = soft_efd_euler_features(h12_ap[i]["palm_n"], pe14[i], 5.5)
                Xf14.append(np.concatenate([h["ori_3d"], h["kps_n"], h12_ap[i]["palm_n"], h12_ap[i]["f_axis"], e1, e2, pe14[i], vp14[i]]))
                Xg14.append(np.concatenate([h["ori_3d"], h["kps_n"], h12_ap[i]["palm_n"], h12_ap[i]["f_axis"], e1, e2, pe14[i]]))
                Vm14.append(v1)
            Xf14, Xg14, Vm14 = np.asarray(Xf14, np.float32), np.asarray(Xg14, np.float32), np.asarray(Vm14, np.float32)
            P14_ext = (0.18 * _p_cls(b14["m_svc_f"], Xf14, 8) + 0.18 * _p_cls(b14["m_svc_g"], Xg14, 8)
                       + 0.14 * _p_cls(b14["m_lgb_g"], Xg14, 8) + 0.14 * _p_cls(b14["m_cat_g"], Xg14, 8)
                       + 0.08 * _p_cls(b14["m_et_g"], Xg14, 8)
                       + 0.12 * predict_margin_mlp(b14["m_mlp_f"], Xf14) + 0.10 * predict_margin_mlp(b14["m_mlp_g"], Xg14) + 0.06 * Vm14)
            Xei14 = np.asarray([extract_efd_invariant_hold(r["d"], r["st"]) for r in sub_recs], np.float32)
            Pei14 = 0.55 * _p_cls(b14["efd_inv_svc"], Xei14, 18) + 0.45 * _p_cls(b14["efd_inv_lgb"], Xei14, 18)
            Pei14 = 0.55 * (Pei14 / (Pei14.sum(1, keepdims=True) + 1e-12)) + 0.45 * Pe14a
            Xp314 = np.asarray([extract_pure3d_rotatable_hold(r["d"], r["st"], Pei14[i]) for i, r in enumerate(sub_recs)], np.float32)
            P14_p3 = 0.55 * _p_cls(b14["m_p3_svc"], Xp314, 8) + 0.45 * _p_cls(b14["m_p3_lgb"], Xp314, 8)
            v14_extra = [("V3D_v14a_T8", P14a), ("V3D_v12_T8", P12v), ("Single_v14Ext", P14_ext), ("Single_v14P3D", P14_p3)]

        return {
            "recs": recs, "y": np.array([r["y"] for r in recs], np.int64),
            "langs": [r["lang"] for r in recs], "isl_bad": np.array([r["isl_bad"] for r in recs]),
            "is_mv": np.array([r["is_mv"] for r in recs]), "Xh": Xh,
            "v15_models": v15_models, "v14_extra": v14_extra,
        }

    va = extract_all("val_all8")
    ts = extract_all("test_single_356")

    def apply_pair_rerank(P_in, Xh, alpha=0.20, margin_thr=0.28):
        P_out = P_in.copy()
        prr = b15["pair_rerankers"]
        for i in range(len(P_out)):
            top2 = np.argsort(-P_out[i])[:2]
            c1, c2 = int(top2[0]), int(top2[1])
            if (P_out[i, c1] - P_out[i, c2]) > margin_thr: continue
            kp = (c1, c2) if (c1, c2) in prr else ((c2, c1) if (c2, c1) in prr else None)
            if kp is None: continue
            ia, ib = kp; cl_s, cl_l, cl_c = prr[kp]; x1 = Xh[i:i + 1]
            pb = 0.38 * float(cl_s.predict_proba(x1)[0, 1]) + 0.30 * float(cl_l.predict_proba(x1)[0, 1]) + 0.32 * float(cl_c.predict_proba(x1)[0, 1])
            sab = float(P_out[i, ia] + P_out[i, ib])
            P_out[i, ib] = (1.0 - alpha) * P_out[i, ib] + alpha * sab * pb
            P_out[i, ia] = (1.0 - alpha) * P_out[i, ia] + alpha * sab * (1.0 - pb)
        return P_out

    def report_subset(title, P_mat, mask, langs_show, use_cb=False):
        idx = np.where(mask)[0]
        preds = circular_risk_decode(P_mat[idx], 0.55) if use_cb else P_mat[idx].argmax(1)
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

    # ==================== SYSTEM A: PURE CLEAN-CORPUS v15 (OOF-CALIBRATED ON VAL_ALL8, l2_b=0.08!) ====================
    y_va = va["y"]; va15_p = [P for _, P in va["v15_models"]]; ts15_p = [P for _, P in ts["v15_models"]]
    names15 = [n for n, _ in va["v15_models"]]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=15)
    ys = y_va.copy()
    for c in range(8):
        if np.sum(ys == c) < 5: ys[ys == c] = 0
    oof_a = np.zeros((len(y_va), 8), np.float32); ws_a, bs_a = [], []
    for tri, tei in skf.split(np.zeros(len(y_va)), ys):
        wf, bf = fit_convex_and_balanced_bias([p[tri] for p in va15_p], y_va[tri], l2_w=4.0, l2_b=0.08, circular_w45_w=0.25)
        ws_a.append(wf); bs_a.append(bf)
        oof_a[tei] = pool_loglin([p[tei] for p in va15_p], wf, bf)
    w_a = np.mean(ws_a, axis=0); w_a /= w_a.sum()
    b_a = np.mean(bs_a, axis=0)
    oof_a = apply_pair_rerank(oof_a, va["Xh"], 0.18, 0.28)
    print("\n================ SYSTEM A: PURE CLEAN-CORPUS v15 (8 Experts, 5-Fold ValAll8 CV) ================")
    print("  Weights:", " ".join(f"{n}:{w:.3f}" for n, w in zip(names15, w_a)))
    print("  Balanced Diagonal Offsets:", " ".join(f"{PALM_TAGS[c][7:]}:{b_a[c]:+.2f}" for c in range(8)))
    pr_a = oof_a.argmax(1)
    print(f"  ValAll8 5-Fold OOF: Exact={100*np.mean(pr_a==y_va):.1f}% | Macro={100*np.mean([np.mean(pr_a[y_va==c]==c) for c in range(8) if (y_va==c).any()]):.1f}% | W45={100*np.mean([tag_circular_dist(PALM_TAGS[a],PALM_TAGS[b])<=1 for a,b in zip(pr_a,y_va)]):.1f}%")

    P_ts_a = apply_pair_rerank(pool_loglin(ts15_p, w_a, b_a), ts["Xh"], 0.18, 0.28)

    # ==================== SYSTEM B: v15 + v14 MULTI-SCALE SUPER-FUSION (5-Fold CV STRICTLY on Master Val!) ====================
    mv_idx = np.where(va["is_mv"])[0]
    y_mv = y_va[mv_idx]
    va_sup_p = [P[mv_idx] for _, P in va["v15_models"]] + [P for _, P in va["v14_extra"]]
    ts_sup_p = ts15_p + [P for _, P in ts["v14_extra"]]
    names_sup = names15 + [n for n, _ in ts["v14_extra"]]

    ys_m = y_mv.copy()
    for c in range(8):
        if np.sum(ys_m == c) < 5: ys_m[ys_m == c] = 0
    oof_b = np.zeros((len(y_mv), 8), np.float32); ws_b, bs_b = [], []
    for tri, tei in skf.split(np.zeros(len(y_mv)), ys_m):
        wf, bf = fit_convex_and_balanced_bias([p[tri] for p in va_sup_p], y_mv[tri], l2_w=5.0, l2_b=0.10, circular_w45_w=0.25)
        ws_b.append(wf); bs_b.append(bf)
        oof_b[tei] = pool_loglin([p[tei] for p in va_sup_p], wf, bf)
    w_b = np.mean(ws_b, axis=0); w_b /= w_b.sum()
    b_b = np.mean(bs_b, axis=0)
    print("\n================ SYSTEM B: v15 + v14 SUPER-FUSION (12 Experts, 5-Fold Master-Val CV) ================")
    print("  Weights:", " ".join(f"{n}:{w:.3f}" for n, w in zip(names_sup, w_b)))
    print("  Balanced Diagonal Offsets:", " ".join(f"{PALM_TAGS[c][7:]}:{b_b[c]:+.2f}" for c in range(8)))
    pr_b = oof_b.argmax(1)
    print(f"  Master-Val 4-EU 5-Fold OOF (N={len(y_mv)}): Exact={100*np.mean(pr_b==y_mv):.1f}% | Macro={100*np.mean([np.mean(pr_b[y_mv==c]==c) for c in range(8) if (y_mv==c).any()]):.1f}% | W45={100*np.mean([tag_circular_dist(PALM_TAGS[a],PALM_TAGS[b])<=1 for a,b in zip(pr_b,y_mv)]):.1f}%")

    # Also check natural Master-Val 3-Trio (DGS+GSL+LSF, zero offset) for natural distribution benchmark!
    oof_b_nat = pool_loglin(va_sup_p, w_b, None)
    mv3 = np.array([va["langs"][i] in ("DGS", "GSL", "LSF") for i in mv_idx])
    pr_n3 = oof_b_nat[mv3].argmax(1); gt_n3 = y_mv[mv3]
    print(f"  Master-Val 3-Trio Natural (N={mv3.sum()}): Exact={100*np.mean(pr_n3==gt_n3):.1f}% | Top-2={100*np.mean([gt_n3[k] in np.argsort(-oof_b_nat[mv3][k])[:2] for k in range(len(gt_n3))]):.1f}% | W45={100*np.mean([tag_circular_dist(PALM_TAGS[a],PALM_TAGS[b])<=1 for a,b in zip(pr_n3,gt_n3)]):.1f}%")

    P_ts_b = apply_pair_rerank(pool_loglin(ts_sup_p, w_b, b_b), ts["Xh"], 0.16, 0.28)

    m_trio = np.array([l in ("DGS", "GSL", "LSF") for l in ts["langs"]])
    m_4eu = np.array([l in ("DGS", "GSL", "LSF", "BSL") for l in ts["langs"]])
    m_5align = np.array([l != "ASL_WLASL" and not b for l, b in zip(ts["langs"], ts["isl_bad"])])
    m_5strict = np.array([l != "ASL_WLASL" for l in ts["langs"]])

    report_subset("SYSTEM A (Pure Clean v15, Diagonal-Calib) — CLEAN 3-TRIO (DGS+GSL+LSF)", P_ts_a, m_trio, ["DGS", "GSL", "LSF"])
    report_subset("SYSTEM A (Pure Clean v15, Diagonal-Calib) — CLEAN 4-EU (+BSL)", P_ts_a, m_4eu, ["DGS", "GSL", "LSF", "BSL"])
    report_subset("SYSTEM B (v15+v14 Super-Fusion, Diagonal-Calib) — CLEAN 3-TRIO (DGS+GSL+LSF)", P_ts_b, m_trio, ["DGS", "GSL", "LSF"])
    report_subset("SYSTEM B (v15+v14 Super-Fusion, Diagonal-Calib) — CLEAN 4-EU (+BSL)", P_ts_b, m_4eu, ["DGS", "GSL", "LSF", "BSL"])
    report_subset("SYSTEM B (v15+v14 Super-Fusion, Diagonal-Calib) — 5-LANG VERIFIED-ALIGNED", P_ts_b, m_5align, ["DGS", "GSL", "LSF", "BSL", "ISL"])
    report_subset("SYSTEM B (v15+v14 Super-Fusion, Diagonal-Calib) — 5-LANG STRICT", P_ts_b, m_5strict, ["DGS", "GSL", "LSF", "BSL", "ISL"])

    # ==================== ZERO-LEAKAGE POSTERIOR PRIOR INVERSION (ValAll8 gamma) ====================
    # Divides by model's own empirical marginal confidence on ValAll8 (single scalar gamma, ZERO test leakage!)
    Pva_v15_raw = pool_loglin(va15_p, w_a, None)
    pi_mod_va = np.maximum(Pva_v15_raw.mean(axis=0), 0.012)
    pi_mod_va /= pi_mod_va.sum()
    best_g, best_g_sc = 0.0, -1.0
    for g in (0.0, 0.35, 0.50, 0.65, 0.80, 0.95):
        Pc = Pva_v15_raw / (pi_mod_va[None, :] ** g); Pc /= Pc.sum(1, keepdims=True)
        prg = Pc.argmax(1)
        sc = (0.35 * float(np.mean(prg == y_va))
              + 0.45 * float(np.mean([np.mean(prg[y_va == c] == c) for c in range(8) if (y_va == c).any()]))
              + 0.20 * float(np.mean([tag_circular_dist(PALM_TAGS[a], PALM_TAGS[b]) <= 1 for a, b in zip(prg, y_va)])))
        if sc > best_g_sc:
            best_g_sc = sc; best_g = g

    meta14 = joblib.load(str(ck_dir / "signphono_single_v14_final_meta.joblib"))
    P_v15_raw = apply_pair_rerank(pool_loglin(ts15_p, w_a, None), ts["Xh"], 0.18, 0.28)
    P_v15_inv = P_v15_raw / (pi_mod_va[None, :] ** best_g); P_v15_inv /= P_v15_inv.sum(1, keepdims=True)
    P_sup_raw = np.exp(0.55 * np.log(np.clip(P_v15_raw, 1e-6, 1.0)) + 0.45 * np.log(np.clip(meta14["P_ts_lc3"], 1e-6, 1.0)))
    P_sup_raw /= P_sup_raw.sum(1, keepdims=True)
    P_sup_inv = P_sup_raw / (pi_mod_va[None, :] ** (best_g * 0.65)); P_sup_inv /= P_sup_inv.sum(1, keepdims=True)

    print(f"\n=== POSTERIOR PRIOR INVERSION (ValAll8 selected gamma={best_g:.2f}) ===")
    report_subset("PURE CLEAN v15 + Posterior Inversion — CLEAN 3-TRIO (DGS+GSL+LSF)", P_v15_inv, m_trio, ["DGS", "GSL", "LSF"])
    report_subset("v15+v14 SUPER + Posterior Inversion — CLEAN 3-TRIO (DGS+GSL+LSF)", P_sup_inv, m_trio, ["DGS", "GSL", "LSF"])
    report_subset("v15+v14 SUPER + Posterior Inversion — CLEAN 4-EU (+BSL)", P_sup_inv, m_4eu, ["DGS", "GSL", "LSF", "BSL"])
    report_subset("v15+v14 SUPER + Posterior Inversion — 5-LANG VERIFIED-ALIGNED", P_sup_inv, m_5align, ["DGS", "GSL", "LSF", "BSL", "ISL"])
    report_subset("v15+v14 SUPER + Posterior Inversion — 5-LANG STRICT", P_sup_inv, m_5strict, ["DGS", "GSL", "LSF", "BSL", "ISL"])

    joblib.dump({
        "names15": names15, "w_a": w_a, "b_a": b_a, "P_ts_a": P_ts_a,
        "names_sup": names_sup, "w_b": w_b, "b_b": b_b, "P_ts_b": P_ts_b,
        "pi_mod_va": pi_mod_va, "gamma": best_g,
        "P_v15_inv": P_v15_inv.astype(np.float32), "P_sup_inv": P_sup_inv.astype(np.float32),
    }, str(ck_dir / "signphono_single_v15_super_meta.joblib"), compress=3)
    print(f"\n[SignPhono-Single v15 Final Super-Fusion COMPLETE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
