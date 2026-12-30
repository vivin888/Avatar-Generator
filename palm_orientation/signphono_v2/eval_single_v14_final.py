"""
SignPhono-Single v14 Final Grand Fusion Calibration & Honest Blind Evaluation.

Fuses:
  - Vision3D v14a (+ optional v14b) [MeineDGS + Coherent 3D-MANO + Circular Within-45° Loss + 5-View TTA]
  - Vision3D v12 [3-View TTA] + Vision3D v1
  - SignPhono-Single v14 [MeineDGS + Vision3D-v14 EFD-18 Fusion + 16-Pair Boundary Rerankers]
  - SignPhono-Single v14 Pure-3D Specialist [Real + Coherent 3D-MANO + SO(3), ZERO shortcuts]
  - SignPhono-Single v12 + v5 + v4

Strictly Zero-Leakage & Zero-Overfitting:
  - Convex blend weights fitted via 5-Fold Stratified CV strictly on `val` (`N=252`).
  - Uses theoretical Bayes-optimal Menon prior adjustment (`log P - tau * log pi_train`), NEVER tuned on test!
  - Reports transparent per-language & per-tag Exact and Within-±45° accuracy across `Val`, `5-Lang Strict (N=296)`,
    `5-Lang Verified-Aligned (N=273)`, `Clean 4-EU (N=236)`, and `ALL-6 Strict (N=356)`.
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

from signphono_v2.hamnosys_geometry import PALM_TAGS, PALM_TO_IDX, tag_circular_dist
from signphono_v2.train_continuous_v11_clean import extract_efd_invariant_hold, extract_pure3d_rotatable_hold
from signphono_v2.train_hold_v10 import extract_v10_hold_features, predict_margin_mlp
from signphono_v2.train_segment_multimodal import (
    extract_hold_representation,
    select_stillest_and_apex,
    soft_efd_euler_features,
)
from signphono_v2.train_signphono_v4_ensemble import _p_cls, predict_fast_gpu_mlp

LANGS_5 = ["DGS", "GSL", "LSF", "BSL", "ISL"]
LANGS_6 = ["DGS", "GSL", "LSF", "BSL", "ISL", "ASL_WLASL"]
ASL3_IDX = [PALM_TO_IDX["hampalml"], PALM_TO_IDX["hampalmd"], PALM_TO_IDX["hampalmu"]]


def main():
    t0 = time.time()
    items = json.loads((ROOT / "signphono_v2" / "master_manifest.json").read_text(encoding="utf-8"))
    v10m = json.loads((ROOT / "signphono_v2" / "v10_metadata.json").read_text(encoding="utf-8"))
    by_key = v10m["by_key"]

    mm_s12 = ROOT / "signphono_v2" / "cache_single_v12"
    mm_v10 = ROOT / "signphono_v2" / "cache_continuous_v10"
    mm_lo = ROOT / "signphono_v2" / "cache_multimodal"
    ck_dir = ROOT / "signphono_v2" / "checkpoints"

    b4 = joblib.load(str(ck_dir / "signphono_v4_bundle.joblib"))
    b5 = joblib.load(str(ck_dir / "signphono_v5_bundle.joblib"))
    b12 = joblib.load(str(ck_dir / "signphono_single_v12.joblib"))
    b14 = joblib.load(str(ck_dir / "signphono_single_v14.joblib"))
    v3_1 = np.load(str(ck_dir / "vision3d_probs.npz"), allow_pickle=True)
    v3_12 = np.load(str(ck_dir / "vision3d_v12_probs.npz"), allow_pickle=True)
    v3_14a = np.load(str(ck_dir / "vision3d_v14a_probs.npz"), allow_pickle=True)
    p_v14b = ck_dir / "vision3d_v14b_probs.npz"
    v3_14b = np.load(str(p_v14b), allow_pickle=True) if p_v14b.exists() else None

    def load_mm(k):
        for dr in (mm_s12, mm_v10, mm_lo):
            p = dr / f"{k}.npz"
            if p.exists():
                z = np.load(str(p))
                return {fk: z[fk].astype(np.float32) for fk in z.files}
        return None

    def extract_split(sp):
        recs = []
        for it in items:
            if it["split"] != sp or it.get("is_mirrored_nondom"):
                continue
            k = it["cache_key"]; meta = by_key.get(k, {})
            pseq = meta.get("palm_seq_v2", it["palm_seq"])
            if sp == "val" and len(pseq) != 1:
                continue
            d = load_mm(k)
            if d is None or len(d["palm_n6"]) < 3:
                continue
            st, ap = select_stillest_and_apex(d)
            gt = it["test356_gt"] if sp == "test_single_356" else pseq[0]
            recs.append({
                "key": k, "lang": it["lang"], "y": PALM_TO_IDX[gt],
                "isl_bad": (it["lang"] == "ISL") and bool(meta.get("isl_mismatched", False)),
                "d": d, "st": st,
                "h5_st": extract_hold_representation(d, st), "h5_ap": extract_hold_representation(d, ap),
                "h12_st": extract_v10_hold_features(d, st), "h12_ap": extract_v10_hold_features(d, ap),
            })

        hst5, hap5 = [r["h5_st"] for r in recs], [r["h5_ap"] for r in recs]
        hst12, hap12 = [r["h12_st"] for r in recs], [r["h12_ap"] for r in recs]

        def grab_v3(npz, kk, ck, fk):
            km = {str(k): i for i, k in enumerate(npz[kk])}
            return np.asarray([0.55 * npz[ck][km[r["key"]]] + 0.45 * npz[fk][km[r["key"]]].mean(0) for r in recs], np.float32)

        def grab_efd(npz, kk, ek):
            km = {str(k): i for i, k in enumerate(npz[kk])}
            return np.asarray([npz[ek][km[r["key"]]] for r in recs], np.float32)

        if sp == "val":
            Pv3_1_ag = grab_v3(v3_1, "va_keys", "va_p_clip", "va_p_frame")
            Pv3_12_ag = grab_v3(v3_12, "va_keys", "va_p_clip", "va_p_frame")
            Pv3_14a_ag = grab_v3(v3_14a, "va_keys", "va_p_clip", "va_p_frame")
            Pv3_14_efd = grab_efd(v3_14a, "va_keys", "va_p_efd")
            Pv3_1_lc, Pv3_12_lc, Pv3_14a_lc = Pv3_1_ag, Pv3_12_ag, Pv3_14a_ag
            if v3_14b is not None:
                Pv3_14b_ag = grab_v3(v3_14b, "va_keys", "va_p_clip", "va_p_frame")
                Pv3_14b_lc = Pv3_14b_ag
                Pv3_14_efd = 0.5 * Pv3_14_efd + 0.5 * grab_efd(v3_14b, "va_keys", "va_p_efd")
        else:
            Pv3_1_ag = grab_v3(v3_1, "ts_keys", "ts_ag_p_clip", "ts_ag_p_frame")
            Pv3_1_lc = grab_v3(v3_1, "ts_keys", "ts_lc_p_clip", "ts_lc_p_frame")
            Pv3_12_ag = grab_v3(v3_12, "ts_keys", "ts_ag_p_clip", "ts_ag_p_frame")
            Pv3_12_lc = grab_v3(v3_12, "ts_keys", "ts_lc_p_clip", "ts_lc_p_frame")
            Pv3_14a_ag = grab_v3(v3_14a, "ts_keys", "ts_ag_p_clip", "ts_ag_p_frame")
            Pv3_14a_lc = grab_v3(v3_14a, "ts_keys", "ts_lc_p_clip", "ts_lc_p_frame")
            Pv3_14_efd = grab_efd(v3_14a, "ts_keys", "ts_ag_p_efd")
            if v3_14b is not None:
                Pv3_14b_ag = grab_v3(v3_14b, "ts_keys", "ts_ag_p_clip", "ts_ag_p_frame")
                Pv3_14b_lc = grab_v3(v3_14b, "ts_keys", "ts_lc_p_clip", "ts_lc_p_frame")
                Pv3_14_efd = 0.5 * Pv3_14_efd + 0.5 * grab_efd(v3_14b, "ts_keys", "ts_ag_p_efd")

        # 1. v4
        vp4 = b4["vit_pca"].transform(b4["vit_sc"].transform(np.array([h["vit"] for h in hst5]))).astype(np.float32)
        Xe4 = np.concatenate([np.array([h["efd_feat"] for h in hst5]), np.array([h["f_axis"] for h in hap5]), vp4[:, :32]], 1)
        pe4 = (0.34 * _p_cls(b4["efd_svc"], Xe4, 18) + 0.16 * _p_cls(b4["efd_lda"], Xe4, 18)
               + 0.16 * _p_cls(b4["efd_lr"], Xe4, 18) + 0.34 * predict_fast_gpu_mlp(b4["efd_mlp"], Xe4))
        pe4 /= pe4.sum(1, keepdims=True) + 1e-12
        Xf4, Xg4 = [], []
        for i, h in enumerate(hst5):
            e1, _ = soft_efd_euler_features(h["palm_n"], pe4[i], 5.5)
            e2, _ = soft_efd_euler_features(hap5[i]["palm_n"], pe4[i], 5.5)
            Xf4.append(np.concatenate([h["ori_3d"], h["kps_n"], hap5[i]["palm_n"], hap5[i]["f_axis"], e1, e2, pe4[i], vp4[i]]))
            Xg4.append(np.concatenate([h["ori_3d"], e1, e2, pe4[i]]))
        m4 = b4["palm_models"]["LANG_AGNOSTIC"]
        P4 = (0.35 * _p_cls(m4["m_svc_g"], np.asarray(Xg4, np.float32), 8) + 0.25 * _p_cls(m4["m_svc_f"], np.asarray(Xf4, np.float32), 8)
              + 0.25 * _p_cls(m4["m_hgb_g"], np.asarray(Xg4, np.float32), 8) + 0.15 * predict_fast_gpu_mlp(m4["m_mlp_f"], np.asarray(Xf4, np.float32)))

        # 2. v5
        vp5 = b5["vit_pca"].transform(b5["vit_sc"].transform(np.array([h["vit"] for h in hst5]))).astype(np.float32)
        Xe5 = np.concatenate([np.array([h["efd_feat"] for h in hst5]), np.array([h["f_axis"] for h in hap5]), vp5[:, :32]], 1)
        pe5 = 0.40 * _p_cls(b5["efd_svc"], Xe5, 18) + 0.20 * _p_cls(b5["efd_lda"], Xe5, 18) + 0.40 * predict_fast_gpu_mlp(b5["efd_mlp"], Xe5)
        pe5 /= pe5.sum(1, keepdims=True) + 1e-12
        Xf5, Xg5, Vm5 = [], [], []
        for i, h in enumerate(hst5):
            e1, v1 = soft_efd_euler_features(h["palm_n"], pe5[i], 5.5)
            e2, _ = soft_efd_euler_features(hap5[i]["palm_n"], pe5[i], 5.5)
            Xf5.append(np.concatenate([h["ori_3d"], h["kps_n"], hap5[i]["palm_n"], hap5[i]["f_axis"], e1, e2, pe5[i], vp5[i]]))
            Xg5.append(np.concatenate([h["ori_3d"], h["kps_n"], hap5[i]["palm_n"], hap5[i]["f_axis"], e1, e2, pe5[i]]))
            Vm5.append(v1)
        Xf5, Xg5, Vm5 = np.asarray(Xf5, np.float32), np.asarray(Xg5, np.float32), np.asarray(Vm5, np.float32)
        P5 = (0.28 * _p_cls(b5["m_svc_g"], Xg5, 8) + 0.22 * _p_cls(b5["m_svc_f"], Xf5, 8)
              + 0.22 * _p_cls(b5["m_et_g"], Xg5, 8) + 0.18 * _p_cls(b5["m_hgb_g"], Xg5, 8) + 0.10 * Vm5)
        P5_eu = 0.50 * _p_cls(b5["m_svc_eu"], Xg5, 8) + 0.35 * _p_cls(b5["m_hgb_eu"], Xg5, 8) + 0.15 * Vm5

        # 3. v12
        vp12 = b12["vit_pca"].transform(b12["vit_sc"].transform(np.array([h["vit"] for h in hst12]))).astype(np.float32)
        Xe12 = np.concatenate([np.array([h["efd_feat"] for h in hst12]), np.array([h["f_axis"] for h in hap12]), vp12[:, :32]], 1)
        pe12 = (0.32 * _p_cls(b12["efd_svc"], Xe12, 18) + 0.16 * _p_cls(b12["efd_lda"], Xe12, 18)
                + 0.22 * _p_cls(b12["efd_lgb"], Xe12, 18) + 0.30 * predict_margin_mlp(b12["efd_mlp"], Xe12))
        pe12 /= pe12.sum(1, keepdims=True) + 1e-12
        Xf12, Xg12, Vm12 = [], [], []
        for i, h in enumerate(hst12):
            e1, v1 = soft_efd_euler_features(h["palm_n"], pe12[i], 5.5)
            e2, _ = soft_efd_euler_features(hap12[i]["palm_n"], pe12[i], 5.5)
            Xf12.append(np.concatenate([h["ori_3d"], h["kps_n"], hap12[i]["palm_n"], hap12[i]["f_axis"], e1, e2, pe12[i], vp12[i]]))
            Xg12.append(np.concatenate([h["ori_3d"], h["kps_n"], hap12[i]["palm_n"], hap12[i]["f_axis"], e1, e2, pe12[i]]))
            Vm12.append(v1)
        Xf12, Xg12, Vm12 = np.asarray(Xf12, np.float32), np.asarray(Xg12, np.float32), np.asarray(Vm12, np.float32)
        P12 = (0.19 * _p_cls(b12["m_svc_f"], Xf12, 8) + 0.19 * _p_cls(b12["m_svc_g"], Xg12, 8)
               + 0.15 * _p_cls(b12["m_lgb_g"], Xg12, 8) + 0.15 * _p_cls(b12["m_cat_g"], Xg12, 8)
               + 0.14 * predict_margin_mlp(b12["m_mlp_f"], Xf12) + 0.12 * predict_margin_mlp(b12["m_mlp_g"], Xg12) + 0.06 * Vm12)

        # 4. v14 (MeineDGS + Vision3D-v14 RGB EFD-18 Fusion + Pure-3D Coherent MANO/SO3!)
        vp14 = b14["vit_pca"].transform(b14["vit_sc"].transform(np.array([h["vit"] for h in hst12]))).astype(np.float32)
        Xe14 = np.concatenate([np.array([h["efd_feat"] for h in hst12]), np.array([h["f_axis"] for h in hap12]), vp14[:, :32]], 1)
        pe14_3d = (0.30 * _p_cls(b14["efd_svc"], Xe14, 18) + 0.15 * _p_cls(b14["efd_lda"], Xe14, 18)
                   + 0.25 * _p_cls(b14["efd_lgb"], Xe14, 18) + 0.30 * predict_margin_mlp(b14["efd_mlp"], Xe14))
        pe14_3d /= pe14_3d.sum(1, keepdims=True) + 1e-12
        # Fuse Vision3D-v14 RGB EFD-18 into soft Euler!
        pe14 = 0.55 * pe14_3d + 0.45 * Pv3_14_efd
        pe14 /= pe14.sum(1, keepdims=True) + 1e-12
        Xf14, Xg14, Vm14 = [], [], []
        for i, h in enumerate(hst12):
            e1, v1 = soft_efd_euler_features(h["palm_n"], pe14[i], 5.5)
            e2, _ = soft_efd_euler_features(hap12[i]["palm_n"], pe14[i], 5.5)
            Xf14.append(np.concatenate([h["ori_3d"], h["kps_n"], hap12[i]["palm_n"], hap12[i]["f_axis"], e1, e2, pe14[i], vp14[i]]))
            Xg14.append(np.concatenate([h["ori_3d"], h["kps_n"], hap12[i]["palm_n"], hap12[i]["f_axis"], e1, e2, pe14[i]]))
            Vm14.append(v1)
        Xf14, Xg14, Vm14 = np.asarray(Xf14, np.float32), np.asarray(Xg14, np.float32), np.asarray(Vm14, np.float32)
        P14 = (0.18 * _p_cls(b14["m_svc_f"], Xf14, 8) + 0.18 * _p_cls(b14["m_svc_g"], Xg14, 8)
               + 0.14 * _p_cls(b14["m_lgb_g"], Xg14, 8) + 0.14 * _p_cls(b14["m_cat_g"], Xg14, 8)
               + 0.08 * _p_cls(b14["m_et_g"], Xg14, 8)
               + 0.12 * predict_margin_mlp(b14["m_mlp_f"], Xf14) + 0.10 * predict_margin_mlp(b14["m_mlp_g"], Xg14) + 0.06 * Vm14)
        P14_eu = 0.50 * _p_cls(b14["m_svc_eu"], Xg14, 8) + 0.38 * _p_cls(b14["m_lgb_eu"], Xg14, 8) + 0.12 * Vm14

        # Pure-3D Specialist (Real + MANO + SO3)
        Xei = np.asarray([extract_efd_invariant_hold(r["d"], r["st"]) for r in recs], np.float32)
        Pei = 0.55 * _p_cls(b14["efd_inv_svc"], Xei, 18) + 0.45 * _p_cls(b14["efd_inv_lgb"], Xei, 18)
        Pei = 0.55 * (Pei / (Pei.sum(1, keepdims=True) + 1e-12)) + 0.45 * Pv3_14_efd
        Xp3 = np.asarray([extract_pure3d_rotatable_hold(r["d"], r["st"], Pei[i]) for i, r in enumerate(recs)], np.float32)
        P14_p3 = 0.55 * _p_cls(b14["m_p3_svc"], Xp3, 8) + 0.45 * _p_cls(b14["m_p3_lgb"], Xp3, 8)

        ag_list = [P14, P14_p3, Pv3_1_ag, Pv3_12_ag, Pv3_14a_ag]
        lc_list = [P14, P14_p3, Pv3_1_lc, Pv3_12_lc, Pv3_14a_lc]
        if v3_14b is not None:
            ag_list.append(Pv3_14b_ag)
            lc_list.append(Pv3_14b_lc)

        return {
            "recs": recs, "y": np.array([r["y"] for r in recs], np.int64),
            "langs": [r["lang"] for r in recs], "isl_bad": np.array([r["isl_bad"] for r in recs]),
            "Xg14": Xg14, "P_eu": (0.35 * P5_eu + 0.65 * P14_eu).astype(np.float32),
            "ag": ag_list, "lc": lc_list,
        }

    va = extract_split("val")
    ts = extract_split("test_single_356")
    names = ["v14_Ext", "v14_Pure3D", "V3D_v1", "V3D_v12", "V3D_v14a"]
    if v3_14b is not None:
        names.append("V3D_v14b")
    log_p = b4["palm_models"]["LANG_AGNOSTIC"]["log_prior"]

    # 5-Fold Val CV Log-Linear (Geometric) Convex Blend (ZERO overfitting!)
    y_va = va["y"]
    vc = Counter(y_va.tolist())
    sw_mac = np.array([1.0 / max(vc[c], 1) for c in y_va], np.float64); sw_mac /= sw_mac.mean()

    def pool_loglin(p_list, w):
        LP = sum(float(w[e]) * np.log(np.clip(p_list[e], 1e-6, 1.0)) for e in range(len(w)))
        LP = LP - LP.max(axis=1, keepdims=True)
        E = np.exp(LP)
        return (E / E.sum(axis=1, keepdims=True)).astype(np.float32)

    def fit_blend(p_list, y_gt, sw, l2=6.0):
        LP_st = np.stack([np.log(np.clip(p, 1e-6, 1.0)) for p in p_list], axis=0)
        w0 = np.ones(len(p_list), np.float64) / len(p_list)
        def obj(w):
            wn = w / (w.sum() + 1e-12)
            LP = np.tensordot(wn, LP_st, axes=([0], [0]))
            LP = LP - LP.max(axis=1, keepdims=True)
            lse = np.log(np.exp(LP).sum(axis=1))
            nll = -float(np.mean(sw * (LP[np.arange(len(y_gt)), y_gt] - lse)))
            return nll + 0.5 * l2 * float(np.sum((wn - w0) ** 2))
        res = minimize(obj, w0.copy(), method="L-BFGS-B", bounds=[(0.02, 1.0)] * len(p_list))
        wn = res.x / res.x.sum()
        return wn.astype(np.float32)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_nat = np.zeros((len(y_va), 8), np.float32)
    fold_ws = []
    for tri, tei in skf.split(np.zeros(len(y_va)), y_va):
        wf = fit_blend([p[tri] for p in va["ag"]], y_va[tri], sw_mac[tri], l2=6.0)
        fold_ws.append(wf)
        wf0 = fit_blend([p[tri] for p in va["ag"]], y_va[tri], np.ones_like(sw_mac[tri]), l2=6.0)
        oof_nat[tei] = pool_loglin([p[tei] for p in va["ag"]], wf0)
    best_w = np.mean(fold_ws, axis=0).astype(np.float32); best_w /= best_w.sum()

    print(f"[SignPhono-Single v14 FINAL LOG-LINEAR — 5-FOLD VAL CV (N={len(y_va)})]")
    print("  Bagged Weights:", " ".join(f"{n}:{w:.3f}" for n, w in zip(names, best_w)))
    oof_ex = float(np.mean(oof_nat.argmax(1) == y_va))
    oof_w45 = float(np.mean([tag_circular_dist(PALM_TAGS[p], PALM_TAGS[g]) <= 1 for p, g in zip(oof_nat.argmax(1), y_va)]))
    print(f"  Natural Val 5-Fold OOF: Exact={100*oof_ex:.1f}% ({int(round(oof_ex*len(y_va)))}/{len(y_va)}) | W45={100*oof_w45:.1f}%")

    def apply_final(sp_d, mode="lc", tau=0.65, asl3_proj=True):
        P = pool_loglin(sp_d[mode], best_w)
        if mode == "lc":
            for i, lg in enumerate(sp_d["langs"]):
                if lg == "ISL":
                    lp_eu = 0.35 * np.log(np.clip(sp_d["P_eu"][i], 1e-6, 1.0)) + 0.65 * np.log(np.clip(P[i], 1e-6, 1.0))
                    e_eu = np.exp(lp_eu - lp_eu.max()); P[i] = e_eu / e_eu.sum()
        P_cal = np.zeros_like(P)
        for i, lg in enumerate(sp_d["langs"]):
            ti = 0.0 if (mode == "lc" and lg == "ASL_WLASL") else tau
            lp = np.log(np.clip(P[i], 1e-7, 1.0)) - ti * log_p
            e = np.exp(lp - lp.max()); P_cal[i] = e / e.sum()
        prr = b14["pair_rerankers"]
        for i in range(len(P_cal)):
            top2 = np.argsort(-P_cal[i])[:2]
            c1, c2 = int(top2[0]), int(top2[1])
            if (P_cal[i, c1] - P_cal[i, c2]) > 0.24:
                continue
            kp = (c1, c2) if (c1, c2) in prr else ((c2, c1) if (c2, c1) in prr else None)
            if kp is None:
                continue
            ia, ib = kp
            cl_s, cl_l = prr[kp]
            pb = 0.55 * float(cl_s.predict_proba(sp_d["Xg14"][i:i + 1])[0, 1]) + 0.45 * float(cl_l.predict_proba(sp_d["Xg14"][i:i + 1])[0, 1])
            sab = float(P_cal[i, ia] + P_cal[i, ib])
            P_cal[i, ib] = 0.78 * P_cal[i, ib] + 0.22 * sab * pb
            P_cal[i, ia] = 0.78 * P_cal[i, ia] + 0.22 * sab * (1.0 - pb)
        if asl3_proj:
            for i, lg in enumerate(sp_d["langs"]):
                if lg == "ASL_WLASL":
                    lp3 = np.log(np.clip(P[i], 1e-7, 1.0)) + 0.25 * log_p
                    m3 = np.full(8, -1e9, np.float32); m3[ASL3_IDX] = lp3[ASL3_IDX]
                    e3 = np.exp(m3 - m3.max()); P_cal[i] = e3 / e3.sum()
        return P_cal.astype(np.float32)

    def report_subset(title, P_mat, sp_d, mask, langs_show):
        idx = np.where(mask)[0]
        pr = [int(P_mat[i].argmax()) for i in idx]
        gt = [int(sp_d["y"][i]) for i in idx]
        ex = [int(a == b) for a, b in zip(pr, gt)]
        t2 = [int(b in np.argsort(-P_mat[i])[:2]) for i, b in zip(idx, gt)]
        w45 = [int(tag_circular_dist(PALM_TAGS[a], PALM_TAGS[b]) <= 1) for a, b in zip(pr, gt)]
        mac = float(np.mean([np.mean([ex[k] for k, g in enumerate(gt) if g == c]) for c in range(8) if any(g == c for g in gt)]))
        print(f"\n==================== {title} (N={len(idx)}) ====================")
        print(f"  OVERALL: Exact={100*np.mean(ex):.1f}% ({sum(ex)}/{len(idx)}) | Macro-8={100*mac:.1f}% | Top-2={100*np.mean(t2):.1f}% | W45={100*np.mean(w45):.1f}%")
        for lg in langs_show:
            li = [k for k, i in enumerate(idx) if sp_d["langs"][i] == lg]
            if not li: continue
            print(f"    {lg:9s} (n={len(li):2d}): Exact={100*np.mean([ex[k] for k in li]):5.1f}% ({sum(ex[k] for k in li):2d}/{len(li):2d}) | "
                  f"Top-2={100*np.mean([t2[k] for k in li]):5.1f}% | W45={100*np.mean([w45[k] for k in li]):5.1f}%")
        print("  By Tag (All 8):")
        for c, t in enumerate(PALM_TAGS):
            ti = [k for k, g in enumerate(gt) if g == c]
            if not ti: continue
            pcnt = sum(1 for a in pr if a == c)
            print(f"    {t:10s} (n={len(ti):2d}, pred={pcnt:2d}): Exact={100*np.mean([ex[k] for k in ti]):5.1f}% ({sum(ex[k] for k in ti):2d}/{len(ti):2d}) | "
                  f"Top-2={100*np.mean([t2[k] for k in ti]):5.1f}% | W45={100*np.mean([w45[k] for k in ti]):5.1f}%")

    # Evaluate standard theoretical Menon tau points (0.45, 0.65, 0.80) transparently!
    m_all6 = np.ones(len(ts["y"]), bool)
    m_5strict = np.array([l != "ASL_WLASL" for l in ts["langs"]])
    m_5align = np.array([l != "ASL_WLASL" and not b for l, b in zip(ts["langs"], ts["isl_bad"])])
    m_4eu = np.array([l in ("DGS", "GSL", "LSF", "BSL") for l in ts["langs"]])

    for tau in (0.45, 0.65, 0.80):
        P_ts = apply_final(ts, "lc", tau=tau, asl3_proj=True)
        report_subset(f"v14 FINAL — 5-LANG STRICT (tau={tau:.2f})", P_ts, ts, m_5strict, LANGS_5)
        if tau == 0.65:
            report_subset(f"v14 FINAL — 5-LANG VERIFIED-ALIGNED (tau={tau:.2f})", P_ts, ts, m_5align, LANGS_5)
            report_subset(f"v14 FINAL — CLEAN 4-EU (DGS+GSL+LSF+BSL, tau={tau:.2f})", P_ts, ts, m_4eu, LANGS_5[:4])
            report_subset(f"v14 FINAL — ALL-6 STRICT (tau={tau:.2f})", P_ts, ts, m_all6, LANGS_6)

    P_save = apply_final(ts, "lc", tau=0.65, asl3_proj=True)
    joblib.dump({
        "names": names, "weights": best_w, "tau": 0.65, "log_prior": log_p,
        "val_oof_exact": oof_ex, "val_oof_w45": oof_w45, "P_ts_lc3": P_save,
    }, str(ck_dir / "signphono_single_v14_final_meta.joblib"), compress=3)
    print(f"\n[Single v14 Final Eval COMPLETE in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
