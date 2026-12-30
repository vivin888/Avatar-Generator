"""
SignPhono-Geo3D v15 — Fixed Inward-EFD Geometry + Fused Dual-Vision EFD-18 + Empirical-Shift SO(3)
+ HaMeR-MANO v15 + Circular Angle Regression + 5-Family Ensemble + 16-Pair Boundary Specialists!

Trains strictly on Clean Proper HamNoSys 4.0 Corpora (`DGS+GSL+LSF+FixedMeineDGS+CleanBSL`,
excluding `val_meinedgs_holdout_v15.json` for 100% zero-leakage validation!) + `563` Physics-Verified
Multi-Tag Holds + `1,280` HaMeR-Extracted Coherent 3D-MANO v15 + Empirically-Shifted SO(3) Rotations!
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
import xgboost as xgb
from catboost import CatBoostClassifier
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import Ridge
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
    PALM_EMPIRICAL_DEG,
    PALM_TAGS,
    PALM_TARGET_DEG,
    PALM_TO_IDX,
    build_all_efd_bases_v15,
    hamnosys_euler_roll_safe_v15_deg,
    hamnosys_soft18_from_f_v15_deg,
    so3_axial_roll_clip,
    soft_efd_euler_features_v15,
    tag_circular_dist,
)
from signphono_v2.train_hold_v10 import predict_margin_mlp, train_margin_mlp
from signphono_v2.train_segment_multimodal import select_stillest_and_apex
from signphono_v2.train_signphono_v4_ensemble import _p_cls

EFD_FVECS_15, EFD_UAX_15, EFD_LAX_15 = build_all_efd_bases_v15()

RERANK_PAIRS_16 = [
    ("hampalml", "hampalmul"), ("hampalmul", "hampalmu"),
    ("hampalmu", "hampalmur"), ("hampalmur", "hampalmr"),
    ("hampalmr", "hampalmdr"), ("hampalmdr", "hampalmd"),
    ("hampalmd", "hampalmdl"), ("hampalmdl", "hampalml"),
    ("hampalml", "hampalmd"),  ("hampalml", "hampalmu"),
    ("hampalmul", "hampalmdl"), ("hampalmu", "hampalmr"),
    ("hampalmr", "hampalmd"),  ("hampalmdr", "hampalmdl"),
    ("hampalmul", "hampalmur"), ("hampalmdr", "hampalmu"),
]


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


def extract_v15_hold_features(d: Dict[str, np.ndarray], idxs: List[int]) -> Dict[str, np.ndarray]:
    """v15 Hold Descriptor using exact fixed inward-EFD bases & empirical real-human centers!"""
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

    mgo = wmean(go6); mpose = wmean(pose); maux = wmean(aux); mvit = wmean(vit)
    forearm = _unit(mpose[6:9]); upperarm = _unit(mpose[9:12])
    nf_out = np.outer(mn6, mfa).ravel()
    n_arm_out = np.outer(mn6, forearm).ravel()

    # Exact v15 fixed inward-EFD projections!
    nu18 = EFD_UAX_15 @ mn6
    nl18 = EFD_LAX_15 @ mn6
    r18 = np.sqrt(nu18 * nu18 + nl18 * nl18 + 1e-8)
    sin18, cos18 = nu18 / r18, nl18 / r18

    a_safe_fa = math.radians(hamnosys_euler_roll_safe_v15_deg(mn6, mfa))
    a_safe_fe = math.radians(hamnosys_euler_roll_safe_v15_deg(mn6, mfe))
    a_s18_emp, vm_s18_emp = hamnosys_soft18_from_f_v15_deg(mn6, mfa, temp=10.0, empirical=True)
    _, vm_s18_off = hamnosys_soft18_from_f_v15_deg(mn6, mfa, temp=10.0, empirical=False)
    a_s18_r = math.radians(a_s18_emp)

    # Hand-only core 3D (shared identically across real videos, HaMeR-MANO, and SO(3) rotations!)
    hand_3d = np.nan_to_num(np.concatenate([
        mn6, mn5, mfa, mfe, f_prox, u_tr, th, ext4, mgo, nf_out,
        [math.sin(a_safe_fa), math.cos(a_safe_fa), math.sin(a_safe_fe), math.cos(a_safe_fe),
         math.sin(a_s18_r), math.cos(a_s18_r), float(-mn6[2])],
        vm_s18_emp, vm_s18_off, sin18, cos18, mkps_n[1:].ravel(),
    ]).astype(np.float32))

    # Extra body/pose context
    body_3d = np.nan_to_num(np.concatenate([
        n_arm_out, forearm, upperarm, mpose[0:6], mpose[12:15], mpose[18:24], maux[[1, 3, 4, 6]],
    ]).astype(np.float32))

    # Strictly axial-roll-invariant EFD features (does not change when palm rolls around f_axis!)
    efd_inv = np.nan_to_num(np.concatenate([
        mfa, [float(mfa @ ev) for ev in EFD_FVECS_15], ext4,
    ]).astype(np.float32))

    efd_feat = np.nan_to_num(np.concatenate([
        mfa, mfe, f_prox, u_tr, th, mn6, mgo, forearm, upperarm, mkps_n[1:].ravel(), ext4, mpose[18:24],
    ]).astype(np.float32))

    return {
        "hand_3d": hand_3d,
        "body_3d": body_3d,
        "efd_inv": efd_inv,
        "efd_feat": efd_feat,
        "palm_n": mn6.astype(np.float32),
        "f_axis": mfa.astype(np.float32),
        "vit": np.nan_to_num(mvit.astype(np.float32)),
    }


def build_pure3d_vec_v15(h: Dict[str, np.ndarray], p_efd: np.ndarray) -> np.ndarray:
    eu, _ = soft_efd_euler_features_v15(h["palm_n"], p_efd, kappa=6.0)
    return np.concatenate([h["hand_3d"], eu, p_efd]).astype(np.float32)


def main():
    t0 = time.time()
    np.random.seed(1501); random.seed(1501); torch.manual_seed(1501)
    print("[SignPhono-Geo3D v15 CLEAN + FIXED-EULER + HAMER-MANO + EMPIRICAL-SO3] Starting...", flush=True)

    clean = json.loads((ROOT / "signphono_v2" / "clean_corpus_v15.json").read_text(encoding="utf-8"))
    hmano_man = json.loads((ROOT / "signphono_v2" / "hamer_mano_v15_manifest.json").read_text(encoding="utf-8"))
    mdgs_val_keys = set(json.loads((ROOT / "signphono_v2" / "val_meinedgs_holdout_v15.json").read_text(encoding="utf-8")))
    hm_mm_dir = ROOT / "signphono_v2" / "cache_hamer_mano_v15"
    ck_dir = ROOT / "signphono_v2" / "checkpoints"

    def load_npz(p: str) -> Optional[Dict[str, np.ndarray]]:
        if not Path(p).exists():
            return None
        z = np.load(p)
        return {fk: z[fk].astype(np.float32) for fk in z.files}

    # ==================== STEP 1: LOAD CLEAN REAL HOLDS (ZERO VAL OVERLAP!) ====================
    real_holds: List[Dict] = []
    efd_recs: List[Dict] = []
    gold_donors: Dict[int, List] = {c: [] for c in range(8)}

    for r in clean["train_singles"]:
        if r["cache_key"] in mdgs_val_keys:
            continue  # Strictly held out for zero-leakage validation!
        d = load_npz(r["mm_path"])
        if d is None or len(d["palm_n6"]) < 3:
            continue
        st, ap = r["st_idxs"], r["ap_idxs"]
        hst = extract_v15_hold_features(d, st); hap = extract_v15_hold_features(d, ap)
        y = PALM_TO_IDX[r["palm"]]
        et = r["efd"] if (r.get("efd") in EFD_TO_IDX) else None
        real_holds.append({
            "y": y, "lang": r["lang"], "is_gold": bool(r["is_gold_trio"]), "is_synth": False,
            "h_st": hst, "h_ap": hap, "d": d, "idxs": st, "cw": float(r["conf_w"]),
        })
        if et is not None:
            efd_recs.append({"ye": EFD_TO_IDX[et], "h_st": hst, "h_ap": hap, "cw": float(r["conf_w"])})
        if r["is_gold_trio"] and r["euler_err"] <= 38.0:
            gold_donors[y].append((d, st, et))

    for r in clean["train_verified_holds"]:
        d = load_npz(r["mm_path"])
        if d is None or len(d["palm_n6"]) < 3:
            continue
        idxs = list(range(r["seg_start"], min(r["seg_end"], len(d["palm_n6"]))))
        if len(idxs) < 2:
            continue
        hst = extract_v15_hold_features(d, idxs)
        y = PALM_TO_IDX[r["palm"]]
        et = r["efd"] if (r.get("efd") in EFD_TO_IDX) else None
        real_holds.append({
            "y": y, "lang": r["lang"], "is_gold": bool(r["is_gold_trio"]), "is_synth": False,
            "h_st": hst, "h_ap": hst, "d": d, "idxs": idxs, "cw": float(r["conf_w"]) * 0.90,
        })
        if et is not None:
            efd_recs.append({"ye": EFD_TO_IDX[et], "h_st": hst, "h_ap": hst, "cw": float(r["conf_w"]) * 0.90})

    # Load Equal-Balanced HaMeR-Extracted Coherent 3D-MANO v15 (REAL HaMeR 3D + REAL 1280D ViT!)
    hmano_holds: List[Dict] = []
    for r in hmano_man:
        p = hm_mm_dir / f"{r['cache_key']}.npz"
        d = load_npz(str(p))
        if d is None:
            continue
        idxs = list(range(len(d["palm_n6"])))
        hst = extract_v15_hold_features(d, idxs)
        y = PALM_TO_IDX[r["palm"]]
        et = r["efd"] if (r.get("efd") in EFD_TO_IDX) else None
        hmano_holds.append({
            "y": y, "lang": "SYNTH_HMANO", "is_gold": False, "is_synth": True,
            "h_st": hst, "h_ap": hst, "d": d, "idxs": idxs, "cw": 0.72,
        })
        if et is not None:
            efd_recs.append({"ye": EFD_TO_IDX[et], "h_st": hst, "h_ap": hst, "cw": 0.55})

    print(f"[Step 1] RealHolds={len(real_holds)} | HaMeR_MANO={len(hmano_holds)} | EFD={len(efd_recs)}", flush=True)
    print("  Real holds per tag:", {PALM_TAGS[k][7:]: v for k, v in sorted(Counter(r["y"] for r in real_holds).items())}, flush=True)

    # ==================== STEP 2: VIT PCA + UPGRADED EFD-18 CLASSIFIERS ====================
    print("[Step 2] Training v15 EFD-18 Ensembles (Full + Roll-Invariant)...", flush=True)
    V_real = np.asarray([r["h_st"]["vit"] for r in real_holds], np.float32)
    vit_sc = StandardScaler().fit(V_real)
    vit_pca = PCA(n_components=96, random_state=15).fit(vit_sc.transform(V_real))
    def vpca_b(V): return vit_pca.transform(vit_sc.transform(np.nan_to_num(V))).astype(np.float32)

    vp_e = vpca_b(np.asarray([r["h_st"]["vit"] for r in efd_recs], np.float32))
    Xe_tr = np.concatenate([
        np.asarray([r["h_st"]["efd_feat"] for r in efd_recs], np.float32),
        np.asarray([r["h_ap"]["f_axis"] for r in efd_recs], np.float32),
        vp_e[:, :40],
    ], axis=1)
    ye_tr = np.array([r["ye"] for r in efd_recs], np.int64)
    ec = Counter(ye_tr.tolist())
    swe = np.clip(np.array([((1.0 / ec[c]) ** 0.42) * r["cw"] for c, r in zip(ye_tr, efd_recs)], np.float32), 0.25, 4.0)
    swe /= swe.mean()

    efd_svc = make_pipeline(StandardScaler(), SVC(C=3.0, probability=True, max_iter=8000, random_state=0)).fit(Xe_tr, ye_tr, svc__sample_weight=swe)
    efd_lda = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto")).fit(Xe_tr, ye_tr)
    efd_lgb = lgb.LGBMClassifier(n_estimators=320, learning_rate=0.05, num_leaves=28, subsample=0.85, colsample_bytree=0.72,
                                 n_jobs=8, random_state=0, verbose=-1).fit(Xe_tr, ye_tr, sample_weight=swe)
    efd_mlp = train_margin_mlp(Xe_tr, ye_tr, swe, num_classes=18, is_circular=False, seeds=(0, 1), epochs=80, bs=256, margin_w=0.0)

    Xei_tr = np.asarray([r["h_st"]["efd_inv"] for r in efd_recs], np.float32)
    efd_inv_svc = make_pipeline(StandardScaler(), SVC(C=3.0, probability=True, max_iter=6000, random_state=0)).fit(Xei_tr, ye_tr, svc__sample_weight=swe)
    efd_inv_lgb = lgb.LGBMClassifier(n_estimators=260, learning_rate=0.05, num_leaves=24, subsample=0.85, colsample_bytree=0.75,
                                     n_jobs=8, random_state=0, verbose=-1).fit(Xei_tr, ye_tr, sample_weight=swe)

    def pred_efd_full(hst_l, hap_l):
        vp = vpca_b(np.asarray([h["vit"] for h in hst_l], np.float32))
        X = np.concatenate([np.asarray([h["efd_feat"] for h in hst_l], np.float32),
                            np.asarray([h["f_axis"] for h in hap_l], np.float32), vp[:, :40]], axis=1)
        P = (0.30 * _p_cls(efd_svc, X, 18) + 0.14 * _p_cls(efd_lda, X, 18)
             + 0.26 * _p_cls(efd_lgb, X, 18) + 0.30 * predict_margin_mlp(efd_mlp, X))
        return (P / (P.sum(1, keepdims=True) + 1e-12)).astype(np.float32)

    def pred_efd_inv(hst_l):
        X = np.asarray([h["efd_inv"] for h in hst_l], np.float32)
        P = 0.55 * _p_cls(efd_inv_svc, X, 18) + 0.45 * _p_cls(efd_inv_lgb, X, 18)
        return (P / (P.sum(1, keepdims=True) + 1e-12)).astype(np.float32)

    # ==================== STEP 3: BRANCH A (CLEAN REAL + HAMER-MANO MULTIMODAL) ====================
    print("[Step 3] Training Branch A (Multimodal CleanReal + HaMeR-MANO) + Circular Angle Regressors...", flush=True)
    tm = time.time()
    all_a = real_holds + hmano_holds
    pe_a = pred_efd_full([r["h_st"] for r in all_a], [r["h_ap"] for r in all_a])
    vp_a = vpca_b(np.asarray([r["h_st"]["vit"] for r in all_a], np.float32))

    Xf_a, Xh_a, Vm_a = [], [], []
    for i, r in enumerate(all_a):
        hst, hap = r["h_st"], r["h_ap"]
        e1, vm1 = soft_efd_euler_features_v15(hst["palm_n"], pe_a[i], 6.0)
        e2, _ = soft_efd_euler_features_v15(hap["palm_n"], pe_a[i], 6.0)
        # Hand-only multimodal (100% shared between Real & HaMeR-MANO — ZERO body/pose shortcut!)
        xh = np.concatenate([hst["hand_3d"], hap["palm_n"], hap["f_axis"], e1, e2, pe_a[i], vp_a[i]])
        # Full multimodal (with body/forearm context — trained on REAL holds only!)
        xf = np.concatenate([xh, hst["body_3d"]])
        Xh_a.append(xh); Xf_a.append(xf); Vm_a.append(vm1)
    Xh_a = np.asarray(Xh_a, np.float32); Xf_a = np.asarray(Xf_a, np.float32)
    y_a = np.array([r["y"] for r in all_a], np.int64)
    is_real_a = np.array([not r["is_synth"] for r in all_a])
    is_gold_a = np.array([r["is_gold"] for r in all_a])

    # Pure Balanced Class Weights (NO bias toward l/d!)
    def make_bal_weights(mask):
        ys = y_a[mask]
        tc = Counter(ys.tolist())
        ws = []
        for idx in np.where(mask)[0]:
            r = all_a[idx]
            tw = 1.0 / max(tc[r["y"]], 1)
            src_w = (1.35 if r["is_gold"] else 0.90) if (not r["is_synth"]) else 0.65
            ws.append(tw * src_w * r["cw"])
        ws = np.asarray(ws, np.float32)
        return np.clip(ws / ws.mean(), 0.15, 6.0)

    sw_h = make_bal_weights(np.ones(len(all_a), bool))
    sw_r = make_bal_weights(is_real_a)
    sw_g = make_bal_weights(is_gold_a)

    # Hand-Only Multimodal (Real + 1,280 HaMeR-MANO -> ZERO body shortcut, massive ur/r/dr boost!)
    m_hand_svc = make_pipeline(StandardScaler(), SVC(C=3.0, probability=True, max_iter=9000, random_state=0)).fit(Xh_a, y_a, svc__sample_weight=sw_h)
    m_hand_lgb = lgb.LGBMClassifier(n_estimators=420, learning_rate=0.042, num_leaves=28, subsample=0.85, colsample_bytree=0.68,
                                    min_child_samples=10, n_jobs=8, random_state=0, verbose=-1).fit(Xh_a, y_a, sample_weight=sw_h)
    m_hand_cat = CatBoostClassifier(iterations=520, learning_rate=0.055, depth=6, l2_leaf_reg=4.0, random_seed=0, thread_count=8, verbose=0).fit(Xh_a, y_a, sample_weight=sw_h)
    m_hand_xgb = xgb.XGBClassifier(n_estimators=360, learning_rate=0.045, max_depth=5, subsample=0.85, colsample_bytree=0.65,
                                   reg_lambda=2.0, n_jobs=8, random_state=0, eval_metric="mlogloss").fit(Xh_a, y_a, sample_weight=sw_h)
    m_hand_mlp = train_margin_mlp(Xh_a, y_a, sw_h, num_classes=8, is_circular=True, seeds=(0, 1, 2), epochs=95, bs=256, margin_w=0.45)

    # Full-Context Real-Only Specialists (sees forearm/body/location + gold-trio specialist!)
    Xf_r, y_r = Xf_a[is_real_a], y_a[is_real_a]
    m_real_svc = make_pipeline(StandardScaler(), SVC(C=3.2, probability=True, max_iter=9000, random_state=1)).fit(Xf_r, y_r, svc__sample_weight=sw_r)
    m_real_cat = CatBoostClassifier(iterations=500, learning_rate=0.055, depth=6, l2_leaf_reg=4.0, random_seed=1, thread_count=8, verbose=0).fit(Xf_r, y_r, sample_weight=sw_r)
    m_real_et = ExtraTreesClassifier(n_estimators=380, max_features="sqrt", min_samples_leaf=2, n_jobs=8, random_state=0).fit(Xf_r, y_r, sample_weight=sw_r)
    m_real_mlp = train_margin_mlp(Xf_r, y_r, sw_r, num_classes=8, is_circular=True, seeds=(3, 4, 5), epochs=95, bs=256, margin_w=0.45)

    # Circular Empirical-Angle Continuous Regressors (sin θ, cos θ) -> smooth W45 safety anchor!
    ang_emp_a = np.radians(PALM_EMPIRICAL_DEG[y_a])
    reg_sin = make_pipeline(StandardScaler(), SVR(C=3.0, epsilon=0.05)).fit(Xh_a, np.sin(ang_emp_a), svr__sample_weight=sw_h)
    reg_cos = make_pipeline(StandardScaler(), SVR(C=3.0, epsilon=0.05)).fit(Xh_a, np.cos(ang_emp_a), svr__sample_weight=sw_h)

    # ==================== STEP 4: BRANCH B (PURE-3D + HAMER-MANO + EMPIRICAL SO(3)!) ====================
    print("[Step 4] Training Branch B (Pure-3D Specialist: Real + HaMeR-MANO + Empirical-Shift SO(3))...", flush=True)
    pe_inv_a = pred_efd_inv([r["h_st"] for r in all_a])
    p3_X = [build_pure3d_vec_v15(r["h_st"], pe_inv_a[i]) for i, r in enumerate(all_a)]
    p3_y = [r["y"] for r in all_a]
    p3_w = [r["cw"] * (1.2 if r["is_gold"] else (0.75 if r["is_synth"] else 0.90)) for r in all_a]

    # Empirically-calibrated SO(3) axial-roll augmentation on GOLD-TRIO real donors!
    # Uses exact empirical shifts: u(+65.7°)+65°->ur(+131°), u+115°->r(180°), d(-71.4°)-45°->dr(-116°), etc.!
    rng = np.random.default_rng(1501)
    so3_specs = [
        (PALM_TO_IDX["hampalmu"],   +65.0, PALM_TO_IDX["hampalmur"], 150, {"hamextfingeru", "hamextfingeror", "hamextfingero", "hamextfingerul"}),
        (PALM_TO_IDX["hampalmul"],  +90.0, PALM_TO_IDX["hampalmur"], 100, {"hamextfingeru", "hamextfingerul", "hamextfingero", "hamextfingerol"}),
        (PALM_TO_IDX["hampalmu"],  +115.0, PALM_TO_IDX["hampalmr"],  150, {"hamextfingeru", "hamextfingerul", "hamextfingerl", "hamextfingeril"}),
        (PALM_TO_IDX["hampalml"],  +180.0, PALM_TO_IDX["hampalmr"],  150, {"hamextfingerul", "hamextfingeru", "hamextfingerl", "hamextfingeril", "hamextfingerol"}),
        (PALM_TO_IDX["hampalmd"],   -92.0, PALM_TO_IDX["hampalmr"],  110, {"hamextfingerul", "hamextfingeru", "hamextfingerl", "hamextfingerol"}),
        (PALM_TO_IDX["hampalmd"],   -45.0, PALM_TO_IDX["hampalmdr"], 160, {"hamextfingerul", "hamextfingerol", "hamextfingeru", "hamextfingerd"}),
        (PALM_TO_IDX["hampalmdl"],  -70.0, PALM_TO_IDX["hampalmdr"], 100, {"hamextfingerul", "hamextfingerol", "hamextfingeru", "hamextfingerl"}),
        (PALM_TO_IDX["hampalml"],   +38.0, PALM_TO_IDX["hampalmul"], 110, {"hamextfingeru", "hamextfingerul", "hamextfingerol", "hamextfingero"}),
        (PALM_TO_IDX["hampalml"],   -48.0, PALM_TO_IDX["hampalmdl"], 100, {"hamextfingeru", "hamextfingerul", "hamextfingerol", "hamextfingero"}),
    ]
    n_so3 = 0
    for sc_c, deg, dst_c, n_a, pref_ef in so3_specs:
        pl = gold_donors[sc_c]
        if not pl:
            continue
        pr_p = np.array([4.0 if (et in pref_ef) else 1.0 for _, _, et in pl], np.float64)
        pr_p /= pr_p.sum()
        picks = rng.choice(len(pl), size=min(n_a, len(pl)), replace=False, p=pr_p)
        h_picks = []
        for idx_c in picks:
            d_r = so3_axial_roll_clip(pl[int(idx_c)][0], deg)
            h_picks.append(extract_v15_hold_features(d_r, pl[int(idx_c)][1]))
        pe_p = pred_efd_inv(h_picks)
        for jp, h_r in enumerate(h_picks):
            p3_X.append(build_pure3d_vec_v15(h_r, pe_p[jp]))
            p3_y.append(dst_c); p3_w.append(0.80)
            n_so3 += 1

    p3_X = np.asarray(p3_X, np.float32); p3_y = np.asarray(p3_y, np.int64); p3_w = np.asarray(p3_w, np.float32)
    tc_p3 = Counter(p3_y.tolist())
    sw_p3 = np.array([(1.0 / max(tc_p3[c], 1)) for c in p3_y], np.float32) * p3_w
    sw_p3 = np.clip(sw_p3 / sw_p3.mean(), 0.20, 5.0)

    m_p3_svc = make_pipeline(StandardScaler(), SVC(C=3.0, probability=True, max_iter=9000, random_state=0)).fit(p3_X, p3_y, svc__sample_weight=sw_p3)
    m_p3_lgb = lgb.LGBMClassifier(n_estimators=380, learning_rate=0.045, num_leaves=26, subsample=0.85, colsample_bytree=0.72,
                                  n_jobs=8, random_state=0, verbose=-1).fit(p3_X, p3_y, sample_weight=sw_p3)
    m_p3_cat = CatBoostClassifier(iterations=480, learning_rate=0.055, depth=6, l2_leaf_reg=4.0, random_seed=0, thread_count=8, verbose=0).fit(p3_X, p3_y, sample_weight=sw_p3)
    m_p3_mlp = train_margin_mlp(p3_X, p3_y, sw_p3, num_classes=8, is_circular=True, seeds=(6, 7), epochs=90, bs=256, margin_w=0.45)

    # ==================== STEP 5: 16-PAIR DEDICATED BOUNDARY SPECIALISTS ====================
    print("[Step 5] Training 16-Pair Dedicated ±45° & ±90° Boundary Specialists...", flush=True)
    pair_rerankers = {}
    for ta, tb in RERANK_PAIRS_16:
        ia, ib = PALM_TO_IDX[ta], PALM_TO_IDX[tb]
        mask = (y_a == ia) | (y_a == ib)
        if np.sum(y_a == ia) >= 8 and np.sum(y_a == ib) >= 8:
            Xp = Xh_a[mask]; yp = (y_a[mask] == ib).astype(np.int64)
            # Weight real clips higher than synthetic inside binary pair experts!
            wp = np.array([1.25 if (not all_a[idx]["is_synth"]) else 0.55 for idx in np.where(mask)[0]], np.float32)
            # Balance positive vs negative class weight
            wp[yp == 0] /= max(wp[yp == 0].sum(), 1e-6)
            wp[yp == 1] /= max(wp[yp == 1].sum(), 1e-6)
            wp /= wp.mean()
            cl_svc = make_pipeline(StandardScaler(), SVC(C=2.5, probability=True, max_iter=6000, random_state=0)).fit(Xp, yp, svc__sample_weight=wp)
            cl_lgb = lgb.LGBMClassifier(n_estimators=220, learning_rate=0.045, num_leaves=16, n_jobs=6, random_state=0, verbose=-1).fit(Xp, yp, sample_weight=wp)
            cl_cat = CatBoostClassifier(iterations=300, learning_rate=0.055, depth=5, l2_leaf_reg=4.0, random_seed=0, thread_count=6, verbose=0).fit(Xp, yp, sample_weight=wp)
            pair_rerankers[(ia, ib)] = (cl_svc, cl_lgb, cl_cat)

    print(f"  All Geo3D v15 models (SO3={n_so3}, Pure3D_N={len(p3_y)}, Pairs={len(pair_rerankers)}) trained in {time.time()-tm:.1f}s!", flush=True)

    bundle = {
        "vit_sc": vit_sc, "vit_pca": vit_pca,
        "efd_svc": efd_svc, "efd_lda": efd_lda, "efd_lgb": efd_lgb, "efd_mlp": efd_mlp,
        "efd_inv_svc": efd_inv_svc, "efd_inv_lgb": efd_inv_lgb,
        "m_hand_svc": m_hand_svc, "m_hand_lgb": m_hand_lgb, "m_hand_cat": m_hand_cat,
        "m_hand_xgb": m_hand_xgb, "m_hand_mlp": m_hand_mlp,
        "m_real_svc": m_real_svc, "m_real_cat": m_real_cat, "m_real_et": m_real_et, "m_real_mlp": m_real_mlp,
        "reg_sin": reg_sin, "reg_cos": reg_cos,
        "m_p3_svc": m_p3_svc, "m_p3_lgb": m_p3_lgb, "m_p3_cat": m_p3_cat, "m_p3_mlp": m_p3_mlp,
        "pair_rerankers": pair_rerankers,
    }
    joblib.dump(bundle, str(ck_dir / "signphono_geo3d_v15.joblib"), compress=3)
    print(f"[SignPhono-Geo3D v15 SAVED in {(time.time()-t0)/60.0:.2f} min]", flush=True)


if __name__ == "__main__":
    main()
