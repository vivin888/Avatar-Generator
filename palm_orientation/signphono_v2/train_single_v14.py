"""
SignPhono-Single v14 — External MeineDGS + Coherent 3D-MANO + Vision3D-v14 EFD Fusion + 16-Pair Rerankers!

Upgrades over SignPhono-Single v12:
  1. Adds ~1,100 brand-new 0-leakage real human `MeineDGS` clips into Branch A (100% Real Multimodal)
     and EFD-18 classifiers (more than doubling `ul`, `dl`, `dr` and boosting `u`, `r`, `ur`).
  2. Adds 880 Coherent 3D-MANO clips + Pure-3D SO(3) Rotated Donor into Branch B (Pure-3D Specialist,
     100% blindfolded to ViT/RGB -> ZERO shortcuts!).
  3. Trains 16-Pair Dedicated `±45°` & `±90°` Boundary Rerankers on the expanded Clean+MeineDGS corpus!
  4. Saves `signphono_single_v14.joblib` for Grand Fusion & Balanced 8-Class Calibration!
"""
import json
import os
import random
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import lightgbm as lgb
import numpy as np
import torch
from catboost import CatBoostClassifier
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

warnings.filterwarnings("ignore")
os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from signphono_v2.hamnosys_geometry import (
    EFD_TAGS,
    EFD_TO_IDX,
    PALM_TAGS,
    PALM_TARGET_DEG,
    PALM_TO_IDX,
    so3_axial_roll_clip,
)
from signphono_v2.train_continuous_v11_clean import (
    extract_efd_invariant_hold,
    extract_pure3d_rotatable_hold,
)
from signphono_v2.train_hold_v10 import (
    extract_v10_hold_features,
    predict_margin_mlp,
    train_margin_mlp,
)
from signphono_v2.train_segment_multimodal import (
    select_stillest_and_apex,
    soft_efd_euler_features,
    spherical_optimal_k_segments,
)
from signphono_v2.train_signphono_v4_ensemble import _p_cls

RERANK_PAIRS_16 = [
    # All 8 adjacent ±45° pairs
    ("hampalml", "hampalmul"), ("hampalmul", "hampalmu"),
    ("hampalmu", "hampalmur"), ("hampalmur", "hampalmr"),
    ("hampalmr", "hampalmdr"), ("hampalmdr", "hampalmd"),
    ("hampalmd", "hampalmdl"), ("hampalmdl", "hampalml"),
    # Top 8 ±90° confusable pairs
    ("hampalml", "hampalmd"),  ("hampalml", "hampalmu"),
    ("hampalmul", "hampalmdl"), ("hampalmu", "hampalmr"),
    ("hampalmr", "hampalmd"),  ("hampalmdr", "hampalmdl"),
    ("hampalmul", "hampalmur"), ("hampalmdr", "hampalmu"),
]


def main():
    t0 = time.time()
    np.random.seed(14); random.seed(14); torch.manual_seed(14)
    print("[SignPhono-Single v14 EXTERNAL MEINEDGS + MANO + 16-PAIR RERANKERS] Starting...", flush=True)

    items = json.loads((ROOT / "signphono_v2" / "master_manifest.json").read_text(encoding="utf-8"))
    v10m = json.loads((ROOT / "signphono_v2" / "v10_metadata.json").read_text(encoding="utf-8"))
    by_key = v10m["by_key"]
    nondom_multi = v10m["nondom_multi_train"]

    mm_s12 = ROOT / "signphono_v2" / "cache_single_v12"
    mm_v10 = ROOT / "signphono_v2" / "cache_continuous_v10"
    mm_lo = ROOT / "signphono_v2" / "cache_multimodal"
    mm_mdgs = ROOT / "signphono_v2" / "cache_meinedgs_v14"
    mm_mano = ROOT / "signphono_v2" / "cache_mano_synth_v14"
    ck_dir = ROOT / "signphono_v2" / "checkpoints"

    def load_best_mm(key: str) -> Optional[Dict[str, np.ndarray]]:
        for dr in (mm_s12, mm_v10, mm_lo, mm_mdgs, mm_mano):
            p = dr / f"{key}.npz"
            if p.exists():
                z = np.load(str(p))
                return {fk: z[fk].astype(np.float32) for fk in z.files}
        return None

    # ==================== STEP 1: LOAD CLEAN MASTER + MEINEDGS REAL HOLDS ====================
    real_holds: List[Dict] = []
    efd_recs: List[Dict] = []
    raw_eu_single: Dict[int, List] = {c: [] for c in range(8)}
    n_master = n_mdgs = 0

    for it in items:
        if it["split"] != "train":
            continue
        k = it["cache_key"]; meta = by_key.get(k, {})
        if it["lang"] == "ISL" and meta.get("isl_mismatched", False):
            continue
        d = load_best_mm(k)
        if d is None or len(d["palm_n6"]) < 3:
            continue
        pseq = meta.get("palm_seq_v2", it["palm_seq"])
        hefds = meta.get("hold_efds", it.get("efd_seq") or [None] * len(pseq))
        if not pseq:
            continue
        if len(pseq) == 1:
            if pseq[0] not in PALM_TO_IDX:
                continue
            st, ap = select_stillest_and_apex(d)
            hst = extract_v10_hold_features(d, st); hap = extract_v10_hold_features(d, ap)
            y = PALM_TO_IDX[pseq[0]]
            et = hefds[0] if (hefds and hefds[0] in EFD_TO_IDX) else None
            real_holds.append({"y": y, "lang": it["lang"], "h_st": hst, "h_ap": hap, "d": d, "idxs": st, "cw": 1.0})
            if et is not None:
                efd_recs.append({"ye": EFD_TO_IDX[et], "lang": it["lang"], "h_st": hst, "h_ap": hap, "d": d, "idxs": st})
            if it["lang"] in ("DGS", "GSL", "LSF", "BSL") and not it.get("is_mirrored_nondom"):
                raw_eu_single[y].append((d, st, et, it["lang"]))
            n_master += 1
        else:
            segs, _ = spherical_optimal_k_segments(d["palm_n6"], K=len(pseq), min_len=2, f_seq=d["f_axis"], f_weight=0.35)
            if len(segs) != len(pseq):
                continue
            for ki, (s, e) in enumerate(segs):
                if pseq[ki] not in PALM_TO_IDX:
                    continue
                idxs = np.arange(s, e, dtype=int)
                hst = extract_v10_hold_features(d, idxs)
                y = PALM_TO_IDX[pseq[ki]]
                et = hefds[ki] if (ki < len(hefds) and hefds[ki] in EFD_TO_IDX) else None
                real_holds.append({"y": y, "lang": it["lang"], "h_st": hst, "h_ap": hst, "d": d, "idxs": idxs, "cw": 0.85})
                if et is not None:
                    efd_recs.append({"ye": EFD_TO_IDX[et], "lang": it["lang"], "h_st": hst, "h_ap": hst, "d": d, "idxs": idxs})

    # Add External Real MeineDGS holds!
    mdgs_man = ROOT / "signphono_v2" / "meinedgs_v14_manifest.json"
    if mdgs_man.exists():
        for it in json.loads(mdgs_man.read_text(encoding="utf-8")):
            d = load_best_mm(it["cache_key"])
            if d is None or len(d["palm_n6"]) < 3:
                continue
            pseq = it["palm_seq"]
            hefds = it.get("efd_seq", [])
            if len(pseq) == 1 and pseq[0] in PALM_TO_IDX:
                st, ap = select_stillest_and_apex(d)
                hst = extract_v10_hold_features(d, st); hap = extract_v10_hold_features(d, ap)
                y = PALM_TO_IDX[pseq[0]]
                et = hefds[0] if (hefds and hefds[0] in EFD_TO_IDX) else None
                real_holds.append({"y": y, "lang": "DGS", "h_st": hst, "h_ap": hap, "d": d, "idxs": st, "cw": 1.0})
                if et is not None:
                    efd_recs.append({"ye": EFD_TO_IDX[et], "lang": "DGS", "h_st": hst, "h_ap": hap, "d": d, "idxs": st})
                raw_eu_single[y].append((d, st, et, "DGS"))
                n_mdgs += 1
            elif len(pseq) >= 2:
                segs, _ = spherical_optimal_k_segments(d["palm_n6"], K=len(pseq), min_len=2, f_seq=d["f_axis"], f_weight=0.35)
                if len(segs) == len(pseq):
                    for ki, (s, e) in enumerate(segs):
                        if pseq[ki] not in PALM_TO_IDX:
                            continue
                        idxs = np.arange(s, e, dtype=int)
                        hst = extract_v10_hold_features(d, idxs)
                        y = PALM_TO_IDX[pseq[ki]]
                        et = hefds[ki] if (ki < len(hefds) and hefds[ki] in EFD_TO_IDX) else None
                        real_holds.append({"y": y, "lang": "DGS", "h_st": hst, "h_ap": hst, "d": d, "idxs": idxs, "cw": 0.85})
                        if et is not None:
                            efd_recs.append({"ye": EFD_TO_IDX[et], "lang": "DGS", "h_st": hst, "h_ap": hst, "d": d, "idxs": idxs})
                        n_mdgs += 1

    print(f"[Step 1] Loaded {len(real_holds)} real holds (Master={n_master} single, MeineDGS={n_mdgs} holds) | EFD={len(efd_recs)}", flush=True)
    print("  Real holds per tag:", {PALM_TAGS[k]: v for k, v in sorted(Counter(r["y"] for r in real_holds).items())}, flush=True)

    # ==================== STEP 2: FIT VIT PCA + UPGRADED EFD-18 ENSEMBLE ====================
    print("[Step 2] Training Upgraded EFD-18 Ensemble (SVC + LDA + LGB + CatBoost + MarginMLP)...", flush=True)
    V_all = np.asarray([r["h_st"]["vit"] for r in real_holds], np.float32)
    vit_sc = StandardScaler().fit(V_all)
    vit_pca = PCA(n_components=96, random_state=0).fit(vit_sc.transform(V_all))

    def vpca_b(V):
        return vit_pca.transform(vit_sc.transform(V)).astype(np.float32)

    vp_e = vpca_b(np.asarray([r["h_st"]["vit"] for r in efd_recs], np.float32))
    Xe_tr = np.concatenate([
        np.asarray([r["h_st"]["efd_feat"] for r in efd_recs], np.float32),
        np.asarray([r["h_ap"]["f_axis"] for r in efd_recs], np.float32),
        vp_e[:, :32],
    ], axis=1)
    ye_tr = np.array([r["ye"] for r in efd_recs], np.int64)
    ec = Counter(ye_tr.tolist())
    swe = np.clip(np.array([(1.0 / ec[c]) ** 0.45 for c in ye_tr], np.float32), 0.3, 4.0); swe /= swe.mean()

    efd_svc = make_pipeline(StandardScaler(), SVC(C=3.0, probability=True, max_iter=7000, random_state=0)).fit(Xe_tr, ye_tr, svc__sample_weight=swe)
    efd_lda = make_pipeline(StandardScaler(), LinearDiscriminantAnalysis()).fit(Xe_tr, ye_tr)
    efd_lgb = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=28, subsample=0.85, colsample_bytree=0.75,
                                 n_jobs=8, random_state=0, verbose=-1).fit(Xe_tr, ye_tr, sample_weight=swe)
    efd_mlp = train_margin_mlp(Xe_tr, ye_tr, swe, num_classes=18, is_circular=False, seeds=(0, 1), epochs=75, bs=256, margin_w=0.0)

    def pred_efd_full(hst_l, hap_l):
        vp = vpca_b(np.asarray([h["vit"] for h in hst_l], np.float32))
        X = np.concatenate([np.asarray([h["efd_feat"] for h in hst_l], np.float32),
                            np.asarray([h["f_axis"] for h in hap_l], np.float32), vp[:, :32]], axis=1)
        P = (0.30 * _p_cls(efd_svc, X, 18) + 0.15 * _p_cls(efd_lda, X, 18)
             + 0.25 * _p_cls(efd_lgb, X, 18) + 0.30 * predict_margin_mlp(efd_mlp, X))
        return (P / (P.sum(1, keepdims=True) + 1e-12)).astype(np.float32)

    Xei_tr = np.asarray([extract_efd_invariant_hold(r["d"], r["idxs"]) for r in efd_recs], np.float32)
    efd_inv_svc = make_pipeline(StandardScaler(), SVC(C=3.0, probability=True, max_iter=6000, random_state=0)).fit(Xei_tr, ye_tr, svc__sample_weight=swe)
    efd_inv_lgb = lgb.LGBMClassifier(n_estimators=260, learning_rate=0.05, num_leaves=24, subsample=0.85, colsample_bytree=0.75,
                                     n_jobs=8, random_state=0, verbose=-1).fit(Xei_tr, ye_tr, sample_weight=swe)

    def pred_efd_inv(X_in):
        P = 0.55 * _p_cls(efd_inv_svc, X_in, 18) + 0.45 * _p_cls(efd_inv_lgb, X_in, 18)
        return (P / (P.sum(1, keepdims=True) + 1e-12)).astype(np.float32)

    # ==================== STEP 3: BRANCH A (REAL MULTIMODAL) + BRANCH B (PURE-3D + MANO + SO3) ====================
    print("[Step 3] Training Branch A (Real Multimodal) + Branch B (Pure-3D SO(3)+MANO) + 16-Pair Rerankers...", flush=True)
    tm = time.time()
    pe_tr = pred_efd_full([r["h_st"] for r in real_holds], [r["h_ap"] for r in real_holds])
    vp_tr = vpca_b(np.asarray([r["h_st"]["vit"] for r in real_holds], np.float32))
    Xf_tr, Xg_tr, Vm_tr = [], [], []
    for i, r in enumerate(real_holds):
        hst, hap = r["h_st"], r["h_ap"]
        e1, vm1 = soft_efd_euler_features(hst["palm_n"], pe_tr[i], 5.5)
        e2, _ = soft_efd_euler_features(hap["palm_n"], pe_tr[i], 5.5)
        Xf_tr.append(np.concatenate([hst["ori_3d"], hst["kps_n"], hap["palm_n"], hap["f_axis"], e1, e2, pe_tr[i], vp_tr[i]]))
        Xg_tr.append(np.concatenate([hst["ori_3d"], hst["kps_n"], hap["palm_n"], hap["f_axis"], e1, e2, pe_tr[i]]))
        Vm_tr.append(vm1)
    Xf_tr = np.asarray(Xf_tr, np.float32); Xg_tr = np.asarray(Xg_tr, np.float32)
    y_tr = np.array([r["y"] for r in real_holds], np.int64)
    lc_h = Counter(r["lang"] for r in real_holds); tc_h = Counter(y_tr.tolist())

    prior_real = np.array([max(tc_h[c], 1) for c in range(8)], np.float32); prior_real /= prior_real.sum()
    log_prior = np.log(prior_real)

    sw_bal = np.array([((1.0 / lc_h[r["lang"]]) ** 0.40) * ((1.0 / tc_h[r["y"]]) ** 0.55) * r["cw"] for r in real_holds], np.float32)
    sw_bal = np.clip(sw_bal / sw_bal.mean(), 0.25, 4.2)
    is_eu = np.array([r["lang"] in ("DGS", "GSL", "LSF", "BSL") for r in real_holds])
    sw_eu = np.clip(sw_bal[is_eu] / sw_bal[is_eu].mean(), 0.25, 4.2)

    m_svc_f = make_pipeline(StandardScaler(), SVC(C=3.0, probability=True, max_iter=8000, random_state=0)).fit(Xf_tr, y_tr, svc__sample_weight=sw_bal)
    m_svc_g = make_pipeline(StandardScaler(), SVC(C=3.2, probability=True, max_iter=8000, random_state=0)).fit(Xg_tr, y_tr, svc__sample_weight=sw_bal)
    m_svc_eu = make_pipeline(StandardScaler(), SVC(C=3.2, probability=True, max_iter=8000, random_state=0)).fit(Xg_tr[is_eu], y_tr[is_eu], svc__sample_weight=sw_eu)
    m_lgb_g = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.045, num_leaves=28, subsample=0.85, colsample_bytree=0.72,
                                 min_child_samples=10, n_jobs=8, random_state=0, verbose=-1).fit(Xg_tr, y_tr, sample_weight=sw_bal)
    m_lgb_eu = lgb.LGBMClassifier(n_estimators=360, learning_rate=0.045, num_leaves=24, subsample=0.85, colsample_bytree=0.72,
                                  min_child_samples=10, n_jobs=8, random_state=1, verbose=-1).fit(Xg_tr[is_eu], y_tr[is_eu], sample_weight=sw_eu)
    m_cat_g = CatBoostClassifier(iterations=500, learning_rate=0.055, depth=6, l2_leaf_reg=4.0, random_seed=0, thread_count=8, verbose=0).fit(Xg_tr, y_tr, sample_weight=sw_bal)
    m_et_g = ExtraTreesClassifier(n_estimators=360, max_features="sqrt", min_samples_leaf=2, n_jobs=8, random_state=0).fit(Xg_tr, y_tr, sample_weight=sw_bal)
    m_mlp_f = train_margin_mlp(Xf_tr, y_tr, sw_bal, num_classes=8, is_circular=True, seeds=(0, 1, 2), epochs=90, bs=256, margin_w=0.40)
    m_mlp_g = train_margin_mlp(Xg_tr, y_tr, sw_bal, num_classes=8, is_circular=True, seeds=(3, 4, 5), epochs=90, bs=256, margin_w=0.40)

    # Branch B: Strictly Pure-3D Specialist (Real + Coherent 3D-MANO + SO(3) Rotated Donor -> ZERO shortcuts!)
    Xei_all = np.asarray([extract_efd_invariant_hold(r["d"], r["idxs"]) for r in real_holds], np.float32)
    Pei_all = pred_efd_inv(Xei_all)
    p3_X = [extract_pure3d_rotatable_hold(r["d"], r["idxs"], Pei_all[j]) for j, r in enumerate(real_holds)]
    p3_y = [r["y"] for r in real_holds]; p3_w = [r["cw"] for r in real_holds]

    # Add Coherent 3D-MANO to Pure-3D branch!
    mano_man = ROOT / "signphono_v2" / "mano_synth_v14_manifest.json"
    n_mano_p3 = 0
    if mano_man.exists():
        mano_items = json.loads(mano_man.read_text(encoding="utf-8"))
        mano_ds = []
        for it in mano_items:
            d = load_best_mm(it["cache_key"])
            if d is not None:
                mano_ds.append((d, np.arange(len(d["palm_n6"]), dtype=int), PALM_TO_IDX[it["palm_seq"][0]]))
        if mano_ds:
            Xei_m = np.asarray([extract_efd_invariant_hold(d, ix) for d, ix, _ in mano_ds], np.float32)
            Pei_m = pred_efd_inv(Xei_m)
            for j, (d, ix, ym) in enumerate(mano_ds):
                p3_X.append(extract_pure3d_rotatable_hold(d, ix, Pei_m[j]))
                p3_y.append(ym); p3_w.append(0.65)
                n_mano_p3 += 1

    # Add SO(3) Rotated Rare-Tag Donor
    rng = np.random.default_rng(14)
    so3_specs = [
        (PALM_TO_IDX["hampalmu"],  +45.0, PALM_TO_IDX["hampalmur"], 140, {"hamextfingeru", "hamextfingeror", "hamextfingero", "hamextfingerur"}),
        (PALM_TO_IDX["hampalmd"],  -45.0, PALM_TO_IDX["hampalmdr"], 140, {"hamextfingerul", "hamextfingeril", "hamextfingeru"}),
        (PALM_TO_IDX["hampalml"], +180.0, PALM_TO_IDX["hampalmr"],  140, {"hamextfingeril", "hamextfingeri", "hamextfingeru", "hamextfingerl"}),
        (PALM_TO_IDX["hampalmu"],  +90.0, PALM_TO_IDX["hampalmr"],  100, {"hamextfingeru", "hamextfingerul", "hamextfingero", "hamextfingeril"}),
    ]
    for sc_c, deg, dst_c, n_a, pref_ef in so3_specs:
        pl = raw_eu_single[sc_c]
        if not pl: continue
        pr_p = np.array([4.5 if (et in pref_ef) else 1.0 for _, _, et, _ in pl], np.float64); pr_p /= pr_p.sum()
        picks = rng.choice(len(pl), size=min(n_a, len(pl)), replace=False, p=pr_p)
        Xei_pick = np.asarray([extract_efd_invariant_hold(pl[int(i)][0], pl[int(i)][1]) for i in picks], np.float32)
        Pei_pick = pred_efd_inv(Xei_pick)
        for j_p, idx_c in enumerate(picks):
            d_r = so3_axial_roll_clip(pl[int(idx_c)][0], deg)
            p3_X.append(extract_pure3d_rotatable_hold(d_r, pl[int(idx_c)][1], Pei_pick[j_p]))
            p3_y.append(dst_c); p3_w.append(0.75)

    p3_X = np.asarray(p3_X, np.float32); p3_y = np.asarray(p3_y, np.int64); p3_w = np.asarray(p3_w, np.float32)
    tc_p3 = Counter(p3_y.tolist())
    sw_p3 = np.clip(np.array([(1.0 / tc_p3[c]) ** 0.50 for c in p3_y], np.float32) * p3_w, 0.25, 4.0); sw_p3 /= sw_p3.mean()
    m_p3_svc = make_pipeline(StandardScaler(), SVC(C=3.0, probability=True, max_iter=8000, random_state=0)).fit(p3_X, p3_y, svc__sample_weight=sw_p3)
    m_p3_lgb = lgb.LGBMClassifier(n_estimators=320, learning_rate=0.05, num_leaves=24, subsample=0.85, colsample_bytree=0.75,
                                  n_jobs=8, random_state=0, verbose=-1).fit(p3_X, p3_y, sample_weight=sw_p3)

    # 16-Pair Dedicated Boundary Rerankers
    pair_rerankers = {}
    for ta, tb in RERANK_PAIRS_16:
        ia, ib = PALM_TO_IDX[ta], PALM_TO_IDX[tb]
        mask = (y_tr == ia) | (y_tr == ib)
        if np.sum(y_tr == ia) >= 6 and np.sum(y_tr == ib) >= 6:
            Xp = Xg_tr[mask]; yp = (y_tr[mask] == ib).astype(np.int64)
            cl_svc = make_pipeline(StandardScaler(), SVC(C=2.5, probability=True, class_weight="balanced", max_iter=6000, random_state=0)).fit(Xp, yp)
            cl_lgb = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=16, class_weight="balanced", n_jobs=6, random_state=0, verbose=-1).fit(Xp, yp)
            pair_rerankers[(ia, ib)] = (cl_svc, cl_lgb)

    print(f"  All v14 models (Pure3D MANO={n_mano_p3}) + {len(pair_rerankers)} pairwise rerankers trained in {time.time()-tm:.1f}s!", flush=True)

    bundle = {
        "vit_sc": vit_sc, "vit_pca": vit_pca,
        "efd_svc": efd_svc, "efd_lda": efd_lda, "efd_lgb": efd_lgb, "efd_mlp": efd_mlp,
        "efd_inv_svc": efd_inv_svc, "efd_inv_lgb": efd_inv_lgb,
        "m_svc_f": m_svc_f, "m_svc_g": m_svc_g, "m_svc_eu": m_svc_eu,
        "m_lgb_g": m_lgb_g, "m_lgb_eu": m_lgb_eu, "m_cat_g": m_cat_g, "m_et_g": m_et_g,
        "m_mlp_f": m_mlp_f, "m_mlp_g": m_mlp_g,
        "m_p3_svc": m_p3_svc, "m_p3_lgb": m_p3_lgb,
        "pair_rerankers": pair_rerankers,
        "log_prior": log_prior, "prior_real": prior_real,
    }
    joblib.dump(bundle, str(ck_dir / "signphono_single_v14.joblib"), compress=3)
    print(f"[SignPhono-Single v14 SAVED in {time.time()-t0:.1f}s]", flush=True)


if __name__ == "__main__":
    main()
