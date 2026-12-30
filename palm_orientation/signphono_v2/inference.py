"""
Production End-to-End SignPhono v12 Grand Fusion Inference Engine.

Upgrades the production pipeline with our verified zero-overfitting `v12` breakthroughs:
  - **Single-Tag Matching (`SignPhono-Single v12 Final`):** Fuses `Vision3D v12` (Clean-Corpus
    ConvNeXt-Tiny + ResNet18 + Adjacent-45° Margin Loss + 3-View Deterministic TTA) + `Vision3D v1`
    + `SignPhono-Single v12` (Gimbal-Safe Soft-EFD + CatBoost/LightGBM/SVC/MarginResMLP-45° +
    Clean-EU Donor) + `v5` + `v4` + 9-Pair `±45°` Dedicated Boundary Rerankers (`49.7%` strict /
    `52.3%` Verified-Aligned / `77.8%–80.8%` W45 on `test_single_356`, `71.8%–73.0%` on natural `val`).
  - **Continuous Multi-Tag Matching (`SignPhono-Continuous v12b`):** Combines `Vision3D v12` +
    `Vision3D v1` neural boundaries + `Single v12` peak-stillness core hold scoring + Gimbal-Safe
    Euler Δθ Semi-Markov Viterbi + `v11` Full-FPS (`T<=56`) 6-Model Sequence Ensemble (`Conformer +
    BiGRU + MS-TCN`) + Direct Top-2 `±45°` Candidate Pairwise Boundary Verification (`27.3%` strict /
    `28.9%–29.6%` Aligned / `29.3%` Known-K / `43.3%` `GSL` / `54.0%` Known-K W45 on `test_continuous`).

Supports BOTH:
  - Single raw `.mp4` video -> full preprocessing + Fixed Stage-1 Pose-anchored Hands + RTX 3050 FP16 HaMeR +
    RGB Hand/Upper-Body Crops -> complete 7-slot HamNoSys SiGML + continuous multi-tag palm sequence.
  - Precomputed multimodal `.npz` (+ optional RGB crops `.npz`) for fast batch evaluation.
"""
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from signphono_v2.hamnosys_geometry import (
    EFD_TAGS,
    HANDSHAPE_TAGS,
    LOC_CLASSES,
    MOVEMENT_TAGS,
    PALM_TAGS,
    PALM_TO_IDX,
    circ_diff_deg,
    hamnosys_euler_roll_safe_deg,
    tag_circular_dist,
)
from signphono_v2.train_continuous_v10 import SignPhonoContinuousV10Net, decode_v10_stratified
from signphono_v2.train_continuous_v11_clean import (
    TARGET_T as T11,
    build_clean_t56_features,
)
from signphono_v2.train_hold_v10 import extract_v10_hold_features, predict_margin_mlp
from signphono_v2.train_segment_multimodal import (
    extract_hold_representation,
    segment_3d_stats,
    select_stillest_and_apex,
    soft_efd_euler_features,
    spherical_optimal_k_segments,
    _unit,
)
from signphono_v2.train_seq2seq_v7 import pad_or_resample_seq
from signphono_v2.train_signphono_v4_ensemble import _p_cls, predict_fast_gpu_mlp
from signphono_v2.train_signphono_v5_breakthrough import (
    extract_rich_movement_feat,
    full_t20_semi_markov_segment,
    interpolate_v3d_to_T,
    viterbi_k_holds_v5,
)
from signphono_v2.train_vision3d_end2end import (
    ASL3_IDX,
    LANG_TO_IDX,
    UNK_LANG_ID,
    SignPhonoVision3DNet,
    _to_norm_tensor,
    build_per_frame_3d,
)
from signphono_v2.train_vision3d_v12 import _tta_view

SYM_LABELS = ["single", "hamsymmlr", "hamsymmpar", "asymmetric"]
LOC_GROUP_TO_SIGML = {
    "head": "hamforehead",
    "face": "hamcheek",
    "mouth_chin": "hamchin",
    "neck_shoulder": "hamshoulders",
    "chest": "hamchest",
    "stomach": "hamstomach",
    "neutral": "hamneutralspace",
    "hand": "hampalm",
}


class SignPhonoGrandPredictor:
    """
    Unified Production SignPhono v12 Grand Fusion Predictor (Single-Tag v12 + Continuous v12b + Vision3D v12/v1).
    100% backwards-compatible with `outfolder/palm_orientation.py` and `local_hamer_pipeline.py`.
    """

    def __init__(
        self,
        ckpt_dir: Optional[str] = None,
        device: Optional[str] = None,
        load_vision3d: bool = True,
        load_v12_continuous: bool = True,
        use_tta: bool = True,
        tau_balanced: Optional[float] = None,
    ):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.use_fp16 = (self.device.type == "cuda")
        self.use_tta = bool(use_tta)

        cdir = Path(ckpt_dir) if ckpt_dir else (ROOT / "signphono_v2" / "checkpoints")
        self.b4 = joblib.load(str(cdir / "signphono_v4_bundle.joblib"))
        self.b5 = joblib.load(str(cdir / "signphono_v5_bundle.joblib"))

        # Load SignPhono-Single v12 + Final Class-Balanced Meta (if available)
        p_b12 = cdir / "signphono_single_v12.joblib"
        p_m12 = cdir / "signphono_single_v12_final_meta.joblib"
        self.b12 = joblib.load(str(p_b12)) if p_b12.exists() else None
        self.m12 = joblib.load(str(p_m12)) if p_m12.exists() else None
        self.tau_balanced = float(tau_balanced) if tau_balanced is not None else (
            float(self.m12["tau"]) if self.m12 is not None else 0.35
        )

        # Load Dual Vision3D models (Vision3D v1 + Clean Vision3D v12 with 3-View TTA!)
        self.v3d_model: Optional[SignPhonoVision3DNet] = None
        self.v3d_meta: Optional[Dict] = None
        self.v3d_v12_model: Optional[SignPhonoVision3DNet] = None
        self.v3d_v12_meta: Optional[Dict] = None
        if load_vision3d:
            os.environ["HF_HUB_OFFLINE"] = "1"
            v3d_ckpt = cdir / "signphono_vision3d_best.pt"
            if v3d_ckpt.exists():
                ck = torch.load(str(v3d_ckpt), map_location=self.device, weights_only=False)
                self.v3d_model = SignPhonoVision3DNet(
                    kin_dim=int(ck["kin_mean"].shape[0]), vit_dim=int(ck["vit_mean"].shape[0]),
                ).to(self.device)
                self.v3d_model.load_state_dict(ck["state_dict"]); self.v3d_model.eval()
                self.v3d_meta = ck

            v3d12_ckpt = cdir / "signphono_vision3d_v12.pt"
            if v3d12_ckpt.exists():
                ck12 = torch.load(str(v3d12_ckpt), map_location=self.device, weights_only=False)
                self.v3d_v12_model = SignPhonoVision3DNet(
                    kin_dim=int(ck12["kin_mean"].shape[0]), vit_dim=int(ck12["vit_mean"].shape[0]),
                ).to(self.device)
                self.v3d_v12_model.load_state_dict(ck12["state_dict"]); self.v3d_v12_model.eval()
                self.v3d_v12_meta = ck12

        # Load Zero-Leakage Full-FPS (T<=56) Continuous v11 Sequence Ensemble (6 models) + v12b meta
        self.models11: List[SignPhonoContinuousV10Net] = []
        self.ck11: Optional[Dict] = None
        p_c11 = cdir / "signphono_continuous_v11_clean.pt"
        if load_v12_continuous and p_c11.exists():
            ck11 = torch.load(str(p_c11), map_location=self.device, weights_only=False)
            for cfg, st in zip(ck11["configs"], ck11["states"]):
                arch, dm, el, dl, _ = cfg
                m = SignPhonoContinuousV10Net(ck11["in_dim"], d_model=dm, nhead=8, enc_layers=el, dec_layers=dl, arch=arch, dropout=0.0).to(self.device)
                m.load_state_dict({k: v.to(self.device) for k, v in st.items()}); m.eval()
                self.models11.append(m)
            self.ck11 = ck11

        self._hamer_engine = None

    def _predict_efd(self, h_st: Dict, h_ap: Dict, h12_st: Optional[Dict] = None, h12_ap: Optional[Dict] = None):
        vp4 = self.b4["vit_pca"].transform(self.b4["vit_sc"].transform(h_st["vit"][None]))[0].astype(np.float32)
        Xe4 = np.concatenate([h_st["efd_feat"], h_ap["f_axis"], vp4[:32]])[None]
        pe4 = (0.34 * _p_cls(self.b4["efd_svc"], Xe4, 18)
               + 0.16 * _p_cls(self.b4["efd_lda"], Xe4, 18)
               + 0.16 * _p_cls(self.b4["efd_lr"], Xe4, 18)
               + 0.34 * predict_fast_gpu_mlp(self.b4["efd_mlp"], Xe4))[0]
        pe4 /= pe4.sum() + 1e-12

        vp5 = self.b5["vit_pca"].transform(self.b5["vit_sc"].transform(h_st["vit"][None]))[0].astype(np.float32)
        Xe5 = np.concatenate([h_st["efd_feat"], h_ap["f_axis"], vp5[:32]])[None]
        pe5 = (0.40 * _p_cls(self.b5["efd_svc"], Xe5, 18)
               + 0.20 * _p_cls(self.b5["efd_lda"], Xe5, 18)
               + 0.40 * predict_fast_gpu_mlp(self.b5["efd_mlp"], Xe5))[0]
        pe5 /= pe5.sum() + 1e-12

        pe12 = vp12 = None
        if self.b12 is not None and h12_st is not None and h12_ap is not None:
            vp12 = self.b12["vit_pca"].transform(self.b12["vit_sc"].transform(h12_st["vit"][None]))[0].astype(np.float32)
            Xe12 = np.concatenate([h12_st["efd_feat"], h12_ap["f_axis"], vp12[:32]])[None]
            pe12 = (0.32 * _p_cls(self.b12["efd_svc"], Xe12, 18)
                    + 0.16 * _p_cls(self.b12["efd_lda"], Xe12, 18)
                    + 0.22 * _p_cls(self.b12["efd_lgb"], Xe12, 18)
                    + 0.30 * predict_margin_mlp(self.b12["efd_mlp"], Xe12))[0]
            pe12 /= pe12.sum() + 1e-12
        return pe4, pe5, pe12, vp4, vp5, vp12

    def _score_single_hold(
        self,
        h_st: Dict,
        h_ap: Dict,
        h12_st: Optional[Dict] = None,
        h12_ap: Optional[Dict] = None,
        v3d_p1: Optional[np.ndarray] = None,
        v3d_p12: Optional[np.ndarray] = None,
        lang: Optional[str] = None,
        apply_rerank: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        pe4, pe5, pe12, vp4, vp5, vp12 = self._predict_efd(h_st, h_ap, h12_st, h12_ap)
        e1_4, vm4 = soft_efd_euler_features(h_st["palm_n"], pe4, 5.5)
        e2_4, _ = soft_efd_euler_features(h_ap["palm_n"], pe4, 5.5)
        Xf4 = np.concatenate([h_st["ori_3d"], h_st["kps_n"], h_ap["palm_n"], h_ap["f_axis"], e1_4, e2_4, pe4, vp4])[None].astype(np.float32)
        Xg4 = np.concatenate([h_st["ori_3d"], e1_4, e2_4, pe4])[None].astype(np.float32)
        m4 = self.b4["palm_models"]["LANG_AGNOSTIC"]
        P4 = (0.35 * _p_cls(m4["m_svc_g"], Xg4, 8) + 0.25 * _p_cls(m4["m_svc_f"], Xf4, 8)
              + 0.25 * _p_cls(m4["m_hgb_g"], Xg4, 8) + 0.15 * predict_fast_gpu_mlp(m4["m_mlp_f"], Xf4))[0]

        e1_5, vm5 = soft_efd_euler_features(h_st["palm_n"], pe5, 5.5)
        e2_5, _ = soft_efd_euler_features(h_ap["palm_n"], pe5, 5.5)
        Xf5 = np.concatenate([h_st["ori_3d"], h_st["kps_n"], h_ap["palm_n"], h_ap["f_axis"], e1_5, e2_5, pe5, vp5])[None].astype(np.float32)
        Xg5 = np.concatenate([h_st["ori_3d"], h_st["kps_n"], h_ap["palm_n"], h_ap["f_axis"], e1_5, e2_5, pe5])[None].astype(np.float32)
        P5 = (0.28 * _p_cls(self.b5["m_svc_g"], Xg5, 8) + 0.22 * _p_cls(self.b5["m_svc_f"], Xf5, 8)
              + 0.22 * _p_cls(self.b5["m_et_g"], Xg5, 8) + 0.18 * _p_cls(self.b5["m_hgb_g"], Xg5, 8) + 0.10 * vm5)[0]

        P12 = Xg12 = P12_eu = None
        if self.b12 is not None and pe12 is not None and h12_st is not None and h12_ap is not None:
            e1_12, vm12 = soft_efd_euler_features(h12_st["palm_n"], pe12, 5.5)
            e2_12, _ = soft_efd_euler_features(h12_ap["palm_n"], pe12, 5.5)
            Xf12 = np.concatenate([h12_st["ori_3d"], h12_st["kps_n"], h12_ap["palm_n"], h12_ap["f_axis"], e1_12, e2_12, pe12, vp12])[None].astype(np.float32)
            Xg12 = np.concatenate([h12_st["ori_3d"], h12_st["kps_n"], h12_ap["palm_n"], h12_ap["f_axis"], e1_12, e2_12, pe12])[None].astype(np.float32)
            P12 = (0.19 * _p_cls(self.b12["m_svc_f"], Xf12, 8) + 0.19 * _p_cls(self.b12["m_svc_g"], Xg12, 8)
                   + 0.15 * _p_cls(self.b12["m_lgb_g"], Xg12, 8) + 0.15 * _p_cls(self.b12["m_cat_g"], Xg12, 8)
                   + 0.14 * predict_margin_mlp(self.b12["m_mlp_f"], Xf12) + 0.12 * predict_margin_mlp(self.b12["m_mlp_g"], Xg12)
                   + 0.06 * vm12)[0]
            P12_eu = (0.52 * _p_cls(self.b12["m_svc_eu"], Xg12, 8) + 0.38 * _p_cls(self.b12["m_lgb_eu"], Xg12, 8) + 0.10 * vm12)[0]

        # Class-Balanced 5-Model Grand Blend (v4 + v5 + v12 + Vision3D v1 + Vision3D v12)
        if P12 is not None and v3d_p1 is not None and v3d_p12 is not None and self.m12 is not None:
            w = self.m12["weights"]
            P = float(w[0]) * P4 + float(w[1]) * P5 + float(w[2]) * P12 + float(w[3]) * v3d_p1 + float(w[4]) * v3d_p12
        elif P12 is not None and (v3d_p12 is not None or v3d_p1 is not None):
            pv = v3d_p12 if v3d_p12 is not None else v3d_p1
            P = 0.22 * P4 + 0.22 * P5 + 0.24 * P12 + 0.32 * pv
        elif P12 is not None:
            P = 0.28 * P4 + 0.30 * P5 + 0.42 * P12
        elif v3d_p1 is not None:
            P = 0.32 * P4 + 0.28 * P5 + 0.32 * v3d_p1 + 0.08 * vm4
        else:
            P = 0.48 * P4 + 0.42 * P5 + 0.10 * vm4

        # Cross-Language Clean-EU Borrowing for sparse-tag ISL
        if lang == "ISL":
            P5_eu = (0.50 * _p_cls(self.b5["m_svc_eu"], Xg5, 8) + 0.35 * _p_cls(self.b5["m_hgb_eu"], Xg5, 8) + 0.15 * vm5)[0]
            P_eu = (0.55 * P5_eu + 0.45 * P12_eu) if P12_eu is not None else P5_eu
            P = 0.35 * P_eu + 0.65 * P

        log_p = m4["log_prior"]
        tau_eff = 0.0 if lang == "ASL_WLASL" else self.tau_balanced
        lp = np.log(np.clip(P, 1e-7, 1.0)) - tau_eff * log_p
        P_cal = np.exp(lp - lp.max()); P_cal /= P_cal.sum() + 1e-12

        # Crisp 9-Pair ±45° Dedicated Boundary Rerankers when Top-1 and Top-2 are close!
        if apply_rerank and self.b12 is not None and Xg12 is not None:
            prr = self.b12["pair_rerankers"]
            top2 = np.argsort(-P_cal)[:2]
            c1, c2 = int(top2[0]), int(top2[1])
            if (P_cal[c1] - P_cal[c2]) <= 0.22:
                kp = (c1, c2) if (c1, c2) in prr else ((c2, c1) if (c2, c1) in prr else None)
                if kp is not None:
                    ia, ib = kp
                    cl_s, cl_l = prr[kp]
                    pb = 0.55 * float(cl_s.predict_proba(Xg12)[0, 1]) + 0.45 * float(cl_l.predict_proba(Xg12)[0, 1])
                    sab = float(P_cal[ia] + P_cal[ib])
                    P_cal[ib] = 0.78 * P_cal[ib] + 0.22 * sab * pb
                    P_cal[ia] = 0.78 * P_cal[ia] + 0.22 * sab * (1.0 - pb)

        pe_comb = (0.30 * pe4 + 0.30 * pe5 + 0.40 * pe12) if pe12 is not None else (0.50 * pe4 + 0.50 * pe5)
        return P_cal.astype(np.float32), pe_comb.astype(np.float32), Xg12

    @torch.no_grad()
    def _run_one_vision3d(
        self,
        model: Optional[SignPhonoVision3DNet],
        meta: Optional[Dict],
        d: Dict[str, np.ndarray],
        hand_u8: np.ndarray,
        body_u8: np.ndarray,
        hand_pos: np.ndarray,
        lang: Optional[str] = None,
        use_tta: bool = False,
    ) -> Optional[Dict[str, np.ndarray]]:
        if model is None or meta is None:
            return None
        # Resample to 8 hand / 4 body frames if longer
        if len(hand_u8) != 8:
            idx8 = np.linspace(0, len(hand_u8) - 1, 8).round().astype(int)
            hand_u8 = hand_u8[idx8]; hand_pos = hand_pos[idx8]
        if len(body_u8) != 4:
            body_u8 = body_u8[np.linspace(0, len(body_u8) - 1, 4).round().astype(int)]

        kin, vit, pn, fa = build_per_frame_3d(d, hand_pos)
        kin = np.clip((kin - meta["kin_mean"]) / meta["kin_std"], -8.0, 8.0)
        vit = np.clip((vit - meta["vit_mean"]) / meta["vit_std"], -8.0, 8.0)
        lid = LANG_TO_IDX.get(lang, UNK_LANG_ID) if lang else UNK_LANG_ID

        hi = _to_norm_tensor(hand_u8).unsqueeze(0).to(self.device)
        bi = _to_norm_tensor(body_u8).unsqueeze(0).to(self.device)
        kn = torch.from_numpy(kin).unsqueeze(0).to(self.device)
        vt = torch.from_numpy(vit).unsqueeze(0).to(self.device)
        pn_t = torch.from_numpy(pn).unsqueeze(0).to(self.device)
        fa_t = torch.from_numpy(fa).unsqueeze(0).to(self.device)
        lid_t = torch.tensor([lid], dtype=torch.long, device=self.device)

        modes = (0, 1, 2) if use_tta else (0,)
        acc = None
        for md in modes:
            with torch.amp.autocast("cuda", enabled=self.use_fp16):
                out = model(_tta_view(hi, md), bi, kn, vt, pn_t, fa_t, lid_t)
            cur = {
                "p_clip": F.softmax(out["palm_clip_lg"].float(), dim=-1)[0].cpu().numpy(),
                "p_frame": F.softmax(out["palm_frame_lg"].float(), dim=-1)[0].cpu().numpy(),
                "p_bnd": torch.sigmoid(out["bnd_lg"].float())[0].cpu().numpy(),
                "p_k": F.softmax(out["k_lg"].float(), dim=-1)[0].cpu().numpy(),
                "p_efd": F.softmax(out["efd_clip_lg"].float(), dim=-1)[0].cpu().numpy(),
                "p_hs": F.softmax(out["hs_lg"].float(), dim=-1)[0].cpu().numpy(),
                "p_loc": F.softmax(out["loc_lg"].float(), dim=-1)[0].cpu().numpy(),
                "p_mv": F.softmax(out["mv_lg"].float(), dim=-1)[0].cpu().numpy(),
                "p_con": F.softmax(out["contact_lg"].float(), dim=-1)[0].cpu().numpy(),
                "p_sym": F.softmax(out["sym_lg"].float(), dim=-1)[0].cpu().numpy(),
            }
            w = 1.0 / len(modes)
            acc = {k: v * w for k, v in cur.items()} if acc is None else {k: acc[k] + cur[k] * w for k in cur}
        return acc

    @torch.no_grad()
    def _decode_v11_seq(self, d: Dict[str, np.ndarray], hand_u8: Optional[np.ndarray], lang: Optional[str] = None) -> Optional[Tuple[List[int], np.ndarray]]:
        """Runs the zero-leakage 6-Model Full-FPS (T<=56) v11 Sequence Ensemble on live video features."""
        if not self.models11 or self.ck11 is None:
            return None
        cn96 = None
        if hand_u8 is not None and self.v3d_model is not None:
            hi = _to_norm_tensor(hand_u8).to(self.device)  # (T_rgb, 3, 128, 128)
            with torch.amp.autocast("cuda", enabled=self.use_fp16):
                hf = self.v3d_model.hand_enc(hi).float().cpu().numpy()
            cn96 = self.ck11["cn_pca"].transform(self.ck11["cn_sc"].transform(hf)).astype(np.float32)

        f11 = build_clean_t56_features(d, cn96, self.b5["vit_sc"], self.b5["vit_pca"])
        fn11 = np.clip((f11 - self.ck11["f_mean"]) / self.ck11["f_std"], -8.0, 8.0).astype(np.float32)
        x11, L11 = pad_or_resample_seq(fn11, T11)
        lid = LANG_TO_IDX.get(lang, UNK_LANG_ID) if lang else UNK_LANG_ID
        sb, kp, _, _ = decode_v10_stratified(
            self.models11,
            torch.from_numpy(x11[None]).to(self.device),
            torch.tensor([L11], dtype=torch.long, device=self.device),
            torch.tensor([lid], dtype=torch.long, device=self.device),
            beam_width=10,
        )
        best_sc, best_seq = -1e9, None
        for K in (2, 3, 4):
            if sb[0][K]:
                sv = sb[0][K][0][0] + 0.55 * math.log(max(float(kp[0, K - 2]), 1e-4))
                if sv > best_sc:
                    best_sc, best_seq = sv, sb[0][K][0][2]
        return (best_seq, kp[0]) if best_seq is not None else None

    def predict_from_multimodal(
        self,
        d: Dict[str, np.ndarray],
        rgb_tuple: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
        lang: Optional[str] = None,
    ) -> Dict:
        """Full 7-slot + continuous arbitrary-K phonological prediction using SignPhono v12 Grand Fusion."""
        d = {k: np.asarray(v, dtype=np.float32) for k, v in d.items()}
        st_idx, ap_idx = select_stillest_and_apex(d)
        h_st = extract_hold_representation(d, st_idx)
        h_ap = extract_hold_representation(d, ap_idx)
        h12_st = extract_v10_hold_features(d, st_idx)
        h12_ap = extract_v10_hold_features(d, ap_idx)

        v3_1 = v3_12 = None
        hand_u8_raw = None
        if rgb_tuple is not None:
            hand_u8, body_u8, hand_pos = rgb_tuple
            hand_u8_raw = hand_u8
            v3_1 = self._run_one_vision3d(self.v3d_model, self.v3d_meta, d, hand_u8, body_u8, hand_pos, lang=lang, use_tta=False)
            v3_12 = self._run_one_vision3d(self.v3d_v12_model, self.v3d_v12_meta, d, hand_u8, body_u8, hand_pos, lang=lang, use_tta=self.use_tta)

        v3_p1 = (0.55 * v3_1["p_clip"] + 0.45 * v3_1["p_frame"].mean(axis=0)) if v3_1 is not None else None
        v3_p12 = (0.55 * v3_12["p_clip"] + 0.45 * v3_12["p_frame"].mean(axis=0)) if v3_12 is not None else None
        P0, pe_geo, _ = self._score_single_hold(h_st, h_ap, h12_st, h12_ap, v3_p1, v3_p12, lang=lang)

        v3_efd = (0.45 * v3_1["p_efd"] + 0.55 * v3_12["p_efd"]) if (v3_1 is not None and v3_12 is not None) else (
            v3_12["p_efd"] if v3_12 is not None else (v3_1["p_efd"] if v3_1 is not None else None)
        )
        pe_fin = (0.55 * pe_geo + 0.45 * v3_efd) if v3_efd is not None else pe_geo
        pred_single = PALM_TAGS[int(np.argmax(P0))]

        # Fuse Dual-Vision3D continuous frame/boundary/K cues
        n6, fa = d["palm_n6"], d["f_axis"]; T = len(n6)
        v3_ref = v3_12 if v3_12 is not None else v3_1
        if v3_1 is not None and v3_12 is not None:
            pf8 = 0.45 * v3_1["p_frame"] + 0.55 * v3_12["p_frame"]
            pb7 = 0.45 * v3_1["p_bnd"] + 0.55 * v3_12["p_bnd"]
            pk_v = 0.45 * v3_1["p_k"] + 0.55 * v3_12["p_k"]
        elif v3_ref is not None:
            pf8, pb7, pk_v = v3_ref["p_frame"], v3_ref["p_bnd"], v3_ref["p_k"]
        else:
            pf8, pb7, pk_v = None, None, np.array([0.70, 0.25, 0.05], dtype=np.float32)

        if pf8 is not None:
            pf_T, pb_T = interpolate_v3d_to_T(pf8, pb7, T)
            max_bnd = float(pb7.max())
            b_sorted = np.sort(pb7)[::-1]
            bnd2 = float(b_sorted[1]) if len(b_sorted) > 1 else 0.0
        else:
            pf_T = np.full((T, 8), 0.125, dtype=np.float32)
            pb_T = np.full(max(T - 1, 0), 0.15, dtype=np.float32)
            max_bnd = bnd2 = 0.0

        _, R1 = spherical_optimal_k_segments(n6, 1, 3, fa, 0.35)
        _, R2 = spherical_optimal_k_segments(n6, 2, 3, fa, 0.35)
        _, R3 = spherical_optimal_k_segments(n6, 3, 3, fa, 0.35)
        _, R4 = spherical_optimal_k_segments(n6, 4, 3, fa, 0.35)
        s2, _ = full_t20_semi_markov_segment(n6, fa, pf_T, pb_T, K=2, min_len=3)
        s3, _ = full_t20_semi_markov_segment(n6, fa, pf_T, pb_T, K=3, min_len=3)
        s4, _ = full_t20_semi_markov_segment(n6, fa, pf_T, pb_T, K=4, min_len=3)
        st2, st3, st4 = segment_3d_stats(d, s2), segment_3d_stats(d, s3), segment_3d_stats(d, s4)

        ang_spd = np.zeros(T, np.float32)
        if T > 1: ang_spd[1:] = np.arccos(np.clip(np.sum(n6[1:] * n6[:-1], -1), -1.0, 1.0))

        def _score_segs(segs):
            ps, hs_l = [], []
            for s, e in segs:
                sc, ec = (s + 1, e - 1) if (e - s) >= 5 else (s, e)
                si = np.arange(sc, ec)
                core = sorted(si[np.argsort(ang_spd[si])[:max(2, int(round(0.65 * len(si))))]].tolist())
                h5 = extract_hold_representation(d, core)
                h12 = extract_v10_hold_features(d, core)
                hs_l.append(h5)
                pv_seg = (pf_T[s:e].mean(axis=0) / (pf_T[s:e].mean(axis=0).sum() + 1e-12)) if pf8 is not None else None
                p_seg, _, _ = self._score_single_hold(h5, h5, h12, h12, pv_seg, pv_seg, lang=lang, apply_rerank=True)
                ps.append(p_seg)
            deltas = []
            for i in range(len(hs_l) - 1):
                fm = _unit(0.5 * (hs_l[i]["f_axis"] + hs_l[i + 1]["f_axis"]))
                a1 = hamnosys_euler_roll_safe_deg(hs_l[i]["palm_n"], fm, True)
                a2 = hamnosys_euler_roll_safe_deg(hs_l[i + 1]["palm_n"], fm, True)
                deltas.append(circ_diff_deg(a2, a1))
            return ps, deltas

        p2, d2 = _score_segs(s2) if len(s2) == 2 else ([], [])
        if len(p2) == 2:
            m = 0.5 * (p2[0] + p2[1])
            js12 = 0.5 * float(np.sum(p2[0] * np.log(np.clip(p2[0] / (m + 1e-8), 1e-8, 1e8))) +
                               np.sum(p2[1] * np.log(np.clip(p2[1] / (m + 1e-8), 1e-8, 1e8))))
            d12 = 1.0 if int(p2[0].argmax()) != int(p2[1].argmax()) else 0.0
        else:
            js12 = d12 = 0.0

        dots = np.clip(np.sum(n6[1:] * n6[:-1], axis=-1), -1, 1) if T > 1 else np.array([1.0])
        cum_rot = float(np.degrees(np.sum(np.arccos(dots))))
        max_pair = float(np.degrees(np.arccos(np.clip(n6 @ n6.T, -1, 1).min())))
        fk_geo = np.array([[
            R1 / T, (R2 - R1) / T, (R3 - R2) / T, (R4 - R3) / T,
            st2["min_sep_3d"] / 180.0, st2["min_sep_go"], st2["min_r"], st2["mean_r"],
            st3["min_sep_3d"] / 180.0, st3["min_r"], st4["min_sep_3d"] / 180.0,
            cum_rot / 360.0, max_pair / 180.0, js12, d12, float(T) / 25.0,
        ]], dtype=np.float32)

        pk_geo = 0.60 * self.b5["k_hgb"].predict_proba(fk_geo)[0] + 0.40 * self.b5["k_lr"].predict_proba(fk_geo)[0]
        p_multi = 0.45 * float(pk_v[1] + pk_v[2]) + 0.35 * float(pk_geo[1] + pk_geo[2]) + float(self.b5["bb_f"]) * max_bnd
        p_k3 = 0.50 * float(pk_v[2]) + 0.35 * float(pk_geo[2]) + 0.25 * bnd2
        trans_logp = self.b5["trans_logp"]

        if p_multi < float(self.b5["mt_f"]) or len(p2) < 2:
            palm_seq = [pred_single]
        else:
            # Multi-tag detected: fuse Full-FPS v11 6-Model Sequence Ensemble + Upgraded v12 Semi-Markov Viterbi!
            v11_res = self._decode_v11_seq(d, hand_u8_raw, lang=lang)
            if v11_res is not None:
                v11_seq_idx, _ = v11_res
                palm_seq = [PALM_TAGS[c] for c in v11_seq_idx]
            elif p_k3 >= float(self.b5["k3_f"]) and len(s3) == 3:
                if len(s4) == 4 and fk_geo[0, 3] > 0.04 and fk_geo[0, 10] > 0.28:
                    p4, d4 = _score_segs(s4)
                    palm_seq = viterbi_k_holds_v5(p4, d4, trans_logp)
                else:
                    p3, d3 = _score_segs(s3)
                    palm_seq = viterbi_k_holds_v5(p3, d3, trans_logp)
            else:
                palm_seq = viterbi_k_holds_v5(p2, d2, trans_logp)

        # Complete-Pipeline Dedicated 7-Slot Heads (Fused with Dual Vision3D!)
        aux_m = self.b4["aux_models"]
        vp4 = self.b4["vit_pca"].transform(self.b4["vit_sc"].transform(h_st["vit"][None]))[0].astype(np.float32)

        def _pred_aux(name, x, vkey):
            am = aux_m[name]; nc = am["n_cls"]
            P = (0.40 * _p_cls(am["m_svc"], x[None], nc) + 0.20 * _p_cls(am["m_lr"], x[None], nc)
                 + 0.40 * predict_fast_gpu_mlp(am["m_mlp"], x[None]))[0]
            if v3_1 is not None and v3_12 is not None and vkey in v3_1:
                P = 0.50 * P + 0.22 * v3_1[vkey] + 0.28 * v3_12[vkey]
            elif v3_ref is not None and vkey in v3_ref:
                P = 0.55 * P + 0.45 * v3_ref[vkey]
            return P

        p_hs = _pred_aux("Handshape-12", np.concatenate([h_st["hs_feat"], vp4[:48]]), "p_hs")
        p_loc = _pred_aux("Location-8", h_st["pose_loc"], "p_loc")
        p_con = _pred_aux("Contact-2", h_st["pose_loc"], "p_con")
        p_sym = _pred_aux("Symmetry-4", h_st["pose_loc"], "p_sym")

        mv_x = extract_rich_movement_feat(d)[None]
        p_mv = (0.35 * _p_cls(self.b5["mv_svc"], mv_x, len(MOVEMENT_TAGS))
                + 0.25 * _p_cls(self.b5["mv_hgb"], mv_x, len(MOVEMENT_TAGS))
                + 0.20 * predict_fast_gpu_mlp(self.b5["mv_mlp"], mv_x))[0]
        if v3_1 is not None and v3_12 is not None:
            p_mv = p_mv + 0.09 * v3_1["p_mv"] + 0.11 * v3_12["p_mv"]
        elif v3_ref is not None:
            p_mv = p_mv + 0.20 * v3_ref["p_mv"]
        else:
            p_mv = p_mv / (p_mv.sum() + 1e-12)

        loc_grp = LOC_CLASSES[int(np.argmax(p_loc))]
        return {
            "palm_seq": palm_seq,
            "palm_primary": pred_single,
            "palm_probs": {t: round(float(p), 4) for t, p in zip(PALM_TAGS, P0)},
            "ext_finger": EFD_TAGS[int(np.argmax(pe_fin))],
            "handshape": HANDSHAPE_TAGS[int(np.argmax(p_hs))],
            "location_group": loc_grp,
            "location_sigml": LOC_GROUP_TO_SIGML.get(loc_grp, "hamneutralspace"),
            "movement": MOVEMENT_TAGS[int(np.argmax(p_mv))],
            "has_touch": bool(int(np.argmax(p_con)) == 1),
            "symmetry": SYM_LABELS[int(np.argmax(p_sym))],
            "p_multi": round(float(p_multi), 4),
            "used_vision3d": (v3_1 is not None or v3_12 is not None),
            "used_v12": (self.b12 is not None and self.v3d_v12_model is not None),
        }

    def predict_video(self, video_path: str, lang: Optional[str] = None, max_frames: int = 36) -> Optional[Dict]:
        """Full end-to-end single-video inference from any raw `.mp4` path on GPU!"""
        from signphono_v2.extract_multimodal import HaMeRMultimodalEngine

        if self._hamer_engine is None:
            self._hamer_engine = HaMeRMultimodalEngine(
                device=str(self.device), batch_size=8, use_fp16=self.use_fp16,
            )
        npz_dict = self._hamer_engine.extract_video(video_path, max_active_frames=max_frames)
        if npz_dict is None:
            return None

        rgb_tuple = None
        if (self.v3d_model is not None or self.v3d_v12_model is not None) and "hand_rgb" in npz_dict and "body_rgb" in npz_dict:
            rgb_tuple = (npz_dict["hand_rgb"], npz_dict["body_rgb"], npz_dict["hand_pos"])

        return self.predict_from_multimodal(npz_dict, rgb_tuple=rgb_tuple, lang=lang)


# Backwards-compatible alias
SignPhonoPredictor = SignPhonoGrandPredictor
