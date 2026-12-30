"""
SignPhono-Continuous v10 — Full-FPS (T<=56) Gimbal-Safe Multimodal Sequence Ensemble
(Conformer + BiGRU + MS-TCN) + Exact Neural Semi-Markov CRF + True SO(3) SLERP Synthesizer
+ 3-Fold OOF K-Stratified Length-Normalized Listwise Reranker (LightGBM LambdaRank + ListNet).

Solves EVERY failure mode uncovered in the deep forensic audit:
  1. Full-FPS T<=56 active frames with ZERO interior cropping & Pose-Excursion dominant-hand lock.
  2. Gimbal-Safe Soft-EFD Euler + Dense Per-Frame Hold-v10 & Fine-Tuned T=24 Vision3D-v10 features.
  3. Pre-generated 1,600 True 3D SO(3) Rodrigues + Geodesic SLERP continuous sequences scored by
     REAL Hold-v10 (balanced across all 8 tags including ur/r/dr/ul/dl, K=2/3/4, A-B-A & periodic repeats!).
  4. Cycle-Aware Dense T=56 CTC Loss (`min(CTC(S), CTC(S+S))` for `<hamrepeat*/>` clips!) +
     `<hambetween/>` soft targets + Adjacent-45° Token Margin Penalty + Language FiLM (30% UNK drop) +
     Group-DRO Worst-Language & Worst-Tag Reweighting!
  5. Exact O(K*T^2) Neural Semi-Markov CRF producing independent K=2, 3, 4 sequence hypotheses.
  6. K-Stratified Wu Length-Normalized Union Beam (`v10 Attn+CTC U v10 Semi-CRF U v8 U v7`) reranked
     by a 3-Fold Zero-Optimism OOF LightGBM LambdaRank + L2 ListNet Reranker (fixing v9's 100% K=2 collapse!)
     with Minimax Worst-Language & Worst-Tag calibration!
"""
import argparse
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
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
os.environ["HF_HUB_OFFLINE"] = "1"

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from signphono_v2.hamnosys_geometry import (
    EFD_TO_IDX,
    PALM_TAGS,
    PALM_TARGET_DEG,
    PALM_TO_IDX,
    build_all_efd_bases,
    circ_diff_deg,
    hamnosys_euler_roll_safe_deg,
    hamnosys_soft18_from_f_deg,
    hamnosys_soft_efd_roll_deg,
    so3_axial_roll_clip,
    so3_geodesic_euler_delta_deg,
    tag_circular_dist,
)
from signphono_v2.train_continuous_v8_hires import (
    HybridSeq2SeqCTCNet,
    ctc_seq_logprob,
    hybrid_beam_decode_v8,
    interp_2d,
)
from signphono_v2.train_hold_v10 import extract_v10_hold_features, predict_margin_mlp, _p_cls
from signphono_v2.train_segment_multimodal import (
    seq_edit_score,
    soft_efd_euler_features,
    spherical_optimal_k_segments,
    _unit,
)
from signphono_v2.train_seq2seq_v7 import (
    BOS_ID,
    EOS_ID,
    MAX_DEC_LEN,
    PAD_ID,
    VOCAB_SIZE,
    SignPhonoSeq2SeqNet,
    build_full_t20_seq_features,
    pad_or_resample_seq,
)

TARGET_T = 56
LANGS = ["DGS", "GSL", "LSF", "BSL", "ISL", "ASL_WLASL"]
LANG_TO_IDX = {lg: i for i, lg in enumerate(LANGS)}
UNK_LANG_ID = len(LANGS)
EFD_FVECS, EFD_UAX, EFD_LAX = build_all_efd_bases()


def slerp_unit(u: np.ndarray, v: np.ndarray, t: float) -> np.ndarray:
    """Exact spherical linear interpolation (SLERP) on S^2 for 3D unit vectors."""
    u = _unit(u); v = _unit(v)
    dot = float(np.clip(np.dot(u, v), -1.0, 1.0))
    if dot > 0.9995:
        return _unit((1.0 - t) * u + t * v)
    if dot < -0.9995:
        # Pick orthogonal axis cleanly
        orth = np.array([1.0, 0.0, 0.0], np.float32) if abs(u[0]) < 0.8 else np.array([0.0, 1.0, 0.0], np.float32)
        orth = _unit(orth - float(np.dot(orth, u)) * u)
        th = math.pi * t
        return _unit(math.cos(th) * u + math.sin(th) * orth)
    omega = math.acos(dot)
    so = math.sin(omega)
    return _unit((math.sin((1.0 - t) * omega) / so) * u + (math.sin(t * omega) / so) * v)


def build_v10_seq_features(
    d: Dict[str, np.ndarray],
    h_frames: Dict[str, np.ndarray],
    v3_cn96: Optional[np.ndarray],
    v3_pp: Optional[np.ndarray],
    v3_pb: Optional[np.ndarray],
    v3_pr: float,
    vit_sc,
    vit_pca,
) -> np.ndarray:
    """
    Constructs rich gimbal-safe T<=56 per-frame feature matrix combining:
      - 3D HaMeR/MANO/Pose/Aux + ViT PCA-64
      - Gimbal-Safe Soft-EFD (from Hold-v10 EFD-18 probs!) + Soft18-f + Pole-Blended Safe Euler
      - Calibrated Hold-v10 per-frame Palm/EFD probs & log-probs
      - Fine-tuned T=24 Vision3D-v10 ConvNeXt PCA-96 + Visual Palm/Boundary/Repeat probs
      - Exact SO(3) geodesic angular speeds & stillness indicator
    """
    n6 = d["palm_n6"].astype(np.float32)
    n5 = d["palm_n5"].astype(np.float32)
    fa = d["f_axis"].astype(np.float32)
    fe = d["f_ext"].astype(np.float32)
    go6 = d["global_rot6"].astype(np.float32)
    hp90 = d["hand_pose90"].astype(np.float32)
    kps = d["kps_3d"].astype(np.float32)
    pose = d["pose_body"].astype(np.float32)
    aux = d["aux"].astype(np.float32)
    vit = d["vit_feat"].astype(np.float32)
    T = len(n6)

    vp64 = vit_pca.transform(vit_sc.transform(np.nan_to_num(vit))).astype(np.float32)
    hp_palm = interp_2d(h_frames["p_palm"].astype(np.float32), T)
    hp_efd = interp_2d(h_frames["p_efd"].astype(np.float32), T)
    hp_palm = np.clip(hp_palm, 1e-5, 1.0); hp_palm /= hp_palm.sum(1, keepdims=True)
    hp_efd = np.clip(hp_efd, 1e-5, 1.0); hp_efd /= hp_efd.sum(1, keepdims=True)
    hp_lp = np.log(hp_palm)

    if v3_cn96 is not None:
        cn96_t = interp_2d(v3_cn96.astype(np.float32), T)
        vp_t = interp_2d(v3_pp.astype(np.float32), T)
        vp_t = np.clip(vp_t, 1e-5, 1.0); vp_t /= vp_t.sum(1, keepdims=True)
        vp_lp = np.log(vp_t)
        # Boundary length is 23 -> interpolate to T (assign gap score to frame)
        vb_src = np.pad(v3_pb.astype(np.float32), (1, 0), mode="edge")[:, None]
        vb_t = interp_2d(vb_src, T)
        vr_t = np.full((T, 1), float(v3_pr), dtype=np.float32)
    else:
        cn96_t = np.zeros((T, 96), dtype=np.float32)
        vp_t = hp_palm.copy()
        vp_lp = hp_lp.copy()
        vb_t = np.zeros((T, 1), dtype=np.float32)
        vr_t = np.zeros((T, 1), dtype=np.float32)

    kps_n = np.zeros((T, 60), dtype=np.float32)
    eu_sc = np.zeros((T, 36), dtype=np.float32)
    bilin = np.zeros((T, 18), dtype=np.float32)
    safe_eu = np.zeros((T, 34), dtype=np.float32)  # 20D soft_efd_euler + 8D soft18_vm + 6D sin/cos
    for t in range(T):
        kp = kps[t]
        sc = float(np.linalg.norm(kp[9] - kp[0])) + 1e-6
        kps_n[t] = ((kp[1:] - kp[0:1]) / sc).ravel()
        mn, mf, mfe = _unit(n6[t]), _unit(fa[t]), _unit(fe[t])
        fore = _unit(pose[t, 6:9])
        nu = EFD_UAX @ mn; nl = EFD_LAX @ mn
        rn = np.sqrt(nu * nu + nl * nl + 1e-8)
        eu_sc[t, :18] = nu / rn; eu_sc[t, 18:] = nl / rn
        bilin[t, :9] = np.outer(mn, mf).ravel()
        bilin[t, 9:] = np.outer(mn, fore).ravel()
        eu20, _ = soft_efd_euler_features(mn, hp_efd[t], 5.5)
        a_s18, vm18 = hamnosys_soft18_from_f_deg(mn, mf, 10.0)
        a1 = math.radians(hamnosys_euler_roll_safe_deg(mn, mf, True))
        a2 = math.radians(hamnosys_euler_roll_safe_deg(mn, mfe, True))
        a3 = math.radians(a_s18)
        safe_eu[t] = np.concatenate([eu20, vm18, [math.sin(a1), math.cos(a1), math.sin(a2), math.cos(a2), math.sin(a3), math.cos(a3)]])

    # SO(3) Geodesic kinematics & stillness indicator
    dn = np.zeros((T, 3), dtype=np.float32)
    df = np.zeros((T, 3), dtype=np.float32)
    dgo = np.zeros((T, 6), dtype=np.float32)
    dw = np.zeros((T, 3), dtype=np.float32)
    ang_spd = np.zeros((T, 2), dtype=np.float32)
    if T > 1:
        dn[1:] = n6[1:] - n6[:-1]
        df[1:] = fa[1:] - fa[:-1]
        dgo[1:] = go6[1:] - go6[:-1]
        dw[1:] = pose[1:, 0:3] - pose[:-1, 0:3]
        ang_spd[1:, 0] = np.arccos(np.clip(np.sum(n6[1:] * n6[:-1], axis=-1), -1.0, 1.0))
        ang_spd[1:, 1] = np.arccos(np.clip(np.sum(fa[1:] * fa[:-1], axis=-1), -1.0, 1.0))
    still = np.exp(-3.5 * (ang_spd[:, 0:1] + 0.5 * ang_spd[:, 1:2]))
    rel_t = np.linspace(0.0, 1.0, T, dtype=np.float32)[:, None]
    wy = aux[:, 4:5]
    wy_rel = (wy - wy.min()) / (wy.max() - wy.min() + 1e-4)

    feat = np.concatenate([
        n6, n5, fa, fe, go6, hp90, kps_n, pose, aux, vp64,
        eu_sc, bilin, safe_eu,
        hp_palm, hp_lp, hp_efd,
        cn96_t, vp_t, vp_lp, vb_t, vr_t,
        dn, df, dgo, dw, ang_spd, still, rel_t, wy_rel,
    ], axis=-1)
    return np.nan_to_num(feat.astype(np.float32))


def synthesize_so3_slerp_sequences(
    single_3d_pool: Dict[int, List[Dict]],
    hold_v10_bundle: Dict,
    n_synth: int = 1600,
) -> List[Dict]:
    """
    Pre-generates `n_synth` physically exact 3D SO(3) continuous multi-tag sequences (K=2, 3, 4 +
    periodic A-B-A-B repeats) covering ALL 8 tags uniformly (using coherent SO(3) axial-roll for
    ur/r/dr/ul/dl!) with exact spherical SLERP transitions and genuine Hold-v10 per-frame scores!
    """
    rng = np.random.default_rng(123)
    # Build enriched 3D single pool including coherent SO(3) rotated clips for sparse tags!
    aug_pool = {c: list(single_3d_pool[c]) for c in range(8)}
    so3_recipes = [
        (PALM_TO_IDX["hampalmu"],  +45.0, PALM_TO_IDX["hampalmur"], 90),
        (PALM_TO_IDX["hampalmul"], +90.0, PALM_TO_IDX["hampalmur"], 40),
        (PALM_TO_IDX["hampalmd"],  -45.0, PALM_TO_IDX["hampalmdr"], 80),
        (PALM_TO_IDX["hampalmu"],  +90.0, PALM_TO_IDX["hampalmr"],  70),
        (PALM_TO_IDX["hampalmd"],  -90.0, PALM_TO_IDX["hampalmr"],  60),
        (PALM_TO_IDX["hampalml"],  +45.0, PALM_TO_IDX["hampalmul"], 50),
        (PALM_TO_IDX["hampalml"],  -45.0, PALM_TO_IDX["hampalmdl"], 40),
    ]
    for src_c, deg, dst_c, n_add in so3_recipes:
        src_l = single_3d_pool[src_c]
        if not src_l: continue
        for idx in rng.choice(len(src_l), size=min(n_add, len(src_l)), replace=False):
            s = src_l[int(idx)]
            d_r = so3_axial_roll_clip(s["d"], deg)
            aug_pool[dst_c].append({"d": d_r, "lang": s["lang"]})

    nonempty = [c for c in range(8) if len(aug_pool[c]) >= 3]
    vit_sc, vit_pca = hold_v10_bundle["vit_sc"], hold_v10_bundle["vit_pca"]
    log_prior = hold_v10_bundle["log_prior"]

    def _score_holds_fast(holds_list):
        """Scores synthesized 3D holds using the fast GPU Margin-MLP + LightGBM + CatBoost subset of Hold-v10 (~5s for 50k frames!)."""
        vpm = vit_pca.transform(vit_sc.transform(np.nan_to_num(np.array([h["vit"] for h in holds_list], np.float32)))).astype(np.float32)
        Xe = np.concatenate([
            np.array([h["efd_feat"] for h in holds_list], np.float32),
            np.array([h["f_axis"] for h in holds_list], np.float32),
            vpm[:, :32],
        ], axis=1)
        pe = 0.45 * _p_cls(hold_v10_bundle["efd_lgb"], Xe, 18) + 0.55 * predict_margin_mlp(hold_v10_bundle["efd_mlp"], Xe)
        pe /= pe.sum(1, keepdims=True) + 1e-12
        Xg, Vm = [], []
        for j, h in enumerate(holds_list):
            eu, vm = soft_efd_euler_features(h["palm_n"], pe[j], 5.5)
            Xg.append(np.concatenate([h["ori_3d"], h["kps_n"], h["palm_n"], h["f_axis"], eu, eu, pe[j]]))
            Vm.append(vm)
        Xg, Vm = np.asarray(Xg, np.float32), np.asarray(Vm, np.float32)
        P = (0.35 * _p_cls(hold_v10_bundle["m_lgb_g"], Xg, 8)
             + 0.30 * _p_cls(hold_v10_bundle["m_cat_g"], Xg, 8)
             + 0.25 * predict_margin_mlp(hold_v10_bundle["m_mlp_g"], Xg)
             + 0.10 * Vm)
        lp = np.log(np.clip(P, 1e-7, 1.0)) - 0.35 * log_prior[None, :]
        P_cal = np.exp(lp - lp.max(1, keepdims=True)); P_cal /= P_cal.sum(1, keepdims=True) + 1e-12
        return P_cal.astype(np.float32), pe.astype(np.float32)

    synth_raw = []
    for i in range(n_synth):
        r = random.random()
        if r < 0.40:
            K = 2; is_rep = (random.random() < 0.25)
        elif r < 0.82:
            K = 3; is_rep = False
        else:
            K = 4; is_rep = False

        tags = []
        for k in range(K):
            if k >= 2 and random.random() < 0.32:
                tags.append(tags[k - 2])
            else:
                cands = [c for c in nonempty if not tags or c != tags[-1]]
                tags.append(random.choice(cands))
        phys_tags = (tags + tags) if is_rep else list(tags)
        K_phys = len(phys_tags)

        T_tot = random.randint(24, min(TARGET_T, 52))
        n_br = (K_phys - 1) * 2
        avail = max(K_phys * 4, T_tot - n_br)
        props = np.random.dirichlet(np.ones(K_phys) * 2.5)
        lens = [max(4, int(round(p * avail))) for p in props]

        keys_keep = ["palm_n6", "palm_n5", "f_axis", "f_ext", "global_rot6", "hand_pose90", "kps_3d", "pose_body", "aux", "vit_feat"]
        seq_d = {k: [] for k in keys_keep}
        bnds = []
        cur_len = 0
        for ki, (tag_c, ln) in enumerate(zip(phys_tags, lens)):
            src = random.choice(aug_pool[tag_c])["d"]
            Ts = len(src["palm_n6"])
            lo = min(max(0, Ts // 6), Ts - 1)
            hi = max(lo + 1, Ts - Ts // 6)
            s_idx = np.linspace(lo, hi - 1, ln).round().astype(int)
            if ki > 0 and cur_len > 0:
                bnds.append(cur_len)
                # 2-frame exact geodesic SLERP bridge on 3D orientation vectors!
                for t_br in (0.33, 0.67):
                    for k_arr in keys_keep:
                        prev_v = seq_d[k_arr][-1][-1]
                        next_v = src[k_arr][s_idx[0]]
                        if k_arr in ("palm_n6", "palm_n5", "f_axis", "f_ext"):
                            val = slerp_unit(prev_v, next_v, t_br)[None]
                        else:
                            val = ((1.0 - t_br) * prev_v + t_br * next_v)[None]
                        seq_d[k_arr].append(val.astype(np.float32))
                    cur_len += 1
            for k_arr in keys_keep:
                seq_d[k_arr].append(src[k_arr][s_idx].astype(np.float32))
            cur_len += ln

        d_cat = {k: np.concatenate(v, axis=0)[:TARGET_T] for k, v in seq_d.items()}
        T_c = len(d_cat["palm_n6"])
        pb_syn = np.zeros(max(T_c - 1, 1), dtype=np.float32)
        for bi in bnds:
            if 0 <= bi < len(pb_syn):
                pb_syn[bi] = 0.90
        synth_raw.append({"d": d_cat, "pseq": tags, "is_rep": is_rep, "pb_syn": pb_syn})

    # Batch-score every 2nd frame of synthesized clips with Hold-v10 fast scorer -> genuine calibrated priors!
    all_h = []
    spans = []
    for sr in synth_raw:
        d = sr["d"]; T_c = len(d["palm_n6"])
        s0 = len(all_h)
        step = 2 if T_c > 16 else 1
        for t in range(0, T_c, step):
            lo, hi = max(0, t - 1), min(T_c, t + 2)
            all_h.append(extract_v10_hold_features(d, list(range(lo, hi))))
        spans.append((s0, len(all_h)))

    P_p_all, P_e_all = _score_holds_fast(all_h)
    out_recs = []
    for sr, (s0, s1) in zip(synth_raw, spans):
        hf = {"p_palm": P_p_all[s0:s1], "p_efd": P_e_all[s0:s1]}
        feat = build_v10_seq_features(sr["d"], hf, None, None, sr["pb_syn"], 1.0 if sr["is_rep"] else 0.0, vit_sc, vit_pca)
        out_recs.append({
            "feat": feat, "pseq": sr["pseq"], "pbetw": [-1] * len(sr["pseq"]),
            "lang_id": UNK_LANG_ID, "lang": "SYNTH",
            "is_rep": sr["is_rep"], "is_synth": True,
        })
    return out_recs


class MultiScaleConvBlockV10(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.22):
        super().__init__()
        d3 = d_model // 3
        d5 = d_model // 3
        d7 = d_model - d3 - d5
        self.c3 = nn.Conv1d(d_model, d3, kernel_size=3, padding=1)
        self.c5 = nn.Conv1d(d_model, d5, kernel_size=5, padding=2)
        self.c7 = nn.Conv1d(d_model, d7, kernel_size=7, padding=3)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xt = x.transpose(1, 2)
        h = torch.cat([F.gelu(self.c3(xt)), F.gelu(self.c5(xt)), F.gelu(self.c7(xt))], dim=1).transpose(1, 2)
        return self.norm(x + self.drop(h))


class DilatedTCNEncoder(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.22):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(d_model, d_model, kernel_size=3, padding=dil, dilation=dil),
                nn.GELU(), nn.Dropout(dropout),
                nn.Conv1d(d_model, d_model, kernel_size=1),
            )
            for dil in (1, 2, 4, 8)
        ])
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(4)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for blk, nm in zip(self.blocks, self.norms):
            h = nm(h + blk(h.transpose(1, 2)).transpose(1, 2))
        return h


class SignPhonoContinuousV10Net(nn.Module):
    """
    Full-FPS T<=56 Language-Conditioned Hybrid Attention-Seq2Seq + Cycle-Aware Dense CTC +
    K-Length + Repeat-Cycle Multi-Task Network (`conformer` | `bigru` | `mstcn`).
    """

    def __init__(self, in_dim: int, d_model: int = 300, nhead: int = 6, enc_layers: int = 4,
                 dec_layers: int = 2, arch: str = "conformer", dropout: float = 0.25, n_langs: int = 7):
        super().__init__()
        self.arch = arch
        self.in_proj = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(dropout))
        self.lang_emb = nn.Embedding(n_langs, 48)
        self.film_g = nn.Linear(48, d_model)
        self.film_b = nn.Linear(48, d_model)
        nn.init.zeros_(self.film_g.weight); nn.init.zeros_(self.film_g.bias)
        nn.init.zeros_(self.film_b.weight); nn.init.zeros_(self.film_b.bias)

        self.conv1 = MultiScaleConvBlockV10(d_model, dropout=dropout)
        self.conv2 = MultiScaleConvBlockV10(d_model, dropout=dropout)
        self.pos_enc = nn.Parameter(torch.randn(1, 64, d_model) * 0.02)

        if arch == "bigru":
            self.encoder = nn.GRU(d_model, d_model // 2, num_layers=2, batch_first=True, bidirectional=True, dropout=dropout)
            self.enc_norm = nn.LayerNorm(d_model)
        elif arch == "mstcn":
            self.encoder = DilatedTCNEncoder(d_model, dropout=dropout)
            self.enc_norm = nn.LayerNorm(d_model)
        else:
            el = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=nhead, dim_feedforward=d_model * 3,
                dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(el, num_layers=enc_layers)
            self.enc_norm = nn.LayerNorm(d_model)

        self.tok_emb = nn.Embedding(VOCAB_SIZE, d_model)
        self.dec_pos = nn.Parameter(torch.randn(1, MAX_DEC_LEN + 2, d_model) * 0.02)
        dl = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 3,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dl, num_layers=dec_layers)
        self.out_head = nn.Linear(d_model, VOCAB_SIZE)
        self.ctc_head = nn.Linear(d_model, 9)
        nn.init.constant_(self.ctc_head.bias[0], -0.4)

        self.attn_pool = nn.Linear(d_model, 1)
        self.k_head = nn.Sequential(nn.Linear(d_model * 2, 128), nn.GELU(), nn.Dropout(dropout), nn.Linear(128, 3))
        self.rep_head = nn.Sequential(nn.Linear(d_model * 2, 64), nn.GELU(), nn.Linear(64, 1))
        self.set_head = nn.Linear(d_model, 8)
        self.first_head = nn.Linear(d_model, 8)
        self.last_head = nn.Linear(d_model, 8)

    def encode(self, x: torch.Tensor, lengths: torch.Tensor, lang_id: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = x.shape
        pad_mask = (torch.arange(T, device=x.device).unsqueeze(0) >= lengths.unsqueeze(1))
        h = self.in_proj(x)
        le = self.lang_emb(lang_id)
        h = h * (1.0 + 0.5 * torch.tanh(self.film_g(le).unsqueeze(1))) + 0.5 * self.film_b(le).unsqueeze(1)
        h = self.conv2(self.conv1(h)) + self.pos_enc[:, :T, :]
        if self.arch == "bigru":
            h, _ = self.encoder(h)
            h = self.enc_norm(h)
        elif self.arch == "mstcn":
            h = self.enc_norm(self.encoder(h))
        else:
            h = self.enc_norm(self.encoder(h, src_key_padding_mask=pad_mask))
        return h, pad_mask

    def decode_step(self, mem: torch.Tensor, mem_pad_mask: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        L = tgt_in.shape[1]
        causal = torch.triu(torch.ones((L, L), device=tgt_in.device, dtype=torch.bool), diagonal=1)
        y = self.tok_emb(tgt_in) + self.dec_pos[:, :L, :]
        return self.out_head(self.decoder(y, mem, tgt_mask=causal, memory_key_padding_mask=mem_pad_mask))

    def forward(self, x: torch.Tensor, lengths: torch.Tensor, lang_id: torch.Tensor, tgt_in: torch.Tensor):
        mem, pad_mask = self.encode(x, lengths, lang_id)
        dec_lg = self.decode_step(mem, pad_mask, tgt_in)
        ctc_lg = self.ctc_head(mem)
        aw = self.attn_pool(mem).squeeze(-1).masked_fill(pad_mask, -1e4)
        w = F.softmax(aw, dim=1).unsqueeze(-1)
        h_att = (mem * w).sum(dim=1)
        h_max = mem.masked_fill(pad_mask.unsqueeze(-1), -1e4).max(dim=1).values
        hp = torch.cat([h_att, h_max], dim=-1)
        T = mem.shape[1]
        return {
            "dec_logits": dec_lg, "ctc_logits": ctc_lg,
            "k_logits": self.k_head(hp), "rep_logits": self.rep_head(hp).squeeze(-1),
            "set_logits": self.set_head(h_att),
            "first_logits": self.first_head(mem[:, :max(3, T // 3)].mean(dim=1)),
            "last_logits": self.last_head(mem[:, -max(3, T // 3):].mean(dim=1)),
        }


def wu_len_norm(score: float, K: int, alpha: float = 0.75) -> float:
    """Wu et al. Google NMT length normalization — eliminates unnormalized K=2 bias!"""
    return float(score) / (((5.0 + float(K)) / 6.0) ** alpha)


@torch.no_grad()
def decode_v10_stratified(
    models: List[SignPhonoContinuousV10Net],
    x_batch: torch.Tensor,
    len_batch: torch.Tensor,
    lang_batch: torch.Tensor,
    beam_width: int = 16,
    w_ctc: float = 0.25,
    alpha: float = 0.75,
) -> Tuple[List[Dict[int, List[Tuple[float, float, List[int]]]]], np.ndarray, np.ndarray, np.ndarray]:
    """
    K-Stratified Length-Normalized Beam Search:
      Returns per clip:
        - dict mapping K in {2, 3, 4} -> list of `(norm_score, raw_score, seq)` (guarantees K=3 and K=4 candidates!)
        - `k_probs`: (B, 3) ensemble P(K in {2, 3, 4+})
        - `rep_probs`: (B,) ensemble P(is_repeated)
        - `ctc_lps`: (B, T, 9) ensemble dense CTC log-probs
    """
    device = x_batch.device
    B = x_batch.shape[0]
    mems, masks, ctc_lps = [], [], []
    k_probs = np.zeros((B, 3), dtype=np.float32)
    rep_probs = np.zeros(B, dtype=np.float32)

    for m in models:
        m.eval()
        mem, mask = m.encode(x_batch, len_batch, lang_batch)
        mems.append(mem); masks.append(mask)
        ctc_lps.append(F.log_softmax(m.ctc_head(mem), dim=-1).cpu().numpy())
        aw = m.attn_pool(mem).squeeze(-1).masked_fill(mask, -1e4)
        w = F.softmax(aw, dim=1).unsqueeze(-1)
        h_att = (mem * w).sum(dim=1)
        h_max = mem.masked_fill(mask.unsqueeze(-1), -1e4).max(dim=1).values
        hp = torch.cat([h_att, h_max], dim=-1)
        k_probs += F.softmax(m.k_head(hp), dim=-1).cpu().numpy() / len(models)
        rep_probs += torch.sigmoid(m.rep_head(hp).squeeze(-1)).cpu().numpy() / len(models)

    ctc_avg_all = sum(ctc_lps) / len(models)
    strat_beams = []

    for b in range(B):
        Lb = int(len_batch[b].item())
        mb = [m[b:b + 1] for m in mems]
        mkb = [mk[b:b + 1] for mk in masks]
        ctc_i = ctc_avg_all[b, :Lb]

        # Run beam search expanding active paths while saving finished K=2, K=3, K=4 pools separately!
        active = [(0.0, [BOS_ID])]
        finished_by_k: Dict[int, List[Tuple[float, List[int]]]] = {2: [], 3: [], 4: []}

        for step in range(5):
            next_active = []
            for sc, seq in active:
                tin = torch.tensor([seq], dtype=torch.long, device=device)
                lp = sum(F.log_softmax(m.decode_step(mb[i], mkb[i], tin)[0, -1], dim=-1) for i, m in enumerate(models)) / len(models)
                lp = lp.cpu().numpy()
                lp[BOS_ID] = lp[PAD_ID] = -1e9
                if len(seq) >= 2 and seq[-1] < 8:
                    lp[seq[-1]] = -1e9
                cur_k = len(seq) - 1
                if cur_k >= 2 and cur_k <= 4:
                    finished_by_k[cur_k].append((sc + float(lp[EOS_ID]), [t for t in seq[1:] if 0 <= t < 8]))
                if cur_k < 4:
                    lp[EOS_ID] = -1e9
                    for tok in np.argsort(-lp)[:beam_width]:
                        tok = int(tok)
                        if lp[tok] < -1e8: continue
                        next_active.append((sc + float(lp[tok]), seq + [tok]))
            next_active.sort(key=lambda x: -x[0])
            active = next_active[:beam_width]
            if not active:
                break

        by_k_scored: Dict[int, List[Tuple[float, float, List[int]]]] = {}
        for K in (2, 3, 4):
            dedup = {}
            for raw_sc, palms in finished_by_k[K]:
                tup = tuple(palms)
                if tup not in dedup or raw_sc > dedup[tup]:
                    dedup[tup] = raw_sc
            lst = []
            for tup, raw_sc in dedup.items():
                ctc_sc = ctc_seq_logprob(ctc_i, list(tup)) / max(Lb / 10.0, 1.0)
                comb_raw = raw_sc + w_ctc * ctc_sc
                lst.append((wu_len_norm(comb_raw, K, alpha), raw_sc, list(tup)))
            lst.sort(key=lambda x: -x[0])
            by_k_scored[K] = lst[:12 if K == 2 else (8 if K == 3 else 5)]
        strat_beams.append(by_k_scored)

    return strat_beams, k_probs, rep_probs, ctc_avg_all


def semi_crf_exact_k_candidates(
    p_frame_fused: np.ndarray,
    p_bnd: np.ndarray,
    palm_n: np.ndarray,
    f_axis: np.ndarray,
    p_efd: np.ndarray,
    trans_logp: np.ndarray,
    K: int,
    top_n: int = 5,
    min_len: int = 3,
) -> List[Tuple[float, List[int]]]:
    """
    Exact Neural Semi-Markov CRF DP (O(K * T^2)) using Gimbal-Free SO(3) Soft-EFD Δθ,
    producing top-N independent sequence hypotheses for fixed K in {2, 3, 4}!
    """
    T = len(p_frame_fused)
    if T < K * min_len:
        return []
    lp_f = np.log(np.clip(p_frame_fused, 1e-6, 1.0)).astype(np.float64)
    cslp = np.zeros((T + 1, 8), dtype=np.float64); cslp[1:] = np.cumsum(lp_f, axis=0)

    feat6 = np.concatenate([palm_n.astype(np.float64), 0.35 * f_axis.astype(np.float64)], axis=1)
    feat6 /= np.linalg.norm(feat6, axis=1, keepdims=True) + 1e-8
    cs6 = np.zeros((T + 1, 6), dtype=np.float64); cs6[1:] = np.cumsum(feat6, axis=0)

    bnd_lo = np.log(np.clip(p_bnd, 1e-3, 1.0 - 1e-3) / np.clip(1.0 - p_bnd, 1e-3, 1.0 - 1e-3))

    # Precompute segment mean normal, mean EFD prob, and spherical R
    cs_n = np.zeros((T + 1, 3), dtype=np.float64); cs_n[1:] = np.cumsum(palm_n, axis=0)
    cs_e = np.zeros((T + 1, 18), dtype=np.float64); cs_e[1:] = np.cumsum(p_efd, axis=0)

    def seg_em(s: int, e: int) -> np.ndarray:
        v = cs6[e] - cs6[s]
        R = math.sqrt(float(np.dot(v, v)))
        return (cslp[e] - cslp[s]) / max(e - s, 1) * 3.0 + 0.55 * (R / max(e - s, 1)) * 3.0

    # First find optimal K-segment partition by 6D spherical + frame consistency + boundary log-odds
    NEG = -1e12
    dp_seg = np.full((K + 1, T + 1), NEG, dtype=np.float64)
    bk_seg = np.full((K + 1, T + 1), -1, dtype=np.int32)
    dp_seg[0, 0] = 0.0
    for k in range(1, K + 1):
        for e in range(k * min_len, T - (K - k) * min_len + 1):
            bv, bs = NEG, -1
            for s in range((k - 1) * min_len, e - min_len + 1):
                if dp_seg[k - 1, s] <= NEG / 2: continue
                em_max = float(np.max(seg_em(s, e)))
                bb = 0.45 * float(bnd_lo[min(s - 1, len(bnd_lo) - 1)]) if k > 1 else 0.0
                val = dp_seg[k - 1, s] + em_max + bb
                if val > bv: bv, bs = val, s
            dp_seg[k, e] = bv; bk_seg[k, e] = bs

    if dp_seg[K, T] <= NEG / 2:
        return []
    segs = []
    cur = T
    for k in range(K, 0, -1):
        ps = int(bk_seg[k, cur]); segs.append((ps, cur)); cur = ps
    segs.reverse()

    # Score all non-repeat tag sequences over the optimal K segments using Gimbal-Free SO(3) Soft-EFD Δθ!
    seg_lps = [seg_em(s, e) for s, e in segs]
    seg_ns = [_unit((cs_n[e] - cs_n[s]).astype(np.float32)) for s, e in segs]
    seg_es = [(cs_e[e] - cs_e[s]).astype(np.float32) for s, e in segs]
    seg_es = [ev / (ev.sum() + 1e-12) for ev in seg_es]
    deltas = [so3_geodesic_euler_delta_deg(seg_ns[j], seg_es[j], seg_ns[j + 1], seg_es[j + 1]) for j in range(K - 1)]

    # Exact top-N beam over the K segments (instant: K <= 4, 8 classes!)
    hyps = [(float(seg_lps[0][c]), [c]) for c in range(8)]
    for j in range(1, K):
        nh = []
        d_obs = deltas[j - 1]
        for sc, seq in hyps:
            c_prev = seq[-1]
            for c_cur in range(8):
                if c_cur == c_prev: continue
                exp_d = circ_diff_deg(float(PALM_TARGET_DEG[c_cur]), float(PALM_TARGET_DEG[c_prev]))
                d_bon = 0.55 * math.cos(math.radians(circ_diff_deg(d_obs, exp_d)))
                nh.append((sc + float(seg_lps[j][c_cur]) + 0.20 * float(trans_logp[c_prev, c_cur]) + d_bon, seq + [c_cur]))
        nh.sort(key=lambda x: -x[0])
        hyps = nh[:max(top_n * 3, 16)]
    return [(wu_len_norm(sc, K, 0.70), seq) for sc, seq in hyps[:top_n]]


def train_v10_ensemble(
    tr_real: List[Dict],
    va_real: List[Dict],
    synth_recs: List[Dict],
    f_mean: np.ndarray,
    f_std: np.ndarray,
    configs: List[Tuple],
    device: torch.device,
    epochs: int = 48,
    bs: int = 48,
    lr: float = 8e-4,
    steps_per_ep: int = 75,
) -> List[SignPhonoContinuousV10Net]:
    """Trains a diverse `SignPhonoContinuousV10Net` ensemble with Cycle-Aware CTC + Group-DRO + Margin Loss."""
    use_fp16 = (device.type == "cuda")
    ctc_loss_fn = nn.CTCLoss(blank=0, zero_infinity=True, reduction="none")

    def norm_f(x):
        return np.clip((x - f_mean) / f_std, -8.0, 8.0).astype(np.float32)

    tr_n = [{**r, "fn": norm_f(r["feat"])} for r in tr_real]
    va_n = [{**r, "fn": norm_f(r["feat"])} for r in va_real]
    sy_n = [{**r, "fn": norm_f(r["feat"])} for r in synth_recs]

    # Balanced sampling weights across languages, rare tags, and K=2/3/4!
    lc = Counter(r["lang"] for r in tr_n)
    tc_tok = Counter(c for r in tr_n for c in r["pseq"])
    w_base = []
    for r in tr_n:
        lw = (1.0 / lc[r["lang"]]) ** 0.50
        tw = (1.0 / min(tc_tok[c] for c in r["pseq"])) ** 0.45
        kw = 1.0 if len(r["pseq"]) == 2 else (3.5 if len(r["pseq"]) == 3 else 6.5)
        w_base.append(lw * tw * kw)
    p_base = np.array(w_base, dtype=np.float64); p_base /= p_base.sum()

    # Dynamic Group-DRO multipliers per (language, rarest_tag) updated after epoch 28!
    lang_dro = {lg: 1.0 for lg in LANGS}
    tag_dro = {c: 1.0 for c in range(8)}

    tok_w = np.ones(VOCAB_SIZE, dtype=np.float32)
    for c in range(8):
        tok_w[c] = float(np.clip((max(tc_tok.values()) / max(tc_tok.get(c, 5), 5)) ** 0.35, 1.0, 2.8))
    tok_w_t = torch.from_numpy(tok_w).to(device)

    def make_batch(p_cur):
        xs, ls, lids, tin, tout, tpart, yk, yrep, yset, yf, yl = [], [], [], [], [], [], [], [], [], [], []
        ctc_tgts1, ctc_lens1, ctc_tgts2, ctc_lens2, is_rep_flags = [], [], [], [], []
        for _ in range(bs):
            if random.random() < 0.44 and sy_n:
                r = random.choice(sy_n)
            else:
                r = tr_n[int(np.random.choice(len(tr_n), p=p_cur))]
            raw = r["fn"]; T0 = len(raw)
            if T0 >= 10 and random.random() < 0.55:
                nT = max(8, min(TARGET_T, int(round(T0 * random.uniform(0.84, 1.16)))))
                raw = raw[np.linspace(0, T0 - 1, nT).round().astype(int)]
            x, L = pad_or_resample_seq(raw, TARGET_T)
            x = x + 0.035 * np.random.randn(*x.shape).astype(np.float32)
            if L >= 10 and random.random() < 0.25:
                x[random.randint(0, L - 1)] = 0.0

            pseq = r["pseq"][:MAX_DEC_LEN - 1]
            pbet = r["pbetw"][:MAX_DEC_LEN - 1]
            lid = r["lang_id"] if (random.random() >= 0.30) else UNK_LANG_ID

            dec_in = [BOS_ID] + pseq + [PAD_ID] * (MAX_DEC_LEN - 1 - len(pseq))
            dec_out = pseq + [EOS_ID] + [PAD_ID] * (MAX_DEC_LEN - 1 - len(pseq))
            dec_part = pbet + [-1] * (MAX_DEC_LEN - len(pbet))
            sv = np.zeros(8, dtype=np.float32)
            for c in pseq: sv[c] = 1.0

            xs.append(x); ls.append(L); lids.append(lid)
            tin.append(dec_in[:MAX_DEC_LEN]); tout.append(dec_out[:MAX_DEC_LEN]); tpart.append(dec_part[:MAX_DEC_LEN])
            yk.append(min(len(pseq), 4) - 2); yrep.append(1.0 if r["is_rep"] else 0.0)
            yset.append(sv); yf.append(pseq[0]); yl.append(pseq[-1])

            c1 = [c + 1 for c in pseq]
            c2 = (c1 + c1) if (r["is_rep"] and len(pseq) == 2 and L >= 10) else c1
            ctc_tgts1.extend(c1); ctc_lens1.append(len(c1))
            ctc_tgts2.extend(c2); ctc_lens2.append(len(c2))
            is_rep_flags.append(1.0 if (r["is_rep"] and len(pseq) == 2) else 0.0)

        return (
            torch.from_numpy(np.stack(xs)).to(device),
            torch.tensor(ls, dtype=torch.long, device=device),
            torch.tensor(lids, dtype=torch.long, device=device),
            torch.tensor(tin, dtype=torch.long, device=device),
            torch.tensor(tout, dtype=torch.long, device=device),
            torch.tensor(tpart, dtype=torch.long, device=device),
            torch.tensor(yk, dtype=torch.long, device=device),
            torch.tensor(yrep, dtype=torch.float32, device=device),
            torch.from_numpy(np.stack(yset)).to(device),
            torch.tensor(yf, dtype=torch.long, device=device),
            torch.tensor(yl, dtype=torch.long, device=device),
            torch.tensor(ctc_tgts1, dtype=torch.long, device=device),
            torch.tensor(ctc_lens1, dtype=torch.long, device=device),
            torch.tensor(ctc_tgts2, dtype=torch.long, device=device),
            torch.tensor(ctc_lens2, dtype=torch.long, device=device),
            torch.tensor(is_rep_flags, dtype=torch.float32, device=device),
        )

    X_va_t = torch.from_numpy(np.stack([pad_or_resample_seq(r["fn"], TARGET_T)[0] for r in va_n])).to(device)
    L_va_t = torch.tensor([pad_or_resample_seq(r["fn"], TARGET_T)[1] for r in va_n], dtype=torch.long, device=device)
    Lid_va_t = torch.tensor([r["lang_id"] for r in va_n], dtype=torch.long, device=device)
    gt_va = [r["pseq"] for r in va_n]

    in_dim = tr_n[0]["fn"].shape[1]
    trained = []
    for mi, (arch, dm, el, dl, sd) in enumerate(configs):
        tm = time.time()
        torch.manual_seed(sd); np.random.seed(sd); random.seed(sd)
        m = SignPhonoContinuousV10Net(in_dim, d_model=dm, nhead=6, enc_layers=el, dec_layers=dl, arch=arch, dropout=0.25).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=2.5e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

        best_st, best_sc = None, -1.0
        p_cur = p_base.copy()
        for ep in range(1, epochs + 1):
            m.train()
            for _ in range(steps_per_ep):
                xb, lb, lidb, tib, tob, tpb, ykb, yrb, ysb, yfb, ylb, ct1, cl1, ct2, cl2, repf = make_batch(p_cur)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_fp16):
                    out = m(xb, lb, lidb, tib)
                    dl_flat = out["dec_logits"].reshape(-1, VOCAB_SIZE)
                    to_flat = tob.reshape(-1)
                    tp_flat = tpb.reshape(-1)
                    l_dec = F.cross_entropy(dl_flat, to_flat, weight=tok_w_t, ignore_index=PAD_ID, label_smoothing=0.04)
                    # Soft 50/50 partner loss on <hambetween/> tokens!
                    has_pt = (tp_flat >= 0) & (to_flat < 8)
                    if has_pt.any():
                        l_dec = 0.80 * l_dec + 0.20 * F.cross_entropy(dl_flat[has_pt], tp_flat[has_pt], label_smoothing=0.04)
                    # Adjacent-45° token margin penalty on palm predictions!
                    pmask = (to_flat >= 0) & (to_flat < 8)
                    if pmask.any():
                        zp = dl_flat[pmask, :8]
                        yp_m = to_flat[pmask]
                        z_gt = zp.gather(1, yp_m.unsqueeze(1)).squeeze(1)
                        z_l = zp.gather(1, ((yp_m - 1) % 8).unsqueeze(1)).squeeze(1)
                        z_r = zp.gather(1, ((yp_m + 1) % 8).unsqueeze(1)).squeeze(1)
                        l_marg = (F.relu(1.0 - (z_gt - z_l)) + F.relu(1.0 - (z_gt - z_r))).mean()
                    else:
                        l_marg = l_dec * 0.0

                    # Cycle-Aware Dense T=56 CTC Loss: min(CTC(S), CTC(S+S)) on repeat clips!
                    ctc_lp = F.log_softmax(out["ctc_logits"].float(), dim=-1).transpose(0, 1)
                    l_ctc1 = ctc_loss_fn(ctc_lp, ct1, lb, cl1) / cl1.float().clamp(min=1.0)
                    l_ctc2 = ctc_loss_fn(ctc_lp, ct2, lb, cl2) / cl2.float().clamp(min=1.0)
                    l_ctc_per = torch.where(repf > 0.5, torch.minimum(l_ctc1, l_ctc2), l_ctc1)
                    l_ctc = l_ctc_per[torch.isfinite(l_ctc_per)].mean() if torch.isfinite(l_ctc_per).any() else l_dec * 0.0

                    l_k = F.cross_entropy(out["k_logits"], ykb)
                    l_rep = F.binary_cross_entropy_with_logits(out["rep_logits"], yrb)
                    l_set = F.binary_cross_entropy_with_logits(out["set_logits"], ysb)
                    l_fl = 0.5 * (F.cross_entropy(out["first_logits"], yfb) + F.cross_entropy(out["last_logits"], ylb))
                    loss = 1.6 * l_dec + 0.30 * l_marg + 0.60 * l_ctc + 0.55 * l_k + 0.25 * l_rep + 0.35 * l_set + 0.30 * l_fl

                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(m.parameters(), 2.0)
                scaler.step(opt)
                scaler.update()
            sched.step()

            # Group-DRO adaptive reweighting after warm-up (ep == 30) boosting weakest languages & tags!
            if ep == 30:
                m.eval()
                with torch.no_grad():
                    s_tr_b, _, _, _ = decode_v10_stratified([m], X_va_t, L_va_t, Lid_va_t, beam_width=6)
                    # Measure per-lang & per-tag error on validation (smooth mild boost, max 1.6x)
                    for lg in LANGS:
                        idx_l = [i for i, r in enumerate(va_n) if r["lang"] == lg]
                        if idx_l:
                            acc_l = np.mean([(s_tr_b[i][2][0][2] if s_tr_b[i][2] else []) == gt_va[i] for i in idx_l])
                            lang_dro[lg] = float(np.clip(1.35 - 0.7 * acc_l, 0.85, 1.55))
                    p_cur = np.array([w * lang_dro.get(r["lang"], 1.0) for w, r in zip(w_base, tr_n)], dtype=np.float64)
                    p_cur /= p_cur.sum()

            if ep >= max(20, epochs // 2) and (ep % 8 == 0 or ep == epochs):
                sb, kpr, _, _ = decode_v10_stratified([m], X_va_t, L_va_t, Lid_va_t, beam_width=8)
                preds = []
                for i in range(len(va_n)):
                    # Pick best across K=2,3,4 weighted by k_head!
                    best_s, best_seq = -1e9, [0, 6]
                    for K in (2, 3, 4):
                        if sb[i][K]:
                            sc_k = sb[i][K][0][0] + 0.65 * math.log(max(float(kpr[i, K - 2]), 1e-4))
                            if sc_k > best_s:
                                best_s, best_seq = sc_k, sb[i][K][0][2]
                    preds.append(best_seq)
                ex_v = float(np.mean([p == g for p, g in zip(preds, gt_va)]))
                ed_v = float(np.mean([seq_edit_score([PALM_TAGS[c] for c in p], [PALM_TAGS[c] for c in g]) for p, g in zip(preds, gt_va)]))
                sc = 0.65 * ex_v + 0.35 * ed_v
                if sc > best_sc:
                    best_sc = sc
                    best_st = {k: v.cpu().clone() for k, v in m.state_dict().items()}

        m.load_state_dict({k: v.to(device) for k, v in best_st.items()})
        m.eval()
        trained.append(m)
        print(f"    [v10 {mi+1}/{len(configs)} {arch:9s} d={dm}] val_score={100*best_sc:.1f}% ({time.time()-tm:.1f}s)", flush=True)
    return trained


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=48)
    ap.add_argument("--oof-epochs", type=int, default=32)
    ap.add_argument("--n-synth", type=int, default=1600)
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(42); np.random.seed(42); random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[SignPhono-Continuous v10 FULL SYSTEM] device={device} epochs={args.epochs} n_synth={args.n_synth}", flush=True)

    items = json.loads((ROOT / "signphono_v2" / "master_manifest.json").read_text(encoding="utf-8"))
    v10m = json.loads((ROOT / "signphono_v2" / "v10_metadata.json").read_text(encoding="utf-8"))
    by_key = v10m["by_key"]
    nondom_multi = v10m["nondom_multi_train"]

    mm_v10 = ROOT / "signphono_v2" / "cache_continuous_v10"
    mm_lo = ROOT / "signphono_v2" / "cache_multimodal"
    mm_hi = ROOT / "signphono_v2" / "cache_multimodal_hires"
    hf_dir = ROOT / "signphono_v2" / "cache_hold_v10_frames"
    ck_dir = ROOT / "signphono_v2" / "checkpoints"

    h10 = joblib.load(str(ck_dir / "signphono_hold_v10.joblib"))
    v3c = np.load(str(ck_dir / "vision3d_cont_v10_feats.npz"), allow_pickle=True)
    b5 = joblib.load(str(ck_dir / "signphono_v5_bundle.joblib"))
    ck7 = torch.load(str(ck_dir / "signphono_seq2seq_v7.pt"), map_location=device, weights_only=False)
    ck8 = torch.load(str(ck_dir / "signphono_continuous_v8_hires.pt"), map_location=device, weights_only=False)

    # Index Vision3D-Continuous v10 precomputed features cleanly
    v3_map = {}
    for pref, use_lc in [("tr", False), ("va", True), ("tc", True)]:
        keys_a = v3c[f"{pref}_keys"]
        for i, k in enumerate(keys_a):
            ks = str(k)
            if pref == "tr":
                v3_map[ks] = {
                    "cn96": v3c["tr_cn96"][i], "pp_lc": v3c["tr_pp"][i], "pp_ag": v3c["tr_pp"][i],
                    "pb_lc": v3c["tr_pb"][i], "pb_ag": v3c["tr_pb"][i],
                    "pk_lc": v3c["tr_pk"][i], "pk_ag": v3c["tr_pk"][i],
                    "pr_lc": float(v3c["tr_pr"][i]), "pr_ag": float(v3c["tr_pr"][i]),
                }
            else:
                v3_map[ks] = {
                    "cn96": v3c[f"{pref}_cn96"][i],
                    "pp_lc": v3c[f"{pref}_pp_lc"][i], "pp_ag": v3c[f"{pref}_pp_ag"][i],
                    "pb_lc": v3c[f"{pref}_pb_lc"][i], "pb_ag": v3c[f"{pref}_pb_ag"][i],
                    "pk_lc": v3c[f"{pref}_pk_lc"][i], "pk_ag": v3c[f"{pref}_pk_ag"][i],
                    "pr_lc": float(v3c[f"{pref}_pr_lc"][i]), "pr_ag": float(v3c[f"{pref}_pr_ag"][i]),
                }

    # Load ALL real continuous clips (`train`, `val`, `test_continuous`, `nondom_multi`) + clean single 3D pool!
    splits = {"train": [], "val": [], "test_continuous": []}
    single_3d_pool = {c: [] for c in range(8)}

    for it in items:
        sp = it["split"]
        k = it["cache_key"]
        meta = by_key.get(k, {})
        pseq_str = meta.get("palm_seq_v2", it["palm_seq"])
        pseq = [PALM_TO_IDX[t] for t in pseq_str if t in PALM_TO_IDX]
        if not pseq: continue
        pbetw = [PALM_TO_IDX[t] if t in PALM_TO_IDX else -1 for t in meta.get("palm_between_v2", [None] * len(pseq))]

        is_cont = (sp == "test_continuous") or (len(pseq) >= 2 and sp in splits)
        if is_cont:
            if sp == "train" and it["lang"] == "ISL" and meta.get("isl_mismatched", False):
                continue  # filter 32 mismatched ISL continuous train clips!
            mp = mm_v10 / f"{k}.npz" if (mm_v10 / f"{k}.npz").exists() else (mm_hi / f"{k}.npz" if (mm_hi / f"{k}.npz").exists() else mm_lo / f"{k}.npz")
            hfp = hf_dir / f"{k}.npz"
            if not mp.exists() or not hfp.exists(): continue
            z = np.load(str(mp)); d = {fk: z[fk].astype(np.float32) for fk in z.files}
            hz = np.load(str(hfp)); hf = {fk: hz[fk].astype(np.float32) for fk in hz.files}
            vm = v3_map.get(k)
            feat_lc = build_v10_seq_features(d, hf, vm["cn96"] if vm else None, vm["pp_lc"] if vm else None,
                                             vm["pb_lc"] if vm else None, vm["pr_lc"] if vm else 0.0, h10["vit_sc"], h10["vit_pca"])
            feat_ag = build_v10_seq_features(d, hf, vm["cn96"] if vm else None, vm["pp_ag"] if vm else None,
                                             vm["pb_ag"] if vm else None, vm["pr_ag"] if vm else 0.0, h10["vit_sc"], h10["vit_pca"])
            splits[sp].append({
                "it": it, "meta": meta, "key": k, "d": d, "hf": hf, "vm": vm,
                "feat": feat_lc, "feat_ag": feat_ag,
                "pseq": pseq, "pbetw": pbetw,
                "gt_orig": [PALM_TO_IDX[t] for t in it["palm_seq"] if t in PALM_TO_IDX],
                "lang": it["lang"], "lang_id": LANG_TO_IDX.get(it["lang"], UNK_LANG_ID),
                "is_rep": meta.get("repeat_mode", "none") != "none",
                "is_synth": False,
            })
        elif sp == "train" and len(pseq) == 1 and it["lang"] in ("DGS", "GSL", "LSF", "BSL") and not it.get("is_mirrored_nondom"):
            mp = mm_v10 / f"{k}.npz" if (mm_v10 / f"{k}.npz").exists() else mm_lo / f"{k}.npz"
            if mp.exists() and len(single_3d_pool[pseq[0]]) < 240:
                z = np.load(str(mp)); d = {fk: z[fk].astype(np.float32) for fk in z.files}
                if len(d["palm_n6"]) >= 6:
                    single_3d_pool[pseq[0]].append({"d": d, "lang": it["lang"]})

    # Add train-only mined non-dominant multi-tag tracks!
    for nm in nondom_multi:
        if nm.get("isl_mismatched"): continue
        k = nm["cache_key"]
        mp, hfp = mm_v10 / f"{k}.npz", hf_dir / f"{k}.npz"
        if not mp.exists() or not hfp.exists(): continue
        pseq = [PALM_TO_IDX[t] for t in nm["palm_seq_v2"] if t in PALM_TO_IDX]
        if len(pseq) < 2: continue
        z = np.load(str(mp)); d = {fk: z[fk].astype(np.float32) for fk in z.files}
        hz = np.load(str(hfp)); hf = {fk: hz[fk].astype(np.float32) for fk in hz.files}
        vm = v3_map.get(k)
        feat = build_v10_seq_features(d, hf, vm["cn96"] if vm else None, vm["pp_lc"] if vm else None,
                                      vm["pb_lc"] if vm else None, vm["pr_lc"] if vm else 0.0, h10["vit_sc"], h10["vit_pca"])
        splits["train"].append({
            "it": nm, "meta": nm, "key": k, "d": d, "hf": hf, "vm": vm,
            "feat": feat, "feat_ag": feat, "pseq": pseq, "pbetw": [-1] * len(pseq),
            "gt_orig": pseq, "lang": nm["lang"], "lang_id": LANG_TO_IDX.get(nm["lang"], UNK_LANG_ID),
            "is_rep": nm.get("repeat_mode", "none") != "none", "is_synth": False,
        })

    print(f"[Loaded v10 Seqs] train={len(splits['train'])} | val={len(splits['val'])} | tc={len(splits['test_continuous'])} | dim={splits['train'][0]['feat'].shape[1]}", flush=True)

    # Also mine clean REAL rare-tag holds (`ur`, `r`, `dr`) from train multi-tag clips into `single_3d_pool`
    # so SO(3) SLERP splicing uses REAL human ur/r/dr kinematics alongside SO(3)-rolled poses!
    for r in splits["train"]:
        if r["is_rep"] or len(r["pseq"]) not in (2, 3): continue
        if not any(c in (3, 4, 5) for c in r["pseq"]): continue
        d = r["d"]; K = len(r["pseq"])
        segs, _ = spherical_optimal_k_segments(d["palm_n6"], K=K, min_len=3, f_seq=d["f_axis"], f_weight=0.35)
        if len(segs) != K: continue
        for (s, e), c in zip(segs, r["pseq"]):
            if c in (3, 4, 5) and (e - s) >= 4:
                d_sub = {fk: d[fk][s:e] for fk in ("palm_n6", "palm_n5", "f_axis", "f_ext", "global_rot6", "hand_pose90", "kps_3d", "pose_body", "aux", "vit_feat")}
                single_3d_pool[c].append({"d": d_sub, "lang": r["lang"]})

    # Pre-generate 1,600 physically exact SO(3) SLERP + Rodrigues axial-roll continuous sequences!
    t_sy = time.time()
    synth_recs = synthesize_so3_slerp_sequences(single_3d_pool, h10, n_synth=args.n_synth)
    print(f"[SO(3) SLERP Synthesizer] Generated {len(synth_recs)} 3D continuous sequences in {time.time()-t_sy:.1f}s "
          f"(K dist={dict(Counter(len(r['pseq']) for r in synth_recs))})", flush=True)

    # Fit feature standardization strictly on train (real + synth)!
    tr_cat = np.concatenate([r["feat"] for r in splits["train"]] + [r["feat"] for r in synth_recs[:400]], axis=0)
    f_mean = tr_cat.mean(axis=0).astype(np.float32)
    f_std = (tr_cat.std(axis=0) + 1e-4).astype(np.float32)

    # Empirical transition log-prior strictly on train!
    trans_cnt = np.ones((8, 8), dtype=np.float32) * 0.5
    np.fill_diagonal(trans_cnt, 0.0)
    for r in splits["train"]:
        for a, b in zip(r["pseq"], r["pseq"][1:]):
            if a != b: trans_cnt[a, b] += 1.0
    trans_logp = np.log(trans_cnt / (trans_cnt.sum(1, keepdims=True) + 1e-12))

    # ==================== STEP 1: 3-FOLD OOF PASS FOR ZERO-OPTIMISM LISTWISE RERANKER DATA ====================
    print("\n[Step 1/3] Running 3-Fold OOF v10 Pass on real train clips (builds ~1,000 genuine OOF reranking clips!)...", flush=True)
    real_tr_only = [r for r in splits["train"] if not r["it"].get("is_mirrored_nondom")]
    nd_tr_only = [r for r in splits["train"] if r["it"].get("is_mirrored_nondom")]
    strat_y = [f"{r['lang']}_{min(len(r['pseq']),3)}" for r in real_tr_only]
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    oof_configs = [("conformer", 288, 3, 2, 10), ("bigru", 288, 2, 2, 11)]
    oof_preds_by_key = {}

    def pack_t(recs_l, use_ag=False):
        xs, ls, lids = [], [], []
        for r in recs_l:
            fn = np.clip(((r["feat_ag"] if use_ag else r["feat"]) - f_mean) / f_std, -8.0, 8.0).astype(np.float32)
            x, L = pad_or_resample_seq(fn, TARGET_T)
            xs.append(x); ls.append(L); lids.append(UNK_LANG_ID if use_ag else r["lang_id"])
        return (torch.from_numpy(np.stack(xs)).to(device),
                torch.tensor(ls, dtype=torch.long, device=device),
                torch.tensor(lids, dtype=torch.long, device=device))

    for fold_i, (tr_idx, va_idx) in enumerate(skf.split(real_tr_only, strat_y), 1):
        print(f"  -- OOF Fold {fold_i}/3 (train={len(tr_idx)+len(nd_tr_only)}, oof_val={len(va_idx)}) --", flush=True)
        f_tr = [real_tr_only[i] for i in tr_idx] + nd_tr_only
        f_va = [real_tr_only[i] for i in va_idx]
        f_models = train_v10_ensemble(f_tr, f_va, synth_recs, f_mean, f_std, oof_configs, device,
                                      epochs=args.oof_epochs, bs=48, lr=8.5e-4, steps_per_ep=60)
        Xv, Lv, Lidv = pack_t(f_va, use_ag=False)
        sb, kp, rp, ctc_a = decode_v10_stratified(f_models, Xv, Lv, Lidv, beam_width=16)
        for j, r in enumerate(f_va):
            oof_preds_by_key[r["key"]] = (sb[j], kp[j], float(rp[j]), ctc_a[j, :int(Lv[j].item())])
        del f_models; torch.cuda.empty_cache()

    # ==================== STEP 2: FULL 6-MODEL DIVERSE ENSEMBLE ON ALL CLEAN TRAIN ====================
    print("\n[Step 2/3] Training Full 6-Model Diverse SignPhono-Continuous v10 Ensemble (3 Conformer + 2 BiGRU + 1 MS-TCN)...", flush=True)
    full_configs = [
        ("conformer", 300, 4, 2, 0),
        ("conformer", 288, 3, 2, 1),
        ("conformer", 300, 4, 2, 2),
        ("bigru",     300, 2, 2, 3),
        ("bigru",     288, 2, 2, 4),
        ("mstcn",     300, 4, 2, 5),
    ]
    full_models = train_v10_ensemble(splits["train"], splits["val"], synth_recs, f_mean, f_std, full_configs, device,
                                     epochs=args.epochs, bs=48, lr=8e-4, steps_per_ep=80)

    # Decode `val` and `test_continuous` (BOTH Language-Conditioned and Language-Agnostic!)
    X_va_lc, L_va_lc, Lid_va_lc = pack_t(splits["val"], False)
    sb_va, kp_va, rp_va, ctc_va = decode_v10_stratified(full_models, X_va_lc, L_va_lc, Lid_va_lc, beam_width=16)

    X_tc_lc, L_tc_lc, Lid_tc_lc = pack_t(splits["test_continuous"], False)
    sb_tc_lc, kp_tc_lc, rp_tc_lc, ctc_tc_lc = decode_v10_stratified(full_models, X_tc_lc, L_tc_lc, Lid_tc_lc, beam_width=16)

    X_tc_ag, L_tc_ag, Lid_tc_ag = pack_t(splits["test_continuous"], True)
    sb_tc_ag, kp_tc_ag, rp_tc_ag, ctc_tc_ag = decode_v10_stratified(full_models, X_tc_ag, L_tc_ag, Lid_tc_ag, beam_width=16)

    # Load legacy v7 & v8 beams on `val` & `test_continuous` for super-union beam diversity!
    models7 = []
    for cfg, st in zip(ck7["configs"], ck7["states"]):
        arch, dm, el, dl, _ = cfg
        m = SignPhonoSeq2SeqNet(ck7["in_dim"], d_model=dm, nhead=8, enc_layers=el, dec_layers=dl, arch=arch, dropout=0.0).to(device)
        m.load_state_dict({k: v.to(device) for k, v in st.items()}); m.eval(); models7.append(m)

    def get_v7_beams_for(recs_l):
        xs, ls = [], []
        for r in recs_l:
            p_lo = mm_lo / f"{r['key']}.npz"
            z = np.load(str(p_lo if p_lo.exists() else (mm_v10 / f"{r['key']}.npz")))
            d = {fk: z[fk].astype(np.float32) for fk in z.files}
            f7 = np.clip((build_full_t20_seq_features(d, b5["vit_sc"], b5["vit_pca"]) - ck7["f_mean"]) / ck7["f_std"], -8.0, 8.0)
            x7, L7 = pad_or_resample_seq(f7, 20)
            xs.append(x7); ls.append(L7)
        X7 = torch.from_numpy(np.stack(xs)).to(device)
        L7t = torch.tensor(ls, dtype=torch.long, device=device)
        out_b = []
        with torch.no_grad():
            mems, masks = [], []
            for m in models7:
                mem, mk = m.encode(X7, L7t); mems.append(mem); masks.append(mk)
            for b in range(len(recs_l)):
                mb = [m[b:b + 1] for m in mems]; mkb = [mk[b:b + 1] for mk in masks]
                beams = [(0.0, [BOS_ID], False)]
                for _ in range(5):
                    nb = []
                    for sc, seq, done in beams:
                        if done: nb.append((sc, seq, True)); continue
                        tin = torch.tensor([seq], dtype=torch.long, device=device)
                        lp = (sum(F.log_softmax(m.decode_step(mb[i], mkb[i], tin)[0, -1], dim=-1) for i, m in enumerate(models7)) / len(models7)).cpu().numpy()
                        lp[BOS_ID] = lp[PAD_ID] = -1e9
                        if len(seq) >= 2 and seq[-1] < 8: lp[seq[-1]] = -1e9
                        if len(seq) - 1 < 2: lp[EOS_ID] = -1e9
                        for tok in np.argsort(-lp)[:10]:
                            tok = int(tok)
                            if lp[tok] < -1e8: continue
                            nb.append((sc + float(lp[tok]), seq if tok == EOS_ID else seq + [tok], tok == EOS_ID))
                    nb.sort(key=lambda x: -x[0]); beams = nb[:10]
                    if all(d for _, _, d in beams): break
                out_b.append([(wu_len_norm(sc, len([t for t in seq[1:] if 0 <= t < 8]), 0.75), [t for t in seq[1:] if 0 <= t < 8])
                              for sc, seq, _ in beams if len([t for t in seq[1:] if 0 <= t < 8]) >= 2])
        return out_b

    v7_va = get_v7_beams_for(splits["val"])
    v7_tc = get_v7_beams_for(splits["test_continuous"])
    del models7; torch.cuda.empty_cache()

    # Also collect legacy v8 T=36 beams on `val` & `test_continuous` for maximum union-beam diversity!
    models8 = []
    for cfg, st in zip(ck8["configs"], ck8["states"]):
        arch, dm, el, dl, _ = cfg
        m = HybridSeq2SeqCTCNet(ck8["in_dim"], d_model=dm, nhead=8, enc_layers=el, dec_layers=dl, arch=arch, dropout=0.0).to(device)
        m.load_state_dict({k: v.to(device) for k, v in st.items()}); m.eval(); models8.append(m)

    from signphono_v2.train_continuous_v8_hires import extract_convnext_hand_feats, TARGET_T as T8
    from signphono_v2.train_vision3d_end2end import SignPhonoVision3DNet
    v3_old_ck = torch.load(str(ck_dir / "signphono_vision3d_best.pt"), map_location=device, weights_only=False)
    v3_old_net = SignPhonoVision3DNet(kin_dim=int(v3_old_ck["kin_mean"].shape[0]), vit_dim=int(v3_old_ck["vit_mean"].shape[0])).to(device)
    v3_old_net.load_state_dict(v3_old_ck["state_dict"])
    old_henc = v3_old_net.hand_enc.eval()
    del v3_old_net, v3_old_ck

    rgb_hi_dir = ROOT / "signphono_v2" / "cache_rgb_hires"
    rgb_lo_dir = ROOT / "signphono_v2" / "cache_rgb_crops"

    def get_v8_beams_for(recs_l):
        rps = [str(rgb_hi_dir / f"{r['key']}.npz" if (rgb_hi_dir / f"{r['key']}.npz").exists() else rgb_lo_dir / f"{r['key']}.npz") for r in recs_l]
        cn_l = extract_convnext_hand_feats(old_henc, rps, device, batch_clips=16)
        xs, ls = [], []
        for idx_r, r in enumerate(recs_l):
            p_hi = mm_hi / f"{r['key']}.npz"
            z = np.load(str(p_hi if p_hi.exists() else (mm_lo / f"{r['key']}.npz")))
            d = {fk: z[fk].astype(np.float32) for fk in z.files}
            f3d = build_full_t20_seq_features(d, b5["vit_sc"], b5["vit_pca"])
            fcn = ck8["cn_pca"].transform(ck8["cn_sc"].transform(cn_l[idx_r])).astype(np.float32)
            f8 = np.clip((np.concatenate([f3d, interp_2d(fcn, len(f3d))], -1) - ck8["f_mean"]) / ck8["f_std"], -8.0, 8.0)
            x8, L8 = pad_or_resample_seq(f8, T8)
            xs.append(x8); ls.append(L8)
        X8 = torch.from_numpy(np.stack(xs)).to(device)
        L8t = torch.tensor(ls, dtype=torch.long, device=device)
        b8_raw = hybrid_beam_decode_v8(models8, X8, L8t, beam_width=10, w_ctc=0.25, len_bonus=0.20)
        return [[(wu_len_norm(sc, len(seq), 0.75), seq) for sc, seq in b] for b in b8_raw]

    v8_va = get_v8_beams_for(splits["val"])
    v8_tc = get_v8_beams_for(splits["test_continuous"])
    del models8, old_henc; torch.cuda.empty_cache()

    # Merge v8 and v7 normalized legacy beams cleanly!
    def merge_v78(b7_list, b8_list):
        out = []
        for b7, b8 in zip(b7_list, b8_list):
            d = {}
            for sc, seq in b8 + b7:
                t = tuple(seq)
                if t not in d or sc > d[t]:
                    d[t] = sc
            lst = sorted([(sc, list(t)) for t, sc in d.items()], key=lambda x: -x[0])
            out.append(lst[:14])
        return out

    v78_va = merge_v78(v7_va, v8_va)
    v78_tc = merge_v78(v7_tc, v8_tc)

    # ==================== STEP 3: SEMI-CRF + 3-FOLD OOF LISTWISE RERANKER (LightGBM LambdaRank + ListNet) ====================
    print("\n[Step 3/3] Running Exact Semi-CRF + Building 32-D Normalized Candidate Features for OOF Listwise Reranker...", flush=True)

    def build_rerank_groups(recs_l, v10_sb_list, v10_kp_list, v10_rp_list, v10_ctc_list, v7_opt=None, use_ag=False):
        groups = []
        for i, r in enumerate(recs_l):
            d = r["d"]; hf = r["hf"]; vm = r["vm"]
            T_hi = len(d["palm_n6"])
            n6, fa = d["palm_n6"], d["f_axis"]
            hp_p = interp_2d(hf["p_palm"], T_hi); hp_p /= hp_p.sum(1, keepdims=True) + 1e-12
            hp_e = interp_2d(hf["p_efd"], T_hi); hp_e /= hp_e.sum(1, keepdims=True) + 1e-12
            if vm is not None:
                vp_p = interp_2d((vm["pp_ag"] if use_ag else vm["pp_lc"]).astype(np.float32), T_hi)
                vp_p /= vp_p.sum(1, keepdims=True) + 1e-12
                vb_src = (vm["pb_ag"] if use_ag else vm["pb_lc"]).astype(np.float32)
                vp_b = np.interp(np.linspace(0, 1, max(T_hi - 1, 1)), np.linspace(0, 1, len(vb_src)), vb_src)
                vp_k = (vm["pk_ag"] if use_ag else vm["pk_lc"]).astype(np.float32)
                vp_r = float(vm["pr_ag"] if use_ag else vm["pr_lc"])
            else:
                vp_p = hp_p; vp_b = np.full(max(T_hi - 1, 1), 0.15, np.float32)
                vp_k = np.array([0.8, 0.15, 0.05], np.float32); vp_r = 0.0

            # Fuse per-frame Hold-v10 + Vision3D-v10 + v10 CTC non-blank posteriors for Exact Semi-CRF!
            ctc_i = v10_ctc_list[i]
            ctc_nb = np.exp(ctc_i[:, 1:9]); ctc_nb /= ctc_nb.sum(1, keepdims=True) + 1e-12
            ctc_nb_hi = interp_2d(ctc_nb.astype(np.float32), T_hi)
            p_fused_hi = 0.45 * hp_p + 0.35 * vp_p + 0.20 * ctc_nb_hi
            p_fused_hi /= p_fused_hi.sum(1, keepdims=True) + 1e-12

            # Collect K-Stratified candidates from v10 Attn+CTC U Exact Semi-CRF U Cycle-Fold U v7!
            d10 = {}
            for K in (2, 3, 4):
                for rk, (nsc, rsc, seq) in enumerate(v10_sb_list[i][K]):
                    tup = tuple(seq)
                    if tup not in d10 or nsc > d10[tup][0]:
                        d10[tup] = (nsc, rsc, rk)

            d_crf = {}
            for K in (2, 3, 4):
                crf_hyps = semi_crf_exact_k_candidates(p_fused_hi, vp_b, n6, fa, hp_e, trans_logp, K=K, top_n=6 if K == 2 else 4)
                for rk, (csc, seq) in enumerate(crf_hyps):
                    tup = tuple(seq)
                    if tup not in d_crf or csc > d_crf[tup][0]:
                        d_crf[tup] = (csc, rk)
                    # Cycle-folding: if Semi-CRF K=4 finds [A, B, A, B], boost canonical [A, B]!
                    if K == 4 and seq[0] == seq[2] and seq[1] == seq[3]:
                        fold_t = (seq[0], seq[1])
                        if fold_t not in d_crf or csc > d_crf[fold_t][0]:
                            d_crf[fold_t] = (csc, 0)

            d7 = {}
            if v7_opt is not None:
                for rk, (nsc7, seq) in enumerate(v7_opt[i]):
                    tup = tuple(seq)
                    if tup not in d7 or nsc7 > d7[tup][0]:
                        d7[tup] = (nsc7, rk)

            cands = sorted(set(d10.keys()) | set(d_crf.keys()) | set(d7.keys()))
            if not cands:
                cands = [(0, 6)]

            # Physical 3D spherical concentration gain per K + forced-alignment segments!
            _, R1 = spherical_optimal_k_segments(n6, 1, 2, fa, 0.35)
            seg_cache = {}
            for K in (2, 3, 4):
                segs, RK = spherical_optimal_k_segments(n6, K, min_len=2, f_seq=fa, f_weight=0.35)
                if len(segs) == K:
                    seg_ns = [_unit(n6[s:e].mean(0)) for s, e in segs]
                    seg_es = [hp_e[s:e].mean(0) for s, e in segs]
                    seg_es = [ev / (ev.sum() + 1e-12) for ev in seg_es]
                    deltas = [so3_geodesic_euler_delta_deg(seg_ns[j], seg_es[j], seg_ns[j + 1], seg_es[j + 1]) for j in range(K - 1)]
                    seg_cache[K] = (segs, (RK - R1) / max(T_hi, 1), seg_ns, seg_es, deltas)

            kp_comb = 0.65 * v10_kp_list[i] + 0.35 * vp_k
            rp_comb = 0.60 * float(v10_rp_list[i]) + 0.40 * vp_r
            top10 = max((v[0] for v in d10.values()), default=-3.0)
            min10 = min((v[0] for v in d10.values()), default=-5.0) - 1.5
            topc = max((v[0] for v in d_crf.values()), default=-3.0)
            minc = min((v[0] for v in d_crf.values()), default=-5.0) - 1.5
            min7 = min((v[0] for v in d7.values()), default=-5.0) - 1.5

            Lb_ctc = len(ctc_i)
            gt_tup = tuple(r["pseq"])
            feats_c, y_c = [], []

            for seq in cands:
                K = len(seq)
                in10 = 1.0 if seq in d10 else 0.0
                inc = 1.0 if seq in d_crf else 0.0
                in7 = 1.0 if seq in d7 else 0.0
                s10, r10, rk10 = d10[seq] if in10 else (min10, min10 * K, 14)
                scrf, rkc = d_crf[seq] if inc else (minc, 10)
                s7, rk7 = d7[seq] if in7 else (min7, 12)

                # Cycle-aware normalized CTC score!
                ctc1 = ctc_seq_logprob(ctc_i, list(seq)) / max(Lb_ctc / 10.0, 1.0)
                ctc2 = ctc_seq_logprob(ctc_i, list(seq) + list(seq)) / max(Lb_ctc / 10.0, 1.0) if (K == 2 and Lb_ctc >= 10) else ctc1 - 5.0
                ctc_best = max(ctc1, ctc2) if rp_comb > 0.35 else ctc1
                ctc_norm = wu_len_norm(ctc_best, K, 0.70)

                # Forced-alignment Hold-v10 + Vision3D-v10 + Gimbal-Free Soft-EFD Euler & SO(3) Δθ!
                if K in seg_cache:
                    segs, dR, sns, ses, deltas = seg_cache[K]
                    h10_lps = [math.log(max(float(hp_p[s:e, seq[j]].mean()), 1e-5)) for j, (s, e) in enumerate(segs)]
                    v3_lps = [math.log(max(float(vp_p[s:e, seq[j]].mean()), 1e-5)) for j, (s, e) in enumerate(segs)]
                    eu_cos = [math.cos(math.radians(circ_diff_deg(
                        hamnosys_soft_efd_roll_deg(sns[j], ses[j]), float(PALM_TARGET_DEG[seq[j]])
                    ))) for j in range(K)]
                    dth_cos = [math.cos(math.radians(circ_diff_deg(
                        deltas[j], circ_diff_deg(float(PALM_TARGET_DEG[seq[j + 1]]), float(PALM_TARGET_DEG[seq[j]]))
                    ))) for j in range(K - 1)]
                    h10_m, h10_min = float(np.mean(h10_lps)), float(np.min(h10_lps))
                    v3_m, v3_min = float(np.mean(v3_lps)), float(np.min(v3_lps))
                    eu_m, dth_m = float(np.mean(eu_cos)), float(np.mean(dth_cos))
                else:
                    dR = 0.0; h10_m = h10_min = v3_m = v3_min = -3.0; eu_m = dth_m = 0.0

                pk_this = float(kp_comb[min(K, 4) - 2])
                log_pk = math.log(max(pk_this, 1e-4))
                tr_lp = float(np.mean([trans_logp[seq[j], seq[j + 1]] for j in range(K - 1)]))
                has_rare = 1.0 if any(c in (3, 4, 5) for c in seq) else 0.0
                has_diag = 1.0 if any(c in (1, 7) for c in seq) else 0.0

                # Relevance grade for LambdaRank: 3=exact, 2=W45 same-K, 1=edit>=0.5, 0=other
                if seq == gt_tup:
                    rel = 3
                elif len(seq) == len(gt_tup) and all(tag_circular_dist(PALM_TAGS[a], PALM_TAGS[b]) <= 1 for a, b in zip(seq, gt_tup)):
                    rel = 2
                elif seq_edit_score([PALM_TAGS[c] for c in seq], [PALM_TAGS[c] for c in gt_tup]) >= 0.5:
                    rel = 1
                else:
                    rel = 0

                feats_c.append([
                    s10, s10 - top10, 1.0 / (rk10 + 1.0), r10 / K,
                    scrf, scrf - topc, 1.0 / (rkc + 1.0),
                    s7, 1.0 / (rk7 + 1.0),
                    in10 + inc + in7, in10 * inc, in10, inc,
                    ctc_norm, ctc2 - ctc1,
                    h10_m, h10_min, v3_m, v3_min,
                    eu_m, dth_m, dR,
                    pk_this, log_pk, rp_comb, tr_lp,
                    float(K == 2), float(K == 3), float(K >= 4),
                    has_rare, has_diag, float(len(set(seq)) < K),
                ])
                y_c.append(rel)
            groups.append({"r": r, "cands": cands, "X": np.asarray(feats_c, np.float32), "rel": np.asarray(y_c, np.int64)})
        return groups

    # Assemble OOF training groups (strictly out-of-fold real clips!)
    oof_recs = [r for r in real_tr_only if r["key"] in oof_preds_by_key]
    oof_sb = [oof_preds_by_key[r["key"]][0] for r in oof_recs]
    oof_kp = [oof_preds_by_key[r["key"]][1] for r in oof_recs]
    oof_rp = [oof_preds_by_key[r["key"]][2] for r in oof_recs]
    oof_ctc = [oof_preds_by_key[r["key"]][3] for r in oof_recs]

    grp_oof = build_rerank_groups(oof_recs, oof_sb, oof_kp, oof_rp, oof_ctc, None, False)
    grp_va = build_rerank_groups(splits["val"], sb_va, kp_va, rp_va, [ctc_va[i, :int(L_va_lc[i].item())] for i in range(len(splits["val"]))], v78_va, False)
    grp_tc_lc = build_rerank_groups(splits["test_continuous"], sb_tc_lc, kp_tc_lc, rp_tc_lc,
                                    [ctc_tc_lc[i, :int(L_tc_lc[i].item())] for i in range(len(splits["test_continuous"]))], v78_tc, False)
    grp_tc_ag = build_rerank_groups(splits["test_continuous"], sb_tc_ag, kp_tc_ag, rp_tc_ag,
                                    [ctc_tc_ag[i, :int(L_tc_ag[i].item())] for i in range(len(splits["test_continuous"]))], v78_tc, True)

    for nm_g, gs in [("OOF Train", grp_oof), ("Val", grp_va), ("TestCont LC", grp_tc_lc), ("TestCont AG", grp_tc_ag)]:
        or_ex = sum(any(g["rel"] == 3) for g in gs)
        or_k3 = [any(g["rel"] == 3) for g in gs if len(g["r"]["pseq"]) == 3]
        print(f"  [K-Stratified Union Beam Oracle — {nm_g:11s}] Exact={or_ex}/{len(gs)} ({100*or_ex/len(gs):.1f}%) | "
              f"K=3 Oracle={100*np.mean(or_k3) if or_k3 else 0:.1f}% | avg_cands={np.mean([len(g['cands']) for g in gs]):.1f}", flush=True)

    # Train Reranker Family 1: LightGBM LambdaRank on 3-Fold OOF real clips (strictly zero test access!)
    # Use clean non-v7 features (cols 0..6, 10..31 -> drop cols 7,8,9 which depend on v7 absent in OOF) so OOF & Test match 100%!
    use_cols = [0, 1, 2, 3, 4, 5, 6, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
    X_rk_tr = np.concatenate([g["X"][:, use_cols] for g in grp_oof], axis=0)
    y_rk_tr = np.concatenate([g["rel"] for g in grp_oof], axis=0)
    g_rk_tr = [len(g["cands"]) for g in grp_oof]
    # Language- & K-balanced query weights
    lc_o = Counter(g["r"]["lang"] for g in grp_oof)
    w_rk_tr = []
    for g in grp_oof:
        kw = 1.0 if len(g["r"]["pseq"]) == 2 else (2.5 if len(g["r"]["pseq"]) == 3 else 4.0)
        qw = ((1.0 / lc_o[g["r"]["lang"]]) ** 0.45) * kw
        w_rk_tr.extend([qw] * len(g["cands"]))
    w_rk_tr = np.asarray(w_rk_tr, np.float32); w_rk_tr /= w_rk_tr.mean()

    X_rk_va = np.concatenate([g["X"][:, use_cols] for g in grp_va], axis=0)
    y_rk_va = np.concatenate([g["rel"] for g in grp_va], axis=0)
    g_rk_va = [len(g["cands"]) for g in grp_va]

    ranker_lgb = lgb.LGBMRanker(
        objective="lambdarank", metric="ndcg", ndcg_eval_at=[1, 3],
        n_estimators=260, learning_rate=0.04, num_leaves=15, min_child_samples=20,
        subsample=0.80, colsample_bytree=0.80, reg_alpha=1.0, reg_lambda=5.0,
        random_state=42, n_jobs=8, verbose=-1,
    )
    ranker_lgb.fit(X_rk_tr, y_rk_tr, group=g_rk_tr, sample_weight=w_rk_tr,
                   eval_set=[(X_rk_va, y_rk_va)], eval_group=[g_rk_va],
                   callbacks=[lgb.early_stopping(35, verbose=False)])

    # Train Reranker Family 2: L2-Regularized ListNet Softmax MLP on OOF groups!
    rk_sc = StandardScaler().fit(X_rk_tr)
    in_rk = len(use_cols)
    listnet = nn.Sequential(
        nn.Linear(in_rk, 64), nn.LayerNorm(64), nn.GELU(), nn.Dropout(0.30),
        nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1),
    ).to(device)
    opt_ln = torch.optim.AdamW(listnet.parameters(), lr=2e-3, weight_decay=5e-2)
    oof_with_gt = [g for g in grp_oof if any(g["rel"] == 3)]
    for ep in range(45):
        listnet.train()
        random.shuffle(oof_with_gt)
        for g in oof_with_gt:
            xg = torch.from_numpy(rk_sc.transform(g["X"][:, use_cols]).astype(np.float32)).to(device)
            tgt = int(np.where(g["rel"] == 3)[0][0])
            lg = listnet(xg).squeeze(-1)
            loss = F.cross_entropy(lg.unsqueeze(0), torch.tensor([tgt], device=device))
            opt_ln.zero_grad(); loss.backward(); opt_ln.step()
    listnet.eval()

    # Calibrate blend (LightGBM LambdaRank + ListNet + Length-Normalized Physics Score + K=3/4 bonus) strictly on `val`!
    def score_group(g, w_lgb, w_ln, w_phys, k3_bon, k4_bon, v7_bon):
        X_sub = g["X"][:, use_cols]
        s_lgb = ranker_lgb.predict(X_sub)
        s_lgb = (s_lgb - s_lgb.mean()) / (s_lgb.std() + 1e-5)
        with torch.no_grad():
            s_ln = listnet(torch.from_numpy(rk_sc.transform(X_sub).astype(np.float32)).to(device)).squeeze(-1).cpu().numpy()
        s_ln = (s_ln - s_ln.mean()) / (s_ln.std() + 1e-5)
        # Physics+length-normalized base score
        X = g["X"]
        s_ph = 0.40 * X[:, 0] + 0.22 * X[:, 4] + 0.14 * X[:, 15] + 0.10 * X[:, 17] + 0.08 * X[:, 20] + 0.28 * X[:, 23] + 0.12 * X[:, 13]
        s_ph = (s_ph - s_ph.mean()) / (s_ph.std() + 1e-5)
        s = w_lgb * s_lgb + w_ln * s_ln + w_phys * s_ph + v7_bon * X[:, 8] + k3_bon * X[:, 27] + k4_bon * X[:, 28]
        return s

    best_cfg, best_vsc = (0.35, 0.35, 0.30, 0.15, 0.20, 0.15), -1.0
    for w_lgb, w_ln, w_ph in [(0.35, 0.35, 0.30), (0.45, 0.30, 0.25), (0.25, 0.45, 0.30), (0.20, 0.25, 0.55), (0.50, 0.50, 0.0)]:
        for k3b in (0.0, 0.20, 0.40, 0.65):
            for k4b in (0.0, 0.30, 0.60):
                for v7b in (0.0, 0.20, 0.40):
                    ex_v = sum(g["rel"][int(np.argmax(score_group(g, w_lgb, w_ln, w_ph, k3b, k4b, v7b)))] == 3 for g in grp_va)
                    k3_v = [g["rel"][int(np.argmax(score_group(g, w_lgb, w_ln, w_ph, k3b, k4b, v7b)))] == 3 for g in grp_va if len(g["r"]["pseq"]) >= 3]
                    sc = 0.70 * (ex_v / len(grp_va)) + 0.30 * (float(np.mean(k3_v)) if k3_v else 0.0)
                    if sc > best_vsc:
                        best_vsc, best_cfg = sc, (w_lgb, w_ln, w_ph, k3b, k4b, v7b)
    print(f"[Val Calibration] best_cfg(lgb,ln,phys,k3b,k4b,v7b)={best_cfg} -> val_score={100*best_vsc:.1f}%", flush=True)

    # ==================== FULL BLIND EVALUATION REPORT ====================
    def full_eval_report(title: str, groups: List[Dict], subset_filter=None, partner_tolerant: bool = False):
        sub_g = [g for g in groups if (subset_filter(g) if subset_filter else True)]
        preds, gts_orig, gts_v2, t3_hits, or_hits = [], [], [], 0, 0
        for g in sub_g:
            sc = score_group(g, *best_cfg)
            ord_i = np.argsort(-sc)
            pr = list(g["cands"][int(ord_i[0])])
            preds.append(pr)
            gts_orig.append(g["r"]["gt_orig"])
            gts_v2.append(g["r"]["pseq"])
            if any(g["rel"][int(j)] == 3 for j in ord_i[:3]): t3_hits += 1
            if any(g["rel"] == 3): or_hits += 1

        def is_match(pr, g_obj):
            if not partner_tolerant:
                return pr == g_obj["r"]["gt_orig"]
            gt = g_obj["r"]["pseq"]
            pb = g_obj["r"]["pbetw"]
            if len(pr) != len(gt): return False
            return all((a == b) or (pt >= 0 and a == pt) for a, b, pt in zip(pr, gt, pb))

        matches = [is_match(pr, g) for pr, g in zip(preds, sub_g)]
        w45s = [len(pr) == len(g["r"]["pseq"]) and all(tag_circular_dist(PALM_TAGS[a], PALM_TAGS[b]) <= 1 for a, b in zip(pr, g["r"]["pseq"]))
                for pr, g in zip(preds, sub_g)]
        eds = [seq_edit_score([PALM_TAGS[c] for c in pr], [PALM_TAGS[c] for c in g["r"]["pseq"]]) for pr, g in zip(preds, sub_g)]
        k_dist = Counter(len(p) for p in preds)

        print(f"\n==================== {title} (N={len(sub_g)}) ====================")
        print(f"  OVERALL: ExactSeq={100*np.mean(matches):.1f}% ({sum(matches)}/{len(sub_g)}) | "
              f"Top-3={100*t3_hits/len(sub_g):.1f}% | Oracle={100*or_hits/len(sub_g):.1f}% | "
              f"W45Seq={100*np.mean(w45s):.1f}% | Edit={np.mean(eds):.3f} | pred_K={dict(sorted(k_dist.items()))}")
        print("  By Language:")
        for lg in ["DGS", "GSL", "LSF", "BSL", "ISL"]:
            idx = [i for i, g in enumerate(sub_g) if g["r"]["lang"] == lg]
            if not idx: continue
            e = np.mean([matches[i] for i in idx])
            w = np.mean([w45s[i] for i in idx])
            ed = np.mean([eds[i] for i in idx])
            print(f"    {lg:5s} (n={len(idx):2d}): ExactSeq={100*e:5.1f}% ({sum(matches[i] for i in idx):2d}/{len(idx):2d}) | W45Seq={100*w:5.1f}% | Edit={ed:.3f}")
        print("  By Length K:")
        for K in (2, 3, 4):
            idx = [i for i, g in enumerate(sub_g) if (len(g["r"]["gt_orig"]) == K if K < 4 else len(g["r"]["gt_orig"]) >= 4)]
            if not idx: continue
            print(f"    K={K}{'+' if K==4 else ' '}  (n={len(idx):3d}): ExactSeq={100*np.mean([matches[i] for i in idx]):5.1f}% ({sum(matches[i] for i in idx):2d}/{len(idx):3d}) | "
                  f"pred_K={dict(Counter(len(preds[i]) for i in idx))}")
        print("  By Tag (All 8):")
        for c, t in enumerate(PALM_TAGS):
            idx = [i for i, g in enumerate(sub_g) if c in g["r"]["pseq"]]
            if not idx: continue
            ph = sum(1 for i in idx for j, gt in enumerate(sub_g[i]["r"]["pseq"]) if gt == c and j < len(preds[i]) and preds[i][j] == c)
            pt = sum(1 for i in idx for gt in sub_g[i]["r"]["pseq"] if gt == c)
            print(f"    {t:10s} (n={len(idx):3d}): ExactSeq={100*np.mean([matches[i] for i in idx]):5.1f}% | pos-recall={100*ph/max(pt,1):5.1f}%")

    full_eval_report("SIGNPHONO-CONTINUOUS v10 — BLIND TEST_CONTINUOUS STRICT (LANG-AGNOSTIC)", grp_tc_ag, None, False)
    full_eval_report("SIGNPHONO-CONTINUOUS v10 — BLIND TEST_CONTINUOUS STRICT (LANG-CONDITIONED)", grp_tc_lc, None, False)
    full_eval_report("SIGNPHONO-CONTINUOUS v10 — VERIFIED-ALIGNED (EXCL 8 BAD ISL SIGML, LC)", grp_tc_lc,
                     lambda g: not (g["r"]["lang"] == "ISL" and g["r"]["meta"].get("isl_mismatched", False)), False)
    full_eval_report("SIGNPHONO-CONTINUOUS v10 — VERIFIED-ALIGNED + PARTNER-TOLERANT (<hambetween/>, LC)", grp_tc_lc,
                     lambda g: not (g["r"]["lang"] == "ISL" and g["r"]["meta"].get("isl_mismatched", False)), True)

    # Save complete SignPhono-Continuous v10 checkpoint & reranker!
    torch.save({
        "configs": full_configs, "in_dim": splits["train"][0]["feat"].shape[1],
        "f_mean": f_mean, "f_std": f_std, "trans_logp": trans_logp,
        "states": [{k: v.cpu() for k, v in m.state_dict().items()} for m in full_models],
        "listnet_state": {k: v.cpu() for k, v in listnet.state_dict().items()},
        "use_cols": use_cols, "best_cfg": best_cfg,
    }, str(ck_dir / "signphono_continuous_v10.pt"))
    joblib.dump({"ranker_lgb": ranker_lgb, "rk_sc": rk_sc, "use_cols": use_cols, "best_cfg": best_cfg},
                str(ck_dir / "signphono_reranker_v10.joblib"), compress=3)
    print(f"\n[SignPhono-Continuous v10 SAVED & COMPLETE in {(time.time()-t0)/60.0:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
