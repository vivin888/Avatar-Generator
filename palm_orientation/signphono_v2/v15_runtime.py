"""
SignPhono v15 Execution-Only Runtime — Self-Contained Inference Module.

Contains ONLY the architectures, feature extractors, and zero-leakage calibrated fusion
needed to execute SignPhono v15 Palm Orientation inference (no training code or legacy imports).
"""
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models

from signphono_v2.hamnosys_geometry import (
    EFD_TAGS,
    HANDSHAPE_TAGS,
    LOC_CLASSES,
    PALM_EMPIRICAL_DEG,
    PALM_TAGS,
    PALM_TO_IDX,
    HamNoSysEulerLayerV15,
    build_all_efd_bases_v15,
    hamnosys_euler_roll_safe_v15_deg,
    hamnosys_soft18_from_f_v15_deg,
    soft_efd_euler_features_v15,
)

EFD_FVECS_15, EFD_UAX_15, EFD_LAX_15 = build_all_efd_bases_v15()
LANG_TO_ID = {"DGS": 0, "GSL": 1, "LSF": 2, "BSL": 3, "ISL": 4, "ASL_WLASL": 5}
UNK_LANG_ID = 6
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


def _p_cls(clf, X: np.ndarray, n_cls: int) -> np.ndarray:
    pr = clf.predict_proba(X)
    out = np.zeros((len(X), n_cls), dtype=np.float32)
    for j, c in enumerate(clf.classes_):
        out[:, int(c)] = pr[:, j]
    return out


def _to_norm_tensor(imgs_u8: np.ndarray) -> torch.Tensor:
    x = imgs_u8.astype(np.float32).transpose(0, 3, 1, 2) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x)


def select_stillest_and_apex(d: Dict[str, np.ndarray], idxs: Optional[List[int]] = None) -> Tuple[List[int], List[int]]:
    """Selects sharpness-weighted stillest core frames and highest-elevation apex frames."""
    n6 = d["palm_n6"]
    aux = d["aux"]
    T = len(n6)
    if idxs is None:
        idxs = list(range(T))
    if len(idxs) <= 4:
        return idxs, idxs

    wys = np.array([float(aux[i, 4]) for i in idxs], dtype=np.float32)
    y_min, y_max = float(wys.min()), float(wys.max())
    if (y_max - y_min) > 0.10 and len(idxs) >= 8:
        thr = y_min + 0.45 * (y_max - y_min)
        act = [idxs[k] for k in range(len(idxs)) if wys[k] <= thr]
        if len(act) >= 4:
            idxs = act

    if len(idxs) >= 5:
        keep = []
        for k, i in enumerate(idxs):
            pd = float(n6[i] @ n6[idxs[k - 1]]) if k > 0 else 1.0
            nd = float(n6[i] @ n6[idxs[k + 1]]) if k + 1 < len(idxs) else 1.0
            if k > 0 and k + 1 < len(idxs) and pd < 0.2 and nd < 0.2:
                continue
            keep.append(i)
        if len(keep) >= 4:
            idxs = keep

    scores = []
    for k, i in enumerate(idxs):
        dn = dw = cnt = 0.0
        for nb in (k - 1, k + 1):
            if 0 <= nb < len(idxs):
                j = idxs[nb]
                dn += float(np.linalg.norm(n6[i] - n6[j]))
                dw += abs(float(aux[i, 3] - aux[j, 3])) + abs(float(aux[i, 4] - aux[j, 4]))
                cnt += 1.0
        sharp = float(aux[i, 0])
        vel = dn / max(cnt, 1.0) + 3.5 * dw / max(cnt, 1.0)
        scores.append((vel / (0.6 + min(sharp, 2.0)), i))
    scores.sort()
    k_st = max(3, int(round(0.48 * len(scores))))
    still = sorted([i for _, i in scores[:k_st]])

    ap_ord = sorted(idxs, key=lambda i: float(aux[i, 4]))
    k_ap = max(3, int(round(0.38 * len(ap_ord))))
    apex = sorted(ap_ord[:k_ap])
    return still, apex


class MarginResMLP(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = 8, hidden: int = 320, dropout: float = 0.0):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout))
        self.b1 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.b2 = nn.Sequential(nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Dropout(dropout),
                                nn.Linear(hidden, hidden), nn.LayerNorm(hidden))
        self.head = nn.Linear(hidden, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.inp(x)
        h = F.gelu(h + self.b1(h))
        h = F.gelu(h + self.b2(h))
        return self.head(h)


@torch.no_grad()
def predict_margin_mlp(saved, X: np.ndarray, device: torch.device) -> np.ndarray:
    P = None
    for sc, st, in_d, nc in saved:
        m = MarginResMLP(in_d, nc, hidden=320, dropout=0.0).to(device)
        m.load_state_dict({k: v.to(device) for k, v in st.items()})
        m.eval()
        Xs = sc.transform(X).astype(np.float32)
        xt = torch.from_numpy(Xs).to(device)
        pr = F.softmax(m(xt), dim=-1).cpu().numpy()
        P = pr / len(saved) if P is None else P + pr / len(saved)
    return P


class Pure3DHandTransformer(nn.Module):
    def __init__(self, in_dim: int = 231, d_model: int = 256):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(in_dim, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.0))
        self.pos = nn.Parameter(torch.randn(1, 8, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 3,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=3)
        self.efd_head = nn.Linear(d_model, len(EFD_TAGS))
        self.euler = HamNoSysEulerLayerV15(init_kappa=6.0)
        self.attn = nn.Sequential(nn.Linear(d_model + 26, 64), nn.Tanh(), nn.Linear(64, 1))
        self.palm_head = nn.Sequential(
            nn.Linear(d_model + 26, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.0),
            nn.Linear(192, 8),
        )
        self.circ_head = nn.Sequential(nn.Linear(d_model + 26, 64), nn.GELU(), nn.Linear(64, 2))

    def forward(self, x: torch.Tensor, palm_n: torch.Tensor):
        h = self.enc(self.inp(x) + self.pos[:, :x.shape[1], :])
        efd_lg = self.efd_head(h)
        efd_p = F.softmax(efd_lg, dim=-1)
        eu, vm_lp = self.euler(palm_n, efd_p)
        vm_res = vm_lp - vm_lp.mean(dim=-1, keepdim=True)
        h_eu = torch.cat([h, eu], dim=-1)
        aw = F.softmax(self.attn(h_eu), dim=1)
        hc = (h_eu * aw).sum(dim=1)
        palm_lg = self.palm_head(hc) + 0.30 * (vm_res * aw).sum(dim=1)
        circ = F.normalize(self.circ_head(hc), dim=-1)
        return palm_lg, efd_lg.mean(dim=1), circ


class SignPhonoVision3DV15Net(nn.Module):
    def __init__(self, mode: str = "full_convnext", hand_kin_dim: int = 219, body_kin_dim: int = 44,
                 vit_dim: int = 1280, d_model: int = 384, n_langs: int = 7):
        super().__init__()
        self.mode = mode
        self.use_body = (mode == "full_convnext")

        if mode == "hand_swin":
            swin = tv_models.swin_t(weights=None)
            hand_dim = swin.head.in_features
            swin.head = nn.Identity()
            self.hand_enc = swin
        else:
            self.hand_enc = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=False, num_classes=0)
            hand_dim = self.hand_enc.num_features

        self.hand_proj = nn.Sequential(nn.Linear(hand_dim, 224), nn.LayerNorm(224), nn.GELU(), nn.Dropout(0.0))
        self.hkin_proj = nn.Sequential(nn.Linear(hand_kin_dim, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.0))
        self.vit_proj = nn.Sequential(nn.Linear(vit_dim, 112), nn.LayerNorm(112), nn.GELU(), nn.Dropout(0.0))

        if self.use_body:
            self.body_enc = timm.create_model("resnet18", pretrained=False, num_classes=0)
            body_dim = self.body_enc.num_features
            self.body_proj = nn.Sequential(nn.Linear(body_dim, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.0))
            self.bkin_proj = nn.Sequential(nn.Linear(body_kin_dim, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(0.0))
            in_fuse = 224 + 192 + 112 + 96 + 48
            self.lang_emb = nn.Embedding(n_langs, 64)
            self.film_gamma = nn.Linear(64, d_model)
            self.film_beta = nn.Linear(64, d_model)
        else:
            in_fuse = 224 + 192 + 112

        self.fuse_proj = nn.Sequential(nn.Linear(in_fuse, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.0))
        self.pos_emb = nn.Parameter(torch.randn(1, 8, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=6, dim_feedforward=d_model * 3,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(enc_layer, num_layers=3)
        self.euler = HamNoSysEulerLayerV15(init_kappa=6.0)
        self.efd_frame_head = nn.Linear(d_model, len(EFD_TAGS))
        self.palm_frame_head = nn.Sequential(
            nn.Linear(d_model + 26, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.0), nn.Linear(192, 8),
        )
        self.attn_pool = nn.Sequential(nn.Linear(d_model + 26, 64), nn.Tanh(), nn.Linear(64, 1))
        self.palm_clip_head = nn.Sequential(
            nn.Linear(d_model + 26, 224), nn.LayerNorm(224), nn.GELU(), nn.Dropout(0.0), nn.Linear(224, 8),
        )
        self.palm_circ_head = nn.Sequential(nn.Linear(d_model + 26, 96), nn.GELU(), nn.Linear(96, 2))
        self.efd_clip_head = nn.Linear(d_model, len(EFD_TAGS))
        self.hs_head = nn.Linear(d_model, len(HANDSHAPE_TAGS))
        self.loc_head = nn.Linear(d_model, len(LOC_CLASSES))
        self.contact_head = nn.Linear(d_model, 2)
        self.sym_head = nn.Linear(d_model, 4)

    def forward(self, hand_img, body_img, hand_kin, body_kin, vit, palm_n, f_axis, lang_id):
        B, T, C, H, W = hand_img.shape
        hf = self.hand_enc(hand_img.reshape(B * T, C, H, W)).reshape(B, T, -1)
        hp = self.hand_proj(hf)
        kp = self.hkin_proj(hand_kin)
        vp = self.vit_proj(vit)

        if self.use_body:
            Tb = body_img.shape[1]
            bf = self.body_enc(body_img.reshape(B * Tb, C, body_img.shape[3], body_img.shape[4])).reshape(B, Tb, -1)
            bf_up = F.interpolate(bf.transpose(1, 2), size=T, mode="linear", align_corners=True).transpose(1, 2)
            bp = self.body_proj(bf_up)
            bkp = self.bkin_proj(body_kin)
            h = self.fuse_proj(torch.cat([hp, kp, vp, bp, bkp], dim=-1))
            le = self.lang_emb(lang_id)
            h = h * (1.0 + 0.35 * torch.tanh(self.film_gamma(le).unsqueeze(1))) + 0.35 * self.film_beta(le).unsqueeze(1)
        else:
            h = self.fuse_proj(torch.cat([hp, kp, vp], dim=-1))

        h = self.temporal(h + self.pos_emb[:, :T, :])
        efd_frame_lg = self.efd_frame_head(h)
        efd_probs = F.softmax(efd_frame_lg, dim=-1)
        euler_cat, vm_lp = self.euler(palm_n, efd_probs)
        vm_res = vm_lp - vm_lp.mean(dim=-1, keepdim=True)

        h_eu = torch.cat([h, euler_cat], dim=-1)
        palm_frame_lg = self.palm_frame_head(h_eu) + 0.25 * vm_res
        aw = F.softmax(self.attn_pool(h_eu), dim=1)
        h_clip = (h * aw).sum(dim=1)
        eu_clip = (euler_cat * aw).sum(dim=1)
        h_eu_clip = torch.cat([h_clip, eu_clip], dim=-1)

        palm_clip_lg = self.palm_clip_head(h_eu_clip) + 0.25 * (vm_res * aw).sum(dim=1)
        palm_circ = F.normalize(self.palm_circ_head(h_eu_clip), dim=-1)
        return {
            "palm_clip_lg": palm_clip_lg,
            "palm_frame_lg": palm_frame_lg,
            "palm_circ": palm_circ,
            "efd_clip_lg": self.efd_clip_head(h_clip),
        }


def extract_seq_pure3d(d: Dict[str, np.ndarray], idxs: List[int], T_out: int = 8) -> Tuple[np.ndarray, np.ndarray]:
    if len(idxs) < 1:
        idxs = list(range(len(d["palm_n6"])))
    sel = [idxs[int(i)] for i in np.linspace(0, len(idxs) - 1, T_out).round().astype(int)]
    n6 = d["palm_n6"][sel].astype(np.float32)
    n5 = d["palm_n5"][sel].astype(np.float32)
    fa = d["f_axis"][sel].astype(np.float32)
    fe = d["f_ext"][sel].astype(np.float32)
    go6 = d["global_rot6"][sel].astype(np.float32)
    hp90 = d["hand_pose90"][sel].astype(np.float32)
    kps = d["kps_3d"][sel].astype(np.float32)

    kps_n = np.zeros((T_out, 60), np.float32)
    eu_sc = np.zeros((T_out, 36), np.float32)
    bilin = np.zeros((T_out, 9), np.float32)
    f_dots = np.zeros((T_out, 18), np.float32)
    for t in range(T_out):
        kp = kps[t]
        sc = float(np.linalg.norm(kp[9] - kp[0])) + 1e-6
        kps_n[t] = ((kp[1:] - kp[0:1]) / sc).ravel()
        mn = _unit(n6[t]); mf = _unit(fa[t])
        nu = EFD_UAX_15 @ mn; nl = EFD_LAX_15 @ mn
        rn = np.sqrt(nu * nu + nl * nl + 1e-8)
        eu_sc[t, :18] = nu / rn; eu_sc[t, 18:] = nl / rn
        bilin[t] = np.outer(mn, mf).ravel()
        f_dots[t] = EFD_FVECS_15 @ mf

    feat = np.nan_to_num(np.concatenate([n6, n5, fa, fe, go6, hp90, kps_n, eu_sc, bilin, f_dots], axis=-1).astype(np.float32))
    return feat, np.nan_to_num(n6)


def build_per_frame_3d_v15(d: Dict[str, np.ndarray], pos: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    T_src = len(d["palm_n6"])
    pos_c = np.clip(pos, 0, T_src - 1)
    n6 = d["palm_n6"][pos_c].astype(np.float32)
    n5 = d["palm_n5"][pos_c].astype(np.float32)
    fa = d["f_axis"][pos_c].astype(np.float32)
    fe = d["f_ext"][pos_c].astype(np.float32)
    go6 = d["global_rot6"][pos_c].astype(np.float32)
    hp90 = d["hand_pose90"][pos_c].astype(np.float32)
    kps = d["kps_3d"][pos_c].astype(np.float32)
    pose = d["pose_body"][pos_c].astype(np.float32)
    aux = d["aux"][pos_c].astype(np.float32)
    vit = d["vit_feat"][pos_c].astype(np.float32)

    T = len(pos_c)
    kps_n = np.zeros((T, 60), dtype=np.float32)
    eu_sc = np.zeros((T, 36), dtype=np.float32)
    bilin = np.zeros((T, 9), dtype=np.float32)
    for t in range(T):
        kp = kps[t]
        sc = float(np.linalg.norm(kp[9] - kp[0])) + 1e-6
        kps_n[t] = ((kp[1:] - kp[0:1]) / sc).ravel()
        mn = _unit(n6[t]); mf = _unit(fa[t])
        nu = EFD_UAX_15 @ mn; nl = EFD_LAX_15 @ mn
        rn = np.sqrt(nu * nu + nl * nl + 1e-8)
        eu_sc[t, :18] = nu / rn; eu_sc[t, 18:] = nl / rn
        bilin[t] = np.outer(mn, mf).ravel()

    dn = np.zeros((T, 3), dtype=np.float32)
    dw = np.zeros((T, 3), dtype=np.float32)
    if T > 1:
        dn[1:] = n6[1:] - n6[:-1]
        dw[1:] = pose[1:, 0:3] - pose[:-1, 0:3]

    aux_hand = np.stack([aux[:, 0], aux[:, 1], -n6[:, 2]], axis=-1)
    hand_kin = np.nan_to_num(np.concatenate([
        n6, n5, fa, fe, go6, hp90, kps_n, eu_sc, bilin, dn, aux_hand,
    ], axis=-1).astype(np.float32))
    body_kin = np.nan_to_num(np.concatenate([pose, aux[:, [3, 4, 5, 6, 7]], dw], axis=-1).astype(np.float32))
    return hand_kin, body_kin, np.nan_to_num(vit), np.nan_to_num(n6), np.nan_to_num(fa)


def extract_v15_hold_features(d: Dict[str, np.ndarray], idxs: List[int]) -> Dict[str, np.ndarray]:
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

    mn6 = _unit(wmean(n6)); mn5 = _unit(wmean(n5))
    mfa = _unit(wmean(fa)); mfe = _unit(wmean(fe))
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

    nu18 = EFD_UAX_15 @ mn6; nl18 = EFD_LAX_15 @ mn6
    r18 = np.sqrt(nu18 * nu18 + nl18 * nl18 + 1e-8)
    sin18, cos18 = nu18 / r18, nl18 / r18

    a_safe_fa = math.radians(hamnosys_euler_roll_safe_v15_deg(mn6, mfa))
    a_safe_fe = math.radians(hamnosys_euler_roll_safe_v15_deg(mn6, mfe))
    a_s18_emp, vm_s18_emp = hamnosys_soft18_from_f_v15_deg(mn6, mfa, temp=10.0, empirical=True)
    _, vm_s18_off = hamnosys_soft18_from_f_v15_deg(mn6, mfa, temp=10.0, empirical=False)
    a_s18_r = math.radians(a_s18_emp)

    hand_3d = np.nan_to_num(np.concatenate([
        mn6, mn5, mfa, mfe, f_prox, u_tr, th, ext4, mgo, nf_out,
        [math.sin(a_safe_fa), math.cos(a_safe_fa), math.sin(a_safe_fe), math.cos(a_safe_fe),
         math.sin(a_s18_r), math.cos(a_s18_r), float(-mn6[2])],
        vm_s18_emp, vm_s18_off, sin18, cos18, mkps_n[1:].ravel(),
    ]).astype(np.float32))
    body_3d = np.nan_to_num(np.concatenate([
        n_arm_out, forearm, upperarm, mpose[0:6], mpose[12:15], mpose[18:24], maux[[1, 3, 4, 6]],
    ]).astype(np.float32))
    efd_inv = np.nan_to_num(np.concatenate([mfa, [float(mfa @ ev) for ev in EFD_FVECS_15], ext4]).astype(np.float32))
    efd_feat = np.nan_to_num(np.concatenate([
        mfa, mfe, f_prox, u_tr, th, mn6, mgo, forearm, upperarm, mkps_n[1:].ravel(), ext4, mpose[18:24],
    ]).astype(np.float32))

    return {
        "hand_3d": hand_3d, "body_3d": body_3d, "efd_inv": efd_inv, "efd_feat": efd_feat,
        "palm_n": mn6.astype(np.float32), "f_axis": mfa.astype(np.float32),
        "vit": np.nan_to_num(mvit.astype(np.float32)),
    }


def build_pure3d_vec_v15(h: Dict[str, np.ndarray], p_efd: np.ndarray) -> np.ndarray:
    eu, _ = soft_efd_euler_features_v15(h["palm_n"], p_efd, kappa=6.0)
    return np.concatenate([h["hand_3d"], eu, p_efd]).astype(np.float32)


def _tta_view_v15(h_img: torch.Tensor, mode: int) -> torch.Tensor:
    if mode == 0:
        return h_img
    B, T, C, H, W = h_img.shape
    x = h_img.reshape(B * T, C, H, W)
    if mode == 1:
        m = max(6, H // 20)
        return F.interpolate(x[:, :, m:H - m, m:W - m], size=(H, W), mode="bilinear", align_corners=False).reshape(B, T, C, H, W)
    m = max(6, H // 24)
    small = F.interpolate(x, size=(H - 2 * m, W - 2 * m), mode="bilinear", align_corners=False)
    return F.pad(small, (m, m, m, m), mode="replicate").reshape(B, T, C, H, W)


class SignPhonoV15Predictor:
    """Loads all trained SignPhono v15 experts and predicts HamNoSys palm orientation."""

    def __init__(self, ckpt_dir: Optional[Path] = None, device: Optional[str] = None):
        self.ckpt_dir = Path(ckpt_dir) if ckpt_dir else (Path(__file__).resolve().parent / "checkpoints")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        # 1. Pure-3D Hand Transformer (3 seeds — always included in Git!)
        p3_ckpt = torch.load(str(self.ckpt_dir / "signphono_pure3d_trans_v15.pt"), map_location="cpu", weights_only=False)
        self.p3_mu = p3_ckpt["mu"].astype(np.float32)
        self.p3_sd = p3_ckpt["sd"].astype(np.float32)
        self.p3_models = []
        for st in p3_ckpt["states"]:
            m = Pure3DHandTransformer().to(self.device)
            m.load_state_dict(st)
            m.eval()
            self.p3_models.append(m)

        # 2. Calibration metadata (always included in Git!)
        self.meta_sup = joblib.load(str(self.ckpt_dir / "signphono_single_v15_super_meta.joblib"))
        self.meta_cal = joblib.load(str(self.ckpt_dir / "signphono_single_v15_final_calibrated.joblib"))

        # 3. Large v15 checkpoints (from Release `v15-weights` via download_v15_weights.py)
        geo_p = self.ckpt_dir / "signphono_geo3d_v15.joblib"
        self.b15 = joblib.load(str(geo_p)) if geo_p.exists() else None

        self.vis_models = {}
        for key, fn in [
            ("convnext_real", "signphono_vision3d_v15_convnext_real.pt"),
            ("swinhand", "signphono_vision3d_v15_swinhand.pt"),
            ("convnext", "signphono_vision3d_v15_convnext.pt"),
        ]:
            fp = self.ckpt_dir / fn
            if fp.exists():
                ck = torch.load(str(fp), map_location="cpu", weights_only=False)
                net = SignPhonoVision3DV15Net(mode=ck["mode"]).to(self.device)
                net.load_state_dict(ck["state_dict"])
                net.eval()
                self.vis_models[key] = (net, ck)

        self.full_mode = (self.b15 is not None) and (len(self.vis_models) == 3)

    @torch.no_grad()
    def _run_pure3d(self, d: Dict[str, np.ndarray], core: List[int]) -> Tuple[np.ndarray, np.ndarray]:
        ft, pn = extract_seq_pure3d(d, core, 8)
        x = np.clip((ft[None, ...] - self.p3_mu) / self.p3_sd, -8.0, 8.0)
        xt = torch.from_numpy(x).to(self.device)
        pnt = torch.from_numpy(pn[None, ...]).to(self.device)
        pp = np.zeros(8, np.float32); pe = np.zeros(18, np.float32)
        for m in self.p3_models:
            lg_p, lg_e, _ = m(xt, pnt)
            pp += F.softmax(lg_p, dim=-1).cpu().numpy()[0] / len(self.p3_models)
            pe += F.softmax(lg_e, dim=-1).cpu().numpy()[0] / len(self.p3_models)
        return pp, pe

    @torch.no_grad()
    def _run_vision3d(self, key: str, hand_imgs8: np.ndarray, body_imgs4: np.ndarray,
                      d: Dict[str, np.ndarray], pos8: np.ndarray, lang: Optional[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        net, ck = self.vis_models[key]
        hkin, bkin, vit, pn, fa = build_per_frame_3d_v15(d, pos8)
        hkin = np.clip((hkin - ck["hk_m"]) / ck["hk_s"], -8.0, 8.0)
        bkin = np.clip((bkin - ck["bk_m"]) / ck["bk_s"], -8.0, 8.0)
        vit = np.clip((vit - ck["vt_m"]) / ck["vt_s"], -8.0, 8.0)
        lid = torch.tensor([LANG_TO_ID.get(lang, UNK_LANG_ID) if (net.use_body and lang) else UNK_LANG_ID], dtype=torch.long, device=self.device)

        p_acc = np.zeros(8, np.float32); e_acc = np.zeros(18, np.float32); c_acc = np.zeros(2, np.float32)
        n_views = 0
        for sel4 in ([0, 2, 5, 7], [1, 3, 4, 6]):
            ht = _to_norm_tensor(hand_imgs8[sel4]).unsqueeze(0).to(self.device)
            bt = _to_norm_tensor(body_imgs4[[1, 2]]).unsqueeze(0).to(self.device)
            hkt = torch.from_numpy(hkin[sel4]).unsqueeze(0).to(self.device)
            bkt = torch.from_numpy(bkin[sel4]).unsqueeze(0).to(self.device)
            vtt = torch.from_numpy(vit[sel4]).unsqueeze(0).to(self.device)
            pnt = torch.from_numpy(pn[sel4]).unsqueeze(0).to(self.device)
            fat = torch.from_numpy(fa[sel4]).unsqueeze(0).to(self.device)
            for tta in (0, 1, 2):
                out = net(_tta_view_v15(ht, tta), bt, hkt, bkt, vtt, pnt, fat, lid)
                p_clip = F.softmax(out["palm_clip_lg"], dim=-1).cpu().numpy()[0]
                p_frm = F.softmax(out["palm_frame_lg"], dim=-1).mean(dim=1).cpu().numpy()[0]
                p_acc += 0.60 * p_clip + 0.40 * p_frm
                e_acc += F.softmax(out["efd_clip_lg"], dim=-1).cpu().numpy()[0]
                c_acc += out["palm_circ"].cpu().numpy()[0]
                n_views += 1
        return p_acc / n_views, e_acc / n_views, c_acc / n_views

    def predict_from_features(self, d: Dict[str, np.ndarray], hand_imgs8: Optional[np.ndarray] = None,
                              body_imgs4: Optional[np.ndarray] = None, pos8: Optional[np.ndarray] = None,
                              lang: Optional[str] = None) -> Dict:
        st, ap = select_stillest_and_apex(d)
        core = sorted(set(st) | set(ap))
        P_p3t, Pe_p3t = self._run_pure3d(d, core)

        if (not self.full_mode) or hand_imgs8 is None or body_imgs4 is None or pos8 is None:
            P_final = P_p3t
            Pe_final = Pe_p3t
            mode_used = "pure3d_only"
        else:
            P_cr, Pe_cr, Cr_cr = self._run_vision3d("convnext_real", hand_imgs8, body_imgs4, d, pos8, lang)
            P_sw, Pe_sw, Cr_sw = self._run_vision3d("swinhand", hand_imgs8, body_imgs4, d, pos8, None)
            P_cm, Pe_cm, Cr_cm = self._run_vision3d("convnext", hand_imgs8, body_imgs4, d, pos8, lang)

            Pe_vis = (Pe_cm + Pe_cr + Pe_sw + Pe_p3t) / 4.0
            Pe_vis /= Pe_vis.sum() + 1e-12

            hst = extract_v15_hold_features(d, st)
            hap = extract_v15_hold_features(d, ap)
            b15 = self.b15
            vp = b15["vit_pca"].transform(b15["vit_sc"].transform(hst["vit"][None, :])).astype(np.float32)
            Xe = np.concatenate([hst["efd_feat"][None, :], hap["f_axis"][None, :], vp[:, :40]], axis=1)
            Pe_3d = (0.30 * _p_cls(b15["efd_svc"], Xe, 18) + 0.14 * _p_cls(b15["efd_lda"], Xe, 18)
                     + 0.26 * _p_cls(b15["efd_lgb"], Xe, 18) + 0.30 * predict_margin_mlp(b15["efd_mlp"], Xe, self.device))[0]
            Pe_3d /= Pe_3d.sum() + 1e-12
            Pe_final = 0.42 * Pe_3d + 0.58 * Pe_vis
            Pe_final /= Pe_final.sum() + 1e-12

            e1, vm1 = soft_efd_euler_features_v15(hst["palm_n"], Pe_final, 6.0)
            e2, _ = soft_efd_euler_features_v15(hap["palm_n"], Pe_final, 6.0)
            Xh = np.concatenate([hst["hand_3d"], hap["palm_n"], hap["f_axis"], e1, e2, Pe_final, vp[0]])[None, :].astype(np.float32)
            Xf = np.concatenate([Xh, hst["body_3d"][None, :]], axis=1).astype(np.float32)

            P_gh = (0.22 * _p_cls(b15["m_hand_svc"], Xh, 8) + 0.19 * _p_cls(b15["m_hand_lgb"], Xh, 8)
                    + 0.21 * _p_cls(b15["m_hand_cat"], Xh, 8) + 0.16 * _p_cls(b15["m_hand_xgb"], Xh, 8)
                    + 0.17 * predict_margin_mlp(b15["m_hand_mlp"], Xh, self.device) + 0.05 * vm1[None, :])[0]
            P_gr = (0.30 * _p_cls(b15["m_real_svc"], Xf, 8) + 0.26 * _p_cls(b15["m_real_cat"], Xf, 8)
                    + 0.16 * _p_cls(b15["m_real_et"], Xf, 8) + 0.23 * predict_margin_mlp(b15["m_real_mlp"], Xf, self.device)
                    + 0.05 * vm1[None, :])[0]

            Xei = hst["efd_inv"][None, :]
            Pei = (0.55 * _p_cls(b15["efd_inv_svc"], Xei, 18) + 0.45 * _p_cls(b15["efd_inv_lgb"], Xei, 18))[0]
            Pei = 0.42 * (Pei / (Pei.sum() + 1e-12)) + 0.58 * Pe_vis
            Pei /= Pei.sum() + 1e-12
            Xp3 = build_pure3d_vec_v15(hst, Pei)[None, :]
            P_gp3 = (0.30 * _p_cls(b15["m_p3_svc"], Xp3, 8) + 0.22 * _p_cls(b15["m_p3_lgb"], Xp3, 8)
                     + 0.26 * _p_cls(b15["m_p3_cat"], Xp3, 8) + 0.22 * predict_margin_mlp(b15["m_p3_mlp"], Xp3, self.device))[0]

            s_hat = float(b15["reg_sin"].predict(Xh)[0]); c_hat = float(b15["reg_cos"].predict(Xh)[0])
            cr_vis = (Cr_cm + Cr_cr + Cr_sw) / 3.0
            sa = 0.40 * s_hat + 0.60 * float(cr_vis[0]); ca = 0.40 * c_hat + 0.60 * float(cr_vis[1])
            rn = math.sqrt(sa * sa + ca * ca + 1e-8); sa /= rn; ca /= rn
            tgt_r = np.radians(PALM_EMPIRICAL_DEG)
            cd = ca * np.cos(tgt_r) + sa * np.sin(tgt_r)
            P_circ = np.exp(5.5 * (cd - cd.max())); P_circ /= P_circ.sum()

            p_list = [P_cr, P_sw, P_cm, P_p3t, P_gh, P_gr, P_gp3, P_circ]
            w_a = self.meta_sup["w_a"]
            LP = sum(float(w_a[e]) * np.log(np.clip(p_list[e], 1e-6, 1.0)) for e in range(len(w_a)))
            LP -= LP.max()
            P_raw = np.exp(LP); P_raw /= P_raw.sum()

            # 16-pair boundary reranking
            ord2 = np.argsort(-P_raw)
            a, b = int(ord2[0]), int(ord2[1])
            if (P_raw[a] - P_raw[b]) < 0.28:
                key = (min(a, b), max(a, b))
                if key in b15["pair_rerankers"]:
                    rr = b15["pair_rerankers"][key]
                    p_hi = 0.55 * float(rr["svc"].predict_proba(Xh)[0, 1]) + 0.45 * float(rr["lgb"].predict_proba(Xh)[0, 1])
                    tot = float(P_raw[key[0]] + P_raw[key[1]])
                    P_raw[key[1]] = (1.0 - 0.18) * P_raw[key[1]] + 0.18 * tot * p_hi
                    P_raw[key[0]] = (1.0 - 0.18) * P_raw[key[0]] + 0.18 * tot * (1.0 - p_hi)
                    P_raw /= P_raw.sum()

            # Zero-leakage Posterior Prior Inversion
            pi_va = self.meta_cal["pi_mod_va"]
            gamma = float(self.meta_cal["gamma"])
            P_final = P_raw / (pi_va ** gamma)
            P_final /= P_final.sum()
            mode_used = "full_v15_ensemble"

        order = np.argsort(-P_final)
        return {
            "palm_tag": PALM_TAGS[int(order[0])],
            "confidence": round(float(P_final[int(order[0])]), 4),
            "top2": [PALM_TAGS[int(order[0])], PALM_TAGS[int(order[1])]],
            "efd_tag": EFD_TAGS[int(np.argmax(Pe_final))],
            "probabilities": {PALM_TAGS[i]: round(float(P_final[i]), 4) for i in range(8)},
            "mode": mode_used,
        }
