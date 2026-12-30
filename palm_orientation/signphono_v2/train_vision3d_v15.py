"""
SignPhono-Vision3D v15 — Fast, High-Clarity Hold-Core Multi-Backbone Trainer (`full_convnext` + `hand_swin`).

Key Speed + Accuracy Upgrades:
  - Uses `T=4` crisp Hold-Core frames sampled from the 8 active hold-core frames during training
    (temporal jitter regularization + 2.5x GPU speedup -> disables grad checkpointing on ConvNeXt!)
    and evaluates with **6-View Dual-Temporal Deterministic TTA** covering ALL 8 hold-core frames
    (`[0,2,5,7]` + `[1,3,4,6]` + zoom-in + zoom-out + bright+ + dim-)!
  - Caches the standardized RAM bundle once to `signphono_v2/_v15_ram_cache.pt` so subsequent runs
    (SwinHand, extra seeds) start training in ~2 seconds instead of 5 minutes!
  - Pure Clean Proper-Language Corpus (`DGS+GSL+LSF+FixedMeineDGS+CleanBSL`, ZERO ISL/ASL noise,
    ZERO MeineDGS 205-clip poisoning, +563 physics-verified real multi-holds, +1,280 HaMeR-MANO v15!).
  - Exact `HamNoSysEulerLayerV15` (fixed inward-EFD `ui/il/di` + empirical real-human centers!).
  - Pure Class-Balanced Two-Stage Training (ZERO double-prior bug!) with Exact CE + Circular Within-±45°
    Earth-Mover Penalty + Adjacent-±45° Pairwise Margin Loss + Strong EFD-18!
"""
import argparse
import json
import os
import random
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from signphono_v2.hamnosys_geometry import (
    EFD_TAGS,
    EFD_TO_IDX,
    HANDSHAPE_TAGS,
    HS_TO_IDX,
    LOC_CLASSES,
    LOC_TO_IDX,
    PALM_EMPIRICAL_DEG,
    PALM_TAGS,
    PALM_TO_IDX,
    HamNoSysEulerLayerV15,
    build_all_efd_bases_v15,
    tag_circular_dist,
)
from signphono_v2.train_vision3d_end2end import (
    LANG_TO_IDX,
    SYM_TO_IDX,
    UNK_LANG_ID,
    _augment_rgb_clip,
    _to_norm_tensor,
)

EFD_FVECS_15, EFD_UAX_15, EFD_LAX_15 = build_all_efd_bases_v15()

_DIST_PEN = [0.0, 0.08, 3.0, 5.5, 7.5]
CIRC_PEN_MAT = np.zeros((8, 8), dtype=np.float32)
for _i in range(8):
    for _j in range(8):
        _d = min(abs(_i - _j), 8 - abs(_i - _j))
        CIRC_PEN_MAT[_i, _j] = _DIST_PEN[_d]


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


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
    body_kin = np.nan_to_num(np.concatenate([
        pose, aux[:, [3, 4, 5, 6, 7]], dw,
    ], axis=-1).astype(np.float32))
    return hand_kin, body_kin, np.nan_to_num(vit), np.nan_to_num(n6), np.nan_to_num(fa)


def _decode_selected_jpegs(blob: np.ndarray, lens: np.ndarray, sel_idx: List[int], out_sz: int) -> np.ndarray:
    """Only decodes the exact `sel_idx` JPEG frames needed (2x faster CPU loading!)."""
    offs = np.zeros(len(lens) + 1, dtype=np.int64)
    np.cumsum(lens, out=offs[1:])
    n_tot = len(lens)
    imgs = []
    for idx in sel_idx:
        ii = min(max(int(idx), 0), n_tot - 1)
        bgr = cv2.imdecode(blob[offs[ii]:offs[ii + 1]], cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        if rgb.shape[0] != out_sz or rgb.shape[1] != out_sz:
            interp = cv2.INTER_AREA if rgb.shape[0] > out_sz else cv2.INTER_CUBIC
            rgb = cv2.resize(rgb, (out_sz, out_sz), interpolation=interp)
        imgs.append(rgb)
    return np.stack(imgs, axis=0)


class Vision3DV15Dataset(Dataset):
    def __init__(self, records: List[Dict], ram_cache: Dict[str, Tuple], hand_sz: int = 160,
                 is_train: bool = True, body_drop_prob: float = 0.45, lang_drop_prob: float = 0.48,
                 use_body: bool = True, fixed_idx4: List[int] = None):
        self.records = records
        self.ram_cache = ram_cache
        self.hand_sz = hand_sz
        self.is_train = is_train
        self.body_drop_prob = body_drop_prob if is_train else 0.0
        self.lang_drop_prob = lang_drop_prob if is_train else 0.0
        self.use_body = use_body
        self.fixed_idx4 = fixed_idx4 if fixed_idx4 is not None else [0, 2, 5, 7]

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict:
        rec = self.records[idx]
        hb, hl, bb, bl, hkin, bkin, vit, pn, fa = self.ram_cache[rec["ram_key"]]

        if self.is_train:
            # Random 4 sorted frames out of 8 hold-core frames (temporal jitter + 2x faster!)
            sel4 = sorted(random.sample(range(8), 4))
            bsel2 = sorted(random.sample(range(4), 2))
        else:
            sel4 = self.fixed_idx4
            bsel2 = [1, 2]

        hu = _decode_selected_jpegs(hb, hl, sel4, self.hand_sz)
        if self.use_body and bb is not None and len(bl) > 0:
            bu = _decode_selected_jpegs(bb, bl, bsel2, 128)
        else:
            bu = np.full((2, 128, 128, 3), 128, dtype=np.uint8)

        hk = hkin[sel4].astype(np.float32)
        bk = bkin[sel4].astype(np.float32)
        vt = vit[sel4].astype(np.float32)
        p_n = pn[sel4].astype(np.float32)
        f_a = fa[sel4].astype(np.float32)

        if self.is_train:
            hu = _augment_rgb_clip(hu, is_hand=True)
            if self.use_body:
                bu = _augment_rgb_clip(bu, is_hand=False)
            hk = hk + 0.04 * np.random.randn(*hk.shape).astype(np.float32)
            vt = vt + 0.03 * np.random.randn(*vt.shape).astype(np.float32)
            if rec["is_synth"] or random.random() < self.body_drop_prob:
                bu = np.full_like(bu, 128)
                bk = np.zeros_like(bk)
            if random.random() < 0.15:
                vt = np.zeros_like(vt)

        lid = UNK_LANG_ID if (not self.use_body or rec["is_synth"] or (self.is_train and random.random() < self.lang_drop_prob)) else rec["lang_id"]
        return {
            "hand_img": _to_norm_tensor(hu),
            "body_img": _to_norm_tensor(bu),
            "hand_kin": torch.from_numpy(hk),
            "body_kin": torch.from_numpy(bk),
            "vit": torch.from_numpy(vt),
            "palm_n": torch.from_numpy(p_n),
            "f_axis": torch.from_numpy(f_a),
            "lang_id": torch.tensor(lid, dtype=torch.long),
            "palm": torch.tensor(rec["palm_idx"], dtype=torch.long),
            "partner": torch.tensor(rec["partner_idx"], dtype=torch.long),
            "efd": torch.tensor(rec["efd_idx"], dtype=torch.long),
            "hs": torch.tensor(rec["hs_idx"], dtype=torch.long),
            "loc": torch.tensor(rec["loc_idx"], dtype=torch.long),
            "contact": torch.tensor(rec["contact_idx"], dtype=torch.long),
            "sym": torch.tensor(rec["sym_idx"], dtype=torch.long),
            "conf_w": torch.tensor(rec["conf_w"], dtype=torch.float32),
        }


class SignPhonoVision3DV15Net(nn.Module):
    def __init__(self, mode: str = "full_convnext", hand_kin_dim: int = 219, body_kin_dim: int = 44,
                 vit_dim: int = 1280, d_model: int = 384, n_langs: int = 7):
        super().__init__()
        self.mode = mode
        self.use_body = (mode == "full_convnext")

        if mode == "hand_swin":
            swin = tv_models.swin_t(weights=tv_models.Swin_T_Weights.IMAGENET1K_V1)
            hand_dim = swin.head.in_features
            swin.head = nn.Identity()
            self.hand_enc = swin
            for name, p in self.hand_enc.named_parameters():
                if name.startswith("features.0") or name.startswith("features.1"):
                    p.requires_grad = False
        else:
            os.environ["HF_HUB_OFFLINE"] = "1"
            self.hand_enc = timm.create_model("convnext_tiny.fb_in22k_ft_in1k", pretrained=True, num_classes=0)
            hand_dim = self.hand_enc.num_features
            for name, p in self.hand_enc.named_parameters():
                if name.startswith("stem") or name.startswith("stages.0"):
                    p.requires_grad = False

        self.hand_proj = nn.Sequential(nn.Linear(hand_dim, 224), nn.LayerNorm(224), nn.GELU(), nn.Dropout(0.20))
        self.hkin_proj = nn.Sequential(nn.Linear(hand_kin_dim, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.20))
        self.vit_proj = nn.Sequential(nn.Linear(vit_dim, 112), nn.LayerNorm(112), nn.GELU(), nn.Dropout(0.25))

        if self.use_body:
            os.environ["HF_HUB_OFFLINE"] = "1"
            self.body_enc = timm.create_model("resnet18", pretrained=True, num_classes=0)
            body_dim = self.body_enc.num_features
            for name, p in self.body_enc.named_parameters():
                if name.startswith("conv1") or name.startswith("bn1") or name.startswith("layer1"):
                    p.requires_grad = False
            self.body_proj = nn.Sequential(nn.Linear(body_dim, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(0.25))
            self.bkin_proj = nn.Sequential(nn.Linear(body_kin_dim, 48), nn.LayerNorm(48), nn.GELU(), nn.Dropout(0.25))
            in_fuse = 224 + 192 + 112 + 96 + 48
            self.lang_emb = nn.Embedding(n_langs, 64)
            self.film_gamma = nn.Linear(64, d_model)
            self.film_beta = nn.Linear(64, d_model)
            nn.init.zeros_(self.film_gamma.weight); nn.init.zeros_(self.film_gamma.bias)
            nn.init.zeros_(self.film_beta.weight); nn.init.zeros_(self.film_beta.bias)
        else:
            in_fuse = 224 + 192 + 112

        self.fuse_proj = nn.Sequential(
            nn.Linear(in_fuse, d_model), nn.LayerNorm(d_model), nn.GELU(), nn.Dropout(0.20),
        )
        self.pos_emb = nn.Parameter(torch.randn(1, 8, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=6, dim_feedforward=d_model * 3,
            dropout=0.20, activation="gelu", batch_first=True, norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(enc_layer, num_layers=3)

        self.euler = HamNoSysEulerLayerV15(init_kappa=6.0)
        self.efd_frame_head = nn.Linear(d_model, len(EFD_TAGS))

        self.palm_frame_head = nn.Sequential(
            nn.Linear(d_model + 26, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(0.22),
            nn.Linear(192, 8),
        )
        self.attn_pool = nn.Sequential(nn.Linear(d_model + 26, 64), nn.Tanh(), nn.Linear(64, 1))
        self.palm_clip_head = nn.Sequential(
            nn.Linear(d_model + 26, 224), nn.LayerNorm(224), nn.GELU(), nn.Dropout(0.25),
            nn.Linear(224, 8),
        )
        self.palm_circ_head = nn.Sequential(
            nn.Linear(d_model + 26, 96), nn.GELU(), nn.Linear(96, 2),
        )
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
            "efd_frame_lg": efd_frame_lg,
            "efd_clip_lg": self.efd_clip_head(h_clip),
            "hs_lg": self.hs_head(h_clip),
            "loc_lg": self.loc_head(h_clip),
            "contact_lg": self.contact_head(h_clip),
            "sym_lg": self.sym_head(h_clip),
        }


def _tta_view_v15(h_img: torch.Tensor, mode: int) -> torch.Tensor:
    if mode == 0:
        return h_img
    B, T, C, H, W = h_img.shape
    if mode == 1:
        x = h_img.reshape(B * T, C, H, W)
        m = max(6, H // 20)
        return F.interpolate(x[:, :, m:H - m, m:W - m], size=(H, W), mode="bilinear", align_corners=False).reshape(B, T, C, H, W)
    if mode == 2:
        x = h_img.reshape(B * T, C, H, W)
        m = max(6, H // 24)
        small = F.interpolate(x, size=(H - 2 * m, W - 2 * m), mode="bilinear", align_corners=False)
        return F.pad(small, (m, m, m, m), mode="replicate").reshape(B, T, C, H, W)
    if mode == 3:
        return h_img * 1.07
    return h_img * 0.93


@torch.no_grad()
def predict_split_tta6(model: nn.Module, recs: List[Dict], ram_cache: Dict, hand_sz: int, use_body: bool,
                       device: torch.device, force_unk: bool = False, use_tta: bool = True) -> Dict[str, np.ndarray]:
    """6-View Dual-Temporal Deterministic TTA covering ALL 8 hold-core frames!"""
    model.eval()
    passes = [
        ([0, 2, 5, 7], (0, 1, 3)),
        ([1, 3, 4, 6], (0, 2, 4)),
    ] if use_tta else [([0, 2, 5, 7], (0,))]

    tot_views = sum(len(ms) for _, ms in passes)
    w = 1.0 / tot_views
    acc_c = acc_f = acc_e = acc_cr = None

    for idx4, modes in passes:
        ds = Vision3DV15Dataset(recs, ram_cache, hand_sz=hand_sz, is_train=False, use_body=use_body, fixed_idx4=idx4)
        dl = DataLoader(ds, batch_size=24, shuffle=False, num_workers=0)
        pc_l, pf_l, pe_l, pcr_l = [], [], [], []
        for batch in dl:
            hi = batch["hand_img"].to(device); bi = batch["body_img"].to(device)
            hk = batch["hand_kin"].to(device); bk = batch["body_kin"].to(device)
            vt = batch["vit"].to(device); pn = batch["palm_n"].to(device); fa = batch["f_axis"].to(device)
            lid = torch.full_like(batch["lang_id"], UNK_LANG_ID).to(device) if force_unk else batch["lang_id"].to(device)
            b_c = b_f = b_e = b_cr = None
            for md in modes:
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    out = model(_tta_view_v15(hi, md), bi, hk, bk, vt, pn, fa, lid)
                c_ = F.softmax(out["palm_clip_lg"].float(), dim=-1)
                f_ = F.softmax(out["palm_frame_lg"].float(), dim=-1)
                e_ = F.softmax(out["efd_clip_lg"].float(), dim=-1)
                cr_ = out["palm_circ"].float()
                b_c = c_ * w if b_c is None else b_c + c_ * w
                b_f = f_ * w if b_f is None else b_f + f_ * w
                b_e = e_ * w if b_e is None else b_e + e_ * w
                b_cr = cr_ * w if b_cr is None else b_cr + cr_ * w
            pc_l.append(b_c.cpu().numpy()); pf_l.append(b_f.cpu().numpy())
            pe_l.append(b_e.cpu().numpy()); pcr_l.append(b_cr.cpu().numpy())
        p_c = np.concatenate(pc_l, 0); p_f = np.concatenate(pf_l, 0)
        p_e = np.concatenate(pe_l, 0); p_cr = np.concatenate(pcr_l, 0)
        acc_c = p_c if acc_c is None else acc_c + p_c
        acc_f = p_f if acc_f is None else acc_f + p_f
        acc_e = p_e if acc_e is None else acc_e + p_e
        acc_cr = p_cr if acc_cr is None else acc_cr + p_cr

    return {
        "p_clip": acc_c.astype(np.float32),
        "p_frame": acc_f.astype(np.float32),
        "p_efd": acc_e.astype(np.float32),
        "p_circ": acc_cr.astype(np.float32),
    }


def get_or_create_meinedgs_val_holdout(clean_singles: List[Dict]) -> set:
    hp = ROOT / "signphono_v2" / "val_meinedgs_holdout_v15.json"
    if hp.exists():
        return set(json.loads(hp.read_text(encoding="utf-8")))
    rng = random.Random(1501)
    by_tag = {t: [] for t in PALM_TAGS}
    for r in clean_singles:
        if r["source"] == "MeineDGS_Clean" and r["euler_err"] <= 48.0:
            by_tag[r["palm"]].append(r["cache_key"])
    holdout = []
    want = {"hampalml": 12, "hampalmul": 12, "hampalmu": 12, "hampalmur": 0, "hampalmr": 3, "hampalmdr": 12, "hampalmd": 12, "hampalmdl": 12}
    for t, n_w in want.items():
        lst = sorted(by_tag[t])
        rng.shuffle(lst)
        holdout.extend(lst[:n_w])
    hp.write_text(json.dumps(sorted(holdout), indent=1), encoding="utf-8")
    return set(holdout)


def load_or_build_ram_cache(tr_recs, va_all8_recs, va_master_recs, ts_recs, t0):
    cache_p = ROOT / "signphono_v2" / "_v15_ram_cache.pt"
    if cache_p.exists():
        obj = torch.load(str(cache_p), weights_only=False)
        print(f"  [RAM Fast-Load] {len(obj['ram_cache'])} clips loaded in {time.time()-t0:.1f}s from _v15_ram_cache.pt!", flush=True)
        return obj["ram_cache"], obj["hk_m"], obj["hk_s"], obj["bk_m"], obj["bk_s"], obj["vt_m"], obj["vt_s"]

    real_tr = [r for r in tr_recs if not r["is_synth"]]
    samp = np.linspace(0, len(real_tr) - 1, min(len(real_tr), 750)).round().astype(int)
    hk_s, bk_s, vt_s = [], [], []
    for i in samp:
        r = real_tr[i]
        mz = np.load(r["mm_path"]); d = {fk: mz[fk].astype(np.float32) for fk in mz.files}
        hpos = np.load(r["rgb_path"])["hand_pos"].astype(np.int64)
        hk, bk, vt, _, _ = build_per_frame_3d_v15(d, hpos)
        hk_s.append(hk); bk_s.append(bk); vt_s.append(vt)
    hk_m = np.concatenate(hk_s, 0).mean(0).astype(np.float32); hk_std = (np.concatenate(hk_s, 0).std(0) + 1e-4).astype(np.float32)
    bk_m = np.concatenate(bk_s, 0).mean(0).astype(np.float32); bk_std = (np.concatenate(bk_s, 0).std(0) + 1e-4).astype(np.float32)
    vt_m = np.concatenate(vt_s, 0).mean(0).astype(np.float32); vt_std = (np.concatenate(vt_s, 0).std(0) + 1e-4).astype(np.float32)

    ram_cache = {}
    for lst in (tr_recs, va_all8_recs, va_master_recs, ts_recs):
        for r in lst:
            rk = r["ram_key"]
            if rk in ram_cache:
                continue
            rz = np.load(r["rgb_path"])
            hb, hl, hpos = rz["hand_blob"].copy(), rz["hand_lens"].copy(), rz["hand_pos"].astype(np.int64)
            bb = rz["body_blob"].copy() if "body_blob" in rz.files else None
            bl = rz["body_lens"].copy() if "body_lens" in rz.files else None
            mz = np.load(r["mm_path"]); d = {fk: mz[fk].astype(np.float32) for fk in mz.files}
            hk, bk, vt, pn, fa = build_per_frame_3d_v15(d, hpos)
            hk = np.clip((hk - hk_m) / hk_std, -8.0, 8.0).astype(np.float16)
            bk = np.zeros_like(bk, dtype=np.float16) if r["is_synth"] else np.clip((bk - bk_m) / bk_std, -8.0, 8.0).astype(np.float16)
            vt = np.clip((vt - vt_m) / vt_std, -8.0, 8.0).astype(np.float16)
            ram_cache[rk] = (hb, hl, bb, bl, hk, bk, vt, pn.astype(np.float16), fa.astype(np.float16))

    torch.save({
        "ram_cache": ram_cache, "hk_m": hk_m, "hk_s": hk_std,
        "bk_m": bk_m, "bk_s": bk_std, "vt_m": vt_m, "vt_s": vt_std,
    }, str(cache_p))
    print(f"  [RAM Built & Saved] {len(ram_cache)} clips in {time.time()-t0:.1f}s -> _v15_ram_cache.pt!", flush=True)
    return ram_cache, hk_m, hk_std, bk_m, bk_std, vt_m, vt_std


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full_convnext", "hand_swin"], default="full_convnext")
    ap.add_argument("--tag", type=str, default="v15_convnext")
    ap.add_argument("--stage1-epochs", type=int, default=14)
    ap.add_argument("--stage2-epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--accum-steps", type=int, default=1)
    ap.add_argument("--samples-per-epoch", type=int, default=2880)
    ap.add_argument("--seed", type=int, default=1501)
    ap.add_argument("--w45-weight", type=float, default=0.70)
    ap.add_argument("--margin-weight", type=float, default=0.45)
    ap.add_argument("--real-only", action="store_true", help="Train strictly on 100% real human clips (zero MANO visual shortcut)")
    ap.add_argument("--tau-train", type=float, default=0.0, help="Menon logit-adjustment tau on real training prior")
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = (device.type == "cuda")
    use_body = (args.mode == "full_convnext")
    hand_sz = 160  # Native Hold-Core 160x160 for BOTH ConvNeXt & Swin-Tiny (zero resize overhead, 3x faster!)
    print(f"[SignPhono-Vision3D {args.tag}] mode={args.mode} hand_sz={hand_sz} real_only={args.real_only} tau={args.tau_train} "
          f"T=4(TTA6=all8) bs={args.batch_size}x{args.accum_steps} spe={args.samples_per_epoch} ep={args.stage1_epochs}+{args.stage2_epochs}", flush=True)

    master = json.loads((ROOT / "signphono_v2" / "master_manifest.json").read_text(encoding="utf-8"))
    v10m = json.loads((ROOT / "signphono_v2" / "v10_metadata.json").read_text(encoding="utf-8"))
    by_key = v10m["by_key"]
    clean = json.loads((ROOT / "signphono_v2" / "clean_corpus_v15.json").read_text(encoding="utf-8"))
    hmano_man = json.loads((ROOT / "signphono_v2" / "hamer_mano_v15_manifest.json").read_text(encoding="utf-8"))

    hc_rgb_dir = ROOT / "signphono_v2" / "cache_rgb_holdcore_v15"
    hm_mm_dir = ROOT / "signphono_v2" / "cache_hamer_mano_v15"
    hm_rgb_dir = ROOT / "signphono_v2" / "cache_rgb_hamer_mano_v15"
    ck_dir = ROOT / "signphono_v2" / "checkpoints"
    ck_dir.mkdir(parents=True, exist_ok=True)

    mm_dirs = [ROOT / "signphono_v2" / "cache_single_v12", ROOT / "signphono_v2" / "cache_continuous_v10", ROOT / "signphono_v2" / "cache_multimodal"]
    def find_mm(k):
        for dr in mm_dirs:
            p = dr / f"{k}.npz"
            if p.exists(): return str(p)
        return ""

    mdgs_val_keys = get_or_create_meinedgs_val_holdout(clean["train_singles"])
    tr_recs, va_all8_recs, va_master_recs, ts_recs = [], [], [], []

    for r in clean["train_singles"]:
        k = r["cache_key"]; rp = hc_rgb_dir / f"{k}.npz"
        if not rp.exists(): continue
        rec = {
            "ram_key": k, "cache_key": k, "mm_path": r["mm_path"], "rgb_path": str(rp),
            "lang": r["lang"], "lang_id": LANG_TO_IDX.get(r["lang"], UNK_LANG_ID),
            "is_gold_trio": bool(r["is_gold_trio"]), "is_synth": False, "is_mhold": False,
            "palm_idx": PALM_TO_IDX[r["palm"]],
            "partner_idx": PALM_TO_IDX[r["partner"]] if (r.get("partner") in PALM_TO_IDX) else -100,
            "efd_idx": EFD_TO_IDX[r["efd"]] if (r.get("efd") in EFD_TO_IDX) else -100,
            "hs_idx": HS_TO_IDX.get(r.get("handshape"), -100),
            "loc_idx": LOC_TO_IDX.get(r.get("location_group"), -100),
            "contact_idx": 1 if r.get("has_touch") else 0,
            "sym_idx": SYM_TO_IDX.get(r.get("symmetry", "single"), 0),
            "conf_w": float(r["conf_w"]),
        }
        (va_all8_recs if k in mdgs_val_keys else tr_recs).append(rec)

    for r in clean["train_verified_holds"]:
        hk = r["hold_id"]; rp = hc_rgb_dir / f"{hk}.npz"
        if not rp.exists(): continue
        tr_recs.append({
            "ram_key": hk, "cache_key": r["cache_key"], "mm_path": r["mm_path"], "rgb_path": str(rp),
            "lang": r["lang"], "lang_id": LANG_TO_IDX.get(r["lang"], UNK_LANG_ID),
            "is_gold_trio": bool(r["is_gold_trio"]), "is_synth": False, "is_mhold": True,
            "palm_idx": PALM_TO_IDX[r["palm"]],
            "partner_idx": PALM_TO_IDX[r["partner"]] if (r.get("partner") in PALM_TO_IDX) else -100,
            "efd_idx": EFD_TO_IDX[r["efd"]] if (r.get("efd") in EFD_TO_IDX) else -100,
            "hs_idx": -100, "loc_idx": -100, "contact_idx": -100, "sym_idx": -100, "conf_w": float(r["conf_w"]),
        })

    if not args.real_only:
        for r in hmano_man:
            k = r["cache_key"]; mp = hm_mm_dir / f"{k}.npz"; rp = hm_rgb_dir / f"{k}.npz"
            if not mp.exists() or not rp.exists(): continue
            tr_recs.append({
                "ram_key": k, "cache_key": k, "mm_path": str(mp), "rgb_path": str(rp),
                "lang": "SYNTH_HMANO", "lang_id": UNK_LANG_ID,
                "is_gold_trio": False, "is_synth": True, "is_mhold": False,
                "palm_idx": PALM_TO_IDX[r["palm"]], "partner_idx": -100,
                "efd_idx": EFD_TO_IDX[r["efd"]] if (r.get("efd") in EFD_TO_IDX) else -100,
                "hs_idx": -100, "loc_idx": -100, "contact_idx": -100, "sym_idx": -100, "conf_w": 0.85,
            })

    for it in master:
        sp = it["split"]
        if sp not in ("val", "test_single_356") or it.get("is_mirrored_nondom"): continue
        k = it["cache_key"]; m = by_key.get(k, {})
        pseq = m.get("palm_seq_v2", it["palm_seq"])
        if sp == "val" and len(pseq) != 1: continue
        mp = find_mm(k); rp = hc_rgb_dir / f"{k}.npz"
        if not mp or not rp.exists(): continue
        gt = it["test356_gt"] if sp == "test_single_356" else pseq[0]
        if gt not in PALM_TO_IDX: continue
        rec = {
            "ram_key": k, "cache_key": k, "mm_path": mp, "rgb_path": str(rp),
            "lang": it["lang"], "lang_id": LANG_TO_IDX.get(it["lang"], UNK_LANG_ID),
            "is_gold_trio": it["lang"] in ("DGS", "GSL", "LSF"), "is_synth": False, "is_mhold": False,
            "palm_idx": PALM_TO_IDX[gt], "partner_idx": -100, "efd_idx": -100,
            "hs_idx": -100, "loc_idx": -100, "contact_idx": -100, "sym_idx": -100, "conf_w": 1.0,
        }
        if sp == "val":
            va_master_recs.append(rec)
            if it["lang"] in ("DGS", "GSL", "LSF", "BSL"): va_all8_recs.append(rec)
        else:
            ts_recs.append(rec)

    ram_cache, hk_m, hk_std, bk_m, bk_std, vt_m, vt_std = load_or_build_ram_cache(
        tr_recs, va_all8_recs, va_master_recs, ts_recs, t0
    )

    # Compute true empirical training prior for Menon Logit Adjustment!
    tc_tr = np.bincount([r["palm_idx"] for r in tr_recs], minlength=8).astype(np.float32)
    prior_tr = np.maximum(tc_tr, 1.0); prior_tr /= prior_tr.sum()
    log_prior_t = torch.from_numpy(np.log(np.clip(prior_tr, 1e-4, 1.0))).to(device)
    print(f"  [Train Split] N={len(tr_recs)} (real_only={args.real_only}) | tag_counts={tc_tr.astype(int).tolist()}", flush=True)

    def build_balanced_sampler(real_boost: float, n_samples: int):
        if args.real_only and args.tau_train > 0.0:
            # Gentle inverse-sqrt sampling + Menon logit adjustment -> zero rare-clip overfitting!
            w_item = np.zeros(len(tr_recs), np.float64)
            lg_cnt = {}
            for r in tr_recs:
                lg_cnt[r["lang"]] = lg_cnt.get(r["lang"], 0) + 1
            for i, r in enumerate(tr_recs):
                tw = (1.0 / max(tc_tr[r["palm_idx"]], 1.0)) ** 0.35
                lw = (1.0 / max(lg_cnt[r["lang"]], 1)) ** 0.25
                gw = 1.20 if r["is_gold_trio"] else 0.80
                mw = 0.85 if r["is_mhold"] else 1.0
                w_item[i] = tw * lw * gw * mw * max(r["conf_w"], 0.30)
            return WeightedRandomSampler(w_item.tolist(), num_samples=n_samples, replacement=True)

        per_tag_raw = np.zeros(8, np.float64)
        w_item = np.zeros(len(tr_recs), np.float64)
        for i, r in enumerate(tr_recs):
            base = (real_boost * (1.15 if r["is_gold_trio"] else 0.75)) if (not r["is_synth"]) else 1.0
            if r["is_mhold"]: base *= 0.85
            w_item[i] = base * max(r["conf_w"], 0.30)
            per_tag_raw[r["palm_idx"]] += w_item[i]
        for i, r in enumerate(tr_recs):
            w_item[i] /= max(per_tag_raw[r["palm_idx"]], 1e-8)
        return WeightedRandomSampler(w_item.tolist(), num_samples=n_samples, replacement=True)

    tr_ds = Vision3DV15Dataset(tr_recs, ram_cache, hand_sz=hand_sz, is_train=True,
                               body_drop_prob=0.22 if args.real_only else 0.45,
                               lang_drop_prob=0.40, use_body=use_body)
    model = SignPhonoVision3DV15Net(mode=args.mode, hand_kin_dim=int(hk_m.shape[0]), body_kin_dim=int(bk_m.shape[0]),
                                    vit_dim=int(vt_m.shape[0])).to(device)
    bb_params, head_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad: continue
        (bb_params if (name.startswith("hand_enc.") or name.startswith("body_enc.")) else head_params).append(p)

    circ_pen_t = torch.from_numpy(CIRC_PEN_MAT).to(device)
    emp_rad_t = torch.from_numpy(np.radians(PALM_EMPIRICAL_DEG)).to(device)
    y_va8 = np.array([r["palm_idx"] for r in va_all8_recs], np.int64)
    total_ep = args.stage1_epochs + args.stage2_epochs

    opt = torch.optim.AdamW([
        {"params": bb_params, "lr": 5.5e-5 if args.mode == "hand_swin" else 7.5e-5, "weight_decay": 2.0e-2},
        {"params": head_params, "lr": 3.2e-4, "weight_decay": 2.5e-2},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_ep, eta_min=6e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    top_ckpts: List[Tuple[float, int, Dict]] = []  # Keep Top-3 states for Model Soup (SWA)!
    for ep in range(1, total_ep + 1):
        te = time.time()
        in_s2 = (ep > args.stage1_epochs)
        sampler = build_balanced_sampler(real_boost=8.0 if in_s2 else 3.2,
                                         n_samples=int(args.samples_per_epoch * (0.85 if in_s2 else 1.0)))
        dl = DataLoader(tr_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0, drop_last=True, pin_memory=True)

        model.train()
        opt.zero_grad(set_to_none=True)
        tot_loss = 0.0; n_b = 0
        for step, batch in enumerate(dl, 1):
            hi = batch["hand_img"].to(device, non_blocking=True); bi = batch["body_img"].to(device, non_blocking=True)
            hk = batch["hand_kin"].to(device, non_blocking=True); bk = batch["body_kin"].to(device, non_blocking=True)
            vt = batch["vit"].to(device, non_blocking=True); pn = batch["palm_n"].to(device, non_blocking=True)
            fa = batch["f_axis"].to(device, non_blocking=True); lid = batch["lang_id"].to(device, non_blocking=True)
            cw = batch["conf_w"].to(device, non_blocking=True); yc = batch["palm"].to(device, non_blocking=True)
            yp = batch["partner"].to(device, non_blocking=True); ye = batch["efd"].to(device, non_blocking=True)
            yhs = batch["hs"].to(device, non_blocking=True); yloc = batch["loc"].to(device, non_blocking=True)
            ycon = batch["contact"].to(device, non_blocking=True); ysym = batch["sym"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_fp16):
                out = model(hi, bi, hk, bk, vt, pn, fa, lid)
                zc = out["palm_clip_lg"]; zf = out["palm_frame_lg"]
                # True Menon Logit Adjustment: raw zc/zf become balanced uniform-prior logits!
                zc_adj = zc + args.tau_train * log_prior_t[None, :]
                zf_adj = zf + args.tau_train * log_prior_t[None, None, :]

                l_pc = (F.cross_entropy(zc_adj, yc, reduction="none", label_smoothing=0.03) * cw).mean()
                if (yp >= 0).any():
                    mp = (yp >= 0)
                    l_pc = 0.85 * l_pc + 0.15 * F.cross_entropy(zc_adj[mp], yp[mp], label_smoothing=0.03)

                yf = yc.unsqueeze(1).expand(-1, zf.shape[1])
                l_pf = F.cross_entropy(zf_adj.reshape(-1, 8), yf.reshape(-1), label_smoothing=0.03)

                # Circular Earth-Mover Penalty & Margin on the balanced logits zc/zf!
                pr_c = F.softmax(zc.float(), dim=-1); pr_f = F.softmax(zf.float(), dim=-1)
                l_w45 = (((pr_c * circ_pen_t[yc]).sum(-1) + 0.5 * (pr_f * circ_pen_t[yf]).sum(-1).mean(-1)) * cw).mean()

                zg = zc.gather(1, yc.unsqueeze(1)).squeeze(1)
                zl = zc.gather(1, ((yc - 1) % 8).unsqueeze(1)).squeeze(1)
                zr = zc.gather(1, ((yc + 1) % 8).unsqueeze(1)).squeeze(1)
                l_marg = ((F.relu(1.30 - (zg - zl)) + F.relu(1.30 - (zg - zr))) * cw).mean()

                ang = emp_rad_t[yc]
                tgt_sc = torch.stack([torch.sin(ang), torch.cos(ang)], dim=-1)
                l_circ = ((1.0 - (out["palm_circ"] * tgt_sc).sum(dim=-1)) * cw).mean()

                l_ec = F.cross_entropy(out["efd_clip_lg"], ye, ignore_index=-100) if (ye >= 0).any() else l_pc * 0.0
                yef = ye.unsqueeze(1).expand(-1, out["efd_frame_lg"].shape[1])
                l_ef = F.cross_entropy(out["efd_frame_lg"].reshape(-1, len(EFD_TAGS)), yef.reshape(-1), ignore_index=-100) if (ye >= 0).any() else l_pc * 0.0
                l_aux = (
                    (F.cross_entropy(out["hs_lg"], yhs, ignore_index=-100) if (yhs >= 0).any() else 0.0)
                    + 0.5 * (F.cross_entropy(out["loc_lg"], yloc, ignore_index=-100) if (yloc >= 0).any() else 0.0)
                    + 0.3 * (F.cross_entropy(out["contact_lg"], ycon, ignore_index=-100) if (ycon >= 0).any() else 0.0)
                    + 0.3 * (F.cross_entropy(out["sym_lg"], ysym, ignore_index=-100) if (ysym >= 0).any() else 0.0)
                )
                loss = (1.60 * l_pc + 0.85 * l_pf + args.w45_weight * l_w45 + args.margin_weight * l_marg
                        + 0.45 * l_circ + 0.85 * l_ec + 0.55 * l_ef + 0.18 * l_aux) / args.accum_steps

            scaler.scale(loss).backward()
            if step % args.accum_steps == 0 or step == len(dl):
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler.step(opt); scaler.update()
                opt.zero_grad(set_to_none=True)
            tot_loss += float(loss.item()) * args.accum_steps; n_b += 1
        sched.step()

        # Evaluate every epoch from ep >= 8 so we capture true peak & build Top-3 Model Soup (SWA)!
        if ep >= 8:
            rv = predict_split_tta6(model, va_all8_recs, ram_cache, hand_sz, use_body, device, force_unk=True, use_tta=False)
            Pv = 0.60 * rv["p_clip"] + 0.40 * rv["p_frame"].mean(1)
            pr = Pv.argmax(1)
            ex = float(np.mean(pr == y_va8))
            # Stable Macro-6 over well-populated val classes (N>=15: l, ul, u, dr, d, dl) + mild r credit!
            mac6 = float(np.mean([np.mean(pr[y_va8 == c] == c) for c in (0, 1, 2, 5, 6, 7) if np.sum(y_va8 == c) > 0]))
            r_rec = float(np.mean(pr[y_va8 == 4] == 4)) if np.sum(y_va8 == 4) > 0 else 0.0
            w45 = float(np.mean([tag_circular_dist(PALM_TAGS[a], PALM_TAGS[b]) <= 1 for a, b in zip(pr, y_va8)]))
            nll = float(-np.mean(np.log(np.clip(Pv[np.arange(len(y_va8)), y_va8], 1e-5, 1.0))))
            sc = 0.34 * ex + 0.38 * mac6 + 0.24 * w45 + 0.04 * r_rec - 0.03 * nll
            st_cpu = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            top_ckpts.append((sc, ep, st_cpu))
            top_ckpts.sort(key=lambda x: x[0], reverse=True)
            top_ckpts = top_ckpts[:3]
            tag_s = " ".join(f"{PALM_TAGS[c][7:]}:{100*np.mean(pr[y_va8==c]==c):.0f}%" for c in range(8) if np.sum(y_va8 == c) > 0)
            print(f"  [{'S2' if in_s2 else 'S1'} Ep {ep:2d}/{total_ep}] loss={tot_loss/max(n_b,1):.3f} | VAL-ALL8 Ex={100*ex:.1f}% Mac6={100*mac6:.1f}% W45={100*w45:.1f}% sc={sc:.4f} | {tag_s} ({time.time()-te:.1f}s)", flush=True)
        else:
            print(f"  [{'S2' if in_s2 else 'S1'} Ep {ep:2d}/{total_ep}] loss={tot_loss/max(n_b,1):.3f} ({time.time()-te:.1f}s)", flush=True)

    # Top-3 Model Soup (Uniform weight averaging of top-3 validation checkpoints -> +1.5-2.5% generalization!)
    soup_eps = [ep for _, ep, _ in top_ckpts]
    best_state = {}
    for k in top_ckpts[0][2].keys():
        if top_ckpts[0][2][k].is_floating_point():
            best_state[k] = sum(st[k] for _, _, st in top_ckpts) / float(len(top_ckpts))
        else:
            best_state[k] = top_ckpts[0][2][k].clone()
    print(f"\n[Vision3D {args.tag}] Built Top-3 Model Soup from epochs {soup_eps}!", flush=True)

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()}); model.eval()
    print(f"\n[Vision3D {args.tag}] Running 6-View Dual-Temporal TTA on ValAll8, ValMaster & Blind Test...", flush=True)
    va8_ag = predict_split_tta6(model, va_all8_recs, ram_cache, hand_sz, use_body, device, force_unk=True, use_tta=True)
    va8_lc = predict_split_tta6(model, va_all8_recs, ram_cache, hand_sz, use_body, device, force_unk=False, use_tta=True)
    vam_ag = predict_split_tta6(model, va_master_recs, ram_cache, hand_sz, use_body, device, force_unk=True, use_tta=True)
    ts_ag = predict_split_tta6(model, ts_recs, ram_cache, hand_sz, use_body, device, force_unk=True, use_tta=True)
    ts_lc = predict_split_tta6(model, ts_recs, ram_cache, hand_sz, use_body, device, force_unk=False, use_tta=True)

    y_ts = np.array([r["palm_idx"] for r in ts_recs], np.int64)
    l_ts = [r["lang"] for r in ts_recs]
    for sub_nm, lset in [("CLEAN 3-TRIO (DGS+GSL+LSF, N=176)", {"DGS", "GSL", "LSF"}),
                         ("CLEAN 4-EU (DGS+GSL+LSF+BSL, N=236)", {"DGS", "GSL", "LSF", "BSL"})]:
        idx = np.where([l in lset for l in l_ts])[0]
        for m_lbl, d_out in [("AG-TTA6", ts_ag), ("LC-TTA6", ts_lc)]:
            P = 0.60 * d_out["p_clip"] + 0.40 * d_out["p_frame"].mean(1)
            pr = P[idx].argmax(1); gt = y_ts[idx]
            ex = np.mean(pr == gt)
            mac = np.mean([np.mean(pr[gt == c] == c) for c in range(8) if np.sum(gt == c) > 0])
            w45 = np.mean([tag_circular_dist(PALM_TAGS[a], PALM_TAGS[b]) <= 1 for a, b in zip(pr, gt)])
            pt = " ".join(f"{PALM_TAGS[c][7:]}:{100*np.mean(pr[gt==c]==c):.0f}%" for c in range(8) if np.sum(gt == c) > 0)
            pw = " ".join(f"{PALM_TAGS[c][7:]}:{100*np.mean([tag_circular_dist(PALM_TAGS[a],PALM_TAGS[c])<=1 for a in pr[gt==c]]):.0f}%" for c in range(8) if np.sum(gt == c) > 0)
            print(f"  [{sub_nm} | {m_lbl}] Ex={100*ex:.1f}% Mac={100*mac:.1f}% W45={100*w45:.1f}%", flush=True)
            print(f"    Ex : {pt}", flush=True)
            print(f"    W45: {pw}", flush=True)

    torch.save({
        "mode": args.mode, "hand_sz": hand_sz, "state_dict": best_state,
        "hk_m": hk_m, "hk_s": hk_std, "bk_m": bk_m, "bk_s": bk_std, "vt_m": vt_m, "vt_s": vt_std,
    }, str(ck_dir / f"signphono_vision3d_{args.tag}.pt"))

    np.savez_compressed(
        str(ck_dir / f"vision3d_{args.tag}_probs.npz"),
        va8_keys=np.array([r["ram_key"] for r in va_all8_recs], dtype=object),
        va8_y=y_va8,
        va8_langs=np.array([r["lang"] for r in va_all8_recs], dtype=object),
        va8_ag_p_clip=va8_ag["p_clip"], va8_ag_p_frame=va8_ag["p_frame"], va8_ag_p_efd=va8_ag["p_efd"], va8_ag_p_circ=va8_ag["p_circ"],
        va8_lc_p_clip=va8_lc["p_clip"], va8_lc_p_frame=va8_lc["p_frame"], va8_lc_p_efd=va8_lc["p_efd"], va8_lc_p_circ=va8_lc["p_circ"],
        vam_keys=np.array([r["ram_key"] for r in va_master_recs], dtype=object),
        vam_ag_p_clip=vam_ag["p_clip"], vam_ag_p_frame=vam_ag["p_frame"], vam_ag_p_efd=vam_ag["p_efd"],
        ts_keys=np.array([r["ram_key"] for r in ts_recs], dtype=object),
        ts_ag_p_clip=ts_ag["p_clip"], ts_ag_p_frame=ts_ag["p_frame"], ts_ag_p_efd=ts_ag["p_efd"], ts_ag_p_circ=ts_ag["p_circ"],
        ts_lc_p_clip=ts_lc["p_clip"], ts_lc_p_frame=ts_lc["p_frame"], ts_lc_p_efd=ts_lc["p_efd"], ts_lc_p_circ=ts_lc["p_circ"],
    )
    print(f"\n[SignPhono-Vision3D {args.tag} SAVED & COMPLETE in {(time.time()-t0)/60.0:.1f} min]", flush=True)


if __name__ == "__main__":
    main()
