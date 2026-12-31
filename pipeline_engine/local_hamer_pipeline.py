# --- Windows DLL Conflict Fix: MediaPipe must be imported before PyTorch & OpenCV ---
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
# ------------------------------------------------------------------------------------
#!/usr/bin/env python3
"""
Upgraded Local HaMeR 3D Hybrid Sign Language Recognition Pipeline (V6 Complete)
Features:
  1. Extended Multi-Slot Phonetic Grammar:
     - Handshape Modifiers (hamthumboutmod, hamthumbacrossmod, hamfingerbendmod, hamfingerstraightmod)
     - Spatial Relators (hamlrat, hamclose, hamtouch)
     - Dynamic Trajectory Curvature (hamarcu, hamarcd, hamarcl, hamarcr)
     - Mid-Flight Posture Replacements (hamreplace)
     - Dual-Hand Parallel Blocks (hamparbegin, hamplus, hamparend) & Mirror Symmetry (hamsymmlr)
  2. Metric 3D Geometry: True 3D Cross-Product Palm Normal & 16-Direction Longitudinal Axis
  3. Kinetic Energy Stroke Apex Isolation (Hold-Phase Deceleration Windowing)
  4. Strict CWASA / JASigning SiGML XML Syntax Validation (Verified via ElementTree)
"""

import os
import sys
import cv2
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xml.etree.ElementTree as ET
from scipy.spatial.distance import pdist

# Ensure hamer and integration directories are on sys.path
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PACKAGE_ROOT = os.path.dirname(SCRIPT_DIR) if os.path.basename(SCRIPT_DIR) == "pipeline_engine" else SCRIPT_DIR
ROOT_DIR = PACKAGE_ROOT

if os.path.exists(os.path.join(PACKAGE_ROOT, "heuristics")):
    INTEGRATION_DIR = os.path.join(PACKAGE_ROOT, "heuristics")
elif os.path.exists(os.path.join(PACKAGE_ROOT, "Integration-20260706T062240Z-3-001", "Integration")):
    INTEGRATION_DIR = os.path.join(PACKAGE_ROOT, "Integration-20260706T062240Z-3-001", "Integration")
else:
    INTEGRATION_DIR = SCRIPT_DIR

if os.path.exists(os.path.join(PACKAGE_ROOT, "hamer_3d_engine")):
    HAMER_DIR = os.path.join(PACKAGE_ROOT, "hamer_3d_engine")
elif os.path.exists(os.path.join(PACKAGE_ROOT, "hamer")):
    HAMER_DIR = os.path.join(PACKAGE_ROOT, "hamer")
else:
    HAMER_DIR = SCRIPT_DIR

if os.path.exists(os.path.join(PACKAGE_ROOT, "weights")):
    WEIGHTS_DIR = os.path.join(PACKAGE_ROOT, "weights")
else:
    WEIGHTS_DIR = INTEGRATION_DIR

for p in [HAMER_DIR, INTEGRATION_DIR, SCRIPT_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

# Fix NumPy / Python 3.12 compatibility
import inspect
if not hasattr(inspect, 'getargspec'):
    inspect.getargspec = inspect.getfullargspec

for _attr, _type in [
    ('bool', bool), ('int', int), ('float', float), ('complex', complex),
    ('object', object), ('unicode', str), ('str', str)
]:
    if not hasattr(np, _attr):
        setattr(np, _attr, _type)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==============================================================================
# Model A Architecture: 3D Skeletal Hand-ResNet (V5: 207-D, V6: 113-D)
# ==============================================================================
class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.2):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.bn1 = nn.BatchNorm1d(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.bn2 = nn.BatchNorm1d(dim)
        self.drop = nn.Dropout(dropout)
        
    def forward(self, x):
        res = x
        x = torch.nn.functional.gelu(self.bn1(self.fc1(x)))
        x = self.drop(x)
        x = self.bn2(self.fc2(x))
        return torch.nn.functional.gelu(x + res)

class SkeletalHandResNet(nn.Module):
    def __init__(self, in_features=207, hidden_dim=256, num_classes=12):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU()
        )
        self.block1 = ResidualBlock(hidden_dim, dropout=0.2)
        self.block2 = ResidualBlock(hidden_dim, dropout=0.2)
        self.block3 = ResidualBlock(hidden_dim, dropout=0.2)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )
        
    def forward(self, x):
        x = self.input_proj(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        return self.head(x)

# V6 Handshape Model (113-D with LayerNorm & Mish)
class ResidualBlock_V6(nn.Module):
    def __init__(self, dim, dropout=0.2):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        res = x
        x = torch.nn.functional.mish(self.ln1(self.fc1(x)))
        x = self.drop(x)
        x = self.ln2(self.fc2(x))
        return torch.nn.functional.mish(x + res)

class SkeletalHandResNet_V6(nn.Module):
    def __init__(self, in_features=113, hidden_dim=256, num_classes=12):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_features, hidden_dim), nn.LayerNorm(hidden_dim), nn.Mish())
        self.b1 = ResidualBlock_V6(hidden_dim, 0.2)
        self.b2 = ResidualBlock_V6(hidden_dim, 0.2)
        self.head = nn.Sequential(nn.Linear(hidden_dim, 128), nn.Mish(), nn.Dropout(0.25), nn.Linear(128, num_classes))
    def forward(self, x):
        return self.head(self.b2(self.b1(self.proj(x))))

class ResidualBlock_V7(nn.Module):
    def __init__(self, dim, dropout=0.2):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        res = x
        x = torch.nn.functional.mish(self.ln1(self.fc1(x)))
        x = self.drop(x)
        x = self.ln2(self.fc2(x))
        return torch.nn.functional.mish(x + res)

class SkeletalHandResNet_V7(nn.Module):
    def __init__(self, in_features=128, hidden_dim=256, num_classes=12):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_features, hidden_dim), nn.LayerNorm(hidden_dim), nn.Mish())
        self.b1 = ResidualBlock_V7(hidden_dim, 0.20)
        self.b2 = ResidualBlock_V7(hidden_dim, 0.20)
        self.b3 = ResidualBlock_V7(hidden_dim, 0.20)
        self.head = nn.Sequential(nn.Linear(hidden_dim, 128), nn.LayerNorm(128), nn.Mish(), nn.Dropout(0.25), nn.Linear(128, num_classes))
    def forward(self, x):
        return self.head(self.b3(self.b2(self.b1(self.proj(x)))))


# ==============================================================================
# Model B Architecture: Attention-BiGRU (V5: 32x3, V6: 32x18)
# ==============================================================================
class AttentionBiGRU_V5(nn.Module):
    def __init__(self, in_channels=3, hidden_dim=128, num_classes=19, num_heads=4):
        super().__init__()
        self.input_fc = nn.Linear(in_channels, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=2, batch_first=True, bidirectional=True, dropout=0.2)
        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim * 2, num_heads=num_heads, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        if x.dim() == 3 and x.shape[1] == 3:
            x = x.transpose(1, 2)
        h = torch.nn.functional.gelu(self.input_fc(x))
        gru_out, _ = self.gru(h)
        attn_out, _ = self.attn(gru_out, gru_out, gru_out)
        pooled = torch.mean(attn_out, dim=1)
        return self.classifier(pooled)

class AttentionBiGRU_V6(nn.Module):
    def __init__(self, in_channels=18, hidden_dim=128, num_classes=19, num_heads=4):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(in_channels, 64, kernel_size=3, padding=1), nn.BatchNorm1d(64), nn.Mish())
        self.gru = nn.GRU(64, hidden_dim, num_layers=2, batch_first=True, bidirectional=True, dropout=0.25)
        self.attn = nn.MultiheadAttention(embed_dim=hidden_dim * 2, num_heads=num_heads, batch_first=True)
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, 128), nn.LayerNorm(128), nn.Mish(), nn.Dropout(0.3), nn.Linear(128, num_classes)
        )
    def forward(self, x):
        if x.dim() == 3 and x.shape[1] != 18 and x.shape[2] == 18:
            x = x.transpose(1, 2)
        h = self.conv(x).transpose(1, 2)
        gru_out, _ = self.gru(h)
        attn_out, _ = self.attn(gru_out, gru_out, gru_out)
        pooled = torch.mean(attn_out, dim=1)
        return self.classifier(pooled)

class RegLocationMLP(nn.Module):
    """Lightweight 34-D/38-D/46-D/54-D body-normalized residual MLP for anatomical location."""
    def __init__(self, in_features=34, num_classes=13, hidden_dim=48):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_features, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(0.35))
        self.res = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(0.30))
        self.head = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        h = self.proj(x)
        h = h + 0.5 * self.res(h)
        return self.head(h)


SEQ_LOC_LEN = 24
SEQ_LOC_DIM = 45


class TemporalLocationNet(nn.Module):
    """Tier 3 Dilated 1D-TCN + Multi-Pool (Attention + Max + Mean) sequence classifier for location."""
    def __init__(self, in_features=SEQ_LOC_DIM, num_classes=20, hidden_dim=96):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.20),
        )
        self.c1 = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1, dilation=1),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.c2 = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=2, dilation=2),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.c3 = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=4, dilation=4),
            nn.BatchNorm1d(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.15),
        )
        self.attn_fc = nn.Sequential(
            nn.Linear(hidden_dim, max(16, hidden_dim // 2)),
            nn.Tanh(),
            nn.Linear(max(16, hidden_dim // 2), 1),
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.25),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x):
        h = self.proj(x).transpose(1, 2)
        h = h + 0.5 * self.c1(h)
        h = h + 0.5 * self.c2(h)
        h = h + 0.5 * self.c3(h)
        ht = h.transpose(1, 2)
        attn_w = torch.softmax(self.attn_fc(ht), dim=1)
        attn_pool = torch.sum(ht * attn_w, dim=1)
        max_pool = torch.max(ht, dim=1).values
        mean_pool = torch.mean(ht, dim=1)
        return self.head(torch.cat([attn_pool, max_pool, mean_pool], dim=-1))


def extract_body_frame_features(pose_detector, rgb_frame, dom_lms, nondom_lms, is_dom_right=True, pose_cache=None):
    """Shared signer-invariant body-normalized & bimanual feature extractor (Pose + HandLandmarker)."""
    if pose_detector is None or dom_lms is None:
        return None

    h, w = rgb_frame.shape[:2]
    small = cv2.resize(rgb_frame, (320, max(1, int(h * 320 / w)))) if w > 320 else rgb_frame
    pres = pose_detector.process(small)
    if pres and pres.pose_landmarks:
        if pose_cache is not None:
            pose_cache[0] = pres
    elif pose_cache is not None and pose_cache[0] is not None:
        pres = pose_cache[0]
    else:
        return None

    plm = pres.pose_landmarks.landmark
    wlm = pres.pose_world_landmarks.landmark if pres.pose_world_landmarks else None
    return compute_body_frame_features_from_landmarks(plm, wlm, dom_lms, nondom_lms, is_dom_right=is_dom_right)


def compute_body_frame_features_from_landmarks(plm, wlm, dom_lms, nondom_lms, is_dom_right=True):
    """Computes normalized spatial, angular, and bimanual features from Pose + Hand landmarks."""
    if plm is None or dom_lms is None:
        return None

    nose = np.array([plm[0].x, plm[0].y], dtype=np.float32)
    eye_mid = np.array([(plm[2].x + plm[5].x) / 2.0, (plm[2].y + plm[5].y) / 2.0], dtype=np.float32)
    mouth_l = np.array([plm[9].x, plm[9].y], dtype=np.float32)
    mouth_r = np.array([plm[10].x, plm[10].y], dtype=np.float32)
    mouth_mid = (mouth_l + mouth_r) / 2.0
    ear_l = np.array([plm[7].x, plm[7].y], dtype=np.float32)
    ear_r = np.array([plm[8].x, plm[8].y], dtype=np.float32)
    sh_l = np.array([plm[11].x, plm[11].y], dtype=np.float32)
    sh_r = np.array([plm[12].x, plm[12].y], dtype=np.float32)
    sh_mid = (sh_l + sh_r) / 2.0
    sh_w = max(0.05, float(np.linalg.norm(sh_l - sh_r)))
    hip_y = (plm[23].y + plm[24].y) / 2.0
    torso_h = max(0.10, hip_y - sh_mid[1]) if (plm[23].visibility > 0.3 and plm[24].visibility > 0.3) else 1.65 * sh_w

    face_scale = max(0.015, float(np.linalg.norm(mouth_mid - eye_mid)))
    chin = mouth_mid + np.array([0.0, 0.75 * face_scale], dtype=np.float32)
    underchin = mouth_mid + np.array([0.0, 1.25 * face_scale], dtype=np.float32)
    neck = 0.5 * (chin + sh_mid)
    neck_l = 0.5 * (ear_l + sh_l)
    neck_r = 0.5 * (ear_r + sh_r)
    forehead = eye_mid - np.array([0.0, 0.90 * face_scale], dtype=np.float32)
    headtop = eye_mid - np.array([0.0, 1.75 * face_scale], dtype=np.float32)
    cheek_l = (mouth_l + ear_l) / 2.0
    cheek_r = (mouth_r + ear_r) / 2.0
    sh_top_l = sh_l - np.array([0.0, 0.12 * sh_w], dtype=np.float32)
    sh_top_r = sh_r - np.array([0.0, 0.12 * sh_w], dtype=np.float32)
    chest = sh_mid + np.array([0.0, 0.25 * torso_h], dtype=np.float32)
    stomach = sh_mid + np.array([0.0, 0.65 * torso_h], dtype=np.float32)

    wrist = np.array([dom_lms[0].x, dom_lms[0].y], dtype=np.float32)
    mcp = np.array([dom_lms[9].x, dom_lms[9].y], dtype=np.float32)
    tips = [np.array([dom_lms[k].x, dom_lms[k].y], dtype=np.float32) for k in [4, 8, 12, 16, 20]]
    ftip_idx = int(np.argmax([np.linalg.norm(t - wrist) for t in tips]))
    act = 0.6 * tips[ftip_idx] + 0.4 * mcp
    palm_size = max(0.015, float(np.linalg.norm(mcp - wrist)))

    # Include all five fingertips (thumb, index, middle, ring, pinky) + wrist + mcp in probes
    pts_probe = [wrist, mcp, *tips]
    def min_d(anchor, scale):
        return min(float(np.linalg.norm(p - anchor)) for p in pts_probe) / scale

    def min_tip_d(anchor, scale):
        return min(float(np.linalg.norm(t - anchor)) for t in tips) / scale

    d_headtop = min_d(headtop, face_scale)
    d_forehead = min_d(forehead, face_scale)
    d_eyes = min_d(eye_mid, face_scale)
    d_nose = min_d(nose, face_scale)
    d_lips = min_d(mouth_mid, face_scale)
    d_chin = min_d(chin, face_scale)
    d_underchin = min_d(underchin, face_scale)
    d_neck = min_d(neck, face_scale)
    d_cheek = min(min_d(cheek_l, face_scale), min_d(cheek_r, face_scale))
    d_ear = min(min_d(ear_l, face_scale), min_d(ear_r, face_scale))
    d_shtop = min(min_d(sh_top_l, sh_w), min_d(sh_top_r, sh_w))
    d_sh = min(min_d(sh_l, sh_w), min_d(sh_r, sh_w))
    d_chest = min_d(chest, sh_w)
    d_stomach = min_d(stomach, sh_w)

    # Fingertip-only clearances prevent wrist/MCP from pulling hamlips/hamchin onto neck/underchin
    tip_d_underchin = min_tip_d(underchin, face_scale)
    tip_d_neck = min(min_tip_d(neck, face_scale), min_tip_d(neck_l, face_scale), min_tip_d(neck_r, face_scale))
    tip_d_lips = min_tip_d(mouth_mid, face_scale)
    tip_d_chin = min_tip_d(chin, face_scale)
    tip_d_shtop = min(min_tip_d(sh_top_l, sh_w), min_tip_d(sh_top_r, sh_w))
    tip_d_chest = min_tip_d(chest, sh_w)

    x_norm = float((act[0] - sh_mid[0]) / sh_w)
    y_torso = float((act[1] - sh_mid[1]) / torso_h)
    y_head = float((sh_mid[1] - act[1]) / max(0.02, sh_mid[1] - nose[1]))
    wx_norm = float((wrist[0] - sh_mid[0]) / sh_w)
    wy_torso = float((wrist[1] - sh_mid[1]) / torso_h)
    wy_head = float((sh_mid[1] - wrist[1]) / max(0.02, sh_mid[1] - nose[1]))

    pw_l = np.array([plm[15].x, plm[15].y], dtype=np.float32)
    pw_r = np.array([plm[16].x, plm[16].y], dtype=np.float32)
    pose_lr_wrist_dist = (
        float(np.linalg.norm(pw_l - pw_r)) / sh_w
        if (plm[15].visibility > 0.25 and plm[16].visibility > 0.25)
        else 2.0
    )

    # 2D forearm foreshortening & hand-to-face scale depth proxies
    if np.linalg.norm(pw_l - wrist) < np.linalg.norm(pw_r - wrist):
        idx_s, idx_e, idx_w = (11, 13, 15)
    else:
        idx_s, idx_e, idx_w = (12, 14, 16)
    ps_2 = np.array([plm[idx_s].x, plm[idx_s].y], dtype=np.float32)
    pe_2 = np.array([plm[idx_e].x, plm[idx_e].y], dtype=np.float32)
    pw_2 = np.array([plm[idx_w].x, plm[idx_w].y], dtype=np.float32)
    upper_arm_2d = max(0.03, float(np.linalg.norm(pe_2 - ps_2)))
    forearm_ratio = float(np.linalg.norm(pw_2 - pe_2) / upper_arm_2d)
    hand_face_scale = float(palm_size / face_scale)

    elb_ang = 120.0
    world_wrist_z_rel = 0.0
    world_lr_z_diff = 0.0
    if wlm:
        ws = np.array([wlm[idx_s].x, wlm[idx_s].y, wlm[idx_s].z])
        we = np.array([wlm[idx_e].x, wlm[idx_e].y, wlm[idx_e].z])
        ww = np.array([wlm[idx_w].x, wlm[idx_w].y, wlm[idx_w].z])
        v1, v2 = ws - we, ww - we
        elb_ang = float(np.degrees(np.arccos(np.clip(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6), -1.0, 1.0))))
        wsh_l = np.array([wlm[11].x, wlm[11].y, wlm[11].z], dtype=np.float32)
        wsh_r = np.array([wlm[12].x, wlm[12].y, wlm[12].z], dtype=np.float32)
        wsh_w = max(0.08, float(np.linalg.norm(wsh_l - wsh_r)))
        wsh_mid_z = 0.5 * (float(wlm[11].z) + float(wlm[12].z))
        world_wrist_z_rel = float((float(wlm[idx_w].z) - wsh_mid_z) / wsh_w)
        world_lr_z_diff = float(abs(float(wlm[15].z) - float(wlm[16].z)) / wsh_w)

    k3 = np.array([[p.x, p.y, p.z] for p in dom_lms], dtype=np.float32)
    ftip_3 = k3[[4, 8, 12, 16, 20]][ftip_idx]
    v_ext = ftip_3 - k3[0]
    v_ext = v_ext / (np.linalg.norm(v_ext) + 1e-6)
    u_tr = k3[5] - k3[17]
    v_lo = k3[9] - k3[0]
    n_palm = np.cross(u_tr, v_lo) if is_dom_right else np.cross(v_lo, u_tr)
    n_palm = n_palm / (np.linalg.norm(n_palm) + 1e-6)
    hand_sh_ratio = float(palm_size / sh_w)

    has_nd = 1.0 if nondom_lms is not None else 0.0
    nd_palm_d, nd_wrist_d, nd_thumb_d, nd_side_sc, lr_dist = 5.0, 5.0, 5.0, 0.0, 2.0
    if nondom_lms is not None:
        nd_pts = np.array([[nondom_lms[k].x, nondom_lms[k].y] for k in range(21)], dtype=np.float32)
        nd_palm = np.mean(nd_pts[[0, 5, 9, 13, 17]], axis=0)
        nd_wrist = nd_pts[0]
        nd_tball = 0.6 * nd_pts[2] + 0.4 * nd_pts[0]
        nd_scale = max(0.015, float(np.linalg.norm(nd_pts[9] - nd_wrist)))
        nd_palm_d = min(float(np.linalg.norm(t - nd_palm)) for t in tips) / nd_scale
        nd_wrist_d = min(float(np.linalg.norm(t - nd_wrist)) for t in tips) / nd_scale
        nd_thumb_d = min(float(np.linalg.norm(t - nd_tball)) for t in tips) / nd_scale
        closest_tip = min(tips, key=lambda t: np.linalg.norm(t - nd_palm))
        p_axis = (nd_pts[9] - nd_wrist) / nd_scale
        perp = np.array([-p_axis[1], p_axis[0]], dtype=np.float32)
        nd_side_sc = float(np.dot(closest_tip - nd_palm, perp)) / nd_scale
        if not is_dom_right:
            nd_side_sc *= -1.0
        lr_dist = float(np.linalg.norm(wrist - nd_wrist)) / sh_w
        if pose_lr_wrist_dist >= 1.99:
            pose_lr_wrist_dist = lr_dist

    return {
        "x_norm": x_norm, "abs_x": abs(x_norm), "y_torso": y_torso, "y_head": y_head,
        "wx_norm": wx_norm, "wy_torso": wy_torso, "wy_head": wy_head,
        "elb_ang_norm": elb_ang / 180.0, "hand_sh_ratio": hand_sh_ratio,
        "hand_face_scale": hand_face_scale, "forearm_ratio": forearm_ratio,
        "v_ext_x": float(v_ext[0]), "v_ext_y": float(v_ext[1]),
        "n_palm_y": float(n_palm[1]), "n_palm_z": float(n_palm[2]),
        "has_nd": has_nd, "nd_palm_d": nd_palm_d, "nd_wrist_d": nd_wrist_d,
        "nd_thumb_d": nd_thumb_d, "nd_side_sc": nd_side_sc, "lr_dist": lr_dist,
        "pose_lr_wrist_dist": pose_lr_wrist_dist,
        "world_wrist_z_rel": world_wrist_z_rel,
        "world_lr_z_diff": world_lr_z_diff,
        "d_neck": d_neck, "d_underchin": d_underchin, "d_chest": d_chest,
        "tip_d_underchin": tip_d_underchin, "tip_d_neck": tip_d_neck,
        "tip_d_lips": tip_d_lips, "tip_d_chin": tip_d_chin,
        "tip_d_shtop": tip_d_shtop, "tip_d_chest": tip_d_chest,
        "dists_12": [d_headtop, d_forehead, d_eyes, d_nose, d_lips, d_chin, d_cheek, d_ear, d_shtop, d_sh, d_chest, d_stomach],
        "elev": float(1.0 - dom_lms[0].y),
    }


def select_video_dominant_side(frame_hands_seq) -> bool:
    """Chooses one consistent video-level dominant side (True=Right, False=Left) from all detected frames."""
    r_ys = [h["wrist_2d"][1] for hands in frame_hands_seq for h in hands if h["is_right"]]
    l_ys = [h["wrist_2d"][1] for hands in frame_hands_seq for h in hands if not h["is_right"]]
    if not r_ys:
        return False
    if not l_ys:
        return True
    # Compare active peak height only when the minority side has solid frame coverage
    if len(l_ys) >= 3 and len(r_ys) < max(2, len(l_ys) // 3):
        return False
    if len(r_ys) >= 3 and len(l_ys) < max(4, len(r_ys) // 2):
        return True
    r_high_elev = 1.0 - float(np.percentile(r_ys, 15))
    l_high_elev = 1.0 - float(np.percentile(l_ys, 15))
    if l_high_elev > r_high_elev + 0.12 and r_high_elev < 0.38:
        return False
    return True


def pick_dom_and_nondom_hand(hands_data, dom_is_right: bool):
    """Selects dominant and non-dominant hand, preserving second hand under same-handedness collisions."""
    if not hands_data:
        return None, None
    preferred = [h for h in hands_data if h["is_right"] == dom_is_right]
    other = [h for h in hands_data if h["is_right"] != dom_is_right]

    dom_h = max(preferred if preferred else hands_data, key=lambda d: d["area"])
    nondom_h = None
    if other:
        cand = [
            h for h in other
            if h is not dom_h and np.linalg.norm(np.array(h["wrist_2d"]) - np.array(dom_h["wrist_2d"])) > 0.03
        ]
        if cand:
            nondom_h = max(cand, key=lambda d: d["area"])
    elif len(hands_data) >= 2:
        # MediaPipe assigned the same handedness label to both detected hands; keep the distinct partner hand
        others = [
            h for h in hands_data
            if h is not dom_h and np.linalg.norm(np.array(h["wrist_2d"]) - np.array(dom_h["wrist_2d"])) > 0.03
        ]
        if others:
            nondom_h = max(
                others,
                key=lambda h: float(np.linalg.norm(np.array(h["wrist_2d"]) - np.array(dom_h["wrist_2d"]))),
            )
    return dom_h, nondom_h


def compute_kinetic_apex(wrist_2d_seq, min_elev_delta=0.12):
    """Selects hold-phase apex frame from 2D wrist elevation minus normalized 2D speed, gating out lap rest."""
    T = len(wrist_2d_seq)
    if T == 0:
        return 0, np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    pts_2d = np.array(wrist_2d_seq, dtype=np.float32)
    velocities = np.zeros(T, dtype=np.float32)
    if T > 1:
        velocities[1:] = np.linalg.norm(pts_2d[1:] - pts_2d[:-1], axis=1)
    norm_vel = velocities / (np.max(velocities) + 1e-6)
    elevations = 1.0 - pts_2d[:, 1]

    start_idx = max(0, int(T * 0.10))
    end_idx = min(T, max(start_idx + 1, int(T * 0.90)))
    apex_scores = elevations[start_idx:end_idx] - 1.2 * norm_vel[start_idx:end_idx]
    elev_mask = elevations[start_idx:end_idx] > (float(np.min(elevations)) + min_elev_delta)
    if np.any(elev_mask):
        apex_idx = start_idx + int(np.argmax(np.where(elev_mask, apex_scores, -1e9)))
    else:
        apex_idx = start_idx + int(np.argmax(apex_scores))
    return apex_idx, elevations, norm_vel


def segment_active_body_frames(body_feats_list, apex_idx):
    """Segments non-resting active stroke frames and resolves apex anchor + narrow stroke window."""
    valid_pairs = [(i, bf) for i, bf in enumerate(body_feats_list) if bf is not None]
    if len(valid_pairs) < 2:
        return None
    valid = [bf for _, bf in valid_pairs]

    bf_apex = body_feats_list[apex_idx] if 0 <= apex_idx < len(body_feats_list) else None
    ap_orig_idx = apex_idx
    if bf_apex is None:
        ap_orig_idx, bf_apex = min(valid_pairs, key=lambda pair: abs(pair[1]["y_torso"]))

    rest_elev = float(np.percentile([b["elev"] for b in valid], 15))
    peak_elev = float(np.max([b["elev"] for b in valid]))
    if rest_elev < 0.25 and (peak_elev - rest_elev) > 0.14:
        active_pairs = [
            (i, b) for i, b in valid_pairs
            if b["y_torso"] < 0.55 and b["elev"] > (rest_elev + 0.08)
        ]
    else:
        active_pairs = [(i, b) for i, b in valid_pairs if b["y_torso"] < 0.60]
    if len(active_pairs) < 2:
        active_pairs = [(i, b) for i, b in valid_pairs if b["y_torso"] < 0.75]
    if len(active_pairs) < 2:
        active_pairs = valid_pairs
    active = [b for _, b in active_pairs]

    ap_pos = min(range(len(active_pairs)), key=lambda k: abs(active_pairs[k][0] - ap_orig_idx))
    stroke_win = active[max(0, ap_pos - 4) : ap_pos + 5]
    if not stroke_win:
        stroke_win = [bf_apex]
    return valid_pairs, valid, active, bf_apex, stroke_win


def extract_seq_frame_vector(b):
    """Extracts 43 per-frame channels from a body-feature dict (2 temporal diff channels appended later)."""
    return [
        float(b["x_norm"]), float(b["abs_x"]), float(b["y_torso"]), float(b["y_head"]),
        float(b["wx_norm"]), float(b["wy_torso"]), float(b["wy_head"]),
        float(b["elb_ang_norm"]), float(b["hand_sh_ratio"]),
        float(b["v_ext_x"]), float(b["v_ext_y"]), float(b["n_palm_y"]), float(b["n_palm_z"]),
        *[float(v) for v in b["dists_12"]],
        float(b.get("d_neck", 2.0)), float(b.get("d_underchin", 2.0)),
        float(b.get("tip_d_underchin", b.get("d_underchin", 2.0))),
        float(b.get("tip_d_neck", b.get("d_neck", 2.0))),
        float(b.get("tip_d_lips", b["dists_12"][4])),
        float(b.get("tip_d_chest", b.get("d_chest", 1.0))),
        float(b["has_nd"]), float(b["nd_palm_d"]), float(b["nd_wrist_d"]),
        float(b["nd_thumb_d"]), float(b["nd_side_sc"]), float(b["lr_dist"]),
        float(b.get("pose_lr_wrist_dist", b["lr_dist"])),
        float(b.get("world_wrist_z_rel", 0.0)),
        float(b.get("world_lr_z_diff", 0.0)),
        float(b.get("hand_face_scale", 0.8)),
        float(b.get("forearm_ratio", 0.8)),
        float(b["elev"]),
    ]


def build_location_sequence_tensor(body_feats_list, apex_idx, seq_len=SEQ_LOC_LEN):
    """Builds a (seq_len, 45) float32 temporal sequence over segmented active stroke frames."""
    seg = segment_active_body_frames(body_feats_list, apex_idx)
    if seg is None:
        return None
    _, _, active, _, _ = seg
    raw_seq = np.array([extract_seq_frame_vector(b) for b in active], dtype=np.float32)  # (T_act, 43)
    t_orig = np.linspace(0.0, 1.0, raw_seq.shape[0])
    t_tgt = np.linspace(0.0, 1.0, seq_len)
    interp = np.zeros((seq_len, raw_seq.shape[1]), dtype=np.float32)
    for col in range(raw_seq.shape[1]):
        interp[:, col] = np.interp(t_tgt, t_orig, raw_seq[:, col])
    dx = np.gradient(interp[:, 0]).astype(np.float32)
    dy = np.gradient(interp[:, 2]).astype(np.float32)
    seq = np.concatenate([interp, dx[:, None], dy[:, None]], axis=1)
    return np.nan_to_num(seq, nan=0.0, posinf=10.0, neginf=-10.0).astype(np.float32)


def build_location_feature_vector(body_feats_list, apex_idx, target_dim=34):
    """Builds the 34-D, 38-D, 46-D, or 54-D (Tier 2.5/3 active-contact + fingertip-probe) vector."""
    seg = segment_active_body_frames(body_feats_list, apex_idx)
    if seg is None:
        return None
    _, valid, active_seg, bf_apex, stroke_win_seg = seg

    dim = int(target_dim)
    if dim >= 46:
        active = active_seg
        stroke_win = stroke_win_seg
    else:
        active = [b for b in valid if b["y_torso"] < 0.75]
        if len(active) < 2:
            active = valid
        stroke_win = active

    # Tier 2.5 (54-D): pool min_* over ALL non-rest active frames so early/late contacts are never clipped,
    # while preserving legacy exact behavior for 34-D / 38-D / 46-D checkpoints.
    pool_frames = active if dim >= 54 else stroke_win

    onset_slice = active[:max(1, len(active) // 3)]
    late_slice = active[-max(1, len(active) // 3):]
    on_abs_x = float(np.median([b["abs_x"] for b in onset_slice]))
    on_yt = float(np.median([b["y_torso"] for b in onset_slice]))
    on_yh = float(np.median([b["y_head"] for b in onset_slice]))

    min_dists_12 = np.min([b["dists_12"] for b in pool_frames], axis=0)
    min_nd_palm = min(b["nd_palm_d"] for b in pool_frames)
    min_nd_wri = min(b["nd_wrist_d"] for b in pool_frames)
    min_nd_thumb = min(b["nd_thumb_d"] for b in pool_frames)
    mean_has_nd = float(np.mean([b["has_nd"] for b in pool_frames]))
    path_span = float(np.std([b["x_norm"] for b in active]) + np.std([b["y_torso"] for b in active]))

    vec = [
        bf_apex["abs_x"], bf_apex["y_torso"], bf_apex["y_head"],
        bf_apex["wx_norm"], bf_apex["wy_torso"], bf_apex["wy_head"],
        bf_apex["elb_ang_norm"], bf_apex["hand_sh_ratio"], bf_apex["v_ext_x"], bf_apex["v_ext_y"],
        bf_apex["n_palm_y"], bf_apex["n_palm_z"],
        bf_apex["nd_side_sc"], bf_apex["lr_dist"],
        on_abs_x, on_yt, on_yh,
        *min_dists_12.tolist(),
        min_nd_palm, min_nd_wri, min_nd_thumb, mean_has_nd, path_span,
    ]
    if dim >= 38:
        vec.extend([
            float(bf_apex.get("pose_lr_wrist_dist", bf_apex["lr_dist"])),
            float(min(b.get("pose_lr_wrist_dist", b["lr_dist"]) for b in pool_frames)),
            float(bf_apex.get("world_wrist_z_rel", 0.0)),
            float(min(b.get("world_wrist_z_rel", 0.0) for b in pool_frames)),
        ])
    if dim >= 46:
        vec.extend([
            float(min(b.get("d_neck", 2.0) for b in pool_frames)),
            float(min(b.get("d_underchin", 2.0) for b in pool_frames)),
            float(bf_apex.get("d_neck", 2.0)),
            float(bf_apex.get("d_underchin", 2.0)),
            float(bf_apex.get("hand_face_scale", 0.8)),
            float(bf_apex.get("forearm_ratio", 0.8)),
            float(bf_apex.get("world_lr_z_diff", 0.0)),
            float(bf_apex.get("d_chest", 1.0)),
        ])
    if dim >= 54:
        vec.extend([
            float(min(b.get("tip_d_underchin", b.get("d_underchin", 2.0)) for b in active)),
            float(min(b.get("tip_d_neck", b.get("d_neck", 2.0)) for b in active)),
            float(min(b.get("tip_d_lips", b["dists_12"][4]) for b in active)),
            float(min(b.get("tip_d_chin", b["dists_12"][5]) for b in active)),
            float(min(b.get("tip_d_shtop", b["dists_12"][8]) for b in active)),
            float(min(b.get("tip_d_chest", b.get("d_chest", 1.0)) for b in active)),
            float(min(b["nd_palm_d"] for b in stroke_win)),
            float(np.median([b["y_torso"] for b in late_slice]) - on_yt),
        ])
    arr = np.array(vec[:dim], dtype=np.float32)
    return np.nan_to_num(arr, nan=0.0, posinf=10.0, neginf=-10.0)


# ==============================================================================
# Canonical 3D Unit Target Vectors
# ==============================================================================
EXT_FINGER_DIRECTIONS = {
    "hamextfingeru":   np.array([ 0.0, -1.0,  0.0]),
    "hamextfingerd":   np.array([ 0.0,  1.0,  0.0]),
    "hamextfingerl":   np.array([ 1.0,  0.0,  0.0]),
    "hamextfingerr":   np.array([-1.0,  0.0,  0.0]),
    "hamextfingerul":  np.array([ 0.707, -0.707,  0.0]),
    "hamextfingerur":  np.array([-0.707, -0.707,  0.0]),
    "hamextfingerdl":  np.array([ 0.707,  0.707,  0.0]),
    "hamextfingerdr":  np.array([-0.707,  0.707,  0.0]),
    "hamextfingerol":  np.array([ 0.707,  0.0, -0.707]),
    "hamextfingero":   np.array([ 0.0,  0.0, -1.0]),
    "hamextfingeror":  np.array([-0.707,  0.0, -0.707]),
    "hamextfingeril":  np.array([ 0.707,  0.0,  0.707]),
    "hamextfingeri":   np.array([ 0.0,  0.0,  1.0]),
    "hamextfingerir":  np.array([-0.707,  0.0,  0.707]),
    "hamextfingeruo":  np.array([ 0.0, -0.707, -0.707]),
    "hamextfingerdo":  np.array([ 0.0,  0.707, -0.707]),
    "hamextfingerui":  np.array([ 0.0, -0.707,  0.707]),
    "hamextfingerdi":  np.array([ 0.0,  0.707,  0.707]),
}

PALM_ORI_DIRECTIONS = {
    "hampalmu":   np.array([ 0.0, -1.0,  0.0]),
    "hampalmd":   np.array([ 0.0,  1.0,  0.0]),
    "hampalml":   np.array([ 1.0,  0.0,  0.0]),
    "hampalmr":   np.array([-1.0,  0.0,  0.0]),
    "hampalmul":  np.array([ 0.707, -0.707,  0.0]),
    "hampalmur":  np.array([-0.707, -0.707,  0.0]),
    "hampalmdl":  np.array([ 0.707,  0.707,  0.0]),
    "hampalmdr":  np.array([-0.707,  0.707,  0.0]),
}

# Load authoritative CWASA token list for validation & casing rectification
CWASA_TOKENS = {}
token_map_file = os.path.join(WEIGHTS_DIR, "cwasa_token_map.json") if os.path.exists(os.path.join(WEIGHTS_DIR, "cwasa_token_map.json")) else os.path.join(INTEGRATION_DIR, "cwasa_token_map.json")
if os.path.exists(token_map_file):
    with open(token_map_file, "r", encoding="utf-8") as f:
        CWASA_TOKENS = json.load(f)

# Canonical casing helper for CWASA/JASigning compliance
def canonicalize_cwasa_token(tok: str) -> str:
    tl = tok.strip().lower()
    if tl in CWASA_TOKENS:
        return CWASA_TOKENS[tl]
    if tl == "hamupperarm":
        return "hamUpperarm"
    return tok.strip()


class VideoFramesDataset(torch.utils.data.Dataset):
    def __init__(self, cfg, frames_data, rescale_factor=2.0):
        from hamer.datasets.utils import expand_to_aspect_ratio, generate_image_patch_cv2, convert_cvimg_to_tensor
        try:
            from skimage.filters import gaussian
        except ImportError:
            def gaussian(img, sigma=1, channel_axis=2, preserve_range=True):
                ksize = int(2 * round(3 * sigma) + 1) | 1
                return cv2.GaussianBlur(img, (ksize, ksize), sigma)
        self.gaussian = gaussian
        self.expand_to_aspect_ratio = expand_to_aspect_ratio
        self.generate_image_patch_cv2 = generate_image_patch_cv2
        self.convert_cvimg_to_tensor = convert_cvimg_to_tensor
        self.cfg = cfg
        self.frames_data = frames_data
        self.rescale_factor = rescale_factor
        self.img_size = cfg.MODEL.IMAGE_SIZE
        self.mean = 255. * np.array(cfg.MODEL.IMAGE_MEAN)
        self.std = 255. * np.array(cfg.MODEL.IMAGE_STD)
        self.BBOX_SHAPE = cfg.MODEL.get('BBOX_SHAPE', None)

    def __len__(self):
        return len(self.frames_data)

    def __getitem__(self, idx):
        item = self.frames_data[idx]
        rgb = item['rgb']
        box = np.array(item['box'], dtype=np.float32)
        is_right = item['is_right']

        center = (box[2:4] + box[0:2]) / 2.0
        scale = self.rescale_factor * (box[2:4] - box[0:2]) / 200.0
        bbox_size = self.expand_to_aspect_ratio(scale * 200, target_aspect_ratio=self.BBOX_SHAPE).max()

        flip = not is_right
        cvimg = rgb.copy()
        downsampling_factor = ((bbox_size * 1.0) / self.img_size) / 2.0
        if downsampling_factor > 1.2:
            sigma = (downsampling_factor - 1) / 2
            ksize = int(2 * round(3 * sigma) + 1) | 1
            cvimg = cv2.GaussianBlur(cvimg, (ksize, ksize), sigma)

        img_patch_cv, _ = self.generate_image_patch_cv2(
            cvimg, center[0], center[1],
            bbox_size, bbox_size,
            self.img_size, self.img_size,
            flip, 1.0, 0,
            border_mode=cv2.BORDER_CONSTANT
        )
        img_patch_cv = img_patch_cv[:, :, ::-1]
        img_patch = self.convert_cvimg_to_tensor(img_patch_cv)
        for n_c in range(min(cvimg.shape[2], 3)):
            img_patch[n_c, :, :] = (img_patch[n_c, :, :] - self.mean[n_c]) / self.std[n_c]

        return {'img': img_patch}


# ==============================================================================
# Upgraded Local HaMeR Hybrid Pipeline
# ==============================================================================
class LocalHaMeRPipeline:
    def __init__(self):
        print(f"[HaMeRPipeline] Initializing Complete Hybrid Engine on device: {DEVICE}")
        
        # 1. Load Encoders & Neural Models (Auto-detect V8 vs V6 vs V5)
        v7_enc_file = os.path.join(WEIGHTS_DIR, "v7_encoders.json")
        if not os.path.exists(v7_enc_file):
            v7_enc_file = os.path.join(INTEGRATION_DIR, "v7_encoders.json")

        v7_model_a_path = os.path.join(WEIGHTS_DIR, "v7_dgs_handshape_resnet.pth")
        if not os.path.exists(v7_model_a_path):
            v7_model_a_path = os.path.join(INTEGRATION_DIR, "v7_dgs_handshape_resnet.pth")

        v7_model_b_path = os.path.join(WEIGHTS_DIR, "v7_dgs_movement_attention_bigru.pth")
        if not os.path.exists(v7_model_b_path):
            v7_model_b_path = os.path.join(INTEGRATION_DIR, "v7_dgs_movement_attention_bigru.pth")

        v6_enc_file = os.path.join(INTEGRATION_DIR, "v6_encoders.json")
        v6_model_a_path = os.path.join(INTEGRATION_DIR, "v6_dgs_handshape_resnet.pth")
        v6_model_b_path = os.path.join(INTEGRATION_DIR, "v6_dgs_movement_attention_bigru.pth")

        if os.path.exists(v7_enc_file) and os.path.exists(v7_model_a_path) and os.path.exists(v7_model_b_path):
            self.version = "v8"
            with open(v7_enc_file, "r", encoding="utf-8") as f:
                self.encoders = json.load(f)
            self.hs_classes = self.encoders["handshape_classes"]
            self.mv_classes = self.encoders["movement_classes"]

            self.model_a = SkeletalHandResNet_V7(in_features=128, hidden_dim=256, num_classes=len(self.hs_classes)).to(DEVICE)
            self.model_a.load_state_dict(torch.load(v7_model_a_path, map_location=DEVICE))
            self.model_a.eval()

            self.model_b = AttentionBiGRU_V6(in_channels=18, hidden_dim=128, num_classes=len(self.mv_classes)).to(DEVICE)
            self.model_b.load_state_dict(torch.load(v7_model_b_path, map_location=DEVICE))
            self.model_b.eval()
            print(f"[HaMeRPipeline] Loaded V8 Complete Hybrid Engine (128-D Invariant Handshape, 18-D Kinematics, Collision-Free Body Clearance, {len(self.hs_classes)} HS / {len(self.mv_classes)} MV classes).")
        elif os.path.exists(v6_enc_file) and os.path.exists(v6_model_a_path) and os.path.exists(v6_model_b_path):
            self.version = "v6"
            with open(v6_enc_file, "r", encoding="utf-8") as f:
                self.encoders = json.load(f)
            self.hs_classes = self.encoders["handshape_classes"]
            self.mv_classes = self.encoders["movement_classes"]

            self.model_a = SkeletalHandResNet_V6(in_features=113, hidden_dim=256, num_classes=len(self.hs_classes)).to(DEVICE)
            self.model_a.load_state_dict(torch.load(v6_model_a_path, map_location=DEVICE))
            self.model_a.eval()

            self.model_b = AttentionBiGRU_V6(in_channels=18, hidden_dim=128, num_classes=len(self.mv_classes)).to(DEVICE)
            self.model_b.load_state_dict(torch.load(v6_model_b_path, map_location=DEVICE))
            self.model_b.eval()
            print(f"[HaMeRPipeline] Loaded V6 Trained Models (113-D Handshape, 18-D Kinematics, {len(self.hs_classes)} HS / {len(self.mv_classes)} MV classes).")
        else:
            self.version = "v5"
            enc_file = os.path.join(INTEGRATION_DIR, "dgs_hamer_encoders.json")
            with open(enc_file, "r", encoding="utf-8") as f:
                self.encoders = json.load(f)
            self.hs_classes = self.encoders["handshape_classes"]
            self.mv_classes = self.encoders["movement_classes"]

            model_a_path = os.path.join(INTEGRATION_DIR, "v5_dgs_handshape_resnet.pth")
            self.model_a = SkeletalHandResNet(in_features=207, hidden_dim=256, num_classes=len(self.hs_classes)).to(DEVICE)
            self.model_a.load_state_dict(torch.load(model_a_path, map_location=DEVICE))
            self.model_a.eval()

            model_b_path = os.path.join(INTEGRATION_DIR, "v5_dgs_movement_attention_bigru.pth")
            self.model_b = AttentionBiGRU_V5(in_channels=3, hidden_dim=128, num_classes=len(self.mv_classes)).to(DEVICE)
            self.model_b.load_state_dict(torch.load(model_b_path, map_location=DEVICE))
            self.model_b.eval()
            print(f"[HaMeRPipeline] Loaded V5 Models.")

        # 4. Load MediaPipe Hand Detector (Using top-level imports)
        mp_task_path = os.path.join(WEIGHTS_DIR, "hand_landmarker.task")
        if not os.path.exists(mp_task_path):
            mp_task_path = os.path.join(HAMER_DIR, "hand_landmarker.task")
        base_options = mp_python.BaseOptions(model_asset_path=mp_task_path)
        options = mp_vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=2,
            min_hand_detection_confidence=0.35,
            min_tracking_confidence=0.35
        )
        self.detector = mp_vision.HandLandmarker.create_from_options(options)

        # 4b. Load MediaPipe Pose for Signer-Invariant Body Normalization
        try:
            self.pose_detector = mp.solutions.pose.Pose(
                static_image_mode=True,
                model_complexity=0,
                min_detection_confidence=0.4
            )
        except Exception as e:
            print(f"[HaMeRPipeline] Pose initialization warning ({e}); defaulting Pose-less frames to hamneutralspace.")
            self.pose_detector = None

        # 4c. Load Anatomical Location Ensemble (TemporalLocationNet + 54-D/46-D/38-D MLP/RF/XGB)
        self.location_mlp = None
        self.location_seq = None
        self.location_rf = None
        self.location_xgb = None
        self.loc_mlp_weight = 1.0
        self.loc_blend_weights = None
        self.loc_in_features = 34
        self.loc_classes = []
        self.loc_scaler_center = None
        self.loc_scaler_scale = None
        self.loc_seq_len = SEQ_LOC_LEN
        self.loc_seq_features = SEQ_LOC_DIM
        self.loc_seq_scaler_center = None
        self.loc_seq_scaler_scale = None
        loc_mlp_path = os.path.join(WEIGHTS_DIR, "v8_location_mlp.pth")
        loc_meta_path = os.path.join(WEIGHTS_DIR, "v8_location_meta.json")
        if os.path.exists(loc_meta_path):
            try:
                with open(loc_meta_path, "r", encoding="utf-8") as f:
                    loc_meta = json.load(f)
                self.loc_classes = loc_meta["location_classes"]
                self.loc_in_features = int(loc_meta.get("in_features", 34))
                self.loc_scaler_center = np.array(loc_meta["scaler_center"], dtype=np.float32)
                self.loc_scaler_scale = np.maximum(np.array(loc_meta["scaler_scale"], dtype=np.float32), 1e-6)
                if os.path.exists(loc_mlp_path):
                    self.location_mlp = RegLocationMLP(
                        in_features=self.loc_in_features,
                        num_classes=len(self.loc_classes),
                        hidden_dim=int(loc_meta.get("hidden_dim", 48)),
                    ).to(DEVICE)
                    self.location_mlp.load_state_dict(torch.load(loc_mlp_path, map_location=DEVICE))
                    self.location_mlp.eval()

                seq_file = loc_meta.get("ensemble_seq_file")
                if seq_file:
                    seq_path = os.path.join(WEIGHTS_DIR, seq_file)
                    if os.path.exists(seq_path) and "seq_scaler_center" in loc_meta:
                        self.loc_seq_len = int(loc_meta.get("seq_len", SEQ_LOC_LEN))
                        self.loc_seq_features = int(loc_meta.get("seq_in_features", SEQ_LOC_DIM))
                        self.loc_seq_scaler_center = np.array(loc_meta["seq_scaler_center"], dtype=np.float32)
                        self.loc_seq_scaler_scale = np.maximum(np.array(loc_meta["seq_scaler_scale"], dtype=np.float32), 1e-6)
                        self.location_seq = TemporalLocationNet(
                            in_features=self.loc_seq_features,
                            num_classes=len(self.loc_classes),
                            hidden_dim=int(loc_meta.get("seq_hidden_dim", 96)),
                        ).to(DEVICE)
                        self.location_seq.load_state_dict(torch.load(seq_path, map_location=DEVICE))
                        self.location_seq.eval()

                rf_file = loc_meta.get("ensemble_rf_file")
                if rf_file:
                    rf_path = os.path.join(WEIGHTS_DIR, rf_file)
                    if os.path.exists(rf_path):
                        import joblib
                        self.location_rf = joblib.load(rf_path)
                        if hasattr(self.location_rf, "n_jobs"):
                            self.location_rf.n_jobs = 1
                        self.loc_mlp_weight = float(loc_meta.get("mlp_weight", 0.5))

                xgb_file = loc_meta.get("ensemble_xgb_file")
                if xgb_file:
                    xgb_path = os.path.join(WEIGHTS_DIR, xgb_file)
                    if os.path.exists(xgb_path):
                        import joblib
                        self.location_xgb = joblib.load(xgb_path)
                        if hasattr(self.location_xgb, "n_jobs"):
                            self.location_xgb.n_jobs = 1

                if isinstance(loc_meta.get("blend_weights"), dict):
                    self.loc_blend_weights = {k: float(v) for k, v in loc_meta["blend_weights"].items()}

                parts = []
                if self.location_seq is not None:
                    parts.append(f"TemporalNet({self.loc_seq_len}x{self.loc_seq_features})")
                if self.location_mlp is not None:
                    parts.append(f"MLP({self.loc_in_features}-D)")
                if self.location_rf is not None:
                    parts.append("RF")
                if self.location_xgb is not None:
                    parts.append("XGB")
                print(
                    f"[HaMeRPipeline] Loaded Location Engine ({' + '.join(parts) if parts else 'None'}, "
                    f"{len(self.loc_classes)} classes)."
                )
            except Exception as e:
                print(f"[HaMeRPipeline] Location model load warning ({e}); using body-normalized rules.")
                self.location_mlp = None
                self.location_seq = None
                self.location_rf = None
                self.location_xgb = None

        # 5. Load HaMeR ViT Mesh Model
        from hamer.models import load_hamer
        hamer_ckpt = os.path.join(HAMER_DIR, "_DATA", "hamer_ckpts", "checkpoints", "hamer.ckpt")
        self.hamer_model, self.hamer_cfg = load_hamer(hamer_ckpt)
        self.hamer_model = self.hamer_model.to(DEVICE)
        self.hamer_model.eval()
        print("[HaMeRPipeline] Engine Ready.")

    def classify_vector(self, vec, target_dict):
        """Matches a 3D unit vector against canonical direction dictionary via cosine similarity."""
        norm = np.linalg.norm(vec) + 1e-8
        unit_vec = vec / norm
        best_name = None
        best_sim = -2.0
        for name, target_vec in target_dict.items():
            sim = np.dot(unit_vec, target_vec)
            if sim > best_sim:
                best_sim = sim
                best_name = name
        return best_name, float(best_sim)

    def extract_128d_features(self, kps_3d, hand_pose):
        """
        Computes 128-D rotation-invariant, local-coordinate hand features (V7).
        Aligned to the local hand orthonormal basis R_local.
        """
        p0 = kps_3d[0].copy()
        y_axis = kps_3d[9] - p0
        y_axis = y_axis / (np.linalg.norm(y_axis) + 1e-8)
        
        trans = kps_3d[5] - kps_3d[17]
        z_axis = np.cross(trans, y_axis)
        z_axis = z_axis / (np.linalg.norm(z_axis) + 1e-8)
        
        x_axis = np.cross(y_axis, z_axis)
        R_local = np.stack([x_axis, y_axis, z_axis], axis=0)
        
        centered = kps_3d - p0
        local_kps = (R_local @ centered.T).T
        palm_scale = np.linalg.norm(local_kps[9]) + 1e-8
        local_kps = local_kps / palm_scale
        f_kps = local_kps.flatten() # 63D
        
        chains = [
            [0, 1, 2, 3, 4],     # Thumb
            [0, 5, 6, 7, 8],     # Index
            [0, 9, 10, 11, 12],   # Middle
            [0, 13, 14, 15, 16],  # Ring
            [0, 17, 18, 19, 20]   # Pinky
        ]
        angles_15 = []
        for c in chains:
            for j in range(len(c) - 2):
                v1 = local_kps[c[j+1]] - local_kps[c[j]]
                v2 = local_kps[c[j+2]] - local_kps[c[j+1]]
                cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
                angles_15.append(np.clip(cos_a, -1.0, 1.0))
        f_angles = np.array(angles_15, dtype=np.float32) # 15D
        
        mcp_tips = [
            local_kps[8] - local_kps[5],
            local_kps[12] - local_kps[9],
            local_kps[16] - local_kps[13],
            local_kps[20] - local_kps[17]
        ]
        spreads_4 = []
        for i in range(3):
            cos_s = np.dot(mcp_tips[i], mcp_tips[i+1]) / (np.linalg.norm(mcp_tips[i]) * np.linalg.norm(mcp_tips[i+1]) + 1e-8)
            spreads_4.append(np.clip(cos_s, -1.0, 1.0))
        thumb_ray = local_kps[4] - local_kps[1]
        cos_t = np.dot(thumb_ray, mcp_tips[0]) / (np.linalg.norm(thumb_ray) * np.linalg.norm(mcp_tips[0]) + 1e-8)
        spreads_4.append(np.clip(cos_t, -1.0, 1.0))
        f_spreads = np.array(spreads_4, dtype=np.float32) # 4D
        
        thumb_tip = local_kps[4]
        pinch_dists = [np.linalg.norm(thumb_tip - local_kps[idx]) for idx in [4, 8, 12, 16, 20]]
        f_pinch = np.array(pinch_dists, dtype=np.float32) # 5D
        
        f_mano = hand_pose.reshape(-1)[:41].astype(np.float32) # 41D
        
        return np.concatenate([f_kps, f_angles, f_spreads, f_pinch, f_mano])

    def compute_palm_normal(self, kps_3d, is_right=True):
        """
        Plan A: Computes maximum-likelihood 3D normal vector to the palm plane
        via Singular Value Decomposition (SVD) across all palm root keypoints.
        Eliminates single-joint knuckle noise and knuckle curvature deformation.
        """
        # Palm keypoints: wrist(0), thumb CMC(1), index MCP(5), middle MCP(9), ring MCP(13), pinky MCP(17)
        palm_indices = [0, 1, 5, 9, 13, 17]
        pts = kps_3d[palm_indices]
        centroid = np.mean(pts, axis=0)
        shifted = pts - centroid

        # SVD: right singular vector with minimum singular value is the plane normal
        try:
            _, _, vh = np.linalg.svd(shifted)
            normal = vh[2, :].copy()
        except Exception:
            normal = np.array([0.0, 0.0, -1.0])

        # Ensure consistent orientation: outward from palm side
        u_trans = kps_3d[5] - kps_3d[17]
        v_long = kps_3d[9] - kps_3d[0]
        n_ref = np.cross(u_trans, v_long) if is_right else np.cross(v_long, u_trans)

        if np.dot(normal, n_ref) < 0:
            normal = -normal

        norm = np.linalg.norm(normal) + 1e-8
        return normal / norm

    def compute_ext_finger_vector(self, kps_3d, base_hs=None):
        """Computes true 3D longitudinal pointing axis of the hand with depth perspective compensation."""
        p0, p9 = kps_3d[0], kps_3d[9]
        if base_hs == "hamfist":
            v_long = (p9 - p0) / (np.linalg.norm(p9 - p0) + 1e-8)
        else:
            tips = [kps_3d[4], kps_3d[8], kps_3d[12], kps_3d[16], kps_3d[20]]
            dists = [np.linalg.norm(t - p0) for t in tips]
            furthest_tip = tips[int(np.argmax(dists))]

            v_mcp = (p9 - p0) / (np.linalg.norm(p9 - p0) + 1e-8)
            v_tip = (furthest_tip - p0) / (np.linalg.norm(furthest_tip - p0) + 1e-8)
            v_long = 0.40 * v_mcp + 0.60 * v_tip

        # Monocular depth perspective compensation: scaling Z by 1.6 prevents forward-pointing
        # gestures (hamextfingero, hamextfingeruo) from collapsing into pure vertical (hamextfingeru)
        v_comp = np.array([v_long[0], v_long[1], v_long[2] * 1.6], dtype=np.float32)
        norm = np.linalg.norm(v_comp) + 1e-8
        return v_comp / norm

    def compute_finger_modifiers(self, kps_3d, base_hs):
        """
        Computes geometric thumb configuration and finger bend modifiers matching CWASA h2s.xsl:
          - hamfingerstraightmod -> mainbend="bent"      (400: MCP bent, PIP & DIP straight)
          - hamfingerbendmod     -> mainbend="round"     (222: gentle overall curl across joints)
          - hamfingerhookmod     -> mainbend="hooked"    (044: MCP straight, PIP & DIP sharply bent)
          - hamdoublebent        -> mainbend="dblbent"   (440: MCP & PIP bent, DIP straight)
          - hamdoublehooked      -> mainbend="dblhooked" (444: MCP, PIP & DIP all sharply bent)
        Straight fingers (all joints ~0 deg) emit NO bend modifier.
        """
        p0 = kps_3d[0]
        mods = []

        def _vcos(a, b):
            return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))

        # 1. Per-joint flexion for index (5-6-7-8) and middle (9-10-11-12) fingers
        mcp_idx = _vcos(kps_3d[5] - p0, kps_3d[6] - kps_3d[5])
        pip_idx = _vcos(kps_3d[6] - kps_3d[5], kps_3d[7] - kps_3d[6])
        dip_idx = _vcos(kps_3d[7] - kps_3d[6], kps_3d[8] - kps_3d[7])

        mcp_mid = _vcos(kps_3d[9] - p0, kps_3d[10] - kps_3d[9])
        pip_mid = _vcos(kps_3d[10] - kps_3d[9], kps_3d[11] - kps_3d[10])
        dip_mid = _vcos(kps_3d[11] - kps_3d[10], kps_3d[12] - kps_3d[11])

        avg_mcp = 0.5 * (mcp_idx + mcp_mid)
        avg_pip = 0.5 * (pip_idx + pip_mid)
        avg_dip = 0.5 * (dip_idx + dip_mid)

        if base_hs not in ["hamfist"]:
            if avg_mcp < 0.60 and avg_pip > 0.75 and avg_dip > 0.75:
                mods.append("hamfingerstraightmod")  # bent (400): MCP hinge with straight distal joints
            elif avg_mcp < 0.50 and avg_pip < 0.45 and avg_dip < 0.45:
                mods.append("hamdoublehooked")       # dblhooked (444)
            elif avg_mcp < 0.55 and avg_pip < 0.45 and avg_dip > 0.70:
                mods.append("hamdoublebent")         # dblbent (440)
            elif avg_mcp > 0.75 and avg_pip < 0.35 and avg_dip < 0.35:
                mods.append("hamfingerhookmod")      # hooked (044)
            elif avg_pip < 0.55 and (avg_mcp < 0.85 or avg_dip < 0.70):
                mods.append("hamfingerbendmod")      # round (222)

        # 2. Thumb Position Analysis
        p_thumb_tip = kps_3d[4]
        p_index_mcp = kps_3d[5]
        p_palm_center = kps_3d[9]
        
        hand_scale = np.linalg.norm(p_palm_center - p0) + 1e-6
        d_thumb_palm = np.linalg.norm(p_thumb_tip - p_palm_center) / hand_scale
        d_thumb_index = np.linalg.norm(p_thumb_tip - p_index_mcp) / hand_scale

        if d_thumb_palm < 0.45 or (base_hs == "hamfist" and d_thumb_index < 0.55):
            mods.append("hamthumbacrossmod")
        elif d_thumb_index > 0.72:
            mods.append("hamthumboutmod")

        return mods

    def _extract_body_frame_features(self, rgb_frame, dom_lms, nondom_lms, is_dom_right, pose_cache=None):
        """Extracts signer-invariant body-normalized & bimanual features using Pose + HandLandmarker."""
        return extract_body_frame_features(
            self.pose_detector, rgb_frame, dom_lms, nondom_lms,
            is_dom_right=is_dom_right, pose_cache=pose_cache,
        )

    def _predict_location_mlp(self, body_feats_list, apex_idx):
        """Runs Tier 3 TemporalLocationNet + Tabular MLP/RF/XGB ensemble (with 34-D/38-D/46-D compat)."""
        if self.location_mlp is None and self.location_seq is None and self.location_rf is None and self.location_xgb is None:
            return None, None
        n_cls = len(self.loc_classes)
        if n_cls == 0:
            return None, None

        vec = build_location_feature_vector(
            body_feats_list, apex_idx, target_dim=getattr(self, "loc_in_features", 34)
        )
        if vec is None:
            return None, None

        scaled = np.clip((vec - self.loc_scaler_center) / self.loc_scaler_scale, -5.0, 5.0)
        bw = getattr(self, "loc_blend_weights", None)
        if bw is None:
            # Legacy 2-way MLP + RF behavior
            if self.location_mlp is None:
                return None, None
            with torch.no_grad():
                xt = torch.tensor(scaled, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                probs = torch.softmax(self.location_mlp(xt), dim=1).cpu().numpy()[0]
            if getattr(self, "location_rf", None) is not None:
                rf_probs = self.location_rf.predict_proba(scaled.reshape(1, -1))[0]
                if len(rf_probs) == len(probs):
                    w = float(getattr(self, "loc_mlp_weight", 0.5))
                    probs = w * probs + (1.0 - w) * rf_probs
        else:
            probs = np.zeros(n_cls, dtype=np.float32)
            w_sum = 0.0
            if getattr(self, "location_seq", None) is not None and bw.get("seq", 0.0) > 0.0:
                seq_t = build_location_sequence_tensor(body_feats_list, apex_idx, seq_len=self.loc_seq_len)
                if seq_t is not None:
                    seq_s = np.clip((seq_t - self.loc_seq_scaler_center) / self.loc_seq_scaler_scale, -5.0, 5.0)
                    with torch.no_grad():
                        xs = torch.tensor(seq_s, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                        p_seq = torch.softmax(self.location_seq(xs), dim=1).cpu().numpy()[0]
                    if len(p_seq) == n_cls:
                        probs += bw["seq"] * p_seq
                        w_sum += bw["seq"]
            if getattr(self, "location_mlp", None) is not None and bw.get("mlp", 0.0) > 0.0:
                with torch.no_grad():
                    xt = torch.tensor(scaled, dtype=torch.float32, device=DEVICE).unsqueeze(0)
                    p_mlp = torch.softmax(self.location_mlp(xt), dim=1).cpu().numpy()[0]
                if len(p_mlp) == n_cls:
                    probs += bw["mlp"] * p_mlp
                    w_sum += bw["mlp"]
            if getattr(self, "location_rf", None) is not None and bw.get("rf", 0.0) > 0.0:
                p_rf = self.location_rf.predict_proba(scaled.reshape(1, -1))[0]
                if len(p_rf) == n_cls:
                    probs += bw["rf"] * p_rf
                    w_sum += bw["rf"]
            if getattr(self, "location_xgb", None) is not None and bw.get("xgb", 0.0) > 0.0:
                p_xgb = self.location_xgb.predict_proba(scaled.reshape(1, -1))[0]
                if len(p_xgb) == n_cls:
                    probs += bw["xgb"] * p_xgb
                    w_sum += bw["xgb"]
            if w_sum <= 0.0:
                return None, None
            probs = probs / w_sum

        pred_cls = self.loc_classes[int(np.argmax(probs))]
        top3 = [(self.loc_classes[i], float(probs[i])) for i in np.argsort(probs)[::-1][:3]]
        return pred_cls, top3

    def classify_anatomical_location(self, body_feats=None):
        """Classifies anatomical body region and spatial relator using body-normalized Pose geometry."""
        if body_feats is None:
            return "hamneutralspace", None

        abs_x = body_feats["abs_x"]
        y_torso = body_feats["y_torso"]
        y_head = body_feats["y_head"]
        relator = "hamlrat" if abs_x < 0.18 else ("hamlrbeside" if abs_x > 0.55 else None)

        d_headtop, d_forehead, d_eyes, d_nose, d_lips, d_chin, d_cheek, d_ear, d_shtop, d_sh, d_chest, d_stomach = body_feats["dists_12"]

        if body_feats["has_nd"] > 0.5:
            if body_feats["nd_wrist_d"] < 0.72 and body_feats["nd_wrist_d"] < body_feats["nd_palm_d"]:
                return "hamwristback", relator
            if body_feats["nd_thumb_d"] < 0.65 and body_feats["nd_thumb_d"] < body_feats["nd_palm_d"] * 0.9:
                return "hamthumbball", relator
            if body_feats["nd_palm_d"] < 0.90 and abs_x < 0.30:
                return ("hamthumbside" if body_feats["nd_side_sc"] > 0.45 else "hampalm"), relator

        if y_head > 0.35:
            face_cands = [
                ("hamheadtop", d_headtop), ("hamforehead", d_forehead),
                ("hameyes", d_eyes), ("hamnose", d_nose), ("hamlips", d_lips),
                ("hamchin", d_chin), ("hamcheek", d_cheek), ("hamear", d_ear),
            ]
            best_face, best_d = min(face_cands, key=lambda t: t[1])
            if best_d < 1.15:
                return best_face, relator
            if y_head > 0.90:
                return "hamforehead", relator
            return ("hamcheek" if abs_x > 0.20 else "hamchin"), relator

        if d_shtop < 0.25 and abs_x > 0.30 and y_torso < 0.05:
            return "hamshouldertop", relator
        if d_sh < 0.20 and abs_x > 0.35:
            return "hamshoulders", relator
        if y_torso > 0.45:
            return "hamstomach", relator
        if d_chest < 0.16 and abs_x < 0.25:
            return "hamchest", relator
        return "hamneutralspace", relator

    def detect_trajectory_curvature(self, raw_wrist_trajectories):
        """Identifies curved arc paths (hamarcu, hamarcd, hamarcl, hamarcr) from 3D points."""
        traj = np.array(raw_wrist_trajectories)
        if len(traj) < 6:
            return None

        # Midpoint deviation perpendicular to straight line from start to end
        t_mid = len(traj) // 2
        mid_pt = traj[t_mid]
        linear_mid = (traj[0] + traj[-1]) / 2.0
        dx_arc = float(mid_pt[0] - linear_mid[0])
        dy_arc = float(mid_pt[1] - linear_mid[1])  # In camera space, negative is UP

        if abs(dy_arc) >= abs(dx_arc):
            if dy_arc < -0.04:  # Arced upward
                return "hamarcu"
            elif dy_arc > 0.04:  # Arced downward
                return "hamarcd"
        else:
            if dx_arc > 0.04:  # Arced signer-left (image right)
                return "hamarcl"
            elif dx_arc < -0.04:  # Arced signer-right (image left)
                return "hamarcr"

        return None

    def validate_and_build_sigml(self, xml_elements):
        """
        Validates tokens and constructs an authentic, syntactically compliant CWASA SiGML XML.
        Verifies schema validity with ElementTree and canonical CWASA token casing.
        """
        clean_tokens = []
        for elem in xml_elements:
            elem_clean = elem.strip()
            # Canonicalize token casing for CWASA ANTLR parser compliance
            canon = canonicalize_cwasa_token(elem_clean)
            tl = canon.lower()
            if tl in CWASA_TOKENS or canon in ["hamparbegin", "hamparend", "hamplus", "hamreplace", "hamseqbegin", "hamseqend"]:
                clean_tokens.append(canon)

        lines = [
            '<?xml version="1.0" encoding="utf-8"?>',
            '<sigml>',
            '  <hns_sign gloss="sign">',
            '    <hamnosys_nonmanual>',
            '    </hamnosys_nonmanual>',
            '    <hamnosys_manual>'
        ]

        # Ensure balanced block wrappers (hampar / hamseq / hamfusion / hamalt)
        block_pairs = {
            "hamparbegin": "hamparend",
            "hamseqbegin": "hamseqend",
            "hamfusionbegin": "hamfusionend",
            "hamaltbegin": "hamaltend",
        }
        close_to_open = {v: k for k, v in block_pairs.items()}
        stack = []
        for t in clean_tokens:
            if t in block_pairs:
                stack.append(t)
                lines.append(f'      <{t}/>')
            elif t in close_to_open:
                exp = close_to_open[t]
                if exp in stack:
                    while stack and stack[-1] != exp:
                        lines.append(f'      <{block_pairs[stack.pop()]}/>')
                    stack.pop()
                    lines.append(f'      <{t}/>')
            else:
                lines.append(f'      <{t}/>')

        while stack:
            lines.append(f'      <{block_pairs[stack.pop()]}/>')

        lines.append('    </hamnosys_manual>')
        lines.append('  </hns_sign>')
        lines.append('</sigml>')

        sigml_content = '\n'.join(lines)

        # Validate with ElementTree XML parser
        try:
            ET.fromstring(sigml_content)
            is_valid = True
        except Exception as e:
            print(f"[SiGML Validator] XML Syntax Warning: {e}. Fallback to clean structure.")
            is_valid = False

        return sigml_content, is_valid

    def process_video(self, video_path):
        """Full end-to-end processing with expanded phonetic slots and valid SiGML generator."""
        from hamer.utils import recursive_to
        from hamer.datasets.vitdet_dataset import ViTDetDataset
        
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video {video_path}")

        raw_wrist_trajectories = []
        raw_wrist_2d = []
        frame_features_207 = []
        frame_features_113 = []
        frame_features_128 = []
        frame_tips_3d = []
        frame_kps_3d = []
        frame_palm_vectors = []
        frame_ext_vectors = []
        frame_loc_data = [] # (loc, relator)
        
        left_hand_wrist_trajs = []
        right_hand_wrist_trajs = []

        total_video_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"[Pipeline] Processing video: {os.path.basename(video_path)} ({total_video_frames} total frames)...", flush=True)

        # Optimize frame sampling rate to balance high accuracy with fast (< 3s) inference
        frame_stride = max(1, total_video_frames // 32) if total_video_frames > 36 else 1
        frame_items = []
        frame_idx = 0

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret or frame is None:
                break
            frame_idx += 1
            if frame_stride > 1 and (frame_idx % frame_stride != 0):
                continue
                
            h, w, _ = frame.shape
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            detection_result = self.detector.detect(mp_image)

            if not detection_result.hand_landmarks:
                continue

            hands_data = []
            for i, lms in enumerate(detection_result.hand_landmarks):
                xs = [p.x * w for p in lms]
                ys = [p.y * h for p in lms]
                min_x, max_x = max(0, min(xs)), min(w, max(xs))
                min_y, max_y = max(0, min(ys)), min(h, max(ys))
                area = (max_x - min_x) * (max_y - min_y)
                
                pad_x = max((max_x - min_x) * 0.2, 15)
                pad_y = max((max_y - min_y) * 0.2, 15)
                box = [max(0, min_x - pad_x), max(0, min_y - pad_y), min(w, max_x + pad_x), min(h, max_y + pad_y)]
                
                is_right = True
                if detection_result.handedness and i < len(detection_result.handedness):
                    lbl = detection_result.handedness[i][0].category_name
                    is_right = (lbl == 'Right')

                wrist_norm_2d = (lms[0].x, lms[0].y)
                center_norm_2d = ((min_x + max_x) / (2 * w), (min_y + max_y) / (2 * h))

                hands_data.append({
                    "box": box, "area": area, "is_right": is_right,
                    "wrist_2d": wrist_norm_2d, "center_2d": center_norm_2d,
                    "lms": lms
                })

            for hd in hands_data:
                if hd["is_right"]:
                    right_hand_wrist_trajs.append(hd["wrist_2d"])
                else:
                    left_hand_wrist_trajs.append(hd["wrist_2d"])

            frame_items.append({"rgb": rgb, "hands_data": hands_data})

        cap.release()

        if not frame_items:
            fallback_toks = ["hamflathand", "hamextfingero", "hampalmd"]
            sigml_xml, _ = self.validate_and_build_sigml(fallback_toks)
            try:
                from gsigml_converter import convert_tokens_to_gsigml
                gsigml_xml = convert_tokens_to_gsigml(fallback_toks)
            except Exception:
                gsigml_xml = sigml_xml
            return {"hamnosys": " ".join(fallback_toks), "sigml_xml": sigml_xml, "gsigml_xml": gsigml_xml, "location": "hamneutralspace", "has_touch": False}

        # Lock one video-level dominant hand across all strided frames and preserve same-handedness partner hands
        dom_is_right_video = select_video_dominant_side([it["hands_data"] for it in frame_items])
        resolved_items = []
        for it in frame_items:
            dominant_hand, nondom_hand = pick_dom_and_nondom_hand(it["hands_data"], dom_is_right_video)
            resolved_items.append({
                "rgb": it["rgb"],
                "box": dominant_hand["box"],
                "is_right": dominant_hand["is_right"],
                "wrist_2d": dominant_hand["wrist_2d"],
                "center_2d": dominant_hand["center_2d"],
                "lms": dominant_hand["lms"],
                "nondom_lms": nondom_hand["lms"] if nondom_hand is not None else None,
            })
        frame_items = resolved_items

        # Extract full-stride Pose+Hand body-frame features (zero duplicate Pose work, preserves exact training parity)
        # while capping HaMeR 3D ViT inference to <=32 frames for fast CPU throughput.
        loc_body_feats = []
        loc_wrist_2d = []
        pose_cache = [None]
        for item in frame_items:
            bf = self._extract_body_frame_features(
                item["rgb"], item["lms"], item.get("nondom_lms"), item["is_right"], pose_cache=pose_cache
            )
            item["body_feats"] = bf
            if bf is not None:
                loc_body_feats.append(bf)
                loc_wrist_2d.append(item["wrist_2d"])

        # Cap to at most 32 uniformly spaced frames for fast HaMeR 3D inference
        if len(frame_items) > 32:
            indices = np.linspace(0, len(frame_items) - 1, 32, dtype=int)
            frame_items = [frame_items[i] for i in indices]

        print(f"[Pipeline] Running 3D ViT inference on {len(frame_items)} key hand frames...", flush=True)

        # ---------------------------------------------------------------------
        # High-Speed Batched 3D Mesh / Keypoint Inference (10x - 20x faster)
        # ---------------------------------------------------------------------
        all_kps_3d = []
        all_hand_pose = []

        if getattr(self, "hamer_model", None) is not None and getattr(self, "hamer_cfg", None) is not None:
            dataset = VideoFramesDataset(self.hamer_cfg, frame_items, rescale_factor=2.0)
            dataloader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=False)
            for batch in dataloader:
                batch = recursive_to(batch, DEVICE)
                with torch.no_grad():
                    out = self.hamer_model(batch)
                kps_batch = out['pred_keypoints_3d'].detach().cpu().numpy()
                pose_batch = out['pred_mano_params']['hand_pose'].detach().cpu().numpy()
                for b_i in range(len(kps_batch)):
                    all_kps_3d.append(kps_batch[b_i])
                    all_hand_pose.append(pose_batch[b_i])
        else:
            # Resilient MediaPipe 3D Landmark Fallback
            for item in frame_items:
                dom_lms = item["lms"]
                kps_3d = np.array([[p.x, p.y, p.z] for p in dom_lms], dtype=np.float32)
                hand_pose = np.zeros((16, 3, 3), dtype=np.float32)
                all_kps_3d.append(kps_3d)
                all_hand_pose.append(hand_pose)

        frame_body_feats = []
        for idx, item in enumerate(frame_items):
            kps_3d = all_kps_3d[idx]
            hand_pose = all_hand_pose[idx]

            wrist_3d = kps_3d[0].copy()
            centered_3d = kps_3d - wrist_3d
            scale = np.linalg.norm(centered_3d[9]) + 1e-6
            norm_3d = centered_3d / scale

            n_palm = self.compute_palm_normal(kps_3d, is_right=item["is_right"])
            v_ext = self.compute_ext_finger_vector(kps_3d)
            body_feats = item.get("body_feats")
            if body_feats is None:
                body_feats = self._extract_body_frame_features(
                    item["rgb"], item["lms"], item.get("nondom_lms"), item["is_right"], pose_cache=pose_cache
                )
            frame_body_feats.append(body_feats)
            loc_token, relator_token = self.classify_anatomical_location(body_feats=body_feats)

            # V5 207-D Feature vector
            kps_flat = norm_3d.flatten()
            dists = pdist(norm_3d[:16])
            dists_105 = dists[:105] if len(dists) >= 105 else np.pad(dists, (0, 105 - len(dists)))
            pose_flat = hand_pose[:, :2, :2].flatten()[:39]
            feat_207 = np.concatenate([kps_flat, dists_105, pose_flat])

            # V6 113-D Feature vector (Normalized keypoints, 10 fingertip pdist, 5 curl angles, 35 MANO)
            tips_5 = norm_3d[[4, 8, 12, 16, 20]]
            tip_dists_10 = pdist(tips_5)
            curls = []
            for b1, b2, b3 in [(1,2,4), (5,6,8), (9,10,12), (13,14,16), (17,18,20)]:
                v1 = norm_3d[b2] - norm_3d[b1]
                v2 = norm_3d[b3] - norm_3d[b2]
                cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6)
                curls.append(cos_a)
            curls_5 = np.array(curls)
            pose_35 = hand_pose.reshape(-1)[:35]
            feat_113 = np.concatenate([kps_flat, tip_dists_10, curls_5, pose_35])
            feat_128 = self.extract_128d_features(kps_3d, hand_pose)

            frame_features_207.append(feat_207)
            frame_features_113.append(feat_113)
            frame_features_128.append(feat_128)
            frame_tips_3d.append(kps_3d[[4, 8, 12, 16, 20]] - wrist_3d)
            frame_kps_3d.append(kps_3d)
            raw_wrist_trajectories.append(wrist_3d)
            raw_wrist_2d.append(item["wrist_2d"])
            frame_palm_vectors.append(n_palm)
            frame_ext_vectors.append(v_ext)
            frame_loc_data.append((loc_token, relator_token))

        cap.release()

        if getattr(self, "version", "v5") in ["v7", "v8"]:
            T = len(frame_features_128)
        elif getattr(self, "version", "v5") == "v6":
            T = len(frame_features_113)
        else:
            T = len(frame_features_207)
        if T == 0:
            fallback_toks = ["hamflathand", "hamextfingero", "hampalmd"]
            sigml_xml, _ = self.validate_and_build_sigml(fallback_toks)
            try:
                from gsigml_converter import convert_tokens_to_gsigml
                gsigml_xml = convert_tokens_to_gsigml(fallback_toks)
            except Exception:
                gsigml_xml = sigml_xml
            return {"hamnosys": " ".join(fallback_toks), "sigml_xml": sigml_xml, "gsigml_xml": gsigml_xml, "location": "hamneutralspace", "has_touch": False}

        # 1. Kinetic Apex Isolation (2D camera-space wrist velocity + elevation gate to skip lap-rest frames)
        apex_idx, elevations, norm_vel = compute_kinetic_apex(raw_wrist_2d)

        # Dedicated location apex on un-capped full-stride Pose frames (matches training cache sampling)
        if len(loc_body_feats) >= 2 and len(loc_wrist_2d) == len(loc_body_feats):
            loc_apex_idx, _, _ = compute_kinetic_apex(loc_wrist_2d)
            loc_feats_for_mlp = loc_body_feats
        else:
            loc_feats_for_mlp = frame_body_feats
            loc_apex_idx = apex_idx

        weights = np.exp(-0.5 * ((np.arange(T) - apex_idx) / 3.0) ** 2)
        weights = weights / (np.sum(weights) + 1e-6)

        # 2. Handshape Prediction (Model A at Apex)
        with torch.no_grad():
            if getattr(self, "version", "v5") in ["v7", "v8"]:
                x_hs = torch.FloatTensor(np.array(frame_features_128)).to(DEVICE)
            elif getattr(self, "version", "v5") == "v6":
                x_hs = torch.FloatTensor(np.array(frame_features_113)).to(DEVICE)
            else:
                x_hs = torch.FloatTensor(np.array(frame_features_207)).to(DEVICE)
            logits_hs = self.model_a(x_hs)
            probs_hs = torch.softmax(logits_hs, dim=1).cpu().numpy()
            weighted_probs = np.sum(probs_hs * weights[:, np.newaxis], axis=0)
            pred_hs = self.hs_classes[int(np.argmax(weighted_probs))]

        # 3. Geometric Finger & Thumb Modifiers at Apex
        apex_kps = frame_kps_3d[apex_idx]
        hs_modifiers = self.compute_finger_modifiers(apex_kps, pred_hs)

        # 4. Orientation at Apex
        win_start = max(0, apex_idx - 2)
        win_end = min(T, apex_idx + 3)
        mean_palm_vec = np.mean(frame_palm_vectors[win_start:win_end], axis=0)
        mean_ext_vec = np.mean(frame_ext_vectors[win_start:win_end], axis=0)

        pred_palm, _ = self.classify_vector(mean_palm_vec, PALM_ORI_DIRECTIONS)
        pred_ext, _ = self.classify_vector(mean_ext_vec, EXT_FINGER_DIRECTIONS)

        # 5. Location and Spatial Relators at Apex (Step 5 LocationMLP + Body-Normalized Rules Fallback)
        loc_slice = [ld[0] for ld in frame_loc_data[win_start:win_end]]
        rel_slice = [ld[1] for ld in frame_loc_data[win_start:win_end] if ld[1] is not None]
        rule_loc = max(set(loc_slice), key=loc_slice.count) if loc_slice else "hamneutralspace"
        pred_rel = max(set(rel_slice), key=rel_slice.count) if rel_slice else None

        mlp_loc, top3_loc = self._predict_location_mlp(loc_feats_for_mlp, loc_apex_idx)
        pred_loc = mlp_loc if mlp_loc is not None else rule_loc

        # Check contact state from body/hand proximity (default False for neutral space to avoid mesh clipping)
        has_touch = False
        if pred_loc in ["hamforehead", "hamchin", "hamcheek", "hameyes", "hamnose", "hamlips", "hampalm", "hamthumbside", "hamhandback", "hamthumbball", "hamwristback"]:
            has_touch = True

        # 6. Dual-Hand Asymmetric / Symmetry Evaluation
        is_two_handed = False
        symmetry_type = "single"
        if len(left_hand_wrist_trajs) >= 4 and len(right_hand_wrist_trajs) >= 4:
            left_elev = [1.0 - pt[1] for pt in left_hand_wrist_trajs]
            if np.mean(left_elev) > 0.30:
                is_two_handed = True
                symmetry_type = "hamsymmlr"

        # 7. Movement & Curvature (Fused 2D Camera Space + HaMeR Depth & BiGRU)
        traj_arr = np.array(raw_wrist_trajectories)
        wrist_2d_arr = np.array(raw_wrist_2d)
        max_displacement = np.max([np.linalg.norm(pt - traj_arr[0]) for pt in traj_arr]) if len(traj_arr) > 0 else 0.0
        
        # Calculate full-frame 2D camera-space displacement metrics
        if len(wrist_2d_arr) >= 4:
            s_idx = max(0, int(len(wrist_2d_arr) * 0.05))
            e_idx = min(len(wrist_2d_arr), int(len(wrist_2d_arr) * 0.90))
            active_2d = wrist_2d_arr[s_idx:e_idx]
            dx_2d = float(active_2d[-1, 0] - active_2d[0, 0])
            dy_2d = float(active_2d[-1, 1] - active_2d[0, 1]) # Note: In screen coords, dy < 0 is upward
            dist_2d = float(np.linalg.norm([dx_2d, dy_2d]))
            total_path_2d = float(np.sum(np.linalg.norm(np.diff(active_2d, axis=0), axis=1)))
            peak_up_2d = float(np.min(active_2d[:, 1]) - active_2d[0, 1])
            peak_down_2d = float(np.max(active_2d[:, 1]) - active_2d[0, 1])
        else:
            dx_2d, dy_2d, dist_2d, total_path_2d, peak_up_2d, peak_down_2d = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0

        pred_mv = None
        arc_token = None

        # Execute Model B (AttentionBiGRU) directly for all sequences with sufficient frames
        if len(raw_wrist_trajectories) >= 4:
            # Fuse camera-space 2D coordinates into trajectory translation to eliminate bbox crop drift
            fused_traj = traj_arr.copy()
            if len(wrist_2d_arr) == len(traj_arr):
                fused_traj[:, 0] = wrist_2d_arr[:, 0]
                fused_traj[:, 1] = wrist_2d_arr[:, 1]

            if getattr(self, "version", "v5") in ["v6", "v7", "v8"] and len(frame_tips_3d) == len(fused_traj):
                tips_arr = np.array(frame_tips_3d).reshape(T, 15)
                traj_18 = np.concatenate([fused_traj, tips_arr], axis=1) # (T, 18)
                orig_indices = np.linspace(0, 1, T)
                target_indices = np.linspace(0, 1, 32)
                interp_18 = np.zeros((32, 18), dtype=np.float32)
                for dim in range(18):
                    interp_18[:, dim] = np.interp(target_indices, orig_indices, traj_18[:, dim])
                
                interp_18[:, :3] = interp_18[:, :3] - interp_18[0:1, :3]
                scale_w = np.max(np.abs(interp_18[:, :3])) + 1e-6
                interp_18[:, :3] = interp_18[:, :3] / scale_w

                with torch.no_grad():
                    x_mv = torch.FloatTensor(interp_18).transpose(0, 1).unsqueeze(0).to(DEVICE) # (1, 18, 32)
                    logits_mv = self.model_b(x_mv)
                    probs_mv = torch.softmax(logits_mv, dim=1).cpu().numpy()[0]
                    
                    # Movement confidence temperature tuning: penalize spurious hamnomotion if clear motion exists
                    if total_path_2d > 0.40 and "hamnomotion" in self.mv_classes:
                        no_idx = self.mv_classes.index("hamnomotion")
                        probs_mv[no_idx] *= 0.15 # heavily discount stationary prior
                    pred_mv = self.mv_classes[int(np.argmax(probs_mv))]
            else:
                orig_indices = np.linspace(0, 1, len(fused_traj))
                target_indices = np.linspace(0, 1, 32)
                norm_traj = np.zeros((32, 3), dtype=np.float32)
                for dim in range(3):
                    norm_traj[:, dim] = np.interp(target_indices, orig_indices, fused_traj[:, dim])

                norm_traj = norm_traj - norm_traj[0]
                norm_traj = norm_traj / (np.max(np.abs(norm_traj)) + 1e-6)

                with torch.no_grad():
                    x_mv = torch.FloatTensor(norm_traj).unsqueeze(0).to(DEVICE)
                    logits_mv = self.model_b(x_mv)
                    probs_mv = torch.softmax(logits_mv, dim=1).cpu().numpy()[0]
                    if total_path_2d > 0.40 and "hamnomotion" in self.mv_classes:
                        no_idx = self.mv_classes.index("hamnomotion")
                        probs_mv[no_idx] *= 0.15
                    pred_mv = self.mv_classes[int(np.argmax(probs_mv))]

            # Kinematic Vector Displacement Heuristic Layer
            # Overrides model ambiguities with direct physical trajectory vectors
            if total_path_2d > 0.40:
                # Upward stroke check (in 2D screen coords, y decreases as hand rises)
                if peak_up_2d < -0.15 and dy_2d < -0.06 and abs(dx_2d) < 0.10:
                    pred_mv = "hammoveu"
                # Downward stroke check
                elif peak_down_2d > 0.15 and dy_2d > 0.08 and abs(dx_2d) < 0.12:
                    pred_mv = "hammoved"
                # Pure lateral movement checks
                elif dx_2d > 0.15 and abs(dy_2d) < 0.08:
                    pred_mv = "hammover"
                elif dx_2d < -0.15 and abs(dy_2d) < 0.08:
                    pred_mv = "hammovel"
            elif total_path_2d < 0.30 and dist_2d < 0.04:
                # Stationary gesture
                pred_mv = "hamnomotion"

            # Arc curvature check
            arc_token = self.detect_trajectory_curvature(raw_wrist_trajectories)

        # 8. Check for Mid-Flight Posture Replacement (hamreplace)
        offset_idx = min(T - 1, apex_idx + 5)
        offset_ext_vec = frame_ext_vectors[offset_idx]
        offset_ext, _ = self.classify_vector(offset_ext_vec, EXT_FINGER_DIRECTIONS)
        
        has_replace = False
        replace_ext = None
        if pred_mv and pred_mv != "hamnomotion" and offset_ext != pred_ext:
            # Significant orientation shift occurred during motion
            dot_shift = np.dot(mean_ext_vec, offset_ext_vec)
            if dot_shift < 0.70: # > 45 degree change
                has_replace = True
                replace_ext = offset_ext

        # ======================================================================
        # 9. Assembly into Formal SiGML XML Grammar
        # ======================================================================
        xml_tokens = []

        # Dual Hand or Symmetry
        if symmetry_type == "hamsymmlr":
            xml_tokens.append("hamsymmlr")

        # Handshape Block
        xml_tokens.append(pred_hs)
        for mod in hs_modifiers:
            xml_tokens.append(mod)

        # Orientation Block
        xml_tokens.append(pred_ext)
        xml_tokens.append(pred_palm)

        # Location & Contact Block
        final_loc = pred_loc
        final_rel = pred_rel

        # In symmetric signs, unilateral side relators (hamlrbeside, hamlrat) are phonetically invalid
        if symmetry_type in ["hamsymmlr", "hamsymmpar"]:
            final_rel = None

        # Neutral space cannot take side relators in Ham4Parser
        if final_loc == "hamneutralspace":
            final_rel = None

        # Synchronized bimanual non-dominant hand contact fallback (rules-only path;
        # learned LocationMLP+RF already models min_nd_* & pose_lr_wrist_dist without lap-rest FPs)
        if mlp_loc is None:
            win_s_nd = max(0, apex_idx - 2)
            win_e_nd = min(len(frame_body_feats), apex_idx + 3)
            synced_nd_dists = [
                bf for bf in frame_body_feats[win_s_nd:win_e_nd]
                if bf is not None and bf["has_nd"] > 0.5 and bf["y_torso"] < 0.45 and bf["elev"] > 0.25
            ]
            if len(synced_nd_dists) >= 2:
                min_nd_palm = min(b["nd_palm_d"] for b in synced_nd_dists)
                min_nd_wri = min(b["nd_wrist_d"] for b in synced_nd_dists)
                min_nd_thumb = min(b["nd_thumb_d"] for b in synced_nd_dists)
                best_nd = min(synced_nd_dists, key=lambda b: b["nd_palm_d"])
                if min_nd_wri < 0.65 and min_nd_wri < min_nd_palm:
                    has_touch = True
                    if final_loc in ["hamneutralspace", "hamchest"]:
                        final_loc = "hamwristback"
                elif min_nd_thumb < 0.60 and min_nd_thumb < min_nd_palm * 0.9:
                    has_touch = True
                    if final_loc in ["hamneutralspace", "hamchest"]:
                        final_loc = "hamthumbball"
                elif min_nd_palm < 0.85 and best_nd["abs_x"] < 0.35:
                    has_touch = True
                    if final_loc in ["hamneutralspace", "hamchest"]:
                        final_loc = "hamthumbside" if best_nd["nd_side_sc"] > 0.45 else "hampalm"

        # In HamNoSys, neutral signing space without contact is the default
        if final_loc != "hamneutralspace":
            xml_tokens.append(final_loc)
            if has_touch:
                # Use hamclose on torso zones to avoid avatar torso-mesh clipping instead of dropping contact
                if final_loc in ["hamshoulders", "hamchest", "hamstomach"]:
                    xml_tokens.append("hamclose")
                else:
                    xml_tokens.append("hamtouch")
            elif final_rel:
                xml_tokens.append(final_rel)
        elif has_touch:
            xml_tokens.append("hampalm")
            xml_tokens.append("hamtouch")

        # Movement Block with Arcs, Size Modifiers & Posture Replacement
        if pred_mv and pred_mv != "hamnomotion":
            xml_tokens.append(pred_mv)
            if arc_token:
                xml_tokens.append(arc_token)
            if 0.05 <= max_displacement < 0.12:
                xml_tokens.append("hamsmallmod")
            if has_replace:
                xml_tokens.append("hamreplace")
                xml_tokens.append(replace_ext)

        # Apply Canonical ANTLR Ham4Parser Grammar Linter
        try:
            from sigml_grammar_linter import sanitize_hamnosys_sequence
            xml_tokens = sanitize_hamnosys_sequence(xml_tokens)
        except Exception as e:
            pass

        # Build & Validate XML (H-SiGML + browser-universal G-SiGML)
        sigml_xml, is_valid_xml = self.validate_and_build_sigml(xml_tokens)
        gsigml_xml = sigml_xml
        try:
            try:
                from gsigml_converter import convert_tokens_to_gsigml
            except ImportError:
                from heuristics.gsigml_converter import convert_tokens_to_gsigml
            gsigml_candidate = convert_tokens_to_gsigml(xml_tokens)
            ET.fromstring(gsigml_candidate)
            gsigml_xml = gsigml_candidate
        except Exception:
            pass
        hns_str = " ".join(xml_tokens)

        # Collect frame diagnostics
        frame_diagnostics = []
        for t in range(T):
            p_hs = self.hs_classes[int(np.argmax(probs_hs[t]))] if ('probs_hs' in locals() and t < len(probs_hs)) else pred_hs
            p_palm, palm_sim = self.classify_vector(frame_palm_vectors[t], PALM_ORI_DIRECTIONS) if t < len(frame_palm_vectors) else (pred_palm, 1.0)
            p_ext, ext_sim = self.classify_vector(frame_ext_vectors[t], EXT_FINGER_DIRECTIONS) if t < len(frame_ext_vectors) else (pred_ext, 1.0)
            loc_t = frame_loc_data[t][0] if t < len(frame_loc_data) else "hamneutralspace"
            vel_t = float(norm_vel[t]) if ('norm_vel' in locals() and t < len(norm_vel)) else 0.0
            elev_t = float(elevations[t]) if ('elevations' in locals() and t < len(elevations)) else 0.0
            score_t = elev_t - 1.2 * vel_t
            
            frame_diagnostics.append({
                "frame": t + 1,
                "elevation": round(elev_t, 3),
                "velocity": round(vel_t, 3),
                "score": round(score_t, 3),
                "handshape": p_hs,
                "ext_finger": p_ext,
                "palm_ori": p_palm,
                "location": loc_t,
                "is_apex": bool(t == apex_idx)
            })

        # Top-3 Handshapes at Apex
        top3_hs = []
        if 'weighted_probs' in locals():
            top3_hs_indices = np.argsort(weighted_probs)[::-1][:3]
            top3_hs = [(self.hs_classes[i], float(weighted_probs[i])) for i in top3_hs_indices]

        # Top-3 Movement Directions
        top3_mv = []
        if 'probs_mv' in locals() and probs_mv is not None:
            top3_mv_indices = np.argsort(probs_mv)[::-1][:3]
            top3_mv = [(self.mv_classes[i], float(probs_mv[i])) for i in top3_mv_indices]
        else:
            top3_mv = [(pred_mv or "hamnomotion", 1.0)]

        explainability = {
            "apex_idx": int(apex_idx),
            "apex_frame": int(apex_idx) + 1,
            "total_frames": int(T),
            "apex_elevation": round(float(elevations[apex_idx]), 3) if 'elevations' in locals() else 0.0,
            "apex_velocity": round(float(norm_vel[apex_idx]), 3) if 'norm_vel' in locals() else 0.0,
            "top3_handshape": top3_hs,
            "top3_movement": top3_mv,
            "mean_palm_vec": [round(float(x), 3) for x in mean_palm_vec] if 'mean_palm_vec' in locals() else [],
            "mean_ext_vec": [round(float(x), 3) for x in mean_ext_vec] if 'mean_ext_vec' in locals() else [],
            "pred_palm": pred_palm,
            "pred_ext": pred_ext,
            "location": final_loc,
            "top3_location": top3_loc if top3_loc else [(final_loc, 1.0)],
            "relator": final_rel,
            "has_touch": has_touch,
            "movement": pred_mv,
            "arc": arc_token,
            "has_replace": has_replace,
            "symmetry": symmetry_type,
            "total_path_2d": round(float(total_path_2d), 3) if 'total_path_2d' in locals() else 0.0,
            "displacement_2d": [round(float(dx_2d), 3), round(float(dy_2d), 3)] if 'dx_2d' in locals() else [0.0, 0.0]
        }

        return {
            "handshape": pred_hs,
            "modifiers": hs_modifiers,
            "extended_finger": pred_ext,
            "palm_orientation": pred_palm,
            "location": final_loc,
            "relator": final_rel,
            "has_touch": has_touch,
            "movement": pred_mv if pred_mv else "hamnomotion",
            "arc": arc_token,
            "has_replace": has_replace,
            "symmetry": symmetry_type,
            "hamnosys": hns_str,
            "sigml_xml": sigml_xml,
            "gsigml_xml": gsigml_xml,
            "is_valid_xml": is_valid_xml,
            "apex_frame": int(apex_idx),
            "total_frames": int(T),
            "frame_diagnostics": frame_diagnostics,
            "explainability": explainability
        }

if __name__ == "__main__":
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Run Upgraded Local HaMeR 3D Complete Hybrid Pipeline.")
    parser.add_argument("video", nargs="?", help="Path to input video file")
    parser.add_argument("--output", "-o", default=None, help="Path to save output SiGML XML file")

    args = parser.parse_args()
    video_path = args.video

    if not video_path:
        print("\nUsage: python local_hamer_pipeline.py <path_to_video> [--output output.sigml]\n")
        sys.exit(1)

    if not os.path.exists(video_path):
        print(f"Error: Video file not found: {video_path}")
        sys.exit(1)

    print("\n" + "=" * 68)
    print("      UPGRADED LOCAL HAMER 3D COMPLETE HYBRID PIPELINE (V8)      ")
    print("=" * 68)
    print(f"Input Video: {video_path}")

    pipeline = LocalHaMeRPipeline()
    print("\nProcessing video frames with expanded phonology and XML validation...")
    res = pipeline.process_video(video_path)

    out_sigml_path = args.output if args.output else os.path.join(ROOT_DIR, f"{Path(video_path).stem}_hamer_output.sigml")

    with open(out_sigml_path, "w", encoding="utf-8") as f:
        f.write(res.get("gsigml_xml") or res["sigml_xml"])

    print("\n" + "=" * 68)
    print("                    PREDICTION RESULTS                              ")
    print("=" * 68)
    print(f"  Dual-Hand Symmetry:          {res['symmetry']}")
    print(f"  Handshape (Apex):            {res['handshape']}")
    print(f"  Handshape Modifiers:         {res['modifiers']}")
    print(f"  Extended Finger Direction:   {res['extended_finger']}")
    print(f"  Palm Orientation (3D Normal):{res['palm_orientation']}")
    print(f"  Anatomical Location:         {res['location']}")
    print(f"  Spatial Relator:             {res['relator']}")
    print(f"  Contact State:               {'hamtouch' if res['has_touch'] else 'none'}")
    print(f"  Movement Trajectory:         {res['movement']}")
    print(f"  Arc / Curvature:             {res['arc']}")
    print(f"  Mid-Flight Replacement:      {res['has_replace']}")
    print(f"  Stroke Apex Keyframe:        Frame {res['apex_frame']} of {res['total_frames']}")
    print(f"  SiGML Valid XML:             {res['is_valid_xml']}")
    print("-" * 68)
    print(f"  Complete HamNoSys String:    {res['hamnosys']}")
    print(f"  Saved SiGML XML to:          {out_sigml_path}")
    print("=" * 68 + "\n")
