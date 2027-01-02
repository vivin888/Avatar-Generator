"""
Standalone V7 Handshape Predictor (128-D Skeletal Hand-ResNet + Geometric Modifiers).

Extracted from Active_Hybrid_Pipeline (76.9% verified accuracy on DGS).
Completely independent of the Palm Orientation module.

Usage (CLI):
    python handshape/predict_handshape_v7.py path/to/video.mp4

Usage (Python API):
    from handshape.predict_handshape_v7 import HandshapeV7Predictor
    predictor = HandshapeV7Predictor()
    res = predictor.predict_video("path/to/video.mp4")
    print(res["handshape"], res["modifiers"])
"""
import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import mediapipe as mp
import numpy as np
import torch
import torch.nn as nn
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision


class ResidualBlock_V7(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.ln1 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = x
        x = torch.nn.functional.mish(self.ln1(self.fc1(x)))
        x = self.drop(x)
        x = self.ln2(self.fc2(x))
        return torch.nn.functional.mish(x + res)


class SkeletalHandResNet_V7(nn.Module):
    def __init__(self, in_features: int = 128, hidden_dim: int = 256, num_classes: int = 12):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_features, hidden_dim), nn.LayerNorm(hidden_dim), nn.Mish())
        self.b1 = ResidualBlock_V7(hidden_dim, 0.20)
        self.b2 = ResidualBlock_V7(hidden_dim, 0.20)
        self.b3 = ResidualBlock_V7(hidden_dim, 0.20)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 128), nn.LayerNorm(128), nn.Mish(),
            nn.Dropout(0.25), nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.b3(self.b2(self.b1(self.proj(x)))))


def extract_128d_features(kps_3d: np.ndarray, hand_pose: Optional[np.ndarray] = None) -> np.ndarray:
    """Computes 128-D rotation-invariant local-coordinate hand features (V7)."""
    if hand_pose is None:
        hand_pose = np.zeros((16, 3, 3), dtype=np.float32)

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
    f_kps = local_kps.flatten()  # 63-D

    chains = [
        [0, 1, 2, 3, 4],
        [0, 5, 6, 7, 8],
        [0, 9, 10, 11, 12],
        [0, 13, 14, 15, 16],
        [0, 17, 18, 19, 20],
    ]
    angles_15 = []
    for c in chains:
        for j in range(len(c) - 2):
            v1 = local_kps[c[j + 1]] - local_kps[c[j]]
            v2 = local_kps[c[j + 2]] - local_kps[c[j + 1]]
            cos_a = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
            angles_15.append(np.clip(cos_a, -1.0, 1.0))
    f_angles = np.array(angles_15, dtype=np.float32)  # 15-D

    mcp_tips = [
        local_kps[8] - local_kps[5],
        local_kps[12] - local_kps[9],
        local_kps[16] - local_kps[13],
        local_kps[20] - local_kps[17],
    ]
    spreads_4 = []
    for i in range(3):
        cos_s = np.dot(mcp_tips[i], mcp_tips[i + 1]) / (np.linalg.norm(mcp_tips[i]) * np.linalg.norm(mcp_tips[i + 1]) + 1e-8)
        spreads_4.append(np.clip(cos_s, -1.0, 1.0))
    thumb_ray = local_kps[4] - local_kps[1]
    cos_t = np.dot(thumb_ray, mcp_tips[0]) / (np.linalg.norm(thumb_ray) * np.linalg.norm(mcp_tips[0]) + 1e-8)
    spreads_4.append(np.clip(cos_t, -1.0, 1.0))
    f_spreads = np.array(spreads_4, dtype=np.float32)  # 4-D

    thumb_tip = local_kps[4]
    f_pinch = np.array([np.linalg.norm(thumb_tip - local_kps[idx]) for idx in (4, 8, 12, 16, 20)], dtype=np.float32)  # 5-D
    f_mano = hand_pose.reshape(-1)[:41].astype(np.float32)  # 41-D
    return np.concatenate([f_kps, f_angles, f_spreads, f_pinch, f_mano]).astype(np.float32)


def compute_finger_modifiers(kps_3d: np.ndarray, base_hs: str) -> List[str]:
    """
    Geometric thumb configuration and per-joint finger bend modifiers matching CWASA h2s.xsl:
      - hamfingerstraightmod -> mainbend="bent"      (400: MCP bent, PIP & DIP straight)
      - hamfingerbendmod     -> mainbend="round"     (222: gentle overall curl across joints)
      - hamfingerhookmod     -> mainbend="hooked"    (044: MCP straight, PIP & DIP sharply bent)
      - hamdoublebent        -> mainbend="dblbent"   (440: MCP & PIP bent, DIP straight)
      - hamdoublehooked      -> mainbend="dblhooked" (444: MCP, PIP & DIP all sharply bent)
    Straight fingers (all joints ~0 deg) emit NO bend modifier.
    """
    p0 = kps_3d[0]
    mods: List[str] = []

    def _vcos(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6))

    # Per-joint flexion for index (5-6-7-8) and middle (9-10-11-12) fingers
    mcp_idx = _vcos(kps_3d[5] - p0, kps_3d[6] - kps_3d[5])
    pip_idx = _vcos(kps_3d[6] - kps_3d[5], kps_3d[7] - kps_3d[6])
    dip_idx = _vcos(kps_3d[7] - kps_3d[6], kps_3d[8] - kps_3d[7])

    mcp_mid = _vcos(kps_3d[9] - p0, kps_3d[10] - kps_3d[9])
    pip_mid = _vcos(kps_3d[10] - kps_3d[9], kps_3d[11] - kps_3d[10])
    dip_mid = _vcos(kps_3d[11] - kps_3d[10], kps_3d[12] - kps_3d[11])

    avg_mcp = 0.5 * (mcp_idx + mcp_mid)
    avg_pip = 0.5 * (pip_idx + pip_mid)
    avg_dip = 0.5 * (dip_idx + dip_mid)

    if base_hs != "hamfist":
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

    hand_scale = np.linalg.norm(kps_3d[9] - p0) + 1e-6
    d_thumb_palm = np.linalg.norm(kps_3d[4] - kps_3d[9]) / hand_scale
    d_thumb_index = np.linalg.norm(kps_3d[4] - kps_3d[5]) / hand_scale
    if d_thumb_palm < 0.45 or (base_hs == "hamfist" and d_thumb_index < 0.55):
        mods.append("hamthumbacrossmod")
    elif d_thumb_index > 0.72:
        mods.append("hamthumboutmod")
    return mods


class HandshapeV7Predictor:
    def __init__(self, weights_dir: Optional[Path] = None, device: Optional[str] = None):
        self.weights_dir = Path(weights_dir) if weights_dir else (Path(__file__).resolve().parent / "weights")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        with open(self.weights_dir / "v7_encoders.json", encoding="utf-8") as f:
            enc = json.load(f)
        self.hs_classes: List[str] = enc["handshape_classes"]

        self.model = SkeletalHandResNet_V7(in_features=128, hidden_dim=256, num_classes=len(self.hs_classes)).to(self.device)
        state = torch.load(str(self.weights_dir / "v7_dgs_handshape_resnet.pth"), map_location=self.device, weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
        self.landmarker = None

    def _get_landmarker(self):
        if self.landmarker is None:
            opts = mp_vision.HandLandmarkerOptions(
                base_options=mp_python.BaseOptions(
                    model_asset_buffer=(self.weights_dir / "hand_landmarker.task").read_bytes()
                ),
                num_hands=2,
                min_hand_detection_confidence=0.35,
                min_hand_presence_confidence=0.35,
            )
            self.landmarker = mp_vision.HandLandmarker.create_from_options(opts)
        return self.landmarker

    def predict_from_hamer(
        self,
        kps_3d_seq: np.ndarray,
        hand_pose_seq: np.ndarray,
        wrist_2d_seq: Optional[np.ndarray] = None,
    ) -> Dict:
        """
        High-accuracy V7 inference using true HaMeR 3D MANO keypoints (T, 21, 3)
        and MANO hand_pose rotation matrices (T, 15, 3, 3) — exact match to
        Active_Hybrid_Pipeline/pipeline_engine/local_hamer_pipeline.py (76.9% DGS).
        """
        T = len(kps_3d_seq)
        if T == 0:
            return {"handshape": "hamflathand", "modifiers": [], "confidence": 0.0, "top3": ["hamflathand"], "source": "hamer_3d"}

        feats_128 = [
            extract_128d_features(kps_3d_seq[t].astype(np.float32), hand_pose_seq[t].astype(np.float32))
            for t in range(T)
        ]
        wrist_3d_list = [kps_3d_seq[t, 0].astype(np.float32) for t in range(T)]
        vels = [0.0] + [float(np.linalg.norm(wrist_3d_list[t] - wrist_3d_list[t - 1])) for t in range(1, T)]
        norm_vel = np.array(vels, dtype=np.float32) / (max(vels) + 1e-6)
        if wrist_2d_seq is not None and len(wrist_2d_seq) == T:
            elevs = np.array([1.0 - float(pt[1]) for pt in wrist_2d_seq], dtype=np.float32)
        else:
            elevs = np.array([-float(kps_3d_seq[t, 0, 1]) for t in range(T)], dtype=np.float32)

        s_idx = max(0, int(T * 0.10))
        e_idx = min(T, max(s_idx + 1, int(T * 0.90)))
        apex_idx = s_idx + int(np.argmax(elevs[s_idx:e_idx] - 1.2 * norm_vel[s_idx:e_idx]))

        w = np.exp(-0.5 * ((np.arange(T) - apex_idx) / 3.0) ** 2)
        w /= w.sum() + 1e-6

        with torch.no_grad():
            x = torch.from_numpy(np.stack(feats_128, axis=0)).to(self.device)
            probs = torch.softmax(self.model(x), dim=1).cpu().numpy()
        w_probs = (probs * w[:, None]).sum(axis=0)
        order = np.argsort(-w_probs)
        pred_hs = self.hs_classes[int(order[0])]
        mods = compute_finger_modifiers(kps_3d_seq[apex_idx].astype(np.float32), pred_hs)

        return {
            "handshape": pred_hs,
            "modifiers": mods,
            "confidence": round(float(w_probs[int(order[0])]), 4),
            "top3": [self.hs_classes[int(i)] for i in order[:3]],
            "probabilities": {self.hs_classes[i]: round(float(w_probs[i]), 4) for i in range(len(self.hs_classes))},
            "source": "hamer_3d",
        }

    def predict_video(self, video_path: str, max_frames: int = 32) -> Dict:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        landmarker = self._get_landmarker()
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        step = max(1, total // max_frames) if total > max_frames else 1

        feats_128, kps_list, wrist_3d_list, wrist_2d_list = [], [], [], []
        fi = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if fi % step == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
                if res.hand_landmarks:
                    best_i = min(range(len(res.hand_landmarks)), key=lambda i: res.hand_landmarks[i][0].y)
                    lms = res.hand_world_landmarks[best_i] if res.hand_world_landmarks else res.hand_landmarks[best_i]
                    kps_3d = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
                    feats_128.append(extract_128d_features(kps_3d))
                    kps_list.append(kps_3d)
                    wrist_3d_list.append(kps_3d[0])
                    wrist_2d_list.append((res.hand_landmarks[best_i][0].x, res.hand_landmarks[best_i][0].y))
            fi += 1
        cap.release()

        if not feats_128:
            return {"handshape": "hamflathand", "modifiers": [], "confidence": 0.0, "top3": ["hamflathand"]}

        T = len(feats_128)
        vels = [0.0] + [float(np.linalg.norm(wrist_3d_list[t] - wrist_3d_list[t - 1])) for t in range(1, T)]
        norm_vel = np.array(vels, dtype=np.float32) / (max(vels) + 1e-6)
        elevs = np.array([1.0 - pt[1] for pt in wrist_2d_list], dtype=np.float32)

        s_idx = max(0, int(T * 0.10))
        e_idx = min(T, max(s_idx + 1, int(T * 0.90)))
        apex_idx = s_idx + int(np.argmax(elevs[s_idx:e_idx] - 1.2 * norm_vel[s_idx:e_idx]))

        w = np.exp(-0.5 * ((np.arange(T) - apex_idx) / 3.0) ** 2)
        w /= w.sum() + 1e-6

        with torch.no_grad():
            x = torch.from_numpy(np.stack(feats_128, axis=0)).to(self.device)
            probs = torch.softmax(self.model(x), dim=1).cpu().numpy()
        w_probs = (probs * w[:, None]).sum(axis=0)
        order = np.argsort(-w_probs)
        pred_hs = self.hs_classes[int(order[0])]
        mods = compute_finger_modifiers(kps_list[apex_idx], pred_hs)

        return {
            "handshape": pred_hs,
            "modifiers": mods,
            "confidence": round(float(w_probs[int(order[0])]), 4),
            "top3": [self.hs_classes[int(i)] for i in order[:3]],
            "probabilities": {self.hs_classes[i]: round(float(w_probs[i]), 4) for i in range(len(self.hs_classes))},
        }


def main():
    ap = argparse.ArgumentParser(description="Standalone V7 Handshape Predictor")
    ap.add_argument("video", help="Path to input sign video (.mp4)")
    args = ap.parse_args()
    pred = HandshapeV7Predictor()
    print(json.dumps(pred.predict_video(args.video), indent=2))


if __name__ == "__main__":
    main()
