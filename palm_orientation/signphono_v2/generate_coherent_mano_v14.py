"""
Coherent 3D-MANO Photorealistic RGB + 3D Synthetic Hand Generator (v14).

Zero-Shortcut Breakthrough:
  - Takes REAL human signing handshapes (`hand_pose90` from clean `train` clips only!)
  - Places them onto the real `MANO_RIGHT.pkl` 3D mesh and rotates the ENTIRE 3D mesh to exact
    HamNoSys 4.0 `(EFD, Palm)` target orientations across ALL 8 palm tags (heavy focus on rare
    `ur`, `r`, `dr`, `ul`, `dl` + balanced anchors for `l`, `d`, `u` so the visual network CANNOT
    use "synthetic appearance" as a shortcut for rare tags!).
  - Renders 8-frame `128x128` RGB hand crops via `pyrender` (natural skin tones, varied studio
    lighting & backgrounds, subtle temporal hand sway) AND computes the EXACT matching 3D MANO
    21 keypoints, `palm_n6`, `palm_n5`, `f_axis`, `f_ext`, `global_rot6` from the SAME 3D mesh!
"""
import inspect
import json
import math
import os
import random
import sys
import time
import warnings
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np

warnings.filterwarnings("ignore")
if not hasattr(inspect, "getargspec"):
    inspect.getargspec = inspect.getfullargspec
for attr, val in [("bool", bool), ("int", int), ("float", float),
                  ("complex", complex), ("object", object), ("unicode", str), ("str", str)]:
    if not hasattr(np, attr):
        setattr(np, attr, val)

import pyrender
import smplx
import torch
import trimesh

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from signphono_v2.extract_rgb_crops import _encode_jpeg
from signphono_v2.hamnosys_geometry import (
    EFD_TAGS,
    PALM_TAGS,
    PALM_TARGET_DEG,
    PALM_TO_IDX,
    circ_diff_deg,
    compute_palm_normal_svd,
    efd_tag_to_vec,
    hamnosys_euler_basis_safe,
    hamnosys_euler_roll_safe_deg,
)
from signphono_v2.stage2_hamer_gpu import _compute_finger_axes, _rotmat_to_6d

MANO_PATH = ROOT / "hamer" / "_DATA" / "data" / "mano" / "MANO_RIGHT.pkl"
OUT_MM = ROOT / "signphono_v2" / "cache_mano_synth_v14"
OUT_RGB = ROOT / "signphono_v2" / "cache_rgb_mano_synth_v14"
OUT_MAN = ROOT / "signphono_v2" / "mano_synth_v14_manifest.json"

# Standard MANO 16 joints -> OpenPose/HaMeR 21 keypoints mapping
# MANO joints: 0:wrist, 1-3:index, 4-6:middle, 7-9:pinky, 10-12:ring, 13-15:thumb
# Fingertip vertex indices on MANO_RIGHT (778 verts):
#   thumb=744, index=320, middle=443, ring=555, pinky=672
TIP_VERTS = [744, 320, 443, 555, 672]

# Realistic per-tag EFD distributions (heavy coverage of hard combinations like il+r, ul+dr, ur+ur!)
TAG_EFD_POOL = {
    "hampalmur": ["hamextfingeru", "hamextfingerul", "hamextfingerur", "hamextfingeruo", "hamextfingero", "hamextfingerol", "hamextfingerl", "hamextfingeril"],
    "hampalmr":  ["hamextfingeril", "hamextfingeril", "hamextfingeril", "hamextfingeru", "hamextfingerul", "hamextfingerl", "hamextfingerol", "hamextfingero", "hamextfingeruo", "hamextfingeri"],
    "hampalmdr": ["hamextfingerul", "hamextfingerul", "hamextfingeril", "hamextfingerol", "hamextfingeru", "hamextfingero", "hamextfingeruo", "hamextfingerl"],
    "hampalmul": ["hamextfingeru", "hamextfingerol", "hamextfingero", "hamextfingeruo", "hamextfingerul", "hamextfingerl"],
    "hampalmdl": ["hamextfingeru", "hamextfingerul", "hamextfingerol", "hamextfingeruo", "hamextfingero", "hamextfingerl"],
    "hampalmu":  ["hamextfingeru", "hamextfingero", "hamextfingerol", "hamextfingeruo", "hamextfingerul", "hamextfingerl"],
    "hampalml":  ["hamextfingeru", "hamextfingerul", "hamextfingerl", "hamextfingerol", "hamextfingero", "hamextfingeruo"],
    "hampalmd":  ["hamextfingero", "hamextfingerol", "hamextfingeru", "hamextfingerul", "hamextfingerl", "hamextfingeruo"],
}

# Balanced counts: strong boost on rare tags + solid anchors on common tags (ZERO synthetic shortcut!)
TAG_COUNTS = {
    "hampalmur": 160,
    "hampalmr":  180,
    "hampalmdr": 140,
    "hampalmul": 100,
    "hampalmdl": 100,
    "hampalmu":   80,
    "hampalml":   60,
    "hampalmd":   60,
}

SKIN_TONES = [
    [235, 195, 168], [220, 174, 142], [202, 152, 120],
    [178, 126, 94],  [145, 98, 72],   [242, 206, 185],
    [212, 165, 134], [190, 140, 108],
]
BG_COLORS = [
    [0.25, 0.28, 0.32], [0.55, 0.56, 0.58], [0.78, 0.78, 0.76],
    [0.35, 0.42, 0.52], [0.22, 0.22, 0.25], [0.65, 0.62, 0.58],
    [0.18, 0.36, 0.28], [0.46, 0.48, 0.50],
]


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


def rot6d_to_rotmat(r6: np.ndarray) -> np.ndarray:
    a1 = _unit(r6[:3])
    a2 = r6[3:6] - float(np.dot(a1, r6[3:6])) * a1
    a2 = _unit(a2)
    a3 = np.cross(a1, a2)
    return np.stack([a1, a2, a3], axis=-1).astype(np.float32)


def rotmat_to_aa(R: np.ndarray) -> np.ndarray:
    aa, _ = cv2.Rodrigues(R.astype(np.float64))
    return aa.reshape(3).astype(np.float32)


def mano_to_21kps(joints16: np.ndarray, verts778: np.ndarray) -> np.ndarray:
    """Assemble 21 HaMeR/OpenPose keypoints from MANO 16 joints + 5 fingertip vertices."""
    j = joints16
    tips = verts778[TIP_VERTS]
    kps = np.zeros((21, 3), dtype=np.float32)
    kps[0] = j[0]
    # Thumb: 13, 14, 15, tip0
    kps[1:4] = j[13:16]; kps[4] = tips[0]
    # Index: 1, 2, 3, tip1
    kps[5:8] = j[1:4];   kps[8] = tips[1]
    # Middle: 4, 5, 6, tip2
    kps[9:12] = j[4:7];  kps[12] = tips[2]
    # Ring: 10, 11, 12, tip3
    kps[13:16] = j[10:13]; kps[16] = tips[3]
    # Pinky: 7, 8, 9, tip4
    kps[17:20] = j[7:10];  kps[20] = tips[4]
    return kps


def build_target_rotation(f_loc: np.ndarray, n_loc: np.ndarray, f_tgt: np.ndarray, n_tgt: np.ndarray) -> np.ndarray:
    """Compute exact SO(3) matrix R mapping orthonormal frame (f_loc, n_loc) -> (f_tgt, n_tgt)."""
    f1 = _unit(f_loc)
    n1 = _unit(n_loc - float(np.dot(n_loc, f1)) * f1)
    b1 = np.cross(f1, n1)
    B_loc = np.stack([f1, n1, b1], axis=1)

    f2 = _unit(f_tgt)
    n2 = _unit(n_tgt - float(np.dot(n_tgt, f2)) * f2)
    b2 = np.cross(f2, n2)
    B_tgt = np.stack([f2, n2, b2], axis=1)
    return (B_tgt @ B_loc.T).astype(np.float32)


def sample_real_hand_poses(max_poses: int = 350) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Sample real human signing `hand_pose90` from clean `train` clips ONLY (zero leakage!)."""
    master = json.loads((ROOT / "signphono_v2" / "master_manifest.json").read_text(encoding="utf-8"))
    mm_dir = ROOT / "signphono_v2" / "cache_multimodal"
    cands = [x["cache_key"] for x in master if x["split"] == "train" and not x.get("is_mirrored_nondom")]
    random.shuffle(cands)
    poses = []
    for k in cands:
        p = mm_dir / f"{k}.npz"
        if not p.exists():
            continue
        try:
            z = np.load(str(p))
            hp = z["hand_pose90"].astype(np.float32)
            if len(hp) < 3:
                continue
            mid = hp[len(hp) // 2]  # (90,) = 15 x 6
            aas = []
            for ji in range(15):
                R = rot6d_to_rotmat(mid[ji * 6:(ji + 1) * 6])
                aas.append(rotmat_to_aa(R))
            poses.append((np.concatenate(aas, axis=0), mid))
            if len(poses) >= max_poses:
                break
        except Exception:
            continue
    return poses


def main():
    t0 = time.time()
    random.seed(42)
    np.random.seed(42)
    OUT_MM.mkdir(parents=True, exist_ok=True)
    OUT_RGB.mkdir(parents=True, exist_ok=True)

    print("[MANO Synth v14] Sampling real human handshapes from clean train split...", flush=True)
    pose_pool = sample_real_hand_poses(350)
    print(f"  Loaded {len(pose_pool)} real human signing handshapes.", flush=True)

    mano = smplx.MANO(model_path=str(MANO_PATH), is_rhand=True, use_pca=False, flat_hand_mean=True)
    faces = mano.faces.copy()
    renderer = pyrender.OffscreenRenderer(128, 128)

    # HaMeR camera coords -> OpenGL camera coords: (x, -y, -z)
    R_cam_to_gl = np.diag([1.0, -1.0, -1.0]).astype(np.float32)
    T = 8
    manifest = []
    ok_total = 0

    for tag in PALM_TAGS:
        n_want = TAG_COUNTS[tag]
        tgt_deg = float(PALM_TARGET_DEG[PALM_TO_IDX[tag]])
        efd_pool = TAG_EFD_POOL[tag]
        made = 0
        attempts = 0

        while made < n_want and attempts < n_want * 3:
            attempts += 1
            efd = random.choice(efd_pool)
            aa45, hp90 = random.choice(pose_pool)
            betas = np.random.normal(0.0, 0.55, size=(1, 10)).astype(np.float32)

            with torch.no_grad():
                out = mano(
                    betas=torch.from_numpy(betas),
                    hand_pose=torch.from_numpy(aa45[None, :]),
                    global_orient=torch.zeros((1, 3), dtype=torch.float32),
                )
            v0 = out.vertices[0].numpy().astype(np.float32)
            j0 = out.joints[0].numpy().astype(np.float32)
            # Center around hand centroid
            ctr = v0.mean(axis=0, keepdims=True)
            v0 = v0 - ctr
            j0 = j0 - ctr

            kps0 = mano_to_21kps(j0, v0)
            n_loc = compute_palm_normal_svd(kps0, True, False)
            f_loc, _ = _compute_finger_axes(kps0)
            if np.linalg.norm(n_loc) < 0.5 or np.linalg.norm(f_loc) < 0.5:
                continue

            # Target EFD with slight natural ±6 deg jitter
            f_base = efd_tag_to_vec(efd)
            jit_f = np.random.normal(0.0, 0.08, size=3).astype(np.float32)
            f_tgt = _unit(f_base + jit_f)
            u_ax, l_ax = hamnosys_euler_basis_safe(f_tgt)

            # Target palm angle with natural ±8 deg jitter
            ang_deg = tgt_deg + random.uniform(-8.0, 8.0)
            ang_rad = math.radians(ang_deg)
            n_tgt = _unit(math.cos(ang_rad) * l_ax + math.sin(ang_rad) * u_ax)

            R_base = build_target_rotation(f_loc, n_loc, f_tgt, n_tgt)

            # Verify exact HamNoSys Euler angle on base pose!
            kps_chk = (kps0 @ R_base.T)
            n6_chk = compute_palm_normal_svd(kps_chk, True, False)
            fa_chk, _ = _compute_finger_axes(kps_chk)
            roll_chk = hamnosys_euler_roll_safe_deg(n6_chk, fa_chk)
            if abs(circ_diff_deg(roll_chk, tgt_deg)) > 15.0:
                continue

            # Render 8 coherent frames with subtle natural temporal sway
            skin = np.array(random.choice(SKIN_TONES), dtype=np.float32) + np.random.uniform(-10, 10, size=3)
            skin = np.clip(skin, 60, 250).astype(np.uint8)
            bg = np.clip(np.array(random.choice(BG_COLORS), dtype=np.float32) + np.random.uniform(-0.06, 0.06, size=3), 0.08, 0.92)
            cam_dist = random.uniform(0.30, 0.37)
            light_int = random.uniform(2.0, 3.6)
            light_yaw = random.uniform(-0.6, 0.6)
            light_pitch = random.uniform(-0.4, 0.5)

            kps_seq = np.zeros((T, 21, 3), np.float32)
            n6_seq = np.zeros((T, 3), np.float32)
            n5_seq = np.zeros((T, 3), np.float32)
            fa_seq = np.zeros((T, 3), np.float32)
            fe_seq = np.zeros((T, 3), np.float32)
            go_seq = np.zeros((T, 6), np.float32)
            hp_seq = np.repeat(hp90[None, :], T, axis=0).astype(np.float32)
            jpegs = []

            sway_axis = _unit(np.random.normal(0.0, 1.0, size=3).astype(np.float32))
            for t in range(T):
                sway_rad = math.radians(2.5 * math.sin(2.0 * math.pi * t / T))
                R_sway, _ = cv2.Rodrigues((sway_axis * sway_rad).astype(np.float64))
                R_t = (R_sway.astype(np.float32) @ R_base).astype(np.float32)

                v_t = (v0 @ R_t.T)
                j_t = (j0 @ R_t.T)
                kps_t = mano_to_21kps(j_t, v_t)
                kps_seq[t] = kps_t
                n6_seq[t] = compute_palm_normal_svd(kps_t, True, False)
                n5_seq[t] = compute_palm_normal_svd(kps_t, True, True)
                fa_seq[t], fe_seq[t] = _compute_finger_axes(kps_t)
                go_seq[t] = _rotmat_to_6d(R_t)

                # Render in OpenGL coords
                v_gl = (v_t @ R_cam_to_gl.T)
                mesh = trimesh.Trimesh(vertices=v_gl, faces=faces, process=False)
                vcols = np.tile(np.array([skin[0], skin[1], skin[2], 255], dtype=np.uint8), (len(v_gl), 1))
                mesh.visual.vertex_colors = vcols

                scene = pyrender.Scene(bg_color=[float(bg[0]), float(bg[1]), float(bg[2]), 1.0],
                                       ambient_light=[0.35, 0.35, 0.35])
                scene.add(pyrender.Mesh.from_trimesh(mesh, smooth=True))
                cam = pyrender.PerspectiveCamera(yfov=math.pi / 4.2)
                cpose = np.eye(4, dtype=np.float32)
                cpose[0, 3] = random.uniform(-0.012, 0.012)
                cpose[1, 3] = random.uniform(-0.012, 0.012)
                cpose[2, 3] = cam_dist
                scene.add(cam, pose=cpose)
                lpose = np.eye(4, dtype=np.float32)
                Rl, _ = cv2.Rodrigues(np.array([light_pitch, light_yaw, 0.0], dtype=np.float64))
                lpose[:3, :3] = Rl.astype(np.float32)
                lpose[2, 3] = cam_dist
                scene.add(pyrender.DirectionalLight(color=[1.0, 0.98, 0.95], intensity=light_int), pose=lpose)
                color_rgb, _ = renderer.render(scene)
                # Convert RGB -> BGR for OpenCV jpeg encoder
                bgr = color_rgb[:, :, ::-1].copy()
                jpegs.append(_encode_jpeg(bgr, quality=85))

            cid = f"mano_v14_{tag}_{made:04d}"
            np.savez_compressed(
                str(OUT_MM / f"{cid}.npz"),
                vit_feat=np.zeros((T, 1280), np.float16),  # Not used for synthetic; Vision3D uses real RGB + 3D!
                global_rot6=go_seq.astype(np.float16),
                hand_pose90=hp_seq.astype(np.float16),
                kps_3d=kps_seq.astype(np.float16),
                palm_n6=n6_seq.astype(np.float16),
                palm_n5=n5_seq.astype(np.float16),
                f_axis=fa_seq.astype(np.float16),
                f_ext=fe_seq.astype(np.float16),
                pose_body=np.zeros((T, 36), np.float16),
                aux=np.ones((T, 8), np.float16) * 0.5,
                frames=np.arange(T, dtype=np.int32),
                meta=np.zeros(15, np.float16),
            )
            np.savez(
                str(OUT_RGB / f"{cid}.npz"),
                hand_blob=np.concatenate(jpegs),
                hand_lens=np.asarray([len(b) for b in jpegs], dtype=np.int32),
                hand_pos=np.arange(T, dtype=np.int16),
            )
            manifest.append({
                "cache_key": cid,
                "lang": "SYNTH_MANO",
                "source": "MANO_Coherent_v14",
                "split": "train_synth_mano",
                "palm_seq": [tag],
                "efd_seq": [efd],
            })
            made += 1
            ok_total += 1

        print(f"  [{tag:10s}] generated {made}/{n_want} coherent RGB+3D clips ({time.time()-t0:.1f}s)", flush=True)

    renderer.delete()
    OUT_MAN.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[MANO Synth v14 COMPLETE in {time.time()-t0:.1f}s] Total={ok_total} clips!", flush=True)


if __name__ == "__main__":
    main()
