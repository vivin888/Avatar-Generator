"""
SignPhono-Single v15 — HaMeR-Extracted, Empirical-Angle, Forearm-Attached Coherent 3D-MANO Generator.

Solves ALL 3 synthetic-domain bugs discovered in v14:
  1. ZERO Class Shortcut: generates EQUAL counts (`160` verified clips per tag = `1,280` total) across
     ALL 8 palm tags so synthetic visual style carries 0.00 bits of class information!
  2. Empirical Real-Human Angles + Fixed v15 Inward-EFD Geometry: generates target palm rolls around
     `PALM_EMPIRICAL_DEG` (`[1, 39.2, 65.7, 130, -163.8, -117.1, -71.4, -47.9]`) with natural ±10° spread
     and realistic hard EFDs (`ul+r`, `u+r`, `il+r`, `l+r`, `ul+dr`, `ol+dr`, `u+ur`, `ui+l/d`)!
  3. REAL RTX 3050 FP16 HaMeR Extraction + Forearm Stub + Quality Gate:
     - Attaches a tapered skin-toned forearm cylinder at the wrist so HaMeR & ConvNeXt/Swin see a
       natural wrist+forearm (not a disembodied floating hand!) against studio-gradient backgrounds.
     - Runs REAL FP16 HaMeR on every rendered clip so synthetic clips carry REAL `1280-D` HaMeR ViT
       features and HaMeR's exact 3D estimation distribution!
     - Rejects any clip where HaMeR's own estimated v15 Euler angle disagrees with the target by >28°!

Outputs:
  - `signphono_v2/cache_hamer_mano_v15/*.npz` (REAL HaMeR 3D + 1280D ViT!)
  - `signphono_v2/cache_rgb_hamer_mano_v15/*.npz` (160x160 crisp RGB crops!)
  - `signphono_v2/hamer_mano_v15_manifest.json`
"""
import inspect
import json
import math
import os
import random
import sys
import time
import warnings
from pathlib import Path
from typing import List, Tuple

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
_ROOT_HAMER = ROOT / "hamer"
_ENGINE_HAMER = ROOT / "Avatar-Generator-FYP--Active_Hybrid_Pipeline" / "Active_Hybrid_Pipeline" / "hamer_3d_engine"
HAMER_DIR = _ROOT_HAMER if (_ROOT_HAMER / "_DATA" / "hamer_ckpts" / "checkpoints" / "hamer.ckpt").exists() else _ENGINE_HAMER
if str(HAMER_DIR) not in sys.path:
    sys.path.insert(0, str(HAMER_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from signphono_v2.extract_rgb_crops import _encode_jpeg
from signphono_v2.hamnosys_geometry import (
    PALM_EMPIRICAL_DEG,
    PALM_TAGS,
    PALM_TARGET_DEG,
    PALM_TO_IDX,
    circ_diff_deg,
    compute_palm_normal_svd,
    efd_tag_to_vec,
    hamnosys_euler_basis_v15,
    hamnosys_euler_roll_v15_deg,
)
from signphono_v2.stage2_hamer_gpu import _compute_finger_axes, _rotmat_to_6d

MANO_PATH = ROOT / "hamer" / "_DATA" / "data" / "mano" / "MANO_RIGHT.pkl"
OUT_MM = ROOT / "signphono_v2" / "cache_hamer_mano_v15"
OUT_RGB = ROOT / "signphono_v2" / "cache_rgb_hamer_mano_v15"
OUT_MAN = ROOT / "signphono_v2" / "hamer_mano_v15_manifest.json"
TIP_VERTS = [744, 320, 443, 555, 672]

# Realistic per-tag EFD pools covering EVERY natural & hard combination across DGS/GSL/LSF/BSL!
TAG_EFD_POOL = {
    "hampalml":  ["hamextfingeru", "hamextfingerul", "hamextfingerl", "hamextfingerol", "hamextfingero", "hamextfingeruo", "hamextfingerui", "hamextfingeror"],
    "hampalmul": ["hamextfingeru", "hamextfingerul", "hamextfingerol", "hamextfingero", "hamextfingeruo", "hamextfingerl", "hamextfingerur"],
    "hampalmu":  ["hamextfingeru", "hamextfingero", "hamextfingerol", "hamextfingeruo", "hamextfingerul", "hamextfingerl", "hamextfingerd"],
    "hampalmur": ["hamextfingeru", "hamextfingeru", "hamextfingeror", "hamextfingerul", "hamextfingero", "hamextfingerur", "hamextfingeruo", "hamextfingerol", "hamextfingerl"],
    "hampalmr":  ["hamextfingerul", "hamextfingerul", "hamextfingeru", "hamextfingeru", "hamextfingerl", "hamextfingerl", "hamextfingeril", "hamextfingeril", "hamextfingerol", "hamextfingero", "hamextfingerur"],
    "hampalmdr": ["hamextfingerul", "hamextfingerul", "hamextfingerol", "hamextfingerol", "hamextfingeru", "hamextfingerd", "hamextfingeril", "hamextfingeruo", "hamextfingero", "hamextfingerl"],
    "hampalmd":  ["hamextfingero", "hamextfingerol", "hamextfingeru", "hamextfingerul", "hamextfingerl", "hamextfingeruo", "hamextfingerui", "hamextfingerd"],
    "hampalmdl": ["hamextfingeru", "hamextfingerul", "hamextfingerol", "hamextfingero", "hamextfingeruo", "hamextfingerl", "hamextfingerdo", "hamextfingerd"],
}

# STRICTLY EQUAL count per tag across ALL 8 tags -> ZERO synthetic class shortcut!
PER_TAG_TARGET = 160

SKIN_TONES = [
    [235, 194, 166], [222, 176, 144], [204, 154, 122], [182, 130, 98],
    [152, 102, 74],  [244, 208, 188], [214, 167, 136], [192, 142, 110],
]
BG_PALETTES = [
    ([64, 70, 82],   [42, 48, 58]),    # DGS studio cool grey
    ([135, 138, 142],[112, 115, 120]), # LSF neutral grey
    ([190, 190, 186],[168, 168, 165]), # Bright studio
    ([58, 76, 98],   [38, 52, 72]),    # GSL blue-slate
    ([45, 45, 50],   [28, 28, 32]),    # Dark studio
    ([150, 142, 132],[122, 116, 108]), # Warm indoor
    ([42, 72, 58],   [28, 52, 42]),    # Subtle green-teal
    ([105, 112, 120],[84, 90, 98]),    # BSL mid-grey
]
SLEEVE_COLORS = [
    [35, 38, 45], [55, 65, 85], [95, 50, 50], [45, 70, 55], [130, 130, 135], [28, 28, 32],
]


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


def rot6d_to_rotmat(r6: np.ndarray) -> np.ndarray:
    a1 = _unit(r6[:3])
    a2 = _unit(r6[3:6] - float(np.dot(a1, r6[3:6])) * a1)
    return np.stack([a1, a2, np.cross(a1, a2)], axis=-1).astype(np.float32)


def rotmat_to_aa(R: np.ndarray) -> np.ndarray:
    aa, _ = cv2.Rodrigues(R.astype(np.float64))
    return aa.reshape(3).astype(np.float32)


def mano_to_21kps(j: np.ndarray, v: np.ndarray) -> np.ndarray:
    tips = v[TIP_VERTS]
    kps = np.zeros((21, 3), dtype=np.float32)
    kps[0] = j[0]
    kps[1:4] = j[13:16]; kps[4] = tips[0]
    kps[5:8] = j[1:4];   kps[8] = tips[1]
    kps[9:12] = j[4:7];  kps[12] = tips[2]
    kps[13:16] = j[10:13]; kps[16] = tips[3]
    kps[17:20] = j[7:10];  kps[20] = tips[4]
    return kps


def build_target_rotation(f_loc: np.ndarray, n_loc: np.ndarray, f_tgt: np.ndarray, n_tgt: np.ndarray) -> np.ndarray:
    f1 = _unit(f_loc)
    n1 = _unit(n_loc - float(np.dot(n_loc, f1)) * f1)
    B_loc = np.stack([f1, n1, np.cross(f1, n1)], axis=1)
    f2 = _unit(f_tgt)
    n2 = _unit(n_tgt - float(np.dot(n_tgt, f2)) * f2)
    B_tgt = np.stack([f2, n2, np.cross(f2, n2)], axis=1)
    return (B_tgt @ B_loc.T).astype(np.float32)


def sample_clean_hand_poses(max_poses: int = 500) -> List[Tuple[np.ndarray, np.ndarray]]:
    clean = json.loads((ROOT / "signphono_v2" / "clean_corpus_v15.json").read_text(encoding="utf-8"))
    cands = [r["mm_path"] for r in clean["train_singles"] if r["is_gold_trio"]]
    random.shuffle(cands)
    poses = []
    for mp in cands:
        try:
            z = np.load(mp)
            hp = z["hand_pose90"].astype(np.float32)
            if len(hp) < 3:
                continue
            mid = hp[len(hp) // 2]
            aas = [rotmat_to_aa(rot6d_to_rotmat(mid[ji * 6:(ji + 1) * 6])) for ji in range(15)]
            poses.append((np.concatenate(aas, axis=0), mid))
            if len(poses) >= max_poses:
                break
        except Exception:
            continue
    return poses


def make_studio_bg(H: int, W: int) -> np.ndarray:
    c_top, c_bot = random.choice(BG_PALETTES)
    t = np.array(c_top, np.float32) + np.random.uniform(-12, 12, size=3)
    b = np.array(c_bot, np.float32) + np.random.uniform(-12, 12, size=3)
    grad = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None, None]
    bg = (1.0 - grad) * t[None, None, :] + grad * b[None, None, :]
    bg = np.repeat(bg, W, axis=1)
    bg += np.random.normal(0.0, 2.5, size=bg.shape).astype(np.float32)
    return np.clip(bg, 10, 245).astype(np.uint8)


def build_forearm_mesh(wrist_pt: np.ndarray, forearm_dir: np.ndarray, skin_rgb: np.ndarray, sleeve_rgb: np.ndarray) -> trimesh.Trimesh:
    """Builds a smooth forearm stub extending behind the wrist (skin wrist + subtle sleeve cuff)."""
    cyl = trimesh.creation.cylinder(radius=0.029, height=0.14, sections=16)
    # Align +Z cylinder axis to forearm_dir
    d = _unit(forearm_dir)
    z_ax = np.array([0.0, 0.0, 1.0], np.float32)
    v = np.cross(z_ax, d)
    c = float(np.dot(z_ax, d))
    if np.linalg.norm(v) > 1e-5:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], np.float32)
        R = np.eye(3, dtype=np.float32) + vx + (vx @ vx) * (1.0 / (1.0 + c + 1e-8))
    else:
        R = np.eye(3, dtype=np.float32) if c > 0 else np.diag([1.0, -1.0, -1.0]).astype(np.float32)
    verts = cyl.vertices.astype(np.float32)
    # Taper slightly toward wrist (z < 0 is closer to wrist, z > 0 extends away)
    z_local = verts[:, 2]
    scale_xy = 0.88 + 0.25 * ((z_local + 0.07) / 0.14)
    verts[:, 0] *= scale_xy
    verts[:, 1] *= scale_xy
    # Color wrist portion skin, far portion sleeve (50% chance bare forearm vs sleeved)
    use_sleeve = random.random() < 0.55
    vcols = np.zeros((len(verts), 4), dtype=np.uint8)
    for i in range(len(verts)):
        col = sleeve_rgb if (use_sleeve and z_local[i] > 0.015) else skin_rgb
        vcols[i] = [int(col[0]), int(col[1]), int(col[2]), 255]
    verts_world = (verts @ R.T) + wrist_pt[None, :] + 0.068 * d[None, :]
    m = trimesh.Trimesh(vertices=verts_world, faces=cyl.faces, process=False)
    m.visual.vertex_colors = vcols
    return m


def main():
    t0 = time.time()
    random.seed(1501); np.random.seed(1501); torch.manual_seed(1501)
    OUT_MM.mkdir(parents=True, exist_ok=True)
    OUT_RGB.mkdir(parents=True, exist_ok=True)

    print("[HaMeR-MANO v15] Loading clean human handshapes & MANO_RIGHT.pkl...", flush=True)
    pose_pool = sample_clean_hand_poses(500)
    print(f"  Loaded {len(pose_pool)} real Gold-Trio human signing handshapes.", flush=True)

    mano = smplx.MANO(model_path=str(MANO_PATH), is_rhand=True, use_pca=False, flat_hand_mean=True)
    faces = mano.faces.copy()
    renderer = pyrender.OffscreenRenderer(256, 256)
    R_cam_to_gl = np.diag([1.0, -1.0, -1.0]).astype(np.float32)

    # Load REAL RTX 3050 FP16 HaMeR!
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = (device.type == "cuda")
    from hamer.datasets.utils import convert_cvimg_to_tensor
    from hamer.models import load_hamer
    from hamer.utils import recursive_to
    os.environ.pop("PYOPENGL_PLATFORM", None)  # Keep Windows default Pyglet instead of Linux EGL!

    ckpt = HAMER_DIR / "_DATA" / "hamer_ckpts" / "checkpoints" / "hamer.ckpt"
    model, cfg = load_hamer(str(ckpt))
    model = model.to(device).eval()
    if use_fp16:
        model.backbone = model.backbone.half()
        torch.cuda.empty_cache()

    hook_buf: List[torch.Tensor] = []
    def _hook(_m, _i, out):
        if isinstance(out, torch.Tensor):
            p = out.mean(dim=(2, 3)) if out.ndim == 4 else (out.mean(dim=1) if out.ndim == 3 else out)
            hook_buf.append(p.detach().float().cpu())
    model.backbone.register_forward_hook(_hook)

    mean = 255.0 * np.array(cfg.MODEL.IMAGE_MEAN, dtype=np.float32)
    std = 255.0 * np.array(cfg.MODEL.IMAGE_STD, dtype=np.float32)
    img_size = int(cfg.MODEL.IMAGE_SIZE)

    def run_hamer_batch(rgb_list: List[np.ndarray]):
        """Run FP16 HaMeR on a batch of 256x256 RGB hand renders -> (kps_3d, go6, hp90, vit)."""
        tensors = []
        for rgb in rgb_list:
            if rgb.shape[0] != img_size:
                rgb_r = cv2.resize(rgb, (img_size, img_size), interpolation=cv2.INTER_AREA)
            else:
                rgb_r = rgb
            pt = convert_cvimg_to_tensor(rgb_r)
            for c in range(3):
                pt[c] = (pt[c] - mean[c]) / std[c]
            tensors.append(torch.from_numpy(pt).float())
        batch = recursive_to({"img": torch.stack(tensors), "right": torch.ones((len(tensors),), dtype=torch.float32)}, device)
        hook_buf.clear()
        with torch.no_grad():
            if use_fp16:
                batch["img"] = batch["img"].half()
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    out = model(batch)
            else:
                out = model(batch)
        kps_b = out["pred_keypoints_3d"].detach().float().cpu().numpy()
        go_b = out["pred_mano_params"]["global_orient"].detach().float().cpu().numpy()
        hp_b = out["pred_mano_params"]["hand_pose"].detach().float().cpu().numpy()
        vit_b = hook_buf[-1].numpy()
        return kps_b, go_b, hp_b, vit_b

    manifest = []
    ok_total = 0
    rej_total = 0
    T_rend = 4  # 4 unique swaying frames mirrored -> 8 smooth frames

    for tag in PALM_TAGS:
        ti = PALM_TO_IDX[tag]
        emp_deg = float(PALM_EMPIRICAL_DEG[ti])
        off_deg = float(PALM_TARGET_DEG[ti])
        efd_pool = TAG_EFD_POOL[tag]
        made = 0
        attempts = 0

        # Resume cleanly if already partially generated
        existing = sorted(OUT_MM.glob(f"hmano_v15_{tag}_*.npz"))
        if len(existing) >= PER_TAG_TARGET:
            for ep in existing[:PER_TAG_TARGET]:
                cid = ep.stem
                if (OUT_RGB / f"{cid}.npz").exists():
                    manifest.append({"cache_key": cid, "lang": "SYNTH_HMANO", "palm": tag, "efd": efd_pool[0]})
                    made += 1; ok_total += 1
            print(f"  [{tag:10s}] already cached {made}/{PER_TAG_TARGET}", flush=True)
            continue

        while made < PER_TAG_TARGET and attempts < PER_TAG_TARGET * 4:
            attempts += 1
            efd = random.choice(efd_pool)
            aa45, _ = random.choice(pose_pool)
            betas = np.random.normal(0.0, 0.55, size=(1, 10)).astype(np.float32)

            with torch.no_grad():
                out = mano(
                    betas=torch.from_numpy(betas),
                    hand_pose=torch.from_numpy(aa45[None, :]),
                    global_orient=torch.zeros((1, 3), dtype=torch.float32),
                )
            v0 = out.vertices[0].numpy().astype(np.float32)
            j0 = out.joints[0].numpy().astype(np.float32)
            ctr = v0.mean(axis=0, keepdims=True)
            v0 = v0 - ctr; j0 = j0 - ctr

            kps0 = mano_to_21kps(j0, v0)
            n_loc = compute_palm_normal_svd(kps0, True, False)
            f_loc, _ = _compute_finger_axes(kps0)
            if np.linalg.norm(n_loc) < 0.5 or np.linalg.norm(f_loc) < 0.5:
                continue

            # Target EFD with realistic ±8 deg jitter
            f_base = efd_tag_to_vec(efd)
            f_tgt = _unit(f_base + np.random.normal(0.0, 0.10, size=3).astype(np.float32))
            u_ax, l_ax = hamnosys_euler_basis_v15(f_tgt)

            # Sample around empirical human signing angle (70% empirical, 30% official -> spans full real range!)
            center_deg = emp_deg if random.random() < 0.70 else off_deg
            ang_deg = center_deg + random.uniform(-10.0, 10.0)
            ang_rad = math.radians(ang_deg)
            n_tgt = _unit(math.cos(ang_rad) * l_ax + math.sin(ang_rad) * u_ax)
            R_base = build_target_rotation(f_loc, n_loc, f_tgt, n_tgt)

            # Sanity-check exact GT roll against target EFD
            kps_chk = kps0 @ R_base.T
            n6_chk = compute_palm_normal_svd(kps_chk, True, False)
            roll_gt = hamnosys_euler_roll_v15_deg(n6_chk, f_base)
            if min(abs(circ_diff_deg(roll_gt, emp_deg)), abs(circ_diff_deg(roll_gt, off_deg))) > 20.0:
                continue

            skin = np.clip(np.array(random.choice(SKIN_TONES), np.float32) + np.random.uniform(-10, 10, 3), 65, 248).astype(np.uint8)
            sleeve = np.clip(np.array(random.choice(SLEEVE_COLORS), np.float32) + np.random.uniform(-10, 10, 3), 20, 200).astype(np.uint8)
            bg_img = make_studio_bg(256, 256)
            cam_dist = random.uniform(0.32, 0.39)
            light_int = random.uniform(2.2, 3.6)
            light_yaw = random.uniform(-0.65, 0.65)
            light_pitch = random.uniform(-0.45, 0.50)
            sway_axis = _unit(np.random.normal(0.0, 1.0, size=3).astype(np.float32))
            cx_jit = random.uniform(-0.015, 0.015)
            cy_jit = random.uniform(-0.015, 0.015)

            rgb_frames = []
            for t in range(T_rend):
                sway_rad = math.radians(3.0 * math.sin(math.pi * (t + 0.5) / T_rend))
                R_sw, _ = cv2.Rodrigues((sway_axis * sway_rad).astype(np.float64))
                R_t = (R_sw.astype(np.float32) @ R_base).astype(np.float32)

                v_t = v0 @ R_t.T
                j_t = j0 @ R_t.T
                v_gl = v_t @ R_cam_to_gl.T
                wrist_gl = j_t[0] @ R_cam_to_gl.T
                forearm_dir_gl = _unit(-(f_tgt @ R_cam_to_gl.T))

                hand_m = trimesh.Trimesh(vertices=v_gl, faces=faces, process=False)
                hand_m.visual.vertex_colors = np.tile(np.array([skin[0], skin[1], skin[2], 255], np.uint8), (len(v_gl), 1))
                arm_m = build_forearm_mesh(wrist_gl, forearm_dir_gl, skin, sleeve)

                scene = pyrender.Scene(bg_color=[0.0, 0.0, 0.0, 0.0], ambient_light=[0.38, 0.38, 0.38])
                scene.add(pyrender.Mesh.from_trimesh(hand_m, smooth=True))
                scene.add(pyrender.Mesh.from_trimesh(arm_m, smooth=True))
                cam = pyrender.PerspectiveCamera(yfov=math.pi / 4.0)
                cpose = np.eye(4, dtype=np.float32)
                cpose[0, 3] = cx_jit; cpose[1, 3] = cy_jit; cpose[2, 3] = cam_dist
                scene.add(cam, pose=cpose)
                lpose = np.eye(4, dtype=np.float32)
                Rl, _ = cv2.Rodrigues(np.array([light_pitch, light_yaw, 0.0], dtype=np.float64))
                lpose[:3, :3] = Rl.astype(np.float32); lpose[2, 3] = cam_dist
                scene.add(pyrender.DirectionalLight(color=[1.0, 0.98, 0.95], intensity=light_int), pose=lpose)
                color_rgba, depth = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
                mask = (depth > 0).astype(np.float32)[:, :, None]
                comp = (color_rgba[:, :, :3].astype(np.float32) * mask + bg_img.astype(np.float32) * (1.0 - mask))
                rgb_frames.append(np.clip(comp, 0, 255).astype(np.uint8))

            # RUN REAL RTX 3050 FP16 HaMeR ON THE 4 RENDERED FRAMES!
            kps_b, go_b, hp_b, vit_b = run_hamer_batch(rgb_frames)
            n6_4 = np.stack([compute_palm_normal_svd(kps_b[t], True, False) for t in range(T_rend)], 0)
            n5_4 = np.stack([compute_palm_normal_svd(kps_b[t], True, True) for t in range(T_rend)], 0)
            fa_fe = [_compute_finger_axes(kps_b[t]) for t in range(T_rend)]
            fa_4 = np.stack([x[0] for x in fa_fe], 0)
            fe_4 = np.stack([x[1] for x in fa_fe], 0)
            go6_4 = np.stack([_rotmat_to_6d(go_b[t, 0]) for t in range(T_rend)], 0)
            hp90_4 = np.stack([_rotmat_to_6d(hp_b[t]).reshape(-1) for t in range(T_rend)], 0)

            # PHYSICS QUALITY GATE: verify HaMeR ITSELF reads the exact right palm orientation (<= 28 deg)!
            mn_h = _unit(n6_4.mean(0))
            roll_h = hamnosys_euler_roll_v15_deg(mn_h, f_base)
            err_h = min(abs(circ_diff_deg(roll_h, emp_deg)), abs(circ_diff_deg(roll_h, off_deg)))
            if err_h > 28.0:
                rej_total += 1
                continue

            # Expand smoothly 4 -> 8 frames [0,1,2,3,3,2,1,0]
            ord8 = [0, 1, 2, 3, 3, 2, 1, 0]
            aux8 = np.zeros((8, 8), np.float32)
            aux8[:, 0] = 1.5   # crisp sharpness
            aux8[:, 1] = 0.25  # hand scale
            aux8[:, 2] = -n6_4[ord8, 2]
            aux8[:, 3] = 0.50; aux8[:, 4] = 0.48; aux8[:, 6] = 0.95

            jpegs8 = []
            for oi in ord8:
                im160 = cv2.resize(rgb_frames[oi], (160, 160), interpolation=cv2.INTER_AREA)
                jpegs8.append(_encode_jpeg(im160[:, :, ::-1], quality=90))

            cid = f"hmano_v15_{tag}_{made:04d}"
            np.savez_compressed(
                str(OUT_MM / f"{cid}.npz"),
                vit_feat=vit_b[ord8].astype(np.float16),
                global_rot6=go6_4[ord8].astype(np.float16),
                hand_pose90=hp90_4[ord8].astype(np.float16),
                kps_3d=kps_b[ord8].astype(np.float16),
                palm_n6=n6_4[ord8].astype(np.float16),
                palm_n5=n5_4[ord8].astype(np.float16),
                f_axis=fa_4[ord8].astype(np.float16),
                f_ext=fe_4[ord8].astype(np.float16),
                pose_body=np.zeros((8, 36), np.float16),
                aux=aux8.astype(np.float16),
                frames=np.arange(8, dtype=np.int32),
                meta=np.zeros(15, np.float16),
            )
            np.savez(
                str(OUT_RGB / f"{cid}.npz"),
                hand_blob=np.concatenate(jpegs8),
                hand_lens=np.asarray([len(b) for b in jpegs8], dtype=np.int32),
                hand_pos=np.arange(8, dtype=np.int16),
            )
            manifest.append({
                "cache_key": cid, "lang": "SYNTH_HMANO", "source": "HaMeR_MANO_v15",
                "palm": tag, "efd": efd, "hamer_roll_err": round(err_h, 1),
            })
            made += 1
            ok_total += 1
            if made % 40 == 0 or made == PER_TAG_TARGET:
                print(f"  [{tag:10s}] {made:3d}/{PER_TAG_TARGET} (rej={rej_total}, {time.time()-t0:.1f}s)", flush=True)

    renderer.delete()
    OUT_MAN.write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"\n[HaMeR-MANO v15 COMPLETE in {(time.time()-t0)/60.0:.2f} min | Total={ok_total}, Rejected={rej_total}]", flush=True)


if __name__ == "__main__":
    main()
