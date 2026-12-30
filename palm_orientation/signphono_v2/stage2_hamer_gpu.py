"""
Stage 2 GPU-Only HaMeR FP16 Extractor (RTX 3050 Accelerated).

Reads precomputed Stage-1 Pose + Preprocessor + Tight Hand BBox caches (`cache_stage1_pose/*.npz`),
decodes ONLY the `T` selected active frames per video, runs batched RTX 3050 FP16 HaMeR ViT-Huge
with a backbone forward hook to capture `vit_feat (1280D)` + `MANO global_orient (6D)` + `hand_pose (90D)` +
`kps_3d (21x3)` + `palm_n6/n5` + `f_axis/f_ext`, and writes complete multimodal `.npz` caches to
`signphono_v2/cache_multimodal/`.

Because Stage 1 already ran MediaPipe Pose & Hands on 8 CPU cores, Stage 2 is pure GPU inference!
"""
import argparse
import atexit
import ctypes
import inspect
import json
import os
import sys
import time
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
_ROOT_HAMER = ROOT / "hamer"
_ENGINE_HAMER = ROOT / "Avatar-Generator-FYP--Active_Hybrid_Pipeline" / "Active_Hybrid_Pipeline" / "hamer_3d_engine"
HAMER_DIR = _ROOT_HAMER if (_ROOT_HAMER / "_DATA" / "hamer_ckpts" / "checkpoints" / "hamer.ckpt").exists() else _ENGINE_HAMER
if str(HAMER_DIR) not in sys.path:
    sys.path.insert(0, str(HAMER_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from signphono_v2.hamnosys_geometry import compute_palm_normal_svd
from signphono_v2.video_preprocessor import ClipCropSpec, build_gamma_lut, preprocess_frame


def _keep_windows_awake():
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        atexit.register(lambda: ctypes.windll.kernel32.SetThreadExecutionState(0x80000000))
    except Exception:
        pass


def _rotmat_to_6d(R: np.ndarray) -> np.ndarray:
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def _compute_finger_axes(kps_3d: np.ndarray):
    mcp_mean = np.mean(kps_3d[[5, 9, 13, 17]], axis=0)
    f = mcp_mean - kps_3d[0]
    f = f / (float(np.linalg.norm(f)) + 1e-8)
    tips, mcps = (8, 12, 16, 20), (5, 9, 13, 17)
    best = max(range(4), key=lambda i: float(np.linalg.norm(kps_3d[tips[i]] - kps_3d[mcps[i]])))
    fe = kps_3d[tips[best]] - kps_3d[0]
    fe = fe / (float(np.linalg.norm(fe)) + 1e-8)
    return f.astype(np.float32), fe.astype(np.float32)


def load_video_selected_frames(video_path: str, frame_idxs: List[int]) -> Dict[int, np.ndarray]:
    """Fast single sequential pass decoding only the needed frame indices."""
    want = set(int(i) for i in frame_idxs)
    max_i = max(want)
    cap = cv2.VideoCapture(video_path)
    out = {}
    fi = 0
    while fi <= max_i:
        ok, fr = cap.read()
        if not ok:
            break
        if fi in want:
            out[fi] = fr
        fi += 1
    cap.release()
    return out


def run_stage2(manifest_path: str, stage1_dir: str, out_dir: str, batch_size: int = 8,
               limit: Optional[int] = None, splits: Optional[List[str]] = None,
               watch: bool = False, max_frames: int = 20):
    _keep_windows_awake()
    if not hasattr(inspect, "getargspec"):
        inspect.getargspec = inspect.getfullargspec
    for attr, val in [("bool", bool), ("int", int), ("float", float),
                      ("complex", complex), ("object", object), ("unicode", str), ("str", str)]:
        if not hasattr(np, attr):
            setattr(np, attr, val)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = (device.type == "cuda")
    print(f"[Stage2 HaMeR GPU] device={device} ({torch.cuda.get_device_name(0) if use_fp16 else 'CPU'}) FP16={use_fp16} batch={batch_size}", flush=True)

    s1_p = Path(stage1_dir)
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    items = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if splits:
        items = [x for x in items if x.get("split") in splits]
    else:
        pri = {"test_single_356": 0, "test_continuous": 1, "val": 2, "train": 3}
        lang_idx = {"ASL_WLASL": 0, "ISL": 1, "GSL": 2, "LSF": 3, "DGS": 4, "BSL": 5}
        per_lang_pos = {}
        ordered = []
        for it in items:
            sp = it.get("split", "train")
            pseq = it.get("palm_seq") or []
            is_rare = any(t in ("hampalmur", "hampalmr", "hampalmdr") for t in pseq) or it.get("is_mirrored_nondom", False)
            lg = it.get("lang", "DGS")
            cnt = per_lang_pos.get((sp, lg), 0)
            per_lang_pos[(sp, lg)] = cnt + 1
            ordered.append(((pri.get(sp, 3), 0 if (sp == "train" and is_rare) else 1, cnt, lang_idx.get(lg, 9)), it))
        ordered.sort(key=lambda x: x[0])
        items = [it for _, it in ordered]

    def _gather_todo():
        td = []
        for it in items:
            k = it["cache_key"]
            if (out_p / f"{k}.npz").exists():
                continue
            if (s1_p / f"{k}.npz").exists():
                td.append(it)
        if limit is not None:
            td = td[:int(limit)]
        return td

    todo = _gather_todo()
    print(f"[Stage2] Manifest={len(items)} | Ready Stage1 & Todo={len(todo)} | watch={watch}", flush=True)
    if not todo and not watch:
        return

    from hamer.datasets.utils import convert_cvimg_to_tensor, expand_to_aspect_ratio, generate_image_patch_cv2  # type: ignore
    from hamer.models import load_hamer  # type: ignore
    from hamer.utils import recursive_to  # type: ignore

    ckpt = HAMER_DIR / "_DATA" / "hamer_ckpts" / "checkpoints" / "hamer.ckpt"
    model, cfg = load_hamer(str(ckpt))
    model = model.to(device).eval()
    if use_fp16:
        # Keep ViT-Huge backbone in native FP16 (~1.25 GB VRAM instead of 2.5 GB!)
        # so RTX 3050 4 GB VRAM never spills into slow shared system RAM!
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

    t0 = time.time()
    ok = fail = done_total = idle_rounds = 0
    while True:
        todo = _gather_todo()
        if not todo:
            if not watch:
                break
            idle_rounds += 1
            cached_now = sum((out_p / f"{it['cache_key']}.npz").exists() for it in items)
            if cached_now >= len(items) - fail or idle_rounds >= 12:
                print(f"[Stage2] Watch complete: cached={cached_now}/{len(items)} fail={fail}", flush=True)
                break
            time.sleep(20)
            continue
        idle_rounds = 0
        for it in todo:
            done_total += 1
            idx = done_total
            k = it["cache_key"]
            try:
                s1 = np.load(str(s1_p / f"{k}.npz"))
                sp = s1["spec"].astype(np.float32)
                spec = ClipCropSpec(
                    border_y0=int(sp[0]), border_y1=int(sp[1]), border_x0=int(sp[2]), border_x1=int(sp[3]),
                    crop_cx=float(sp[4]), crop_cy=float(sp[5]), crop_side=float(sp[6]), out_size=int(sp[7]),
                    gamma=float(sp[8]), use_clahe=bool(sp[9] > 0.5),
                    orig_w=int(sp[10]), orig_h=int(sp[11]), fps=float(sp[12]),
                )
                is_right = bool(sp[13] > 0.5)
                all_fidxs = s1["frames"].astype(int).tolist()
                all_bboxes = s1["bboxes"].astype(np.float32)
                if max_frames and len(all_fidxs) > max_frames:
                    sub_pos = np.linspace(0, len(all_fidxs) - 1, max_frames).round().astype(int)
                else:
                    sub_pos = np.arange(len(all_fidxs), dtype=int)
                frame_idxs = [all_fidxs[p] for p in sub_pos]
                bboxes = all_bboxes[sub_pos]

                # Stream-decode only selected frames (never hold all 1080p frames in RAM simultaneously!)
                want_pos = {}
                for pos, fi in enumerate(frame_idxs):
                    want_pos.setdefault(int(fi), []).append(pos)
                max_fi = max(want_pos.keys())
                lut = build_gamma_lut(spec.gamma) if abs(spec.gamma - 1.0) > 0.02 else None
                clahe = cv2.createCLAHE(clipLimit=1.3, tileGridSize=(8, 8)) if spec.use_clahe else None

                patches_by_pos = {}
                cap = cv2.VideoCapture(it["video_path"])
                fi_cur = 0
                while fi_cur <= max_fi:
                    ok_r, raw_fr = cap.read()
                    if not ok_r:
                        break
                    if fi_cur in want_pos:
                        img = preprocess_frame(raw_fr, spec, lut=lut, clahe=clahe)
                        for pos in want_pos[fi_cur]:
                            bbox = bboxes[pos]
                            center = (bbox[:2] + bbox[2:]) / 2.0
                            scale = max(float(expand_to_aspect_ratio(bbox[2:] - bbox[:2], target_aspect_ratio=None).max()) * 1.85, 32.0)
                            patch, _ = generate_image_patch_cv2(
                                img, center[0], center[1], scale, scale, img_size, img_size,
                                not is_right, 1.0, 0,
                            )
                            patch = convert_cvimg_to_tensor(patch[:, :, ::-1])
                            for c in range(3):
                                patch[c] = (patch[c] - mean[c]) / std[c]
                            patches_by_pos[pos] = torch.from_numpy(patch).float()
                    fi_cur += 1
                cap.release()

                valid_local = sorted(patches_by_pos.keys())
                patches = [patches_by_pos[p] for p in valid_local]
                valid_pos = [int(sub_pos[p]) for p in valid_local]

                if len(patches) < 3:
                    fail += 1
                    continue

                kps_all, go_all, hp_all, vit_all = [], [], [], []
                r_val = 1.0 if is_right else 0.0
                for b0 in range(0, len(patches), batch_size):
                    sub = patches[b0:b0 + batch_size]
                    batch = {
                        "img": torch.stack(sub),
                        "right": torch.full((len(sub),), r_val, dtype=torch.float32),
                    }
                    batch = recursive_to(batch, device)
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
                    for bi in range(len(kps_b)):
                        kps_all.append(kps_b[bi])
                        go_all.append(_rotmat_to_6d(go_b[bi, 0]))
                        hp_all.append(_rotmat_to_6d(hp_b[bi]).reshape(-1))
                        vit_all.append(vit_b[bi])

                kps_3d = np.asarray(kps_all, dtype=np.float32)
                T = len(kps_3d)
                n6 = np.zeros((T, 3), dtype=np.float32)
                n5 = np.zeros((T, 3), dtype=np.float32)
                fa = np.zeros((T, 3), dtype=np.float32)
                fe = np.zeros((T, 3), dtype=np.float32)
                for t in range(T):
                    n6[t] = compute_palm_normal_svd(kps_3d[t], is_right=True, use_5pt=False)
                    n5[t] = compute_palm_normal_svd(kps_3d[t], is_right=True, use_5pt=True)
                    fa[t], fe[t] = _compute_finger_axes(kps_3d[t])

                vp_arr = np.asarray(valid_pos, dtype=int)
                tmp = out_p / f"{k}.tmp.npz"
                final = out_p / f"{k}.npz"
                np.savez_compressed(
                    str(tmp),
                    vit_feat=np.asarray(vit_all, dtype=np.float16),
                    global_rot6=np.asarray(go_all, dtype=np.float16),
                    hand_pose90=np.asarray(hp_all, dtype=np.float16),
                    kps_3d=kps_3d.astype(np.float16),
                    palm_n6=n6.astype(np.float16),
                    palm_n5=n5.astype(np.float16),
                    f_axis=fa.astype(np.float16),
                    f_ext=fe.astype(np.float16),
                    pose_body=s1["pose_body"][vp_arr],
                    aux=s1["aux"][vp_arr],
                    frames=s1["frames"][vp_arr],
                    meta=sp.astype(np.float16),
                )
                os.replace(str(tmp), str(final))
                ok += 1
            except Exception as e:
                fail += 1
                print(f"  [ERR] {k}: {e}", flush=True)

            if idx % 50 == 0:
                dt = time.time() - t0
                cached_now = sum((out_p / f"{x['cache_key']}.npz").exists() for x in items)
                rem = max(0, len(items) - cached_now)
                eta = rem * (dt / max(idx, 1)) / 60.0
                print(f"  [done={cached_now:4d}/{len(items)}] ok={ok} fail={fail} | {dt/idx:.2f}s/vid | ETA={eta:.1f} min", flush=True)
        if not watch or limit is not None:
            break

    print(f"[Stage2 DONE] {(time.time()-t0)/60.0:.1f} min | ok={ok} fail={fail}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "signphono_v2" / "master_manifest.json"))
    ap.add_argument("--stage1-dir", default=str(ROOT / "signphono_v2" / "cache_stage1_pose"))
    ap.add_argument("--out-dir", default=str(ROOT / "signphono_v2" / "cache_multimodal"))
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--splits", nargs="*", default=None)
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--max-frames", type=int, default=20)
    args = ap.parse_args()
    run_stage2(args.manifest, args.stage1_dir, args.out_dir, args.batch_size, args.limit, args.splits, args.watch, args.max_frames)
