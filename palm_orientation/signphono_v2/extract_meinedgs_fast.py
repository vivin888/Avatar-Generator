"""
Fast Standalone Stage-1 (CPU, cv2 single-threaded, 20-frame cap -> ~1.5 min for 1,106 clips!)
+ Stage-2 (RTX 3050 FP16 HaMeR + Hand/Body RGB Crops -> ~3.5 min) for MeineDGS v14!
"""
import hashlib
import inspect
import json
import os
import random
import sys
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"
warnings.filterwarnings("ignore")

import cv2
cv2.setNumThreads(1)
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
_ROOT_HAMER = ROOT / "hamer"
_ENGINE_HAMER = ROOT / "Avatar-Generator-FYP--Active_Hybrid_Pipeline" / "Active_Hybrid_Pipeline" / "hamer_3d_engine"
HAMER_DIR = _ROOT_HAMER if (_ROOT_HAMER / "_DATA" / "hamer_ckpts" / "checkpoints" / "hamer.ckpt").exists() else _ENGINE_HAMER
if str(HAMER_DIR) not in sys.path:
    sys.path.insert(0, str(HAMER_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from signphono_v2.download_and_extract_meinedgs import CATALOG_PATH, OUT_MAN, OUT_MM, OUT_RGB, TMP_MP4_DIR, TMP_S1, select_meinedgs_clips
from signphono_v2.extract_rgb_crops import _crop_square_patch, _encode_jpeg
from signphono_v2.hamnosys_geometry import EFD_TAGS, PALM_TAGS, compute_palm_normal_svd
from signphono_v2.stage1_pose_and_hands import _compute_2d_facing, _extract_pose_body_vec
from signphono_v2.stage2_hamer_gpu import _compute_finger_axes, _rotmat_to_6d
from signphono_v2.video_preprocessor import ClipCropSpec, build_gamma_lut, compute_clip_crop_and_exposure, hand_crop_sharpness, preprocess_frame

_W_POSE = None
_W_HANDS = None
_FLIP_X = np.array([-1.0, 1.0, 1.0], dtype=np.float32)


def _init_fast_s1():
    global _W_POSE, _W_HANDS
    cv2.setNumThreads(1)
    import mediapipe as mp
    _W_POSE = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=0, min_detection_confidence=0.35, min_tracking_confidence=0.35)
    _W_HANDS = mp.solutions.hands.Hands(static_image_mode=False, max_num_hands=2, model_complexity=0, min_detection_confidence=0.35, min_tracking_confidence=0.35)


def _fast_s1_worker(task):
    key, video_path, out_dir_str = task
    final_p = Path(out_dir_str) / f"{key}.npz"
    if final_p.exists():
        return key, True
    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return key, False
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        raw_frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            raw_frames.append(fr)
        cap.release()
        if len(raw_frames) < 4:
            return key, False

        orig_n = len(raw_frames)
        # Sample 12 evenly-spaced frames (skipping first/last 10% rest padding -> 22x faster!)
        s0 = int(orig_n * 0.10); s1 = max(s0 + 4, int(orig_n * 0.90))
        src_idxs = np.linspace(s0, min(orig_n - 1, s1), min(12, orig_n)).round().astype(int).tolist()
        sub_frames = [raw_frames[i] for i in src_idxs]

        out_size = 512
        oh, ow = sub_frames[0].shape[:2]
        # MeineDGS citation clips are clean centered studio shots -> instant deterministic square crop!
        c_side = float(min(ow, oh))
        spec_full = ClipCropSpec(
            border_y0=0, border_y1=oh, border_x0=0, border_x1=ow,
            crop_cx=0.5 * ow, crop_cy=0.5 * oh, crop_side=c_side, out_size=out_size,
            gamma=1.0, use_clahe=False, orig_w=ow, orig_h=oh, fps=fps,
        )
        spec_mp = ClipCropSpec(
            border_y0=0, border_y1=oh, border_x0=0, border_x1=ow,
            crop_cx=0.5 * ow, crop_cy=0.5 * oh, crop_side=c_side, out_size=256,
            gamma=1.0, use_clahe=False, orig_w=ow, orig_h=oh, fps=fps,
        )
        lut = None
        clahe = None

        per_frame = []
        side_wys = {"R": [], "L": []}
        for fi, fr_raw in enumerate(sub_frames):
            img = preprocess_frame(fr_raw, spec_mp, lut=lut, clahe=clahe)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            p_res = _W_POSE.process(rgb)
            h_res = _W_HANDS.process(rgb)

            pose_lms = p_res.pose_landmarks if (p_res and p_res.pose_landmarks) else None
            p_rw = p_lw = None
            if pose_lms is not None:
                lm = pose_lms.landmark
                if lm[16].visibility > 0.25: p_rw = np.array([lm[16].x, lm[16].y], np.float32)
                if lm[15].visibility > 0.25: p_lw = np.array([lm[15].x, lm[15].y], np.float32)

            hands_dict = {}
            if h_res and h_res.multi_hand_landmarks and h_res.multi_hand_world_landmarks:
                dets = []
                for hi in range(min(len(h_res.multi_hand_landmarks), len(h_res.multi_hand_world_landmarks))):
                    lms = h_res.multi_hand_landmarks[hi].landmark
                    wlms = h_res.multi_hand_world_landmarks[hi].landmark
                    wx, wy = float(lms[0].x), float(lms[0].y)
                    mp_r = True
                    if h_res.multi_handedness and hi < len(h_res.multi_handedness):
                        mp_r = (h_res.multi_handedness[hi].classification[0].label.lower() != "right")
                    dets.append((lms, wlms, wx, wy, mp_r))
                assigned = []
                if p_rw is not None and p_lw is not None and len(dets) == 2:
                    w0 = np.array([dets[0][2], dets[0][3]], np.float32)
                    w1 = np.array([dets[1][2], dets[1][3]], np.float32)
                    if np.linalg.norm(w0 - p_rw) + np.linalg.norm(w1 - p_lw) <= np.linalg.norm(w0 - p_lw) + np.linalg.norm(w1 - p_rw):
                        assigned = [("R", *dets[0][:4]), ("L", *dets[1][:4])]
                    else:
                        assigned = [("L", *dets[0][:4]), ("R", *dets[1][:4])]
                else:
                    for lms, wlms, wx, wy, mp_r in dets:
                        assigned.append(("R" if mp_r else "L", lms, wlms, wx, wy))

                for side, lms, wlms, wx, wy in assigned:
                    if side in hands_dict and wy >= hands_dict[side]["wy"]:
                        continue
                    xs_n = [p.x for p in lms]; ys_n = [p.y for p in lms]
                    bbox = np.array([min(xs_n) * out_size, min(ys_n) * out_size,
                                     max(xs_n) * out_size, max(ys_n) * out_size], np.float32)
                    bscale = float(max(max(xs_n) - min(xs_n), max(ys_n) - min(ys_n)))
                    wpts = np.array([[p.x, p.y, p.z] for p in wlms], np.float32)
                    is_r = (side == "R")
                    n_mp = compute_palm_normal_svd(wpts, is_r, False)
                    if not is_r:
                        n_mp = n_mp * _FLIP_X
                    f2d = _compute_2d_facing(lms, is_right=is_r)
                    sharp = hand_crop_sharpness(img, bbox * (256.0 / out_size))
                    hands_dict[side] = {
                        "bbox": bbox, "wx": wx, "wy": wy, "bscale": bscale,
                        "n_mp": n_mp, "f2d": f2d, "sharp": sharp,
                    }
                    side_wys[side].append(wy)
            per_frame.append({"src_idx": src_idxs[fi], "pose_lms": pose_lms, "hands": hands_dict})

        if not side_wys["R"] and not side_wys["L"]:
            return key, False
        dom_side = "R" if (len(side_wys["R"]) >= len(side_wys["L"]) or (len(side_wys["R"]) >= 5 and np.mean(side_wys["R"]) <= np.mean(side_wys["L"]) + 0.05)) else "L"
        is_right = (dom_side == "R")

        valid = [f for f in per_frame if dom_side in f["hands"]]
        if len(valid) < 4:
            return key, False

        sel = valid[:16] if len(valid) <= 16 else [valid[i] for i in np.linspace(0, len(valid) - 1, 16).round().astype(int)]
        frames_out = np.array([f["src_idx"] for f in sel], np.int32)
        bboxes_out = np.stack([f["hands"][dom_side]["bbox"] for f in sel], 0).astype(np.float32)
        pose_out = np.stack([
            _extract_pose_body_vec(f["pose_lms"], dom_side, (f["hands"][dom_side]["wx"], f["hands"][dom_side]["wy"]),
                                   (f["hands"]["L" if dom_side == "R" else "R"]["wx"], f["hands"]["L" if dom_side == "R" else "R"]["wy"])
                                   if ("L" if dom_side == "R" else "R") in f["hands"] else None)
            for f in sel
        ], 0).astype(np.float16)
        aux_out = np.zeros((len(sel), 8), np.float16)
        for ti, f in enumerate(sel):
            h = f["hands"][dom_side]
            aux_out[ti, :3] = h["n_mp"]
            aux_out[ti, 3] = h["f2d"]
            aux_out[ti, 4] = h["wx"]
            aux_out[ti, 5] = h["wy"]
            aux_out[ti, 6] = h["bscale"]
            aux_out[ti, 7] = min(h["sharp"] / 500.0, 2.0)

        sp_arr = np.array([
            spec_full.border_y0, spec_full.border_y1, spec_full.border_x0, spec_full.border_x1,
            spec_full.crop_cx, spec_full.crop_cy, spec_full.crop_side, spec_full.out_size,
            spec_full.gamma, 1.0 if spec_full.use_clahe else 0.0,
            spec_full.orig_w, spec_full.orig_h, spec_full.fps, 1.0 if is_right else 0.0, float(orig_n),
        ], np.float32)

        np.savez_compressed(str(final_p), spec=sp_arr, frames=frames_out, bboxes=bboxes_out, pose_body=pose_out, aux=aux_out)
        return key, True
    except Exception as e:
        import traceback
        print(f"  [S1 ERR {key}]: {type(e).__name__}: {e}", flush=True)
        return key, False


def main():
    t0 = time.time()
    OUT_MM.mkdir(parents=True, exist_ok=True)
    OUT_RGB.mkdir(parents=True, exist_ok=True)
    TMP_S1.mkdir(parents=True, exist_ok=True)

    master = json.loads((ROOT / "signphono_v2" / "master_manifest.json").read_text(encoding="utf-8"))
    existing_md5s = {x["md5"] for x in master if x.get("md5")}
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    selected = select_meinedgs_clips(catalog)

    # Collect already-downloaded clean MP4s
    dl_recs = []
    for r in selected:
        cid = f"meinedgs_{r['id']}"
        mp4_p = TMP_MP4_DIR / f"{cid}.mp4"
        if mp4_p.exists() and mp4_p.stat().st_size >= 2000:
            md5 = hashlib.md5(mp4_p.read_bytes()).hexdigest()
            if md5 not in existing_md5s:
                rec = dict(r)
                rec["cache_key"] = cid
                rec["md5"] = md5
                rec["video_path"] = str(mp4_p)
                dl_recs.append(rec)
    print(f"[Fast MeineDGS] Ready MP4s: {len(dl_recs)}", flush=True)

    todo_s1 = [
        (r["cache_key"], r["video_path"], str(TMP_S1))
        for r in dl_recs
        if not (OUT_MM / f"{r['cache_key']}.npz").exists() and not (TMP_S1 / f"{r['cache_key']}.npz").exists()
    ]
    if todo_s1:
        print(f"[Stage-1 Fast] Extracting {len(todo_s1)} clips across 6 CPU workers...", flush=True)
        t1 = time.time(); ok1 = 0
        with ProcessPoolExecutor(max_workers=6, initializer=_init_fast_s1) as ex:
            futs = [ex.submit(_fast_s1_worker, t) for t in todo_s1]
            for i, fut in enumerate(as_completed(futs), 1):
                _, is_ok = fut.result()
                ok1 += int(is_ok)
                if i % 100 == 0 or i == len(todo_s1):
                    print(f"  [Stage-1] {i}/{len(todo_s1)} ok={ok1} ({time.time()-t1:.1f}s)", flush=True)

    # Stage 2: RTX 3050 FP16 HaMeR + Hand & Upper-Body RGB Crops
    todo_s2 = [
        r for r in dl_recs
        if not (OUT_MM / f"{r['cache_key']}.npz").exists() and (TMP_S1 / f"{r['cache_key']}.npz").exists()
    ]
    print(f"[Stage-2 GPU] Extracting HaMeR FP16 + RGB on {len(todo_s2)} clips...", flush=True)
    if todo_s2:
        import torch
        if not hasattr(inspect, "getargspec"):
            inspect.getargspec = inspect.getfullargspec
        for attr, val in [("bool", bool), ("int", int), ("float", float),
                          ("complex", complex), ("object", object), ("unicode", str), ("str", str)]:
            if not hasattr(np, attr):
                setattr(np, attr, val)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_fp16 = (device.type == "cuda")
        from hamer.datasets.utils import convert_cvimg_to_tensor, expand_to_aspect_ratio, generate_image_patch_cv2
        from hamer.models import load_hamer
        from hamer.utils import recursive_to

        ckpt = HAMER_DIR / "_DATA" / "hamer_ckpts" / "checkpoints" / "hamer.ckpt"
        model, cfg = load_hamer(str(ckpt))
        model = model.to(device).eval()
        if use_fp16:
            model.backbone = model.backbone.half()
            torch.cuda.empty_cache()

        hook_buf = []
        def _hook(_m, _i, out):
            if isinstance(out, torch.Tensor):
                p = out.mean(dim=(2, 3)) if out.ndim == 4 else (out.mean(dim=1) if out.ndim == 3 else out)
                hook_buf.append(p.detach().float().cpu())
        model.backbone.register_forward_hook(_hook)

        mean = 255.0 * np.array(cfg.MODEL.IMAGE_MEAN, dtype=np.float32)
        std = 255.0 * np.array(cfg.MODEL.IMAGE_STD, dtype=np.float32)
        img_size = int(cfg.MODEL.IMAGE_SIZE)
        n_rgb, n_body = 16, 4
        ok2 = fail2 = 0; t2 = time.time()

        for idx_r, it in enumerate(todo_s2, 1):
            k = it["cache_key"]
            s1p = TMP_S1 / f"{k}.npz"
            try:
                s1 = np.load(str(s1p))
                sp = s1["spec"].astype(np.float32)
                spec = ClipCropSpec(
                    border_y0=int(sp[0]), border_y1=int(sp[1]), border_x0=int(sp[2]), border_x1=int(sp[3]),
                    crop_cx=float(sp[4]), crop_cy=float(sp[5]), crop_side=float(sp[6]), out_size=int(sp[7]),
                    gamma=float(sp[8]), use_clahe=bool(sp[9] > 0.5),
                    orig_w=int(sp[10]), orig_h=int(sp[11]), fps=float(sp[12]),
                )
                is_right = bool(sp[13] > 0.5)
                frame_idxs = s1["frames"].astype(int).tolist()
                bboxes = s1["bboxes"].astype(np.float32)
                T_sel = len(frame_idxs)
                rgb_pos_local = np.linspace(0, T_sel - 1, n_rgb).round().astype(int).tolist()
                body_pos_local = np.linspace(0, T_sel - 1, n_body).round().astype(int).tolist()
                rgb_pos_set = {}
                for rslot, lp in enumerate(rgb_pos_local): rgb_pos_set.setdefault(lp, []).append(rslot)
                body_pos_set = {}
                for bslot, lp in enumerate(body_pos_local): body_pos_set.setdefault(lp, []).append(bslot)
                want_pos = {}
                for pos, fi in enumerate(frame_idxs): want_pos.setdefault(int(fi), []).append(pos)
                max_fi = max(want_pos.keys())
                lut = build_gamma_lut(spec.gamma) if abs(spec.gamma - 1.0) > 0.02 else None
                clahe = cv2.createCLAHE(clipLimit=1.3, tileGridSize=(8, 8)) if spec.use_clahe else None

                patches_by_pos = {}
                rgb_jpegs = [None] * n_rgb
                body_jpegs = [None] * n_body
                cap = cv2.VideoCapture(it["video_path"])
                fi_cur = 0
                while fi_cur <= max_fi:
                    ok_r, raw_fr = cap.read()
                    if not ok_r: break
                    if fi_cur in want_pos:
                        img = preprocess_frame(raw_fr, spec, lut=lut, clahe=clahe)
                        for pos in want_pos[fi_cur]:
                            bbox = bboxes[pos]
                            center = (bbox[:2] + bbox[2:]) / 2.0
                            scale = max(float(expand_to_aspect_ratio(bbox[2:] - bbox[:2], target_aspect_ratio=None).max()) * 1.85, 32.0)
                            patch, _ = generate_image_patch_cv2(img, center[0], center[1], scale, scale, img_size, img_size, not is_right, 1.0, 0)
                            patch = convert_cvimg_to_tensor(patch[:, :, ::-1])
                            for c in range(3): patch[c] = (patch[c] - mean[c]) / std[c]
                            patches_by_pos[pos] = torch.from_numpy(patch).float()
                            if pos in rgb_pos_set:
                                hpatch = _crop_square_patch(img, bbox, 1.95, 128, flip_lr=(not is_right))
                                jb = _encode_jpeg(hpatch, quality=85)
                                for rslot in rgb_pos_set[pos]: rgb_jpegs[rslot] = jb
                            if pos in body_pos_set:
                                bimg = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
                                if not is_right: bimg = cv2.flip(bimg, 1)
                                bjb = _encode_jpeg(bimg, quality=82)
                                for bslot in body_pos_set[pos]: body_jpegs[bslot] = bjb
                    fi_cur += 1
                cap.release()

                valid_local = sorted(patches_by_pos.keys())
                patches = [patches_by_pos[p] for p in valid_local]
                if len(patches) < 3:
                    fail2 += 1; continue
                valid_rgb = [j for j in rgb_jpegs if j is not None]
                for rslot in range(n_rgb):
                    if rgb_jpegs[rslot] is None: rgb_jpegs[rslot] = valid_rgb[min(rslot, len(valid_rgb) - 1)]
                valid_body = [j for j in body_jpegs if j is not None]
                for bslot in range(n_body):
                    if body_jpegs[bslot] is None: body_jpegs[bslot] = valid_body[min(bslot, len(valid_body) - 1)]

                kps_all, go_all, hp_all, vit_all = [], [], [], []
                r_val = 1.0 if is_right else 0.0
                for b0 in range(0, len(patches), 8):
                    sub = patches[b0:b0 + 8]
                    batch = recursive_to({"img": torch.stack(sub), "right": torch.full((len(sub),), r_val, dtype=torch.float32)}, device)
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

                kps_3d = np.asarray(kps_all, np.float32)
                T = len(kps_3d)
                n6 = np.zeros((T, 3), np.float32); n5 = np.zeros((T, 3), np.float32)
                fa = np.zeros((T, 3), np.float32); fe = np.zeros((T, 3), np.float32)
                for t in range(T):
                    n6[t] = compute_palm_normal_svd(kps_3d[t], True, False)
                    n5[t] = compute_palm_normal_svd(kps_3d[t], True, True)
                    fa[t], fe[t] = _compute_finger_axes(kps_3d[t])
                vp_arr = np.asarray(valid_local, dtype=int)
                np.savez_compressed(
                    str(OUT_MM / f"{k}.npz"),
                    vit_feat=np.asarray(vit_all, np.float16), global_rot6=np.asarray(go_all, np.float16),
                    hand_pose90=np.asarray(hp_all, np.float16), kps_3d=kps_3d.astype(np.float16),
                    palm_n6=n6.astype(np.float16), palm_n5=n5.astype(np.float16),
                    f_axis=fa.astype(np.float16), f_ext=fe.astype(np.float16),
                    pose_body=s1["pose_body"][vp_arr], aux=s1["aux"][vp_arr],
                    frames=s1["frames"][vp_arr], meta=sp.astype(np.float16),
                )
                np.savez(
                    str(OUT_RGB / f"{k}.npz"),
                    hand_blob=np.concatenate(rgb_jpegs),
                    hand_lens=np.asarray([len(b) for b in rgb_jpegs], dtype=np.int32),
                    hand_pos=np.linspace(0, T - 1, n_rgb).round().astype(np.int16),
                    body_blob=np.concatenate(body_jpegs),
                    body_lens=np.asarray([len(b) for b in body_jpegs], dtype=np.int32),
                )
                try: s1p.unlink()
                except Exception: pass
                ok2 += 1
            except Exception as e:
                fail2 += 1
                if fail2 <= 8:
                    print(f"  [ERR] {k}: {str(e)[:100]}", flush=True)
            if idx_r % 100 == 0 or idx_r == len(todo_s2):
                print(f"  [Stage-2 GPU] {idx_r}/{len(todo_s2)} ok={ok2} fail={fail2} ({time.time()-t2:.1f}s)", flush=True)

    # Save manifest
    final_recs = []
    for r in dl_recs:
        k = r["cache_key"]
        if (OUT_MM / f"{k}.npz").exists() and (OUT_RGB / f"{k}.npz").exists():
            efds_valid = [e for e in r["efds"] if e in EFD_TAGS]
            final_recs.append({
                "cache_key": k, "md5": r["md5"], "lang": "DGS", "source": "MeineDGS",
                "gloss": r["gloss"], "split": "train_external",
                "palm_seq": r["palm_seq"],
                "efd_seq": efds_valid[:len(r["palm_seq"])] if efds_valid else ["hamextfingeru"],
                "has_non_dom": r.get("has_non_dom", False),
            })
    OUT_MAN.write_text(json.dumps(final_recs, indent=2, ensure_ascii=False), encoding="utf-8")
    fc = Counter(x["palm_seq"][0] for x in final_recs if len(x["palm_seq"]) == 1)
    print(f"\n[Fast MeineDGS COMPLETE in {(time.time()-t0)/60.0:.1f} min] Cached {len(final_recs)} clips! Single={dict(sorted(fc.items()))}", flush=True)


if __name__ == "__main__":
    main()
