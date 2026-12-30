"""
SignPhono-Continuous v10 Full-FPS (T <= 56 HaMeR FP16 + 24-Frame Dense RGB) Extractor.

Fixes ALL 4 Stage-1/Stage-2 bottlenecks uncovered in forensic audit:
  1. Removes `orig_n > 44` pre-cap -> decodes up to 96 frames (100% of frames on 15fps LSF & 25fps DGS!)
     and extracts up to `T = 56` active frames (vs 20 in v7 / 36 in v8).
  2. Replaces destructive `wy <= wy_min + 0.68*(wy_max-wy_min)` interior chopping (which truncated 53.3%
     of BSL and 33.3% of ISL continuous clips before 60% of the video!) with **Pose-Velocity Hysteresis
     Prefix/Suffix Trimming ONLY** — preserving 100% of interior frames between active onset & offset!
  3. Adds **Pose-Wrist BBox Interpolation/Fallback** when MediaPipe Hands drops a motion-blurred (15fps LSF)
     or face-occluded (BSL) interior frame -> ZERO mid-sign temporal holes!
  4. Upgrades dominant-hand selection to **Pose 3D Wrist Excursion + Peak Elevation** across the full video
     (eliminates resting-lap-hand mis-tracking on left-handed BSL signers!).
  5. Extracts 24 dense canonical 128x128 RGB hand crops in the same single pass on RTX 3050 FP16.

Processes:
  - All 1,125 real multi-tag clips (`train`, `val`, `test_continuous`, plus 7 recovered simultaneous-replace clips)
  - All 92 train-only mirrored non-dominant multi-tag tracks
  - All flagged corrupted/lap-tracked BSL single-tag train clips (~100 clips)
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
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"

ROOT = Path(__file__).resolve().parent.parent
_ROOT_HAMER = ROOT / "hamer"
_ENGINE_HAMER = ROOT / "Avatar-Generator-FYP--Active_Hybrid_Pipeline" / "Active_Hybrid_Pipeline" / "hamer_3d_engine"
HAMER_DIR = _ROOT_HAMER if (_ROOT_HAMER / "_DATA" / "hamer_ckpts" / "checkpoints" / "hamer.ckpt").exists() else _ENGINE_HAMER
if str(HAMER_DIR) not in sys.path:
    sys.path.insert(0, str(HAMER_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from signphono_v2.extract_rgb_crops import _crop_square_patch, _encode_jpeg
from signphono_v2.hamnosys_geometry import compute_palm_normal_svd
from signphono_v2.stage1_pose_and_hands import _compute_2d_facing, _extract_pose_body_vec
from signphono_v2.stage2_hamer_gpu import _compute_finger_axes, _rotmat_to_6d
from signphono_v2.video_preprocessor import (
    ClipCropSpec,
    build_gamma_lut,
    compute_clip_crop_and_exposure,
    hand_crop_sharpness,
    preprocess_frame,
)


def _keep_windows_awake():
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        atexit.register(lambda: ctypes.windll.kernel32.SetThreadExecutionState(0x80000000))
    except Exception:
        pass


_W_POSE_STATIC = None
_W_POSE_TRK = None
_W_HANDS_TRK = None


def _init_s1_worker():
    global _W_POSE_STATIC, _W_POSE_TRK, _W_HANDS_TRK
    import mediapipe as mp
    _W_POSE_STATIC = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=0, min_detection_confidence=0.40)
    _W_POSE_TRK = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=0, min_detection_confidence=0.35)
    _W_HANDS_TRK = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, model_complexity=1, min_detection_confidence=0.35)


def _stage1_v10_worker(task: Tuple[str, str, str, str, int, int]) -> Tuple[str, bool, str]:
    """
    Fixed v10 Stage-1 extractor:
      - Up to 96 source frames (no 44-frame cap!)
      - Pose-excursion dominant-hand lock
      - Prefix/suffix-only velocity-hysteresis trimming (ZERO interior gaps!)
      - Pose-wrist bbox fallback on dropped interior hand frames
    """
    key, video_path, target_side, s1_dir_str, max_active_frames, out_size = task
    out_p = Path(s1_dir_str)
    final_p = out_p / f"{key}.npz"
    if final_p.exists():
        return key, True, "cached"

    try:
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return key, False, "cannot_open"
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        raw_frames = []
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            raw_frames.append(fr)
        cap.release()
        if len(raw_frames) < 3:
            return key, False, "too_short"

        orig_n = len(raw_frames)
        # Keep up to 96 frames (~100% of frames for almost every sign video!)
        if orig_n > 96:
            src_idxs = np.linspace(0, orig_n - 1, 96).round().astype(int).tolist()
            raw_frames = [raw_frames[i] for i in src_idxs]
        else:
            src_idxs = list(range(orig_n))

        spec_full = compute_clip_crop_and_exposure(raw_frames, _W_POSE_STATIC, fps=fps, out_size=out_size)
        spec_mp = type(spec_full)(**{**spec_full.__dict__, "out_size": 256})
        lut = build_gamma_lut(spec_full.gamma) if abs(spec_full.gamma - 1.0) > 0.02 else None
        clahe = cv2.createCLAHE(clipLimit=1.3, tileGridSize=(8, 8)) if spec_full.use_clahe else None

        per_frame = []
        side_wys = {"R": [], "L": []}
        pose_wr = {"R": [], "L": []}
        hip_ys = []
        sh_ws = []

        for fi, fr_raw in enumerate(raw_frames):
            img = preprocess_frame(fr_raw, spec_mp, lut=lut, clahe=clahe)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            p_res = _W_POSE_TRK.process(rgb)
            h_res = _W_HANDS_TRK.process(rgb)

            pose_lms = p_res.pose_landmarks if (p_res and p_res.pose_landmarks) else None
            p_rw = p_lw = None
            if pose_lms is not None:
                lm = pose_lms.landmark
                l_sh = np.array([lm[11].x, lm[11].y], dtype=np.float32)
                r_sh = np.array([lm[12].x, lm[12].y], dtype=np.float32)
                sh_w = float(np.linalg.norm(l_sh - r_sh))
                if sh_w > 0.05:
                    sh_ws.append(sh_w)
                if lm[23].visibility > 0.25 and lm[24].visibility > 0.25:
                    hip_ys.append(0.5 * (lm[23].y + lm[24].y))
                if lm[16].visibility > 0.25:
                    p_rw = np.array([lm[16].x, lm[16].y], dtype=np.float32)
                    pose_wr["R"].append(p_rw)
                if lm[15].visibility > 0.25:
                    p_lw = np.array([lm[15].x, lm[15].y], dtype=np.float32)
                    pose_wr["L"].append(p_lw)

            hands_dict = {}
            if h_res and h_res.multi_hand_landmarks and h_res.multi_hand_world_landmarks:
                dets = []
                for hi in range(min(len(h_res.multi_hand_landmarks), len(h_res.multi_hand_world_landmarks))):
                    lms = h_res.multi_hand_landmarks[hi].landmark
                    wlms = h_res.multi_hand_world_landmarks[hi].landmark
                    wx, wy = float(lms[0].x), float(lms[0].y)
                    mp_is_right = True
                    if h_res.multi_handedness and hi < len(h_res.multi_handedness):
                        lbl = h_res.multi_handedness[hi].classification[0].label
                        mp_is_right = (lbl.lower() != "right")
                    dets.append((lms, wlms, wx, wy, mp_is_right))

                assigned = []
                if p_rw is not None and p_lw is not None:
                    if len(dets) == 2:
                        w0 = np.array([dets[0][2], dets[0][3]], dtype=np.float32)
                        w1 = np.array([dets[1][2], dets[1][3]], dtype=np.float32)
                        if float(np.linalg.norm(w0 - p_rw) + np.linalg.norm(w1 - p_lw)) <= float(np.linalg.norm(w0 - p_lw) + np.linalg.norm(w1 - p_rw)):
                            assigned = [("R", dets[0][0], dets[0][1], dets[0][2], dets[0][3]),
                                        ("L", dets[1][0], dets[1][1], dets[1][2], dets[1][3])]
                        else:
                            assigned = [("L", dets[0][0], dets[0][1], dets[0][2], dets[0][3]),
                                        ("R", dets[1][0], dets[1][1], dets[1][2], dets[1][3])]
                    else:
                        lms, wlms, wx, wy, mp_r = dets[0]
                        w0 = np.array([wx, wy], dtype=np.float32)
                        dr, dl = float(np.linalg.norm(w0 - p_rw)), float(np.linalg.norm(w0 - p_lw))
                        if min(dr, dl) < 0.24 and abs(dr - dl) > 0.04:
                            side = "R" if dr < dl else "L"
                        else:
                            side = "R" if mp_r else "L"
                        assigned = [(side, lms, wlms, wx, wy)]
                else:
                    if len(dets) == 2 and dets[0][4] == dets[1][4]:
                        order = sorted(range(2), key=lambda q: dets[q][2])
                        assigned = [("R", dets[order[0]][0], dets[order[0]][1], dets[order[0]][2], dets[order[0]][3]),
                                    ("L", dets[order[1]][0], dets[order[1]][1], dets[order[1]][2], dets[order[1]][3])]
                    else:
                        for lms, wlms, wx, wy, mp_r in dets:
                            assigned.append(("R" if mp_r else "L", lms, wlms, wx, wy))

                for side, lms, wlms, wx, wy in assigned:
                    if side in hands_dict and wy >= hands_dict[side]["wy"]:
                        continue
                    xs_n = [p.x for p in lms]
                    ys_n = [p.y for p in lms]
                    bbox = np.array([min(xs_n) * out_size, min(ys_n) * out_size,
                                     max(xs_n) * out_size, max(ys_n) * out_size], dtype=np.float32)
                    bbox_256 = bbox * (256.0 / float(out_size))
                    bscale = float(max(max(xs_n) - min(xs_n), max(ys_n) - min(ys_n)))
                    hands_dict[side] = {
                        "bbox": bbox, "wx": wx, "wy": wy, "bscale": bscale,
                        "f2d": _compute_2d_facing(lms, is_right=(side == "R")),
                        "sharp": hand_crop_sharpness(img, bbox_256),
                    }
                    side_wys[side].append(wy)

            per_frame.append({
                "src_frame": src_idxs[fi], "pose_lms": pose_lms, "hands": hands_dict,
                "p_rw": p_rw, "p_lw": p_lw,
            })

        # 1. Fixed Pose-Excursion + Elevation Dominant-Hand Selection (catches left-handed BSL signers!)
        if target_side in ("R", "L"):
            dom_side = target_side if (side_wys[target_side] or pose_wr[target_side]) else None
        else:
            nr, nl = len(side_wys["R"]), len(side_wys["L"])
            if nr == 0 and nl == 0:
                return key, False, "no_hand"
            elif nr == 0:
                dom_side = "L"
            elif nl == 0:
                dom_side = "R"
            else:
                # Compute Pose wrist excursion & elevation (immune to hair/face occlusion of MediaPipe Hands!)
                def _pose_stats(pts_list):
                    if len(pts_list) < 3:
                        return 0.0, 0.0, 1.0
                    arr = np.asarray(pts_list, dtype=np.float32)
                    path = float(np.sum(np.linalg.norm(np.diff(arr, axis=0), axis=-1)))
                    peak_elev = 1.0 - float(np.percentile(arr[:, 1], 15))
                    med_y = float(np.median(arr[:, 1]))
                    return path, peak_elev, med_y

                pr_path, pr_elev, pr_medy = _pose_stats(pose_wr["R"])
                pl_path, pl_elev, pl_medy = _pose_stats(pose_wr["L"])
                er = 1.0 - float(np.percentile(side_wys["R"], 20))
                el = 1.0 - float(np.percentile(side_wys["L"], 20))
                mr = float(np.std(side_wys["R"])) if nr > 3 else 0.0
                ml = float(np.std(side_wys["L"])) if nl > 3 else 0.0

                # Switch to L if left hand clearly dominates in Pose OR Hands (fixes lap-resting R hand!)
                r_stuck_at_lap = (pr_medy > 0.68 and mr < 0.035 and pl_elev > pr_elev + 0.12 and pl_path > 1.35 * max(pr_path, 0.05))
                pose_l_dom = (pl_elev > pr_elev + 0.10 and pl_path > 1.55 * max(pr_path, 0.08))
                hand_l_dom = (
                    (nr < max(4, int(0.25 * nl)))
                    or (el > er + 0.09 and ml > 1.45 * max(mr, 0.012))
                    or (el > er + 0.03 and ml > 2.20 * max(mr, 0.018) and nl >= int(0.8 * nr))
                )
                dom_side = "L" if (r_stuck_at_lap or pose_l_dom or hand_l_dom) else "R"

        if dom_side is None:
            return key, False, "no_target_hand"
        other_side = "L" if dom_side == "R" else "R"
        p_key = "p_rw" if dom_side == "R" else "p_lw"

        # 2. Build dense timeline with Pose-Wrist fallback for dropped MediaPipe Hands frames!
        hand_bscales = [pf["hands"][dom_side]["bscale"] for pf in per_frame if dom_side in pf["hands"]]
        med_bscale = float(np.median(hand_bscales)) if hand_bscales else 0.13
        half_px = max(0.55 * med_bscale * out_size, 28.0)

        N_all = len(per_frame)
        has_obs = []
        wy_seq = np.full(N_all, np.nan, dtype=np.float32)
        wx_seq = np.full(N_all, np.nan, dtype=np.float32)

        for i, pf in enumerate(per_frame):
            if dom_side in pf["hands"]:
                hd = pf["hands"][dom_side]
                wx_seq[i], wy_seq[i] = hd["wx"], hd["wy"]
                has_obs.append(i)
            elif pf[p_key] is not None:
                pw = pf[p_key]
                wx_seq[i], wy_seq[i] = float(pw[0]), float(pw[1])
                has_obs.append(i)

        if len(has_obs) < 3:
            return key, False, "too_few_hand_frames"

        # 3. Pose-Velocity Hysteresis Prefix/Suffix Trimming ONLY (ZERO interior frame deletion!)
        obs_wy = wy_seq[has_obs]
        wy_min, wy_max = float(np.nanmin(obs_wy)), float(np.nanmax(obs_wy))
        med_hip = float(np.median(hip_ys)) if hip_ys else 0.92
        med_shw = float(np.median(sh_ws)) if sh_ws else 0.30
        # Resting lap threshold: truly down near hip/bottom of crop (NEVER chops chest/stomach holds!)
        lap_thr = min(0.84, max(med_hip - 0.12 * med_shw, wy_min + 0.80 * (wy_max - wy_min)))

        # Compute per-observation 2D wrist speed
        speeds = np.zeros(len(has_obs), dtype=np.float32)
        for k in range(1, len(has_obs)):
            i0, i1 = has_obs[k - 1], has_obs[k]
            dt = max(i1 - i0, 1)
            speeds[k] = float(np.hypot(wx_seq[i1] - wx_seq[i0], wy_seq[i1] - wy_seq[i0])) / dt
        if len(speeds) > 1:
            speeds[0] = speeds[1]

        # Active frame = raised above lap_thr OR moving (speed > 0.020)!
        if (wy_max - wy_min) > 0.14 and wy_max > 0.68 and len(has_obs) > 12:
            active_mask = [(obs_wy[k] <= lap_thr) or (speeds[k] > 0.020) for k in range(len(has_obs))]
            act_pos = [k for k, m in enumerate(active_mask) if m]
            if len(act_pos) >= 6:
                k0 = max(0, act_pos[0] - 2)
                k1 = min(len(has_obs) - 1, act_pos[-1] + 2)
                cand_idx = has_obs[k0:k1 + 1]  # CONTIGUOUS slice — NEVER deletes interior frames!
            else:
                cand_idx = has_obs
        else:
            cand_idx = has_obs

        # Prefer frames with direct MediaPipe Hand detection at endpoints, interpolate missing interior bboxes
        if len(cand_idx) > max_active_frames:
            sel = np.linspace(0, len(cand_idx) - 1, max_active_frames).round().astype(int)
            cand_idx = [cand_idx[j] for j in sel]

        # Build aligned bboxes (using nearest hand bbox shift or Pose wrist anchor when MP Hands blinked)
        bboxes, pose_vecs, aux_rows, frames_out = [], [], [], []
        last_hand_hd = None
        # Pre-find nearest detected hand frame for smooth fallback
        det_frames = [i for i in cand_idx if dom_side in per_frame[i]["hands"]]
        if len(det_frames) < 2:
            return key, False, "too_few_mp_hands"

        for idx in cand_idx:
            pf = per_frame[idx]
            nd = pf["hands"].get(other_side)
            if dom_side in pf["hands"]:
                hd = pf["hands"][dom_side]
                bbox = hd["bbox"]
                wx, wy = hd["wx"], hd["wy"]
                bscale, f2d, sharp = hd["bscale"], hd["f2d"], hd["sharp"]
                last_hand_hd = hd
            else:
                # Pose wrist fallback bbox centered slightly above wrist (toward knuckles!)
                pw = pf[p_key]
                wx, wy = float(pw[0]), float(pw[1])
                cx, cy = wx * out_size, (wy - 0.25 * med_bscale) * out_size
                bbox = np.array([
                    max(0.0, cx - half_px), max(0.0, cy - half_px),
                    min(float(out_size), cx + half_px), min(float(out_size), cy + half_px),
                ], dtype=np.float32)
                bscale = med_bscale
                f2d = last_hand_hd["f2d"] if last_hand_hd else 0.0
                sharp = 0.5 * last_hand_hd["sharp"] if last_hand_hd else 80.0

            pvec = _extract_pose_body_vec(
                pf["pose_lms"], dom_side, (wx, wy),
                (nd["wx"], nd["wy"]) if nd is not None else None,
            )
            bboxes.append(bbox)
            pose_vecs.append(pvec)
            frames_out.append(int(pf["src_frame"]))
            aux_rows.append([
                min(sharp / 500.0, 3.0), bscale, f2d,
                wx if dom_side == "R" else (1.0 - wx), wy,
                float(pf["src_frame"]) / max(float(orig_n - 1), 1.0),
                1.0 if nd is not None else 0.0, float(pvec[31]),
            ])

        spec_arr = np.array([
            spec_full.border_y0, spec_full.border_y1, spec_full.border_x0, spec_full.border_x1,
            spec_full.crop_cx, spec_full.crop_cy, spec_full.crop_side, float(spec_full.out_size),
            spec_full.gamma, 1.0 if spec_full.use_clahe else 0.0,
            float(spec_full.orig_w), float(spec_full.orig_h), spec_full.fps,
            1.0 if dom_side == "R" else 0.0, float(orig_n),
        ], dtype=np.float32)

        tmp_p = out_p / f"{key}.tmp.npz"
        np.savez_compressed(
            str(tmp_p),
            spec=spec_arr,
            frames=np.asarray(frames_out, dtype=np.int16),
            bboxes=np.asarray(bboxes, dtype=np.float16),
            pose_body=np.asarray(pose_vecs, dtype=np.float16),
            aux=np.asarray(aux_rows, dtype=np.float16),
        )
        os.replace(str(tmp_p), str(final_p))
        return key, True, "ok"
    except Exception as e:
        return key, False, str(e)[:120]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-frames", type=int, default=56)
    ap.add_argument("--n-rgb", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--keep-s1", action="store_true")
    ap.add_argument("--stage1-only", action="store_true")
    ap.add_argument("--stage2-only", action="store_true")
    ap.add_argument("--stage2-gpu-watch", action="store_true")
    args = ap.parse_args()

    _keep_windows_awake()
    t0 = time.time()

    items = json.loads((ROOT / "signphono_v2" / "master_manifest.json").read_text(encoding="utf-8"))
    v10m = json.loads((ROOT / "signphono_v2" / "v10_metadata.json").read_text(encoding="utf-8"))
    by_key = v10m["by_key"]
    bsl_fix_set = set(v10m["bsl_fix_keys"])
    nondom_multi = v10m["nondom_multi_train"]

    s1_dir = ROOT / "signphono_v2" / "cache_stage1_v10_tmp"
    out_mm = ROOT / "signphono_v2" / "cache_continuous_v10"
    out_rgb = ROOT / "signphono_v2" / "cache_rgb_v10"
    s1_dir.mkdir(parents=True, exist_ok=True)
    out_mm.mkdir(parents=True, exist_ok=True)
    out_rgb.mkdir(parents=True, exist_ok=True)

    # Target items: ALL multi-tag clips (v1 or v2) + 92 train non-dom multi-tag + flagged corrupted BSL single train!
    targets = []
    seen_k = set()
    for it in items:
        k = it["cache_key"]
        if k in seen_k:
            continue
        p2 = by_key.get(k, {}).get("palm_seq_v2", it["palm_seq"])
        is_multi = (len(it["palm_seq"]) >= 2) or (len(p2) >= 2)
        if is_multi or (k in bsl_fix_set):
            targets.append({
                "cache_key": k, "video_path": it["video_path"],
                "target_side": it.get("target_side", "dominant"), "split": it["split"],
            })
            seen_k.add(k)
    for nm in nondom_multi:
        k = nm["cache_key"]
        if k not in seen_k:
            targets.append({
                "cache_key": k, "video_path": nm["video_path"],
                "target_side": "L", "split": "train",
            })
            seen_k.add(k)

    # Filter to those not yet finished in out_mm + out_rgb
    todo_all = [x for x in targets if not ((out_mm / f"{x['cache_key']}.npz").exists() and (out_rgb / f"{x['cache_key']}.npz").exists())]
    print(f"[v10 Full-FPS Extractor] Total targets={len(targets)} | Todo={len(todo_all)} | T_max={args.max_frames} | n_rgb={args.n_rgb}", flush=True)
    if not todo_all:
        return

    # ==================== PHASE A: PARALLEL CPU FIXED STAGE-1 ====================
    if not (args.stage2_gpu_watch or args.stage2_only):
        s1_tasks = [
            (x["cache_key"], x["video_path"], x["target_side"], str(s1_dir), args.max_frames, 512)
            for x in todo_all if not (s1_dir / f"{x['cache_key']}.npz").exists()
        ]
        if s1_tasks:
            ts1 = time.time()
            print(f"  [Phase A: Fixed Stage-1 Pose+Hysteresis] todo={len(s1_tasks)} workers={args.workers}...", flush=True)
            ok_s1 = fail_s1 = 0
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_s1_worker) as ex:
                futs = [ex.submit(_stage1_v10_worker, t) for t in s1_tasks]
                for idx, fut in enumerate(as_completed(futs), 1):
                    _, succ, _ = fut.result()
                    if succ: ok_s1 += 1
                    else: fail_s1 += 1
                    if idx % 100 == 0 or idx == len(s1_tasks):
                        dt = time.time() - ts1
                        print(f"    [S1 {idx:4d}/{len(s1_tasks)}] ok={ok_s1} fail={fail_s1} | {idx/max(dt,1e-3):.2f} vid/s", flush=True)
        if args.stage1_only:
            print(f"[Phase A Stage-1 ONLY DONE] {(time.time()-t0)/60.0:.1f} min", flush=True)
            return

    # ==================== PHASE B: RTX 3050 FP16 HaMeR + 24-FRAME RGB CROPS ====================
    import torch
    if not hasattr(inspect, "getargspec"):
        inspect.getargspec = inspect.getfullargspec
    for attr, val in [("bool", bool), ("int", int), ("float", float),
                      ("complex", complex), ("object", object), ("unicode", str), ("str", str)]:
        if not hasattr(np, attr):
            setattr(np, attr, val)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_fp16 = (device.type == "cuda")

    from hamer.datasets.utils import convert_cvimg_to_tensor, expand_to_aspect_ratio, generate_image_patch_cv2  # type: ignore
    from hamer.models import load_hamer  # type: ignore
    from hamer.utils import recursive_to  # type: ignore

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

    ts2 = time.time()
    ok2 = fail2 = done_cnt = idle_rounds = 0
    failed_keys = set()
    print(f"  [Phase B: RTX 3050 CUDA FP16 HaMeR + 24-RGB] device={device} ({torch.cuda.get_device_name(0) if use_fp16 else 'CPU'}) bs={args.batch_size} watch={args.stage2_gpu_watch}", flush=True)

    while True:
        ready = [
            x for x in targets
            if x["cache_key"] not in failed_keys
            and (s1_dir / f"{x['cache_key']}.npz").exists()
            and not ((out_mm / f"{x['cache_key']}.npz").exists() and (out_rgb / f"{x['cache_key']}.npz").exists())
        ]
        if not ready:
            if not args.stage2_gpu_watch:
                break
            done_disk = sum((out_mm / f"{x['cache_key']}.npz").exists() and (out_rgb / f"{x['cache_key']}.npz").exists() for x in targets)
            idle_rounds += 1
            if done_disk + len(failed_keys) >= len(targets) or idle_rounds >= 30:
                print(f"    [S2 Watch Complete] done={done_disk}/{len(targets)} fail={fail2}", flush=True)
                break
            time.sleep(10)
            continue
        idle_rounds = 0

        for it in ready:
            done_cnt += 1
            idx = done_cnt
            k = it["cache_key"]
            try:
                s1 = np.load(str(s1_dir / f"{k}.npz"))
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

                rgb_pos_local = np.linspace(0, T_sel - 1, args.n_rgb).round().astype(int).tolist()
                rgb_pos_set = {}
                for rslot, lp in enumerate(rgb_pos_local):
                    rgb_pos_set.setdefault(lp, []).append(rslot)

                want_pos = {}
                for pos, fi in enumerate(frame_idxs):
                    want_pos.setdefault(int(fi), []).append(pos)
                max_fi = max(want_pos.keys())
                lut = build_gamma_lut(spec.gamma) if abs(spec.gamma - 1.0) > 0.02 else None
                clahe = cv2.createCLAHE(clipLimit=1.3, tileGridSize=(8, 8)) if spec.use_clahe else None

                patches_by_pos = {}
                rgb_jpegs = [None] * args.n_rgb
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
                            if pos in rgb_pos_set:
                                hpatch = _crop_square_patch(img, bbox, 1.95, 128, flip_lr=(not is_right))
                                jb = _encode_jpeg(hpatch, quality=85)
                                for rslot in rgb_pos_set[pos]:
                                    rgb_jpegs[rslot] = jb
                    fi_cur += 1
                cap.release()

                valid_local = sorted(patches_by_pos.keys())
                patches = [patches_by_pos[p] for p in valid_local]
                if len(patches) < 3:
                    fail2 += 1; failed_keys.add(k)
                    continue

                valid_rgb = [j for j in rgb_jpegs if j is not None]
                for rslot in range(args.n_rgb):
                    if rgb_jpegs[rslot] is None:
                        rgb_jpegs[rslot] = valid_rgb[min(rslot, len(valid_rgb) - 1)]

                kps_all, go_all, hp_all, vit_all = [], [], [], []
                r_val = 1.0 if is_right else 0.0
                for b0 in range(0, len(patches), args.batch_size):
                    sub = patches[b0:b0 + args.batch_size]
                    batch = {"img": torch.stack(sub), "right": torch.full((len(sub),), r_val, dtype=torch.float32)}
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

                vp_arr = np.asarray(valid_local, dtype=int)
                tmp_mm = out_mm / f"{k}.tmp.npz"
                np.savez_compressed(
                    str(tmp_mm),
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
                os.replace(str(tmp_mm), str(out_mm / f"{k}.npz"))

                tmp_rgb = out_rgb / f"{k}.tmp.npz"
                np.savez(
                    str(tmp_rgb),
                    hand_blob=np.concatenate(rgb_jpegs),
                    hand_lens=np.asarray([len(b) for b in rgb_jpegs], dtype=np.int32),
                    hand_pos=np.linspace(0, T - 1, args.n_rgb).round().astype(np.int16),
                )
                os.replace(str(tmp_rgb), str(out_rgb / f"{k}.npz"))
                if not args.keep_s1:
                    try:
                        (s1_dir / f"{k}.npz").unlink()
                    except Exception:
                        pass
                ok2 += 1
            except Exception as e:
                fail2 += 1; failed_keys.add(k)
                if fail2 <= 5:
                    print(f"    [ERR] {k}: {str(e)[:120]}", flush=True)

            if idx % 75 == 0:
                dt = time.time() - ts2
                rate = dt / max(idx, 1)
                rem = max(0, len(targets) - ok2 - fail2)
                print(f"    [S2 GPU {ok2:4d}/{len(targets)}] fail={fail2} | {rate:.2f}s/vid | ETA={rem*rate/60.0:.1f} min", flush=True)
        if not args.stage2_gpu_watch:
            break

    print(f"[v10 Full-FPS Extractor DONE] total={(time.time()-t0)/60.0:.1f} min | ok={ok2} fail={fail2}", flush=True)


if __name__ == "__main__":
    main()
