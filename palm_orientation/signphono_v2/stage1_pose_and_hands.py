"""
Stage 1 Parallel CPU Extractor: Video Preprocessor + MediaPipe Pose (36D Forearm/Upper-Body) + Pose-Anchored Hands.

Runs across 8 CPU cores (~6-8 min for ALL 4,586 videos!) WITHOUT needing PyTorch, saving compact `.npz` files
(`~30 KB/video`, ~140 MB total) in `signphono_v2/cache_stage1_pose/`.
Stage 2 (`stage2_hamer_gpu.py`) then reads these exact pre-selected active frames & tight bboxes and runs ONLY
batched RTX 3050 FP16 HaMeR ViT-Huge (no redundant CPU MediaPipe pass!).
"""
import argparse
import atexit
import ctypes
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
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from signphono_v2.hamnosys_geometry import compute_palm_normal_svd
from signphono_v2.video_preprocessor import (
    build_gamma_lut,
    compute_clip_crop_and_exposure,
    hand_crop_sharpness,
    preprocess_frame,
)

_FLIP_X = np.array([-1.0, 1.0, 1.0], dtype=np.float32)


def _keep_windows_awake():
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        atexit.register(lambda: ctypes.windll.kernel32.SetThreadExecutionState(0x80000000))
    except Exception:
        pass


def _compute_2d_facing(lms_2d, is_right: bool) -> float:
    u = np.array([lms_2d[5].x - lms_2d[17].x, lms_2d[5].y - lms_2d[17].y], dtype=np.float32)
    v = np.array([lms_2d[9].x - lms_2d[0].x, lms_2d[9].y - lms_2d[0].y], dtype=np.float32)
    cz = float(u[0] * v[1] - u[1] * v[0])
    sc = float(np.linalg.norm(u) * np.linalg.norm(v)) + 1e-8
    cue = cz / sc
    return cue if is_right else -cue


def _extract_pose_body_vec(pose_lms, dom_side: str, dom_xy: Tuple[float, float],
                           nondom_xy: Optional[Tuple[float, float]]) -> np.ndarray:
    vec = np.zeros(36, dtype=np.float32)
    if pose_lms is None:
        return vec
    lm = pose_lms.landmark

    def pt(idx):
        return np.array([lm[idx].x, lm[idx].y, lm[idx].z], dtype=np.float32)

    l_sh, r_sh = pt(11), pt(12)
    origin = 0.5 * (l_sh + r_sh)
    sh_w = float(np.linalg.norm(l_sh[:2] - r_sh[:2])) + 1e-6

    is_right = (dom_side == "R")
    d_sh = pt(12 if is_right else 11)
    d_el = pt(14 if is_right else 13)
    d_wr = pt(16 if is_right else 15)
    nd_wr = pt(15 if is_right else 16)
    nose = pt(0)
    mouth = 0.5 * (pt(9) + pt(10))
    hip_mid = 0.5 * (pt(23) + pt(24))

    def norm_pt(p):
        q = (p - origin) / sh_w
        if not is_right:
            q[0] = -q[0]
        return q

    d_sh_n = norm_pt(d_sh)
    d_el_n = norm_pt(d_el)
    d_wr_n = norm_pt(d_wr)
    nd_wr_n = norm_pt(nd_wr)
    nose_n = norm_pt(nose)
    mouth_n = norm_pt(mouth)

    forearm = d_wr_n - d_el_n
    forearm /= float(np.linalg.norm(forearm)) + 1e-8
    upperarm = d_el_n - d_sh_n
    upperarm /= float(np.linalg.norm(upperarm)) + 1e-8

    sh_axis = norm_pt(l_sh if is_right else r_sh) - d_sh_n
    spine = origin - hip_mid
    spine_n = spine / (float(np.linalg.norm(spine)) + 1e-8)
    torso_n = np.cross(sh_axis, spine_n)
    torso_n /= float(np.linalg.norm(torso_n)) + 1e-8

    h2d = np.array([(dom_xy[0] - origin[0]) / sh_w, (dom_xy[1] - origin[1]) / sh_w], dtype=np.float32)
    if not is_right:
        h2d[0] = -h2d[0]
    rel_nose = h2d - nose_n[:2]
    rel_mouth = h2d - mouth_n[:2]
    rel_dsh = h2d - d_sh_n[:2]

    nd_present = 1.0 if nondom_xy is not None else 0.0
    if nondom_xy is not None:
        nd2d = np.array([(nondom_xy[0] - origin[0]) / sh_w, (nondom_xy[1] - origin[1]) / sh_w], dtype=np.float32)
        if not is_right:
            nd2d[0] = -nd2d[0]
        hand_diff = h2d - nd2d
        hand_dist = float(np.linalg.norm(hand_diff))
    else:
        nd2d = np.zeros(2, dtype=np.float32)
        hand_diff = np.zeros(2, dtype=np.float32)
        hand_dist = 2.0

    vec[:] = np.concatenate([
        d_wr_n, d_el_n, forearm, upperarm, torso_n, nd_wr_n,
        h2d, rel_nose, rel_mouth, rel_dsh, nd2d, hand_diff,
        np.array([
            nd_present, hand_dist,
            lm[16 if is_right else 15].visibility,
            lm[14 if is_right else 13].visibility,
            lm[15 if is_right else 16].visibility,
            sh_w,
        ], dtype=np.float32),
    ])
    return vec


_W_POSE_STATIC = None
_W_POSE_TRK = None
_W_HANDS_TRK = None


def _init_worker():
    """Initialize persistent MediaPipe models ONCE per worker process (avoids 13,000+ TFLite reloads!)."""
    global _W_POSE_STATIC, _W_POSE_TRK, _W_HANDS_TRK
    import mediapipe as mp
    _W_POSE_STATIC = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=0, min_detection_confidence=0.4)
    _W_POSE_TRK = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=0, min_detection_confidence=0.40)
    _W_HANDS_TRK = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=2, model_complexity=1, min_detection_confidence=0.40)


def _process_one_worker(task: Tuple[str, str, str, str, int, int]) -> Tuple[str, bool, str]:
    """Fast worker function using persistent per-process MediaPipe models at 256px (bboxes scaled to out_size=512)."""
    key, video_path, target_side, out_dir_str, max_active_frames, out_size = task
    out_p = Path(out_dir_str)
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
        # Pre-cap at 44 evenly spaced frames (~15-20fps on 2.5-3.5s clips; keeps exact src_idxs!)
        if orig_n > 44:
            src_idxs = np.linspace(0, orig_n - 1, 44).round().astype(int).tolist()
            raw_frames = [raw_frames[i] for i in src_idxs]
        else:
            src_idxs = list(range(orig_n))

        # Fast shoulder crop spec on 256px (stored with out_size=512 for crisp Stage-2 HaMeR!)
        spec_full = compute_clip_crop_and_exposure(raw_frames, _W_POSE_STATIC, fps=fps, out_size=out_size)
        spec_mp = type(spec_full)(**{**spec_full.__dict__, "out_size": 256})
        lut = build_gamma_lut(spec_full.gamma) if abs(spec_full.gamma - 1.0) > 0.02 else None
        clahe = cv2.createCLAHE(clipLimit=1.3, tileGridSize=(8, 8)) if spec_full.use_clahe else None

        per_frame = []
        side_wys = {"R": [], "L": []}

        for fi, fr_raw in enumerate(raw_frames):
            img = preprocess_frame(fr_raw, spec_mp, lut=lut, clahe=clahe)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            p_res = _W_POSE_TRK.process(rgb)
            h_res = _W_HANDS_TRK.process(rgb)

            pose_lms = p_res.pose_landmarks if (p_res and p_res.pose_landmarks) else None
            p_rw = p_lw = None
            if pose_lms is not None:
                lm = pose_lms.landmark
                if lm[16].visibility > 0.30:
                    p_rw = np.array([lm[16].x, lm[16].y], dtype=np.float32)
                if lm[15].visibility > 0.30:
                    p_lw = np.array([lm[15].x, lm[15].y], dtype=np.float32)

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
                        if min(dr, dl) < 0.22 and abs(dr - dl) > 0.04:
                            side = "R" if dr < dl else "L"
                        else:
                            side = "R" if mp_r else "L"
                        assigned = [(side, lms, wlms, wx, wy)]
                else:
                    if len(dets) == 2 and dets[0][4] == dets[1][4]:
                        order = sorted(range(2), key=lambda k: dets[k][2])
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
                    # Store bbox in out_size=512 coords for crisp Stage-2 HaMeR crops
                    bbox = np.array([min(xs_n) * out_size, min(ys_n) * out_size,
                                     max(xs_n) * out_size, max(ys_n) * out_size], dtype=np.float32)
                    bbox_256 = bbox * (256.0 / float(out_size))
                    bscale = float(max(max(xs_n) - min(xs_n), max(ys_n) - min(ys_n)))
                    wkps = np.array([[p.x, p.y, p.z] for p in wlms], dtype=np.float32)
                    hands_dict[side] = {
                        "bbox": bbox, "wx": wx, "wy": wy, "bscale": bscale,
                        "f2d": _compute_2d_facing(lms, is_right=(side == "R")),
                        "sharp": hand_crop_sharpness(img, bbox_256),
                        "wkps": wkps,
                    }
                    side_wys[side].append(wy)

            per_frame.append({"src_frame": src_idxs[fi], "pose_lms": pose_lms, "hands": hands_dict})

        spec = spec_full

        if target_side in ("R", "L"):
            dom_side = target_side if side_wys[target_side] else None
        else:
            nr, nl = len(side_wys["R"]), len(side_wys["L"])
            if nr == 0 and nl == 0:
                return key, False, "no_hand"
            elif nr == 0:
                dom_side = "L"
            elif nl == 0:
                dom_side = "R"
            else:
                er = 1.0 - float(np.percentile(side_wys["R"], 20))
                el = 1.0 - float(np.percentile(side_wys["L"], 20))
                mr = float(np.std(side_wys["R"])) if nr > 3 else 0.0
                ml = float(np.std(side_wys["L"])) if nl > 3 else 0.0
                if (
                    (nr < max(4, int(0.25 * nl)))
                    or (el > er + 0.09 and ml > 1.45 * max(mr, 0.012))
                    or (el > er + 0.03 and ml > 2.20 * max(mr, 0.018) and nl >= int(0.8 * nr))
                ):
                    dom_side = "L"
                else:
                    dom_side = "R"

        if dom_side is None:
            return key, False, "no_target_hand"
        other_side = "L" if dom_side == "R" else "R"

        cand_idx = [i for i, pf in enumerate(per_frame) if dom_side in pf["hands"]]
        if len(cand_idx) < 3:
            return key, False, "too_few_hand_frames"
        # v10 Fix: Prefix/suffix-only velocity-hysteresis trimming (NEVER deletes interior frames or low holds!)
        wys_all = np.array([per_frame[i]["hands"][dom_side]["wy"] for i in cand_idx], dtype=np.float32)
        wxs_all = np.array([per_frame[i]["hands"][dom_side]["wx"] for i in cand_idx], dtype=np.float32)
        wy_min, wy_max = float(wys_all.min()), float(wys_all.max())
        if (wy_max - wy_min) > 0.14 and wy_max > 0.68 and len(cand_idx) > 12:
            thr = min(0.84, wy_min + 0.80 * (wy_max - wy_min))
            spd = np.zeros(len(cand_idx), dtype=np.float32)
            for k_s in range(1, len(cand_idx)):
                dt = max(cand_idx[k_s] - cand_idx[k_s - 1], 1)
                spd[k_s] = float(np.hypot(wxs_all[k_s] - wxs_all[k_s - 1], wys_all[k_s] - wys_all[k_s - 1])) / dt
            act_pos = [k_s for k_s in range(len(cand_idx)) if (wys_all[k_s] <= thr) or (spd[k_s] > 0.020)]
            if len(act_pos) >= 6:
                k0 = max(0, act_pos[0] - 2)
                k1 = min(len(cand_idx) - 1, act_pos[-1] + 2)
                cand_idx = cand_idx[k0:k1 + 1]

        if len(cand_idx) > max_active_frames:
            sel = np.linspace(0, len(cand_idx) - 1, max_active_frames).round().astype(int)
            cand_idx = [cand_idx[j] for j in sel]

        bboxes, pose_vecs, aux_rows, frames_out, mp_kps = [], [], [], [], []
        for idx in cand_idx:
            pf = per_frame[idx]
            hd = pf["hands"][dom_side]
            nd = pf["hands"].get(other_side)
            pvec = _extract_pose_body_vec(
                pf["pose_lms"], dom_side,
                (hd["wx"], hd["wy"]),
                (nd["wx"], nd["wy"]) if nd is not None else None,
            )
            wk = hd["wkps"].copy()
            if dom_side == "L":
                wk *= _FLIP_X[None, :]
            bboxes.append(hd["bbox"])
            pose_vecs.append(pvec)
            mp_kps.append(wk)
            frames_out.append(int(pf["src_frame"]))
            aux_rows.append([
                min(hd["sharp"] / 500.0, 3.0),
                hd["bscale"],
                hd["f2d"],
                hd["wx"] if dom_side == "R" else (1.0 - hd["wx"]),
                hd["wy"],
                float(pf["src_frame"]) / max(float(orig_n - 1), 1.0),
                1.0 if nd is not None else 0.0,
                float(pvec[31]),
            ])

        spec_arr = np.array([
            spec.border_y0, spec.border_y1, spec.border_x0, spec.border_x1,
            spec.crop_cx, spec.crop_cy, spec.crop_side, float(spec.out_size),
            spec.gamma, 1.0 if spec.use_clahe else 0.0,
            float(spec.orig_w), float(spec.orig_h), spec.fps,
            1.0 if dom_side == "R" else 0.0, float(orig_n),
        ], dtype=np.float32)

        tmp_p = out_p / f"{key}.tmp.npz"
        np.savez_compressed(
            str(tmp_p),
            spec=spec_arr,
            frames=np.asarray(frames_out, dtype=np.int16),
            bboxes=np.asarray(bboxes, dtype=np.float16),
            pose_body=np.asarray(pose_vecs, dtype=np.float16),
            mp_kps_3d=np.asarray(mp_kps, dtype=np.float16),
            aux=np.asarray(aux_rows, dtype=np.float16),
        )
        os.replace(str(tmp_p), str(final_p))
        return key, True, "ok"
    except Exception as e:
        return key, False, str(e)[:120]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "signphono_v2" / "master_manifest.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "signphono_v2" / "cache_stage1_pose"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--max-frames", type=int, default=36)
    ap.add_argument("--out-size", type=int, default=512)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    _keep_windows_awake()
    out_p = Path(args.out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    items = json.loads(Path(args.manifest).read_text(encoding="utf-8"))

    # Prioritize blind test sets & val first, then rare tags & round-robin balanced across ALL 6 languages!
    pri_order = {"test_single_356": 0, "test_continuous": 1, "val": 2, "train": 3}
    lang_idx = {"ASL_WLASL": 0, "ISL": 1, "GSL": 2, "LSF": 3, "DGS": 4, "BSL": 5}
    per_lang_pos = {}
    ordered = []
    # Put rare-tag train clips (`ur`, `r`, `dr`) at very front of train!
    for it in items:
        sp = it.get("split", "train")
        pseq = it.get("palm_seq") or []
        is_rare = any(t in ("hampalmur", "hampalmr", "hampalmdr") for t in pseq) or it.get("is_mirrored_nondom", False)
        lg = it.get("lang", "DGS")
        cnt = per_lang_pos.get((sp, lg), 0)
        per_lang_pos[(sp, lg)] = cnt + 1
        # Key: (split_pri, 0 if rare else 1, round_robin_rank, lang_order)
        ordered.append(((pri_order.get(sp, 3), 0 if (sp == "train" and is_rare) else 1, cnt, lang_idx.get(lg, 9)), it))
    ordered.sort(key=lambda x: x[0])
    items = [it for _, it in ordered]

    tasks = []
    already = 0
    for it in items:
        k = it["cache_key"]
        if (out_p / f"{k}.npz").exists():
            already += 1
        else:
            tasks.append((k, it["video_path"], it.get("target_side", "dominant"), str(out_p), args.max_frames, args.out_size))

    if args.limit is not None:
        tasks = tasks[:int(args.limit)]
    print(f"[Stage1 Pose+Hands] Total={len(items)} | Cached={already} | Todo={len(tasks)} | Workers={args.workers}", flush=True)
    if not tasks:
        return

    t0 = time.time()
    ok = fail = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker) as ex:
        futs = [ex.submit(_process_one_worker, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            k, success, msg = fut.result()
            if success:
                ok += 1
            else:
                fail += 1
            if idx % 200 == 0 or idx == len(tasks):
                dt = time.time() - t0
                rate = idx / max(dt, 1e-3)
                eta = (len(tasks) - idx) / max(rate, 1e-6) / 60.0
                print(f"  [{idx:4d}/{len(tasks)}] ok={ok} fail={fail} | {rate:.2f} vid/s | ETA={eta:.1f} min", flush=True)

    print(f"[Stage1 DONE] {(time.time()-t0)/60.0:.1f} min | ok={ok} fail={fail}", flush=True)


if __name__ == "__main__":
    main()
