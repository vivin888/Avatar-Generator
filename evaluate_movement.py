#!/usr/bin/env python3
"""
Standalone DGS-Only Movement Accuracy Evaluator
Evaluates ONLY the Movement module (AttentionBiGRU_V6 + Neuro-Symbolic Fusion)
against DGS ground truth without requiring ISL data or hamer.ckpt.
"""

import os
import sys
import json
import argparse
import cv2
import torch
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE_DIR, "pipeline_engine"))
sys.path.insert(0, os.path.join(BASE_DIR, "heuristics"))

import local_hamer_pipeline as lhp


def load_movement_engine(weights_path=None):
    """Loads only Model B (v8/v7 movement weights), encoders, and MediaPipe HandLandmarker."""
    weights_dir = os.path.join(BASE_DIR, "weights")
    enc_path = os.path.join(weights_dir, "v7_encoders.json")
    if weights_path:
        model_b_path = weights_path if os.path.isabs(weights_path) else os.path.join(BASE_DIR, weights_path)
    else:
        v8_model_b_path = os.path.join(weights_dir, "v8_movement_attention_bigru-augmented.pth")
        model_b_path = v8_model_b_path if os.path.exists(v8_model_b_path) else os.path.join(weights_dir, "v8_movement_attention_bigru.pth")
    print(f"[Movement Eval] Loading Movement weights: {os.path.basename(model_b_path)}")
    task_path = os.path.join(weights_dir, "hand_landmarker.task")

    with open(enc_path, "r", encoding="utf-8") as f:
        enc = json.load(f)

    pipeline = lhp.LocalHaMeRPipeline.__new__(lhp.LocalHaMeRPipeline)
    pipeline.mv_classes = enc["movement_classes"]
    pipeline.model_b = lhp.AttentionBiGRU_V6(
        in_channels=18, hidden_dim=128, num_classes=len(pipeline.mv_classes), num_heads=4
    )
    pipeline.model_b.load_state_dict(torch.load(model_b_path, map_location="cpu"))
    pipeline.model_b.eval()

    pipeline.task_path = task_path
    return pipeline, task_path


def _create_video_detector(task_path):
    """Creates a per-video HandLandmarker in RunningMode.VIDEO for clean temporal tracking."""
    return mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=task_path),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.35,
            min_tracking_confidence=0.35,
        )
    )


def predict_dgs_movement(pipeline, task_path, video_path):
    """Runs the updated Movement module on a single video (48 frames + VIDEO mode + stroke slice + TTA)."""
    detector = _create_video_detector(task_path) if isinstance(task_path, str) else task_path
    own_detector = isinstance(task_path, str)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, total_frames // 48) if total_frames > 52 else 1

    frame_items, raw_2d, raw_3d, tips_3d = [], [], [], []
    f_idx = 0
    last_ts = -1
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        f_idx += 1
        if stride > 1 and (f_idx % stride != 0):
            continue

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if own_detector:
            ts_ms = max(last_ts + 1, int(round((f_idx / fps) * 1000.0)))
            last_ts = ts_ms
            res = detector.detect_for_video(mp_img, ts_ms)
        else:
            res = detector.detect(mp_img)
        if not res.hand_landmarks:
            continue

        hands_data = []
        for i, lms in enumerate(res.hand_landmarks):
            xs = [p.x * w for p in lms]
            ys = [p.y * h for p in lms]
            bx0, bx1 = max(0, min(xs)), min(w, max(xs))
            by0, by1 = max(0, min(ys)), min(h, max(ys))
            area = (bx1 - bx0) * (by1 - by0)
            px, py = max((bx1 - bx0) * 0.2, 15), max((by1 - by0) * 0.2, 15)
            is_right = (
                res.handedness[i][0].category_name == "Right"
                if (res.handedness and i < len(res.handedness))
                else True
            )
            hands_data.append({
                "box": [max(0, bx0 - px), max(0, by0 - py), min(w, bx1 + px), min(h, by1 + py)],
                "area": area,
                "is_right": is_right,
                "wrist_2d": (lms[0].x, lms[0].y),
                "lms": lms,
            })

        right_hands = [hd for hd in hands_data if hd["is_right"]]
        dom = max(right_hands, key=lambda d: d["area"]) if right_hands else max(hands_data, key=lambda d: d["area"])

        frame_items.append({"rgb": rgb, "box": dom["box"], "is_right": dom["is_right"]})
        raw_2d.append(dom["wrist_2d"])
        kps = np.array([[p.x, p.y, p.z] for p in dom["lms"]], dtype=np.float32)
        raw_3d.append(kps[0])
        tips_3d.append(kps[[4, 8, 12, 16, 20]] - kps[0])
    cap.release()
    if own_detector:
        detector.close()

    if len(frame_items) < 4:
        return "hamnomotion", None

    if len(frame_items) > 48:
        sel = np.linspace(0, len(frame_items) - 1, 48, dtype=int)
        frame_items = [frame_items[i] for i in sel]
        raw_2d = [raw_2d[i] for i in sel]
        raw_3d = [raw_3d[i] for i in sel]
        tips_3d = [tips_3d[i] for i in sel]

    n = len(frame_items)
    r3_arr = np.array(raw_3d)
    vels = np.array([0.0] + [float(np.linalg.norm(r3_arr[t] - r3_arr[t - 1])) for t in range(1, n)])
    nvel = vels / (np.max(vels) + 1e-6)
    elevs = np.array([1.0 - pt[1] for pt in raw_2d])
    s_a, e_a = max(0, int(n * 0.10)), min(n, max(1, int(n * 0.90)))
    apex_idx = s_a + int(np.argmax(elevs[s_a:e_a] - 1.2 * nvel[s_a:e_a]))

    s2d, s3d, ssz, s_idx, e_idx = pipeline._prepare_movement_tracks(frame_items, raw_2d, raw_3d)
    kin = pipeline._analyze_movement_kinematics(s2d, ssz, s3d, s_idx, e_idx, apex_idx=apex_idx)

    fused = s3d.copy()
    fused[:, 0] = s2d[:, 0]
    fused[:, 1] = s2d[:, 1]
    tips_arr = np.array(tips_3d, dtype=np.float64).reshape(n, 15)
    if (e_idx - s_idx) >= 6:
        fused = fused[s_idx:e_idx]
        tips_arr = tips_arr[s_idx:e_idx]
    t18 = np.concatenate([fused, tips_arr], axis=1)

    m_len = len(t18)
    orig_x = np.arange(m_len, dtype=np.float64)
    tgt_x = np.linspace(0, m_len - 1, 48)
    interp_18 = np.zeros((48, 18), dtype=np.float32)
    for d in range(18):
        interp_18[:, d] = PchipInterpolator(orig_x, t18[:, d])(tgt_x)

    interp_18[:, :3] -= interp_18[0:1, :3]
    scale_w = max(float(np.max(np.abs(interp_18[:, :3]))), 0.10)
    interp_18[:, :3] /= scale_w

    probs = pipeline._predict_movement_probs_tta(interp_18, device="cpu")

    pred_mv = pipeline._fuse_movement_prediction(probs, kin)
    arc = pipeline.detect_trajectory_curvature(kin["active_2d"], pred_mv=pred_mv)
    return pred_mv, arc


def main():
    parser = argparse.ArgumentParser(description="Evaluate Movement module on DGS/ISL ground truth videos.")
    parser.add_argument("--csv", default=os.path.join("evaluation", "ground_truth.csv"), help="Path to ground truth CSV (default: evaluation/ground_truth.csv)")
    parser.add_argument("--video-dir", default=None, help="Optional extra folder containing .mp4 videos")
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of videos to evaluate")
    parser.add_argument("--weights", default=None, help="Optional path to Model B .pth weights")
    args = parser.parse_args()

    csv_path = args.csv if os.path.isabs(args.csv) else os.path.join(BASE_DIR, args.csv)
    df = pd.read_csv(csv_path)

    if args.video_dir:
        search_dirs = [args.video_dir]
    else:
        search_dirs = [os.path.join(BASE_DIR, "evaluation", "sample_videos")]

    records = []
    for _, row in df.iterrows():
        vname = str(row["video_file"])
        gt_mv = str(row.get("movement", "")).strip()
        if not gt_mv or gt_mv == "nan":
            continue
        for d in search_dirs:
            vp = os.path.join(d, vname)
            if os.path.exists(vp):
                records.append((vname, vp, gt_mv))
                break

    if args.limit:
        records = records[:args.limit]

    print(f"[Movement Eval] Found {len(records)} videos with ground truth.")
    if not records:
        print("No DGS videos found. Pass --video-dir <path_to_dgs_videos> if stored elsewhere.")
        return

    pipeline, detector = load_movement_engine(args.weights)

    correct = 0
    print("\n" + "=" * 72)
    print(f"{'Video':<28} | {'GT Movement':<14} | {'Pred Movement':<14} | {'Match'}")
    print("-" * 72)
    for vname, vp, gt_mv in records:
        pred_mv, arc = predict_dgs_movement(pipeline, detector, vp)
        is_ok = (pred_mv == gt_mv)
        if is_ok:
            correct += 1
        pred_disp = f"{pred_mv} ({arc})" if arc else pred_mv
        print(f"{vname:<28} | {gt_mv:<14} | {pred_disp:<14} | {'PASS' if is_ok else 'MISS'}")

    acc = 100.0 * correct / len(records)
    print("=" * 72)
    print(f"Movement Accuracy: {correct}/{len(records)} ({acc:.2f}%)")


if __name__ == "__main__":
    main()
