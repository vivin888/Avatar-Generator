#!/usr/bin/env python3
"""
Standalone Two-Handed & Symmetry Accuracy Evaluator
Evaluates the Dual-Hand / Symmetry module (MediaPipe two-hand detection + elevation gate)
against ground truth (`evaluation/ground_truth.csv`).
"""

import os
import argparse
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_two_hand_detector():
    """Loads MediaPipe HandLandmarker configured for 2-hand detection."""
    task_path = os.path.join(BASE_DIR, "weights", "hand_landmarker.task")
    return mp_vision.HandLandmarker.create_from_options(
        mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=task_path),
            num_hands=2,
            min_hand_detection_confidence=0.25,
            min_tracking_confidence=0.25,
        )
    )


def predict_two_hand(detector, video_path):
    """Improved V8 Dual-Hand & Symmetry classifier (deduplicated 2-hand frames + p75 elevation + correlation)."""
    cap = cv2.VideoCapture(video_path)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, total_frames // 24) if total_frames > 28 else 1

    n_frames_any = 0
    n_frames_two = 0
    second_elevs = []
    paired_l, paired_r = [], []
    f_idx = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        f_idx += 1
        if stride > 1 and (f_idx % stride != 0):
            continue

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not res.hand_landmarks:
            continue
        n_frames_any += 1

        # Deduplicate double-detections on the same hand (wrist distance < 0.04)
        cands = []
        for lms in res.hand_landmarks:
            wx, wy, wz = lms[0].x, lms[0].y, lms[0].z
            if any(np.hypot(wx - c[0], wy - c[1]) < 0.04 for c in cands):
                continue
            cands.append((wx, wy, wz))

        if len(cands) >= 2:
            n_frames_two += 1
            second_elevs.append(min(1.0 - c[1] for c in cands))
            c_sorted = sorted(cands, key=lambda c: c[0])
            paired_l.append(np.array(c_sorted[0], dtype=np.float64))
            paired_r.append(np.array(c_sorted[-1], dtype=np.float64))
    cap.release()

    two_ratio = n_frames_two / max(n_frames_any, 1)
    p75_elev = float(np.percentile(second_elevs, 75)) if second_elevs else 0.0

    is_two_handed = (n_frames_two >= 2) and (two_ratio >= 0.10) and (p75_elev >= 0.12)
    if not is_two_handed:
        return False, "single"

    # Symmetry classification: hamsymmlr vs hamparbegin
    symmetry_type = "hamsymmlr"
    if len(paired_l) >= 4:
        la, ra = np.array(paired_l), np.array(paired_r)
        ld, rd = np.diff(la, axis=0), np.diff(ra, axis=0)
        y_corr = 0.0
        if np.std(ld[:, 1]) > 1e-5 and np.std(rd[:, 1]) > 1e-5:
            yc = np.corrcoef(ld[:, 1], rd[:, 1])[0, 1]
            y_corr = 0.0 if np.isnan(yc) else float(yc)
        lv = float(np.var(la, axis=0).sum())
        rv = float(np.var(ra, axis=0).sum())
        mx = max(lv, rv)
        var_ratio = min(lv, rv) / mx if mx > 1e-6 else 1.0
        if var_ratio < 0.20 or y_corr < 0.15:
            symmetry_type = "hamparbegin"

    return True, symmetry_type


def main():
    parser = argparse.ArgumentParser(description="Evaluate Two-Handed / Symmetry module on ground truth videos.")
    parser.add_argument(
        "--csv",
        default=os.path.join("evaluation", "ground_truth.csv"),
        help="Path to ground truth CSV (default: evaluation/ground_truth.csv)",
    )
    parser.add_argument("--video-dir", default=None, help="Folder containing .mp4 videos (default: evaluation/sample_videos)")
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of videos to evaluate")
    args = parser.parse_args()

    csv_path = args.csv if os.path.isabs(args.csv) else os.path.join(BASE_DIR, args.csv)
    df = pd.read_csv(csv_path)

    search_dirs = [args.video_dir] if args.video_dir else [os.path.join(BASE_DIR, "evaluation", "sample_videos")]

    records = []
    for _, row in df.iterrows():
        vname = str(row["video_file"]).strip()
        gt_two = row.get("is_two_handed", None)
        if pd.isna(gt_two):
            continue
        gt_two_bool = str(gt_two).strip().lower() in ("true", "1", "yes")
        gt_sym = str(row.get("symmetry_type", "single")).strip()
        if not gt_sym or gt_sym == "nan":
            gt_sym = "hamsymmlr" if gt_two_bool else "single"
        for d in search_dirs:
            vp = os.path.join(d, vname)
            if os.path.exists(vp):
                records.append((vname, vp, gt_two_bool, gt_sym))
                break

    if args.limit:
        records = records[:args.limit]

    print(f"[Two-Hand Eval] Found {len(records)} videos with ground truth.")
    if not records:
        print("No matching videos found. Pass --video-dir <path_to_videos>.")
        return

    detector = load_two_hand_detector()

    two_correct = 0
    sym_correct = 0
    print("\n" + "=" * 86)
    print(f"{'Video':<28} | {'GT 2H':<6} | {'Pred 2H':<7} | {'GT Sym':<11} | {'Pred Sym':<10} | {'Match'}")
    print("-" * 86)
    for vname, vp, gt_two, gt_sym in records:
        pred_two, pred_sym = predict_two_hand(detector, vp)
        ok_two = (pred_two == gt_two)
        ok_sym = (pred_sym == gt_sym)
        if ok_two:
            two_correct += 1
        if ok_sym:
            sym_correct += 1
        print(f"{vname:<28} | {str(gt_two):<6} | {str(pred_two):<7} | {gt_sym:<11} | {pred_sym:<10} | {'PASS' if ok_two else 'MISS'}")

    detector.close()
    n = len(records)
    print("=" * 86)
    print(f"Two-Handed Detection Accuracy: {two_correct}/{n} ({100.0 * two_correct / n:.2f}%)")
    print(f"Exact Symmetry Tag Accuracy:   {sym_correct}/{n} ({100.0 * sym_correct / n:.2f}%)")


if __name__ == "__main__":
    main()
