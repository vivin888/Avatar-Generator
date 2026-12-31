#!/usr/bin/env python3
"""
Standalone Polish Sign Language Movement Accuracy Evaluator
Evaluates ONLY the Movement module (AttentionBiGRU_V6 + Neuro-Symbolic Fusion)
against Polish ground truth (`evaluation/polish_clean_ground_truth.csv`).
"""

import os
import argparse
import pandas as pd

from evaluate_movement import BASE_DIR, load_movement_engine, predict_dgs_movement


def _find_video(vname, dir_maps):
    """Find video by exact filename first, then case-insensitive match."""
    lower_name = vname.lower()
    for d, lower_map in dir_maps:
        exact = os.path.join(d, vname)
        if os.path.exists(exact):
            return exact
        if lower_name in lower_map:
            return os.path.join(d, lower_map[lower_name])
    return None


def main():
    parser = argparse.ArgumentParser(description="Evaluate Movement module on Polish Sign Language ground truth videos only.")
    parser.add_argument(
        "--csv",
        default=os.path.join("evaluation", "polish_clean_ground_truth.csv"),
        help="Path to Polish ground truth CSV (default: evaluation/polish_clean_ground_truth.csv)",
    )
    parser.add_argument("--video-dir", default=None, help="Optional extra folder containing Polish .mp4 videos")
    parser.add_argument("--limit", type=int, default=None, help="Optional max number of videos to evaluate")
    args = parser.parse_args()

    csv_path = args.csv if os.path.isabs(args.csv) else os.path.join(BASE_DIR, args.csv)
    df = pd.read_csv(csv_path)

    search_dirs = [
        os.path.join(BASE_DIR, "evaluation", "polish_sample_videos"),
        os.path.join(BASE_DIR, "evaluation", "sample_videos"),
        os.path.join(BASE_DIR, "FYP-DataSet", "Polish", "reference_videos"),
        os.path.join(BASE_DIR, "FYP-DataSet", "Polish", "videos"),
        os.path.join(BASE_DIR, "FYP-DataSet", "PJM", "reference_videos"),
        os.path.join(BASE_DIR, "FYP-DataSet", "PJM", "videos"),
        os.path.join(os.path.dirname(BASE_DIR), "FYP-DataSet", "Polish", "reference_videos"),
        os.path.join(os.path.dirname(BASE_DIR), "FYP-DataSet", "Polish", "videos"),
    ]
    if args.video_dir:
        search_dirs.insert(0, args.video_dir)

    dir_maps = []
    for d in search_dirs:
        if os.path.isdir(d):
            lower_map = {fn.lower(): fn for fn in os.listdir(d) if fn.lower().endswith(".mp4")}
            dir_maps.append((d, lower_map))

    records = []
    for _, row in df.iterrows():
        vname = str(row["video_file"]).strip()
        gt_mv = str(row.get("movement", "")).strip()
        if not gt_mv or gt_mv == "nan":
            continue
        vp = _find_video(vname, dir_maps)
        if vp:
            records.append((vname, vp, gt_mv))

    if args.limit:
        records = records[:args.limit]

    print(f"[Polish Movement Eval] Found {len(records)} Polish videos with ground truth.")
    if not records:
        print("No matching Polish videos found.")
        print("Place Polish .mp4 files matching `video_file` in evaluation/polish_sample_videos/ (or evaluation/sample_videos/) or pass --video-dir <path_to_polish_videos>.")
        return

    pipeline, detector = load_movement_engine()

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
    print(f"Polish Movement Accuracy: {correct}/{len(records)} ({acc:.2f}%)")


if __name__ == "__main__":
    main()
