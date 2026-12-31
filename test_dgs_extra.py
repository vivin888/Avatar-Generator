#!/usr/bin/env python3
"""
Standalone Leak-Free Testing Script for the Extra 761 Dicta-Sign DGS Videos
============================================================================
Tests unseen DGS clips downloaded into `FYP-DataSet/DGS/extra_videos/` against
`FYP-DataSet/DGS/dgs_clean_ground_truth.csv` and `FYP-DataSet/DGS/sigml/`.

Supports:
  1. Top-up to 100 DGS (runs 56 new DGS clips + merges 44 unseen DGS from Tier 3
     `batch_predictions_tier3_test.json` to form a balanced 100-clip DGS & 499-clip 5-lang report):
       python test_dgs_extra.py --topup-to-100
  2. Fresh 100 extra unseen DGS clips:
       python test_dgs_extra.py --n 100
  3. All 761 extra unseen DGS clips:
       python test_dgs_extra.py --all
"""

# --- Fix Windows DLL conflict: MediaPipe must be imported first ---
import mediapipe as mp
# ------------------------------------------------------------------

import argparse
import io
import json
import os
import random
import sys
import time
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

# Fix Windows console encoding
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE_DIR = Path(__file__).resolve().parent
ENGINE_DIR = BASE_DIR / "pipeline_engine"
WEIGHTS_DIR = BASE_DIR / "weights"
DGS_DIR = BASE_DIR / "FYP-DataSet" / "DGS"
EXTRA_DIR = DGS_DIR / "extra_videos"
SIGML_DIR = DGS_DIR / "sigml"
CSV_PATH = DGS_DIR / "dgs_clean_ground_truth.csv"

for p in (str(BASE_DIR), str(ENGINE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

for _attr, _type in [("bool", bool), ("object", object), ("str", str), ("float", float), ("int", int)]:
    if not hasattr(np, _attr):
        setattr(np, _attr, _type)

from calculate_accuracy import generate_report
from local_hamer_pipeline import LocalHaMeRPipeline
from run_pipeline import print_decision_trace, print_frame_table
from train_location_cache import TORSO_ZONES, canonicalize_location, parse_sigml_dominant_location


def load_cached_dgs_sets():
    """Returns (train_cv_files, heldout_test_files) from location_features_cache.npz & v8_location_meta.json."""
    cache_path = WEIGHTS_DIR / "location_features_cache.npz"
    meta_path = WEIGHTS_DIR / "v8_location_meta.json"
    all_dgs_cached = set()
    test_dgs = set()
    loc_meta = {}

    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as npz:
            for lg, vf in zip(npz["langs"], npz["video_files"]):
                if str(lg).upper() == "DGS":
                    all_dgs_cached.add(str(vf))
    if meta_path.exists():
        loc_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        for key in loc_meta.get("test_split_video_keys", []):
            if str(key).startswith("DGS::"):
                test_dgs.add(str(key).split("::", 1)[1])

    train_dgs = all_dgs_cached - test_dgs
    return train_dgs, test_dgs, all_dgs_cached, loc_meta


def build_extra_dgs_manifest(exclude_files: set):
    """Loads extra DGS videos paired with CSV + SiGML ground truth, strictly excluding cached clips."""
    if not EXTRA_DIR.exists():
        raise FileNotFoundError(f"Extra DGS video folder not found: {EXTRA_DIR}")
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"DGS CSV not found: {CSV_PATH}")

    df = pd.read_csv(CSV_PATH)
    records = []
    for _, row in df.iterrows():
        vname = str(row["video_file"])
        if vname in exclude_files:
            continue
        vpath = EXTRA_DIR / vname
        if not vpath.exists():
            continue
        sname = str(row.get("sigml_file", f"{row['stem']}.sigml"))
        spath = SIGML_DIR / sname
        records.append({
            "dataset": "DGS",
            "stem": str(row["stem"]),
            "video_file": vname,
            "video_path": str(vpath),
            "sigml_file": sname,
            "sigml_path": str(spath) if spath.exists() else "",
            "gt_handshape": str(row.get("base_handshape", "")),
            "gt_movement": str(row.get("movement", "")),
            "gt_location": str(row.get("location", "")),
            "gt_palm_ori": str(row.get("palm_orientation", "")),
            "gt_ext_finger": str(row.get("extended_finger", "")),
            "gt_has_touch": bool(row.get("has_touch", False)),
            "gt_is_two_handed": bool(row.get("is_two_handed", False)),
            "gt_raw_tokens": str(row.get("raw_tokens", "")),
        })
    return records


def evaluate_record(pipeline, item, loc_meta, sigml_out_dir: Path, traces_out_dir: Path):
    """Runs LocalHaMeRPipeline on one video and scores every phonological module identically to run_bulk_testing.py."""
    vpath = item["video_path"]
    vname = item["video_file"]
    stem = item["stem"]
    ds = item["dataset"]

    t0 = time.time()
    res = pipeline.process_video(vpath)
    duration = round(time.time() - t0, 2)

    sigml_path = sigml_out_dir / f"{ds}_{stem}_prediction.sigml"
    sigml_path.write_text(res["sigml_xml"], encoding="utf-8")

    trace_path = traces_out_dir / f"{ds}_{stem}_trace.txt"
    buf = io.StringIO()
    with redirect_stdout(buf):
        print(f"Video: {vname} ({ds}) | Processing Time: {duration}s")
        if "frame_diagnostics" in res:
            print_frame_table(res["frame_diagnostics"])
        if "explainability" in res:
            print_decision_trace(res)
    trace_path.write_text(buf.getvalue(), encoding="utf-8")

    gt_hs = item["gt_handshape"].strip().lower()
    pred_hs = str(res["handshape"]).strip().lower()
    hs_match = bool(gt_hs and (gt_hs in pred_hs or pred_hs in gt_hs))

    gt_mv = item["gt_movement"].strip().lower()
    pred_mv = str(res["movement"]).strip().lower()
    mv_match = bool(gt_mv and (gt_mv == pred_mv or gt_mv in pred_mv or pred_mv in gt_mv))

    sigml_gt = Path(item["sigml_path"]) if item.get("sigml_path") else None
    raw_gt_loc, unified_gt_loc, sigml_touch = parse_sigml_dominant_location(
        sigml_gt, item["gt_location"], item["gt_has_touch"]
    )
    raw_toks = item.get("gt_raw_tokens", "").lower()
    if loc_meta.get("target_convention") == "unified":
        gt_loc = unified_gt_loc
        if gt_loc in TORSO_ZONES and not sigml_touch and "hamclose" not in raw_toks:
            gt_loc = "hamneutralspace"
    else:
        gt_loc = raw_gt_loc
    pred_loc = canonicalize_location(str(res["location"]))
    loc_match = bool(gt_loc and (gt_loc == pred_loc))

    gt_palm = item["gt_palm_ori"].strip().lower()
    pred_palm = str(res["palm_orientation"]).strip().lower()
    palm_match = bool(gt_palm and (gt_palm == pred_palm))

    gt_ext = item["gt_ext_finger"].strip().lower()
    pred_ext = str(res["extended_finger"]).strip().lower()
    ext_match = bool(gt_ext and (gt_ext == pred_ext))

    contact_match = (item["gt_has_touch"] == res["has_touch"])
    symm_match = (item["gt_is_two_handed"] == (res["symmetry"] == "hamsymmlr"))
    compound_match = (hs_match and mv_match and loc_match)

    return {
        "dataset": ds,
        "video_file": vname,
        "stem": stem,
        "duration_sec": duration,
        "is_valid_xml": res["is_valid_xml"],
        "gt_handshape": gt_hs,
        "pred_handshape": pred_hs,
        "hs_match": hs_match,
        "gt_movement": gt_mv,
        "pred_movement": pred_mv,
        "mv_match": mv_match,
        "gt_location": gt_loc,
        "pred_location": pred_loc,
        "loc_match": loc_match,
        "gt_palm_ori": gt_palm,
        "pred_palm_ori": pred_palm,
        "palm_match": palm_match,
        "gt_ext_finger": gt_ext,
        "pred_ext_finger": pred_ext,
        "ext_match": ext_match,
        "gt_touch": item["gt_has_touch"],
        "pred_touch": res["has_touch"],
        "contact_match": contact_match,
        "gt_two_handed": item["gt_is_two_handed"],
        "pred_symmetry": res["symmetry"],
        "symm_match": symm_match,
        "compound_match": compound_match,
        "hamnosys": res["hamnosys"],
        "sigml_file": str(sigml_path),
        "trace_file": str(trace_path),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate extra unseen Dicta-Sign DGS videos cleanly.")
    parser.add_argument("--n", type=int, default=100, help="Number of extra unseen DGS videos to test (default: 100)")
    parser.add_argument("--all", action="store_true", help="Evaluate all extra DGS videos found in extra_videos/")
    parser.add_argument("--topup-to-100", action="store_true", help="Test 56 new DGS clips and merge with existing Tier 3 test JSON for 100 DGS + balanced 5-lang reports")
    parser.add_argument("--base-json", default=str(BASE_DIR / "test_results" / "batch_predictions_tier3_test.json"), help="Tier 3 443-clip JSON to merge when --topup-to-100 is used")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic sampling seed")
    parser.add_argument("--output-dir", "-o", default=str(BASE_DIR / "test_results"), help="Output directory")
    parser.add_argument("--json-name", default=None, help="Override predictions JSON filename")
    parser.add_argument("--report-name", default=None, help="Override markdown report filename")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing output JSON instead of resuming")
    parser.add_argument("--dry-run", action="store_true", help="Print selected video counts & exit without running HaMeR")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    sigml_out_dir = out_dir / "predictions_sigml"
    traces_out_dir = out_dir / "traces"
    out_dir.mkdir(parents=True, exist_ok=True)
    sigml_out_dir.mkdir(parents=True, exist_ok=True)
    traces_out_dir.mkdir(parents=True, exist_ok=True)

    train_dgs, test_dgs, all_dgs_cached, loc_meta = load_cached_dgs_sets()
    extra_items = build_extra_dgs_manifest(exclude_files=all_dgs_cached)
    print(f"[DGS Inventory] Location Train+CV={len(train_dgs)}, Held-Out={len(test_dgs)}, Extra Unseen={len(extra_items)}")

    base_rows = []
    existing_dgs_count = 0
    if args.topup_to_100:
        base_path = Path(args.base_json)
        if not base_path.exists():
            raise FileNotFoundError(f"Base JSON not found for --topup-to-100: {base_path}")
        base_rows = json.loads(base_path.read_text(encoding="utf-8"))
        existing_dgs_count = sum(1 for r in base_rows if r.get("dataset") == "DGS")
        need_n = max(0, 100 - existing_dgs_count)
        print(f"[Top-Up Mode] Found {existing_dgs_count} DGS clips in {base_path.name}; sampling {need_n} new DGS clips -> 100 DGS total.")
    else:
        need_n = len(extra_items) if args.all else min(args.n, len(extra_items))

    if len(extra_items) > need_n:
        picked_idx = sorted(random.Random(args.seed).sample(range(len(extra_items)), need_n))
        selected = [extra_items[i] for i in picked_idx]
    else:
        selected = extra_items[:need_n]

    if args.json_name:
        json_name = args.json_name
    elif args.topup_to_100:
        json_name = "batch_predictions_dgs_extra_56.json"
    elif args.all:
        json_name = "batch_predictions_dgs_extra_all.json"
    else:
        json_name = f"batch_predictions_dgs_extra_{len(selected)}.json"

    if args.report_name:
        report_name = args.report_name
    elif args.topup_to_100:
        report_name = "accuracies_dgs_extra_56.md"
    elif args.all:
        report_name = "accuracies_dgs_extra_all.md"
    else:
        report_name = f"accuracies_dgs_extra_{len(selected)}.md"

    json_path = out_dir / json_name
    if args.dry_run:
        print(f"[Dry Run] Would evaluate {len(selected)} unseen DGS clips -> {json_path} & {out_dir / report_name}")
        if args.topup_to_100:
            print(f"[Dry Run] Merged outputs -> {out_dir / 'accuracies_dgs_100.md'} & {out_dir / 'accuracies_tier3_balanced_5lang.md'}")
        return

    results_data = []
    done_files = set()
    if json_path.exists() and not args.overwrite:
        results_data = json.loads(json_path.read_text(encoding="utf-8"))
        done_files = {r["video_file"] for r in results_data if "video_file" in r}
        print(f"[Resume] Loaded {len(results_data)} already-completed rows from {json_path.name}")

    todo = [it for it in selected if it["video_file"] not in done_files]
    print(f"[Run] Processing {len(todo)} extra unseen DGS clips (output -> {json_path.name})...")

    if todo:
        pipeline = LocalHaMeRPipeline()
        for idx, item in enumerate(todo, 1):
            print(f"\n[{idx:03d}/{len(todo):03d}] Processing DGS (extra): {item['video_file']} ...")
            try:
                rec = evaluate_record(pipeline, item, loc_meta, sigml_out_dir, traces_out_dir)
                results_data.append(rec)
                print(
                    f"  -> HS Match: {rec['hs_match']} | MV Match: {rec['mv_match']} "
                    f"| Loc Match: {rec['loc_match']} | XML: {rec['is_valid_xml']} ({rec['duration_sec']}s)"
                )
                json_path.write_text(json.dumps(results_data, indent=2), encoding="utf-8")
            except Exception as exc:
                print(f"  [Error] Failed {item['video_file']}: {exc}")

    json_path.write_text(json.dumps(results_data, indent=2), encoding="utf-8")
    generate_report(str(json_path), str(out_dir), report_name=report_name)

    if args.topup_to_100 and base_rows:
        dgs_44 = [r for r in base_rows if r.get("dataset") == "DGS"]
        dgs_100 = dgs_44 + results_data
        dgs100_json = out_dir / "batch_predictions_dgs_100.json"
        dgs100_json.write_text(json.dumps(dgs_100, indent=2), encoding="utf-8")
        generate_report(str(dgs100_json), str(out_dir), report_name="accuracies_dgs_100.md")

        merged_5lang = base_rows + results_data
        merged_json = out_dir / "batch_predictions_tier3_balanced_5lang.json"
        merged_json.write_text(json.dumps(merged_5lang, indent=2), encoding="utf-8")
        generate_report(str(merged_json), str(out_dir), report_name="accuracies_tier3_balanced_5lang.md")


if __name__ == "__main__":
    main()
