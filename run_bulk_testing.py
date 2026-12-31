# --- Fix Windows DLL conflict: MediaPipe must be imported first before numpy/pandas/torch ---
import mediapipe as mp
# ----------------------------------------------------------------------------------------
#!/usr/bin/env python3
"""
Bulk Testing Runner for V8 Hybrid Pipeline (DGS & ISL Datasets)
Executes video test sets, caches intermediate frame traces, saves predicted SiGML files,
and records ground-truth comparisons in an organized directory structure.

Usage:
  python run_bulk_testing.py --dataset dgs --limit 5
  python run_bulk_testing.py --dataset isl --limit 5
  python run_bulk_testing.py --dataset all
"""

import os
import sys
import time
import json
import argparse
from pathlib import Path
import pandas as pd
import numpy as np

# Setup paths relative to Active_Hybrid_Pipeline
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PIPELINE_ENGINE_DIR = os.path.join(BASE_DIR, "pipeline_engine")
HEURISTICS_DIR = os.path.join(BASE_DIR, "heuristics")
HAMER_ENGINE_DIR = os.path.join(BASE_DIR, "hamer_3d_engine")
WEIGHTS_DIR = os.path.join(BASE_DIR, "weights")

for p in [BASE_DIR, PIPELINE_ENGINE_DIR, HEURISTICS_DIR, HAMER_ENGINE_DIR]:
    if p not in sys.path:
        sys.path.insert(0, p)

# Fix NumPy / Python 3.12 compatibility
import inspect
if not hasattr(inspect, 'getargspec'):
    inspect.getargspec = inspect.getfullargspec

for _attr, _type in [
    ('bool', bool), ('int', int), ('float', float), ('complex', complex),
    ('object', object), ('unicode', str), ('str', str)
]:
    if _attr not in np.__dict__:
        setattr(np, _attr, _type)

from local_hamer_pipeline import LocalHaMeRPipeline
from run_pipeline import print_frame_table, print_decision_trace
from train_location_cache import TORSO_ZONES, canonicalize_location, parse_sigml_dominant_location


def _resolve_sigml_path(csv_path: str, lang: str, sigml_name: str, workspace_root: str) -> str:
    """Resolves ground-truth .sigml XML path across standard dataset locations."""
    if not sigml_name:
        return ""
    candidates = [
        os.path.join(os.path.dirname(csv_path), "sigml", sigml_name),
        os.path.join(BASE_DIR, "FYP-DataSet", lang, "sigml", sigml_name),
        os.path.join(workspace_root, "FYP-DataSet", lang, "sigml", sigml_name),
    ]
    return next((sp for sp in candidates if os.path.exists(sp)), "")


def load_clean_dataset_manifest(lang: str):
    """Loads DGS, BSL, LSF, or GSL datasets sharing the standardized *_clean_ground_truth.csv schema."""
    lang = lang.upper()
    workspace_root = os.path.dirname(BASE_DIR)
    csv_name = f"{lang.lower()}_clean_ground_truth.csv"
    csv_candidates = [
        os.path.join(BASE_DIR, "FYP-DataSet", lang, csv_name),
        os.path.join(workspace_root, "FYP-DataSet", lang, csv_name),
    ]
    if lang == "DGS":
        csv_candidates.extend([
            os.path.join(BASE_DIR, "evaluation", csv_name),
            os.path.join(workspace_root, "downloaded_dgs_dataset", csv_name),
        ])
    csv_path = next((p for p in csv_candidates if os.path.exists(p)), None)
    if not csv_path:
        return []

    df = pd.read_csv(csv_path)
    video_dirs = [
        os.path.join(BASE_DIR, "FYP-DataSet", lang, "reference_videos"),
        os.path.join(BASE_DIR, "FYP-DataSet", lang, "extra_videos"),
        os.path.join(BASE_DIR, "FYP-DataSet", lang, "videos"),
        os.path.join(workspace_root, "FYP-DataSet", lang, "reference_videos"),
        os.path.join(workspace_root, "FYP-DataSet", lang, "extra_videos"),
        os.path.join(workspace_root, "FYP-DataSet", lang, "videos"),
    ]
    if lang == "DGS":
        video_dirs.extend([
            os.path.join(BASE_DIR, "evaluation", "sample_videos"),
            os.path.join(workspace_root, "downloaded_dgs_dataset", "videos"),
        ])

    records = []
    for _, row in df.iterrows():
        vname = str(row["video_file"])
        sname = str(row.get("sigml_file", f"{row['stem']}.sigml"))
        sigml_gt_path = _resolve_sigml_path(csv_path, lang, sname, workspace_root)
        for vdir in video_dirs:
            full_path = os.path.join(vdir, vname)
            if os.path.exists(full_path):
                records.append({
                    "dataset": lang,
                    "stem": str(row["stem"]),
                    "video_file": vname,
                    "video_path": full_path,
                    "sigml_file": sname,
                    "sigml_path": sigml_gt_path,
                    "gt_handshape": str(row.get("base_handshape", "")),
                    "gt_movement": str(row.get("movement", "")),
                    "gt_location": str(row.get("location", "")),
                    "gt_palm_ori": str(row.get("palm_orientation", "")),
                    "gt_ext_finger": str(row.get("extended_finger", "")),
                    "gt_has_touch": bool(row.get("has_touch", False)),
                    "gt_is_two_handed": bool(row.get("is_two_handed", False)),
                    "gt_raw_tokens": str(row.get("raw_tokens", "")),
                })
                break
    return records


def load_dgs_test_manifest():
    """Loads held-out DGS test videos with matching ground truth."""
    recs = load_clean_dataset_manifest("DGS")
    if not recs:
        raise FileNotFoundError("DGS clean ground truth CSV not found.")
    return recs


def load_isl_test_manifest():
    """Loads held-out ISL test videos with matching ground truth."""
    workspace_root = os.path.dirname(BASE_DIR)
    csv_candidates = [
        os.path.join(BASE_DIR, "FYP-DataSet", "ISL", "isl_ground_truth_labels.csv"),
        os.path.join(workspace_root, "FYP-DataSet", "ISL", "isl_ground_truth_labels.csv"),
        os.path.join(workspace_root, "Integration-20260706T062240Z-3-001", "Integration", "isl_ground_truth_labels.csv"),
    ]
    csv_path = next((p for p in csv_candidates if os.path.exists(p)), None)
    if not csv_path:
        raise FileNotFoundError("ISL ground truth CSV not found.")

    df = pd.read_csv(csv_path)

    # Search for videos in ISL testing directory first, then main directory
    testing_dir = os.path.join(BASE_DIR, "FYP-DataSet", "ISL", "videos", "testing")
    if not os.path.exists(testing_dir):
        testing_dir = os.path.join(workspace_root, "FYP-DataSet", "ISL", "videos", "testing")
    main_dir = os.path.join(BASE_DIR, "FYP-DataSet", "ISL", "videos")
    if not os.path.exists(main_dir):
        main_dir = os.path.join(workspace_root, "FYP-DataSet", "ISL", "videos")
    if not os.path.exists(main_dir):
        main_dir = os.path.join(workspace_root, "ISL_videos")

    records = []
    for _, row in df.iterrows():
        vname = str(row["video_file"])
        cand_path = os.path.join(testing_dir, vname)
        if not os.path.exists(cand_path):
            cand_path = os.path.join(main_dir, vname)

        if os.path.exists(cand_path):
            sname = str(row.get("sigml_file", ""))
            sigml_gt_path = _resolve_sigml_path(csv_path, "ISL", sname, workspace_root)
            records.append({
                "dataset": "ISL",
                "stem": Path(vname).stem,
                "video_file": vname,
                "video_path": cand_path,
                "sigml_file": sname,
                "sigml_path": sigml_gt_path,
                "gt_handshape": str(row.get("handshape", "")),
                "gt_movement": str(row.get("movement", "")),
                "gt_location": str(row.get("location", "")),
                "gt_palm_ori": str(row.get("palm_ori", "")),
                "gt_ext_finger": str(row.get("ext_finger", "")),
                "gt_has_touch": bool(str(row.get("contact", "")).strip().lower() == "hamtouch"),
                "gt_is_two_handed": str(row.get("two_handed", "")).strip().lower() not in ("", "none", "false", "0", "nan"),
                "gt_raw_tokens": str(row.get("all_tags", "")),
            })
    return records


def parse_dataset_selection(dataset_arg: str):
    valid_langs = ("dgs", "isl", "bsl", "lsf", "gsl")
    raw = (dataset_arg or "all").strip().lower()
    if raw == "all":
        return list(valid_langs)
    langs = []
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            continue
        if tok == "all":
            return list(valid_langs)
        if tok not in valid_langs:
            raise ValueError(f"Unsupported dataset '{tok}'. Valid options: {', '.join(valid_langs)}, all (comma-separated allowed).")
        if tok not in langs:
            langs.append(tok)
    return langs or list(valid_langs)


def run_bulk(
    dataset_type="all",
    limit=None,
    output_dir=None,
    dgs_limit=None,
    isl_limit=None,
    per_lang=None,
    seed=42,
    append=True,
    split="all",
    json_name="batch_predictions.json",
    report_name="ACCURACY_REPORT.md",
):
    if not output_dir:
        output_dir = os.path.join(BASE_DIR, "test_results")

    # Create organized directory structure
    sigml_out_dir = os.path.join(output_dir, "predictions_sigml")
    traces_out_dir = os.path.join(output_dir, "traces")
    os.makedirs(sigml_out_dir, exist_ok=True)
    os.makedirs(traces_out_dir, exist_ok=True)
    json_path = os.path.join(output_dir, json_name)

    results_data = []
    already_processed = set()
    if append and os.path.exists(json_path):
        try:
            with open(json_path, "r", encoding="utf-8") as f:
                results_data = json.load(f)
            already_processed = {(r.get("dataset"), r["video_file"]) for r in results_data if "video_file" in r}
            print(f"[Append Mode] Loaded {len(results_data)} existing records. Skipping already processed videos.")
        except Exception as e:
            print(f"[Append Mode Warning] Could not load existing results: {e}")

    selected_langs = parse_dataset_selection(dataset_type)
    test_items = []
    if "dgs" in selected_langs:
        dgs_items = load_dgs_test_manifest()
        print(f"[Manifest] Loaded {len(dgs_items)} DGS testing videos with ground truth.")
        test_items.extend(dgs_items)

    if "isl" in selected_langs:
        isl_items = load_isl_test_manifest()
        print(f"[Manifest] Loaded {len(isl_items)} ISL testing videos with ground truth.")
        test_items.extend(isl_items)

    for extra_lang in ("bsl", "lsf", "gsl"):
        if extra_lang in selected_langs:
            extra_items = load_clean_dataset_manifest(extra_lang.upper())
            if extra_items:
                print(f"[Manifest] Loaded {len(extra_items)} {extra_lang.upper()} videos with ground truth.")
                test_items.extend(extra_items)

    loc_meta_path = os.path.join(WEIGHTS_DIR, "v8_location_meta.json")
    loc_meta = {}
    if os.path.exists(loc_meta_path):
        try:
            with open(loc_meta_path, "r", encoding="utf-8") as f:
                loc_meta = json.load(f)
        except Exception:
            loc_meta = {}

    if split == "test":
        test_keys = set(loc_meta.get("test_split_video_keys", []))
        if not test_keys:
            print("[Warning] --split test requested, but v8_location_meta.json has no test_split_video_keys; using all items.")
        else:
            test_items = [it for it in test_items if f"{it['dataset']}::{it['video_file']}" in test_keys]
            print(f"[Held-Out Test Split] Filtered strictly to {len(test_items)} unseen test videos.")
    elif split == "baseline":
        base_json = os.path.join(BASE_DIR, "test_results", "batch_predictions.json")
        if os.path.exists(base_json):
            with open(base_json, "r", encoding="utf-8") as f:
                base_rows = json.load(f)
            base_keys = {(r.get("dataset"), r.get("video_file")) for r in base_rows}
            test_items = [it for it in test_items if (it["dataset"], it["video_file"]) in base_keys]
            print(f"[Baseline Match Split] Filtered to {len(test_items)} clips matching test_results/batch_predictions.json.")

    # Apply per-language caps (e.g., --per_lang 100) after split filtering so sampling stays balanced
    if per_lang or dgs_limit or isl_limit:
        import random
        balanced_items = []
        for lang_code in selected_langs:
            lang_u = lang_code.upper()
            lang_bucket = [it for it in test_items if it["dataset"] == lang_u]
            cap_n = per_lang
            if lang_u == "DGS" and dgs_limit and dgs_limit > 0:
                cap_n = dgs_limit
            elif lang_u == "ISL" and isl_limit and isl_limit > 0:
                cap_n = isl_limit
            if cap_n and cap_n > 0 and len(lang_bucket) > cap_n:
                # Deterministic seeded sample across vocabulary (preserves sorted index order for stable resume)
                picked_idx = sorted(random.Random(seed + sum(ord(c) for c in lang_u)).sample(range(len(lang_bucket)), cap_n))
                lang_bucket = [lang_bucket[i] for i in picked_idx]
            balanced_items.extend(lang_bucket)
        test_items = balanced_items
        lang_counts = {lg.upper(): sum(1 for it in test_items if it["dataset"] == lg.upper()) for lg in selected_langs}
        print(f"[Balanced Sampling] Selected {len(test_items)} videos per language (seed={seed}): {lang_counts}")

    if limit and limit > 0:
        test_items = test_items[:limit]

    if already_processed:
        test_items = [item for item in test_items if (item["dataset"], item["video_file"]) not in already_processed]
        print(f"[Append Mode] {len(test_items)} new videos remaining to process.")

    print("\n" + "=" * 90)
    print(f"       STARTING BULK TESTING SUITE ON {len(test_items)} GROUND-TRUTH VIDEOS")
    print("=" * 90)
    print(f"  Target Datasets:  {dataset_type.upper()}")
    print(f"  Results Storage:  {output_dir}")
    print(f"  SiGML Output Dir: {sigml_out_dir}")
    print(f"  Traces Dir:       {traces_out_dir}")
    print("=" * 90 + "\n")

    print("[Pipeline] Initializing Complete V8 Hybrid HaMeR Engine...")
    pipeline = LocalHaMeRPipeline()

    start_time_all = time.time()

    for idx, item in enumerate(test_items, start=1):
        vpath = item["video_path"]
        vname = item["video_file"]
        stem = item["stem"]
        ds = item["dataset"]

        print(f"\n[{idx:03d}/{len(test_items):03d}] Processing {ds}: {vname} ...")
        t0 = time.time()
        try:
            res = pipeline.process_video(vpath)
            duration = round(time.time() - t0, 2)

            # 1. Save Predicted SiGML XML
            sigml_path = os.path.join(sigml_out_dir, f"{ds}_{stem}_prediction.sigml")
            with open(sigml_path, "w", encoding="utf-8") as f:
                f.write(res["sigml_xml"])

            # 2. Save Human-Readable Text Trace
            trace_path = os.path.join(traces_out_dir, f"{ds}_{stem}_trace.txt")
            with open(trace_path, "w", encoding="utf-8") as f:
                # Capture terminal table and decision trace
                import io
                from contextlib import redirect_stdout
                buf = io.StringIO()
                with redirect_stdout(buf):
                    print(f"Video: {vname} ({ds}) | Processing Time: {duration}s")
                    if "frame_diagnostics" in res:
                        print_frame_table(res["frame_diagnostics"])
                    if "explainability" in res:
                        print_decision_trace(res)
                f.write(buf.getvalue())

            # 3. Compute Component Matches against Ground Truth (strict canonical equality)
            gt_hs = item["gt_handshape"].strip().lower()
            pred_hs = str(res["handshape"]).strip().lower()
            hs_match = bool(gt_hs and (gt_hs == pred_hs))

            gt_mv = item["gt_movement"].strip().lower()
            pred_mv = str(res["movement"]).strip().lower()
            mv_match = bool(gt_mv and (gt_mv == pred_mv))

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

            record = {
                "dataset": ds,
                "video_file": vname,
                "stem": stem,
                "duration_sec": duration,
                "is_valid_xml": res["is_valid_xml"],
                # Handshape
                "gt_handshape": gt_hs,
                "pred_handshape": pred_hs,
                "hs_match": hs_match,
                # Movement
                "gt_movement": gt_mv,
                "pred_movement": pred_mv,
                "mv_match": mv_match,
                # Location
                "gt_location": gt_loc,
                "pred_location": pred_loc,
                "loc_match": loc_match,
                # Orientation
                "gt_palm_ori": gt_palm,
                "pred_palm_ori": pred_palm,
                "palm_match": palm_match,
                "gt_ext_finger": gt_ext,
                "pred_ext_finger": pred_ext,
                "ext_match": ext_match,
                # Contact & Symmetry
                "gt_touch": item["gt_has_touch"],
                "pred_touch": res["has_touch"],
                "contact_match": contact_match,
                "gt_two_handed": item["gt_is_two_handed"],
                "pred_symmetry": res["symmetry"],
                "symm_match": symm_match,
                # Overall
                "compound_match": compound_match,
                "hamnosys": res["hamnosys"],
                "sigml_file": sigml_path,
                "trace_file": trace_path
            }
            results_data.append(record)
            print(f"  -> HS Match: {hs_match} | MV Match: {mv_match} | Loc Match: {loc_match} | XML: {res['is_valid_xml']} ({duration}s)")

            # Save progress incrementally to json
            with open(json_path, "w", encoding="utf-8") as f:
                json.dump(results_data, f, indent=2)

        except Exception as e:
            print(f"  [Error] Failed to process {vname}: {e}")

    # 4. Save Structured JSON Database
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results_data, f, indent=2)

    total_time = round(time.time() - start_time_all, 2)
    print("\n" + "=" * 90)
    print(f"Bulk testing complete! Processed {len(results_data)} videos in {total_time}s.")
    print(f"Predictions JSON saved to: {json_path}")
    print("=" * 90)

    # 5. Automatically Generate Readable Markdown Accuracy Report
    from calculate_accuracy import generate_report
    generate_report(json_path, output_dir, report_name=report_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run Bulk Testing & Generate Accuracy Reports.")
    parser.add_argument("--dataset", "-d", default="all", help="Dataset(s): 'all' or comma-separated dgs,isl,bsl,lsf,gsl")
    parser.add_argument("--split", choices=["all", "test", "baseline"], default="all", help="Evaluate all clips, held-out 20%% test split, or original 321 baseline videos")
    parser.add_argument("--per_lang", type=int, default=None, help="Sample up to N videos per selected language (after --split filter)")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic seed used when --per_lang subsamples a language")
    parser.add_argument("--limit", "-n", type=int, default=None, help="Limit total number of videos to test")
    parser.add_argument("--dgs_limit", type=int, default=None, help="Limit number of DGS videos to test")
    parser.add_argument("--isl_limit", type=int, default=None, help="Limit number of ISL videos to test")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing batch predictions JSON instead of appending")
    parser.add_argument("--output_dir", "-o", default=None, help="Directory to store test results")
    parser.add_argument("--json_name", default="batch_predictions.json", help="Predictions JSON filename inside output_dir")
    parser.add_argument("--report_name", default="ACCURACY_REPORT.md", help="Markdown report filename inside output_dir")
    args = parser.parse_args()

    try:
        parse_dataset_selection(args.dataset)
    except ValueError as err:
        parser.error(str(err))

    run_bulk(
        dataset_type=args.dataset,
        limit=args.limit,
        dgs_limit=args.dgs_limit,
        isl_limit=args.isl_limit,
        per_lang=args.per_lang,
        seed=args.seed,
        append=not args.overwrite,
        output_dir=args.output_dir,
        split=args.split,
        json_name=args.json_name,
        report_name=args.report_name,
    )
