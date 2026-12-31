#!/usr/bin/env python3
"""
Step 1 of Anatomical Location Training Pipeline:
Extracts and caches 54-D Tier 2.5/3 tabular vectors + (24, 45) active-stroke sequences
from Pose + HandLandmarker across all matched video+SiGML pairs (DGS, ISL, BSL, LSF, GSL)
WITHOUT loading HaMeR ViT.

Saves to weights/location_features_cache.npz:
  - X_clean:      (N, 54) float32 clean active-stroke tabular vectors
  - X_aug:        (N, K, 54) float32 leak-free training augmentations (scale/tilt/jitter)
  - X_seq:        (N, 24, 45) float32 active-stroke temporal sequence tensors
  - X_seq_aug:    (N, K, 24, 45) float32 augmented temporal sequence tensors
  - y_unified:    (N,) str unified touch-aware location labels
  - y_raw:        (N,) str raw corpus location labels
  - has_touch:    (N,) bool explicit hamtouch flag in active dominant phase
  - has_close:    (N,) bool explicit hamclose flag in active dominant phase
  - is_multi_loc: (N,) bool whether dominant branch visits >1 distinct location
  - langs:        (N,) str dataset source (DGS/ISL/BSL/LSF/GSL)
  - stems:        (N,) str clip stem
  - video_files:  (N,) str video filename
"""

# --- Fix Windows DLL conflict: MediaPipe must be imported first ---
import mediapipe as mp
# ------------------------------------------------------------------

import argparse
import collections
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
PIPELINE_ENGINE_DIR = BASE_DIR / "pipeline_engine"
HEURISTICS_DIR = BASE_DIR / "heuristics"
WEIGHTS_DIR = BASE_DIR / "weights"
DATASET_ROOT = BASE_DIR / "FYP-DataSet"

for p in (str(BASE_DIR), str(PIPELINE_ENGINE_DIR), str(HEURISTICS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from local_hamer_pipeline import (
    SEQ_LOC_DIM,
    SEQ_LOC_LEN,
    build_location_feature_vector,
    build_location_sequence_tensor,
    compute_body_frame_features_from_landmarks,
    compute_kinetic_apex,
    pick_dom_and_nondom_hand,
    select_video_dominant_side,
)
import sigml_grammar_linter as sgl

# Canonical anatomical location normalization map
LOC_CANON = {
    "hammouth": "hamlips",
    "hamearlobe": "hamear",
    "hameyes": "hameyes",
    "hameyebrows": "hameyes",
    "hamnostrils": "hamnose",
    "hamcheekbone": "hamcheek",
    "hamhead": "hamforehead",
    "hambelowstomach": "hamstomach",
    "hamtongue": "hamlips",
    "hamteeth": "hamlips",
    "hamunderlip": "hamlips",
    "hamupperlip": "hamlips",
    "hambackofhand": "hamhandback",
    "hamwrist": "hamwristback",
}

TORSO_ZONES = {"hamchest", "hamshoulders", "hamshouldertop", "hamstomach", "hambelly"}

# True upper-body / head / arm / non-dom-hand location surfaces ONLY (excludes finger handshape modifiers)
KNOWN_LOC_TAGS = {t.lower() for t in sgl.LOCATION_BODY_ARM_TOKENS}


def canonicalize_location(tag: str) -> str:
    t = (tag or "").strip().lower()
    if not t or t in {"none", "nan", "unknown"}:
        return "hamneutralspace"
    if t == "hambelly":
        return "hamstomach"
    return LOC_CANON.get(t, t)


def _parse_sigml_internal(sigml_path: Path, fallback_loc: str, fallback_touch: bool):
    """
    Parses <hamnosys_manual> by stroke phase, ignoring non-dominant branch inside
    `hamparbegin ... hamplus ... hamparend` when reading location and contact tags.
    Returns (raw_loc, unified_loc, has_touch, has_close, is_multi_loc).
    """
    if not sigml_path or not sigml_path.exists():
        raw_loc = canonicalize_location(fallback_loc)
        unified = "hamneutralspace" if (raw_loc in TORSO_ZONES and not fallback_touch) else raw_loc
        return raw_loc, unified, bool(fallback_touch), False, False

    try:
        root = ET.parse(str(sigml_path)).getroot()
        manual = root.find(".//hamnosys_manual")
        if manual is None:
            raw_loc = canonicalize_location(fallback_loc)
            unified = "hamneutralspace" if (raw_loc in TORSO_ZONES and not fallback_touch) else raw_loc
            return raw_loc, unified, bool(fallback_touch), False, False

        phase1_dom_tags = []
        dom_tags = []
        all_tags = []
        par_depth = 0
        in_nondom_branch = False
        past_seq_compound = False

        for el in manual:
            t = el.tag.strip().lower()
            all_tags.append(t)
            if t == "hamparbegin":
                par_depth += 1
            elif t == "hamplus" and par_depth == 0:
                past_seq_compound = True
                continue
            elif t == "hamplus" and par_depth == 1:
                in_nondom_branch = True
                continue
            elif t == "hamparend":
                if par_depth == 1:
                    in_nondom_branch = False
                par_depth = max(0, par_depth - 1)
            if not in_nondom_branch:
                dom_tags.append(t)
                if not past_seq_compound:
                    phase1_dom_tags.append(t)

        # Prefer dominant Phase-1 explicit location; fallback to later dominant branch / all tags / CSV
        phase1_locs = [canonicalize_location(t) for t in phase1_dom_tags if t in KNOWN_LOC_TAGS]
        dom_locs = [canonicalize_location(t) for t in dom_tags if t in KNOWN_LOC_TAGS]
        if phase1_locs:
            raw_loc = phase1_locs[0]
            active_phase_tags = phase1_dom_tags
        elif dom_locs:
            raw_loc = dom_locs[0]
            active_phase_tags = dom_tags
        else:
            all_locs = [canonicalize_location(t) for t in all_tags if t in KNOWN_LOC_TAGS]
            raw_loc = all_locs[0] if all_locs else canonicalize_location(fallback_loc)
            active_phase_tags = dom_tags if dom_tags else all_tags

        # Check touch/close strictly on the active dominant phase of raw_loc (no Phase-2/non-dom leakage)
        has_touch = ("hamtouch" in active_phase_tags)
        has_close = ("hamclose" in active_phase_tags)
        is_multi_loc = len(set(dom_locs)) > 1

        if raw_loc in TORSO_ZONES and not (has_touch or has_close):
            unified = "hamneutralspace"
        else:
            unified = raw_loc
        return raw_loc, unified, has_touch, has_close, is_multi_loc
    except Exception:
        raw_loc = canonicalize_location(fallback_loc)
        unified = "hamneutralspace" if (raw_loc in TORSO_ZONES and not fallback_touch) else raw_loc
        return raw_loc, unified, bool(fallback_touch), False, False


def parse_sigml_dominant_location(sigml_path: Path, fallback_loc: str, fallback_touch: bool):
    """Returns (raw_loc, unified_loc, has_touch) for training and evaluation parity."""
    raw_loc, unified, has_touch, _, _ = _parse_sigml_internal(sigml_path, fallback_loc, fallback_touch)
    return raw_loc, unified, has_touch


def discover_paired_samples(target_langs):
    """Collects all paired (video, ground-truth location) entries across requested languages."""
    samples = []
    for lang in target_langs:
        lang = lang.upper()
        ldir = DATASET_ROOT / lang
        if not ldir.exists():
            print(f"[Skip] {lang}: folder not found at {ldir}")
            continue

        if lang == "ISL":
            csv_path = ldir / "isl_ground_truth_labels.csv"
            if not csv_path.exists():
                print(f"[Skip] ISL CSV missing at {csv_path}")
                continue
            search_dirs = [ldir / "videos" / "testing", ldir / "videos"]
            sigml_dir = ldir / "sigml"
            with open(csv_path, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    vname = str(row.get("video_file", "")).strip()
                    vpath = next((d / vname for d in search_dirs if (d / vname).exists()), None)
                    if vpath is None:
                        continue
                    sname = str(row.get("sigml_file", "")).strip()
                    spath = (sigml_dir / sname) if sname else Path("")
                    fb_touch = str(row.get("contact", "")).strip().lower() == "hamtouch"
                    raw_loc, unified_loc, has_touch, has_close, is_multi_loc = _parse_sigml_internal(
                        spath, str(row.get("location", "")), fb_touch
                    )
                    samples.append({
                        "lang": "ISL",
                        "stem": Path(vname).stem,
                        "video_file": vname,
                        "video_path": str(vpath),
                        "raw_loc": raw_loc,
                        "unified_loc": unified_loc,
                        "has_touch": has_touch,
                        "has_close": has_close,
                        "is_multi_loc": is_multi_loc,
                    })
        else:
            csv_path = ldir / f"{lang.lower()}_clean_ground_truth.csv"
            if not csv_path.exists():
                print(f"[Skip] {lang}: {csv_path.name} not found yet")
                continue
            search_dirs = [ldir / "reference_videos", ldir / "extra_videos", ldir / "videos"]
            sigml_dir = ldir / "sigml"
            with open(csv_path, encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    vname = str(row.get("video_file", "")).strip()
                    vpath = next((d / vname for d in search_dirs if (d / vname).exists()), None)
                    if vpath is None:
                        continue
                    sname = str(row.get("sigml_file", "")).strip()
                    spath = (sigml_dir / sname) if sname else Path("")
                    fb_touch = str(row.get("has_touch", "")).strip().lower() == "true"
                    raw_loc, unified_loc, has_touch, has_close, is_multi_loc = _parse_sigml_internal(
                        spath, str(row.get("location", "")), fb_touch
                    )
                    samples.append({
                        "lang": lang,
                        "stem": str(row.get("stem", Path(vname).stem)),
                        "video_file": vname,
                        "video_path": str(vpath),
                        "raw_loc": raw_loc,
                        "unified_loc": unified_loc,
                        "has_touch": has_touch,
                        "has_close": has_close,
                        "is_multi_loc": is_multi_loc,
                    })
    return samples


def perturb_landmarks_list(lms, sx, sy, cos_a, sin_a, cx, cy, rng, sigma=0.0025):
    if lms is None:
        return None
    out = []
    for p in lms:
        dx = (float(p.x) - cx) * sx
        dy = (float(p.y) - cy) * sy
        nx = cx + dx * cos_a - dy * sin_a + float(rng.normal(0.0, sigma))
        ny = cy + dx * sin_a + dy * cos_a + float(rng.normal(0.0, sigma))
        nz = float(p.z) + float(rng.normal(0.0, sigma))
        vis = float(getattr(p, "visibility", 1.0))
        out.append(SimpleNamespace(x=nx, y=ny, z=nz, visibility=vis))
    return out


TARGET_LOC_DIM = 54


def extract_video_bundle(hand_detector, pose_detector, video_path: str, n_aug: int, rng):
    """Runs HandLandmarker + Pose once and returns clean+augmented 54-D tabular vectors AND (24, 45) sequences."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, None, None, None
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, total_frames // 32) if total_frames > 36 else 1

    detected_frames = []
    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret or frame is None:
            break
        frame_idx += 1
        if stride > 1 and (frame_idx % stride != 0):
            continue

        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        hres = hand_detector.detect(mp_image)
        if not hres.hand_landmarks:
            continue

        hands_data = []
        for i, lms in enumerate(hres.hand_landmarks):
            xs = [p.x * w for p in lms]
            ys = [p.y * h for p in lms]
            area = (max(xs) - min(xs)) * (max(ys) - min(ys))
            is_right = True
            if hres.handedness and i < len(hres.handedness):
                is_right = (hres.handedness[i][0].category_name == "Right")
            hands_data.append({"area": area, "is_right": is_right, "wrist_2d": (lms[0].x, lms[0].y), "lms": lms})
        detected_frames.append({"rgb": rgb, "h": h, "w": w, "hands_data": hands_data})

    cap.release()
    if len(detected_frames) < 2:
        return None, None, None, None

    # Lock video-level dominant hand across clip and handle same-handedness collisions
    dom_is_right_video = select_video_dominant_side([df["hands_data"] for df in detected_frames])

    clean_frames = []
    aug_frames = [[] for _ in range(n_aug)]
    wrist_2d_list = []
    pose_cache = [None]

    aug_params = []
    for _ in range(n_aug):
        sx = float(rng.uniform(0.92, 1.08))
        sy = float(rng.uniform(0.92, 1.08))
        ang = float(np.radians(rng.uniform(-5.0, 5.0)))
        aug_params.append((sx, sy, float(np.cos(ang)), float(np.sin(ang))))

    for df in detected_frames:
        dom_h, nondom_h = pick_dom_and_nondom_hand(df["hands_data"], dom_is_right_video)
        rgb, h, w = df["rgb"], df["h"], df["w"]

        small = cv2.resize(rgb, (320, max(1, int(h * 320 / w)))) if w > 320 else rgb
        pres = pose_detector.process(small)
        if pres and pres.pose_landmarks:
            pose_cache[0] = pres
        elif pose_cache[0] is not None:
            pres = pose_cache[0]
        else:
            continue

        plm = pres.pose_landmarks.landmark
        wlm = pres.pose_world_landmarks.landmark if pres.pose_world_landmarks else None

        bf = compute_body_frame_features_from_landmarks(
            plm, wlm, dom_h["lms"], nondom_h["lms"] if nondom_h else None, is_dom_right=dom_h["is_right"]
        )
        if bf is None:
            continue

        clean_frames.append(bf)
        wrist_2d_list.append(dom_h["wrist_2d"])

        # Camera-realistic augmentations around shoulder midpoint
        cx = 0.5 * (float(plm[11].x) + float(plm[12].x))
        cy = 0.5 * (float(plm[11].y) + float(plm[12].y))
        for k_idx, (sx, sy, cos_a, sin_a) in enumerate(aug_params):
            plm_a = perturb_landmarks_list(plm, sx, sy, cos_a, sin_a, cx, cy, rng, sigma=0.002)
            dom_a = perturb_landmarks_list(dom_h["lms"], sx, sy, cos_a, sin_a, cx, cy, rng, sigma=0.0025)
            non_a = perturb_landmarks_list(nondom_h["lms"] if nondom_h else None, sx, sy, cos_a, sin_a, cx, cy, rng, sigma=0.0025)
            wlm_a = perturb_landmarks_list(wlm, sx, sy, cos_a, sin_a, 0.0, 0.0, rng, sigma=0.003) if wlm else None
            bf_a = compute_body_frame_features_from_landmarks(plm_a, wlm_a, dom_a, non_a, is_dom_right=dom_h["is_right"])
            aug_frames[k_idx].append(bf_a)

    T = len(clean_frames)
    if T < 2:
        return None, None, None, None

    # Compute apex frame identically to inference logic (elevation-gated 2D velocity)
    apex_idx, _, _ = compute_kinetic_apex(wrist_2d_list)

    vec_clean = build_location_feature_vector(clean_frames, apex_idx, target_dim=TARGET_LOC_DIM)
    seq_clean = build_location_sequence_tensor(clean_frames, apex_idx, seq_len=SEQ_LOC_LEN)
    if vec_clean is None or seq_clean is None:
        return None, None, None, None

    vecs_aug, seqs_aug = [], []
    for k_idx in range(n_aug):
        va = build_location_feature_vector(aug_frames[k_idx], apex_idx, target_dim=TARGET_LOC_DIM)
        sa = build_location_sequence_tensor(aug_frames[k_idx], apex_idx, seq_len=SEQ_LOC_LEN)
        vecs_aug.append(va if va is not None else vec_clean.copy())
        seqs_aug.append(sa if sa is not None else seq_clean.copy())
    arr_va = np.stack(vecs_aug, axis=0) if vecs_aug else np.empty((0, TARGET_LOC_DIM), dtype=np.float32)
    arr_sa = np.stack(seqs_aug, axis=0) if seqs_aug else np.empty((0, SEQ_LOC_LEN, SEQ_LOC_DIM), dtype=np.float32)
    return vec_clean, arr_va, seq_clean, arr_sa


def extract_video_features(hand_detector, pose_detector, video_path: str, n_aug: int, rng):
    """Backwards-compatible wrapper returning (vec_clean, vecs_aug)."""
    vc, va, _, _ = extract_video_bundle(hand_detector, pose_detector, video_path, n_aug, rng)
    return vc, va


_WORKER_HAND = None
_WORKER_POSE = None
_WORKER_AUG = 2
_WORKER_SEED = 42


def _init_worker(n_aug: int, seed: int):
    global _WORKER_HAND, _WORKER_POSE, _WORKER_AUG, _WORKER_SEED
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    task_path = WEIGHTS_DIR / "hand_landmarker.task"
    if not task_path.exists():
        task_path = BASE_DIR / "hamer_3d_engine" / "hand_landmarker.task"
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(task_path)),
        num_hands=2,
        min_hand_detection_confidence=0.35,
        min_tracking_confidence=0.35,
    )
    _WORKER_HAND = mp_vision.HandLandmarker.create_from_options(options)
    _WORKER_POSE = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=0, min_detection_confidence=0.4)
    _WORKER_AUG = n_aug
    _WORKER_SEED = seed


def _process_one_sample(args_tuple):
    idx_seed, sample = args_tuple
    rng = np.random.default_rng(_WORKER_SEED + idx_seed)
    xc, xa, xs, xsa = extract_video_bundle(_WORKER_HAND, _WORKER_POSE, sample["video_path"], _WORKER_AUG, rng)
    return sample, xc, xa, xs, xsa


def main():
    parser = argparse.ArgumentParser(description=f"Extract and cache {TARGET_LOC_DIM}-D tabular + ({SEQ_LOC_LEN}x{SEQ_LOC_DIM}) sequence features.")
    parser.add_argument("--langs", nargs="+", default=["DGS", "ISL", "BSL", "LSF", "GSL"], help="Datasets to extract")
    parser.add_argument("--aug", type=int, default=2, help="Number of augmented copies per video (default: 2)")
    parser.add_argument("--workers", type=int, default=min(6, max(1, os.cpu_count() or 4)), help="Parallel worker processes (default: 4-6)")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on total videos (for quick tests)")
    parser.add_argument("--out", default=str(WEIGHTS_DIR / "location_features_cache.npz"), help="Output .npz cache path")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract all samples instead of resuming")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)

    samples = discover_paired_samples(args.langs)
    if args.limit:
        samples = samples[: args.limit]
    if not samples:
        print("[Error] No paired video+location samples found!")
        sys.exit(1)

    by_lang = collections.Counter(s["lang"] for s in samples)
    print("=" * 80)
    print(f"LOCATION FEATURE EXTRACTION ({TARGET_LOC_DIM}-D + {SEQ_LOC_LEN}x{SEQ_LOC_DIM} Seq, aug={args.aug}, workers={args.workers})")
    print(f"Discovered pairs: {len(samples)} -> {dict(by_lang)}")
    print(f"Output cache:     {out_path}")
    print("=" * 80, flush=True)

    # Load existing cache in resume mode
    existing = {}
    if out_path.exists() and not args.overwrite:
        try:
            npz = np.load(out_path, allow_pickle=False)
            if (
                npz["X_clean"].shape[1] == TARGET_LOC_DIM
                and "X_seq" in npz
                and tuple(npz["X_seq"].shape[1:]) == (SEQ_LOC_LEN, SEQ_LOC_DIM)
            ):
                for i in range(len(npz["stems"])):
                    key = f"{npz['langs'][i]}::{npz['video_files'][i]}"
                    existing[key] = (
                        npz["X_clean"][i],
                        npz["X_aug"][i] if "X_aug" in npz else np.empty((0, TARGET_LOC_DIM), dtype=np.float32),
                        npz["X_seq"][i],
                        npz["X_seq_aug"][i] if "X_seq_aug" in npz else np.empty((0, SEQ_LOC_LEN, SEQ_LOC_DIM), dtype=np.float32),
                        str(npz["langs"][i]),
                        str(npz["stems"][i]),
                        str(npz["video_files"][i]),
                    )
                print(f"[Resume] Loaded {len(existing)} already cached samples from {out_path.name}", flush=True)
        except Exception as e:
            print(f"[Resume Warning] Ignoring existing cache ({e})")

    X_clean_list, X_aug_list = [], []
    X_seq_list, X_seq_aug_list = [], []
    y_uni_list, y_raw_list = [], []
    touch_list, close_list, multi_list = [], [], []
    lang_list, stem_list, vfile_list = [], [], []
    skipped = 0
    t0 = time.time()

    todo = []
    for s in samples:
        key = f"{s['lang']}::{s['video_file']}"
        if key in existing and existing[key][1].shape[0] == args.aug and existing[key][3].shape[0] == args.aug:
            xc, xa, xs, xsa, lg, st, vf = existing[key]
            X_clean_list.append(xc)
            X_aug_list.append(xa)
            X_seq_list.append(xs)
            X_seq_aug_list.append(xsa)
            y_uni_list.append(s["unified_loc"])
            y_raw_list.append(s["raw_loc"])
            touch_list.append(bool(s["has_touch"]))
            close_list.append(bool(s["has_close"]))
            multi_list.append(bool(s["is_multi_loc"]))
            lang_list.append(lg)
            stem_list.append(st)
            vfile_list.append(vf)
        else:
            todo.append(s)

    print(f"[Queue] {len(X_clean_list)} reused from cache | {len(todo)} videos to extract...", flush=True)

    def _append_sample(s, xc, xa, xs, xsa):
        X_clean_list.append(xc)
        X_aug_list.append(xa)
        X_seq_list.append(xs)
        X_seq_aug_list.append(xsa)
        y_uni_list.append(s["unified_loc"])
        y_raw_list.append(s["raw_loc"])
        touch_list.append(bool(s["has_touch"]))
        close_list.append(bool(s["has_close"]))
        multi_list.append(bool(s["is_multi_loc"]))
        lang_list.append(s["lang"])
        stem_list.append(s["stem"])
        vfile_list.append(s["video_file"])

    if todo:
        if args.workers <= 1:
            _init_worker(args.aug, args.seed)
            for idx, s in enumerate(todo, 1):
                _, xc, xa, xs, xsa = _process_one_sample((idx, s))
                if xc is None:
                    skipped += 1
                else:
                    _append_sample(s, xc, xa, xs, xsa)
                if idx % 10 == 0 or idx == len(todo):
                    elapsed = time.time() - t0
                    rate = idx / max(elapsed, 1e-6)
                    eta = (len(todo) - idx) / max(rate, 1e-6)
                    print(
                        f"  [{idx:4d}/{len(todo):4d}] kept={len(X_clean_list)} skipped={skipped} "
                        f"| {rate:.2f} vid/s | ETA {eta/60:.1f}m | last={s['lang']}:{s['video_file']}",
                        flush=True,
                    )
                if idx % 200 == 0:
                    _save_npz(
                        out_path, X_clean_list, X_aug_list, X_seq_list, X_seq_aug_list,
                        y_uni_list, y_raw_list, touch_list, close_list, multi_list,
                        lang_list, stem_list, vfile_list,
                    )
        else:
            with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(args.aug, args.seed)) as ex:
                futs = {ex.submit(_process_one_sample, (idx, s)): s for idx, s in enumerate(todo, 1)}
                for done_i, fut in enumerate(as_completed(futs), 1):
                    s, xc, xa, xs, xsa = fut.result()
                    if xc is None:
                        skipped += 1
                    else:
                        _append_sample(s, xc, xa, xs, xsa)
                    if done_i % 10 == 0 or done_i == len(todo):
                        elapsed = time.time() - t0
                        rate = done_i / max(elapsed, 1e-6)
                        eta = (len(todo) - done_i) / max(rate, 1e-6)
                        print(
                            f"  [{done_i:4d}/{len(todo):4d}] kept={len(X_clean_list)} skipped={skipped} "
                            f"| {rate:.2f} vid/s | ETA {eta/60:.1f}m | last={s['lang']}:{s['video_file']}",
                            flush=True,
                        )
                    if done_i % 200 == 0:
                        _save_npz(
                            out_path, X_clean_list, X_aug_list, X_seq_list, X_seq_aug_list,
                            y_uni_list, y_raw_list, touch_list, close_list, multi_list,
                            lang_list, stem_list, vfile_list,
                        )

    _save_npz(
        out_path, X_clean_list, X_aug_list, X_seq_list, X_seq_aug_list,
        y_uni_list, y_raw_list, touch_list, close_list, multi_list,
        lang_list, stem_list, vfile_list,
    )
    print("=" * 80)
    print(f"DONE in {(time.time() - t0)/60:.2f} min! Saved {len(X_clean_list)} clips (skipped={skipped}) -> {out_path}")
    print("=" * 80)


def _save_npz(out_path, xc, xa, xs, xsa, yu, yr, ht, hc, ml, lg, st, vf):
    if not xc:
        return
    np.savez_compressed(
        out_path,
        X_clean=np.stack(xc, axis=0).astype(np.float32),
        X_aug=np.stack(xa, axis=0).astype(np.float32),
        X_seq=np.stack(xs, axis=0).astype(np.float32),
        X_seq_aug=np.stack(xsa, axis=0).astype(np.float32),
        y_unified=np.array(yu),
        y_raw=np.array(yr),
        has_touch=np.array(ht, dtype=bool),
        has_close=np.array(hc, dtype=bool),
        is_multi_loc=np.array(ml, dtype=bool),
        langs=np.array(lg),
        stems=np.array(st),
        video_files=np.array(vf),
    )


if __name__ == "__main__":
    main()
