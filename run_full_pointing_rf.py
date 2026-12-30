"""
Full-Dataset Leak-Free 5-Fold Group CV Evaluation for Pointing Direction (Random Forest)
Dataset: SignAtlas-Data/FYP-DataSet-main/{BSL, DGS, GSL, ISL, LSF}

Evaluates ALL normal (original) and augmented videos (~66K clips) across all 5 languages:
  - Features: 190-D universal 3D hand skeleton + 2D foreshortening + extended-finger
              vectors (95-D apex frame + 95-D median frame over 5 sampled frames in [20%, 80%]).
  - Split: Leak-free 5-fold StratifiedGroupKFold grouped by original video ID, so no
           augmented variant of a test video ever appears in the training fold.
  - Models:
      1. Baseline Geometric (Old)   -- Zero-Shot (wrist -> middle MCP)
      2. Improved Geometric (New)   -- Zero-Shot (extended fingers at apex frame)
      3. Random Forest (Orig Only)  -- Trained on normal videos only in each train fold
      4. Random Forest (Orig + Aug) -- Trained on normal + augmented videos in each train fold

Outputs (in pointing_rf_full_eval/results/):
  - <LANG>_rf_model_comparison.csv
  - <LANG>_rf_aug_breakdown.csv
  - <LANG>_rf_summary.csv
  - <LANG>_rf_per_clip.csv
  - ALL_LANGUAGES_rf_model_comparison.csv
  - ALL_LANGUAGES_rf_aug_breakdown.csv
  - ALL_LANGUAGES_rf_summary.csv
  - features/<LANG>_features.npz (resumable cache)
"""

import argparse
import concurrent.futures
import csv
import os
import re
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_py
from mediapipe.tasks.python import vision
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold

WORKSPACE = Path(r"d:\amrita\FYP\full_agumented_dataset")
DATA_ROOT = WORKSPACE / "SignAtlas-Data" / "FYP-DataSet-main"
MODEL_PATH = WORKSPACE / "pointing_direction" / "weights" / "hand_landmarker.task"
OUT_DIR = WORKSPACE / "pointing_rf_full_eval" / "results"
FEAT_DIR = OUT_DIR / "features"

LANGUAGES = ["BSL", "DGS", "GSL", "ISL", "LSF"]

_thread_local = threading.local()


def get_hl() -> vision.HandLandmarker:
    hl = getattr(_thread_local, "hl", None)
    if hl is None:
        opts = vision.HandLandmarkerOptions(
            base_options=mp_py.BaseOptions(model_asset_path=str(MODEL_PATH)),
            num_hands=2,
            min_hand_detection_confidence=0.25,
            min_hand_presence_confidence=0.25,
        )
        hl = vision.HandLandmarker.create_from_options(opts)
        _thread_local.hl = hl
    return hl


def parse_ext_finger(sigml_path: Path) -> str | None:
    try:
        txt = sigml_path.read_text(encoding="utf-8", errors="ignore")
        m = re.search(r"<hamextfinger([a-z]+)\s*/?>", txt)
        if m:
            return "hamextfinger" + m.group(1)
    except Exception:
        pass
    return None


def norm_gloss(s: str) -> str:
    s = re.sub(r"\s*\[.*?\]\s*", "", s)
    s = re.sub(r"\s*\(.*?\)\s*", "", s)
    s = re.sub(r"[^a-z0-9]+", "", s.lower())
    return s


def build_isl_sigml_lookup(sigml_dir: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    exact = {p.stem.lower(): p for p in sigml_dir.glob("*.sigml")}
    normed: dict[str, Path] = {}
    for p in sigml_dir.glob("*.sigml"):
        key = norm_gloss(p.stem)
        if key and key not in normed:
            normed[key] = p
    return exact, normed


def resolve_isl_sigml(orig_video_name: str, gloss: str, exact: dict[str, Path], normed: dict[str, Path]) -> Path | None:
    stem = Path(orig_video_name).stem
    for cand in [stem, gloss]:
        if not cand:
            continue
        if cand.lower() in exact:
            return exact[cand.lower()]
        for part in re.split(r"\s+or\s+|/|,|\|", cand, flags=re.I):
            part = part.strip()
            if part.lower() in exact:
                return exact[part.lower()]
            nk = norm_gloss(part)
            if nk in normed:
                return normed[nk]
        nk = norm_gloss(cand)
        if nk in normed:
            return normed[nk]
    return None


def build_tasks_for_language(lang: str, max_orig: int = 0, seed: int = 42) -> tuple[list[dict], dict]:
    ld = DATA_ROOT / lang
    manifest_path = ld / "augmented_videos" / "augmentation_manifest.csv"
    seen_orig: dict[str, dict] = {}
    augs_by_stem: dict[str, list[dict]] = defaultdict(list)
    skipped_no_sigml = 0
    skipped_no_ef = 0
    skipped_missing_file = 0

    if lang == "ISL":
        exact, normed = build_isl_sigml_lookup(ld / "sigml")
        with open(manifest_path, encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                orig_name = r["original_video"]
                stem = Path(orig_name).stem
                orig_path = ld / "original_videos" / orig_name
                aug_type = r["augmentation_type"]
                aug_path = ld / "augmented_videos" / r["subfolder"] / r["video_file"]

                if stem not in seen_orig:
                    sp = resolve_isl_sigml(orig_name, r.get("gloss", ""), exact, normed)
                    if sp is None:
                        skipped_no_sigml += 1
                        seen_orig[stem] = {"valid": False}
                    else:
                        ef = parse_ext_finger(sp)
                        if not ef:
                            skipped_no_ef += 1
                            seen_orig[stem] = {"valid": False}
                        elif not orig_path.exists():
                            skipped_missing_file += 1
                            seen_orig[stem] = {"valid": False}
                        else:
                            seen_orig[stem] = {
                                "valid": True,
                                "ext_finger": ef,
                                "orig_path": orig_path,
                            }

                meta = seen_orig[stem]
                if not meta["valid"]:
                    continue
                if not aug_path.exists():
                    skipped_missing_file += 1
                    continue
                augs_by_stem[stem].append({
                    "language": lang,
                    "stem": stem,
                    "condition": "Augmented",
                    "augmentation_type": aug_type,
                    "ext_finger": meta["ext_finger"],
                    "video_path": str(aug_path),
                })
    else:
        with open(manifest_path, encoding="utf-8", errors="replace") as f:
            for r in csv.DictReader(f):
                src_rel = r["source_rel_path"]
                aug_rel = r["augmented_rel_path"]
                sigml_rel = r["sigml_rel_path"]
                aug_type = r["augmentation_type"]
                stem = Path(src_rel).stem
                src_path = DATA_ROOT / src_rel
                aug_path = DATA_ROOT / aug_rel
                sp = DATA_ROOT / sigml_rel

                if stem not in seen_orig:
                    if not sp.exists():
                        skipped_no_sigml += 1
                        seen_orig[stem] = {"valid": False}
                    else:
                        ef = parse_ext_finger(sp)
                        if not ef:
                            skipped_no_ef += 1
                            seen_orig[stem] = {"valid": False}
                        elif not src_path.exists():
                            skipped_missing_file += 1
                            seen_orig[stem] = {"valid": False}
                        else:
                            seen_orig[stem] = {
                                "valid": True,
                                "ext_finger": ef,
                                "orig_path": src_path,
                            }

                meta = seen_orig[stem]
                if not meta["valid"]:
                    continue
                if not aug_path.exists():
                    skipped_missing_file += 1
                    continue
                augs_by_stem[stem].append({
                    "language": lang,
                    "stem": stem,
                    "condition": "Augmented",
                    "augmentation_type": aug_type,
                    "ext_finger": meta["ext_finger"],
                    "video_path": str(aug_path),
                })

    valid_stems = sorted(st for st, v in seen_orig.items() if v.get("valid"))
    total_avail_orig = len(valid_stems)

    # Stratified sampling by ext_finger when max_orig > 0
    if max_orig > 0 and len(valid_stems) > max_orig:
        rng = np.random.RandomState(seed)
        by_cls: dict[str, list[str]] = defaultdict(list)
        for st in valid_stems:
            by_cls[seen_orig[st]["ext_finger"]].append(st)
        for lst in by_cls.values():
            rng.shuffle(lst)
        selected: list[str] = []
        # Round-robin across classes proportional to count
        classes = sorted(by_cls.keys(), key=lambda c: len(by_cls[c]), reverse=True)
        # First give proportional quotas (min 1 per class with >=5 examples)
        total_v = len(valid_stems)
        quotas = {c: max(1 if len(by_cls[c]) >= 5 else 0, int(round(max_orig * len(by_cls[c]) / total_v))) for c in classes}
        # Trim or pad to hit exact max_orig
        while sum(quotas.values()) > max_orig:
            for c in classes:
                if quotas[c] > 1 and sum(quotas.values()) > max_orig:
                    quotas[c] -= 1
        while sum(quotas.values()) < max_orig:
            for c in classes:
                if quotas[c] < len(by_cls[c]) and sum(quotas.values()) < max_orig:
                    quotas[c] += 1
        for c in classes:
            selected.extend(by_cls[c][:quotas[c]])
        valid_stems = sorted(selected)

    tasks: list[dict] = []
    for st in valid_stems:
        meta = seen_orig[st]
        tasks.append({
            "language": lang,
            "stem": st,
            "condition": "Normal",
            "augmentation_type": "normal",
            "ext_finger": meta["ext_finger"],
            "video_path": str(meta["orig_path"]),
        })
    for st in valid_stems:
        tasks.extend(augs_by_stem[st])

    n_valid_orig = len(valid_stems)
    n_aug = len(tasks) - n_valid_orig
    stats = {
        "language": lang,
        "available_orig_clips": total_avail_orig,
        "valid_orig_clips": n_valid_orig,
        "valid_aug_clips": n_aug,
        "total_clips": len(tasks),
        "skipped_no_sigml_stems": skipped_no_sigml,
        "skipped_no_ext_finger_stems": skipped_no_ef,
        "skipped_missing_files": skipped_missing_file,
    }
    return tasks, stats


def frame_to_95d(lm_img, lm_world) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    wpts = np.array([[p.x, p.y, p.z] for p in lm_world], dtype=np.float32)
    ipts = np.array([[p.x, p.y, p.z] for p in lm_img], dtype=np.float32)

    palm_len = float(np.linalg.norm(wpts[9] - wpts[0])) + 1e-6
    w_norm = ((wpts - wpts[0]) / palm_len).reshape(-1)  # 63-D

    finger_pairs = ((2, 4), (5, 8), (9, 12), (13, 16), (17, 20))
    f_vecs = []
    ext_ratios = []
    for mcp_i, tip_i in finger_pairs:
        vf = wpts[tip_i] - wpts[mcp_i]
        vf = vf / (float(np.linalg.norm(vf)) + 1e-6)
        f_vecs.append(vf)
        d_tip = float(np.linalg.norm(wpts[tip_i] - wpts[0]))
        d_mcp = float(np.linalg.norm(wpts[mcp_i] - wpts[0])) + 1e-6
        ext_ratios.append(d_tip / d_mcp)
    f_vecs_flat = np.concatenate(f_vecs, axis=0)  # 15-D
    ext_arr = np.array(ext_ratios, dtype=np.float32)  # 5-D

    foreshort = []
    ipalm = float(np.linalg.norm(ipts[9, :2] - ipts[0, :2])) + 1e-6
    for a_i, b_i in ((0, 9), (5, 8), (9, 12)):
        dv2 = ipts[b_i, :2] - ipts[a_i, :2]
        n2 = float(np.linalg.norm(dv2)) + 1e-6
        u2 = dv2 / n2
        dz = float(ipts[b_i, 2] - ipts[a_i, 2]) / ipalm
        ratio_2d_3d = n2 / ipalm
        foreshort.extend([float(u2[0]), float(u2[1]), dz, ratio_2d_3d])
    foreshort_arr = np.array(foreshort, dtype=np.float32)  # 12-D

    feat95 = np.concatenate([w_norm, f_vecs_flat, foreshort_arr, ext_arr], axis=0)

    v_mcp = wpts[9] - wpts[0]
    v_mcp = v_mcp / (float(np.linalg.norm(v_mcp)) + 1e-6)

    ext_vs = []
    for (mcp_i, tip_i), r_ext in zip(finger_pairs[1:], ext_ratios[1:]):
        if r_ext > 1.35:
            vf = wpts[tip_i] - wpts[mcp_i]
            ext_vs.append(vf / (float(np.linalg.norm(vf)) + 1e-6))
    if ext_vs:
        v_imp = np.mean(ext_vs, axis=0)
        v_imp = v_imp / (float(np.linalg.norm(v_imp)) + 1e-6)
    else:
        v_imp = v_mcp

    elev_score = (1.0 - float(ipts[0, 1])) + 0.15 * float(np.mean(ext_ratios[1:]))
    return feat95, v_mcp, v_imp, elev_score


def vec_to_ham(v: np.ndarray, ratio_thresh: float = 0.55) -> str:
    x, y, z = float(v[0]), float(v[1]), float(v[2])
    ax = ("l" if x >= 0 else "r", abs(x))
    ay = ("u" if y <= 0 else "d", abs(y))
    az = ("o" if z <= 0 else "i", abs(z))
    axes = sorted([ay, ax, az], key=lambda t: t[1], reverse=True)
    p1, m1 = axes[0]
    p2, m2 = axes[1]
    if m2 >= m1 * ratio_thresh:
        order = {"u": 0, "d": 0, "o": 1, "i": 1, "l": 2, "r": 2}
        pair = "".join(sorted([p1, p2], key=lambda c: order[c]))
        return f"hamextfinger{pair}"
    return f"hamextfinger{p1}"


def axis_overlap(pred: str, gt: str) -> int:
    if not pred or pred == "none":
        return 0
    p = set(pred.replace("hamextfinger", ""))
    g = set(gt.replace("hamextfinger", ""))
    return 1 if (p & g) else 0


N_FRAMES = 5


def extract_clip_features(task: dict) -> dict:
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(task["video_path"])
    sampled = []
    if cap.isOpened():
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if n > 0:
            lo = min(n - 1, int(n * 0.22))
            hi = max(lo, min(n - 1, int(n * 0.78)))
            idxs = sorted(set(int(x) for x in np.linspace(lo, hi, N_FRAMES).round().astype(int)))
            idx_set = set(idxs)
            max_i = idxs[-1]
            for fi in range(max_i + 1):
                if fi in idx_set:
                    ret, f = cap.read()
                    if ret:
                        sampled.append(f)
                else:
                    cap.grab()
        else:
            frames = []
            while True:
                ret, f = cap.read()
                if not ret:
                    break
                frames.append(f)
            if frames:
                lo = int(len(frames) * 0.22)
                hi = max(lo, int(len(frames) * 0.78))
                for fi in np.linspace(lo, hi, N_FRAMES).round().astype(int):
                    sampled.append(frames[min(len(frames) - 1, int(fi))])
        cap.release()

    hl = get_hl()
    f95_list, vmcp_list, vimp_list, scores = [], [], [], []
    for frame in sampled:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hl.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        if not res.hand_world_landmarks:
            continue
        best_i = min(range(len(res.hand_landmarks)), key=lambda i: res.hand_landmarks[i][0].y)
        f95, vmcp, vimp, sc = frame_to_95d(res.hand_landmarks[best_i], res.hand_world_landmarks[best_i])
        f95_list.append(f95)
        vmcp_list.append(vmcp)
        vimp_list.append(vimp)
        scores.append(sc)

    fs = len(sampled)
    fd = len(f95_list)
    if fd == 0:
        return {
            **task,
            "feat190": np.zeros(190, dtype=np.float32),
            "pred_base": "none",
            "pred_imp": "none",
            "detected": 0,
            "frames_sampled": fs,
            "frames_detected": 0,
        }

    apex_i = int(np.argmax(scores))
    f_apex = f95_list[apex_i]
    f_med = np.median(np.stack(f95_list, axis=0), axis=0).astype(np.float32)
    feat190 = np.concatenate([f_apex, f_med], axis=0)
    mean_mcp = np.mean(vmcp_list, axis=0)
    mean_mcp /= float(np.linalg.norm(mean_mcp)) + 1e-6
    return {
        **task,
        "feat190": feat190,
        "pred_base": vec_to_ham(mean_mcp, 0.55),
        "pred_imp": vec_to_ham(vimp_list[apex_i], 0.55),
        "detected": 1,
        "frames_sampled": fs,
        "frames_detected": fd,
    }


def fmt_acc(correct: int, total: int) -> tuple[float, str]:
    pct = 100.0 * correct / max(total, 1)
    return round(pct, 2), f"{pct:.2f}% ({correct}/{total})"


def evaluate_language_rf(lang: str, z: np.lib.npyio.NpzFile) -> tuple[list[dict], list[dict], list[dict]]:
    X = z["X"]
    y = z["y"].astype(str)
    groups = z["stems"].astype(str)
    conditions = z["conditions"].astype(str)
    aug_types = z["aug_types"].astype(str)
    pred_base = z["pred_base"].astype(str)
    pred_imp = z["pred_imp"].astype(str)
    detected = z["detected"].astype(int)
    frames_sampled = z["frames_sampled"].astype(int)
    frames_detected = z["frames_detected"].astype(int)

    is_orig = conditions == "Normal"
    n_orig = int(np.sum(is_orig))
    n_aug = int(np.sum(~is_orig))
    n_tot = len(X)

    # Leak-free 5-fold StratifiedGroupKFold grouped by original video stem
    unique_groups = len(set(groups))
    n_splits = min(5, unique_groups)
    splitter = StratifiedGroupKFold(n_splits=n_splits) if unique_groups >= 5 else GroupKFold(n_splits=n_splits)
    splits = list(splitter.split(X, y, groups))

    rf_orig_preds = np.empty(n_tot, dtype=object)
    rf_aug_preds = np.empty(n_tot, dtype=object)

    t0 = time.time()
    for fold_i, (tr_idx, te_idx) in enumerate(splits, 1):
        # 1) Orig-Only Train
        tr_orig = tr_idx[is_orig[tr_idx]]
        clf_o = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1)
        clf_o.fit(X[tr_orig], y[tr_orig])
        rf_orig_preds[te_idx] = clf_o.predict(X[te_idx])

        # 2) Orig + Aug Train
        clf_a = RandomForestClassifier(n_estimators=250, random_state=42, n_jobs=-1)
        clf_a.fit(X[tr_idx], y[tr_idx])
        rf_aug_preds[te_idx] = clf_a.predict(X[te_idx])
        print(f"  [{lang}] CV fold {fold_i}/{n_splits} done (tr_orig={len(tr_orig)}, tr_all={len(tr_idx)}, te={len(te_idx)})", flush=True)
    print(f"  [{lang}] Random Forest 5-fold CV completed in {time.time()-t0:.1f}s", flush=True)

    rf_orig_preds = rf_orig_preds.astype(str)
    rf_aug_preds = rf_aug_preds.astype(str)

    # Compute axis-overlap arrays
    ov_base = np.array([axis_overlap(p, g) for p, g in zip(pred_base, y)], dtype=int)
    ov_imp = np.array([axis_overlap(p, g) for p, g in zip(pred_imp, y)], dtype=int)
    ov_rfo = np.array([axis_overlap(p, g) for p, g in zip(rf_orig_preds, y)], dtype=int)
    ov_rfa = np.array([axis_overlap(p, g) for p, g in zip(rf_aug_preds, y)], dtype=int)

    det_orig_pct = round(100.0 * float(np.sum(detected[is_orig])) / max(n_orig, 1), 2)
    det_aug_pct = round(100.0 * float(np.sum(detected[~is_orig])) / max(n_aug, 1), 2)
    det_tot_pct = round(100.0 * float(np.sum(detected)) / max(n_tot, 1), 2)

    n_tr_orig_avg = int(np.mean([np.sum(is_orig[tr]) for tr, _ in splits]))
    n_tr_aug_avg = int(np.mean([len(tr) for tr, _ in splits]))

    model_rows: list[dict] = []

    def add_model(model_name: str, regime: str, preds: np.ndarray, ov_arr: np.ndarray) -> None:
        c_o = int(np.sum((preds == y) & is_orig))
        c_a = int(np.sum((preds == y) & (~is_orig)))
        c_t = c_o + c_a
        o_o = int(np.sum(ov_arr[is_orig]))
        o_a = int(np.sum(ov_arr[~is_orig]))
        o_t = o_o + o_a
        po, so = fmt_acc(c_o, n_orig)
        pa, sa = fmt_acc(c_a, n_aug)
        pt, st = fmt_acc(c_t, n_tot)
        model_rows.append({
            "language": lang,
            "model": model_name,
            "training_regime": regime,
            "orig_total": n_orig,
            "orig_correct": c_o,
            "orig_acc_pct": po,
            "orig_axis_overlap_pct": round(100.0 * o_o / max(n_orig, 1), 2),
            "orig_det_pct": det_orig_pct,
            "orig_display": so,
            "aug_total": n_aug,
            "aug_correct": c_a,
            "aug_acc_pct": pa,
            "aug_axis_overlap_pct": round(100.0 * o_a / max(n_aug, 1), 2),
            "aug_det_pct": det_aug_pct,
            "aug_display": sa,
            "combined_total": n_tot,
            "combined_correct": c_t,
            "combined_acc_pct": pt,
            "combined_axis_overlap_pct": round(100.0 * o_t / max(n_tot, 1), 2),
            "combined_det_pct": det_tot_pct,
            "combined_display": st,
        })

    add_model("Baseline Geometric (Old)", "Zero-Shot", pred_base, ov_base)
    add_model("Improved Geometric (New)", "Zero-Shot", pred_imp, ov_imp)
    add_model("Random Forest", f"Orig Only Train (~{n_tr_orig_avg}/fold)", rf_orig_preds, ov_rfo)
    add_model("Random Forest", f"Orig + Aug Train (~{n_tr_aug_avg}/fold)", rf_aug_preds, ov_rfa)

    # Per-augmentation breakdown
    aug_rows: list[dict] = []
    unique_augs = sorted(set(aug_types[~is_orig]))
    for aug in unique_augs:
        mask = aug_types == aug
        n_c = int(np.sum(mask))
        det_c = int(np.sum(detected[mask]))
        fr_pct = 100.0 * float(np.sum(frames_detected[mask])) / max(float(np.sum(frames_sampled[mask])), 1.0)
        aug_rows.append({
            "language": lang,
            "augmentation_type": aug,
            "clips": n_c,
            "clip_det_pct": round(100.0 * det_c / max(n_c, 1), 2),
            "frame_det_pct": round(fr_pct, 2),
            "baseline_geom_strict_pct": round(100.0 * int(np.sum((pred_base == y) & mask)) / max(n_c, 1), 2),
            "improved_geom_strict_pct": round(100.0 * int(np.sum((pred_imp == y) & mask)) / max(n_c, 1), 2),
            "rf_orig_train_strict_pct": round(100.0 * int(np.sum((rf_orig_preds == y) & mask)) / max(n_c, 1), 2),
            "rf_orig_aug_train_strict_pct": round(100.0 * int(np.sum((rf_aug_preds == y) & mask)) / max(n_c, 1), 2),
            "rf_orig_train_overlap_pct": round(100.0 * int(np.sum(ov_rfo[mask])) / max(n_c, 1), 2),
            "rf_orig_aug_train_overlap_pct": round(100.0 * int(np.sum(ov_rfa[mask])) / max(n_c, 1), 2),
        })

    # Unified summary CSV (normal + augmented_all + each individual aug)
    summary_rows: list[dict] = []

    def add_sum_row(cond: str, aug_label: str, mask: np.ndarray) -> None:
        n_c = int(np.sum(mask))
        det_c = int(np.sum(detected[mask]))
        fr_pct = 100.0 * float(np.sum(frames_detected[mask])) / max(float(np.sum(frames_sampled[mask])), 1.0)
        summary_rows.append({
            "language": lang,
            "condition": cond,
            "augmentation_type": aug_label,
            "total_clips": n_c,
            "hands_detected_clips": det_c,
            "clip_detection_pct": round(100.0 * det_c / max(n_c, 1), 2),
            "frame_detection_pct": round(fr_pct, 2),
            "baseline_geom_strict_pct": round(100.0 * int(np.sum((pred_base == y) & mask)) / max(n_c, 1), 2),
            "improved_geom_strict_pct": round(100.0 * int(np.sum((pred_imp == y) & mask)) / max(n_c, 1), 2),
            "rf_orig_train_strict_pct": round(100.0 * int(np.sum((rf_orig_preds == y) & mask)) / max(n_c, 1), 2),
            "rf_orig_train_overlap_pct": round(100.0 * int(np.sum(ov_rfo[mask])) / max(n_c, 1), 2),
            "rf_orig_aug_train_strict_pct": round(100.0 * int(np.sum((rf_aug_preds == y) & mask)) / max(n_c, 1), 2),
            "rf_orig_aug_train_overlap_pct": round(100.0 * int(np.sum(ov_rfa[mask])) / max(n_c, 1), 2),
        })

    add_sum_row("normal", "normal", is_orig)
    add_sum_row("augmented_all", "ALL_AUGMENTATIONS", ~is_orig)
    for aug in unique_augs:
        add_sum_row("augmented", aug, aug_types == aug)

    # Per-clip CSV
    per_clip_csv = OUT_DIR / f"{lang}_rf_per_clip.csv"
    with open(per_clip_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "language", "stem", "condition", "augmentation_type",
            "ground_truth", "hand_detected", "frames_sampled", "frames_detected",
            "pred_baseline_geom", "pred_improved_geom",
            "pred_rf_orig_train", "rf_orig_strict", "rf_orig_overlap",
            "pred_rf_orig_aug_train", "rf_orig_aug_strict", "rf_orig_aug_overlap",
        ])
        for i in range(n_tot):
            w.writerow([
                lang, groups[i], conditions[i], aug_types[i],
                y[i], int(detected[i]), int(frames_sampled[i]), int(frames_detected[i]),
                pred_base[i], pred_imp[i],
                rf_orig_preds[i], int(rf_orig_preds[i] == y[i]), int(ov_rfo[i]),
                rf_aug_preds[i], int(rf_aug_preds[i] == y[i]), int(ov_rfa[i]),
            ])

    return model_rows, aug_rows, summary_rows


def main() -> None:
    global N_FRAMES
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--max-orig", type=int, default=0, help="Stratified max original videos per language (0 = all)")
    parser.add_argument("--frames", type=int, default=3, help="Frames sampled per video")
    parser.add_argument("--languages", nargs="*", default=LANGUAGES)
    args = parser.parse_args()
    N_FRAMES = max(1, args.frames)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FEAT_DIR.mkdir(parents=True, exist_ok=True)

    all_model_rows: list[dict] = []
    all_aug_rows: list[dict] = []
    all_summary_rows: list[dict] = []
    dataset_stats: list[dict] = []
    t_glob = time.time()

    for lang in args.languages:
        tag = f"n{args.max_orig}_f{N_FRAMES}" if args.max_orig > 0 else f"all_f{N_FRAMES}"
        cache_npz = FEAT_DIR / f"{lang}_{tag}_features.npz"
        if cache_npz.exists():
            print(f"[{lang}] Loading cached features from {cache_npz}", flush=True)
            z = np.load(cache_npz, allow_pickle=True)
            n_o = int(np.sum(z["conditions"].astype(str) == "Normal"))
            n_a = int(np.sum(z["conditions"].astype(str) == "Augmented"))
            dataset_stats.append({
                "language": lang, "available_orig_clips": n_o,
                "valid_orig_clips": n_o, "valid_aug_clips": n_a,
                "total_clips": n_o + n_a, "skipped_no_sigml_stems": 0,
                "skipped_no_ext_finger_stems": 0, "skipped_missing_files": 0,
            })
        else:
            tasks, stats = build_tasks_for_language(lang, max_orig=args.max_orig)
            dataset_stats.append(stats)
            print(
                f"\n=== [{lang}] Extracting 190-D features ({N_FRAMES} frames/clip): "
                f"{stats['valid_orig_clips']}/{stats['available_orig_clips']} normal + "
                f"{stats['valid_aug_clips']} augmented = {len(tasks)} total clips (workers={args.workers}) ===",
                flush=True,
            )
            t0 = time.time()
            records = []
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                for i, rec in enumerate(ex.map(extract_clip_features, tasks, chunksize=4), 1):
                    records.append(rec)
                    if i % 200 == 0 or i == len(tasks):
                        dt = time.time() - t0
                        rate = i / max(dt, 1e-6)
                        eta = (len(tasks) - i) / max(rate, 1e-6)
                        print(f"  [{lang}] {i}/{len(tasks)} ({rate:.1f} clips/s, elapsed={dt/60:.1f}m, eta={eta/60:.1f}m)", flush=True)

            np.savez_compressed(
                cache_npz,
                X=np.stack([r["feat190"] for r in records], axis=0),
                y=np.array([r["ext_finger"] for r in records]),
                stems=np.array([r["stem"] for r in records]),
                conditions=np.array([r["condition"] for r in records]),
                aug_types=np.array([r["augmentation_type"] for r in records]),
                pred_base=np.array([r["pred_base"] for r in records]),
                pred_imp=np.array([r["pred_imp"] for r in records]),
                detected=np.array([r["detected"] for r in records], dtype=np.int8),
                frames_sampled=np.array([r["frames_sampled"] for r in records], dtype=np.int8),
                frames_detected=np.array([r["frames_detected"] for r in records], dtype=np.int8),
            )
            print(f"  [{lang}] Saved cache -> {cache_npz}", flush=True)
            z = np.load(cache_npz, allow_pickle=True)

        m_rows, a_rows, s_rows = evaluate_language_rf(lang, z)
        all_model_rows.extend(m_rows)
        all_aug_rows.extend(a_rows)
        all_summary_rows.extend(s_rows)

        # Save per-language CSVs immediately
        for name, rows in [
            (f"{lang}_rf_model_comparison.csv", m_rows),
            (f"{lang}_rf_aug_breakdown.csv", a_rows),
            (f"{lang}_rf_summary.csv", s_rows),
        ]:
            out_p = OUT_DIR / name
            with open(out_p, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

        rfo = next(r for r in m_rows if r["model"] == "Random Forest" and "Orig Only" in r["training_regime"])
        rfa = next(r for r in m_rows if r["model"] == "Random Forest" and "Orig + Aug" in r["training_regime"])
        print(
            f"  [{lang}] RF Orig-Only: Normal={rfo['orig_display']} | Aug={rfo['aug_display']} | Comb={rfo['combined_display']}\n"
            f"  [{lang}] RF Orig+Aug : Normal={rfa['orig_display']} | Aug={rfa['aug_display']} | Comb={rfa['combined_display']}",
            flush=True,
        )

    for name, rows in [
        ("ALL_LANGUAGES_rf_model_comparison.csv", all_model_rows),
        ("ALL_LANGUAGES_rf_aug_breakdown.csv", all_aug_rows),
        ("ALL_LANGUAGES_rf_summary.csv", all_summary_rows),
        ("ALL_LANGUAGES_dataset_stats.csv", dataset_stats),
    ]:
        with open(OUT_DIR / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    print(f"\nALL DONE in {(time.time()-t_glob)/60:.1f} min! Results in {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
