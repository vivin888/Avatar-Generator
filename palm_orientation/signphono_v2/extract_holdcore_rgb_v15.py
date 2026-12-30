"""
Extract Crisp Hold-Core `160x160` Hand & Upper-Body RGB Crops (`cache_rgb_holdcore_v15`)
for ALL single-tag clips (`train`, `val`, `test_single_356` — 100% deterministic, ZERO labels read!)
AND exact `[seg_start, seg_end)` slices for ALL `563` Physics-Verified Multi-Tag Holds!

Why this helps massively:
  - Previous `cache_rgb_crops` sampled 8 uniform frames (`0 .. T-1`), which included lap-resting
    ramp-up/down frames on 35-58% of clips (`BSL` 58%, `LSF` 41%, `GSL` 36%)!
  - Here we deterministically select the 8 sharpest, stillest active hold-core frames using
    `select_stillest_and_apex` (pure kinematics/sharpness -> ZERO label usage!) and crop at
    crisp `160x160` (56% more pixels than `128x128`!).
  - Also slices real human `160x160` RGB + 4 body frames directly from verified multi-tag holds
    (`+16 r`, `+44 dr`, `+73 ul`, `+99 dl`, `+64 u`) so Vision3D `palm_clip_head` trains on them!
"""
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from signphono_v2.extract_rgb_crops import _crop_square_patch, _encode_jpeg
from signphono_v2.train_segment_multimodal import select_stillest_and_apex
from signphono_v2.video_preprocessor import ClipCropSpec, build_gamma_lut, preprocess_frame

OUT_DIR = ROOT / "signphono_v2" / "cache_rgb_holdcore_v15"


def _choose_holdcore_positions(d: dict, n_hand: int = 8, n_body: int = 4,
                               seg_range: Tuple[int, int] = None) -> Tuple[List[int], List[int]]:
    T = len(d["palm_n6"])
    if seg_range is not None:
        s, e = max(0, seg_range[0]), min(T, seg_range[1])
        if e - s < 2:
            s, e = 0, T
        core = list(range(s, e))
    else:
        st, ap = select_stillest_and_apex(d)
        # Union of stillest + highest-elevation apex frames (eliminates lap ramp-up/down cleanly!)
        core = sorted(set(st) | set(ap))
        if len(core) < 3:
            core = list(range(T))
    h_idx = np.linspace(0, len(core) - 1, n_hand).round().astype(int)
    b_idx = np.linspace(0, len(core) - 1, n_body).round().astype(int)
    return [core[int(i)] for i in h_idx], [core[int(i)] for i in b_idx]


def _worker(task):
    out_key, video_path, s1_path, mm_path, old_rgb_path, seg_range, crop_size = task
    out_p = OUT_DIR / f"{out_key}.npz"
    if out_p.exists():
        return out_key, True, "cached"

    try:
        z2 = np.load(mm_path)
        d2 = {fk: z2[fk].astype(np.float32) for fk in ("palm_n6", "aux")}
        T2 = len(d2["palm_n6"])
        if T2 < 2:
            return out_key, False, "short"
        hand_pos, body_pos = _choose_holdcore_positions(d2, 8, 4, seg_range)

        # Case 1: Original MP4 + Stage-1 exists -> fresh crisp 160x160 extraction!
        if video_path and Path(video_path).exists() and s1_path and Path(s1_path).exists():
            s1 = np.load(s1_path)
            sp = s1["spec"].astype(np.float32)
            spec = ClipCropSpec(
                border_y0=int(sp[0]), border_y1=int(sp[1]), border_x0=int(sp[2]), border_x1=int(sp[3]),
                crop_cx=float(sp[4]), crop_cy=float(sp[5]), crop_side=float(sp[6]), out_size=int(sp[7]),
                gamma=float(sp[8]), use_clahe=bool(sp[9] > 0.5),
                orig_w=int(sp[10]), orig_h=int(sp[11]), fps=float(sp[12]),
            )
            is_right = bool(sp[13] > 0.5)
            flip_lr = not is_right

            s1_frames = s1["frames"].astype(int).tolist()
            s1_bboxes = s1["bboxes"].astype(np.float32)
            s2_frames = z2["frames"].astype(int).tolist()
            f_to_s1 = {}
            for idx1, fr_i in enumerate(s1_frames):
                f_to_s1.setdefault(fr_i, idx1)
            s2_bboxes = []
            for fr_i in s2_frames:
                if fr_i in f_to_s1:
                    s2_bboxes.append(s1_bboxes[f_to_s1[fr_i]])
                else:
                    nearest = min(range(len(s1_frames)), key=lambda j: abs(s1_frames[j] - fr_i))
                    s2_bboxes.append(s1_bboxes[nearest])
            s2_bboxes = np.asarray(s2_bboxes, dtype=np.float32)

            want_fi = {}
            for hi, p2 in enumerate(hand_pos):
                want_fi.setdefault(int(s2_frames[p2]), []).append(("H", hi, p2))
            for bi, p2 in enumerate(body_pos):
                want_fi.setdefault(int(s2_frames[p2]), []).append(("B", bi, p2))
            max_fi = max(want_fi.keys())

            lut = build_gamma_lut(spec.gamma) if abs(spec.gamma - 1.0) > 0.02 else None
            clahe = cv2.createCLAHE(clipLimit=1.3, tileGridSize=(8, 8)) if spec.use_clahe else None
            hand_jpegs = [None] * 8
            body_jpegs = [None] * 4

            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return out_key, False, "open_fail"
            fi = 0
            while fi <= max_fi:
                ok_r, fr = cap.read()
                if not ok_r:
                    break
                if fi in want_fi:
                    img = preprocess_frame(fr, spec, lut=lut, clahe=clahe)
                    for kind, slot, p2 in want_fi[fi]:
                        if kind == "H":
                            patch = _crop_square_patch(img, s2_bboxes[p2], 1.92, crop_size, flip_lr=flip_lr)
                            hand_jpegs[slot] = _encode_jpeg(patch, quality=90)
                        else:
                            bimg = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
                            if flip_lr:
                                bimg = cv2.flip(bimg, 1)
                            body_jpegs[slot] = _encode_jpeg(bimg, quality=85)
                fi += 1
            cap.release()

            valid_h = [j for j in hand_jpegs if j is not None and len(j) > 0]
            valid_b = [j for j in body_jpegs if j is not None and len(j) > 0]
            if not valid_h:
                return out_key, False, "no_h"
            for i in range(8):
                if hand_jpegs[i] is None or len(hand_jpegs[i]) == 0:
                    hand_jpegs[i] = valid_h[min(i, len(valid_h) - 1)]
            if not valid_b:
                valid_b = [_encode_jpeg(np.full((128, 128, 3), 128, np.uint8), 80)]
            for i in range(4):
                if body_jpegs[i] is None or len(body_jpegs[i]) == 0:
                    body_jpegs[i] = valid_b[min(i, len(valid_b) - 1)]

            np.savez(
                str(out_p),
                hand_blob=np.concatenate(hand_jpegs),
                hand_lens=np.asarray([len(b) for b in hand_jpegs], dtype=np.int32),
                hand_pos=np.asarray(hand_pos, dtype=np.int16),
                body_blob=np.concatenate(body_jpegs),
                body_lens=np.asarray([len(b) for b in body_jpegs], dtype=np.int32),
            )
            return out_key, True, "fresh_mp4"

        # Case 2: Resample from existing 16-frame cached RGB (e.g., MeineDGS!)
        if old_rgb_path and Path(old_rgb_path).exists():
            rz = np.load(old_rgb_path)
            h_blob, h_lens = rz["hand_blob"], rz["hand_lens"]
            h_pos_old = rz["hand_pos"].astype(int)
            # Decode all cached frames once
            imgs, off = [], 0
            for ln in h_lens:
                imgs.append(cv2.imdecode(h_blob[off:off + int(ln)], cv2.IMREAD_COLOR))
                off += int(ln)
            hand_jpegs = []
            for p2 in hand_pos:
                nearest = int(np.argmin(np.abs(h_pos_old - p2)))
                im = imgs[nearest]
                if im.shape[0] != crop_size:
                    im = cv2.resize(im, (crop_size, crop_size), interpolation=cv2.INTER_CUBIC)
                hand_jpegs.append(_encode_jpeg(im, quality=90))

            if "body_blob" in rz.files and len(rz["body_lens"]) > 0:
                b_blob, b_lens = rz["body_blob"], rz["body_lens"]
            else:
                bj = [_encode_jpeg(np.full((128, 128, 3), 128, np.uint8), 80)] * 4
                b_blob = np.concatenate(bj)
                b_lens = np.asarray([len(b) for b in bj], dtype=np.int32)

            np.savez(
                str(out_p),
                hand_blob=np.concatenate(hand_jpegs),
                hand_lens=np.asarray([len(b) for b in hand_jpegs], dtype=np.int32),
                hand_pos=np.asarray(hand_pos, dtype=np.int16),
                body_blob=b_blob,
                body_lens=b_lens,
            )
            return out_key, True, "resampled_rgb"
        return out_key, False, "no_src"
    except Exception as e:
        return out_key, False, str(e)[:80]


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    master = json.loads((ROOT / "signphono_v2" / "master_manifest.json").read_text(encoding="utf-8"))
    clean = json.loads((ROOT / "signphono_v2" / "clean_corpus_v15.json").read_text(encoding="utf-8"))

    s1_dir = ROOT / "signphono_v2" / "cache_stage1_pose"
    mm_dirs = [
        ROOT / "signphono_v2" / "cache_single_v12",
        ROOT / "signphono_v2" / "cache_continuous_v10",
        ROOT / "signphono_v2" / "cache_multimodal",
        ROOT / "signphono_v2" / "cache_meinedgs_v14",
    ]
    rgb_dirs = [
        ROOT / "signphono_v2" / "cache_rgb_single_v12",
        ROOT / "signphono_v2" / "cache_rgb_v10",
        ROOT / "signphono_v2" / "cache_rgb_crops",
        ROOT / "signphono_v2" / "cache_rgb_meinedgs_v14",
    ]
    vid_by_key = {x["cache_key"]: x.get("video_path", "") for x in master}

    def find_in(dirs, k):
        for dr in dirs:
            p = dr / f"{k}.npz"
            if p.exists():
                return str(p)
        return ""

    tasks = []
    seen = set()

    # 1. All clean training singles (Master + MeineDGS)
    for r in clean["train_singles"]:
        k = r["cache_key"]
        if k in seen:
            continue
        seen.add(k)
        s1p = str(s1_dir / f"{k}.npz") if (s1_dir / f"{k}.npz").exists() else ""
        tasks.append((k, vid_by_key.get(k, ""), s1p, r["mm_path"], r["rgb_path"], None, 160))

    # 2. All physics-verified multi-tag holds (`hold_id` with exact [seg_start, seg_end)!)
    for r in clean["train_verified_holds"]:
        hk = r["hold_id"]
        if hk in seen:
            continue
        seen.add(hk)
        k = r["cache_key"]
        s1p = str(s1_dir / f"{k}.npz") if (s1_dir / f"{k}.npz").exists() else ""
        tasks.append((hk, vid_by_key.get(k, ""), s1p, r["mm_path"], r["rgb_path"], (r["seg_start"], r["seg_end"]), 160))

    # 3. ALL Val + Test_Single_356 clips (100% deterministic, ZERO labels read!)
    for it in master:
        if it["split"] not in ("val", "test_single_356") or it.get("is_mirrored_nondom"):
            continue
        k = it["cache_key"]
        if k in seen:
            continue
        seen.add(k)
        mp = find_in(mm_dirs, k)
        rp = find_in(rgb_dirs, k)
        if not mp:
            continue
        s1p = str(s1_dir / f"{k}.npz") if (s1_dir / f"{k}.npz").exists() else ""
        tasks.append((k, it.get("video_path", ""), s1p, mp, rp, None, 160))

    todo = [t for t in tasks if not (OUT_DIR / f"{t[0]}.npz").exists()]
    print(f"[HoldCore RGB v15] Total={len(tasks)} | Todo={len(todo)} (6 CPU workers)...", flush=True)
    ok = fail = fresh = resamp = 0
    if todo:
        with ProcessPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(_worker, t) for t in todo]
            for i, fut in enumerate(as_completed(futs), 1):
                _, is_ok, msg = fut.result()
                if is_ok:
                    ok += 1
                    if msg == "fresh_mp4":
                        fresh += 1
                    elif msg == "resampled_rgb":
                        resamp += 1
                else:
                    fail += 1
                if i % 500 == 0 or i == len(todo):
                    print(f"  [{i}/{len(todo)}] ok={ok} (fresh_mp4={fresh}, resamp={resamp}) fail={fail} ({time.time()-t0:.1f}s)", flush=True)

    print(f"[HoldCore RGB v15 COMPLETE in {time.time()-t0:.1f}s | cached={len(list(OUT_DIR.glob('*.npz')))}]", flush=True)


if __name__ == "__main__":
    main()
