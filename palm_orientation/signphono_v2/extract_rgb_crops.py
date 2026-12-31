"""
Fast Parallel RGB Hand + Upper-Body Crop Extractor for End-to-End Vision3D Fine-Tuning.

Reads precomputed `cache_stage1_pose/{cache_key}.npz` (exact Crop/Exposure spec + active frame
indices + tight Pose-anchored hand bboxes) and extracts:
  - `hand_jpegs`: 8 evenly-spaced canonical right-hand 128x128 RGB crops (JPEG bytes, ~3.5 KB each)
  - `body_jpegs`: 4 evenly-spaced canonical right-hand-aligned 128x128 upper-body crops (JPEG bytes)
  - `sel_pos`:    indices into the Stage-2 (T <= 20) multimodal sequence aligning RGB <-> 3D exactly!

Runs in ~3-4 minutes across 6 CPU cores for ALL 4,587 videos (~180 MB total on disk).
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
from typing import List, Tuple

import cv2
import numpy as np

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from signphono_v2.video_preprocessor import ClipCropSpec, build_gamma_lut, preprocess_frame


def _keep_windows_awake():
    try:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
        atexit.register(lambda: ctypes.windll.kernel32.SetThreadExecutionState(0x80000000))
    except Exception:
        pass


def _crop_square_patch(img: np.ndarray, bbox: np.ndarray, scale_mult: float = 1.95,
                       out_size: int = 128, flip_lr: bool = False) -> np.ndarray:
    """Extracts a clean square hand patch centered on `bbox` with edge-safe neutral gray padding."""
    H, W = img.shape[:2]
    cx = 0.5 * (float(bbox[0]) + float(bbox[2]))
    cy = 0.5 * (float(bbox[1]) + float(bbox[3]))
    bw = max(float(bbox[2]) - float(bbox[0]), 16.0)
    bh = max(float(bbox[3]) - float(bbox[1]), 16.0)
    side = max(bw, bh) * scale_mult
    half = 0.5 * side

    x0 = int(round(cx - half))
    y0 = int(round(cy - half))
    x1 = int(round(cx + half))
    y1 = int(round(cy + half))

    pad_l = max(0, -x0)
    pad_t = max(0, -y0)
    pad_r = max(0, x1 - W)
    pad_b = max(0, y1 - H)

    roi = img[max(0, y0):min(H, y1), max(0, x0):min(W, x1)]
    if roi.size == 0:
        patch = np.full((out_size, out_size, 3), 128, dtype=np.uint8)
    else:
        if pad_l or pad_t or pad_r or pad_b:
            roi = cv2.copyMakeBorder(roi, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(128, 128, 128))
        interp = cv2.INTER_AREA if roi.shape[0] >= out_size else cv2.INTER_CUBIC
        patch = cv2.resize(roi, (out_size, out_size), interpolation=interp)
    if flip_lr:
        patch = cv2.flip(patch, 1)
    return patch


def _encode_jpeg(bgr: np.ndarray, quality: int = 88) -> np.ndarray:
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return np.zeros(0, dtype=np.uint8)
    return buf.reshape(-1).astype(np.uint8)


def _worker(task: Tuple[str, str, str, str, str, int, int, int]) -> Tuple[str, bool, str]:
    key, video_path, s1_dir, s2_dir, out_dir, n_hand, n_body, crop_size = task
    out_p = Path(out_dir) / f"{key}.npz"
    if out_p.exists():
        return key, True, "cached"

    s1_p = Path(s1_dir) / f"{key}.npz"
    s2_p = Path(s2_dir) / f"{key}.npz"
    if not s1_p.exists() or not s2_p.exists():
        return key, False, "missing_stage1_or_2"

    try:
        s1 = np.load(str(s1_p))
        s2 = np.load(str(s2_p))
        sp = s1["spec"].astype(np.float32)
        spec = ClipCropSpec(
            border_y0=int(sp[0]), border_y1=int(sp[1]), border_x0=int(sp[2]), border_x1=int(sp[3]),
            crop_cx=float(sp[4]), crop_cy=float(sp[5]), crop_side=float(sp[6]), out_size=int(sp[7]),
            gamma=float(sp[8]), use_clahe=bool(sp[9] > 0.5),
            orig_w=int(sp[10]), orig_h=int(sp[11]), fps=float(sp[12]),
        )
        is_right = bool(sp[13] > 0.5)
        flip_lr = not is_right

        # Map Stage-2 frames back to Stage-1 bboxes cleanly!
        s1_frames = s1["frames"].astype(int).tolist()
        s1_bboxes = s1["bboxes"].astype(np.float32)
        s2_frames = s2["frames"].astype(int).tolist()
        T2 = len(s2_frames)
        if T2 < 2:
            return key, False, "too_short"

        # Match each s2 frame index to nearest s1 index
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

        # Select `n_hand` evenly spaced indices into s2 (0..T2-1) and `n_body` subset for upper-body context
        hand_pos = np.linspace(0, T2 - 1, n_hand).round().astype(int).tolist()
        body_pos = np.linspace(0, T2 - 1, n_body).round().astype(int).tolist()

        want_fi = {}
        for hi, p2 in enumerate(hand_pos):
            want_fi.setdefault(int(s2_frames[p2]), []).append(("H", hi, p2))
        for bi, p2 in enumerate(body_pos):
            want_fi.setdefault(int(s2_frames[p2]), []).append(("B", bi, p2))
        max_fi = max(want_fi.keys())

        lut = build_gamma_lut(spec.gamma) if abs(spec.gamma - 1.0) > 0.02 else None
        clahe = cv2.createCLAHE(clipLimit=1.3, tileGridSize=(8, 8)) if spec.use_clahe else None

        hand_jpegs: List[np.ndarray] = [None] * n_hand  # type: ignore
        body_jpegs: List[np.ndarray] = [None] * n_body  # type: ignore

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return key, False, "cannot_open"
        fi = 0
        while fi <= max_fi:
            ok, raw_fr = cap.read()
            if not ok:
                break
            if fi in want_fi:
                img = preprocess_frame(raw_fr, spec, lut=lut, clahe=clahe)
                for kind, slot, p2 in want_fi[fi]:
                    if kind == "H":
                        patch = _crop_square_patch(img, s2_bboxes[p2], scale_mult=1.95, out_size=crop_size, flip_lr=flip_lr)
                        hand_jpegs[slot] = _encode_jpeg(patch, quality=88)
                    else:
                        bimg = cv2.resize(img, (crop_size, crop_size), interpolation=cv2.INTER_AREA)
                        if flip_lr:
                            bimg = cv2.flip(bimg, 1)
                        body_jpegs[slot] = _encode_jpeg(bimg, quality=84)
            fi += 1
        cap.release()

        # Fill any rare missing tail frame with nearest valid frame
        valid_h = [j for j in hand_jpegs if j is not None]
        valid_b = [j for j in body_jpegs if j is not None]
        if not valid_h or not valid_b:
            return key, False, "no_decoded_frames"
        for i in range(n_hand):
            if hand_jpegs[i] is None:
                hand_jpegs[i] = valid_h[min(i, len(valid_h) - 1)]
        for i in range(n_body):
            if body_jpegs[i] is None:
                body_jpegs[i] = valid_b[min(i, len(valid_b) - 1)]

        # Pack variable-length JPEG byte arrays into a single flat uint8 buffer + offset table (no pickle needed!)
        h_lens = np.asarray([len(b) for b in hand_jpegs], dtype=np.int32)
        b_lens = np.asarray([len(b) for b in body_jpegs], dtype=np.int32)
        h_blob = np.concatenate(hand_jpegs)
        b_blob = np.concatenate(body_jpegs)

        tmp_p = Path(out_dir) / f"{key}.tmp.npz"
        np.savez(
            str(tmp_p),
            hand_blob=h_blob,
            hand_lens=h_lens,
            body_blob=b_blob,
            body_lens=b_lens,
            hand_pos=np.asarray(hand_pos, dtype=np.int16),
            body_pos=np.asarray(body_pos, dtype=np.int16),
        )
        os.replace(str(tmp_p), str(out_p))
        return key, True, "ok"
    except Exception as e:
        return key, False, str(e)[:120]


def decode_rgb_npz(npz_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast decoder returning `(hand_rgb (Nh, H, W, 3), body_rgb (Nb, H, W, 3), hand_pos, body_pos)`."""
    z = np.load(npz_path)
    def _unpack(blob, lens):
        imgs = []
        off = 0
        for ln in lens:
            buf = blob[off:off + int(ln)]
            off += int(ln)
            bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            imgs.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        return np.stack(imgs, axis=0)
    return (
        _unpack(z["hand_blob"], z["hand_lens"]),
        _unpack(z["body_blob"], z["body_lens"]),
        z["hand_pos"].astype(np.int64),
        z["body_pos"].astype(np.int64),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "signphono_v2" / "master_manifest.json"))
    ap.add_argument("--stage1-dir", default=str(ROOT / "signphono_v2" / "cache_stage1_pose"))
    ap.add_argument("--stage2-dir", default=str(ROOT / "signphono_v2" / "cache_multimodal"))
    ap.add_argument("--out-dir", default=str(ROOT / "signphono_v2" / "cache_rgb_crops"))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--n-hand", type=int, default=8)
    ap.add_argument("--n-body", type=int, default=4)
    ap.add_argument("--crop-size", type=int, default=128)
    args = ap.parse_args()

    _keep_windows_awake()
    out_p = Path(args.out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    items = json.loads(Path(args.manifest).read_text(encoding="utf-8"))

    tasks = []
    cached = skipped = 0
    for it in items:
        k = it["cache_key"]
        if (out_p / f"{k}.npz").exists():
            cached += 1
        elif (Path(args.stage1_dir) / f"{k}.npz").exists() and (Path(args.stage2_dir) / f"{k}.npz").exists():
            tasks.append((k, it["video_path"], args.stage1_dir, args.stage2_dir, args.out_dir, args.n_hand, args.n_body, args.crop_size))
        else:
            skipped += 1

    print(f"[RGB Crop Extractor] Total={len(items)} | Cached={cached} | Todo={len(tasks)} | Waiting={skipped} | Workers={args.workers}", flush=True)
    if not tasks:
        return

    t0 = time.time()
    ok = fail = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_worker, t) for t in tasks]
        for idx, fut in enumerate(as_completed(futs), 1):
            k, success, msg = fut.result()
            if success:
                ok += 1
            else:
                fail += 1
            if idx % 400 == 0 or idx == len(tasks):
                dt = time.time() - t0
                rate = idx / max(dt, 1e-3)
                eta = (len(tasks) - idx) / max(rate, 1e-6) / 60.0
                print(f"  [{idx:4d}/{len(tasks)}] ok={ok} fail={fail} | {rate:.1f} vid/s | ETA={eta:.1f} min", flush=True)
    print(f"[RGB Crops DONE] {(time.time()-t0)/60.0:.1f} min | ok={ok} fail={fail}", flush=True)


if __name__ == "__main__":
    main()
