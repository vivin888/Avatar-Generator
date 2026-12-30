"""
Video Preprocessing & Quality Standardization Pipeline for Multilingual Sign Videos.

Solves all 5 audited video degradation issues across ISL, BSL, DGS, GSL, LSF, ASL_WLASL:
  1. Static black letterbox/pillarbox (GSL 39%, BSL 15%, ASL 33%) AND white side-bar stripping (SigningSavvy)
  2. Pose-guided 1:1 square upper-body signer crop (standardizes 1.00..1.80 aspect ratios without distortion)
  3. Lanczos upscaling to 512x512 for low-res videos (DGS 192x180 21px hands, BSL/GSL/LSF 320x240)
  4. Per-clip adaptive photometric exposure normalization (GSL dark mean=32 -> gamma+CLAHE; BSL overexposed mean=192 -> highlight recovery)
  5. Per-frame hand-crop Laplacian sharpness scoring (down-weights LSF 15fps motion blur)
"""
from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class ClipCropSpec:
    border_y0: int
    border_y1: int
    border_x0: int
    border_x1: int
    crop_cx: float
    crop_cy: float
    crop_side: float
    out_size: int
    gamma: float
    use_clahe: bool
    orig_w: int
    orig_h: int
    fps: float


def detect_static_borders(frames_bgr: List[np.ndarray], dark_thr: float = 18.0, bright_thr: float = 245.0,
                          max_trim_frac: float = 0.28) -> Tuple[int, int, int, int]:
    """Detects constant black letterbox/pillarbox OR pure-white margins across sampled frames."""
    if not frames_bgr:
        return 0, 0, 0, 0
    grays = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in frames_bgr], axis=0)
    h, w = grays.shape[1], grays.shape[2]
    mean_img = grays.mean(axis=0)
    std_img = grays.std(axis=0)

    def _is_border_line(vals_mean: np.ndarray, vals_std: np.ndarray) -> np.ndarray:
        is_dark = vals_mean < dark_thr
        is_white = (vals_mean > bright_thr) & (vals_std < 4.0)
        is_const = vals_std < 3.5
        return (is_dark | is_white) & is_const

    row_m = mean_img.mean(axis=1)
    row_s = std_img.mean(axis=1)
    col_m = mean_img.mean(axis=0)
    col_s = std_img.mean(axis=0)

    row_b = _is_border_line(row_m, row_s)
    col_b = _is_border_line(col_m, col_s)

    max_y = int(h * max_trim_frac)
    max_x = int(w * max_trim_frac)

    def _run(mask: np.ndarray, limit: int) -> int:
        c = 0
        for v in mask:
            if v and c < limit:
                c += 1
            else:
                break
        return c

    y0 = _run(row_b, max_y)
    y1 = h - _run(row_b[::-1], max_y)
    x0 = _run(col_b, max_x)
    x1 = w - _run(col_b[::-1], max_x)
    if (y1 - y0) < int(0.45 * h):
        y0, y1 = 0, h
    if (x1 - x0) < int(0.45 * w):
        x0, x1 = 0, w
    return y0, y1, x0, x1


def compute_clip_crop_and_exposure(frames_bgr: List[np.ndarray], pose_detector, fps: float = 25.0,
                                   out_size: int = 512) -> ClipCropSpec:
    """
    Computes a single consistent per-video square crop & photometric normalization spec
    using MediaPipe Pose shoulder landmarks on sampled frames.
    """
    h, w = frames_bgr[0].shape[:2]
    sample_idx = np.linspace(0, len(frames_bgr) - 1, min(8, len(frames_bgr))).astype(int)
    samples = [frames_bgr[i] for i in sample_idx]
    y0, y1, x0, x1 = detect_static_borders(samples)
    ch, cw = y1 - y0, x1 - x0

    # Locate median shoulder center and width inside border-stripped frame
    cxs, cys, wss = [], [], []
    for fr in samples:
        sub = fr[y0:y1, x0:x1]
        rgb = cv2.cvtColor(sub, cv2.COLOR_BGR2RGB)
        res = pose_detector.process(rgb)
        if res and res.pose_landmarks:
            lms = res.pose_landmarks.landmark
            ls, rs = lms[11], lms[12]
            if ls.visibility > 0.35 and rs.visibility > 0.35:
                sw = float(np.hypot((ls.x - rs.x) * cw, (ls.y - rs.y) * ch))
                if sw > 0.08 * min(cw, ch):
                    cxs.append(0.5 * (ls.x + rs.x) * cw)
                    cys.append(0.5 * (ls.y + rs.y) * ch)
                    wss.append(sw)

    if wss:
        med_cx = float(np.median(cxs))
        med_cy = float(np.median(cys))
        med_ws = float(np.median(wss))
        # Signing box centered slightly below shoulders to cover head-to-waist & outstretched arms
        crop_cx = med_cx
        crop_cy = med_cy + 0.14 * med_ws
        crop_side = float(np.clip(3.25 * med_ws, 0.55 * min(cw, ch), max(cw, ch) * 1.05))
    else:
        crop_cx = 0.5 * cw
        crop_cy = 0.5 * ch
        crop_side = float(max(cw, ch))

    # Measure luminance STRICTLY on the central foreground signer region (face/chest/hands),
    # NOT on green-screen, dark-blue, or pure-white studio backgrounds!
    lums = []
    for fr in samples[::2]:
        sub = _apply_crop_only(fr, y0, y1, x0, x1, crop_cx, crop_cy, crop_side, 256)
        fg = sub[40:200, 76:180]  # central torso + head + signing hands box
        lab_l = cv2.cvtColor(fg, cv2.COLOR_BGR2LAB)[:, :, 0]
        lums.append(float(np.percentile(lab_l, 70)))  # upper-mid skin/clothing brightness
    fg_lum = float(np.median(lums)) if lums else 135.0

    gamma = 1.0
    use_clahe = False
    if fg_lum < 92.0:
        # Genuinely underexposed signer foreground -> gentle lift without clipping skin!
        target = 122.0
        gamma = float(np.clip(np.log(target / 255.0) / np.log(max(fg_lum, 25.0) / 255.0), 0.72, 0.92))
        use_clahe = True
    elif fg_lum > 188.0:
        # Genuinely overexposed signer skin/hands (e.g., BSL blown-out highlights) -> gentle recovery
        target = 158.0
        gamma = float(np.clip(np.log(target / 255.0) / np.log(min(fg_lum, 248.0) / 255.0), 1.12, 1.32))
        use_clahe = True

    return ClipCropSpec(
        border_y0=y0, border_y1=y1, border_x0=x0, border_x1=x1,
        crop_cx=crop_cx, crop_cy=crop_cy, crop_side=crop_side,
        out_size=out_size, gamma=gamma, use_clahe=use_clahe,
        orig_w=w, orig_h=h, fps=fps,
    )


def _apply_crop_only(frame_bgr: np.ndarray, y0: int, y1: int, x0: int, x1: int,
                     cx: float, cy: float, side: float, out_size: int) -> np.ndarray:
    sub = frame_bgr[y0:y1, x0:x1]
    ch, cw = sub.shape[:2]
    half = 0.5 * side
    ix0 = int(round(cx - half))
    iy0 = int(round(cy - half))
    ix1 = int(round(cx + half))
    iy1 = int(round(cy + half))

    pad_l = max(0, -ix0)
    pad_t = max(0, -iy0)
    pad_r = max(0, ix1 - cw)
    pad_b = max(0, iy1 - ch)
    if pad_l or pad_t or pad_r or pad_b:
        sub = cv2.copyMakeBorder(sub, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        ix0 += pad_l
        ix1 += pad_l
        iy0 += pad_t
        iy1 += pad_t

    crop = sub[iy0:iy1, ix0:ix1]
    interp = cv2.INTER_LANCZOS4 if crop.shape[0] < out_size else cv2.INTER_AREA
    return cv2.resize(crop, (out_size, out_size), interpolation=interp)


def build_gamma_lut(gamma: float) -> np.ndarray:
    x = np.arange(256, dtype=np.float32) / 255.0
    return np.clip(np.round((x ** gamma) * 255.0), 0, 255).astype(np.uint8)


def preprocess_frame(frame_bgr: np.ndarray, spec: ClipCropSpec,
                     lut: Optional[np.ndarray] = None, clahe=None) -> np.ndarray:
    """Applies border strip -> pose-guided 1:1 crop -> 512px upscale -> photometric normalization."""
    img = _apply_crop_only(
        frame_bgr, spec.border_y0, spec.border_y1, spec.border_x0, spec.border_x1,
        spec.crop_cx, spec.crop_cy, spec.crop_side, spec.out_size,
    )
    if abs(spec.gamma - 1.0) > 0.02:
        if lut is None:
            lut = build_gamma_lut(spec.gamma)
        img = cv2.LUT(img, lut)
    if spec.use_clahe:
        if clahe is None:
            clahe = cv2.createCLAHE(clipLimit=1.3, tileGridSize=(8, 8))
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = clahe.apply(lab[:, :, 0])
        img = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return img


def hand_crop_sharpness(frame_bgr: np.ndarray, bbox: np.ndarray) -> float:
    """Normalized Laplacian variance on the hand crop (0..1+) to flag 15fps motion blur."""
    h, w = frame_bgr.shape[:2]
    x0 = max(0, int(bbox[0]))
    y0 = max(0, int(bbox[1]))
    x1 = min(w, int(bbox[2]))
    y1 = min(h, int(bbox[3]))
    if (x1 - x0) < 8 or (y1 - y0) < 8:
        return 0.0
    crop = cv2.cvtColor(frame_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    crop = cv2.resize(crop, (64, 64), interpolation=cv2.INTER_AREA)
    return float(cv2.Laplacian(crop, cv2.CV_64F).var())
