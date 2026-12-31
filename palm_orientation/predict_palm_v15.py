"""
SignPhono v15 — End-to-End Palm Orientation Execution Entrypoint.

Usage (CLI):
    python palm_orientation/predict_palm_v15.py path/to/sign_video.mp4 [--lang DGS]

Usage (Python API — for integrating with Handshape / Location / Movement modules):
    from palm_orientation.predict_palm_v15 import PalmOrientationV15Pipeline
    pipe = PalmOrientationV15Pipeline()
    result = pipe.predict_video("path/to/sign_video.mp4")
    print(result["palm_tag"], result["confidence"])
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from signphono_v2.extract_multimodal import HaMeRMultimodalEngine
from signphono_v2.extract_rgb_crops import _crop_square_patch
from signphono_v2.v15_runtime import SignPhonoV15Predictor, select_stillest_and_apex
from signphono_v2.video_preprocessor import ClipCropSpec, build_gamma_lut, preprocess_frame


def _extract_holdcore_crops(video_path: str, d: Dict[str, np.ndarray]) -> tuple:
    st, ap = select_stillest_and_apex(d)
    core = sorted(set(st) | set(ap))
    pos8 = np.array([core[int(i)] for i in np.linspace(0, len(core) - 1, 8).round().astype(int)], dtype=np.int64)
    pos4 = np.array([core[int(i)] for i in np.linspace(0, len(core) - 1, 4).round().astype(int)], dtype=np.int64)
    frames_arr = d["frames"].astype(np.int64)
    need_f = set(int(frames_arr[p]) for p in pos8) | set(int(frames_arr[p]) for p in pos4)

    m = d["meta"]
    spec = ClipCropSpec(
        orig_w=int(m[0]), orig_h=int(m[1]),
        strip_x1=int(m[2]), strip_y1=int(m[3]), strip_x2=int(m[4]), strip_y2=int(m[5]),
        crop_x1=int(m[6]), crop_y1=int(m[7]), crop_x2=int(m[8]), crop_y2=int(m[9]),
        gamma=float(m[10]), clahe=bool(m[11] > 0.5),
    )
    lut = build_gamma_lut(spec.gamma)
    clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8)) if spec.clahe else None

    cap = cv2.VideoCapture(video_path)
    decoded = {}
    fi = 0
    max_f = max(need_f)
    while fi <= max_f:
        ok, frame = cap.read()
        if not ok:
            break
        if fi in need_f:
            decoded[fi] = preprocess_frame(frame, spec, lut, clahe)
        fi += 1
    cap.release()

    hand_imgs = []
    for p in pos8:
        fidx = int(frames_arr[p])
        bgr = decoded.get(fidx, next(iter(decoded.values())))
        h, w = bgr.shape[:2]
        cx = float(d["aux"][p, 3]) * w
        cy = float(d["aux"][p, 4]) * h
        side = max(72.0, float(d["aux"][p, 5]) * max(w, h) * 1.45)
        patch = _crop_square_patch(bgr, cx, cy, side, 160)
        hand_imgs.append(cv2.cvtColor(patch, cv2.COLOR_BGR2RGB))

    body_imgs = []
    for p in pos4:
        fidx = int(frames_arr[p])
        bgr = decoded.get(fidx, next(iter(decoded.values())))
        rgb = cv2.cvtColor(cv2.resize(bgr, (128, 128), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        body_imgs.append(rgb)

    return np.stack(hand_imgs, axis=0), np.stack(body_imgs, axis=0), pos8


class PalmOrientationV15Pipeline:
    """Full raw-video -> HaMeR 3D + RGB -> SignPhono v15 Palm Orientation pipeline."""

    def __init__(self, ckpt_dir: Optional[Path] = None, device: Optional[str] = None, use_fp16: bool = True):
        self.predictor = SignPhonoV15Predictor(ckpt_dir=ckpt_dir, device=device)
        self.use_fp16 = use_fp16
        self._hamer_engine = None

    def predict_video(self, video_path: str, lang: Optional[str] = None, max_frames: int = 36) -> Dict:
        if self._hamer_engine is None:
            self._hamer_engine = HaMeRMultimodalEngine(
                device=str(self.predictor.device), batch_size=8, use_fp16=self.use_fp16,
            )
        d = self._hamer_engine.extract_video(video_path, max_active_frames=max_frames)
        if d is None or len(d.get("palm_n6", [])) < 3:
            raise RuntimeError(f"Could not extract dominant-hand 3D features from video: {video_path}")
        hand_imgs8, body_imgs4, pos8 = _extract_holdcore_crops(video_path, d)
        return self.predictor.predict_from_features(d, hand_imgs8, body_imgs4, pos8, lang=lang)


def main():
    ap = argparse.ArgumentParser(description="SignPhono v15 Palm Orientation Predictor")
    ap.add_argument("video", help="Path to input sign video (.mp4)")
    ap.add_argument("--lang", default=None, help="Optional language hint (DGS, GSL, LSF, BSL)")
    args = ap.parse_args()

    pipe = PalmOrientationV15Pipeline()
    res = pipe.predict_video(args.video, lang=args.lang)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
