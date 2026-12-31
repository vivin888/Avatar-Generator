"""
Predict HamNoSys pointing direction (hamextfinger*) for a single .mp4 sign video
using the trained Random Forest model (pointing_rf.joblib).

Usage:
    python predict_pointing.py path/to/video.mp4
    python predict_pointing.py path/to/video.mp4 --json
    python predict_pointing.py path/to/video.mp4 --top-k 3
    python predict_pointing.py path/to/video.mp4 --hand-model path/to/hand_landmarker.task
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")

import cv2
import joblib
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_py
from mediapipe.tasks.python import vision

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_RF_MODEL = SCRIPT_DIR / "pointing_rf.joblib"
DEFAULT_HAND_MODEL_CANDIDATES = [
    SCRIPT_DIR / "hand_landmarker.task",
    SCRIPT_DIR / "weights" / "hand_landmarker.task",
    SCRIPT_DIR.parent / "weights" / "hand_landmarker.task",
    SCRIPT_DIR.parent / "models" / "hand_landmarker.task",
]


def find_hand_landmarker_model(explicit_path: str | None) -> Path:
    if explicit_path:
        p = Path(explicit_path)
        if not p.exists():
            raise FileNotFoundError(f"HandLandmarker model not found: {p}")
        return p
    for cand in DEFAULT_HAND_MODEL_CANDIDATES:
        if cand.exists():
            return cand
    raise FileNotFoundError(
        "hand_landmarker.task not found. Pass it with --hand-model <path> "
        "or place it next to predict_pointing.py."
    )


def frame_to_90d(lm_img, lm_world) -> tuple[np.ndarray, float]:
    """
    Build the ablation-winning 90-D per-frame hand feature vector:
      - 63-D: 21 normalized 3D world landmarks (wrist-centered, palm-scaled)
      - 15-D: 5 finger unit direction vectors (MCP -> TIP, thumb..pinky)
      - 12-D: 2D image-space foreshortening ratios & dz for palm, index, middle
    Total per frame = 90-D  ->  Apex (90-D) + Median (90-D) = 180-D.
    Also returns an elevation score used to pick the apex frame.
    """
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

    feat90 = np.concatenate([w_norm, f_vecs_flat, foreshort_arr], axis=0)
    elev_score = (1.0 - float(ipts[0, 1])) + 0.15 * float(np.mean(ext_ratios[1:]))
    return feat90, elev_score


def extract_video_features_180d(video_path: Path, hand_model_path: Path, n_frames: int = 3) -> tuple[np.ndarray, int, int]:
    """Sample frames in [22%, 78%] of the video and return (180-D vector, frames_sampled, frames_detected)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    sampled = []
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n > 0:
        lo = min(n - 1, int(n * 0.22))
        hi = max(lo, min(n - 1, int(n * 0.78)))
        idxs = sorted(set(int(x) for x in np.linspace(lo, hi, n_frames).round().astype(int)))
        idx_set = set(idxs)
        for fi in range(idxs[-1] + 1):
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
            for fi in np.linspace(lo, hi, n_frames).round().astype(int):
                sampled.append(frames[min(len(frames) - 1, int(fi))])
    cap.release()

    opts = vision.HandLandmarkerOptions(
        base_options=mp_py.BaseOptions(model_asset_path=str(hand_model_path)),
        num_hands=2,
        min_hand_detection_confidence=0.25,
        min_hand_presence_confidence=0.25,
    )
    hl = vision.HandLandmarker.create_from_options(opts)
    try:
        f90_list: list[np.ndarray] = []
        scores: list[float] = []
        for frame in sampled:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hl.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not res.hand_world_landmarks:
                continue
            best_i = min(range(len(res.hand_landmarks)), key=lambda i: res.hand_landmarks[i][0].y)
            f90, sc = frame_to_90d(res.hand_landmarks[best_i], res.hand_world_landmarks[best_i])
            f90_list.append(f90)
            scores.append(sc)
    finally:
        hl.close()

    if not f90_list:
        return np.zeros(180, dtype=np.float32), len(sampled), 0

    apex_i = int(np.argmax(scores))
    f_apex = f90_list[apex_i]
    f_med = np.median(np.stack(f90_list, axis=0), axis=0).astype(np.float32)
    return np.concatenate([f_apex, f_med], axis=0), len(sampled), len(f90_list)


def predict_pointing(
    video_path: str | Path,
    rf_model_path: str | Path = DEFAULT_RF_MODEL,
    hand_model_path: str | Path | None = None,
    n_frames: int = 3,
    top_k: int = 1,
) -> dict:
    vp = Path(video_path)
    if not vp.exists():
        raise FileNotFoundError(f"Video not found: {vp}")
    hm = find_hand_landmarker_model(str(hand_model_path) if hand_model_path else None)
    feat180, fs, fd = extract_video_features_180d(vp, hm, n_frames=n_frames)

    if fd == 0:
        return {
            "video": str(vp),
            "hand_detected": False,
            "frames_sampled": fs,
            "frames_detected": 0,
            "ext_finger": "none",
            "confidence": 0.0,
            "top_k": [],
        }

    bundle = joblib.load(rf_model_path)
    clf = bundle["model"] if isinstance(bundle, dict) else bundle
    probs = clf.predict_proba(feat180.reshape(1, -1))[0]
    classes = clf.classes_
    order = np.argsort(probs)[::-1]
    best_idx = int(order[0])
    top_list = [
        {"tag": str(classes[i]), "confidence": round(float(probs[i]), 4)}
        for i in order[: max(1, top_k)]
    ]
    return {
        "video": str(vp),
        "hand_detected": True,
        "frames_sampled": fs,
        "frames_detected": fd,
        "ext_finger": str(classes[best_idx]),
        "confidence": round(float(probs[best_idx]), 4),
        "top_k": top_list,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict HamNoSys pointing direction (hamextfinger*) for one .mp4 video.")
    parser.add_argument("video", help="Path to input .mp4 video")
    parser.add_argument("--model", default=str(DEFAULT_RF_MODEL), help="Path to pointing_rf.joblib")
    parser.add_argument("--hand-model", default=None, help="Path to MediaPipe hand_landmarker.task")
    parser.add_argument("--frames", type=int, default=3, help="Number of frames sampled in [22%, 78%] (default: 3)")
    parser.add_argument("--top-k", type=int, default=1, help="Show top-K candidate tags in JSON/verbose output")
    parser.add_argument("--json", action="store_true", help="Print full JSON result instead of just the tag")
    args = parser.parse_args()

    result = predict_pointing(
        args.video,
        rf_model_path=args.model,
        hand_model_path=args.hand_model,
        n_frames=args.frames,
        top_k=args.top_k,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(result["ext_finger"])


if __name__ == "__main__":
    main()
