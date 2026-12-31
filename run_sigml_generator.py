#!/usr/bin/env python3
"""
SiGML-Generator — Unified Single-MP4 End-to-End Pipeline.

Integrates all 6 HamNoSys phonetic modules from their respective branches WITHOUT
modifying any module's internal heavy computation:
  1. Two-Handed / Symmetry     (dual_hands/)
  2. Handshape                 (handshape/)
  3. Extended Finger Direction (pointing_direction/)
  4. Palm Orientation          (palm_orientation/)
  5. Anatomical Location       (location/)
  6. Movement (V8 + 1 & 2)     (movement/)

Usage:
    python run_sigml_generator.py path/to/sign_video.mp4 [--lang DGS] [--out-sigml out.sigml]
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "3")
warnings.filterwarnings("ignore")

import cv2
import joblib
import mediapipe as mp
import numpy as np
import torch
from mediapipe.tasks import python as mp_py
from mediapipe.tasks.python import vision as mp_vision

ROOT = Path(__file__).resolve().parent


def _load_module_isolated(mod_name: str, file_path: Path, extra_sys_paths: List[Path]):
    """Loads a Python file under a unique module name without colliding across branches."""
    added = []
    for p in extra_sys_paths:
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)
            added.append(sp)
    try:
        spec = importlib.util.spec_from_file_location(mod_name, str(file_path))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return mod
    finally:
        for sp in added:
            if sp in sys.path:
                sys.path.remove(sp)


# ---------------------------------------------------------------------------
# 1. TWO-HANDED MODULE (dual_hands/)
# ---------------------------------------------------------------------------
def run_dual_hands(video_path: str) -> Dict[str, Any]:
    dh_heur = ROOT / "dual_hands" / "heuristics"
    shared_mod = _load_module_isolated("dh_shared_landmarks", dh_heur / "shared_landmarks.py", [dh_heur])
    clf_mod = _load_module_isolated("dh_dual_hand_classifier", dh_heur / "dual_hand_classifier.py", [dh_heur])
    frames = shared_mod.get_video_landmarks(video_path, mirror_correction=True)
    res = clf_mod.classify_two_handed_structure(frames)
    if isinstance(res, dict):
        return res
    return {"final": str(res)}


# ---------------------------------------------------------------------------
# 2. HANDSHAPE MODULE (handshape/ — V7 128-D SkeletalHandResNet on HaMeR 3D)
# ---------------------------------------------------------------------------
def _rot6d_to_rotmat(hp90: np.ndarray) -> np.ndarray:
    """Reconstructs exact (T, 15, 3, 3) MANO hand_pose rotation matrices from 6D representation."""
    T = len(hp90)
    r6 = hp90.astype(np.float32).reshape(T, 15, 2, 3)
    c0 = r6[:, :, 0, :]
    c0 = c0 / (np.linalg.norm(c0, axis=-1, keepdims=True) + 1e-8)
    c1 = r6[:, :, 1, :]
    c1 = c1 - np.sum(c0 * c1, axis=-1, keepdims=True) * c0
    c1 = c1 / (np.linalg.norm(c1, axis=-1, keepdims=True) + 1e-8)
    c2 = np.cross(c0, c1)
    return np.stack([c0, c1, c2], axis=-1).astype(np.float32)


def run_handshape(video_path: str, hamer_feats: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, Any]:
    hs_dir = ROOT / "handshape"
    hs_mod = _load_module_isolated("hs_predict_v7", hs_dir / "predict_handshape_v7.py", [hs_dir])
    predictor = hs_mod.HandshapeV7Predictor(weights_dir=hs_dir / "weights")
    if hamer_feats is not None and "kps_3d" in hamer_feats and "hand_pose90" in hamer_feats:
        kps_3d = hamer_feats["kps_3d"].astype(np.float32)
        hand_pose = _rot6d_to_rotmat(hamer_feats["hand_pose90"])
        wrist_2d = hamer_feats["aux"][:, 3:5].astype(np.float32) if "aux" in hamer_feats else None
        return predictor.predict_from_hamer(kps_3d, hand_pose, wrist_2d)
    return predictor.predict_video(video_path)


# ---------------------------------------------------------------------------
# 3. EXTENDED FINGER / POINTING DIRECTION MODULE (pointing_direction/)
# ---------------------------------------------------------------------------
def run_pointing_direction(video_path: str) -> Dict[str, Any]:
    pd_dir = ROOT / "pointing_direction"
    pd_mod = _load_module_isolated("pd_predict_pointing", pd_dir / "predict_pointing.py", [pd_dir])
    return pd_mod.predict_pointing(
        video_path,
        rf_model_path=pd_dir / "pointing_rf.joblib",
        hand_model_path=pd_dir / "hand_landmarker.task",
        top_k=3,
    )


# ---------------------------------------------------------------------------
# 4. PALM ORIENTATION MODULE (palm_orientation/) + SHARED HaMeR 3D EXTRACTOR
# ---------------------------------------------------------------------------
def extract_shared_hamer_features(video_path: str, hamer_dir: Optional[Path] = None) -> Optional[Dict[str, np.ndarray]]:
    """Runs HaMeR 3D MANO extraction once so both Handshape V7 and Palm Orientation v15 share it."""
    po_dir = ROOT / "palm_orientation"
    po_str = str(po_dir)
    if po_str not in sys.path:
        sys.path.insert(0, po_str)
    import signphono_v2.extract_multimodal as em  # type: ignore

    resolved_hamer = hamer_dir or (Path(os.environ["HAMER_DIR"]) if os.environ.get("HAMER_DIR") else None)
    if resolved_hamer is not None and (resolved_hamer / "_DATA" / "hamer_ckpts" / "checkpoints" / "hamer.ckpt").exists():
        em.HAMER_DIR = resolved_hamer
        if str(resolved_hamer) not in sys.path:
            sys.path.insert(0, str(resolved_hamer))

    device = "cuda" if torch.cuda.is_available() else "cpu"
    engine = em.HaMeRMultimodalEngine(device=device, batch_size=8, use_fp16=(device == "cuda"))
    d = engine.extract_video(video_path, max_active_frames=36)
    if d is None or len(d.get("palm_n6", [])) < 3:
        return None
    return d


def run_palm_orientation(
    video_path: str,
    lang: Optional[str] = None,
    ckpt_dir: Optional[Path] = None,
    hamer_dir: Optional[Path] = None,
    hamer_feats: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, Any]:
    po_dir = ROOT / "palm_orientation"
    po_str = str(po_dir)
    if po_str not in sys.path:
        sys.path.insert(0, po_str)

    from signphono_v2.v15_runtime import SignPhonoV15Predictor  # type: ignore

    predictor = SignPhonoV15Predictor(ckpt_dir=ckpt_dir)
    if predictor.b15 and "pair_rerankers" in predictor.b15:
        predictor.b15["pair_rerankers"] = {
            k: ({"svc": v[0], "lgb": v[1]} if isinstance(v, tuple) else v)
            for k, v in predictor.b15["pair_rerankers"].items()
        }
    d = hamer_feats if hamer_feats is not None else extract_shared_hamer_features(video_path, hamer_dir=hamer_dir)
    if d is None or len(d.get("palm_n6", [])) < 3:
        raise RuntimeError(f"Could not extract dominant-hand 3D features from video: {video_path}")
    return predictor.predict_from_features(d, d["hand_rgb"], d["body_rgb"], d["hand_pos"], lang=lang)


# ---------------------------------------------------------------------------
# 5. LOCATION MODULE (location/ — V8 Tier 3 4-Model Ensemble)
# ---------------------------------------------------------------------------
def run_location(video_path: str) -> Dict[str, Any]:
    loc_root = ROOT / "location"
    loc_pipe_mod = _load_module_isolated(
        "loc_v8_pipeline",
        loc_root / "pipeline_engine" / "local_hamer_pipeline.py",
        [loc_root / "pipeline_engine", loc_root / "heuristics"],
    )
    w_dir = loc_root / "weights"
    meta_path = w_dir / "v8_location_meta.json"
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    loc_classes: List[str] = meta["location_classes"]
    in_features = int(meta.get("in_features", 34))
    sc_center = np.array(meta["scaler_center"], dtype=np.float32)
    sc_scale = np.maximum(np.array(meta["scaler_scale"], dtype=np.float32), 1e-6)
    device = loc_pipe_mod.DEVICE

    # Load all 4 Tier-3 ensemble members untouched
    mlp = None
    if (w_dir / "v8_location_mlp.pth").exists():
        mlp = loc_pipe_mod.RegLocationMLP(
            in_features=in_features,
            num_classes=len(loc_classes),
            hidden_dim=int(meta.get("hidden_dim", 48)),
        ).to(device)
        mlp.load_state_dict(torch.load(str(w_dir / "v8_location_mlp.pth"), map_location=device))
        mlp.eval()

    seq_net = None
    seq_file = meta.get("ensemble_seq_file", "v8_location_seq.pth")
    if seq_file and (w_dir / seq_file).exists():
        seq_in = int(meta.get("seq_in_features", len(meta.get("seq_scaler_center", [])) or 45))
        seq_net = loc_pipe_mod.TemporalLocationNet(
            in_features=seq_in,
            num_classes=len(loc_classes),
            hidden_dim=int(meta.get("seq_hidden_dim", 96)),
        ).to(device)
        seq_net.load_state_dict(torch.load(str(w_dir / seq_file), map_location=device))
        seq_net.eval()

    rf = joblib.load(str(w_dir / "v8_location_rf.joblib")) if (w_dir / "v8_location_rf.joblib").exists() else None
    xgb = joblib.load(str(w_dir / "v8_location_xgb.joblib")) if (w_dir / "v8_location_xgb.joblib").exists() else None

    # Extract body + hand features with MediaPipe Pose + HandLandmarker
    hand_task = ROOT / "handshape" / "weights" / "hand_landmarker.task"
    hl_opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_py.BaseOptions(model_asset_buffer=hand_task.read_bytes()),
        num_hands=2,
        min_hand_detection_confidence=0.25,
        min_hand_presence_confidence=0.25,
    )
    hl = mp_vision.HandLandmarker.create_from_options(hl_opts)
    mp_pose = mp.solutions.pose.Pose(static_image_mode=False, model_complexity=1, min_detection_confidence=0.3)

    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    step = max(1, total // 48) if total > 48 else 1
    frame_hands_seq = []
    pose_cache = []
    rgb_frames = []
    fi = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if fi % step == 0:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            hres = hl.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            pres = mp_pose.process(rgb)
            hands_data = []
            if hres.hand_landmarks:
                for hi, lms in enumerate(hres.hand_landmarks):
                    is_right = True
                    if hres.handedness and hi < len(hres.handedness):
                        is_right = (hres.handedness[hi][0].category_name.lower() == "right")
                    xs = [p.x for p in lms]
                    ys = [p.y for p in lms]
                    hands_data.append({
                        "lms": lms,
                        "is_right": is_right,
                        "wrist_2d": (float(lms[0].x), float(lms[0].y)),
                        "area": float((max(xs) - min(xs)) * (max(ys) - min(ys))),
                    })
            frame_hands_seq.append(hands_data)
            pose_cache.append(pres)
            rgb_frames.append(rgb)
        fi += 1
    cap.release()
    hl.close()
    mp_pose.close()

    dom_is_right = loc_pipe_mod.select_video_dominant_side(frame_hands_seq)
    body_feats_list = []
    wrist_2d_seq = []
    for rgb, hands_data, pres in zip(rgb_frames, frame_hands_seq, pose_cache):
        dom, nondom = loc_pipe_mod.pick_dom_and_nondom_hand(hands_data, dom_is_right)
        if dom is None:
            continue
        plm = pres.pose_landmarks.landmark if (pres and pres.pose_landmarks) else None
        wlm = pres.pose_world_landmarks.landmark if (pres and pres.pose_world_landmarks) else None
        bf = loc_pipe_mod.compute_body_frame_features_from_landmarks(
            plm, wlm, dom["lms"], nondom["lms"] if nondom else None, is_dom_right=dom_is_right
        )
        if bf is not None:
            body_feats_list.append(bf)
            wrist_2d_seq.append(dom["wrist_2d"])

    if not body_feats_list:
        return {"location": "hamneutralspace", "confidence": 0.0, "top3": ["hamneutralspace"]}

    apex_idx, _, _ = loc_pipe_mod.compute_kinetic_apex(wrist_2d_seq)
    vec = loc_pipe_mod.build_location_feature_vector(body_feats_list, apex_idx, target_dim=in_features)
    if vec is None:
        return {"location": "hamneutralspace", "confidence": 0.0, "top3": ["hamneutralspace"]}

    scaled = np.clip((vec - sc_center) / sc_scale, -5.0, 5.0).astype(np.float32)
    bw = meta.get("blend_weights") or {"mlp": 0.25, "seq": 0.25, "rf": 0.25, "xgb": 0.25}
    probs = np.zeros(len(loc_classes), dtype=np.float64)
    w_sum = 0.0

    if mlp is not None and bw.get("mlp", 0.0) > 0:
        with torch.no_grad():
            p = torch.softmax(mlp(torch.from_numpy(scaled[None, :]).to(device)), dim=1).cpu().numpy()[0]
        probs += float(bw["mlp"]) * p
        w_sum += float(bw["mlp"])

    if seq_net is not None and bw.get("seq", 0.0) > 0:
        seq_t = loc_pipe_mod.build_location_sequence_tensor(body_feats_list, apex_idx)
        if seq_t is not None:
            seq_c = np.array(meta.get("seq_scaler_center", 0.0), dtype=np.float32)
            seq_s = np.maximum(np.array(meta.get("seq_scaler_scale", 1.0), dtype=np.float32), 1e-6)
            seq_n = np.clip((seq_t - seq_c) / seq_s, -5.0, 5.0).astype(np.float32)
            with torch.no_grad():
                p = torch.softmax(seq_net(torch.from_numpy(seq_n[None, ...]).to(device)), dim=1).cpu().numpy()[0]
            probs += float(bw["seq"]) * p
            w_sum += float(bw["seq"])

    if rf is not None and bw.get("rf", 0.0) > 0:
        probs += float(bw["rf"]) * rf.predict_proba(scaled[None, :])[0]
        w_sum += float(bw["rf"])

    if xgb is not None and bw.get("xgb", 0.0) > 0:
        probs += float(bw["xgb"]) * xgb.predict_proba(scaled[None, :])[0]
        w_sum += float(bw["xgb"])

    if w_sum > 0:
        probs /= w_sum
    order = np.argsort(-probs)
    return {
        "location": loc_classes[int(order[0])],
        "confidence": round(float(probs[int(order[0])]), 4),
        "top3": [loc_classes[int(i)] for i in order[:3]],
    }


# ---------------------------------------------------------------------------
# 6. MOVEMENT MODULE (movement/ — V8 AttentionBiGRU + Movement 1 & 2)
# ---------------------------------------------------------------------------
def run_movement(video_path: str) -> Dict[str, Any]:
    mv_root = ROOT / "movement"
    mv_heur = mv_root / "heuristics"
    mv_pipe_dir = mv_root / "pipeline_engine"

    # V8 Neural Attention-BiGRU Movement Predictor (via evaluate_movement.py untouched)
    v8_tag = "hamnomotion"
    try:
        ev_mod = _load_module_isolated("mv_evaluate", mv_root / "evaluate_movement.py", [mv_root, mv_pipe_dir, mv_heur])
        engine, task_path = ev_mod.load_movement_engine(str(mv_root / "weights" / "v8_movement_attention_bigru-augmented.pth"))
        mv_detector = mp_vision.HandLandmarker.create_from_options(
            mp_vision.HandLandmarkerOptions(
                base_options=mp_py.BaseOptions(model_asset_buffer=Path(task_path).read_bytes()),
                num_hands=2,
                min_hand_detection_confidence=0.35,
                min_hand_presence_confidence=0.35,
            )
        )
        try:
            v8_tag, _ = ev_mod.predict_dgs_movement(engine, mv_detector, video_path)
        finally:
            mv_detector.close()
    except Exception as exc:
        v8_tag = f"error:{exc}"

    # Movement 1 (path, speed, size, repetition, zigzag/wavy)
    m1_out: Any = ""
    try:
        m1_mod = _load_module_isolated("mv_model1", mv_heur / "movement_model1.py", [mv_heur])
        m1_out = m1_mod.run_movement1_module(video_path)
    except Exception as exc:
        m1_out = f"error:{exc}"

    # Movement 2 (circular / twisting / in-place)
    m2_out: Any = {}
    try:
        m2_mod = _load_module_isolated("mv_model2", mv_heur / "movement_model2.py", [mv_heur])
        m2_out = m2_mod.run_movement2_module(video_path)
    except Exception as exc:
        m2_out = {"error": str(exc)}

    return {
        "movement_v8": v8_tag,
        "movement1": m1_out,
        "movement2": m2_out,
    }


# ---------------------------------------------------------------------------
# FINAL PHONETIC ASSEMBLY (Formal HamNoSys CFG Linter + CWASA SiGML XML)
# ---------------------------------------------------------------------------
def build_final_hamnosys_and_sigml(outputs: Dict[str, Any], gloss: str = "sign") -> tuple[List[str], List[str], str]:
    """
    Collects module predictions in strict SiGML/HamNoSys 4-pillar order:
      1. Handshape (+ Two-Handed Symmetry & Handshape Modifiers)
      2. Hand Orientation (Extended Finger Direction + Palm Orientation)
      3. Location
      4. Movement (V8 Neural + Movement 1 + Movement 2)

    Then applies the formal ANTLR Ham4Parser / CWASA CFG Grammar Linter
    (grammar/sigml_grammar_linter.py + grammar/cwasa_token_map.json):
      Sign ::= [Symmetry] Handshape [ThumbMod] [BendMod]
               ExtFingerOri PalmOri [Location [SideRel] [Contact|Dist]]
               [Movement [PathShape*] [MovementSize] [MovementMod] [Repetition]]
    """
    gram_dir = ROOT / "grammar"
    linter = _load_module_isolated(
        "sigml_cfg_linter",
        gram_dir / "sigml_grammar_linter.py",
        [gram_dir],
    )

    raw_tokens: List[str] = []

    def add_raw(tok: Optional[str]):
        if tok and isinstance(tok, str):
            t = tok.strip()
            if t.startswith("ham") and t.lower() != "none":
                raw_tokens.append(t)

    # [Symmetry] (precedes Handshape in HamNoSys/CWASA CFG)
    dh = outputs.get("dual_hands", {})
    dh_tag = (dh.get("label") or dh.get("final")) if isinstance(dh, dict) else None
    if dh_tag in ("hamsymmlr", "hamsymmpar", "hamalternatingmotion", "hamnonipsi"):
        add_raw(dh_tag)

    # 1. HANDSHAPE (+ thumb / bend modifiers)
    hs = outputs.get("handshape", {})
    if isinstance(hs, dict):
        add_raw(hs.get("handshape"))
        for m in hs.get("modifiers", []):
            add_raw(m)

    # 2. HAND ORIENTATION (Extended Finger Direction -> Palm Orientation)
    pd = outputs.get("pointing_direction", {})
    if isinstance(pd, dict):
        add_raw(pd.get("ext_finger"))

    po = outputs.get("palm_orientation", {})
    if isinstance(po, dict):
        add_raw(po.get("palm_tag"))

    # 3. LOCATION
    loc = outputs.get("location", {})
    if isinstance(loc, dict):
        add_raw(loc.get("location"))

    # 4. MOVEMENT (V8 primary movement + Movement 1 path/manner/repetition + Movement 2)
    mv = outputs.get("movement", {})
    if isinstance(mv, dict):
        v8_m = mv.get("movement_v8")
        if isinstance(v8_m, str) and v8_m.startswith("ham") and v8_m != "hamnomotion":
            add_raw(v8_m)
        m1 = mv.get("movement1")
        if isinstance(m1, str) and not m1.startswith("error:"):
            for tok in m1.split():
                add_raw(tok)
        m2 = mv.get("movement2")
        if isinstance(m2, dict):
            m2_fin = m2.get("final") or m2.get("movement")
            if isinstance(m2_fin, str):
                for tok in m2_fin.split():
                    add_raw(tok)

    # Enforce strict ANTLR Ham4Parser / CWASA CFG grammar rules & slot ordering
    cfg_tokens = linter.sanitize_hamnosys_sequence(raw_tokens, preserve_structure=False)

    # Build CWASA-compliant SiGML XML and sanitize
    body = "\n".join(f"      <{t}/>" for t in cfg_tokens)
    sigml = f"""<?xml version="1.0" encoding="utf-8"?>
<sigml>
  <hns_sign gloss="{gloss}">
    <hamnosys_nonmanual/>
    <hamnosys_manual>
{body}
    </hamnosys_manual>
  </hns_sign>
</sigml>"""
    sigml = linter.sanitize_sigml_xml(sigml)
    return raw_tokens, cfg_tokens, sigml


def main():
    ap = argparse.ArgumentParser(description="SiGML-Generator: Integrated 6-Module HamNoSys/SiGML Pipeline")
    ap.add_argument("video", help="Path to input sign video (.mp4)")
    ap.add_argument("--lang", default=None, help="Optional language hint for Palm Orientation (DGS, GSL, LSF, BSL)")
    ap.add_argument("--palm-ckpt-dir", default=None, help="Optional custom checkpoints directory for SignPhono v15")
    ap.add_argument("--hamer-dir", default=None, help="Optional custom HaMeR directory containing _DATA/hamer_ckpts/checkpoints/hamer.ckpt")
    ap.add_argument("--out-sigml", default=None, help="Optional path to save output .sigml XML file")
    args = ap.parse_args()

    vp = Path(args.video)
    if not vp.exists():
        raise FileNotFoundError(f"Input video not found: {vp}")

    outputs: Dict[str, Any] = {}
    hamer_dir_p = Path(args.hamer_dir) if args.hamer_dir else None

    # Run MediaPipe path-based Extended Finger first (before HaMeR loads)
    try:
        outputs["pointing_direction"] = run_pointing_direction(str(vp))
    except Exception as exc:
        outputs["pointing_direction"] = {"error": str(exc)}

    # Extract HaMeR 3D MANO features once (shared by Handshape V7 + Palm Orientation v15)
    hamer_feats = None
    try:
        hamer_feats = extract_shared_hamer_features(str(vp), hamer_dir=hamer_dir_p)
    except Exception:
        hamer_feats = None

    for key, fn in [
        ("handshape", lambda: run_handshape(str(vp), hamer_feats=hamer_feats)),
        ("dual_hands", lambda: run_dual_hands(str(vp))),
        ("palm_orientation", lambda: run_palm_orientation(
            str(vp),
            lang=args.lang,
            ckpt_dir=Path(args.palm_ckpt_dir) if args.palm_ckpt_dir else None,
            hamer_dir=hamer_dir_p,
            hamer_feats=hamer_feats,
        )),
        ("location", lambda: run_location(str(vp))),
        ("movement", lambda: run_movement(str(vp))),
    ]:
        try:
            outputs[key] = fn()
        except Exception as exc:
            outputs[key] = {"error": str(exc)}

    raw_tokens, cfg_tokens, sigml = build_final_hamnosys_and_sigml(outputs, gloss=vp.stem)

    print("\n===== MODULE OUTPUTS (SiGML PHONETIC ORDER) =====")
    print("[1. Handshape]")
    print(f"  Handshape        : {outputs.get('handshape')}")
    print(f"  Two-Handed       : {outputs.get('dual_hands')}")
    print("[2. Hand Orientation]")
    print(f"  Extended Finger  : {outputs.get('pointing_direction')}")
    print(f"  Palm Orientation : {outputs.get('palm_orientation')}")
    print("[3. Location]")
    print(f"  Location         : {outputs.get('location')}")
    print("[4. Movement]")
    mv = outputs.get("movement", {})
    if isinstance(mv, dict):
        print(f"  Movement (V8)    : {mv.get('movement_v8')}")
        print(f"  Movement 1       : {mv.get('movement1')}")
        m2 = mv.get("movement2")
        if isinstance(m2, dict) and "trajectory" in m2 and len(m2["trajectory"]) > 8:
            m2_disp = {k: (v[:8] + ["..."] if k == "trajectory" else v) for k, v in m2.items()}
            print(f"  Movement 2       : {m2_disp}")
        else:
            print(f"  Movement 2       : {m2}")
    else:
        print(f"  Movement         : {mv}")

    print("\n===== CFG GRAMMAR LINTER =====")
    print(f"  Raw Tokens       : {' '.join(raw_tokens)}")
    print(f"  CFG Validated    : {' '.join(cfg_tokens)}")

    print("\n========== FINAL HAMNOSYS ==========")
    print(" ".join(cfg_tokens))

    print("\n========== FINAL SIGML XML ==========")
    print(sigml)

    if args.out_sigml:
        Path(args.out_sigml).write_text(sigml, encoding="utf-8")
        print(f"\nSaved SiGML XML -> {args.out_sigml}")


if __name__ == "__main__":
    main()
