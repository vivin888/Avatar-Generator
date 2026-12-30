"""
Download & Extract Brand-New Real Human Sign Language Videos from Universität Hamburg's
Public MeineDGS Corpus (`https://www.sign-lang.uni-hamburg.de/meinedgs/`).

Strictly Zero-Leakage:
  - Deduplicates every downloaded `.mp4` against ALL `master_manifest.json` MD5 hashes (`val`,
    `test_single_356`, `test_continuous`, `train`).
  - Downloads temporary `.mp4`s to `D:\meinedgs_tmp_mp4` (saving `C:` disk space) and extracts
    compact Stage-1 + RTX 3050 FP16 HaMeR + 128x128 Hand & Upper-Body RGB crops into:
      `signphono_v2/cache_meinedgs_v14/`
      `signphono_v2/cache_rgb_meinedgs_v14/`
      `signphono_v2/meinedgs_v14_manifest.json`
  - Prioritizes ALL rare & medium single-tag clips (`ur, r, dr, ul, dl, u`) + balanced `l, d`
    + ALL rare-tag multi-palm clips (`ur, r, dr`)!
"""
import hashlib
import inspect
import json
import os
import random
import sys
import time
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import requests

warnings.filterwarnings("ignore")
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["GLOG_minloglevel"] = "3"

ROOT = Path(__file__).resolve().parent.parent
_ROOT_HAMER = ROOT / "hamer"
_ENGINE_HAMER = ROOT / "Avatar-Generator-FYP--Active_Hybrid_Pipeline" / "Active_Hybrid_Pipeline" / "hamer_3d_engine"
HAMER_DIR = _ROOT_HAMER if (_ROOT_HAMER / "_DATA" / "hamer_ckpts" / "checkpoints" / "hamer.ckpt").exists() else _ENGINE_HAMER
if str(HAMER_DIR) not in sys.path:
    sys.path.insert(0, str(HAMER_DIR))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from signphono_v2.stage1_pose_and_hands import _init_worker as _init_s1_worker, _process_one_worker as _stage1_v10_worker
from signphono_v2.extract_rgb_crops import _crop_square_patch, _encode_jpeg
from signphono_v2.hamnosys_geometry import EFD_TAGS, PALM_TAGS, compute_palm_normal_svd
from signphono_v2.stage2_hamer_gpu import _compute_finger_axes, _rotmat_to_6d
from signphono_v2.video_preprocessor import ClipCropSpec, build_gamma_lut, preprocess_frame

CATALOG_PATH = Path(r"C:\Users\VIVIN RAKUL\.gemini\antigravity\brain\32d16166-e818-4bf7-a3eb-b77e7ff5b1be\scratch\meinedgs_catalog.json")
TMP_MP4_DIR = ROOT / "signphono_v2" / "_tmp_meinedgs_mp4"
OUT_MM = ROOT / "signphono_v2" / "cache_meinedgs_v14"
OUT_RGB = ROOT / "signphono_v2" / "cache_rgb_meinedgs_v14"
TMP_S1 = ROOT / "signphono_v2" / "_tmp_meinedgs_s1"
OUT_MAN = ROOT / "signphono_v2" / "meinedgs_v14_manifest.json"


def select_meinedgs_clips(catalog: List[Dict]) -> List[Dict]:
    """Select ALL rare/medium single-tag clips + balanced l/d + rare multi-tag clips."""
    random.seed(42)
    single_by_tag = {t: [] for t in PALM_TAGS}
    rare_multi = []
    seen_urls = set()

    for r in catalog:
        u = r["mp4_url"]
        if u in seen_urls:
            continue
        seen_urls.add(u)
        pseq = r["palm_seq"]
        if len(pseq) == 1:
            single_by_tag[pseq[0]].append(r)
        elif len(pseq) >= 2 and any(p in ("hampalmur", "hampalmr", "hampalmdr") for p in pseq):
            rare_multi.append(r)

    # Caps: keep 100% of ur, r, dr, ul, dl, u; cap l & d at 140 each for clean balance
    caps = {
        "hampalmur": 9999,
        "hampalmr": 9999,
        "hampalmdr": 9999,
        "hampalmul": 9999,
        "hampalmdl": 9999,
        "hampalmu": 9999,
        "hampalml": 140,
        "hampalmd": 140,
    }
    selected = []
    for t in PALM_TAGS:
        lst = single_by_tag[t]
        random.shuffle(lst)
        take = lst[:caps[t]]
        selected.extend(take)
    # Also include rare multi-tag clips (for Vision3D per-frame + hold training!)
    selected.extend(rare_multi)
    return selected


def download_all(selected: List[Dict], existing_md5s: set) -> List[Dict]:
    TMP_MP4_DIR.mkdir(parents=True, exist_ok=True)
    sess = requests.Session()
    adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16, max_retries=2)
    sess.mount("https://", adapter)
    sess.headers.update({"User-Agent": "Mozilla/5.0"})

    def dl_one(r):
        cid = f"meinedgs_{r['id']}"
        mp4_p = TMP_MP4_DIR / f"{cid}.mp4"
        if not mp4_p.exists() or mp4_p.stat().st_size < 2000:
            try:
                resp = sess.get(r["mp4_url"], timeout=20)
                if resp.status_code != 200 or len(resp.content) < 2000:
                    return None
                mp4_p.write_bytes(resp.content)
            except Exception:
                return None
        md5 = hashlib.md5(mp4_p.read_bytes()).hexdigest()
        if md5 in existing_md5s:
            return None  # Strict zero-leakage!
        rec = dict(r)
        rec["cache_key"] = cid
        rec["md5"] = md5
        rec["video_path"] = str(mp4_p)
        rec["target_side"] = "dominant"
        return rec

    ok = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=12) as ex:
        futs = [ex.submit(dl_one, r) for r in selected]
        done = 0
        for f in as_completed(futs):
            done += 1
            res = f.result()
            if res is not None:
                ok.append(res)
            if done % 200 == 0 or done == len(selected):
                print(f"  [Download] {done}/{len(selected)} -> {len(ok)} clean unique MP4s ({time.time()-t0:.1f}s)", flush=True)
    return ok


def main():
    t0 = time.time()
    OUT_MM.mkdir(parents=True, exist_ok=True)
    OUT_RGB.mkdir(parents=True, exist_ok=True)
    TMP_S1.mkdir(parents=True, exist_ok=True)

    master = json.loads((ROOT / "signphono_v2" / "master_manifest.json").read_text(encoding="utf-8"))
    existing_md5s = {x["md5"] for x in master if x.get("md5")}

    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    selected = select_meinedgs_clips(catalog)
    sc = Counter(x["palm_seq"][0] for x in selected if len(x["palm_seq"]) == 1)
    mc = sum(1 for x in selected if len(x["palm_seq"]) >= 2)
    print(f"[MeineDGS v14] Selected {len(selected)} clips (single={dict(sorted(sc.items()))}, rare_multi={mc})", flush=True)

    dl_recs = download_all(selected, existing_md5s)
    print(f"[MeineDGS v14] Downloaded & verified 0-leakage: {len(dl_recs)} clips", flush=True)

    # Stage 1: Fast Pose + Hands (CPU 6 workers, T<=16 active frames -> ~2 min total!)
    todo_s1 = [
        (r["cache_key"], r["video_path"], "dominant", str(TMP_S1), 16, 512)
        for r in dl_recs
        if not (OUT_MM / f"{r['cache_key']}.npz").exists() and not (TMP_S1 / f"{r['cache_key']}.npz").exists()
    ]
    if todo_s1:
        print(f"[Stage-1] Running Fast MediaPipe Pose+Hands on {len(todo_s1)} clips (6 workers)...", flush=True)
        ok_s1 = 0
        t1 = time.time()
        with ProcessPoolExecutor(max_workers=6, initializer=_init_s1_worker) as ex:
            futs = [ex.submit(_stage1_v10_worker, task) for task in todo_s1]
            for i, fut in enumerate(as_completed(futs), 1):
                _, is_ok, _ = fut.result()
                ok_s1 += int(is_ok)
                if i % 100 == 0 or i == len(todo_s1):
                    print(f"  [Stage-1] {i}/{len(todo_s1)} ok={ok_s1} ({time.time()-t1:.1f}s)", flush=True)

    # Stage 2: RTX 3050 FP16 HaMeR + Hand & Upper-Body RGB Crops
    todo_s2 = [
        r for r in dl_recs
        if not (OUT_MM / f"{r['cache_key']}.npz").exists() and (TMP_S1 / f"{r['cache_key']}.npz").exists()
    ]
    print(f"[Stage-2] Running RTX 3050 FP16 HaMeR + RGB Crops on {len(todo_s2)} clips...", flush=True)

    if todo_s2:
        import torch
        if not hasattr(inspect, "getargspec"):
            inspect.getargspec = inspect.getfullargspec
        for attr, val in [("bool", bool), ("int", int), ("float", float),
                          ("complex", complex), ("object", object), ("unicode", str), ("str", str)]:
            if not hasattr(np, attr):
                setattr(np, attr, val)

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        use_fp16 = (device.type == "cuda")
        from hamer.datasets.utils import convert_cvimg_to_tensor, expand_to_aspect_ratio, generate_image_patch_cv2
        from hamer.models import load_hamer
        from hamer.utils import recursive_to

        ckpt = HAMER_DIR / "_DATA" / "hamer_ckpts" / "checkpoints" / "hamer.ckpt"
        model, cfg = load_hamer(str(ckpt))
        model = model.to(device).eval()
        if use_fp16:
            model.backbone = model.backbone.half()
            torch.cuda.empty_cache()

        hook_buf: List[torch.Tensor] = []
        def _hook(_m, _i, out):
            if isinstance(out, torch.Tensor):
                p = out.mean(dim=(2, 3)) if out.ndim == 4 else (out.mean(dim=1) if out.ndim == 3 else out)
                hook_buf.append(p.detach().float().cpu())
        model.backbone.register_forward_hook(_hook)

        mean = 255.0 * np.array(cfg.MODEL.IMAGE_MEAN, dtype=np.float32)
        std = 255.0 * np.array(cfg.MODEL.IMAGE_STD, dtype=np.float32)
        img_size = int(cfg.MODEL.IMAGE_SIZE)
        n_rgb = 16
        n_body = 4
        ok2 = fail2 = 0
        t2 = time.time()

        for idx_r, it in enumerate(todo_s2, 1):
            k = it["cache_key"]
            s1p = TMP_S1 / f"{k}.npz"
            try:
                s1 = np.load(str(s1p))
                sp = s1["spec"].astype(np.float32)
                spec = ClipCropSpec(
                    border_y0=int(sp[0]), border_y1=int(sp[1]), border_x0=int(sp[2]), border_x1=int(sp[3]),
                    crop_cx=float(sp[4]), crop_cy=float(sp[5]), crop_side=float(sp[6]), out_size=int(sp[7]),
                    gamma=float(sp[8]), use_clahe=bool(sp[9] > 0.5),
                    orig_w=int(sp[10]), orig_h=int(sp[11]), fps=float(sp[12]),
                )
                is_right = bool(sp[13] > 0.5)
                frame_idxs = s1["frames"].astype(int).tolist()
                bboxes = s1["bboxes"].astype(np.float32)
                T_sel = len(frame_idxs)
                rgb_pos_local = np.linspace(0, T_sel - 1, n_rgb).round().astype(int).tolist()
                body_pos_local = np.linspace(0, T_sel - 1, n_body).round().astype(int).tolist()
                rgb_pos_set = {}
                for rslot, lp in enumerate(rgb_pos_local):
                    rgb_pos_set.setdefault(lp, []).append(rslot)
                body_pos_set = {}
                for bslot, lp in enumerate(body_pos_local):
                    body_pos_set.setdefault(lp, []).append(bslot)
                want_pos = {}
                for pos, fi in enumerate(frame_idxs):
                    want_pos.setdefault(int(fi), []).append(pos)
                max_fi = max(want_pos.keys())
                lut = build_gamma_lut(spec.gamma) if abs(spec.gamma - 1.0) > 0.02 else None
                clahe = cv2.createCLAHE(clipLimit=1.3, tileGridSize=(8, 8)) if spec.use_clahe else None

                patches_by_pos = {}
                rgb_jpegs = [None] * n_rgb
                body_jpegs = [None] * n_body
                cap = cv2.VideoCapture(it["video_path"])
                fi_cur = 0
                while fi_cur <= max_fi:
                    ok_r, raw_fr = cap.read()
                    if not ok_r:
                        break
                    if fi_cur in want_pos:
                        img = preprocess_frame(raw_fr, spec, lut=lut, clahe=clahe)
                        for pos in want_pos[fi_cur]:
                            bbox = bboxes[pos]
                            center = (bbox[:2] + bbox[2:]) / 2.0
                            scale = max(float(expand_to_aspect_ratio(bbox[2:] - bbox[:2], target_aspect_ratio=None).max()) * 1.85, 32.0)
                            patch, _ = generate_image_patch_cv2(img, center[0], center[1], scale, scale, img_size, img_size, not is_right, 1.0, 0)
                            patch = convert_cvimg_to_tensor(patch[:, :, ::-1])
                            for c in range(3):
                                patch[c] = (patch[c] - mean[c]) / std[c]
                            patches_by_pos[pos] = torch.from_numpy(patch).float()
                            if pos in rgb_pos_set:
                                hpatch = _crop_square_patch(img, bbox, 1.95, 128, flip_lr=(not is_right))
                                jb = _encode_jpeg(hpatch, quality=85)
                                for rslot in rgb_pos_set[pos]:
                                    rgb_jpegs[rslot] = jb
                            if pos in body_pos_set:
                                bimg = cv2.resize(img, (128, 128), interpolation=cv2.INTER_AREA)
                                if not is_right:
                                    bimg = cv2.flip(bimg, 1)
                                bjb = _encode_jpeg(bimg, quality=82)
                                for bslot in body_pos_set[pos]:
                                    body_jpegs[bslot] = bjb
                    fi_cur += 1
                cap.release()

                valid_local = sorted(patches_by_pos.keys())
                patches = [patches_by_pos[p] for p in valid_local]
                if len(patches) < 3:
                    fail2 += 1
                    continue
                valid_rgb = [j for j in rgb_jpegs if j is not None]
                for rslot in range(n_rgb):
                    if rgb_jpegs[rslot] is None:
                        rgb_jpegs[rslot] = valid_rgb[min(rslot, len(valid_rgb) - 1)]
                valid_body = [j for j in body_jpegs if j is not None]
                for bslot in range(n_body):
                    if body_jpegs[bslot] is None:
                        body_jpegs[bslot] = valid_body[min(bslot, len(valid_body) - 1)]

                kps_all, go_all, hp_all, vit_all = [], [], [], []
                r_val = 1.0 if is_right else 0.0
                for b0 in range(0, len(patches), 8):
                    sub = patches[b0:b0 + 8]
                    batch = recursive_to({"img": torch.stack(sub), "right": torch.full((len(sub),), r_val, dtype=torch.float32)}, device)
                    hook_buf.clear()
                    with torch.no_grad():
                        if use_fp16:
                            batch["img"] = batch["img"].half()
                            with torch.amp.autocast("cuda", dtype=torch.float16):
                                out = model(batch)
                        else:
                            out = model(batch)
                    kps_b = out["pred_keypoints_3d"].detach().float().cpu().numpy()
                    go_b = out["pred_mano_params"]["global_orient"].detach().float().cpu().numpy()
                    hp_b = out["pred_mano_params"]["hand_pose"].detach().float().cpu().numpy()
                    vit_b = hook_buf[-1].numpy()
                    for bi in range(len(kps_b)):
                        kps_all.append(kps_b[bi])
                        go_all.append(_rotmat_to_6d(go_b[bi, 0]))
                        hp_all.append(_rotmat_to_6d(hp_b[bi]).reshape(-1))
                        vit_all.append(vit_b[bi])

                kps_3d = np.asarray(kps_all, dtype=np.float32)
                T = len(kps_3d)
                n6 = np.zeros((T, 3), np.float32); n5 = np.zeros((T, 3), np.float32)
                fa = np.zeros((T, 3), np.float32); fe = np.zeros((T, 3), np.float32)
                for t in range(T):
                    n6[t] = compute_palm_normal_svd(kps_3d[t], True, False)
                    n5[t] = compute_palm_normal_svd(kps_3d[t], True, True)
                    fa[t], fe[t] = _compute_finger_axes(kps_3d[t])
                vp_arr = np.asarray(valid_local, dtype=int)
                np.savez_compressed(
                    str(OUT_MM / f"{k}.npz"),
                    vit_feat=np.asarray(vit_all, np.float16), global_rot6=np.asarray(go_all, np.float16),
                    hand_pose90=np.asarray(hp_all, np.float16), kps_3d=kps_3d.astype(np.float16),
                    palm_n6=n6.astype(np.float16), palm_n5=n5.astype(np.float16),
                    f_axis=fa.astype(np.float16), f_ext=fe.astype(np.float16),
                    pose_body=s1["pose_body"][vp_arr], aux=s1["aux"][vp_arr],
                    frames=s1["frames"][vp_arr], meta=sp.astype(np.float16),
                )
                np.savez(
                    str(OUT_RGB / f"{k}.npz"),
                    hand_blob=np.concatenate(rgb_jpegs),
                    hand_lens=np.asarray([len(b) for b in rgb_jpegs], dtype=np.int32),
                    hand_pos=np.linspace(0, T - 1, n_rgb).round().astype(np.int16),
                    body_blob=np.concatenate(body_jpegs),
                    body_lens=np.asarray([len(b) for b in body_jpegs], dtype=np.int32),
                )
                try:
                    s1p.unlink()
                except Exception:
                    pass
                ok2 += 1
            except Exception as e:
                fail2 += 1
                if fail2 <= 10:
                    print(f"  [ERR] {k}: {str(e)[:100]}", flush=True)
            if idx_r % 100 == 0 or idx_r == len(todo_s2):
                print(f"  [Stage-2 GPU] {idx_r}/{len(todo_s2)} ok={ok2} fail={fail2} ({time.time()-t2:.1f}s)", flush=True)

    # Save final manifest of successfully cached MeineDGS clips
    final_recs = []
    for r in dl_recs:
        k = r["cache_key"]
        if (OUT_MM / f"{k}.npz").exists() and (OUT_RGB / f"{k}.npz").exists():
            efds_valid = [e for e in r["efds"] if e in EFD_TAGS]
            final_recs.append({
                "cache_key": k,
                "md5": r["md5"],
                "lang": "DGS",
                "source": "MeineDGS",
                "gloss": r["gloss"],
                "split": "train_external",
                "palm_seq": r["palm_seq"],
                "efd_seq": efds_valid[:len(r["palm_seq"])] if efds_valid else ["hamextfingeru"],
                "has_non_dom": r.get("has_non_dom", False),
            })
    OUT_MAN.write_text(json.dumps(final_recs, indent=2, ensure_ascii=False), encoding="utf-8")
    fc = Counter(x["palm_seq"][0] for x in final_recs if len(x["palm_seq"]) == 1)
    print(f"\n[MeineDGS v14 COMPLETE in {time.time()-t0:.1f}s] Cached {len(final_recs)} brand-new clips! Single={dict(sorted(fc.items()))}", flush=True)


if __name__ == "__main__":
    main()
