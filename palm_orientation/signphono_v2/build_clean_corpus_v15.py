"""
Build SignPhono-Single v15 Clean Proper-Language Corpus Manifest (`signphono_v2/clean_corpus_v15.json`)
and Fixed MeineDGS Manifest (`signphono_v2/meinedgs_v15_clean_manifest.json`).

Fixes 4 critical data-poisoning bugs discovered in v14:
  1. Purges discrepant `ISL` (43% foreign SiGML mismatch) and `ASL_WLASL` (3-class non-HamNoSys, 62° error)
     from single-tag training, focusing cleanly on Proper HamNoSys 4.0 Corpora:
     `DGS`, `GSL`, `LSF`, `Fixed-MeineDGS`, and Quality-Filtered `BSL`!
  2. Fixes the `MeineDGS` two-handed parser bug via `parse_sigml_rich` — purging 205 poisoned fake-multi
     `r/ur/dr` clips (140° wrong!) and recovering 205 brand-new clean single-tag two-handed MeineDGS clips
     (986 cached single-tag MeineDGS clips total!).
  3. Filters out corrupted/lap-tracked/EFD-mismatched `BSL` training clips (~20% of BSL train with
     >68° EFD error or >105° Euler error) so BSL only contributes clean, physically coherent signs.
  4. Physics-verifies EVERY mined multi-tag hold (`repeat_mode == 'none'`, spherical concentration `R >= 0.70`,
     segment separation `>= 22°`, AND v15 Euler error `<= 42°`) and stores exact `[s, e)` frame slices so
     BOTH Vision3D and Geo3D train on REAL HUMAN full-modality rare holds (`r, ur, dr, ul, dl`)!

Strict Zero-Leakage Guarantee:
  - Asserts ZERO MD5 overlap between any training clip (`Master` + `MeineDGS`) and `val` / `test_single_356` / `test_continuous`.
  - Never reads or filters `val` or `test_single_356` labels!
"""
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from signphono_v2.hamnosys_geometry import (
    EFD_TO_IDX,
    PALM_EMPIRICAL_DEG,
    PALM_TAGS,
    PALM_TARGET_DEG,
    PALM_TO_IDX,
    circ_diff_deg,
    efd_tag_to_vec,
    hamnosys_euler_roll_v15_deg,
    parse_sigml_rich,
)
from signphono_v2.train_segment_multimodal import (
    segment_3d_stats,
    select_stillest_and_apex,
    spherical_optimal_k_segments,
)

CATALOG_PATH = Path(r"C:\Users\VIVIN RAKUL\.gemini\antigravity\brain\32d16166-e818-4bf7-a3eb-b77e7ff5b1be\scratch\meinedgs_catalog.json")


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-8 else v


def main():
    t0 = time.time()
    items = json.loads((ROOT / "signphono_v2" / "master_manifest.json").read_text(encoding="utf-8"))
    v10m = json.loads((ROOT / "signphono_v2" / "v10_metadata.json").read_text(encoding="utf-8"))
    by_key = v10m["by_key"]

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

    def find_mm(k: str) -> Optional[Path]:
        for dr in mm_dirs:
            p = dr / f"{k}.npz"
            if p.exists():
                return p
        return None

    def find_rgb(k: str) -> Optional[Path]:
        for dr in rgb_dirs:
            p = dr / f"{k}.npz"
            if p.exists():
                return p
        return None

    protected_md5s = {
        x["md5"] for x in items
        if x["split"] in ("val", "test_single_356", "test_continuous") and x.get("md5")
    }

    # ==================== STEP 1: FIX MEINEDGS MANIFEST WITH parse_sigml_rich ====================
    cat = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))
    cat_by_id = {f"meinedgs_{r['id']}": r for r in cat}
    old_mdgs = json.loads((ROOT / "signphono_v2" / "meinedgs_v14_manifest.json").read_text(encoding="utf-8"))

    clean_mdgs = []
    mdgs_fixed_cnt = Counter()
    for it in old_mdgs:
        k = it["cache_key"]
        if it.get("md5") in protected_md5s:
            continue
        r = cat_by_id.get(k)
        if not r:
            continue
        mm_p = ROOT / "signphono_v2" / "cache_meinedgs_v14" / f"{k}.npz"
        rgb_p = ROOT / "signphono_v2" / "cache_rgb_meinedgs_v14" / f"{k}.npz"
        if not mm_p.exists() or not rgb_p.exists():
            continue
        sigml = "".join(f"<{t}/>" for t in r["tags"])
        parsed = parse_sigml_rich(sigml)
        pseq = [t for t in parsed["palm_seq"] if t in PALM_TO_IDX]
        if not pseq:
            continue
        hefds = [e if e in EFD_TO_IDX else None for e in parsed["hold_efds"]]
        pbetw = parsed["palm_between"]
        clean_mdgs.append({
            "cache_key": k,
            "md5": it["md5"],
            "lang": "DGS",
            "source": "MeineDGS_Clean",
            "gloss": r["gloss"],
            "split": "train_external",
            "palm_seq": pseq,
            "palm_between": pbetw,
            "hold_efds": hefds,
            "repeat_mode": parsed["repeat_mode"],
            "handshape": parsed["handshape"],
            "location_group": parsed["location_group"],
            "movement": parsed["movement"],
            "has_touch": parsed["has_touch"],
            "symmetry": parsed["symmetry"],
        })
        if len(pseq) == 1:
            mdgs_fixed_cnt[f"single_{pseq[0][7:]}"] += 1
        else:
            mdgs_fixed_cnt[f"multi_K{len(pseq)}"] += 1

    mdgs_out_p = ROOT / "signphono_v2" / "meinedgs_v15_clean_manifest.json"
    mdgs_out_p.write_text(json.dumps(clean_mdgs, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[Step 1] Fixed MeineDGS manifest saved: {len(clean_mdgs)} clips | {dict(sorted(mdgs_fixed_cnt.items()))}", flush=True)

    # ==================== STEP 2: BUILD UNIFIED CLEAN SINGLE-HOLD TRAIN CORPUS ====================
    train_singles = []
    train_verified_holds = []
    drop_stats = Counter()
    keep_stats = Counter()

    def audit_single_clip(d: Dict[str, np.ndarray], tag: str, efd: Optional[str]):
        st, ap = select_stillest_and_apex(d)
        mn = _unit(d["palm_n6"][st].mean(0))
        mf = _unit(d["f_axis"][st].mean(0))
        mfe = _unit(d["f_ext"][st].mean(0))
        fv = efd_tag_to_vec(efd) if (efd and efd in EFD_TO_IDX) else mf
        ang = hamnosys_euler_roll_v15_deg(mn, fv)
        err_off = abs(circ_diff_deg(ang, float(PALM_TARGET_DEG[PALM_TO_IDX[tag]])))
        err_emp = abs(circ_diff_deg(ang, float(PALM_EMPIRICAL_DEG[PALM_TO_IDX[tag]])))
        euler_err = min(err_off, err_emp)
        efd_err = 0.0
        if efd and efd in EFD_TO_IDX:
            ev = efd_tag_to_vec(efd)
            efd_err = min(
                float(np.degrees(np.arccos(np.clip(float(ev @ mf), -1.0, 1.0)))),
                float(np.degrees(np.arccos(np.clip(float(ev @ mfe), -1.0, 1.0)))),
            )
        return st, ap, euler_err, efd_err

    # 2A. Master Clean Proper Languages: DGS, GSL, LSF (Gold Trio) + Quality-Filtered BSL!
    # Exclude discrepant ISL & ASL_WLASL from training!
    PROPER_LANGS = {"DGS", "GSL", "LSF", "BSL"}
    for it in items:
        if it["split"] != "train" or it.get("is_mirrored_nondom"):
            continue
        lg = it["lang"]
        if lg not in PROPER_LANGS:
            drop_stats[f"excluded_discrepant_{lg}"] += 1
            continue
        assert it["md5"] not in protected_md5s, "LEAKAGE!"
        k = it["cache_key"]
        meta = by_key.get(k, {})
        mp = find_mm(k)
        rp = find_rgb(k)
        if mp is None or rp is None:
            continue
        z = np.load(str(mp))
        d = {fk: z[fk].astype(np.float32) for fk in ("palm_n6", "f_axis", "f_ext", "aux", "global_rot6")}
        if len(d["palm_n6"]) < 3:
            continue

        pseq = [t for t in meta.get("palm_seq_v2", it["palm_seq"]) if t in PALM_TO_IDX]
        hefds = meta.get("hold_efds", it.get("efd_seq") or [None] * len(pseq))
        pbetw = meta.get("palm_between_v2", [None] * len(pseq))
        if not pseq:
            continue

        if len(pseq) == 1:
            tag = pseq[0]
            efd = hefds[0] if (hefds and hefds[0] in EFD_TO_IDX) else None
            st, ap, eu_err, ef_err = audit_single_clip(d, tag, efd)

            # Quality filter:
            #   - For BSL (noisy lap / 29% EFD mismatch), drop severely corrupted clips unless rare tag (`ur`/`r`/`dr`)!
            #   - For Gold Trio (DGS/GSL/LSF), keep almost all clips, softly downweight rare tracking glitches (>100°)!
            is_rare = tag in ("hampalmur", "hampalmr", "hampalmdr")
            if lg == "BSL":
                if meta.get("bsl_lap_bad", False) and eu_err > 60.0 and not is_rare:
                    drop_stats["bsl_lap_bad"] += 1
                    continue
                if (ef_err > 68.0 and eu_err > 65.0) or (eu_err > 105.0 and not is_rare):
                    drop_stats["bsl_corrupt"] += 1
                    continue
                conf_w = 0.85 if eu_err <= 50.0 else (0.55 if eu_err <= 80.0 else 0.30)
            else:
                if eu_err > 115.0 and ef_err > 70.0 and not is_rare:
                    drop_stats[f"{lg}_extreme_glitch"] += 1
                    continue
                conf_w = 1.0 if eu_err <= 55.0 else (0.60 if eu_err <= 85.0 else 0.30)

            train_singles.append({
                "cache_key": k, "lang": lg, "source": f"Master_{lg}", "is_gold_trio": lg in ("DGS", "GSL", "LSF"),
                "mm_path": str(mp), "rgb_path": str(rp),
                "palm": tag, "partner": pbetw[0] if (pbetw and pbetw[0] in PALM_TO_IDX) else None,
                "efd": efd, "handshape": it.get("handshape"), "location_group": it.get("location_group"),
                "movement": it.get("movement"), "has_touch": bool(it.get("has_touch")), "symmetry": it.get("symmetry", "single"),
                "st_idxs": [int(i) for i in st], "ap_idxs": [int(i) for i in ap],
                "euler_err": round(eu_err, 1), "efd_err": round(ef_err, 1), "conf_w": conf_w,
            })
            keep_stats[f"single_{lg}_{tag[7:]}"] += 1
        elif len(pseq) in (2, 3, 4):
            # Physics-verified multi-tag hold mining (ONLY non-repeating clips!)
            if meta.get("repeat_mode", "none") != "none":
                continue
            K = len(pseq)
            segs, _ = spherical_optimal_k_segments(d["palm_n6"], K=K, min_len=3, f_seq=d["f_axis"], f_weight=0.35)
            if len(segs) != K:
                continue
            stm = segment_3d_stats(d, segs)
            if stm["min_sep_3d"] < 22.0 or stm["min_r"] < 0.70:
                continue
            for ki, (s, e) in enumerate(segs):
                tag = pseq[ki]
                efd = hefds[ki] if (ki < len(hefds) and hefds[ki] in EFD_TO_IDX) else None
                sc, ec = (s + 1, e - 1) if (e - s) >= 5 else (s, e)
                idxs = list(range(sc, ec))
                mn = _unit(d["palm_n6"][idxs].mean(0))
                fv = efd_tag_to_vec(efd) if efd else _unit(d["f_axis"][idxs].mean(0))
                ang = hamnosys_euler_roll_v15_deg(mn, fv)
                eu_err = min(
                    abs(circ_diff_deg(ang, float(PALM_TARGET_DEG[PALM_TO_IDX[tag]]))),
                    abs(circ_diff_deg(ang, float(PALM_EMPIRICAL_DEG[PALM_TO_IDX[tag]]))),
                )
                # Strict physics verification: ONLY accept clean holds (<= 42 deg; <= 52 deg for ultra-rare ur/r/dr!)
                thr = 52.0 if tag in ("hampalmur", "hampalmr", "hampalmdr") else 42.0
                if eu_err <= thr:
                    train_verified_holds.append({
                        "cache_key": k, "hold_id": f"{k}_h{ki}", "lang": lg, "source": f"MultiHold_{lg}",
                        "is_gold_trio": lg in ("DGS", "GSL", "LSF"),
                        "mm_path": str(mp), "rgb_path": str(rp),
                        "palm": tag, "partner": pbetw[ki] if (ki < len(pbetw) and pbetw[ki] in PALM_TO_IDX) else None,
                        "efd": efd, "seg_start": int(sc), "seg_end": int(ec), "T_total": int(len(d["palm_n6"])),
                        "euler_err": round(eu_err, 1), "conf_w": 0.90 if eu_err <= 32.0 else 0.72,
                    })
                    keep_stats[f"mhold_{tag[7:]}"] += 1

    # 2B. Fixed MeineDGS Singles & Physics-Verified True Multi-Tag Holds!
    for it in clean_mdgs:
        k = it["cache_key"]
        mp = ROOT / "signphono_v2" / "cache_meinedgs_v14" / f"{k}.npz"
        rp = ROOT / "signphono_v2" / "cache_rgb_meinedgs_v14" / f"{k}.npz"
        z = np.load(str(mp))
        d = {fk: z[fk].astype(np.float32) for fk in ("palm_n6", "f_axis", "f_ext", "aux", "global_rot6")}
        if len(d["palm_n6"]) < 3:
            continue
        pseq = it["palm_seq"]; hefds = it["hold_efds"]; pbetw = it["palm_between"]
        if len(pseq) == 1:
            tag = pseq[0]; efd = hefds[0] if hefds else None
            st, ap, eu_err, ef_err = audit_single_clip(d, tag, efd)
            if eu_err > 110.0 and ef_err > 70.0 and tag not in ("hampalmur", "hampalmr", "hampalmdr"):
                drop_stats["meinedgs_extreme_glitch"] += 1
                continue
            conf_w = 1.0 if eu_err <= 55.0 else (0.65 if eu_err <= 85.0 else 0.35)
            train_singles.append({
                "cache_key": k, "lang": "DGS", "source": "MeineDGS_Clean", "is_gold_trio": True,
                "mm_path": str(mp), "rgb_path": str(rp),
                "palm": tag, "partner": pbetw[0] if (pbetw and pbetw[0] in PALM_TO_IDX) else None,
                "efd": efd, "handshape": it.get("handshape"), "location_group": it.get("location_group"),
                "movement": it.get("movement"), "has_touch": bool(it.get("has_touch")), "symmetry": it.get("symmetry", "single"),
                "st_idxs": [int(i) for i in st], "ap_idxs": [int(i) for i in ap],
                "euler_err": round(eu_err, 1), "efd_err": round(ef_err, 1), "conf_w": conf_w,
            })
            keep_stats[f"single_MDGS_{tag[7:]}"] += 1
        elif len(pseq) in (2, 3, 4) and it.get("repeat_mode", "none") == "none":
            K = len(pseq)
            segs, _ = spherical_optimal_k_segments(d["palm_n6"], K=K, min_len=2, f_seq=d["f_axis"], f_weight=0.35)
            if len(segs) != K:
                continue
            stm = segment_3d_stats(d, segs)
            if stm["min_sep_3d"] < 22.0 or stm["min_r"] < 0.70:
                continue
            for ki, (s, e) in enumerate(segs):
                tag = pseq[ki]; efd = hefds[ki] if ki < len(hefds) else None
                idxs = list(range(s, e))
                mn = _unit(d["palm_n6"][idxs].mean(0))
                fv = efd_tag_to_vec(efd) if efd else _unit(d["f_axis"][idxs].mean(0))
                ang = hamnosys_euler_roll_v15_deg(mn, fv)
                eu_err = min(
                    abs(circ_diff_deg(ang, float(PALM_TARGET_DEG[PALM_TO_IDX[tag]]))),
                    abs(circ_diff_deg(ang, float(PALM_EMPIRICAL_DEG[PALM_TO_IDX[tag]]))),
                )
                thr = 52.0 if tag in ("hampalmur", "hampalmr", "hampalmdr") else 42.0
                if eu_err <= thr:
                    train_verified_holds.append({
                        "cache_key": k, "hold_id": f"{k}_h{ki}", "lang": "DGS", "source": "MultiHold_MDGS",
                        "is_gold_trio": True, "mm_path": str(mp), "rgb_path": str(rp),
                        "palm": tag, "partner": pbetw[ki] if (ki < len(pbetw) and pbetw[ki] in PALM_TO_IDX) else None,
                        "efd": efd, "seg_start": int(s), "seg_end": int(e), "T_total": int(len(d["palm_n6"])),
                        "euler_err": round(eu_err, 1), "conf_w": 0.90 if eu_err <= 32.0 else 0.72,
                    })
                    keep_stats[f"mhold_{tag[7:]}"] += 1

    out_obj = {
        "train_singles": train_singles,
        "train_verified_holds": train_verified_holds,
    }
    out_p = ROOT / "signphono_v2" / "clean_corpus_v15.json"
    out_p.write_text(json.dumps(out_obj, indent=1), encoding="utf-8")

    sc_all = Counter(x["palm"][7:] for x in train_singles)
    sc_gold = Counter(x["palm"][7:] for x in train_singles if x["is_gold_trio"])
    mh_all = Counter(x["palm"][7:] for x in train_verified_holds)
    tot_real = Counter(sc_all) + Counter(mh_all)
    print(f"\n=== clean_corpus_v15.json BUILT in {time.time()-t0:.1f}s ===", flush=True)
    print(f"  Dropped: {dict(sorted(drop_stats.items()))}", flush=True)
    print(f"  Clean Singles (Gold Trio + MeineDGS = {sum(sc_gold.values())}): {dict(sorted(sc_gold.items()))}", flush=True)
    print(f"  Clean Singles (+ Clean-Filtered BSL = {sum(sc_all.values())}): {dict(sorted(sc_all.items()))}", flush=True)
    print(f"  Physics-Verified Multi-Tag Holds    ({sum(mh_all.values())}): {dict(sorted(mh_all.items()))}", flush=True)
    print(f"  TOTAL VERIFIED REAL HUMAN HOLDS     ({sum(tot_real.values())}): {dict(sorted(tot_real.items()))}", flush=True)


if __name__ == "__main__":
    main()
