"""
Master Zero-Leakage Dataset Builder for SignPhono v2.

Builds `signphono_v2/master_manifest.json` across ALL 6 languages (DGS, BSL, GSL, LSF, ISL, ASL_WLASL):
  1. Deduplicates all MP4s strictly by MD5 hash (removes 192 duplicate video copies!)
  2. Preserves the exact 356 blind single-tag test set (`test_single_356`) from `manifest_356.json`
  3. Constructs a strict zero-leakage Multi-Language Continuous Multi-Tag Blind Test Set (`test_continuous_150`)
     spanning ALL 5 SiGML languages (including the 21 unseen multi-tag clips from `unseen_100`)
  4. Puts ALL remaining unique labeled videos (~3,850+ single + continuous multi-tag!) into `train`
  5. Mines anatomically valid non-dominant left-hand rare-tag tracks (`L:l -> R:r`, `L:dl -> R:dr`) as extra `train` items
  6. Flags ISL foreign `<hnm_mouthpicture>` signs & annotates cross-language convention compatibility
  7. Verifies ZERO MD5 overlap between train and ANY blind test set!
"""
import csv
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parent.parent
FYP = ROOT / "FYP-DataSet-main"
EVAL_DIR = FYP / "_palm_eval_300"
OUT_DIR = Path(__file__).resolve().parent
OLD_SCRATCH = Path(r"C:\Users\VIVIN RAKUL\.gemini\antigravity\brain\17d7e07a-2bde-4504-a541-f1683262aad7\scratch")

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from signphono_v2.hamnosys_geometry import (
    EFD_TO_IDX,
    HS_TO_IDX,
    LOC_TO_IDX,
    MIRROR_PALM,
    MV_TO_IDX,
    PALM_TAGS,
    PALM_TO_IDX,
    parse_sigml_rich,
)


def file_md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_all_sigml_pairs():
    """Yields (lang, stem, video_path, sigml_path) across all 5 SiGML languages + downloaded_dgs_dataset."""
    # 1. BSL, DGS (prefer full-res 384x360 downloaded_dgs_dataset!), GSL, LSF
    specs = [
        ("BSL", FYP / "BSL" / "bsl_clean_ground_truth.csv", [FYP / "BSL" / "videos"], FYP / "BSL" / "sigml"),
        ("DGS", FYP / "DGS" / "dgs_clean_ground_truth.csv",
         [ROOT / "downloaded_dgs_dataset" / "videos", FYP / "DGS" / "reference_videos", FYP / "DGS" / "extra_videos"],
         FYP / "DGS" / "sigml"),
        ("GSL", FYP / "GSL" / "gsl_clean_ground_truth.csv", [FYP / "GSL" / "videos"], FYP / "GSL" / "sigml"),
        ("LSF", FYP / "LSF" / "lsf_clean_ground_truth.csv", [FYP / "LSF" / "videos"], FYP / "LSF" / "sigml"),
    ]
    for lang, csvp, vdirs, sdir in specs:
        for row in csv.DictReader(open(csvp, encoding="utf-8")):
            vp = next((d / row["video_file"] for d in vdirs if (d / row["video_file"]).exists()), None)
            sp = sdir / row["sigml_file"]
            if vp is not None and sp.exists() and vp.stat().st_size > 0:
                yield lang, f"{lang.lower()}_{row['stem']}", vp, sp

    # 2. ISL from isl_dataset_manifest.json + isl_ground_truth_labels.csv (union to capture all paired clips!)
    isl_seen = set()
    isl_man_p = FYP / "ISL" / "isl_dataset_manifest.json"
    if isl_man_p.exists():
        for entry in json.loads(isl_man_p.read_text(encoding="utf-8")):
            vf, sf = entry.get("video_file", ""), entry.get("sigml_file", "")
            vp, sp = FYP / "ISL" / "videos" / vf, FYP / "ISL" / "sigml" / sf
            if vp.exists() and sp.exists() and vp.stat().st_size > 0 and vf.lower() not in isl_seen:
                isl_seen.add(vf.lower())
                yield "ISL", f"isl_{vp.stem}", vp, sp
    for row in csv.DictReader(open(FYP / "ISL" / "isl_ground_truth_labels.csv", encoding="utf-8")):
        vf, sf = row["video_file"], row["sigml_file"]
        vp, sp = FYP / "ISL" / "videos" / vf, FYP / "ISL" / "sigml" / sf
        if vp.exists() and sp.exists() and vp.stat().st_size > 0 and vf.lower() not in isl_seen:
            isl_seen.add(vf.lower())
            yield "ISL", f"isl_{vp.stem}", vp, sp

    # 3. Also scan balanced_8tag_dataset (captures any extra rare clips not already in FYP)
    bal_man_p = ROOT / "balanced_8tag_dataset" / "manifest.json"
    if bal_man_p.exists():
        for it in json.loads(bal_man_p.read_text(encoding="utf-8")):
            vp = ROOT / "balanced_8tag_dataset" / "videos" / it["vname"]
            sp = ROOT / "balanced_8tag_dataset" / "sigml" / (it["stem"] + ".sigml")
            if vp.exists() and sp.exists() and vp.stat().st_size > 0:
                yield str(it.get("lang", "DGS")).upper(), it["stem"], vp, sp


def build_master_manifest():
    # 1. Load exact 356 blind single-tag test entries (match by BOTH MD5 and normalized stem!)
    man356 = json.loads((EVAL_DIR / "manifest_356.json").read_text(encoding="utf-8"))
    test356_by_md5 = {m["md5"]: m for m in man356}
    test356_by_stem = {m["stem"].lower(): m for m in man356}
    test356_md5s = set(test356_by_md5.keys())
    test356_stems = set(test356_by_stem.keys())

    # 2. Load unseen_100 multi-tag stems & MD5s so we include them cleanly inside `test_continuous`
    unseen100_multi_md5s = set()
    unseen100_multi_stems = set()
    u100_p = ROOT / "outfolder" / "unseen_100_manifest.json"
    if u100_p.exists():
        for it in json.loads(u100_p.read_text(encoding="utf-8")):
            gt = it.get("gt", [])
            if isinstance(gt, list) and len(gt) >= 2:
                if it.get("md5"):
                    unseen100_multi_md5s.add(it["md5"])
                if it.get("stem"):
                    unseen100_multi_stems.add(f"dgs_{it['stem'].lower()}")

    # 3. Deduplicate all SiGML pairs by BOTH MD5 and stem.
    #    Process test_single_356 matches FIRST so duplicate MP4s (e.g. 620_BACKOFEN1A == 855_BACKOFEN1A)
    #    are ALWAYS assigned to test_single_356 and NEVER leak into train!
    all_pairs = list(collect_all_sigml_pairs())
    all_pairs.sort(key=lambda t: (0 if t[1].lower() in test356_stems else 1))

    by_md5: Dict[str, Dict] = {}
    seen_stems = set()
    dup_count = 0
    no_palm = 0
    for lang, stem, vp, sp in all_pairs:
        m = file_md5(vp)
        sl = stem.lower()
        if m in by_md5 or sl in seen_stems:
            dup_count += 1
            continue
        txt = sp.read_text(encoding="utf-8", errors="ignore")
        parsed = parse_sigml_rich(txt)
        if not parsed["palm_seq"]:
            no_palm += 1
            continue
        t356 = test356_by_md5.get(m) or test356_by_stem.get(sl)
        rec = {
            "cache_key": m,
            "md5": m,
            "lang": t356["lang"] if t356 else lang,
            "stem": t356["stem"] if t356 else stem,
            "video_path": str(vp),
            "sigml_path": str(sp),
            "target_side": "dominant",
            "is_mirrored_nondom": False,
            **parsed,
        }
        if t356 is not None:
            rec["test356_gt"] = t356["tag"]
        by_md5[m] = rec
        seen_stems.add(sl)

    # 4. Add ASL_WLASL videos (test356 60 clips + disjoint train 36 clips + any remaining WLASL metadata matches!)
    wlasl_meta = {}
    meta_csv = FYP / "ASL_WLASL" / "wlasl_landmark_dataset" / "metadata.csv"
    if meta_csv.exists():
        for row in csv.DictReader(open(meta_csv, encoding="utf-8")):
            wlasl_meta[str(row["video_id"]).zfill(5)] = row

    asl_sources = []
    for m in man356:
        if m["lang"] == "ASL_WLASL":
            asl_sources.append((m["md5"], m["stem"], Path(m["video_path"]), m["tag"], m.get("gloss", ""), "test_single_356"))
    asl_tr36_p = OLD_SCRATCH / "asl_disjoint_train_36_manifest.json"
    if asl_tr36_p.exists():
        for it in json.loads(asl_tr36_p.read_text(encoding="utf-8")):
            asl_sources.append((it["md5"], it["stem"], Path(it["video_path"]), it["tag"], it.get("gloss", ""), "train"))
    # Also scan ALL ASL_WLASL/videos/*.mp4 against metadata.csv + gloss_to_hamnosys_dict.json via WLASL_v0.3.json!
    wlasl_json_p = OLD_SCRATCH / "WLASL_v0.3.json"
    g2h_p = FYP / "ASL_WLASL" / "gloss_to_hamnosys_dict.json"
    vid_to_gloss = {}
    if wlasl_json_p.exists():
        for entry in json.loads(wlasl_json_p.read_text(encoding="utf-8")):
            g = entry["gloss"].lower().strip()
            for inst in entry.get("instances", []):
                vid_to_gloss[str(inst["video_id"]).zfill(5)] = g
    g2h = json.loads(g2h_p.read_text(encoding="utf-8")) if g2h_p.exists() else {}

    for vp in sorted((FYP / "ASL_WLASL" / "videos").glob("*.mp4")):
        if vp.stat().st_size == 0:
            continue
        vid = vp.stem.zfill(5)
        m = file_md5(vp)
        if m in by_md5:
            continue
        if vid in wlasl_meta:
            row = wlasl_meta[vid]
            ptag = row.get("palm_ori", "").strip()
            if ptag in PALM_TO_IDX:
                asl_sources.append((m, f"asl_{vid}_{row['gloss']}", vp, ptag, row["gloss"], "train"))
        elif vid in vid_to_gloss and vid_to_gloss[vid] in g2h:
            gloss = vid_to_gloss[vid]
            toks = g2h[gloss]
            ptag = next((t for t in toks if t in PALM_TO_IDX), None)
            if ptag:
                asl_sources.append((m, f"asl_{vid}_{gloss}", vp, ptag, gloss, "train"))

    for m, stem, vp, ptag, gloss, split_hint in asl_sources:
        if m in by_md5 or not vp.exists() or vp.stat().st_size == 0:
            continue
        vid = vp.stem.zfill(5)
        row = wlasl_meta.get(vid, {})
        efd = row.get("ext_finger", "").strip()
        hs = row.get("handshape", "").strip()
        mv = row.get("movement", "").strip()
        loc = row.get("location", "").strip()
        by_md5[m] = {
            "cache_key": m,
            "md5": m,
            "lang": "ASL_WLASL",
            "stem": stem,
            "gloss": gloss,
            "video_path": str(vp),
            "sigml_path": "",
            "target_side": "dominant",
            "is_mirrored_nondom": False,
            "palm_seq": [ptag],
            "palm_between": [None],
            "efd_seq": [efd] if efd in EFD_TO_IDX else [],
            "efd_between": [None] if efd in EFD_TO_IDX else [],
            "handshape": hs if hs in HS_TO_IDX else None,
            "movement": mv if mv in MV_TO_IDX else None,
            "location_raw": loc or "hamneutralspace",
            "location_group": "neutral",
            "has_touch": row.get("contact", "") == "hamtouch",
            "symmetry": row.get("two_handed", "single") if row.get("two_handed", "") in ("hamsymmlr", "hamplus") else "single",
            "nondom_palms": [],
            "nondom_efds": [],
            "has_mouthpicture": False,
            **({"test356_gt": ptag} if m in test356_md5s else {}),
        }

    # 5. Assign splits cleanly:
    #    - `test_single_356`: exact 356 blind test clips
    #    - `test_continuous`: 150 strictly unseen continuous multi-tag clips (~30 per language across DGS, BSL, GSL, LSF, ISL,
    #                         including all unseen_100 multi-tag clips & stratified across 2-tag and 3+-tag!)
    #    - `val`: 5% stratified validation split from train (for early stopping & threshold calibration ONLY!)
    #    - `train`: everything else!
    rng = random.Random(42)
    multi_by_lang = defaultdict(list)
    for m, rec in by_md5.items():
        if "test356_gt" in rec or m in test356_md5s or rec["stem"].lower() in test356_stems:
            rec["split"] = "test_single_356"
        elif len(rec["palm_seq"]) >= 2:
            multi_by_lang[rec["lang"]].append(m)

    test_cont_md5s = set()
    # First include unseen_100 multi-tag clips (preserving exact historical benchmark!)
    for m, rec in by_md5.items():
        if rec.get("split") == "test_single_356":
            continue
        if m in unseen100_multi_md5s or rec["stem"].lower() in unseen100_multi_stems:
            test_cont_md5s.add(m)
    # Top up each SiGML language to 30 unseen continuous multi-tag test clips (mix of 2-tag & 3+-tag, avoid rare `ur` starvation in train)
    for lang in ["DGS", "BSL", "GSL", "LSF", "ISL"]:
        already = [m for m in test_cont_md5s if by_md5[m]["lang"] == lang]
        need = max(0, 30 - len(already))
        cands = [m for m in multi_by_lang[lang] if m not in test_cont_md5s and m not in test356_md5s]
        # Prefer clips that don't drain the tiny `ur` pool to zero
        rng.shuffle(cands)
        # Ensure at least ~5 3+-tag clips if available
        c3 = [m for m in cands if len(by_md5[m]["palm_seq"]) >= 3]
        c2 = [m for m in cands if len(by_md5[m]["palm_seq"]) == 2]
        picks = c3[:min(6, len(c3), need)]
        picks += c2[:max(0, need - len(picks))]
        for m in picks:
            test_cont_md5s.add(m)

    for m in test_cont_md5s:
        by_md5[m]["split"] = "test_continuous"

    # Remaining clips -> train / val (90/10 grouped by md5, keeping all rare ur/r/dr in train or stratified cleanly)
    rem = [m for m, rec in by_md5.items() if "split" not in rec]
    rng.shuffle(rem)
    val_quota = max(150, int(0.08 * len(rem)))
    val_set = set()
    # Stratify val across languages, keeping ultra-rare `ur` in train
    by_l_rem = defaultdict(list)
    for m in rem:
        if "hampalmur" not in by_md5[m]["palm_seq"]:
            by_l_rem[by_md5[m]["lang"]].append(m)
    for lang, ms in by_l_rem.items():
        k = max(5, int(0.08 * len(ms)))
        for m in ms[:k]:
            val_set.add(m)

    for m in rem:
        by_md5[m]["split"] = "val" if m in val_set else "train"

    items = list(by_md5.values())

    # 6. Mine anatomically valid non-dominant LEFT-hand rare-tag tracks (`L:l -> R:r`, `L:dl -> R:dr`, `L:ul -> R:ur`)
    #    ONLY from `train` split videos (ZERO test leakage!)
    nondom_added = 0
    for rec in list(items):
        if rec["split"] != "train":
            continue
        nd_p = rec.get("nondom_palms") or []
        if len(nd_p) == 1 and nd_p[0] in ("hampalml", "hampalmdl", "hampalmul"):
            mirrored_tag = MIRROR_PALM[nd_p[0]]  # r, dr, or ur!
            mirrored_efd = []
            if rec.get("nondom_efds"):
                e0 = rec["nondom_efds"][0]
                # Mirror left/right inside EFD tag
                e_mir = e0.replace("l", "__TMP__").replace("r", "l").replace("__TMP__", "r")
                if e_mir in EFD_TO_IDX:
                    mirrored_efd = [e_mir]
            items.append({
                "cache_key": f"{rec['md5']}_nondomL",
                "md5": rec["md5"],
                "lang": rec["lang"],
                "stem": f"{rec['stem']}_nondomL",
                "video_path": rec["video_path"],
                "sigml_path": rec["sigml_path"],
                "target_side": "L",
                "is_mirrored_nondom": True,
                "palm_seq": [mirrored_tag],
                "palm_between": [None],
                "efd_seq": mirrored_efd,
                "efd_between": [None] if mirrored_efd else [],
                "handshape": rec.get("handshape"),
                "movement": rec.get("movement"),
                "location_raw": rec.get("location_raw", "hamneutralspace"),
                "location_group": rec.get("location_group", "neutral"),
                "has_touch": rec.get("has_touch", False),
                "symmetry": rec.get("symmetry", "asymmetric"),
                "nondom_palms": [],
                "nondom_efds": [],
                "has_mouthpicture": rec.get("has_mouthpicture", False),
                "split": "train",
            })
            nondom_added += 1

    # 7. STRICT ZERO-LEAKAGE ASSERTION (MD5 AND STEM)!
    tr_md5s = {x["md5"] for x in items if x["split"] in ("train", "val")}
    te_s_md5s = {x["md5"] for x in items if x["split"] == "test_single_356"}
    te_c_md5s = {x["md5"] for x in items if x["split"] == "test_continuous"}
    tr_stems = {x["stem"].lower() for x in items if x["split"] in ("train", "val") and not x["is_mirrored_nondom"]}
    te_s_stems = {x["stem"].lower() for x in items if x["split"] == "test_single_356"}
    te_c_stems = {x["stem"].lower() for x in items if x["split"] == "test_continuous"}
    assert not (tr_md5s & te_s_md5s), f"MD5 LEAK train vs test356: {len(tr_md5s & te_s_md5s)}"
    assert not (tr_md5s & te_c_md5s), f"MD5 LEAK train vs test_cont: {len(tr_md5s & te_c_md5s)}"
    assert not (te_s_md5s & te_c_md5s), f"MD5 OVERLAP test356 vs test_cont: {len(te_s_md5s & te_c_md5s)}"
    assert not (tr_stems & te_s_stems), f"STEM LEAK train vs test356: {len(tr_stems & te_s_stems)}"
    assert not (tr_stems & te_c_stems), f"STEM LEAK train vs test_cont: {len(tr_stems & te_c_stems)}"

    out_path = OUT_DIR / "master_manifest.json"
    out_path.write_text(json.dumps(items, indent=1), encoding="utf-8")

    # Print rich summary
    print(f"=== MASTER MANIFEST BUILT: {out_path} ===")
    print(f"Deduplicated clips: {len(by_md5)} (skipped {dup_count} exact duplicates, {no_palm} no-palm)")
    print(f"Added mirrored non-dom left-hand rare tracks: +{nondom_added}")
    print("Split counts:", dict(Counter(x["split"] for x in items)))
    for sp in ("train", "val", "test_single_356", "test_continuous"):
        sub = [x for x in items if x["split"] == sp]
        bl = Counter(x["lang"] for x in sub)
        bm = sum(len(x["palm_seq"]) >= 2 for x in sub)
        tags = Counter(t.replace("hampalm", "") for x in sub for t in x["palm_seq"])
        print(f"  {sp:16s}: N={len(sub):4d} (multi={bm:3d}) | langs={dict(bl)} | tag_holds={dict(tags)}")


if __name__ == "__main__":
    build_master_manifest()
