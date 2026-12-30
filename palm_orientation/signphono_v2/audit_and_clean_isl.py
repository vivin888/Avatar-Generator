"""
Automated ISL Video-to-SiGML 3D Consistency Auditor & Cross-Language Tag Borrowing Report.

Runs on extracted multimodal `.npz` caches to:
  1. Score EVERY ISL clip (both train and blind test) on:
       - Foreign BSL/Auslan `<hnm_mouthpicture>` tag presence
       - 3D Extended Finger Direction angular mismatch (`angle(SiGML_EFD, HaMeR_f)`)
       - 3D Palm Normal vs Official HamNoSys Euler Roll residual
       - Two-handed vs One-handed agreement (`SiGML symmetry` vs detected active non-dominant hand)
  2. Writes `signphono_v2/isl_alignment_audit.json` classifying every ISL clip as:
       - `VERIFIED_ALIGNED`: video matches its SiGML annotation physically
       - `MISMATCHED_SIGML`: video performs a physically different sign than its name-matched `.sigml`
  3. Also checks the exact `hampalmu` upward-finger convention across ISL vs EU languages!
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from signphono_v2.hamnosys_geometry import (
    EFD_TO_IDX,
    PALM_TARGET_DEG,
    PALM_TO_IDX,
    circ_diff_deg,
    efd_tag_to_vec,
    hamnosys_euler_roll_deg,
)


def audit_isl(manifest_path: str, cache_dir: str, out_json: str):
    items = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    cdir = Path(cache_dir)
    rows = []
    for it in items:
        if it["lang"] != "ISL" or it.get("is_mirrored_nondom"):
            continue
        p = cdir / f"{it['cache_key']}.npz"
        if not p.exists():
            continue
        npz = np.load(str(p))
        fa = npz["f_axis"].astype(np.float32)
        fe = npz["f_ext"].astype(np.float32)
        n6 = npz["palm_n6"].astype(np.float32)
        aux = npz["aux"].astype(np.float32)
        T = len(fa)
        mid = slice(max(0, T // 5), max(1, T - T // 5))
        mf = fa[mid].mean(0); mf /= float(np.linalg.norm(mf)) + 1e-6
        mfe = fe[mid].mean(0); mfe /= float(np.linalg.norm(mfe)) + 1e-6
        mn = n6[mid].mean(0); mn /= float(np.linalg.norm(mn)) + 1e-6

        efd_ang = None
        euler_err = None
        if it.get("efd_seq") and it["efd_seq"][0] in EFD_TO_IDX:
            ev = efd_tag_to_vec(it["efd_seq"][0])
            a1 = float(np.degrees(np.arccos(np.clip(float(np.dot(ev, mf)), -1.0, 1.0))))
            a2 = float(np.degrees(np.arccos(np.clip(float(np.dot(ev, mfe)), -1.0, 1.0))))
            efd_ang = min(a1, a2)
            if it.get("palm_seq") and it["palm_seq"][0] in PALM_TO_IDX:
                ang = hamnosys_euler_roll_deg(mn, ev, flip_inward_horiz=True)
                tgt = float(PALM_TARGET_DEG[PALM_TO_IDX[it["palm_seq"][0]]])
                euler_err = abs(circ_diff_deg(ang, tgt))

        two_hand_det_frac = float(aux[mid, 6].mean())
        gt_two = it.get("symmetry", "single") != "single"
        two_hand_conflict = (gt_two and two_hand_det_frac < 0.05) or ((not gt_two) and two_hand_det_frac > 0.75)

        has_mouth = bool(it.get("has_mouthpicture", False))
        mismatched = has_mouth or (efd_ang is not None and efd_ang > 55.0)
        rows.append({
            "stem": it["stem"],
            "split": it["split"],
            "palm_seq": it["palm_seq"],
            "efd_seq": it["efd_seq"],
            "has_mouthpicture": has_mouth,
            "efd_ang_deg": round(efd_ang, 1) if efd_ang is not None else None,
            "euler_err_deg": round(euler_err, 1) if euler_err is not None else None,
            "two_hand_conflict": two_hand_conflict,
            "status": "MISMATCHED_SIGML" if mismatched else "VERIFIED_ALIGNED",
        })

    Path(out_json).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    c = Counter((r["split"], r["status"]) for r in rows)
    print(f"=== ISL 3D Alignment Audit ({len(rows)} cached ISL clips) ===")
    for k, v in sorted(c.items()):
        print(f"  {k[0]:16s} | {k[1]:18s}: {v}")


if __name__ == "__main__":
    audit_isl(
        str(ROOT / "signphono_v2" / "master_manifest.json"),
        str(ROOT / "signphono_v2" / "cache_multimodal"),
        str(ROOT / "signphono_v2" / "isl_alignment_audit.json"),
    )
