"""
Official HamNoSys 4.0 / CWASA 3D Geometry, SiGML Continuous Parser, and Differentiable PyTorch Euler Layer.

Key mathematical fix over legacy `roll_angle(..., ref='cardinal')`:
  In HamNoSys 4.0 (Hanke 2004 / JASigning), palm orientation (`hampalm*`) is defined in the
  discrete Euler Yaw-then-Pitch frame of the extended finger direction (`hamextfinger*`):
    - Non-vertical EFD `f`: u_ax = proj_orth([0,-1,0], f), l_ax = cross(u_ax, f)
    - Vertical North Pole `u` ([0,-1,0]): u_ax = [0,0,+1] (inward), l_ax = [+1,0,0] (signer's left)
    - Vertical South Pole `d` ([0,+1,0]): u_ax = [0,0,-1] (outward), l_ax = [+1,0,0] (signer's left)
    - Horizontal inward EFD (`i`, `il`, `ir`: f_z > 0.25 and |f_y| < 0.35): 180-deg inversion
"""
import math
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

PALM_TAGS: List[str] = [
    "hampalml",   # 0 deg
    "hampalmul",  # +45 deg
    "hampalmu",   # +90 deg
    "hampalmur",  # +135 deg
    "hampalmr",   # 180 / -180 deg
    "hampalmdr",  # -135 deg
    "hampalmd",   # -90 deg
    "hampalmdl",  # -45 deg
]
PALM_TO_IDX: Dict[str, int] = {t: i for i, t in enumerate(PALM_TAGS)}
PALM_TARGET_DEG = np.array([0.0, 45.0, 90.0, 135.0, 180.0, -135.0, -90.0, -45.0], dtype=np.float32)

MIRROR_PALM: Dict[str, str] = {
    "hampalml": "hampalmr", "hampalmr": "hampalml",
    "hampalmul": "hampalmur", "hampalmur": "hampalmul",
    "hampalmdl": "hampalmdr", "hampalmdr": "hampalmdl",
    "hampalmu": "hampalmu", "hampalmd": "hampalmd",
}

EFD_TAGS: List[str] = [
    "hamextfingeru", "hamextfingerd", "hamextfingerl", "hamextfingerr",
    "hamextfingerul", "hamextfingerur", "hamextfingerdl", "hamextfingerdr",
    "hamextfingero", "hamextfingeri", "hamextfingerol", "hamextfingeror",
    "hamextfingeruo", "hamextfingerdo", "hamextfingerui", "hamextfingerdi",
    "hamextfingeril", "hamextfingerir",
]
EFD_TO_IDX: Dict[str, int] = {t: i for i, t in enumerate(EFD_TAGS)}

HANDSHAPE_TAGS: List[str] = [
    "hamcee12", "hamceeall", "hamceeopen", "hamfinger2", "hamfinger23",
    "hamfinger2345", "hamfinger23spread", "hamfist", "hamflathand",
    "hampinch12", "hampinch12open", "hampinchall",
]
HS_TO_IDX: Dict[str, int] = {t: i for i, t in enumerate(HANDSHAPE_TAGS)}

MOVEMENT_TAGS: List[str] = [
    "hamcircleil", "hamcircleir", "hamcircleol", "hamcircleo", "hamcircleu", "hamcircled",
    "hammoved", "hammovedi", "hammovedl", "hammovedo", "hammovedr",
    "hammovei", "hammovel", "hammoveo", "hammover",
    "hammoveu", "hammoveui", "hammoveul", "hammoveuo", "hammoveur",
    "hamnomotion", "hamwavy", "hamtwisting", "hamnodding",
]
MV_TO_IDX: Dict[str, int] = {t: i for i, t in enumerate(MOVEMENT_TAGS)}

LOCATION_GROUPS: Dict[str, str] = {
    "hamheadtop": "head", "hamhead": "head", "hamforehead": "head",
    "hameyes": "face", "hamnose": "face", "hamcheek": "face", "hamear": "face", "hamearlob": "face",
    "hamlips": "mouth_chin", "hamchin": "mouth_chin", "hamunderchin": "mouth_chin", "hamteeth": "mouth_chin",
    "hamneck": "neck_shoulder", "hamshoulders": "neck_shoulder", "hamshouldertop": "neck_shoulder",
    "hamchest": "chest", "hamstomach": "stomach", "hambelowstomach": "stomach",
    "hamneutralspace": "neutral",
    "hampalm": "hand", "hamhandback": "hand", "hamfingerside": "hand", "hamthumbside": "hand",
    "hampinkyside": "hand", "hamwristback": "hand", "hamlowerarm": "hand", "hamupperarm": "hand",
    "hamfingertip": "hand", "hamfingerpad": "hand",
}
LOC_CLASSES: List[str] = ["head", "face", "mouth_chin", "neck_shoulder", "chest", "stomach", "neutral", "hand"]
LOC_TO_IDX: Dict[str, int] = {c: i for i, c in enumerate(LOC_CLASSES)}

_DIR_BASIS = {
    "u": np.array([0.0, -1.0, 0.0], dtype=np.float32),
    "d": np.array([0.0, 1.0, 0.0], dtype=np.float32),
    "o": np.array([0.0, 0.0, -1.0], dtype=np.float32),
    "i": np.array([0.0, 0.0, 1.0], dtype=np.float32),
    "l": np.array([1.0, 0.0, 0.0], dtype=np.float32),
    "r": np.array([-1.0, 0.0, 0.0], dtype=np.float32),
}


def efd_tag_to_vec(tag: str) -> np.ndarray:
    """Converts `hamextfinger*` tag (e.g. 'hamextfingerul') to canonical unit 3D vector in camera coords."""
    short = tag.replace("hamextfinger", "")
    v = np.zeros(3, dtype=np.float32)
    for ch in short:
        if ch in _DIR_BASIS:
            v += _DIR_BASIS[ch]
    nrm = float(np.linalg.norm(v))
    return v / nrm if nrm > 1e-6 else np.array([0.0, 0.0, -1.0], dtype=np.float32)


def hamnosys_euler_basis(f: np.ndarray, flip_inward_horiz: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns orthonormal `(u_ax, l_ax)` in camera coordinates (+x=signer_left, -y=up, -z=outward)
    representing `hampalmu` (+90 deg) and `hampalml` (0 deg) for extended finger axis `f`.
    """
    f = np.asarray(f, dtype=np.float32)
    f = f / (float(np.linalg.norm(f)) + 1e-8)
    horiz = float(np.hypot(f[0], f[2]))
    if horiz < 1e-3:
        u_ax = np.array([0.0, 0.0, 1.0 if f[1] < 0 else -1.0], dtype=np.float32)
        l_ax = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        up = np.array([0.0, -1.0, 0.0], dtype=np.float32)
        u_ax = up - float(np.dot(up, f)) * f
        u_ax = u_ax / (float(np.linalg.norm(u_ax)) + 1e-8)
        l_ax = np.cross(u_ax, f)
        l_ax = l_ax / (float(np.linalg.norm(l_ax)) + 1e-8)
        if flip_inward_horiz and f[2] > 0.25 and abs(f[1]) < 0.35:
            u_ax = -u_ax
            l_ax = -l_ax
    return u_ax, l_ax


def hamnosys_euler_basis_safe(f: np.ndarray, flip_inward_horiz: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """
    Gimbal-safe smooth HamNoSys 4.0 Euler basis eliminating the 0.057-deg vertical-pole singularity:
    smoothly transitions to the canonical vertical pole frame over |f_y| in [0.68, 0.92].
    """
    f = np.asarray(f, dtype=np.float32)
    f = f / (float(np.linalg.norm(f)) + 1e-8)
    u_pole_raw = np.array([0.0, 0.0, 1.0 if f[1] < 0 else -1.0], dtype=np.float32)
    u_pole = u_pole_raw - float(np.dot(u_pole_raw, f)) * f
    pn = float(np.linalg.norm(u_pole))
    u_pole = u_pole / pn if pn > 1e-5 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
    l_pole = np.cross(u_pole, f)
    l_pole = l_pole / (float(np.linalg.norm(l_pole)) + 1e-8)

    horiz = float(np.hypot(f[0], f[2]))
    if horiz < 0.12:
        return u_pole, l_pole

    up = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    u_std = up - float(np.dot(up, f)) * f
    u_std = u_std / (float(np.linalg.norm(u_std)) + 1e-8)
    l_std = np.cross(u_std, f)
    l_std = l_std / (float(np.linalg.norm(l_std)) + 1e-8)
    if flip_inward_horiz and f[2] > 0.25 and abs(f[1]) < 0.35:
        u_std = -u_std
        l_std = -l_std

    ay = abs(float(f[1]))
    if ay > 0.68:
        w = min(1.0, (ay - 0.68) / 0.24)
        if float(np.dot(u_std, u_pole)) < 0.0:
            u_ax = u_pole if w >= 0.45 else u_std
        else:
            u_ax = (1.0 - w) * u_std + w * u_pole
            u_ax = u_ax / (float(np.linalg.norm(u_ax)) + 1e-8)
        l_ax = np.cross(u_ax, f)
        l_ax = l_ax / (float(np.linalg.norm(l_ax)) + 1e-8)
        return u_ax, l_ax
    return u_std, l_std


def build_all_efd_bases() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precomputes (18, 3) unit EFD vectors and their exact HamNoSys Euler `(u_ax, l_ax)` frames."""
    f_vecs, u_axes, l_axes = [], [], []
    for tag in EFD_TAGS:
        fv = efd_tag_to_vec(tag)
        ua, la = hamnosys_euler_basis(fv, flip_inward_horiz=True)
        f_vecs.append(fv)
        u_axes.append(ua)
        l_axes.append(la)
    return np.stack(f_vecs), np.stack(u_axes), np.stack(l_axes)


_EFD_FVECS_CACHE, _EFD_UAX_CACHE, _EFD_LAX_CACHE = build_all_efd_bases()


def hamnosys_euler_roll_deg(n: np.ndarray, f: np.ndarray, flip_inward_horiz: bool = True) -> float:
    """Computes exact HamNoSys 4.0 palm roll angle (deg in [-180, 180)) around finger vector `f`."""
    u_ax, l_ax = hamnosys_euler_basis(f, flip_inward_horiz=flip_inward_horiz)
    return float(np.degrees(np.arctan2(float(np.dot(n, u_ax)), float(np.dot(n, l_ax)))))


def hamnosys_euler_roll_safe_deg(n: np.ndarray, f: np.ndarray, flip_inward_horiz: bool = True) -> float:
    """Gimbal-safe palm roll angle (deg) around measured finger vector `f`."""
    u_ax, l_ax = hamnosys_euler_basis_safe(f, flip_inward_horiz=flip_inward_horiz)
    return float(np.degrees(np.arctan2(float(np.dot(n, u_ax)), float(np.dot(n, l_ax)))))


def hamnosys_soft_efd_roll_deg(n: np.ndarray, efd_probs: np.ndarray) -> float:
    """Computes gimbal-free Soft-EFD marginalized HamNoSys 4.0 roll angle (deg) using 18-class EFD probs."""
    n = np.asarray(n, dtype=np.float32)
    n = n / (float(np.linalg.norm(n)) + 1e-8)
    nu = _EFD_UAX_CACHE @ n
    nl = _EFD_LAX_CACHE @ n
    r = np.sqrt(nu * nu + nl * nl + 1e-8)
    sa = float(np.dot(efd_probs, nu / r))
    ca = float(np.dot(efd_probs, nl / r))
    return float(np.degrees(np.arctan2(sa, ca)))


def hamnosys_soft18_from_f_deg(n: np.ndarray, f: np.ndarray, temp: float = 10.0) -> Tuple[float, np.ndarray]:
    """Soft-18 EFD cosine-weighted roll angle & 8-class von Mises directly from measured `(n, f)`."""
    n = np.asarray(n, dtype=np.float32); n = n / (float(np.linalg.norm(n)) + 1e-8)
    f = np.asarray(f, dtype=np.float32); f = f / (float(np.linalg.norm(f)) + 1e-8)
    dots = _EFD_FVECS_CACHE @ f
    ex = np.exp(temp * (dots - float(dots.max())))
    w = ex / (float(ex.sum()) + 1e-12)
    nu = _EFD_UAX_CACHE @ n
    nl = _EFD_LAX_CACHE @ n
    r = np.sqrt(nu * nu + nl * nl + 1e-8)
    sa, ca = nu / r, nl / r
    tgt = np.radians(PALM_TARGET_DEG)
    cd = ca[:, None] * np.cos(tgt)[None, :] + sa[:, None] * np.sin(tgt)[None, :]
    ev = np.exp(5.5 * (cd - cd.max(axis=-1, keepdims=True)))
    vm = w @ (ev / (ev.sum(axis=-1, keepdims=True) + 1e-12))
    ang = float(np.degrees(np.arctan2(float(w @ sa), float(w @ ca))))
    return ang, vm.astype(np.float32)


def so3_geodesic_euler_delta_deg(n1: np.ndarray, p_efd1: np.ndarray, n2: np.ndarray, p_efd2: np.ndarray) -> float:
    """
    Gimbal-free inter-hold palm roll change Δθ (deg in [-180, 180)) computed in the shared
    predicted Soft-EFD frame `0.5 * (p_efd1 + p_efd2)` (eliminates vertical-pole & inward cliffs!).
    """
    p_mid = 0.5 * (np.asarray(p_efd1, dtype=np.float32) + np.asarray(p_efd2, dtype=np.float32))
    p_mid = p_mid / (float(p_mid.sum()) + 1e-12)
    a1 = hamnosys_soft_efd_roll_deg(n1, p_mid)
    a2 = hamnosys_soft_efd_roll_deg(n2, p_mid)
    return circ_diff_deg(a2, a1)


def rodrigues_rotmat(axis: np.ndarray, deg: float) -> np.ndarray:
    """Exact 3x3 SO(3) Rodrigues rotation matrix rotating by `deg` degrees around unit `axis`."""
    k = np.asarray(axis, dtype=np.float64)
    k = k / (float(np.linalg.norm(k)) + 1e-12)
    th = float(np.radians(deg))
    c, s = float(np.cos(th)), float(np.sin(th))
    K = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]], dtype=np.float64)
    R = np.eye(3, dtype=np.float64) + s * K + (1.0 - c) * (K @ K)
    return R.astype(np.float32)


def rot6d_to_rotmat(r6: np.ndarray) -> np.ndarray:
    """Converts 6D continuous rotation representation [col0, col1] -> orthonormal 3x3 SO(3) matrix."""
    a1 = np.asarray(r6[:3], dtype=np.float64)
    a2 = np.asarray(r6[3:6], dtype=np.float64)
    b1 = a1 / (float(np.linalg.norm(a1)) + 1e-12)
    b2 = a2 - float(np.dot(b1, a2)) * b1
    b2 = b2 / (float(np.linalg.norm(b2)) + 1e-12)
    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=1).astype(np.float32)


def rotmat_to_rot6d(R: np.ndarray) -> np.ndarray:
    return np.concatenate([R[:, 0], R[:, 1]], axis=-1).astype(np.float32)


def so3_axial_roll_clip(d: Dict[str, np.ndarray], delta_deg: float) -> Dict[str, np.ndarray]:
    """
    Applies a physically exact SO(3) axial-roll rotation by `delta_deg` around each frame's
    finger axis `f_axis` to palm normals, 3D keypoints (wrist-centered), and MANO global_orient.
    In HamNoSys coordinates, rotating `n` by `+delta_deg` around `+f` rotates palm tag by `+delta_deg`
    (counter-clockwise from l=0 -> ul=+45 -> u=+90 -> ur=+135 -> r=180 -> dr=-135 -> d=-90 -> dl=-45).
    """
    out = {k: v.copy() for k, v in d.items()}
    T = len(d["palm_n6"])
    n6 = d["palm_n6"].astype(np.float32)
    n5 = d["palm_n5"].astype(np.float32)
    fa = d["f_axis"].astype(np.float32)
    fe = d["f_ext"].astype(np.float32)
    kps = d["kps_3d"].astype(np.float32)
    go6 = d["global_rot6"].astype(np.float32)

    n6_new = np.empty_like(n6)
    n5_new = np.empty_like(n5)
    fe_new = np.empty_like(fe)
    kps_new = np.empty_like(kps)
    go6_new = np.empty_like(go6)

    for t in range(T):
        f_t = fa[t]
        # Right-hand rule: l_ax = u_ax x f_t => l_ax x u_ax = +f_t (unchanged when both u_ax,l_ax flip!)
        # So rotating around +f_t by +delta_deg maps l (0) -> ul (+45) -> u (+90) -> ur (+135) -> r (180)!
        R = rodrigues_rotmat(f_t, delta_deg)
        n6_new[t] = R @ n6[t]
        n6_new[t] /= float(np.linalg.norm(n6_new[t])) + 1e-8
        n5_new[t] = R @ n5[t]
        n5_new[t] /= float(np.linalg.norm(n5_new[t])) + 1e-8
        fe_new[t] = R @ fe[t]
        fe_new[t] /= float(np.linalg.norm(fe_new[t])) + 1e-8
        w0 = kps[t, 0:1]
        kps_new[t] = ((kps[t] - w0) @ R.T) + w0
        Rg = rot6d_to_rotmat(go6[t])
        go6_new[t] = rotmat_to_rot6d(R @ Rg)

    out["palm_n6"] = n6_new
    out["palm_n5"] = n5_new
    out["f_ext"] = fe_new
    out["kps_3d"] = kps_new
    out["global_rot6"] = go6_new
    if "aux" in out and out["aux"].shape[1] >= 3:
        # Keep 2D facing cue consistent with rotated 3D palm normal (-z points toward camera)
        out["aux"] = out["aux"].astype(np.float32).copy()
        out["aux"][:, 2] = -n6_new[:, 2]
    return out


def circ_diff_deg(a: float, b: float) -> float:
    return float((a - b + 180.0) % 360.0 - 180.0)


def tag_circular_dist(a: str, b: str) -> int:
    if a not in PALM_TO_IDX or b not in PALM_TO_IDX:
        return 99
    d = abs(PALM_TO_IDX[a] - PALM_TO_IDX[b])
    return min(d, 8 - d)


def compute_palm_normal_svd(kps_3d: np.ndarray, is_right: bool = True, use_5pt: bool = False) -> np.ndarray:
    """Computes unit palm surface normal via SVD across palm keypoints."""
    idx = [0, 5, 9, 13, 17] if use_5pt else [0, 1, 5, 9, 13, 17]
    pts = np.asarray(kps_3d, dtype=np.float32)[idx]
    shifted = pts - pts.mean(axis=0, keepdims=True)
    try:
        _, _, vh = np.linalg.svd(shifted)
        normal = vh[2].copy()
    except Exception:
        normal = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    u_tr = kps_3d[5] - kps_3d[17]
    v_lg = kps_3d[9] - kps_3d[0]
    n_ref = np.cross(u_tr, v_lg) if is_right else np.cross(v_lg, u_tr)
    if float(np.dot(normal, n_ref)) < 0.0:
        normal = -normal
    return normal / (float(np.linalg.norm(normal)) + 1e-8)


def parse_sigml_rich(sigml_text: str) -> Dict:
    """
    Comprehensive SiGML v2 parser extracting:
      - `palm_seq`: ordered dominant-hand palm tags (strictly consecutive-deduplicated; fixes <hambetween/> dup bug!)
      - `palm_between`: list aligned with `palm_seq` giving optional partner tag if `<hambetween/>`
      - `hold_efds`: list aligned 1-to-1 with `palm_seq` giving the active dominant EFD tag at EACH hold!
      - `efd_seq` / `efd_between`: ordered list of dominant-hand EFD tags
      - `repeat_mode`: 'none' | 'repeat_from_start' | 'repeat_several' | 'repeat_continue' | 'alternating'
      - `is_compound`: True if top-level `<hamplus/>` separates multi-part compound signs
      - `handshape`, `location_raw`, `location_group`, `movement`, `has_touch`, `symmetry`,
        `nondom_palms`, `nondom_efds`, `has_mouthpicture`
    Fixes two v1 bugs:
      1. `<hamparbegin> [motion] <hamplus> <hamreplace/> <hampalm*/> <hamparend>` simultaneous
         dominant-hand motion+replace blocks are kept in `dom_toks` instead of dropped into `nondom_toks`!
      2. Consecutive duplicate palm tags caused by differing `<hambetween/>` partners are collapsed cleanly.
    """
    toks = re.findall(r"<(ham[a-z0-9_]+)\s*/?>", sigml_text)

    # First pass: parse top-level <hamparbegin>...<hamplus>...<hamparend> blocks to distinguish
    # two-handed asymmetric blocks ([dom_hand] <hamplus> [nondom_hand]) from single-hand
    # simultaneous motion+replace blocks ([motion] <hamplus> [<hamreplace/> <hampalm*/>]).
    dom_toks: List[str] = []
    nondom_toks: List[str] = []
    is_compound = False

    def _is_hand_spec(t_list: List[str]) -> bool:
        return any(
            t in PALM_TO_IDX or t in HS_TO_IDX or t.startswith(("hamfinger", "hamfist", "hamflat", "hamcee", "hampinch"))
            for t in t_list
        )

    i = 0
    n_tok = len(toks)
    while i < n_tok:
        t = toks[i]
        if t == "hamparbegin":
            # Collect matching <hamparbegin>...<hamparend> block
            depth = 1
            j = i + 1
            parts: List[List[str]] = [[]]
            while j < n_tok and depth > 0:
                tj = toks[j]
                if tj == "hamparbegin":
                    depth += 1
                    parts[-1].append(tj)
                elif tj == "hamparend":
                    depth -= 1
                    if depth > 0:
                        parts[-1].append(tj)
                elif tj == "hamplus" and depth == 1:
                    parts.append([])
                else:
                    parts[-1].append(tj)
                j += 1
            if len(parts) >= 2:
                blk_a, blk_b = parts[0], [x for p in parts[1:] for x in p]
                b_has_rep_palm = ("hamreplace" in blk_b) and any(x in PALM_TO_IDX for x in blk_b)
                # Simultaneous motion + replace on dominant hand when blk_a has NO hand spec and blk_b has hamreplace+palm!
                if b_has_rep_palm and not _is_hand_spec(blk_a):
                    dom_toks.extend(blk_a)
                    dom_toks.extend(blk_b)
                else:
                    dom_toks.extend(blk_a)
                    nondom_toks.extend(blk_b)
            else:
                dom_toks.extend(parts[0])
            i = j
        elif t == "hamplus":
            is_compound = True
            dom_toks.append(t)
            i += 1
        elif t == "hamparend":
            i += 1
        else:
            dom_toks.append(t)
            i += 1

    # Extract ordered dominant palm sequence WITH aligned active EFD per hold!
    palm_seq: List[str] = []
    palm_between: List[Optional[str]] = []
    hold_efds: List[Optional[str]] = []
    efd_seq: List[str] = []
    efd_between: List[Optional[str]] = []
    cur_efd: Optional[str] = None

    i = 0
    while i < len(dom_toks):
        t = dom_toks[i]
        if t in EFD_TO_IDX:
            partner = None
            if i + 2 < len(dom_toks) and dom_toks[i + 1] == "hambetween" and dom_toks[i + 2] in EFD_TO_IDX:
                partner = dom_toks[i + 2]
                i += 3
            else:
                i += 1
            cur_efd = t
            if not efd_seq or efd_seq[-1] != t:
                efd_seq.append(t)
                efd_between.append(partner)
        elif t in PALM_TO_IDX:
            partner = None
            if i + 2 < len(dom_toks) and dom_toks[i + 1] == "hambetween" and dom_toks[i + 2] in PALM_TO_IDX:
                partner = dom_toks[i + 2]
                i += 3
            else:
                i += 1
            if not palm_seq or palm_seq[-1] != t:
                palm_seq.append(t)
                palm_between.append(partner)
                hold_efds.append(cur_efd)
            else:
                # Same primary palm tag consecutively: keep richer <hambetween/> partner & updated EFD
                if partner is not None and palm_between[-1] is None:
                    palm_between[-1] = partner
                if cur_efd is not None and hold_efds[-1] is None:
                    hold_efds[-1] = cur_efd
        else:
            i += 1

    # Backfill first hold_efd if EFD appeared right after palm tag in unusual SiGML ordering
    if efd_seq:
        for k_idx in range(len(hold_efds)):
            if hold_efds[k_idx] is None:
                hold_efds[k_idx] = efd_seq[min(k_idx, len(efd_seq) - 1)]

    # Detect repeat / alternating motion modifiers explicitly!
    tok_set = set(toks)
    if "hamalternatingmotion" in tok_set:
        repeat_mode = "alternating"
    elif "hamrepeatfromstartseveral" in tok_set:
        repeat_mode = "repeat_several"
    elif "hamrepeatfromstart" in tok_set:
        repeat_mode = "repeat_from_start"
    elif "hamrepeatcontinueseveral" in tok_set or "hamrepeatcontinue" in tok_set:
        repeat_mode = "repeat_continue"
    else:
        repeat_mode = "none"

    nondom_palms = [t for t in nondom_toks if t in PALM_TO_IDX]
    nondom_efds = [t for t in nondom_toks if t in EFD_TO_IDX]
    hs = next((t for t in dom_toks if t in HS_TO_IDX), None)
    mv = next((t for t in dom_toks if t in MV_TO_IDX), "hamnomotion" if "hamnomotion" in toks else None)
    raw_loc = next((t for t in dom_toks if t in LOCATION_GROUPS), "hamneutralspace")
    loc_grp = LOCATION_GROUPS.get(raw_loc, "neutral")
    has_touch = "hamtouch" in toks

    if "hamsymmlr" in toks[:4]:
        sym = "hamsymmlr"
    elif "hamsymmpar" in toks[:4]:
        sym = "hamsymmpar"
    elif nondom_toks:
        sym = "asymmetric"
    else:
        sym = "single"

    return {
        "palm_seq": palm_seq,
        "palm_between": palm_between,
        "hold_efds": hold_efds,
        "efd_seq": efd_seq,
        "efd_between": efd_between,
        "repeat_mode": repeat_mode,
        "is_compound": is_compound,
        "handshape": hs,
        "movement": mv,
        "location_raw": raw_loc,
        "location_group": loc_grp,
        "has_touch": has_touch,
        "symmetry": sym,
        "nondom_palms": nondom_palms,
        "nondom_efds": nondom_efds,
        "has_mouthpicture": "hnm_mouthpicture" in sigml_text,
    }


if nn is not None:
    class HamNoSysEulerLayer(nn.Module):
        """
        Differentiable Official HamNoSys 4.0 Euler Yaw-Pitch Geometry Layer.

        Given per-frame 3D palm normal `n` (B, T, 3) and predicted EFD probability distribution
        `efd_probs` (B, T, 18), computes:
          - Expected EFD-marginalized 8-class von Mises probabilities (B, T, 8)
          - Expected EFD-marginalized (sin, cos) of official HamNoSys Euler roll (B, T, 2)
          - Sharp top-1 EFD von Mises probabilities (B, T, 8)
        """

        def __init__(self, init_kappa: float = 5.0):
            super().__init__()
            f_vecs, u_axes, l_axes = build_all_efd_bases()
            self.register_buffer("f_vecs", torch.from_numpy(f_vecs))       # (18, 3)
            self.register_buffer("u_axes", torch.from_numpy(u_axes))       # (18, 3)
            self.register_buffer("l_axes", torch.from_numpy(l_axes))       # (18, 3)
            self.register_buffer("tgt_rad", torch.from_numpy(np.radians(PALM_TARGET_DEG)))  # (8,)
            self.log_kappa = nn.Parameter(torch.tensor(float(np.log(init_kappa))))
            self.class_bias_rad = nn.Parameter(torch.zeros(8))

        def forward(self, palm_n: torch.Tensor, efd_probs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            n_u = palm_n / (palm_n.norm(dim=-1, keepdim=True) + 1e-6)  # (B, T, 3)
            nu = torch.einsum("btd,ed->bte", n_u, self.u_axes)  # (B, T, 18) = sin component
            nl = torch.einsum("btd,ed->bte", n_u, self.l_axes)  # (B, T, 18) = cos component
            r = torch.sqrt(nu * nu + nl * nl + 1e-8)
            sin_a = nu / r
            cos_a = nl / r

            tgt = self.tgt_rad + 0.52 * torch.tanh(self.class_bias_rad)  # (8,)
            cos_t = torch.cos(tgt)  # (8,)
            sin_t = torch.sin(tgt)  # (8,)

            cos_diff = cos_a.unsqueeze(-1) * cos_t + sin_a.unsqueeze(-1) * sin_t
            kappa = torch.exp(self.log_kappa).clamp(1.0, 20.0)
            vm_per_efd = torch.softmax(kappa * cos_diff, dim=-1)  # (B, T, 18, 8)

            vm_soft = torch.einsum("bte,btec->btc", efd_probs, vm_per_efd)  # (B, T, 8)
            sharp_efd = torch.softmax(torch.log(efd_probs.clamp(min=1e-6)) * 3.0, dim=-1)
            vm_sharp = torch.einsum("bte,btec->btc", sharp_efd, vm_per_efd)  # (B, T, 8)

            exp_sin = (efd_probs * sin_a).sum(dim=-1, keepdim=True)
            exp_cos = (efd_probs * cos_a).sum(dim=-1, keepdim=True)

            euler_feats = torch.cat([vm_soft, exp_sin, exp_cos, vm_sharp], dim=-1)  # (B, T, 18)
            vm_logprobs = torch.log(vm_soft.clamp(min=1e-6))
            return euler_feats, vm_logprobs
else:
    HamNoSysEulerLayer = None


# ==================== v15 EXACT INWARD-EFD & EMPIRICAL-CENTER GEOMETRY ====================
# Empirical circular mean palm roll angles (deg) measured strictly on clean DGS+GSL+LSF+MeineDGS train:
# Real human signers comfortably supinate to +65.7° (u) and pronate to -71.4° (d) rather than ±90°.
PALM_EMPIRICAL_DEG = np.array([1.0, 39.2, 65.7, 130.0, -163.8, -117.1, -71.4, -47.9], dtype=np.float32)


def hamnosys_euler_basis_v15(f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    v15 Exact 3D HamNoSys 4.0 Euler frame (fixes inward EFD `ui`, `il`, `di`, `ir` 180-deg flip bug!):
    When fingers point inward (f_z > 0.25), `u_ax` STILL points upward (-y = hampalmu), while
    ONLY `l_ax = cross(u_ax, f)` reverses sign so `l_ax` stays pointing toward signer's left (+x).
    """
    f = np.asarray(f, dtype=np.float32)
    f = f / (float(np.linalg.norm(f)) + 1e-8)
    horiz = float(np.hypot(f[0], f[2]))
    if horiz < 1e-3:
        u_ax = np.array([0.0, 0.0, 1.0 if f[1] < 0 else -1.0], dtype=np.float32)
        l_ax = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    else:
        up = np.array([0.0, -1.0, 0.0], dtype=np.float32)
        u_ax = up - float(np.dot(up, f)) * f
        u_ax = u_ax / (float(np.linalg.norm(u_ax)) + 1e-8)
        l_ax = np.cross(u_ax, f)
        l_ax = l_ax / (float(np.linalg.norm(l_ax)) + 1e-8)
        if f[2] > 0.25:
            l_ax = -l_ax
    return u_ax, l_ax


def hamnosys_euler_basis_safe_v15(f: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Gimbal-safe smooth v15 HamNoSys 4.0 Euler basis with exact inward-EFD `flipL` fix."""
    f = np.asarray(f, dtype=np.float32)
    f = f / (float(np.linalg.norm(f)) + 1e-8)
    u_pole_raw = np.array([0.0, 0.0, 1.0 if f[1] < 0 else -1.0], dtype=np.float32)
    u_pole = u_pole_raw - float(np.dot(u_pole_raw, f)) * f
    pn = float(np.linalg.norm(u_pole))
    u_pole = u_pole / pn if pn > 1e-5 else np.array([0.0, 0.0, 1.0], dtype=np.float32)
    l_pole = np.cross(u_pole, f)
    l_pole = l_pole / (float(np.linalg.norm(l_pole)) + 1e-8)

    horiz = float(np.hypot(f[0], f[2]))
    if horiz < 0.12:
        return u_pole, l_pole

    up = np.array([0.0, -1.0, 0.0], dtype=np.float32)
    u_std = up - float(np.dot(up, f)) * f
    u_std = u_std / (float(np.linalg.norm(u_std)) + 1e-8)
    l_std = np.cross(u_std, f)
    l_std = l_std / (float(np.linalg.norm(l_std)) + 1e-8)
    if f[2] > 0.25:
        l_std = -l_std

    ay = abs(float(f[1]))
    if ay > 0.72:
        w = min(1.0, (ay - 0.72) / 0.22)
        if float(np.dot(u_std, u_pole)) < 0.0:
            u_ax = u_pole if w >= 0.45 else u_std
            l_ax = l_pole if w >= 0.45 else l_std
        else:
            u_ax = (1.0 - w) * u_std + w * u_pole
            u_ax = u_ax / (float(np.linalg.norm(u_ax)) + 1e-8)
            l_ax = (1.0 - w) * l_std + w * l_pole
            l_ax = l_ax - float(np.dot(l_ax, u_ax)) * u_ax
            ln = float(np.linalg.norm(l_ax))
            l_ax = l_ax / ln if ln > 1e-5 else np.cross(u_ax, f)
            l_ax = l_ax / (float(np.linalg.norm(l_ax)) + 1e-8)
        return u_ax, l_ax
    return u_std, l_std


def build_all_efd_bases_v15() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    f_vecs, u_axes, l_axes = [], [], []
    for tag in EFD_TAGS:
        fv = efd_tag_to_vec(tag)
        ua, la = hamnosys_euler_basis_v15(fv)
        f_vecs.append(fv)
        u_axes.append(ua)
        l_axes.append(la)
    return np.stack(f_vecs), np.stack(u_axes), np.stack(l_axes)


_EFD_FVECS_V15, _EFD_UAX_V15, _EFD_LAX_V15 = build_all_efd_bases_v15()


def hamnosys_euler_roll_v15_deg(n: np.ndarray, f: np.ndarray) -> float:
    u_ax, l_ax = hamnosys_euler_basis_v15(f)
    return float(np.degrees(np.arctan2(float(np.dot(n, u_ax)), float(np.dot(n, l_ax)))))


def hamnosys_euler_roll_safe_v15_deg(n: np.ndarray, f: np.ndarray) -> float:
    u_ax, l_ax = hamnosys_euler_basis_safe_v15(f)
    return float(np.degrees(np.arctan2(float(np.dot(n, u_ax)), float(np.dot(n, l_ax)))))


def hamnosys_soft_efd_roll_v15_deg(n: np.ndarray, efd_probs: np.ndarray) -> float:
    n = np.asarray(n, dtype=np.float32)
    n = n / (float(np.linalg.norm(n)) + 1e-8)
    nu = _EFD_UAX_V15 @ n
    nl = _EFD_LAX_V15 @ n
    r = np.sqrt(nu * nu + nl * nl + 1e-8)
    sa = float(np.dot(efd_probs, nu / r))
    ca = float(np.dot(efd_probs, nl / r))
    return float(np.degrees(np.arctan2(sa, ca)))


def hamnosys_soft18_from_f_v15_deg(n: np.ndarray, f: np.ndarray, temp: float = 10.0,
                                    empirical: bool = True) -> Tuple[float, np.ndarray]:
    n = np.asarray(n, dtype=np.float32); n = n / (float(np.linalg.norm(n)) + 1e-8)
    f = np.asarray(f, dtype=np.float32); f = f / (float(np.linalg.norm(f)) + 1e-8)
    dots = _EFD_FVECS_V15 @ f
    ex = np.exp(temp * (dots - float(dots.max())))
    w = ex / (float(ex.sum()) + 1e-12)
    nu = _EFD_UAX_V15 @ n
    nl = _EFD_LAX_V15 @ n
    r = np.sqrt(nu * nu + nl * nl + 1e-8)
    sa, ca = nu / r, nl / r
    tgt = np.radians(PALM_EMPIRICAL_DEG if empirical else PALM_TARGET_DEG)
    cd = ca[:, None] * np.cos(tgt)[None, :] + sa[:, None] * np.sin(tgt)[None, :]
    ev = np.exp(6.0 * (cd - cd.max(axis=-1, keepdims=True)))
    vm = w @ (ev / (ev.sum(axis=-1, keepdims=True) + 1e-12))
    ang = float(np.degrees(np.arctan2(float(w @ sa), float(w @ ca))))
    return ang, vm.astype(np.float32)


def soft_efd_euler_features_v15(palm_n: np.ndarray, efd_probs: np.ndarray, kappa: float = 6.0) -> Tuple[np.ndarray, np.ndarray]:
    """
    v15 Soft-EFD Euler features using fixed inward-EFD bases AND both official + empirical human centers!
    Returns `(feat_30, vm_emp_8)`.
    """
    n = np.asarray(palm_n, dtype=np.float32)
    n = n / (float(np.linalg.norm(n)) + 1e-8)
    nu = _EFD_UAX_V15 @ n
    nl = _EFD_LAX_V15 @ n
    r = np.sqrt(nu * nu + nl * nl + 1e-8)
    sa, ca = nu / r, nl / r

    def _vm(centers_deg, kap):
        tgt = np.radians(centers_deg)
        cd = ca[:, None] * np.cos(tgt)[None, :] + sa[:, None] * np.sin(tgt)[None, :]
        ev = np.exp(kap * (cd - cd.max(axis=-1, keepdims=True)))
        return ev / (ev.sum(axis=-1, keepdims=True) + 1e-12)

    vm_off_all = _vm(PALM_TARGET_DEG, kappa)
    vm_emp_all = _vm(PALM_EMPIRICAL_DEG, kappa + 1.0)
    vm_off = (efd_probs @ vm_off_all).astype(np.float32)
    vm_emp = (efd_probs @ vm_emp_all).astype(np.float32)

    p_sharp = np.exp(np.log(np.clip(efd_probs, 1e-6, 1.0)) * 3.0)
    p_sharp /= p_sharp.sum() + 1e-12
    vm_sharp = (p_sharp @ vm_emp_all).astype(np.float32)

    exp_s = float(efd_probs @ sa); exp_c = float(efd_probs @ ca)
    top_e = int(np.argmax(efd_probs))
    top_s, top_c = float(sa[top_e]), float(ca[top_e])
    ent_efd = float(-np.sum(efd_probs * np.log(np.clip(efd_probs, 1e-8, 1.0))))
    ang_emp = float(np.arctan2(exp_s, exp_c))
    # 8+8+8+6 = 30 dims
    feat = np.concatenate([
        vm_emp, vm_off, vm_sharp,
        np.array([exp_s, exp_c, top_s, top_c, ent_efd, math.sin(2 * ang_emp)], dtype=np.float32),
    ]).astype(np.float32)
    return feat, vm_emp


if nn is not None:
    import math as _math_v15
    class HamNoSysEulerLayerV15(nn.Module):
        """
        v15 Differentiable HamNoSys 4.0 Euler Layer:
          - Exact `flipL` inward-EFD bases (`ui`, `il`, `di` fixed!)
          - Initialized at empirical real-human palm angles (`PALM_EMPIRICAL_DEG`) with learnable offsets
          - Emits both soft-EFD empirical von Mises, official von Mises, sharp top-1 von Mises, and (sin, cos)
        """

        def __init__(self, init_kappa: float = 6.0):
            super().__init__()
            f_vecs, u_axes, l_axes = build_all_efd_bases_v15()
            self.register_buffer("f_vecs", torch.from_numpy(f_vecs))
            self.register_buffer("u_axes", torch.from_numpy(u_axes))
            self.register_buffer("l_axes", torch.from_numpy(l_axes))
            self.register_buffer("emp_rad", torch.from_numpy(np.radians(PALM_EMPIRICAL_DEG)))
            self.register_buffer("off_rad", torch.from_numpy(np.radians(PALM_TARGET_DEG)))
            self.log_kappa = nn.Parameter(torch.tensor(float(np.log(init_kappa))))
            self.class_bias_rad = nn.Parameter(torch.zeros(8))

        def forward(self, palm_n: torch.Tensor, efd_probs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            n_u = palm_n / (palm_n.norm(dim=-1, keepdim=True) + 1e-6)
            nu = torch.einsum("btd,ed->bte", n_u, self.u_axes)
            nl = torch.einsum("btd,ed->bte", n_u, self.l_axes)
            r = torch.sqrt(nu * nu + nl * nl + 1e-8)
            sin_a = nu / r
            cos_a = nl / r

            tgt = self.emp_rad + 0.35 * torch.tanh(self.class_bias_rad)
            cos_t = torch.cos(tgt); sin_t = torch.sin(tgt)
            kappa = torch.exp(self.log_kappa).clamp(1.5, 22.0)

            cd_emp = cos_a.unsqueeze(-1) * cos_t + sin_a.unsqueeze(-1) * sin_t
            vm_emp_e = torch.softmax(kappa * cd_emp, dim=-1)
            vm_soft = torch.einsum("bte,btec->btc", efd_probs, vm_emp_e)

            sharp_efd = torch.softmax(torch.log(efd_probs.clamp(min=1e-6)) * 3.0, dim=-1)
            vm_sharp = torch.einsum("bte,btec->btc", sharp_efd, vm_emp_e)

            cd_off = cos_a.unsqueeze(-1) * torch.cos(self.off_rad) + sin_a.unsqueeze(-1) * torch.sin(self.off_rad)
            vm_off = torch.einsum("bte,btec->btc", efd_probs, torch.softmax(5.5 * cd_off, dim=-1))

            exp_sin = (efd_probs * sin_a).sum(dim=-1, keepdim=True)
            exp_cos = (efd_probs * cos_a).sum(dim=-1, keepdim=True)

            # 8 + 8 + 8 + 2 = 26 dims
            euler_feats = torch.cat([vm_soft, vm_sharp, vm_off, exp_sin, exp_cos], dim=-1)
            vm_logprobs = torch.log(vm_soft.clamp(min=1e-6))
            return euler_feats, vm_logprobs
else:
    HamNoSysEulerLayerV15 = None
