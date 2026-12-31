"""
sigml_grammar_linter.py
=======================
Generalized Grammar Linter & Canonical Slot Assembler for HamNoSys / SiGML (V4).

Supports TWO modes seamlessly:
1. Flat Canonical Slot Mode (single-hand, single-phase model predictions):
   Enforces strict ANTLR Ham4Parser / CWASA slot order:
   Sign ::= [Symmetry] Handshape [ThumbMod] [BendMod]
            ExtFingerOri PalmOri Location [Contact | DistanceMod]
            [Movement] [MovementMod] [Repetition] [ReplaceSequence]
2. Structure-Preserving Mode (real corpus H-SiGML or rich bimanual/multi-phase signs):
   Preserves balanced hamparbegin/hamplus/hamparend, hamseqbegin/hamseqend,
   hamfusionbegin/hamfusionend, hamaltbegin/hamaltend, hamreplace targets,
   hambetween, finger digits/parts, clock/ellipse/brushing/dynamic modifiers,
   hamorirelative, and hamnondominant while normalizing aliases, casing, and
   removing only non-HamNoSys junk.
"""

import json
import os
import re

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_WEIGHTS_TOKEN_MAP = os.path.join(os.path.dirname(_SCRIPT_DIR), "weights", "cwasa_token_map.json")
TOKEN_MAP_PATH = os.path.join(_SCRIPT_DIR, "cwasa_token_map.json")
if not os.path.exists(TOKEN_MAP_PATH) and os.path.exists(_WEIGHTS_TOKEN_MAP):
    TOKEN_MAP_PATH = _WEIGHTS_TOKEN_MAP

# Load authoritative token dictionary
CWASA_TOKEN_MAP = {}
if os.path.exists(TOKEN_MAP_PATH):
    with open(TOKEN_MAP_PATH, "r", encoding="utf-8") as f:
        CWASA_TOKEN_MAP = json.load(f)

# Verified non-standard / raw-hex alias normalization -> official CWASA token
TOKEN_ALIASES = {
    "hns_e058": "hamlrbeside",      # Unicode E058
    "hns_e054": "hambelowstomach",  # Unicode E054
    "hampinchopen": "hampinch12open",  # Unicode E008 alias observed in ISL
    "hamupperarm": "hamUpperarm",   # CWASA canonical casing
}

# Classification sets for HamNoSys tokens (complete manual universe)
SYMMETRY_TOKENS = {
    "hamsymmlr", "hamsymmpar", "hamalternatingmotion", "hamnonipsi"
}

HANDSHAPE_BASE_TOKENS = {
    "hamflathand", "hamfist", "hamfinger2", "hamfinger23", "hamfinger23spread",
    "hamfinger2345", "hampinch12", "hampinchall", "hampinch12open",
    "hamcee12", "hamceeall", "hamcee12open", "hamceeopen",
    "hamnondominant",
}

THUMB_MOD_TOKENS = {
    "hamthumboutmod", "hamthumbacrossmod", "hamthumbopenmod"
}

BEND_MOD_TOKENS = {
    "hamfingerstraightmod", "hamfingerbendmod", "hamfingerhookedmod",
    "hamfingerhookmod", "hamdoublebent", "hamdoublehooked"
}

FINGER_DIGIT_TOKENS = {
    "hamthumb", "hamindexfinger", "hammiddlefinger", "hamringfinger", "hampinky"
}

HAND_PART_TOKENS = {
    "hamfingertip", "hamfingernail", "hamfingerpad", "hamfingermidjoint",
    "hamfingerbase", "hamfingerside", "hamthumbside", "hampinkyside", "hambetween"
}

ORIENTATION_MOD_TOKENS = {
    "hamorirelative"
}

EXT_FINGER_TOKENS = {
    "hamextfingeru", "hamextfingerur", "hamextfingerr", "hamextfingerdr",
    "hamextfingerd", "hamextfingerdl", "hamextfingerl", "hamextfingerul",
    "hamextfingerol", "hamextfingero", "hamextfingeror", "hamextfingeril",
    "hamextfingeri", "hamextfingerir", "hamextfingerui", "hamextfingerdi",
    "hamextfingerdo", "hamextfingeruo"
}

PALM_ORI_TOKENS = {
    "hampalmu", "hampalmur", "hampalmr", "hampalmdr", "hampalmd",
    "hampalmdl", "hampalml", "hampalmul"
}

LOCATION_BODY_ARM_TOKENS = {
    # Head & Face
    "hamhead", "hamheadtop", "hamforehead", "hameyebrows", "hameyes",
    "hamnose", "hamnostrils", "hamear", "hamearlobe", "hamcheek",
    "hamlips", "hamchin", "hamunderchin", "hamneck", "hamtongue", "hamteeth",
    # Upper Body
    "hamshouldertop", "hamshoulders", "hamchest", "hamstomach",
    "hambelowstomach", "hamneutralspace",
    # Arm & Non-Dominant Hand Locations
    "hamUpperarm", "hamupperarm", "hamelbow", "hamelbowinside",
    "hamlowerarm", "hamwristback", "hamwristpulse", "hamwristtopulse",
    "hamwristtoback", "hamwristtothumb", "hamwristtopinky",
    "hampalm", "hamhandback", "hamthumbball", "hamthumbside", "hampinkyside"
}

CONTACT_DISTANCE_TOKENS = {
    "hamtouch", "hamclose", "hamarmextended", "hamlrbeside",
    "hamlrat", "hambehind", "haminterlock", "hamcross", "hambrushing"
}

MOVEMENT_BASE_TOKENS = {
    # Directional
    "hammoveu", "hammoveur", "hammover", "hammovedr", "hammoved",
    "hammovedl", "hammovel", "hammoveul", "hammoveol", "hammoveo",
    "hammoveor", "hammoveil", "hammovei", "hammoveir", "hammoveui",
    "hammovedi", "hammovedo", "hammoveuo", "hammovecross", "hammovex",
    # Circles / Rotations / Fingerplay (including hamcircleui, hamcircledi, hamcircleuo)
    "hamcircleo", "hamcirclei", "hamcircled", "hamcircleu", "hamcirclel",
    "hamcircler", "hamcircleul", "hamcircledr", "hamcircleur", "hamcircledl",
    "hamcircleol", "hamcircleir", "hamcircleor", "hamcircleil", "hamcircledo",
    "hamcircleui", "hamcircledi", "hamcircleuo",
    "hamstircw", "hamstirccw", "hamtwisting", "hamnodding", "hamswinging",
    "hamfingerplay"
}

PATH_SHAPE_TOKENS = {
    "hamarcl", "hamarcu", "hamarcr", "hamarcd", "hamwavy", "hamzigzag",
    "hamellipseh", "hamellipsev", "hamellipseur", "hamellipseul"
}

CLOCK_TOKENS = {
    "hamclocku", "hamclockul", "hamclockl", "hamclockdl",
    "hamclockd", "hamclockdr", "hamclockr", "hamclockur", "hamclockfull"
}

SIDE_RELATOR_TOKENS = {
    "hamlrbeside", "hamlrat", "hambehind"
}

MOVEMENT_SIZE_TOKENS = {
    "hamsmallmod", "hamlargemod", "hamincreasing", "hamdecreasing"
}

MOVEMENT_MOD_TOKENS = {
    "hamsmallmod", "hamlargemod", "hamfast", "hamslow", "hamtense",
    "hamrest", "hamhalt", "hamincreasing", "hamdecreasing", "hambrushing"
}

REPETITION_TOKENS = {
    "hamrepeatfromstart", "hamrepeatfromstartseveral", "hamrepeatcontinue",
    "hamrepeatcontinueseveral", "hamrepeatreverse"
}

STRUCTURAL_TOKENS = {
    "hamparbegin", "hamparend", "hamplus", "hamseqbegin", "hamseqend",
    "hamfusionbegin", "hamfusionend", "hamaltbegin", "hamaltend",
    "hamreplace", "hametc", "hambetween", "hamnomotion",
    "hamcoreftag", "hamcorefref", "hammime", "hamnbs", "hammetaalt",
}

BLOCK_PAIRS = {
    "hamparbegin": "hamparend",
    "hamseqbegin": "hamseqend",
    "hamfusionbegin": "hamfusionend",
    "hamaltbegin": "hamaltend",
}
CLOSING_TO_OPENING = {v: k for k, v in BLOCK_PAIRS.items()}

ALL_KNOWN_MANUAL_TOKENS = {
    t.lower()
    for s in (
        SYMMETRY_TOKENS, HANDSHAPE_BASE_TOKENS, THUMB_MOD_TOKENS, BEND_MOD_TOKENS,
        FINGER_DIGIT_TOKENS, HAND_PART_TOKENS, ORIENTATION_MOD_TOKENS,
        EXT_FINGER_TOKENS, PALM_ORI_TOKENS, LOCATION_BODY_ARM_TOKENS,
        CONTACT_DISTANCE_TOKENS, MOVEMENT_BASE_TOKENS, PATH_SHAPE_TOKENS,
        CLOCK_TOKENS, SIDE_RELATOR_TOKENS, MOVEMENT_SIZE_TOKENS,
        MOVEMENT_MOD_TOKENS, REPETITION_TOKENS, STRUCTURAL_TOKENS,
    )
    for t in s
} | {k.lower() for k in CWASA_TOKEN_MAP}

_STRUCTURE_TRIGGER_TOKENS = {
    "hamparbegin", "hamparend", "hamplus", "hamseqbegin", "hamseqend",
    "hamfusionbegin", "hamfusionend", "hamaltbegin", "hamaltend",
    "hambetween", "hamorirelative", "hamnondominant", "hametc",
    "hambrushing", "hamnonipsi", "hamalternatingmotion",
    "hamincreasing", "hamdecreasing", "hammovecross", "hammovex",
    "hamcoreftag", "hamcorefref", "hammime",
} | FINGER_DIGIT_TOKENS | {t for t in HAND_PART_TOKENS if t != "hambetween"} | CLOCK_TOKENS | {
    "hamellipseh", "hamellipsev", "hamellipseur", "hamellipseul"
}

NON_HAMNOSYS_WORDS = {
    "none", "no-contact", "signer", "right", "left", "null", "undefined", "nan"
}


def canonicalize_token(token: str) -> str:
    """Resolve raw-hex/non-standard aliases and return exact CWASA-cased token name."""
    t_clean = token.strip().lower()
    if t_clean in TOKEN_ALIASES:
        t_clean = TOKEN_ALIASES[t_clean].lower()
    if t_clean in CWASA_TOKEN_MAP:
        return CWASA_TOKEN_MAP[t_clean]
    if t_clean == "hamupperarm":
        return "hamUpperarm"
    return token.strip()


def _needs_structure_preservation(cleaned_tokens: list) -> bool:
    """Detect whether a token sequence has multi-phase, bimanual, or rich HamNoSys structure."""
    if any(t.lower() in _STRUCTURE_TRIGGER_TOKENS for t in cleaned_tokens):
        return True
    # Also preserve structure if main segment has multiple base handshapes, locations, or movements
    replace_idx = cleaned_tokens.index("hamreplace") if "hamreplace" in cleaned_tokens else len(cleaned_tokens)
    main = [t.lower() for t in cleaned_tokens[:replace_idx]]
    hs_cnt = sum(1 for t in main if t in HANDSHAPE_BASE_TOKENS)
    loc_cnt = sum(1 for t in main if t in {x.lower() for x in LOCATION_BODY_ARM_TOKENS})
    mv_cnt = sum(1 for t in main if t in MOVEMENT_BASE_TOKENS)
    return hs_cnt > 1 or loc_cnt > 1 or mv_cnt > 1


def _balance_block_delimiters(tokens: list) -> list:
    """Ensure hampar/hamseq/hamfusion/hamalt begin/end wrappers are strictly balanced."""
    out = []
    stack = []
    for t in tokens:
        tl = t.lower()
        if tl in BLOCK_PAIRS:
            stack.append(tl)
            out.append(t)
        elif tl in CLOSING_TO_OPENING:
            expected_open = CLOSING_TO_OPENING[tl]
            if expected_open in stack:
                # Close any unclosed inner wrappers cleanly before matching outer end
                while stack and stack[-1] != expected_open:
                    inner_open = stack.pop()
                    out.append(BLOCK_PAIRS[inner_open])
                stack.pop()
                out.append(t)
            # Else drop stray unmatched closing tag
        else:
            out.append(t)
    while stack:
        out.append(BLOCK_PAIRS[stack.pop()])
    return out


def sanitize_hamnosys_sequence(tokens, preserve_structure: bool = True) -> list:
    """
    Clean and canonicalize a HamNoSys token list/string for CWASA compliance.

    - When preserve_structure=True and the input uses HamNoSys block delimiters,
      multi-phase/bimanual operators, finger parts, clock/ellipse/brushing tags,
      or multiple locations/handshapes/movements, ALL valid tokens are preserved
      with balanced block wrappers and canonical aliases/casing.
    - Otherwise (flat single-hand predicted tokens), enforces canonical CFG slot
      ordering and removes conflicting duplicate slots.
    """
    if isinstance(tokens, str):
        token_list = tokens.split()
    elif isinstance(tokens, list):
        token_list = [str(t) for t in tokens if t]
    else:
        return []

    # 1. Filter non-HamNoSys junk, normalize aliases & canonicalize casing
    cleaned = []
    for t in token_list:
        tl = t.strip().lower()
        if not tl or tl in NON_HAMNOSYS_WORDS:
            continue
        canon = canonicalize_token(t)
        if canon.lower() in ALL_KNOWN_MANUAL_TOKENS:
            cleaned.append(canon)

    if not cleaned:
        return []

    # 2. Structure-preserving mode for real corpus / multi-phase / rich signs
    if preserve_structure and _needs_structure_preservation(cleaned):
        return _balance_block_delimiters(cleaned)

    # 3. Flat canonical slot mode (for single-hand, single-phase model predictions)
    replace_idx = -1
    for i, t in enumerate(cleaned):
        if t == "hamreplace":
            replace_idx = i
            break

    main_tokens = cleaned[:replace_idx] if replace_idx != -1 else cleaned
    replace_tokens = cleaned[replace_idx + 1:] if replace_idx != -1 else []

    symm = None
    base_hs = None
    thumb_mod = None
    bend_mod = None
    ext_ori = None
    palm_ori = None
    loc = None
    side_rel = None
    contact_or_dist = None
    mov_base = None
    path_mods = []
    mov_size = None
    mov_mod = None
    rep = None

    loc_lower_set = {x.lower() for x in LOCATION_BODY_ARM_TOKENS}
    for t in main_tokens:
        tl = t.lower()
        if tl in SYMMETRY_TOKENS and not symm:
            symm = t
        elif tl in HANDSHAPE_BASE_TOKENS and not base_hs:
            base_hs = t
        elif tl in THUMB_MOD_TOKENS and not thumb_mod:
            thumb_mod = t
        elif tl in BEND_MOD_TOKENS and not bend_mod:
            bend_mod = t
        elif tl in EXT_FINGER_TOKENS and not ext_ori:
            ext_ori = t
        elif tl in PALM_ORI_TOKENS and not palm_ori:
            palm_ori = t
        elif tl in loc_lower_set and not loc:
            loc = t
        elif tl in SIDE_RELATOR_TOKENS and not side_rel:
            side_rel = t
        elif tl in CONTACT_DISTANCE_TOKENS and not contact_or_dist:
            contact_or_dist = t
        elif tl in MOVEMENT_BASE_TOKENS and not mov_base:
            mov_base = t
        elif tl in PATH_SHAPE_TOKENS and t not in path_mods:
            path_mods.append(t)
        elif tl in MOVEMENT_SIZE_TOKENS and not mov_size:
            mov_size = t
        elif tl in MOVEMENT_MOD_TOKENS and not mov_mod:
            mov_mod = t
        elif tl in REPETITION_TOKENS and not rep:
            rep = t

    has_touch = any(t.lower() == "hamtouch" for t in main_tokens)
    has_armext = any(t.lower() == "hamarmextended" for t in main_tokens)
    if has_touch:
        contact_or_dist = "hamtouch"
    elif has_armext:
        contact_or_dist = "hamarmextended"

    if loc and loc.lower() == "hamneutralspace":
        if contact_or_dist in ["hamtouch", "hamclose"]:
            contact_or_dist = None
        if side_rel in ["hamlrbeside", "hamlrat"]:
            side_rel = None

    if symm in ["hamsymmlr", "hamsymmpar"] and side_rel in ["hamlrbeside", "hamlrat"]:
        side_rel = None

    if not base_hs:
        base_hs = "hamflathand"
    if not ext_ori:
        ext_ori = "hamextfingeru"
    if not palm_ori:
        palm_ori = "hampalmd"

    if loc and loc.lower() == "hamneutralspace":
        loc = None
        if contact_or_dist in ["hamtouch", "hamclose"]:
            contact_or_dist = None
        if side_rel in ["hamlrbeside", "hamlrat"]:
            side_rel = None

    if loc:
        loc = canonicalize_token(loc)

    canonical = []
    if symm:
        canonical.append(symm)

    canonical.append(base_hs)
    if thumb_mod:
        canonical.append(thumb_mod)
    if bend_mod:
        canonical.append(bend_mod)

    canonical.append(ext_ori)
    canonical.append(palm_ori)

    if loc:
        canonical.append(loc)
        if side_rel:
            canonical.append(side_rel)
        if contact_or_dist:
            canonical.append(contact_or_dist)
    elif contact_or_dist and contact_or_dist not in ["hamlrbeside", "hamlrat", "hamtouch", "hamclose"]:
        canonical.append(contact_or_dist)

    if mov_base and mov_base != "hamnomotion":
        canonical.append(mov_base)
        for pm in path_mods:
            canonical.append(pm)
        if mov_size:
            canonical.append(mov_size)
        if mov_mod:
            canonical.append(mov_mod)

    if rep and mov_base and mov_base != "hamnomotion":
        canonical.append(rep)

    if replace_tokens:
        clean_rep = [canonicalize_token(rt) for rt in replace_tokens if rt.lower() not in NON_HAMNOSYS_WORDS]
        if clean_rep:
            canonical.append("hamreplace")
            canonical.extend(clean_rep)

    return canonical


def sanitize_sigml_xml(xml_content: str) -> str:
    """
    Post-processes SiGML XML to normalize verified aliases/casing anomalies and
    remove rogue non-HamNoSys tags for CWASA / JASigning compliance.
    """
    sanitized = xml_content
    for old_tag, new_tag in TOKEN_ALIASES.items():
        sanitized = re.sub(rf'<{re.escape(old_tag)}\s*/>', f'<{new_tag}/>', sanitized, flags=re.IGNORECASE)
        sanitized = re.sub(rf'<{re.escape(old_tag)}>', f'<{new_tag}>', sanitized, flags=re.IGNORECASE)
        sanitized = re.sub(rf'</{re.escape(old_tag)}>', f'</{new_tag}>', sanitized, flags=re.IGNORECASE)

    for bad in ["signer", "none", "no-contact", "right", "left"]:
        sanitized = re.sub(rf'<{bad}\s*/>\s*', '', sanitized, flags=re.IGNORECASE)
        sanitized = re.sub(rf'<{bad}>.*?</{bad}>\s*', '', sanitized, flags=re.IGNORECASE)

    return sanitized
