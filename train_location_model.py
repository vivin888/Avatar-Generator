#!/usr/bin/env python3
"""
Step 2 of Anatomical Location Training Pipeline (Tier 3 Temporal + Tabular Ensemble):
Trains and benchmarks anatomical location models on the cached 54-D tabular + (24 x 45)
active-stroke sequence cache (while retaining 38-D / 46-D cache compatibility):
  - 80/20 Stratified Train+CV vs. Held-Out Test Split (strict zero-leakage)
  - Pooled 5-Fold Stratified Cross-Validation (augmented train folds, clean val folds)
  - Leave-One-Language-Out (LOLO) Cross-Validation across DGS/ISL/BSL/LSF/GSL
  - Benchmarks TemporalLocationNet (Conv1D + BiGRU + Attention/Max/Mean Pool),
    RegLocationMLP, RandomForest (400), HistGB, XGBoost, and OOF Simplex Ensemble
  - Saves winning artifacts into weights/v8_location_seq.pth, v8_location_mlp.pth,
    v8_location_rf.joblib, optional v8_location_xgb.joblib, v8_location_meta.json,
    and evaluation/location_training_report.md
"""

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 4))

import joblib
import numpy as np
import torch
import torch.nn as nn
if not torch.cuda.is_available():
    torch.set_num_threads(2)
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import ShuffleSplit, StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import RobustScaler

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

BASE_DIR = Path(__file__).resolve().parent
PIPELINE_ENGINE_DIR = BASE_DIR / "pipeline_engine"
WEIGHTS_DIR = BASE_DIR / "weights"
EVAL_DIR = BASE_DIR / "evaluation"

for p in (str(BASE_DIR), str(PIPELINE_ENGINE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from local_hamer_pipeline import RegLocationMLP, TemporalLocationNet


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_class_weights(y: np.ndarray, n_classes: int, power: float = 0.5) -> np.ndarray:
    counts = np.bincount(y, minlength=n_classes).astype(np.float32)
    counts = np.maximum(counts, 1.0)
    w = 1.0 / (counts ** power)
    return w / np.mean(w)


def compute_inv_sqrt_weights(y: np.ndarray, n_classes: int) -> np.ndarray:
    return compute_class_weights(y, n_classes, power=0.5)


def expand_augmented(X_clean, X_aug, y, idx):
    """Combines clean + precomputed augmented tabular samples ONLY for training indices (zero leakage)."""
    Xc = X_clean[idx]
    yc = y[idx]
    if X_aug is not None and X_aug.ndim == 3 and X_aug.shape[1] > 0:
        K = X_aug.shape[1]
        Xa = X_aug[idx].reshape(-1, X_clean.shape[1])
        ya = np.repeat(yc, K)
        return np.vstack([Xc, Xa]), np.concatenate([yc, ya])
    return Xc, yc


def expand_seq_augmented(X_seq, X_seq_aug, y, idx):
    """Combines clean + precomputed augmented sequence tensors ONLY for training indices."""
    Xs = X_seq[idx]
    yc = y[idx]
    if X_seq_aug is not None and X_seq_aug.ndim == 4 and X_seq_aug.shape[1] > 0:
        K = X_seq_aug.shape[1]
        Xsa = X_seq_aug[idx].reshape(-1, X_seq.shape[1], X_seq.shape[2])
        ya = np.repeat(yc, K)
        return np.concatenate([Xs, Xsa], axis=0), np.concatenate([yc, ya])
    return Xs, yc


def train_mlp_fold(X_tr, y_tr, X_val, num_classes, hidden_dim=96, epochs=80, batch_size=256, lr=2e-3, seed=42):
    """Fits RegLocationMLP with class weights + cosine LR using fast tensor batching and returns X_val probs."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    scaler = RobustScaler()
    X_tr_s = np.clip(scaler.fit_transform(X_tr), -5.0, 5.0).astype(np.float32)
    X_val_s = np.clip(scaler.transform(X_val), -5.0, 5.0).astype(np.float32)

    cw = torch.tensor(compute_class_weights(y_tr, num_classes, power=0.45), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.04)

    model = RegLocationMLP(in_features=X_tr.shape[1], num_classes=num_classes, hidden_dim=hidden_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    x_t = torch.tensor(X_tr_s, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_tr, dtype=torch.long, device=device)
    n_tr = len(x_t)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n_tr, device=device)
        for start in range(0, n_tr, batch_size):
            idx = perm[start:start + batch_size]
            opt.zero_grad()
            loss = criterion(model(x_t[idx]), y_t[idx])
            loss.backward()
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        xv = torch.tensor(X_val_s, dtype=torch.float32, device=device)
        probs = torch.softmax(model(xv), dim=1).cpu().numpy()
    return probs, model, scaler


def _augment_seq_batch(xb: torch.Tensor) -> torch.Tensor:
    """On-the-fly temporal shift (+-2 frames), mild Gaussian jitter, and channel dropout."""
    B, T, D = xb.shape
    out = xb.clone()
    if torch.rand(1).item() < 0.7:
        shifts = torch.randint(-2, 3, (B,), device=xb.device)
        base_idx = torch.arange(T, device=xb.device).unsqueeze(0).expand(B, T)
        idx = torch.clamp(base_idx - shifts.unsqueeze(1), 0, T - 1)
        out = torch.gather(out, 1, idx.unsqueeze(-1).expand(B, T, D))
    out = out + 0.04 * torch.randn_like(out)
    if torch.rand(1).item() < 0.5:
        keep_mask = (torch.rand((B, 1, D), device=xb.device) > 0.08).float()
        out = out * keep_mask
    return out


def train_seq_fold(
    X_seq_tr, y_tr, X_seq_val, num_classes, hidden_dim=96, epochs=50, batch_size=256, lr=1.5e-3, seed=42
):
    """Fits TemporalLocationNet (1D-TCN) on (N, T, D) active-stroke sequences and returns X_seq_val probs."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    N_tr, T, D = X_seq_tr.shape
    N_val = X_seq_val.shape[0]
    scaler = RobustScaler()
    X_tr_flat = scaler.fit_transform(X_seq_tr.reshape(-1, D))
    X_tr_s = np.clip(X_tr_flat, -5.0, 5.0).astype(np.float32).reshape(N_tr, T, D)
    X_val_flat = scaler.transform(X_seq_val.reshape(-1, D))
    X_val_s = np.clip(X_val_flat, -5.0, 5.0).astype(np.float32).reshape(N_val, T, D)

    cw = torch.tensor(compute_class_weights(y_tr, num_classes, power=0.35), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=cw, label_smoothing=0.03)

    model = TemporalLocationNet(in_features=D, num_classes=num_classes, hidden_dim=hidden_dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=3e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    x_t = torch.tensor(X_tr_s, dtype=torch.float32, device=device)
    y_t = torch.tensor(y_tr, dtype=torch.long, device=device)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(N_tr, device=device)
        for start in range(0, N_tr, batch_size):
            idx = perm[start:start + batch_size]
            xb = _augment_seq_batch(x_t[idx])
            opt.zero_grad()
            loss = criterion(model(xb), y_t[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

    model.eval()
    with torch.no_grad():
        xv = torch.tensor(X_val_s, dtype=torch.float32, device=device)
        probs = torch.softmax(model(xv), dim=1).cpu().numpy()
    return probs, model, scaler


def fit_rf(X_tr_s, y_tr, num_classes, seed=42):
    rf = RandomForestClassifier(
        n_estimators=400,
        max_depth=24,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced_subsample",
        n_jobs=-1,
        random_state=seed,
    )
    rf.fit(X_tr_s, y_tr)
    return rf


def fit_xgb(X_tr_s, y_tr, num_classes, seed=42):
    cw = compute_class_weights(y_tr, num_classes, power=0.35)
    sw = cw[y_tr]
    xgb = XGBClassifier(
        n_estimators=320,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.80,
        reg_lambda=2.0,
        eval_metric="mlogloss",
        n_jobs=-1,
        random_state=seed,
    )
    uniq = np.unique(y_tr)
    if len(uniq) == num_classes:
        xgb.fit(X_tr_s, y_tr, sample_weight=sw)
        return xgb, None
    remap = {old: new for new, old in enumerate(uniq)}
    y_sub = np.array([remap[int(v)] for v in y_tr], dtype=np.int64)
    xgb.fit(X_tr_s, y_sub, sample_weight=sw)
    return xgb, uniq


def align_proba(probs: np.ndarray, model_classes: np.ndarray, num_classes: int) -> np.ndarray:
    if probs.shape[1] == num_classes:
        return probs
    out = np.zeros((probs.shape[0], num_classes), dtype=np.float32)
    for col_i, cls_id in enumerate(model_classes):
        out[:, int(cls_id)] = probs[:, col_i]
    return out


def eval_models_on_split(
    X_tr, y_tr, X_val, y_val, num_classes, hidden_dim, epochs, seed,
    X_seq_tr=None, X_seq_val=None, seq_hidden_dim=96, seq_epochs=50, include_hgb=False,
):
    """Trains all candidate classifiers on one fold/split and returns probability dicts."""
    scaler = RobustScaler()
    X_tr_s = np.clip(scaler.fit_transform(X_tr), -5.0, 5.0).astype(np.float32)
    X_val_s = np.clip(scaler.transform(X_val), -5.0, 5.0).astype(np.float32)

    p_mlp, _, _ = train_mlp_fold(X_tr, y_tr, X_val, num_classes, hidden_dim=hidden_dim, epochs=epochs, seed=seed)

    rf = fit_rf(X_tr_s, y_tr, num_classes, seed=seed)
    p_rf = align_proba(rf.predict_proba(X_val_s), rf.classes_, num_classes)

    res = {"RegLocationMLP": p_mlp, "RandomForest_400": p_rf}

    if include_hgb:
        hgb = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31, random_state=seed)
        hgb.fit(X_tr_s, y_tr)
        res["HistGradientBoosting"] = align_proba(hgb.predict_proba(X_val_s), hgb.classes_, num_classes)

    if X_seq_tr is not None and X_seq_val is not None:
        p_seq, _, _ = train_seq_fold(
            X_seq_tr, y_tr, X_seq_val, num_classes, hidden_dim=seq_hidden_dim, epochs=seq_epochs, seed=seed
        )
        res["TemporalLocationNet"] = p_seq

    if HAS_XGB:
        xgb, uniq = fit_xgb(X_tr_s, y_tr, num_classes, seed=seed)
        p_xgb = xgb.predict_proba(X_val_s) if uniq is None else align_proba(xgb.predict_proba(X_val_s), uniq, num_classes)
        res["XGBoost"] = p_xgb

    return res


def optimize_oof_weights(oof_preds: dict, y_true: np.ndarray) -> dict:
    """Tunes simplex blend weights on CV OOF probabilities maximizing 0.5*Acc + 0.5*Macro-F1."""
    key_map = [
        ("seq", "TemporalLocationNet"),
        ("mlp", "RegLocationMLP"),
        ("rf", "RandomForest_400"),
        ("xgb", "XGBoost"),
    ]
    avail = [(short_k, full_k) for short_k, full_k in key_map if full_k in oof_preds]
    if not avail:
        return {"mlp": 1.0}

    step = 0.1 if len(avail) >= 4 else 0.05
    grid_vals = np.round(np.arange(0.0, 1.0 + 1e-6, step), 2)
    best_score = -1.0
    best_w = {avail[0][0]: 1.0}

    # Generate all simplex combinations summing to 1.0
    def _gen(idx, rem, cur):
        if idx == len(avail) - 1:
            yield cur + [round(rem, 4)]
            return
        for v in grid_vals:
            if v <= rem + 1e-6:
                yield from _gen(idx + 1, max(0.0, rem - float(v)), cur + [float(v)])

    probs_list = [oof_preds[full_k] for _, full_k in avail]
    for weights in _gen(0, 1.0, []):
        p_bl = np.zeros_like(probs_list[0])
        for w, pr in zip(weights, probs_list):
            if w > 0.0:
                p_bl += w * pr
        yp = np.argmax(p_bl, axis=1)
        acc = accuracy_score(y_true, yp)
        mf1 = f1_score(y_true, yp, average="macro")
        score = 0.5 * acc + 0.5 * mf1
        if score > best_score:
            best_score = score
            best_w = {short_k: float(w) for (short_k, _), w in zip(avail, weights)}
    return best_w


def apply_blend_weights(probs_dict: dict, weights: dict) -> np.ndarray:
    name_map = {
        "seq": "TemporalLocationNet",
        "mlp": "RegLocationMLP",
        "rf": "RandomForest_400",
        "xgb": "XGBoost",
    }
    p_out = None
    w_sum = 0.0
    for short_k, w in weights.items():
        full_k = name_map.get(short_k, short_k)
        if w > 0.0 and full_k in probs_dict:
            p_out = (w * probs_dict[full_k]) if p_out is None else (p_out + w * probs_dict[full_k])
            w_sum += w
    if p_out is None or w_sum <= 0.0:
        return next(iter(probs_dict.values()))
    return p_out / w_sum


def format_blend_name(weights: dict) -> str:
    label_map = {"seq": "Seq", "mlp": "MLP", "rf": "RF", "xgb": "XGB"}
    parts = [f"{label_map.get(k, k)}*{w:.2f}".rstrip("0").rstrip(".") for k, w in weights.items() if w > 0.0]
    return f"Blend({'+'.join(parts)})"


def main():
    parser = argparse.ArgumentParser(description="Benchmark & train Anatomical Location Classifier (Tier 2.5/3).")
    parser.add_argument("--cache", default=str(WEIGHTS_DIR / "location_features_cache.npz"))
    parser.add_argument("--target", choices=["unified", "raw", "strict"], default="unified", help="Label convention")
    parser.add_argument("--langs", nargs="+", default=None, help="Filter datasets (e.g. DGS BSL LSF GSL)")
    parser.add_argument("--min-count", type=int, default=12, help="Drop rare classes with < min-count samples")
    parser.add_argument("--test-frac", type=float, default=0.20, help="Held-out test split fraction (default: 0.20)")
    parser.add_argument("--hidden-dim", type=int, default=96, help="RegLocationMLP hidden size (default: 96)")
    parser.add_argument("--seq-hidden-dim", type=int, default=96, help="TemporalLocationNet hidden size (default: 96)")
    parser.add_argument("--epochs", type=int, default=80, help="MLP training epochs (default: 80)")
    parser.add_argument("--seq-epochs", type=int, default=50, help="TemporalLocationNet training epochs (default: 50)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-lolo", action="store_true", help="Skip Leave-One-Language-Out benchmark")
    parser.add_argument("--skip-cv", action="store_true", help="Skip 5-Fold & LOLO CV and fit final 80/20 split directly")
    parser.add_argument("--include-hgb", action="store_true", help="Also benchmark HistGradientBoosting (slow on CPU)")
    parser.add_argument("--no-seq", action="store_true", help="Disable TemporalLocationNet even if X_seq is cached")
    parser.add_argument("--no-save", action="store_true", help="Benchmark only without overwriting weights/")
    args = parser.parse_args()

    set_seed(args.seed)
    cache_path = Path(args.cache)
    if not cache_path.exists():
        print(f"[Error] Feature cache not found: {cache_path}")
        print("Run `python train_location_cache.py` first.")
        sys.exit(1)

    npz = np.load(cache_path, allow_pickle=False)
    X_clean = npz["X_clean"].astype(np.float32)
    X_aug = npz["X_aug"].astype(np.float32) if "X_aug" in npz else None
    has_seq = (not args.no_seq) and ("X_seq" in npz)
    X_seq = npz["X_seq"].astype(np.float32) if has_seq else None
    X_seq_aug = npz["X_seq_aug"].astype(np.float32) if (has_seq and "X_seq_aug" in npz) else None
    is_multi_arr = npz["is_multi_loc"].astype(bool) if "is_multi_loc" in npz else None

    if args.target == "raw":
        y_str = npz["y_raw"]
    elif args.target == "strict" and "has_touch" in npz:
        torso_set = {"hamchest", "hamshoulders", "hamshouldertop", "hamstomach", "hambelly"}
        ht_arr = npz["has_touch"].astype(bool)
        y_str = np.array([
            "hamneutralspace" if (str(yu) in torso_set and not ht) else str(yu)
            for yu, ht in zip(npz["y_unified"], ht_arr)
        ])
    else:
        y_str = npz["y_unified"]

    langs = npz["langs"]
    stems = npz["stems"]
    vfiles = npz["video_files"]

    # Language filter
    mask = np.ones(len(y_str), dtype=bool)
    if args.langs:
        wanted = {l.upper() for l in args.langs}
        mask &= np.array([str(l).upper() in wanted for l in langs])

    # Min class frequency filter
    counts_pre = collections.Counter(str(y) for y, m in zip(y_str, mask) if m)
    keep_classes = sorted([c for c, n in counts_pre.items() if n >= args.min_count])
    mask &= np.array([str(y) in keep_classes for y in y_str])

    X_clean = X_clean[mask]
    X_aug = X_aug[mask] if X_aug is not None else None
    X_seq = X_seq[mask] if X_seq is not None else None
    X_seq_aug = X_seq_aug[mask] if X_seq_aug is not None else None
    is_multi_arr = is_multi_arr[mask] if is_multi_arr is not None else None
    y_str = np.array([str(y) for y in y_str[mask]])
    langs = np.array([str(l) for l in langs[mask]])
    stems = np.array([str(s) for s in stems[mask]])
    vfiles = np.array([str(v) for v in vfiles[mask]])

    classes = sorted(set(y_str.tolist()))
    cls_to_id = {c: i for i, c in enumerate(classes)}
    y = np.array([cls_to_id[c] for c in y_str], dtype=np.int64)
    num_classes = len(classes)

    print("=" * 84)
    seq_desc = f" + Seq ({X_seq.shape[1]}x{X_seq.shape[2]})" if has_seq else ""
    print(f"ANATOMICAL LOCATION TRAINING & BENCHMARK ({args.target.upper()} labels | {X_clean.shape[1]}-D{seq_desc})")
    print(f"Samples kept: {len(y)} across {num_classes} classes (min_count={args.min_count})")
    print("By language:", dict(collections.Counter(langs.tolist())))
    print("Top classes:", collections.Counter(y_str.tolist()).most_common(10))
    print("=" * 84)

    # 1. Deterministic 80/20 Train+CV vs. Held-Out Test Split stratified by (lang, label)
    combo = np.array([f"{l}::{c}" for l, c in zip(langs, y_str)])
    combo_counts = collections.Counter(combo.tolist())
    strat_key = np.array([k if combo_counts[k] >= 2 else y_s for k, y_s in zip(combo, y_str)])
    strat_counts = collections.Counter(strat_key.tolist())
    single_mask = np.array([strat_counts[k] < 2 for k in strat_key])
    multi_idx = np.where(~single_mask)[0]
    single_idx = np.where(single_mask)[0]

    sss_test_n = max(1, int(round(len(multi_idx) * args.test_frac)))
    n_strat_classes = len(set(strat_key[multi_idx].tolist())) if len(multi_idx) else 0
    if len(multi_idx) >= 4 and sss_test_n >= n_strat_classes and n_strat_classes >= 2:
        sss = StratifiedShuffleSplit(n_splits=1, test_size=args.test_frac, random_state=args.seed)
        tr_rel, te_rel = next(sss.split(X_clean[multi_idx], strat_key[multi_idx]))
        train_cv_idx = np.concatenate([multi_idx[tr_rel], single_idx])
        test_idx = multi_idx[te_rel]
    else:
        ss = ShuffleSplit(n_splits=1, test_size=args.test_frac, random_state=args.seed)
        train_cv_idx, test_idx = next(ss.split(X_clean))
    print(f"\n[Split] Train+CV={len(train_cv_idx)} clips | Held-Out Test={len(test_idx)} clips (strict unseen)")

    # 2. Pooled 5-Fold Stratified CV on Train+CV
    t_start = time.time()
    cv_rows = []
    lolo_rows = []
    uniq_langs = sorted(set(langs.tolist()))
    best_weights = {"seq": 0.45, "mlp": 0.05, "rf": 0.30, "xgb": 0.20} if has_seq else {"mlp": 0.20, "rf": 0.60, "xgb": 0.20}
    if not HAS_XGB:
        best_weights.pop("xgb", None)

    if not args.skip_cv:
        cv_counts = collections.Counter(y[train_cv_idx].tolist())
        n_splits = max(2, min(5, min(cv_counts.values())))
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=args.seed) if min(cv_counts.values()) >= 2 else StratifiedKFold(n_splits=2, shuffle=True, random_state=args.seed)
        X_cv = X_clean[train_cv_idx]
        y_cv = y[train_cv_idx]
        aug_cv = X_aug[train_cv_idx] if X_aug is not None else None
        X_seq_cv = X_seq[train_cv_idx] if has_seq else None
        seq_aug_cv = X_seq_aug[train_cv_idx] if (has_seq and X_seq_aug is not None) else None

        oof_preds = {}
        print(f"\n[Phase 1/3] Running {n_splits}-Fold Stratified Cross-Validation (leak-free clean val)...")
        for fold, (f_tr, f_val) in enumerate(skf.split(X_cv, y_cv), 1):
            t_fold = time.time()
            X_tr_exp, y_tr_exp = expand_augmented(X_cv, aug_cv, y_cv, f_tr)
            X_seq_tr_exp, _ = expand_seq_augmented(X_seq_cv, seq_aug_cv, y_cv, f_tr) if has_seq else (None, None)
            fold_probs = eval_models_on_split(
                X_tr_exp, y_tr_exp, X_cv[f_val], y_cv[f_val],
                num_classes=num_classes, hidden_dim=args.hidden_dim, epochs=args.epochs, seed=args.seed + fold,
                X_seq_tr=X_seq_tr_exp, X_seq_val=(X_seq_cv[f_val] if has_seq else None),
                seq_hidden_dim=args.seq_hidden_dim, seq_epochs=args.seq_epochs, include_hgb=args.include_hgb,
            )
            for mname, p in fold_probs.items():
                if mname not in oof_preds:
                    oof_preds[mname] = np.zeros((len(y_cv), num_classes), dtype=np.float32)
                oof_preds[mname][f_val] = p
            mlp_acc = accuracy_score(y_cv[f_val], np.argmax(fold_probs["RegLocationMLP"], axis=1)) * 100
            rf_acc = accuracy_score(y_cv[f_val], np.argmax(fold_probs["RandomForest_400"], axis=1)) * 100
            seq_msg = ""
            if "TemporalLocationNet" in fold_probs:
                seq_acc = accuracy_score(y_cv[f_val], np.argmax(fold_probs["TemporalLocationNet"], axis=1)) * 100
                seq_msg = f" | Seq={seq_acc:.2f}%"
            xgb_msg = ""
            if "XGBoost" in fold_probs:
                xgb_acc = accuracy_score(y_cv[f_val], np.argmax(fold_probs["XGBoost"], axis=1)) * 100
                xgb_msg = f" | XGB={xgb_acc:.2f}%"
            print(f"  Fold {fold}/{n_splits} ({time.time()-t_fold:.1f}s){seq_msg} | MLP={mlp_acc:.2f}% | RF={rf_acc:.2f}%{xgb_msg}", flush=True)

        best_weights = optimize_oof_weights(oof_preds, y_cv)
        blend_name = format_blend_name(best_weights)
        oof_preds[blend_name] = apply_blend_weights(oof_preds, best_weights)

        print("\n--- 5-Fold Pooled CV Results ---")
        for mname, probs in oof_preds.items():
            yp = np.argmax(probs, axis=1)
            acc = accuracy_score(y_cv, yp) * 100
            mf1 = f1_score(y_cv, yp, average="macro") * 100
            wf1 = f1_score(y_cv, yp, average="weighted") * 100
            cv_rows.append((mname, acc, mf1, wf1))
            print(f"  {mname:<34s} | Acc={acc:6.2f}% | Macro-F1={mf1:6.2f}% | Weighted-F1={wf1:6.2f}%")

        # 3. Leave-One-Language-Out (LOLO) Cross-Lingual Benchmark
        if not args.no_lolo and len(uniq_langs) >= 2:
            print("\n[Phase 2/3] Running Leave-One-Language-Out (LOLO) Generalization Benchmark...")
            for held_lang in uniq_langs:
                tr_mask = (langs != held_lang)
                va_mask = (langs == held_lang)
                tr_i = np.where(tr_mask)[0]
                va_i = np.where(va_mask)[0]
                X_tr_l, y_tr_l = expand_augmented(X_clean, X_aug, y, tr_i)
                X_seq_tr_l, _ = expand_seq_augmented(X_seq, X_seq_aug, y, tr_i) if has_seq else (None, None)
                lp = eval_models_on_split(
                    X_tr_l, y_tr_l, X_clean[va_i], y[va_i],
                    num_classes=num_classes, hidden_dim=args.hidden_dim, epochs=args.epochs, seed=args.seed,
                    X_seq_tr=X_seq_tr_l, X_seq_val=(X_seq[va_i] if has_seq else None),
                    seq_hidden_dim=args.seq_hidden_dim, seq_epochs=args.seq_epochs, include_hgb=args.include_hgb,
                )
                p_bl = apply_blend_weights(lp, best_weights)
                seq_a = accuracy_score(y[va_i], np.argmax(lp["TemporalLocationNet"], axis=1)) * 100 if "TemporalLocationNet" in lp else 0.0
                mlp_a = accuracy_score(y[va_i], np.argmax(lp["RegLocationMLP"], axis=1)) * 100
                rf_a = accuracy_score(y[va_i], np.argmax(lp["RandomForest_400"], axis=1)) * 100
                bl_a = accuracy_score(y[va_i], np.argmax(p_bl, axis=1)) * 100
                lolo_rows.append((held_lang, len(va_i), seq_a, mlp_a, rf_a, bl_a))
                seq_s = f"Seq={seq_a:5.2f}% | " if has_seq else ""
                print(f"  Unseen {held_lang:<4s} (n={len(va_i):4d}) | {seq_s}MLP={mlp_a:5.2f}% | RF={rf_a:5.2f}% | Blend={bl_a:5.2f}%", flush=True)
    else:
        print(f"\n[Skip CV] Fitting final 80/20 production model directly (weights={best_weights})...")

    # 4. Final Fit on 80% Train+CV & Strict Evaluation on 20% Unseen Held-Out Test Split
    print("\n[Phase 3/3] Fitting Final Production Model on 80% Train+CV & Testing on Unseen 20%...")
    X_full_tr, y_full_tr = expand_augmented(X_clean, X_aug, y, train_cv_idx)
    p_test_mlp, final_mlp, final_scaler = train_mlp_fold(
        X_full_tr, y_full_tr, X_clean[test_idx],
        num_classes=num_classes, hidden_dim=args.hidden_dim, epochs=args.epochs, seed=args.seed,
    )
    X_full_tr_s = np.clip(final_scaler.transform(X_full_tr), -5.0, 5.0).astype(np.float32)
    X_test_s = np.clip(final_scaler.transform(X_clean[test_idx]), -5.0, 5.0).astype(np.float32)

    final_rf = fit_rf(X_full_tr_s, y_full_tr, num_classes, seed=args.seed)
    p_test_rf = align_proba(final_rf.predict_proba(X_test_s), final_rf.classes_, num_classes)

    test_probs_dict = {"RegLocationMLP": p_test_mlp, "RandomForest_400": p_test_rf}

    final_seq, final_seq_scaler = None, None
    if has_seq:
        X_seq_full_tr, y_seq_full_tr = expand_seq_augmented(X_seq, X_seq_aug, y, train_cv_idx)
        p_test_seq, final_seq, final_seq_scaler = train_seq_fold(
            X_seq_full_tr, y_seq_full_tr, X_seq[test_idx],
            num_classes=num_classes, hidden_dim=args.seq_hidden_dim, epochs=args.seq_epochs, seed=args.seed,
        )
        test_probs_dict["TemporalLocationNet"] = p_test_seq

    final_xgb = None
    if HAS_XGB:
        final_xgb, xgb_uniq = fit_xgb(X_full_tr_s, y_full_tr, num_classes, seed=args.seed)
        p_test_xgb = final_xgb.predict_proba(X_test_s) if xgb_uniq is None else align_proba(final_xgb.predict_proba(X_test_s), xgb_uniq, num_classes)
        test_probs_dict["XGBoost"] = p_test_xgb

    winning_probs = apply_blend_weights(test_probs_dict, best_weights)
    winner_name = format_blend_name(best_weights)

    print("\n--- Held-Out 20% Test Results ---")
    for mname, pr in test_probs_dict.items():
        yp_m = np.argmax(pr, axis=1)
        print(f"  {mname:<22s} : Acc={accuracy_score(y[test_idx], yp_m)*100:5.2f}% | Macro-F1={f1_score(y[test_idx], yp_m, average='macro')*100:5.2f}%")

    yp_win = np.argmax(winning_probs, axis=1)
    bl_test_acc = accuracy_score(y[test_idx], yp_win) * 100
    bl_test_f1 = f1_score(y[test_idx], yp_win, average="macro") * 100
    print(f"  {winner_name:<22s} : Acc={bl_test_acc:5.2f}% | Macro-F1={bl_test_f1:5.2f}%  <- Selected")

    # Per-language & single vs multi-location breakdown on Held-Out Test
    lang_test_rows = []
    for lg in uniq_langs:
        m = (langs[test_idx] == lg)
        if np.any(m):
            la = accuracy_score(y[test_idx][m], yp_win[m]) * 100
            lf = f1_score(y[test_idx][m], yp_win[m], average="macro") * 100
            lang_test_rows.append((lg, int(m.sum()), la, lf))
            print(f"    {lg:<4s} (n={int(m.sum()):3d}): Acc={la:5.2f}% | Macro-F1={lf:5.2f}%")

    multi_test_msg = None
    if is_multi_arr is not None:
        m_multi = is_multi_arr[test_idx]
        if np.any(~m_multi) and np.any(m_multi):
            s_acc = accuracy_score(y[test_idx][~m_multi], yp_win[~m_multi]) * 100
            mu_acc = accuracy_score(y[test_idx][m_multi], yp_win[m_multi]) * 100
            multi_test_msg = f"Single-loc={s_acc:.2f}% (n={int((~m_multi).sum())}) | Multi-loc={mu_acc:.2f}% (n={int(m_multi.sum())})"
            print(f"    {multi_test_msg}")

    cls_rep = classification_report(
        y[test_idx], yp_win,
        labels=list(range(num_classes)), target_names=classes, zero_division=0,
    )
    print("\nPer-Class Held-Out Test Report:\n" + cls_rep)

    if not args.no_save:
        WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
        EVAL_DIR.mkdir(parents=True, exist_ok=True)

        mlp_path = WEIGHTS_DIR / "v8_location_mlp.pth"
        torch.save(final_mlp.state_dict(), mlp_path)

        saved_files = [mlp_path.name]

        seq_file = None
        if final_seq is not None and best_weights.get("seq", 0.0) > 0.0:
            seq_file = "v8_location_seq.pth"
            torch.save(final_seq.state_dict(), WEIGHTS_DIR / seq_file)
            saved_files.append(seq_file)

        rf_file = None
        if best_weights.get("rf", 0.0) > 0.0:
            rf_file = "v8_location_rf.joblib"
            final_rf.n_jobs = 1
            joblib.dump(final_rf, WEIGHTS_DIR / rf_file, compress=3)
            saved_files.append(rf_file)

        xgb_file = None
        if final_xgb is not None and best_weights.get("xgb", 0.0) > 0.0:
            xgb_file = "v8_location_xgb.joblib"
            final_xgb.set_params(n_jobs=1)
            joblib.dump(final_xgb, WEIGHTS_DIR / xgb_file, compress=3)
            saved_files.append(xgb_file)

        # Keep legacy mlp_weight accurate when only MLP+RF are used
        tab_sum = best_weights.get("mlp", 0.0) + best_weights.get("rf", 0.0)
        legacy_mlp_w = (best_weights.get("mlp", 0.0) / tab_sum) if tab_sum > 0 else 1.0

        test_keys = sorted(f"{langs[i]}::{vfiles[i]}" for i in test_idx)
        meta = {
            "location_classes": classes,
            "in_features": int(X_clean.shape[1]),
            "hidden_dim": int(args.hidden_dim),
            "target_convention": args.target,
            "trained_on_langs": uniq_langs,
            "scaler_center": final_scaler.center_.tolist(),
            "scaler_scale": final_scaler.scale_.tolist(),
            "ensemble_rf_file": rf_file,
            "mlp_weight": float(legacy_mlp_w),
            "ensemble_seq_file": seq_file,
            "ensemble_xgb_file": xgb_file,
            "blend_weights": best_weights,
            "heldout_test_acc": round(float(bl_test_acc), 2),
            "heldout_test_macro_f1": round(float(bl_test_f1), 2),
            "test_split_video_keys": test_keys,
        }
        if final_seq_scaler is not None and X_seq is not None:
            meta.update({
                "seq_len": int(X_seq.shape[1]),
                "seq_in_features": int(X_seq.shape[2]),
                "seq_hidden_dim": int(args.seq_hidden_dim),
                "seq_scaler_center": final_seq_scaler.center_.tolist(),
                "seq_scaler_scale": final_seq_scaler.scale_.tolist(),
            })

        meta_path = WEIGHTS_DIR / "v8_location_meta.json"
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        saved_files.append(meta_path.name)
        print(f"[Saved] {', '.join(saved_files)}")

        feat_desc = (
            f"`{X_clean.shape[1]}-D` tabular + `({X_seq.shape[1]}x{X_seq.shape[2]})` active-stroke sequence"
            if has_seq else f"`{X_clean.shape[1]}-D` body-normalized Pose + HandLandmarker"
        )
        report_lines = [
            "# Anatomical Location Model Training & Benchmark Report\n",
            f"- **Target Label Convention:** `{args.target}` (`{num_classes}` classes, min_count=`{args.min_count}`)",
            f"- **Features:** {feat_desc}",
            f"- **Dataset Size:** `{len(y)}` total clips (`Train+CV={len(train_cv_idx)}`, `Held-Out Test={len(test_idx)}`)",
            f"- **Selected Production Model:** `{winner_name}` (Held-Out Acc=`{meta['heldout_test_acc']:.2f}%`, Macro-F1=`{meta['heldout_test_macro_f1']:.2f}%`)\n",
            "## 1. Pooled 5-Fold Stratified CV (Zero Leakage)\n",
            "| Model | Accuracy | Macro-F1 | Weighted-F1 |",
            "| :--- | :---: | :---: | :---: |",
        ]
        for mn, ac, mf, wf in cv_rows:
            report_lines.append(f"| {mn} | {ac:.2f}% | {mf:.2f}% | {wf:.2f}% |")
        if lolo_rows:
            report_lines.append("\n## 2. Leave-One-Language-Out (LOLO) Cross-Lingual CV\n")
            if has_seq:
                report_lines.append("| Unseen Language | Test Clips | Seq Acc | MLP Acc | RF(400) Acc | Blend Acc |")
                report_lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
                for hl, n_i, sa, ma, ra, ba in lolo_rows:
                    report_lines.append(f"| {hl} | {n_i} | {sa:.2f}% | {ma:.2f}% | {ra:.2f}% | {ba:.2f}% |")
            else:
                report_lines.append("| Unseen Language | Test Clips | MLP Acc | RF(400) Acc | Blend Acc |")
                report_lines.append("| :--- | :---: | :---: | :---: | :---: |")
                for hl, n_i, _, ma, ra, ba in lolo_rows:
                    report_lines.append(f"| {hl} | {n_i} | {ma:.2f}% | {ra:.2f}% | {ba:.2f}% |")
        if lang_test_rows:
            report_lines.append("\n## 3. Held-Out 20% Test Breakdown by Language\n")
            report_lines.append("| Language | Test Clips | Accuracy | Macro-F1 |")
            report_lines.append("| :--- | :---: | :---: | :---: |")
            for lg, n_l, la, lf in lang_test_rows:
                report_lines.append(f"| {lg} | {n_l} | {la:.2f}% | {lf:.2f}% |")
            if multi_test_msg:
                report_lines.append(f"\n- **Compound Breakdown:** {multi_test_msg}")
        report_lines.append("\n## 4. Held-Out 20% Test Per-Class Report\n```\n" + cls_rep + "\n```")
        (EVAL_DIR / "location_training_report.md").write_text("\n".join(report_lines), encoding="utf-8")
        print(f"[Saved] evaluation/location_training_report.md (total elapsed: {time.time() - t_start:.1f}s)")


if __name__ == "__main__":
    main()
