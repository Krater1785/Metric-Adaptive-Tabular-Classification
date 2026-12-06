"""Diagnostic suite for DA5401: data leakage, overfit/underfit, calibration,
label-shuffle sanity check, permutation importance, and optional learning curves."""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from solution import StudentSolution, choose_threshold


def _ll(y, p):
    return float(log_loss(y, np.clip(p, 1e-6, 1.0 - 1e-6), labels=[0, 1]))


def _norm_cost(y, p, thresh, fp_cost=1.0, fn_cost=10.0):
    y = np.asarray(y, dtype=int)
    pred = (np.asarray(p, dtype=float) >= thresh).astype(int)
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    cost = fp_cost * fp + fn_cost * fn
    trivial = min(fn_cost * int(y.sum()), fp_cost * int((y == 0).sum()))
    return float(cost / max(trivial, 1e-9))


def _uni_auc(s, y, seed):
    """Single-feature AUC. Categoricals use leak-free OOF target encoding."""
    if pd.api.types.is_numeric_dtype(s):
        v = pd.to_numeric(s, errors="coerce")
        v = v.fillna(v.median()).fillna(0.0)
        a = roc_auc_score(y, v)
        return float(max(a, 1.0 - a))
    oof, prior = np.zeros(len(y), dtype=float), float(np.mean(y))
    s = s.astype(str).reset_index(drop=True)
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(s, y):
        st = pd.Series(y[tr]).groupby(s.iloc[tr].values).agg(["sum", "count"])
        mp = (st["sum"] + 20.0 * prior) / (st["count"] + 20.0)
        oof[va] = s.iloc[va].map(mp).fillna(prior).values
    a = roc_auc_score(y, oof)
    return float(max(a, 1.0 - a))


def _load_problem(csv_path):
    df = pd.read_csv(csv_path)
    base = os.path.basename(csv_path).lower()

    # Load companion metadata json if present, otherwise infer DA5401 P1/P2/P3 defaults
    meta_candidates = [
        csv_path.replace("_development.csv", "_metadata.json"),
        csv_path.replace(".csv", "_metadata.json"),
    ]
    meta = {}
    for mp in meta_candidates:
        if os.path.exists(mp):
            with open(mp, "r", encoding="utf-8") as f:
                meta = json.load(f)
            break

    tgt = meta.get("target_column")
    if not tgt:
        tgt = [c for c in df.columns if c != "record_id" and df[c].nunique(dropna=True) == 2][-1]
        meta["target_column"] = tgt
    meta.setdefault("id_columns", ["record_id"] if "record_id" in df.columns else [])

    if "objective" not in meta:
        if "p1" in base:
            meta["objective"] = "roc_auc"
        elif "p2" in base:
            meta["objective"] = "log_loss"
        else:
            meta["objective"] = "decision_cost"
            meta.setdefault("cost_false_positive", 1.0)
            meta.setdefault("cost_false_negative", 10.0)

    y = df[tgt].astype(int).to_numpy()
    X = df.drop(columns=[tgt])
    return X, y, meta


def run_diagnostics(name, X, y, metadata, seed=47, n_repeats=5, do_learning_curve=False):
    rng = np.random.default_rng(seed)
    X = X.copy().reset_index(drop=True)
    y = np.asarray(y, dtype=int)
    obj = metadata.get("objective", "roc_auc")

    print("=" * 72)
    print(f"PROBLEM: {name} | rows={len(X)} | cols={X.shape[1]} | pos_rate={y.mean():.4f} | obj={obj}")
    print("=" * 72)

    # Inject known-useless noise columns as a baseline
    X["__noise_num1__"] = rng.normal(size=len(X))
    X["__noise_num2__"] = rng.normal(size=len(X))
    X["__noise_cat__"] = rng.choice([f"n{i}" for i in range(30)], size=len(X))

    skip = set(["record_id"] + list(metadata.get("id_columns", [])))
    if metadata.get("target_column"):
        skip.add(metadata["target_column"])
    feats = [c for c in X.columns if c not in skip]
    noise = [c for c in feats if c.startswith("__noise")]

    X_tr, X_ho, y_tr, y_ho = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )
    X_tr, X_ho = X_tr.reset_index(drop=True), X_ho.reset_index(drop=True)

    # ---- 1. Univariate signal & leakage suspects ----
    print("\n=== 1. LEAKAGE SUSPECTS (univariate signal, train only) ===")
    rows = []
    for c in feats:
        nun = X_tr[c].nunique(dropna=True)
        rows.append(
            dict(
                feature=c,
                uni_auc=_uni_auc(X_tr[c], y_tr, seed),
                nunique_ratio=nun / len(X_tr),
                missing=float(X_tr[c].isna().mean()),
            )
        )
    uni = pd.DataFrame(rows).sort_values("uni_auc", ascending=False)
    print(uni.head(12).to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    sus = uni[((uni.uni_auc > 0.80) | (uni.nunique_ratio > 0.5)) & (~uni.feature.isin(noise))]
    print("\nFLAG (uni_auc > 0.80 or nunique_ratio > 0.5):", sus.feature.tolist() or "none")

    # ---- 2. Overfit / Underfit & Calibration ----
    print("\n=== 2. OVERFIT / UNDERFIT & CALIBRATION (train vs holdout) ===")
    t0 = time.time()
    m = StudentSolution(seed=seed, verbose=False).fit(X_tr, y_tr, metadata)
    fit_s = time.time() - t0
    p_tr, p_ho = m.predict_proba(X_tr), m.predict_proba(X_ho)
    auc_tr, auc_ho = roc_auc_score(y_tr, p_tr), roc_auc_score(y_ho, p_ho)
    ll_tr, ll_ho = _ll(y_tr, p_tr), _ll(y_ho, p_ho)
    base_ll = _ll(y_ho, np.full(len(y_ho), y_tr.mean()))
    brier_ho = brier_score_loss(y_ho, p_ho)

    sel = getattr(m, "selected_", [])
    sel_str = ", ".join(f"{s['name']}:{s['weight']:.2f}" for s in sel) if sel else "n/a"
    print(f"Fit time={fit_s:.1f}s | Selected=[{sel_str}]")
    print(f"AUC      train={auc_tr:.4f}  holdout={auc_ho:.4f}  gap={auc_tr - auc_ho:+.4f}")
    print(f"LogLoss  train={ll_tr:.4f}  holdout={ll_ho:.4f}  (prior-only={base_ll:.4f})")
    print(f"Calib    mean_pred={p_ho.mean():.4f} vs pos_rate={y_ho.mean():.4f} | Brier={brier_ho:.4f}")

    if obj == "decision_cost":
        fp = float(metadata.get("cost_false_positive", 1.0))
        fn = float(metadata.get("cost_false_negative", 10.0))
        t_mod = m.get_threshold()
        t_bayes = fp / (fp + fn)
        t_oracle = choose_threshold(y_ho, p_ho, fp, fn)
        print(
            f"Cost     model(t={t_mod:.4f})={_norm_cost(y_ho, p_ho, t_mod, fp, fn):.4f} | "
            f"bayes(t={t_bayes:.4f})={_norm_cost(y_ho, p_ho, t_bayes, fp, fn):.4f} | "
            f"oracle(t={t_oracle:.4f})={_norm_cost(y_ho, p_ho, t_oracle, fp, fn):.4f}"
        )

    if auc_tr - auc_ho > 0.05:
        print("FLAG: big train/holdout gap -> overfitting (or TE leak)")
    if auc_ho < 0.60 or ll_ho > 0.99 * base_ll:
        print("FLAG: holdout barely beats baseline -> underfitting or weak signal")

    # ---- 3. Label shuffle sanity check ----
    print("\n=== 3. LABEL SHUFFLE (should be ~0.50 AUC) ===")
    y_shuf = rng.permutation(y_tr)
    ms = StudentSolution(seed=seed, verbose=False).fit(X_tr, y_shuf, metadata)
    auc_s = roc_auc_score(y_ho, ms.predict_proba(X_ho))
    print(f"Holdout AUC with shuffled train labels = {auc_s:.4f}")
    if abs(auc_s - 0.5) > 0.04:
        print("FLAG: far from 0.5 -> pipeline or split is leaking")

    # ---- 4. Permutation importance on holdout ----
    print("\n=== 4. PERMUTATION IMPORTANCE (holdout, drop in AUC & rise in LogLoss) ===")
    imp = []
    for c in feats:
        d_auc, d_ll = [], []
        for _ in range(n_repeats):
            Xp = X_ho.copy()
            Xp[c] = rng.permutation(Xp[c].values)
            pp = m.predict_proba(Xp)
            d_auc.append(auc_ho - roc_auc_score(y_ho, pp))
            d_ll.append(_ll(y_ho, pp) - ll_ho)
        imp.append(
            dict(
                feature=c,
                d_auc=float(np.mean(d_auc)),
                d_auc_std=float(np.std(d_auc)),
                d_logloss=float(np.mean(d_ll)),
            )
        )
    imp = pd.DataFrame(imp).sort_values("d_auc", ascending=False)
    print(imp.head(15).to_string(index=False, float_format=lambda v: f"{v:+.4f}"))

    noise_max = float(imp[imp.feature.isin(noise)].d_auc.max())
    real = imp[~imp.feature.isin(noise)]
    useless = real[real.d_auc <= max(noise_max, 0.0)].feature.tolist()
    print(f"\nNoise-column max d_auc = {noise_max:+.4f}")
    print("Noise columns in top 5:", [f for f in imp.head(5).feature if f in noise] or "none")
    print(f"FLAG: {len(useless)}/{len(real)} real features <= noise: {useless}")

    # ---- 5. Optional stratified learning curve ----
    if do_learning_curve:
        print("\n=== 5. LEARNING CURVE (holdout, stratified) ===")
        for frac in (0.25, 0.50, 0.75, 1.00):
            if frac < 1.0:
                X_sub, _, y_sub, _ = train_test_split(
                    X_tr, y_tr, train_size=frac, stratify=y_tr, random_state=seed
                )
            else:
                X_sub, y_sub = X_tr, y_tr
            mm = StudentSolution(seed=seed, verbose=False).fit(
                X_sub.reset_index(drop=True), y_sub, metadata
            )
            p_sub = mm.predict_proba(X_ho)
            print(
                f"n={len(y_sub):6d}  holdout AUC={roc_auc_score(y_ho, p_sub):.4f}  "
                f"LogLoss={_ll(y_ho, p_sub):.4f}"
            )

    return dict(uni=uni, imp=imp, auc_tr=auc_tr, auc_ho=auc_ho, ll_ho=ll_ho, auc_shuffle=auc_s)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data_dir", nargs="?", default="public_data")
    parser.add_argument("--problem", default="all", help="p1, p2, p3, or all")
    parser.add_argument("--repeats", type=int, default=5, help="Permutation repeats")
    parser.add_argument("--lc", action="store_true", help="Include learning curve")
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.data_dir, "*development*.csv")))
    if args.problem != "all":
        files = [f for f in files if args.problem.lower() in os.path.basename(f).lower()]
    if not files:
        raise FileNotFoundError(f"No development CSVs found in {args.data_dir} for {args.problem}")

    for f in files:
        X, y, meta = _load_problem(f)
        run_diagnostics(
            os.path.basename(f),
            X,
            y,
            meta,
            n_repeats=args.repeats,
            do_learning_curve=args.lc,
        )


if __name__ == "__main__":
    main()