"""Reusable, leak-free binary classification framework for DA5401 (Improved Run 16)."""
from __future__ import annotations

import re
import time
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer, SplineTransformer
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore", category=UserWarning)

SEED = 47
MISSING_SENTINEL = "__MISSING__"
RARE_SENTINEL = "__RARE__"
_ID_NAMES = {"id", "record_id", "row_id", "rowid", "index", "idx", "uuid", "unnamed: 0"}
_DATE_RE = re.compile(r"^\s*\d{4}[-/]\d{1,2}[-/]\d{1,2}")


def _logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def _loss(metric, y, p):
    if metric == "roc_auc":
        return 1.0 - float(roc_auc_score(y, p))
    return float(log_loss(y, np.clip(p, 1e-6, 1.0 - 1e-6), labels=[0, 1]))


def _smooth_curve(c, w):
    c = np.asarray(c, dtype=float)
    if w <= 1 or len(c) <= w:
        return c
    k = np.ones(w) / w
    return np.convolve(np.pad(c, (w // 2, w - 1 - w // 2), mode="edge"), k, mode="valid")


def _cost_curve(y, p, grid, fp_cost=1.0, fn_cost=10.0):
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    order = np.argsort(p, kind="stable")
    ps, ys = p[order], y[order]
    cum_pos = np.concatenate([[0], np.cumsum(ys)])
    n, n_pos = len(y), int(ys.sum())
    idx = np.searchsorted(ps, grid, side="left")  # >= rule: strictly below threshold -> 0
    fn = cum_pos[idx]
    tp = n_pos - fn
    fp = (n - idx) - tp
    return fp_cost * fp + fn_cost * fn


def choose_threshold(y, p, fp_cost=1.0, fn_cost=10.0):
    """Smoothed empirical cost minimiser hedged 50/50 with Bayes threshold + trivial fallback."""
    y = np.asarray(y, dtype=int)
    p = np.asarray(p, dtype=float)
    n, n_pos = len(y), int(y.sum())
    t_bayes = fp_cost / (fp_cost + fn_cost)
    grid = np.unique(np.concatenate([np.quantile(p, np.linspace(0.02, 0.98, 193)), [t_bayes]]))
    cost = _cost_curve(y, p, grid, fp_cost, fn_cost)
    t_emp = float(grid[int(np.argmin(_smooth_curve(cost, 11)))])
    t = 0.5 * (t_emp + t_bayes)
    c_t = float(_cost_curve(y, p, np.array([t]), fp_cost, fn_cost)[0])
    c_none = fn_cost * n_pos
    c_all = fp_cost * (n - n_pos)
    if c_t >= min(c_none, c_all):
        t = 1.0 if c_none <= c_all else 0.0
    return float(np.clip(t, 0.0, 1.0))


def _fit_logit_stack(Z, y, ridge=1e-3):
    """Joint logit stacking + Platt calibration: min log-loss of expit(b + Z @ w), w >= 0."""
    n, K = Z.shape
    y = np.asarray(y, dtype=float)
    w0 = np.full(K, 1.0 / K)

    def f(theta):
        b, w = theta[0], theta[1:]
        s = b + Z @ w
        loss = np.mean(np.logaddexp(0.0, s) - y * s) + ridge * np.sum((w - w0) ** 2)
        r = (expit(s) - y) / n
        return loss, np.concatenate([[r.sum()], Z.T @ r + 2.0 * ridge * (w - w0)])

    bounds = [(None, None)] + [(0.0, None)] * K
    res = minimize(f, np.concatenate([[0.0], w0]), jac=True, method="L-BFGS-B", bounds=bounds)
    return float(res.x[0]), res.x[1:].copy()


def _fit_te_map(X_df, y, cat_cols, m=20.0):
    prior = float(np.mean(y))
    te_map = {}
    y_series = pd.Series(y, index=X_df.index, dtype=float)
    for c in cat_cols:
        stats = y_series.groupby(X_df[c], observed=False).agg(["sum", "count"])
        smooth = (stats["sum"] + m * prior) / (stats["count"] + m)
        te_map[c] = smooth.to_dict()
    return te_map, prior


def _apply_te_map(X_df, te_map, prior, cat_cols):
    if not cat_cols:
        return X_df
    new_cols = {
        f"{c}__te": X_df[c].map(te_map[c]).fillna(prior).astype(np.float32)
        for c in cat_cols
    }
    return pd.concat([X_df, pd.DataFrame(new_cols, index=X_df.index)], axis=1)


def _oof_te_frame(X_df, y, cat_cols, seed, n_splits=5, m=20.0):
    """Leak-free OOF target encoding for a training frame."""
    if not cat_cols:
        return X_df
    te_cols = {f"{c}__te": np.empty(len(y), dtype=np.float32) for c in cat_cols}
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr_i, va_i in skf.split(X_df, y):
        imap, iprior = _fit_te_map(X_df.iloc[tr_i], y[tr_i], cat_cols, m=m)
        for c in cat_cols:
            te_cols[f"{c}__te"][va_i] = (
                X_df.iloc[va_i][c].map(imap[c]).fillna(iprior).to_numpy(dtype=np.float32)
            )
    return pd.concat([X_df, pd.DataFrame(te_cols, index=X_df.index)], axis=1)


def _build_fold_te_frames(X_raw, y, folds, high_cat_cols, seed, m=20.0):
    """Leak-free OOF target encoding only for high-cardinality (>12) categoricals."""
    fold_tr_frames, fold_va_frames = [], []
    if not high_cat_cols:
        for tr, va in folds:
            fold_tr_frames.append(X_raw.iloc[tr])
            fold_va_frames.append(X_raw.iloc[va])
        return fold_tr_frames, fold_va_frames

    for tr, va in folds:
        X_tr, y_tr, X_va = X_raw.iloc[tr], y[tr], X_raw.iloc[va]
        te_map, prior = _fit_te_map(X_tr, y_tr, high_cat_cols, m=m)
        X_va_te = _apply_te_map(X_va, te_map, prior, high_cat_cols)
        X_tr_te = _oof_te_frame(X_tr, y_tr, high_cat_cols, seed=seed, n_splits=4, m=m)
        fold_tr_frames.append(X_tr_te)
        fold_va_frames.append(X_va_te)
    return fold_tr_frames, fold_va_frames


def _candidate_configs():
    return [
        dict(
            name="lgbm_l4",
            family="lightgbm",
            params=dict(
                num_leaves=4,
                min_child_samples=40,
                reg_alpha=0.1,
                reg_lambda=5.0,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.5,
                learning_rate=0.03,
                n_estimators=2000,
                cat_smooth=20,
                min_data_per_group=50,
                max_cat_to_onehot=8,
            ),
        ),
        dict(
            name="lgbm_l7",
            family="lightgbm",
            params=dict(
                num_leaves=7,
                min_child_samples=40,
                reg_alpha=0.1,
                reg_lambda=5.0,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.6,
                learning_rate=0.03,
                n_estimators=2000,
                cat_smooth=20,
                min_data_per_group=50,
                max_cat_to_onehot=8,
            ),
        ),
        dict(
            name="lgbm_l15",
            family="lightgbm",
            params=dict(
                num_leaves=15,
                min_child_samples=40,
                reg_lambda=5.0,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.7,
                learning_rate=0.03,
                n_estimators=2000,
                cat_smooth=20,
                min_data_per_group=50,
                max_cat_to_onehot=8,
            ),
        ),
        dict(
            name="lgbm_et",
            family="lightgbm_et",
            params=dict(
                extra_trees=True,
                num_leaves=15,
                min_child_samples=40,
                reg_lambda=10.0,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.7,
                learning_rate=0.03,
                n_estimators=2000,
            ),
        ),
        dict(
            name="xgb_d2",
            family="xgboost",
            params=dict(
                max_depth=2,
                min_child_weight=15,
                reg_alpha=0.1,
                reg_lambda=10.0,
                subsample=0.8,
                colsample_bytree=0.5,
                learning_rate=0.03,
                n_estimators=2000,
                max_cat_to_onehot=8,
            ),
        ),
        dict(
            name="xgb_d4",
            family="xgboost",
            params=dict(
                max_depth=4,
                min_child_weight=20,
                reg_lambda=10.0,
                subsample=0.8,
                colsample_bytree=0.6,
                learning_rate=0.03,
                n_estimators=2000,
                max_cat_to_onehot=8,
            ),
        ),
        dict(
            name="cat_d4",
            family="catboost",
            params=dict(
                depth=4,
                l2_leaf_reg=5.0,
                learning_rate=0.05,
                iterations=1500,
                border_count=128,
                max_ctr_complexity=1,
                one_hot_max_size=10,
                bootstrap_type="Bernoulli",
                subsample=0.8,
                rsm=0.8,
            ),
        ),
        dict(
            name="cat_d6",
            family="catboost",
            params=dict(
                depth=6,
                l2_leaf_reg=10.0,
                learning_rate=0.05,
                iterations=1500,
                border_count=128,
                max_ctr_complexity=2,
                one_hot_max_size=10,
                bootstrap_type="Bernoulli",
                subsample=0.8,
                rsm=0.6,
                random_strength=2.0,
            ),
        ),
        dict(
            name="lr_spline",
            family="lr_spline",
            params=dict(C_grid=[0.1, 1.0, 10.0, 50.0, 200.0]),
        ),
    ]


class StudentSolution:
    def __init__(self, seed=SEED, n_splits=5, threads=4, verbose=True):
        self.seed = seed
        self.n_splits = n_splits
        self.threads = threads
        self.verbose = verbose
        self.threshold_ = 0.5
        self.constant_ = None

    @staticmethod
    def _parse_date(s):
        return pd.to_datetime(s, errors="coerce", utc=True).dt.tz_localize(None)

    def _clean(self, X, fit=False, metadata=None):
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X)
        X = X.reset_index(drop=True)
        n = len(X)

        if fit:
            metadata = metadata or {}
            drop_set = set(_ID_NAMES) | {str(c).strip().lower() for c in metadata.get("id_columns", [])}
            if metadata.get("target_column"):
                drop_set.add(str(metadata["target_column"]).strip().lower())

            self.raw_num_ = []
            self.date_cols_ = []
            self.date_hour_ = {}
            self.cat_ = []
            self.cat_vocabs_ = {}
            self.cat_has_rare_ = {}
            self.high_cat_ = []

            for c in X.columns:
                if str(c).strip().lower() in drop_set:
                    continue
                s = X[c]
                nn = int(s.notna().sum())
                if nn == 0:
                    continue
                if pd.api.types.is_bool_dtype(s):
                    self.raw_num_.append(c)
                elif pd.api.types.is_numeric_dtype(s):
                    v = s.dropna()
                    nu = v.nunique()
                    if nu <= 1 and nn == n:
                        continue
                    if pd.api.types.is_integer_dtype(s) and nn == n and nu == n and (v.max() - v.min() + 1) == n:
                        continue
                    self.raw_num_.append(c)
                elif pd.api.types.is_datetime64_any_dtype(s):
                    self.date_cols_.append(c)
                else:
                    so = s.dropna().astype(object)
                    conv = pd.to_numeric(so, errors="coerce")
                    if conv.notna().mean() >= 0.95:
                        if conv.nunique() <= 1 and nn == n:
                            continue
                        self.raw_num_.append(c)
                        continue
                    if so.astype(str).head(2000).str.match(_DATE_RE).mean() >= 0.95:
                        if self._parse_date(so).notna().mean() >= 0.9:
                            self.date_cols_.append(c)
                            continue
                    nu = so.astype(str).nunique()
                    if nu <= 1 and nn == n:
                        continue
                    if nu > 50 and nu > 0.5 * nn:
                        continue
                    self.cat_.append(c)

            for c in self.date_cols_:
                self.date_hour_[c] = bool(self._parse_date(X[c]).dt.hour.nunique() > 1)

        out = {}
        num_cols = []
        for c in self.raw_num_:
            if c in X.columns:
                v = pd.to_numeric(X[c], errors="coerce").replace([np.inf, -np.inf], np.nan)
            else:
                v = pd.Series(np.nan, index=X.index, dtype=float)
            out[c] = v
            num_cols.append(c)

        epoch = pd.Timestamp("1970-01-01")
        for c in self.date_cols_:
            if c in X.columns:
                d = self._parse_date(X[c])
                out[f"{c}__days"] = ((d - epoch).dt.total_seconds() / 86400.0).astype(float)
                out[f"{c}__month"] = d.dt.month.astype(float)
                out[f"{c}__dow"] = d.dt.dayofweek.astype(float)
                num_cols.extend([f"{c}__days", f"{c}__month", f"{c}__dow"])
                if self.date_hour_.get(c):
                    out[f"{c}__hour"] = d.dt.hour.astype(float)
                    num_cols.append(f"{c}__hour")
            else:
                for suf in ("__days", "__month", "__dow") + (("__hour",) if self.date_hour_.get(c) else ()):
                    out[f"{c}{suf}"] = pd.Series(np.nan, index=X.index, dtype=float)
                    num_cols.append(f"{c}{suf}")

        if fit:
            self.num_ = list(num_cols)
            rare_thr = max(5, int(0.003 * n))

        for c in self.cat_:
            if c in X.columns:
                s = X[c].astype(object).where(X[c].notna(), MISSING_SENTINEL).astype(str)
            else:
                s = pd.Series(MISSING_SENTINEL, index=X.index, dtype=str)
            if fit:
                vc = s.value_counts()
                keep = set(vc[vc >= rare_thr].index)
                if not keep:
                    keep = {vc.index[0]}
                has_rare = len(keep) < len(vc)
                self.cat_has_rare_[c] = has_rare
                if has_rare:
                    s = s.where(s.isin(keep), RARE_SENTINEL)
                vocab = sorted(keep | {MISSING_SENTINEL} | ({RARE_SENTINEL} if has_rare else set()))
                self.cat_vocabs_[c] = vocab
                if len(vocab) > 12:
                    self.high_cat_.append(c)
            else:
                fallback = RARE_SENTINEL if self.cat_has_rare_.get(c) else MISSING_SENTINEL
                s = s.where(s.isin(self.cat_vocabs_[c]), fallback)
            out[c] = s

        df = pd.DataFrame(out, index=X.index)
        n_miss = df[self.num_].isna().sum(axis=1) if self.num_ else pd.Series(0, index=X.index)
        if self.cat_:
            n_miss = n_miss + (df[self.cat_] == MISSING_SENTINEL).sum(axis=1)
        df["__n_missing__"] = n_miss.astype(np.float32)
        return df

    def _as_category_frame(self, X):
        if not self.cat_:
            return X
        Xc = X.copy()
        for c in self.cat_:
            Xc[c] = pd.Categorical(Xc[c], categories=self.cat_vocabs_[c])
        return Xc

    def _build_spline_prep(self, X_df):
        num_cols = [c for c in X_df.columns if c not in self.cat_]
        transformers = []
        if num_cols:
            n_q = int(min(1000, max(10, len(X_df))))
            transformers.append(
                (
                    "num",
                    Pipeline(
                        [
                            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                            (
                                "qt",
                                QuantileTransformer(
                                    n_quantiles=n_q,
                                    output_distribution="uniform",
                                    random_state=self.seed,
                                ),
                            ),
                            (
                                "spline",
                                SplineTransformer(
                                    n_knots=5,
                                    degree=3,
                                    knots="uniform",
                                    extrapolation="constant",
                                    include_bias=False,
                                ),
                            ),
                        ]
                    ),
                    num_cols,
                )
            )
        if self.cat_:
            transformers.append(
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore", max_categories=30, sparse_output=True),
                    self.cat_,
                )
            )
        return ColumnTransformer(transformers, remainder="drop")

    def _fit_fold_gbdt(self, family, params, X_tr, y_tr, X_va, y_va):
        is_auc = self.metric_ == "roc_auc"
        if family in ("lightgbm", "lightgbm_et"):
            import lightgbm as lgb

            model = lgb.LGBMClassifier(
                **params,
                metric="auc" if is_auc else "binary_logloss",
                verbosity=-1,
                n_jobs=self.threads,
                random_state=self.seed,
                deterministic=True,
                force_col_wise=True,
            )
            model.fit(
                X_tr,
                y_tr,
                eval_set=[(X_va, y_va)],
                callbacks=[lgb.early_stopping(70, verbose=False)],
            )
            best_iter = getattr(model, "best_iteration_", params["n_estimators"]) or params["n_estimators"]
            return model, int(max(10, best_iter))

        if family == "xgboost":
            from xgboost import XGBClassifier

            model = XGBClassifier(
                **params,
                n_jobs=self.threads,
                random_state=self.seed,
                tree_method="hist",
                enable_categorical=True,
                eval_metric="auc" if is_auc else "logloss",
                early_stopping_rounds=70,
            )
            model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            best_iter = getattr(model, "best_iteration", params["n_estimators"] - 1) + 1
            return model, int(max(10, best_iter))

        if family == "catboost":
            from catboost import CatBoostClassifier

            model = CatBoostClassifier(
                **params,
                cat_features=self.cat_,
                random_seed=self.seed,
                thread_count=self.threads,
                verbose=False,
                allow_writing_files=False,
                loss_function="Logloss",
                eval_metric="AUC" if is_auc else "Logloss",
                early_stopping_rounds=60,
            )
            model.fit(X_tr, y_tr, eval_set=(X_va, y_va), use_best_model=True)
            best_iter = model.get_best_iteration() or params["iterations"]
            return model, int(max(10, best_iter))

        raise ValueError(f"Unknown GBDT family: {family}")

    def _fit_final_model(self, family, params, n_iter, X_raw, X_cat, y, seed):
        if family in ("lightgbm", "lightgbm_et"):
            import lightgbm as lgb

            p = dict(params, n_estimators=n_iter)
            return lgb.LGBMClassifier(
                **p,
                verbosity=-1,
                n_jobs=self.threads,
                random_state=seed,
                deterministic=True,
                force_col_wise=True,
            ).fit(X_cat, y)

        if family == "xgboost":
            from xgboost import XGBClassifier

            p = dict(params, n_estimators=n_iter)
            return XGBClassifier(
                **p,
                n_jobs=self.threads,
                random_state=seed,
                tree_method="hist",
                enable_categorical=True,
                eval_metric="logloss",
            ).fit(X_cat, y, verbose=False)

        if family == "catboost":
            from catboost import CatBoostClassifier

            p = dict(params, iterations=n_iter)
            return CatBoostClassifier(
                **p,
                cat_features=self.cat_,
                random_seed=seed,
                thread_count=self.threads,
                verbose=False,
                allow_writing_files=False,
                loss_function="Logloss",
            ).fit(X_raw, y)

        if family == "lr_spline":
            prep = self._build_spline_prep(X_raw)
            return Pipeline(
                [
                    ("prep", prep),
                    ("clf", LogisticRegression(C=params["C"], solver="lbfgs", max_iter=1000)),
                ]
            ).fit(X_raw, y)

        raise ValueError(f"Unknown family: {family}")

    def fit(self, X, y, metadata):
        t_start = time.time()
        self.metadata_ = dict(metadata or {})
        self.metric_ = self.metadata_.get("objective", self.metadata_.get("metric", "roc_auc"))
        if self.metric_ not in ("roc_auc", "log_loss", "decision_cost"):
            self.metric_ = "roc_auc" if self.metadata_.get("greater_is_better") else "log_loss"

        fp = self.metadata_.get("cost_false_positive")
        fn = self.metadata_.get("cost_false_negative")
        self.fp_cost_ = float(self.metadata_.get("fp_cost", 1.0) if fp is None else fp)
        self.fn_cost_ = float(self.metadata_.get("fn_cost", 10.0) if fn is None else fn)

        y = np.asarray(y, dtype=int).ravel()
        n = len(y)
        pos_rate = float(y.mean()) if n else 0.5
        self.prior_ = float(np.clip(pos_rate, 1e-4, 1.0 - 1e-4))
        self.constant_ = None
        self.selected_ = []
        self.iso_ = None

        if y.sum() < 2 or (n - y.sum()) < 2 or X.shape[1] == 0:
            self.constant_ = self.prior_
            self.threshold_ = (1.0 if self.fn_cost_ * pos_rate < self.fp_cost_ * (1.0 - pos_rate) else 0.0) if self.metric_ == "decision_cost" else 0.5
            return self

        X_raw = self._clean(X, fit=True, metadata=self.metadata_)
        n_splits = int(max(2, min(self.n_splits, int(min(y.sum(), n - y.sum())))))
        folds = list(
            StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed).split(X_raw, y)
        )

        tr_raw_folds, va_raw_folds = _build_fold_te_frames(
            X_raw, y, folds, self.high_cat_, seed=self.seed, m=20.0
        )
        tr_cat_folds = [self._as_category_frame(df) for df in tr_raw_folds]
        va_cat_folds = [self._as_category_frame(df) for df in va_raw_folds]

        results = []
        for cfg in _candidate_configs():
            t0 = time.time()
            family = cfg["family"]
            if family == "lr_spline":
                fold_mats = []
                for k in range(n_splits):
                    prep = self._build_spline_prep(tr_raw_folds[k])
                    fold_mats.append(
                        (
                            prep.fit_transform(tr_raw_folds[k]),
                            prep.transform(va_raw_folds[k]),
                        )
                    )
                best_c, best_loss, best_oof = None, np.inf, None
                for C in cfg["params"]["C_grid"]:
                    oof = np.empty(n, dtype=float)
                    for k, (tr, va) in enumerate(folds):
                        clf = LogisticRegression(C=C, solver="lbfgs", max_iter=1000).fit(
                            fold_mats[k][0], y[tr]
                        )
                        oof[va] = np.clip(clf.predict_proba(fold_mats[k][1])[:, 1], 1e-6, 1.0 - 1e-6)
                    ls = _loss(self.metric_, y, oof)
                    if ls < best_loss:
                        best_c, best_loss, best_oof = C, ls, oof
                results.append(
                    dict(
                        name=cfg["name"],
                        family=family,
                        params={"C": best_c},
                        n_iter=1,
                        loss=best_loss,
                        oof=best_oof,
                    )
                )
                if self.verbose:
                    print(
                        f"  {cfg['name']:10s} C={best_c:<4g} loss={best_loss:.5f} "
                        f"auc={roc_auc_score(y, best_oof):.5f} ll={log_loss(y, best_oof):.5f} ({time.time() - t0:.1f}s)",
                        flush=True,
                    )
                continue

            use_cat = family in ("lightgbm", "lightgbm_et", "xgboost")
            tr_list = tr_cat_folds if use_cat else tr_raw_folds
            va_list = va_cat_folds if use_cat else va_raw_folds

            oof = np.empty(n, dtype=float)
            iters = []
            with threadpool_limits(limits=self.threads):
                for k, (tr, va) in enumerate(folds):
                    m, b_iter = self._fit_fold_gbdt(
                        family, cfg["params"], tr_list[k], y[tr], va_list[k], y[va]
                    )
                    oof[va] = np.clip(m.predict_proba(va_list[k])[:, 1], 1e-6, 1.0 - 1e-6)
                    iters.append(b_iter)

            ls = _loss(self.metric_, y, oof)
            n_iter = int(round(1.1 * float(np.mean(iters)))) + 5
            results.append(
                dict(
                    name=cfg["name"],
                    family=family,
                    params=cfg["params"],
                    n_iter=n_iter,
                    loss=ls,
                    oof=oof,
                )
            )
            if self.verbose:
                print(
                    f"  {cfg['name']:10s} it={n_iter:<4d} loss={ls:.5f} "
                    f"auc={roc_auc_score(y, oof):.5f} ll={log_loss(y, oof):.5f} ({time.time() - t0:.1f}s)",
                    flush=True,
                )

        # Keep top 2 per family to allow depth blending while limiting collinearity
        by_family = {}
        for r in results:
            by_family.setdefault(r["family"], []).append(r)
        pool = []
        for items in by_family.values():
            items.sort(key=lambda r: r["loss"])
            pool.extend(items[:2])
        pool.sort(key=lambda r: r["loss"])

        # 3x5 repeated nested CV with greedy forward selection over logit stacks
        Z = np.column_stack([_logit(r["oof"]) for r in pool])
        K = len(pool)

        n_reps = 3
        rep_splits = [
            list(StratifiedKFold(n_splits=5, shuffle=True, random_state=self.seed + 77 + rep).split(Z, y))
            for rep in range(n_reps)
        ]

        def _eval_subset(cols):
            rep_preds = np.empty((n_reps, n), dtype=float)
            for rep, r_folds in enumerate(rep_splits):
                for tr, va in r_folds:
                    b_k, w_k = _fit_logit_stack(Z[tr][:, cols], y[tr], ridge=1e-3)
                    rep_preds[rep, va] = expit(b_k + Z[va][:, cols] @ w_k)
            ls = float(np.mean([_loss(self.metric_, y, rep_preds[rep]) for rep in range(n_reps)]))
            return ls, rep_preds.mean(axis=0)

        best_cols = [0]
        best_loss, final_oof = _eval_subset(best_cols)
        while len(best_cols) < K:
            cand_loss, cand_j, cand_oof = best_loss, None, None
            for j in range(K):
                if j in best_cols:
                    continue
                ls, oof_c = _eval_subset(best_cols + [j])
                if ls < cand_loss - 1e-6:
                    cand_loss, cand_j, cand_oof = ls, j, oof_c
            if cand_j is None:
                break
            best_cols = best_cols + [cand_j]
            best_loss, final_oof = cand_loss, cand_oof

        b, w = _fit_logit_stack(Z[:, best_cols], y, ridge=1e-3)
        keep = [c for c, wi in zip(best_cols, w) if wi >= 0.03 * w.sum()]
        if keep and len(keep) < len(best_cols):
            b, w = _fit_logit_stack(Z[:, keep], y, ridge=1e-3)
            best_cols = keep
        pool = [pool[i] for i in best_cols]
        self.stack_b_, self.stack_w_ = float(b), w

        # Optional isotonic recalibration for log_loss only if nested CV improves by > 5e-4
        if self.metric_ == "log_loss" and n >= 2000:
            iso_oof = np.empty(n, dtype=float)
            for tr, va in folds:
                iso = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip").fit(
                    final_oof[tr], y[tr]
                )
                iso_oof[va] = iso.predict(final_oof[va])
            if _loss(self.metric_, y, final_oof) - _loss(self.metric_, y, iso_oof) > 5e-4:
                self.iso_ = IsotonicRegression(y_min=1e-6, y_max=1.0 - 1e-6, out_of_bounds="clip").fit(
                    final_oof, y
                )
                final_oof = iso_oof

        # Smoothed honest OOF threshold hedged 50/50 with Bayes + trivial fallback
        if self.metric_ == "decision_cost":
            self.threshold_ = choose_threshold(y, final_oof, self.fp_cost_, self.fn_cost_)
        else:
            self.threshold_ = 0.5

        # Leak-free full-data multi-seed refit (100% of rows; OOF TE for train, full map for serve)
        self.full_te_map_, self.full_prior_ = _fit_te_map(X_raw, y, self.high_cat_, m=20.0)
        X_full_raw = _oof_te_frame(X_raw, y, self.high_cat_, seed=self.seed, n_splits=5, m=20.0)
        X_full_cat = self._as_category_frame(X_full_raw)

        self.selected_ = []
        with threadpool_limits(limits=self.threads):
            for r, w_i in zip(pool, self.stack_w_):
                fam = r["family"]
                n_seeds = 1 if fam == "lr_spline" else (2 if fam == "catboost" else 4)
                models = [
                    self._fit_final_model(
                        fam, r["params"], r["n_iter"], X_full_raw, X_full_cat, y, self.seed + 101 * s
                    )
                    for s in range(n_seeds)
                ]
                self.selected_.append(dict(name=r["name"], family=fam, weight=float(w_i), models=models))

        if self.verbose:
            summary = ", ".join(f"{s['name']}:{s['weight']:.2f}" for s in self.selected_)
            print(
                f"  -> Selected [{summary}] stack_loss={best_loss:.5f} b={self.stack_b_:.3f} "
                f"iso={self.iso_ is not None} thresh={self.threshold_:.4f} total={time.time() - t_start:.1f}s",
                flush=True,
            )
        return self

    def predict_proba(self, X, metadata=None):
        if self.constant_ is not None or not self.selected_:
            return np.full(len(X), self.prior_ if self.constant_ is None else self.constant_)

        X_raw = self._clean(X, fit=False)
        X_raw = _apply_te_map(X_raw, self.full_te_map_, self.full_prior_, self.high_cat_)
        need_cat = any(s["family"] in ("lightgbm", "lightgbm_et", "xgboost") for s in self.selected_)
        X_cat = self._as_category_frame(X_raw) if need_cat else None

        logits = []
        with threadpool_limits(limits=self.threads):
            for entry in self.selected_:
                fam = entry["family"]
                X_in = X_cat if fam in ("lightgbm", "lightgbm_et", "xgboost") else X_raw
                zs = [_logit(m.predict_proba(X_in)[:, 1]) for m in entry["models"]]
                logits.append(np.mean(zs, axis=0))

        Z = np.column_stack(logits)
        p = expit(self.stack_b_ + Z @ self.stack_w_)
        if self.iso_ is not None:
            p = self.iso_.predict(p)
        p = np.nan_to_num(np.asarray(p, dtype=float), nan=self.prior_)
        return np.clip(p, 1e-6, 1.0 - 1e-6)

    def get_threshold(self):
        return float(np.clip(self.threshold_, 0.0, 1.0))