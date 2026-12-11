"""
analyze_common.py  --  shared code for analyze_per_stock.py and analyze_pooled.py
THROWAWAY ANALYSIS TOOL (not the final pipeline, saves nothing).

For ONE stock it prints, per horizon (1, 5, 10 days):
  1. Honest validation numbers (out-of-fold, inside the TRAIN period only) for
     the 4 classifiers + baselines: log loss, AUC, accuracy, precision, recall,
     F1, Brier, confusion matrix, and a verdict (random / weak edge / good).
  2. The 80% price-range check: coverage and width, quantile Gradient Boosting
     vs the volatility baseline.
  3. The latest prediction for the stock: P(UP)/P(DOWN) from each model and the
     price range in Rs.
The TEST block (last 25% of dates) is never used unless USE_TEST = True.

"Out-of-fold" = learn on the past part, score the next part, repeat 5 times
(expanding window, gap = horizon rows). The model never scores rows it learned from.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, brier_score_loss, confusion_matrix, f1_score,
                             log_loss, make_scorer, mean_pinball_loss, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from split_data import (FEATURES, FREEZE_DATE, SYMBOLS, classification_rows, compute_cutoff_date,
                        load_all, make_split, regression_rows)

RANDOM_STATE = 42
MODELS = ["logreg", "rf", "xgb", "svm"]          # FINAL, CLAUDE.md section 9
MODEL_LABEL = {"logreg": "Logistic Regression", "rf": "Random Forest",
               "xgb": "XGBoost", "svm": "SVM (RBF)"}
ALPHAS = (0.1, 0.9)                              # 10th and 90th percentile -> 80% range
Z80 = 1.28
CAP_1D = 0.10
UNCERTAIN_BAND = (0.48, 0.52)                    # FINAL 2026-11-21 (point 6): 48-52%


# ------------------------------------------------------------------ splitters
# A splitter takes the row dates and a gap, and returns a list of (train_idx, val_idx).
def row_splits(dates, gap, n_splits=5):
    """per_stock: one row per date, so plain TimeSeriesSplit (CLAUDE.md section 9)."""
    return list(TimeSeriesSplit(n_splits=n_splits, gap=gap).split(np.zeros(len(dates))))


def date_splits(dates, gap, n_splits=5):
    """pooled: stacked rows from 20 stocks. Splits by DATE blocks, never by stock.
    Distinct dates are cut into n_splits+1 blocks; fold k trains on all rows before
    block k (minus `gap` dates) and validates on block k."""
    dates = np.asarray(dates)
    uniq = np.unique(dates)
    rank = np.searchsorted(uniq, dates)           # which distinct date each row sits on
    edges = np.linspace(0, len(uniq), n_splits + 2).astype(int)
    splits = []
    for k in range(1, n_splits + 1):
        v0, v1 = edges[k], edges[k + 1]
        train_end = v0 - gap
        if train_end <= 0:
            continue
        splits.append((np.where(rank < train_end)[0], np.where((rank >= v0) & (rank < v1))[0]))
    return splits


# ------------------------------------------------------------ classifier models
def classifier_pipeline(name):
    """Same models and same small regularised grids as train_per_stock.py."""
    if name == "logreg":
        model, grid = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE), {"model__C": [0.01, 0.1, 1.0]}
    elif name == "rf":
        model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1)
        grid = {"model__max_depth": [3, 5], "model__min_samples_leaf": [20, 50]}
    elif name == "xgb":
        model = XGBClassifier(n_estimators=100, eval_metric="logloss", random_state=RANDOM_STATE, verbosity=0)
        grid = {"model__max_depth": [2, 3], "model__learning_rate": [0.05, 0.1]}
    elif name == "svm":
        model = SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)
        grid = {"model__C": [0.1, 1.0], "model__gamma": ["scale"]}
    else:
        raise ValueError(name)
    pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", model)])
    return pipe, grid


def thin_for_svm(name, X, y, dates, max_rows):
    """SPEED SHORTCUT (pooled only): an RBF SVM is very slow on ~30,000 rows, so it
    learns from an evenly spaced subset of max_rows. It still PREDICTS every row."""
    if name != "svm" or max_rows is None or len(y) <= max_rows:
        return X, y, dates
    idx = np.linspace(0, len(y) - 1, max_rows).astype(int)
    return X.iloc[idx], y[idx], dates[idx]


def fit_classifier(name, X, y, dates, splitter, gap, params=None, svm_max_rows=None):
    """Tune (unless params are given), then calibrate with sigmoid. Returns (model, best_params)."""
    X, y, dates = thin_for_svm(name, X, y, dates, svm_max_rows)
    splits = splitter(dates, gap)
    pipe, grid = classifier_pipeline(name)
    if params is None:
        search = GridSearchCV(pipe, grid, scoring="neg_log_loss", cv=splits, n_jobs=-1).fit(X, y)
        best, params = search.best_estimator_, search.best_params_
    else:
        best = pipe.set_params(**params)
    calibrated = CalibratedClassifierCV(best, method="sigmoid", cv=splits).fit(X, y)
    return calibrated, params


def p_up(model, X):
    return model.predict_proba(X)[:, list(model.classes_).index(1)]


def oof_classifier(name, params, X, y, dates, splitter, gap, svm_max_rows=None):
    """Out-of-fold P(UP) for every validation row. Hyper-parameters come from the
    tuning on the same train rows (so scores are very slightly optimistic)."""
    idx_all, p_all = [], []
    for tr, va in splitter(dates, gap):
        model, _ = fit_classifier(name, X.iloc[tr], y[tr], dates[tr], splitter, gap, params, svm_max_rows)
        idx_all.append(va)
        p_all.append(p_up(model, X.iloc[va]))
    return np.concatenate(idx_all), np.concatenate(p_all)


def oof_majority(y, dates, splitter, gap):
    """Baseline: every validation row gets the train-fold share of UP as its probability."""
    return np.concatenate([np.full(len(va), y[tr].mean()) for tr, va in splitter(dates, gap)])


def clf_metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    pred = (p > 0.5).astype(int)
    return {"log_loss": log_loss(y, p, labels=[0, 1]),
            "auc": roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
            "acc": accuracy_score(y, pred), "prec": precision_score(y, pred, zero_division=0),
            "rec": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "brier": brier_score_loss(y, p)}


def verdict(m, base):
    """Simple labels for daily stock direction (my rule of thumb, not a law):
       RANDOM    : AUC < 0.51, or log loss not better than the majority baseline
       GOOD      : AUC >= 0.55 and log loss at least 0.003 better than baseline (rare here)
       WEAK EDGE : anything in between"""
    if not (m["auc"] >= 0.51) or m["log_loss"] >= base["log_loss"]:
        return "RANDOM"
    if m["auc"] >= 0.55 and m["log_loss"] <= base["log_loss"] - 0.003:
        return "GOOD"
    return "WEAK EDGE"


def print_clf_table(title, y, preds_by_name, base_p, yesterday_p=None):
    base = clf_metrics(y, base_p)
    print(f"\n  {title}   (n = {len(y)} rows, UP share = {y.mean():.3f})")
    print(f"  {'Model':<22}{'LogLoss':>9}{'AUC':>7}{'Acc':>7}{'Prec':>7}{'Recall':>8}{'F1':>7}{'Brier':>8}   Verdict")
    rows = {MODEL_LABEL[n]: p for n, p in preds_by_name.items()}
    best_name, best_ll = None, 9
    for label, p in rows.items():
        m = clf_metrics(y, p)
        print(f"  {label:<22}{m['log_loss']:>9.4f}{m['auc']:>7.3f}{m['acc']:>7.3f}{m['prec']:>7.3f}"
              f"{m['rec']:>8.3f}{m['f1']:>7.3f}{m['brier']:>8.4f}   {verdict(m, base)}")
        if m["log_loss"] < best_ll:
            best_name, best_ll = label, m["log_loss"]
    print(f"  {'Baseline: majority':<22}{base['log_loss']:>9.4f}{base['auc']:>7.3f}{base['acc']:>7.3f}"
          f"{base['prec']:>7.3f}{base['rec']:>8.3f}{base['f1']:>7.3f}{base['brier']:>8.4f}")
    if yesterday_p is not None:
        m = clf_metrics(y, yesterday_p)
        print(f"  {'Baseline: yesterday':<22}{m['log_loss']:>9.4f}{m['auc']:>7.3f}{m['acc']:>7.3f}"
              f"{m['prec']:>7.3f}{m['rec']:>8.3f}{m['f1']:>7.3f}{m['brier']:>8.4f}")
    tn, fp, fn, tp = confusion_matrix(y, (np.clip(rows[best_name], 0, 1) > 0.5).astype(int), labels=[0, 1]).ravel()
    print(f"  Confusion matrix of best model ({best_name}):  predicted DOWN/UP  ->  "
          f"actual DOWN: {tn}/{fp}   actual UP: {fn}/{tp}")


# ---------------------------------------------------------------- range models
def vol_range(X, horizon):
    half = Z80 * X["vol_10d"].to_numpy() * np.sqrt(horizon)
    return clip_1d(-half, half, horizon)


def clip_1d(lo, hi, horizon):
    if horizon == 1:
        return np.clip(lo, -CAP_1D, CAP_1D), np.clip(hi, -CAP_1D, CAP_1D)
    return lo, hi


def fit_range_pair(X, y, dates, splitter, gap, params=None):
    """Quantile Gradient Boosting: one model for the 10th and one for the 90th percentile of the future RETURN."""
    splits = splitter(dates, gap)
    pair, best = {}, {}
    for a in ALPHAS:
        pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()),
                         ("model", GradientBoostingRegressor(loss="quantile", alpha=a, n_estimators=100,
                                                             learning_rate=0.05, random_state=RANDOM_STATE))])
        if params is None:
            grid = {"model__max_depth": [2, 3], "model__min_samples_leaf": [20, 50]}
            scorer = make_scorer(mean_pinball_loss, alpha=a, greater_is_better=False)
            s = GridSearchCV(pipe, grid, scoring=scorer, cv=splits, n_jobs=-1).fit(X, y)
            pair[a], best[a] = s.best_estimator_, s.best_params_
        else:
            pair[a], best[a] = pipe.set_params(**params[a]).fit(X, y), params[a]
    return pair, best


def predict_range(pair, X, horizon):
    a, b = pair[ALPHAS[0]].predict(X), pair[ALPHAS[1]].predict(X)
    return clip_1d(np.minimum(a, b), np.maximum(a, b), horizon)      # sort the pair: no crossed quantiles


def oof_range(best, X, y, dates, splitter, gap, horizon):
    idx, lo, hi, vlo, vhi = [], [], [], [], []
    for tr, va in splitter(dates, gap):
        pair, _ = fit_range_pair(X.iloc[tr], y[tr], dates[tr], splitter, gap, best)
        l, h = predict_range(pair, X.iloc[va], horizon)
        vl, vh = vol_range(X.iloc[va], horizon)
        idx.append(va); lo.append(l); hi.append(h); vlo.append(vl); vhi.append(vh)
    return [np.concatenate(a) for a in (idx, lo, hi, vlo, vhi)]


def cov_width(y, lo, hi, horizon):
    inside = (y >= lo) & (y <= hi)
    return inside.mean(), (hi - lo).mean(), inside[::horizon].mean()


def print_range_table(title, y, lo, hi, vlo, vhi, horizon):
    print(f"\n  {title}   (n = {len(y)} rows, target coverage = 80%)")
    print(f"  {'Method':<28}{'Coverage':>10}{'NonOverlapCov':>15}{'Width (pp)':>12}   Verdict")
    for label, l, h in (("Quantile Gradient Boosting", lo, hi), ("Volatility baseline", vlo, vhi)):
        c, w, c2 = cov_width(y, l, h, horizon)
        v = "GOOD (75-85%)" if 0.75 <= c <= 0.85 else ("TOO NARROW" if c < 0.75 else "TOO WIDE")
        print(f"  {label:<28}{c:>10.3f}{c2:>15.3f}{w * 100:>12.2f}   {v}")


# ------------------------------------------------------------------- main run
def target_date(last_date, h):
    """h-th weekday after the last completed session (weekends skipped; PSX holidays NOT handled)."""
    d = np.busday_offset(np.datetime64(last_date.date()), h, roll="forward")
    return pd.Timestamp(d).date()


def run(mode, stock, horizons, use_test, final_fit, svm_max_rows=None):
    warnings.filterwarnings("ignore")
    assert stock in SYMBOLS, f"{stock} is not one of the 20 final stocks"
    splitter = row_splits if mode == "per_stock" else date_splits
    df = load_all()
    cutoff = compute_cutoff_date(df)
    df_fit = df[df["symbol"] == stock] if mode == "per_stock" else df
    stock_rows = df[df["symbol"] == stock].sort_values("date")
    latest = stock_rows.iloc[[-1]]
    last_close, last_date = float(latest["close"].iloc[0]), latest["date"].iloc[0]

    print("=" * 84)
    print(f" ANALYSIS: {stock}   mode = {mode.upper()}   (throwaway tool, nothing is saved)")
    print(f" Data ends {FREEZE_DATE.date()}  |  train/test cutoff {cutoff.date()}  |  "
          f"TEST SET: {'USED (numbers are one-time, discard them)' if use_test else 'NEVER TOUCHED'}")
    print(f" Latest completed session: {last_date.date()}   last close: Rs {last_close:,.2f}")
    if mode == "pooled":
        print(f" Pooled model learns from all 20 stocks stacked; numbers below are shown for {stock} and for all 20.")
    print("=" * 84)

    for h in horizons:
        train_df, test_df, label_col, ret_col = make_split(df_fit, h, cutoff)
        print(f"\n{'#' * 84}\n HORIZON = {h} day(s)   -> target date {target_date(last_date, h)} (weekends skipped)\n{'#' * 84}")

        # ============ CLASSIFICATION (UP / DOWN) ============
        ctr = classification_rows(train_df, label_col)
        X, y = ctr[FEATURES], (ctr[label_col] == "UP").astype(int).to_numpy()
        dates, syms = ctr["date"].to_numpy(), ctr["symbol"].to_numpy()
        print(f"\n [A] UP/DOWN classifiers.  Train rows: {len(y)}  (UP share {y.mean():.3f})")

        fitted, params, oof_p, oof_idx = {}, {}, {}, None
        for name in MODELS:
            fitted[name], params[name] = fit_classifier(name, X, y, dates, splitter, h, None, svm_max_rows)
            oof_idx, oof_p[name] = oof_classifier(name, params[name], X, y, dates, splitter, h, svm_max_rows)
            print(f"     tuned + validated {MODEL_LABEL[name]:<20} best settings: {params[name]}")
        base_p = oof_majority(y, dates, splitter, h)
        yest = np.where(X.iloc[oof_idx]["ret_1d"].to_numpy() > 0, 0.99, 0.01) if h == 1 else None

        mask = syms[oof_idx] == stock
        print("\n  VALIDATION (out-of-fold, inside the train period; the test block is NOT used)")
        print_clf_table(f"{stock} only", y[oof_idx][mask], {n: p[mask] for n, p in oof_p.items()},
                        base_p[mask], None if yest is None else yest[mask])
        if mode == "pooled":
            print_clf_table("all 20 stocks together", y[oof_idx], oof_p, base_p, yest)

        # ---- the model used for the latest prediction
        final_models = fitted
        if final_fit == "all":
            full = pd.concat([train_df, test_df])
            cfull = classification_rows(full, label_col)
            Xf, yf, df_dates = cfull[FEATURES], (cfull[label_col] == "UP").astype(int).to_numpy(), cfull["date"].to_numpy()
            final_models = {n: fit_classifier(n, Xf, yf, df_dates, splitter, h, params[n], svm_max_rows)[0] for n in MODELS}

        # ---- optional one-time TEST look
        if use_test:
            cte = classification_rows(test_df, label_col)
            Xt, yt = cte[FEATURES], (cte[label_col] == "UP").astype(int).to_numpy()
            tmask = (cte["symbol"].to_numpy() == stock)
            probs_t = {n: p_up(m, Xt) for n, m in fitted.items()}
            print("\n  TEST (one-time look, models fitted on train only -- DISCARD these numbers)")
            print_clf_table(f"{stock} only", yt[tmask], {n: p[tmask] for n, p in probs_t.items()},
                            np.full(tmask.sum(), y.mean()),
                            np.where(Xt[tmask]["ret_1d"].to_numpy() > 0, 0.99, 0.01) if h == 1 else None)
            if mode == "pooled":
                print_clf_table("all 20 stocks together", yt, probs_t, np.full(len(yt), y.mean()))

        # ---- latest prediction
        Xl = latest[FEATURES]
        ps = {n: float(p_up(m, Xl)[0]) for n, m in final_models.items()}
        best_name = min(MODELS, key=lambda n: log_loss(y[oof_idx][mask], np.clip(oof_p[n][mask], 1e-6, 1 - 1e-6), labels=[0, 1]))
        head = ps[best_name]
        flag = "UNCERTAIN" if UNCERTAIN_BAND[0] <= head <= UNCERTAIN_BAND[1] else ("UP" if head > 0.5 else "DOWN")
        print(f"\n  LATEST PREDICTION for {stock} ({h}-day, target {target_date(last_date, h)})   "
              f"[final fit on: {final_fit}]")
        for n in MODELS:
            print(f"     {MODEL_LABEL[n]:<22} P(UP) = {ps[n]:.3f}   P(DOWN) = {1 - ps[n]:.3f}")
        agree = sum((p > 0.5) == (head > 0.5) for p in ps.values())
        print(f"     Headline = {MODEL_LABEL[best_name]} (lowest validation log loss): P(UP) = {head:.3f} -> {flag};  "
              f"{agree} of 4 models agree")

        # ============ PRICE RANGE ============
        rtr = regression_rows(train_df, ret_col)
        Xr, yr, dr, sr = rtr[FEATURES], rtr[ret_col].to_numpy(), rtr["date"].to_numpy(), rtr["symbol"].to_numpy()
        pair, best = fit_range_pair(Xr, yr, dr, splitter, h)
        idx, lo, hi, vlo, vhi = oof_range(best, Xr, yr, dr, splitter, h, h)
        rmask = sr[idx] == stock
        print(f"\n [B] 80% PRICE RANGE.  Train rows: {len(yr)}   best settings: {best}")
        print("\n  VALIDATION (out-of-fold, inside the train period)")
        print_range_table(f"{stock} only", yr[idx][rmask], lo[rmask], hi[rmask], vlo[rmask], vhi[rmask], h)
        if mode == "pooled":
            print_range_table("all 20 stocks together", yr[idx], lo, hi, vlo, vhi, h)

        rfinal = pair
        if final_fit == "all":
            rfull = regression_rows(pd.concat([train_df, test_df]), ret_col)
            rfinal, _ = fit_range_pair(rfull[FEATURES], rfull[ret_col].to_numpy(), rfull["date"].to_numpy(),
                                       splitter, h, best)
        if use_test:
            rte = regression_rows(test_df, ret_col)
            tm = rte["symbol"].to_numpy() == stock
            Xt, yt = rte[FEATURES], rte[ret_col].to_numpy()
            tl, th = predict_range(pair, Xt, h)
            tvl, tvh = vol_range(Xt, h)
            print("\n  TEST (one-time look -- DISCARD these numbers)")
            print_range_table(f"{stock} only", yt[tm], tl[tm], th[tm], tvl[tm], tvh[tm], h)
            if mode == "pooled":
                print_range_table("all 20 stocks together", yt, tl, th, tvl, tvh, h)

        l, u = predict_range(rfinal, Xl, h)
        vl, vu = vol_range(Xl, h)
        print(f"\n  LATEST 80% RANGE for {stock} ({h}-day, from last close Rs {last_close:,.2f}):")
        print(f"     Quantile Gradient Boosting: {l[0] * 100:+.2f}% to {u[0] * 100:+.2f}%   ->  "
              f"Rs {last_close * (1 + l[0]):,.2f} to Rs {last_close * (1 + u[0]):,.2f}")
        print(f"     Volatility baseline       : {vl[0] * 100:+.2f}% to {vu[0] * 100:+.2f}%   ->  "
              f"Rs {last_close * (1 + vl[0]):,.2f} to Rs {last_close * (1 + vu[0]):,.2f}")

    print("\nHow to read this: log loss 0.693 = coin flip (lower is better). AUC 0.50 = coin flip.")
    print("Daily stock direction is very noisy: 'WEAK EDGE' is the realistic best case; 'GOOD' would be rare.")
    print("Single-stock numbers are noisy (few hundred rows); trust the pooled / all-stock rows more.")
