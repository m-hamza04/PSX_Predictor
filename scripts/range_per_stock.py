"""
range_per_stock.py
Stage 7 (per_stock mode): the price-RANGE part of the PSX Next-Session Predictor.

The job: for each stock and each horizon (1, 5, 10 days), give a lower and an
upper bound for the future RETURN, so that about 80% of real outcomes fall
inside. We work in returns (not Rupees) and convert to prices later:
    lower_price = C * (1 + lo)      upper_price = C * (1 + hi)      C = last close

Two methods are built and compared (CLAUDE.md section 8):
  A. Volatility baseline (no learning):
        lo = -1.28 * sigma * sqrt(h)      hi = +1.28 * sigma * sqrt(h)
     sigma = vol_10d (std of the last 10 daily returns). 1.28 = 80% z-value.
  B. Quantile Gradient Boosting (learned):
        one model predicts the 10th percentile of the future return, another
        the 90th. Between them lie 80% of outcomes. Same 9 features as the
        classifiers, same Pipeline (imputer -> scaler -> model).

How the winner is chosen (rule fixed BEFORE running, so we cannot cherry-pick):
  - Selection uses VALIDATION data only: out-of-fold predictions inside the
    TRAIN period (TimeSeriesSplit, 5 folds, gap = horizon).
  - Winner = the method whose mean validation coverage is closest to 80%.
    If the two are within 1 point of each other, the narrower one wins.
  - The TEST set (last 25% of dates) is touched once, only to REPORT results.

1-day keep/drop rule (open item 9, agreed 2026-11-19): keep the 1-day range
only if the winning method's TEST coverage is within +-3 points of 80%.

This script trains nothing that is saved yet (saving is stage 8). It only
measures. Usage:
    python scripts/range_per_stock.py                       # all 20 stocks, all horizons
    python scripts/range_per_stock.py --stocks FATIMA LUCK --horizons 5
"""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer, mean_pinball_loss
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from split_data import FEATURES, SYMBOLS, compute_cutoff_date, load_all, make_split, regression_rows

RANDOM_STATE = 42          # FINAL, CLAUDE.md section 9
Z80 = 1.28                 # z-value for an 80% two-sided range (CLAUDE.md section 8)
TARGET_COVERAGE = 0.80
ALPHAS = (0.1, 0.9)        # lower and upper quantile -> 80% between them
CAP_1D = 0.10              # PSX moves at most ~10% in one day (CLAUDE.md section 8)
REPORT_DIR = Path("reports")


# ---------------------------------------------------------------- methods
def clip_range(lo: np.ndarray, hi: np.ndarray, horizon: int):
    """Only the 1-day range is clipped to +-10% (PSX daily price cap)."""
    if horizon == 1:
        lo, hi = np.clip(lo, -CAP_1D, CAP_1D), np.clip(hi, -CAP_1D, CAP_1D)
    return lo, hi


def vol_range(X: pd.DataFrame, horizon: int):
    """Method A: symmetric range from recent volatility. No fitting at all."""
    half_width = Z80 * X["vol_10d"].to_numpy() * np.sqrt(horizon)
    return clip_range(-half_width, half_width, horizon)


def build_quantile_search(alpha: float, horizon: int) -> GridSearchCV:
    """Method B for ONE quantile: Pipeline + small tuning grid.
    Scored by pinball loss, the proper loss for a quantile (it punishes
    over- and under-shooting the quantile in the right proportion).
    Same small regularised grid for every stock and horizon (section 9)."""
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", GradientBoostingRegressor(
            loss="quantile", alpha=alpha, n_estimators=100,
            learning_rate=0.05, random_state=RANDOM_STATE)),
    ])
    grid = {"model__max_depth": [2, 3], "model__min_samples_leaf": [20, 50]}
    scorer = make_scorer(mean_pinball_loss, alpha=alpha, greater_is_better=False)
    cv = TimeSeriesSplit(n_splits=5, gap=horizon)
    return GridSearchCV(pipe, grid, scoring=scorer, cv=cv, n_jobs=-1)


def fit_quantile_pair(X_train, y_train, horizon: int) -> dict:
    """Tune and fit the lower (10%) and upper (90%) quantile models."""
    models = {}
    for alpha in ALPHAS:
        search = build_quantile_search(alpha, horizon)
        search.fit(X_train, y_train)
        models[alpha] = search          # keep the search: has best_params_ and best_estimator_
    return models


def quantile_range(models: dict, X: pd.DataFrame, horizon: int):
    lo = models[ALPHAS[0]].predict(X)
    hi = models[ALPHAS[1]].predict(X)
    # The two models are independent, so on a rare row lo can exceed hi
    # ("quantile crossing"). Standard fix: sort the pair.
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
    return clip_range(lo, hi, horizon)


# ------------------------------------------------------------- evaluation
def score_range(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, horizon: int) -> dict:
    """coverage = share of real returns that landed inside [lo, hi].
    width    = average (hi - lo), in return units (0.05 = 5 percentage points).
    coverage_nonoverlap = same coverage, but only every h-th row, so the
    5/10-day windows do not overlap (CLAUDE.md section 9)."""
    inside = (y >= lo) & (y <= hi)
    return {
        "coverage": inside.mean(),
        "width": (hi - lo).mean(),
        "coverage_nonoverlap": inside[::horizon].mean(),
    }


def validation_scores(X_train, y_train, models: dict, horizon: int):
    """Out-of-fold validation INSIDE the train period: for each of the 5
    TimeSeriesSplit folds, refit the quantile models (using the tuned
    hyperparameters) on the earlier part and predict the later part. The
    volatility baseline is scored on exactly the same validation rows.
    Note: the hyperparameters were tuned on these same folds, so the ML
    validation score is very slightly optimistic -- accepted, and stated in
    the report."""
    cv = TimeSeriesSplit(n_splits=5, gap=horizon)
    ys, lo_ml, hi_ml, lo_v, hi_v = [], [], [], [], []
    for tr_idx, va_idx in cv.split(X_train):
        X_tr, y_tr = X_train.iloc[tr_idx], y_train[tr_idx]
        X_va = X_train.iloc[va_idx]
        fold_models = {}
        for alpha in ALPHAS:
            est = clone(models[alpha].best_estimator_)   # same tuned settings
            est.fit(X_tr, y_tr)
            fold_models[alpha] = est
        lo = np.minimum(fold_models[ALPHAS[0]].predict(X_va), fold_models[ALPHAS[1]].predict(X_va))
        hi = np.maximum(fold_models[ALPHAS[0]].predict(X_va), fold_models[ALPHAS[1]].predict(X_va))
        lo, hi = clip_range(lo, hi, horizon)
        v_lo, v_hi = vol_range(X_va, horizon)
        ys.append(y_train[va_idx]); lo_ml.append(lo); hi_ml.append(hi)
        lo_v.append(v_lo); hi_v.append(v_hi)
    y = np.concatenate(ys)
    return (score_range(y, np.concatenate(lo_v), np.concatenate(hi_v), horizon),
            score_range(y, np.concatenate(lo_ml), np.concatenate(hi_ml), horizon))


def bootstrap_ci(values, n_boot: int = 2000, seed: int = RANDOM_STATE):
    """95% CI of the MEAN across stocks (resampling stocks, not rows)."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    means = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)]
    return values.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


# ------------------------------------------------------------------- run
def run_horizon(horizon: int, df: pd.DataFrame, cutoff_date, symbols) -> pd.DataFrame:
    rows = []
    for symbol in symbols:
        stock_df = df.loc[df["symbol"] == symbol]
        train_df, test_df, _, ret_col = make_split(stock_df, horizon, cutoff_date)
        train_reg = regression_rows(train_df, ret_col)
        test_reg = regression_rows(test_df, ret_col)
        X_train, y_train = train_reg[FEATURES], train_reg[ret_col].to_numpy()
        X_test, y_test = test_reg[FEATURES], test_reg[ret_col].to_numpy()

        models = fit_quantile_pair(X_train, y_train, horizon)
        val_vol, val_ml = validation_scores(X_train, y_train, models, horizon)

        t_vol = score_range(y_test, *vol_range(X_test, horizon), horizon)
        t_ml = score_range(y_test, *quantile_range(models, X_test, horizon), horizon)

        rows.append({
            "symbol": symbol, "horizon": horizon, "n_train": len(y_train), "n_test": len(y_test),
            **{f"val_{k}_vol": v for k, v in val_vol.items()},
            **{f"val_{k}_ml": v for k, v in val_ml.items()},
            **{f"test_{k}_vol": v for k, v in t_vol.items()},
            **{f"test_{k}_ml": v for k, v in t_ml.items()},
        })
        print(f"  {symbol}: test coverage  vol={t_vol['coverage']:.3f}  ml={t_ml['coverage']:.3f}")
    return pd.DataFrame(rows)


def summarise(res: pd.DataFrame, horizon: int) -> str:
    """Print the averaged table, apply the pre-set selection rule, return winner."""
    print(f"\n{'=' * 78}\nHORIZON = {horizon} day -- averaged across {len(res)} stocks (target coverage 80%)\n{'=' * 78}")
    print(f"{'Method':<8}{'Split':<6}{'Coverage [95% CI]':<26}{'NonOverlapCov':<15}{'Width (pp)':<12}{'Stocks in 75-85%'}")
    for method in ("vol", "ml"):
        for split in ("val", "test"):
            cov = res[f"{split}_coverage_{method}"]
            m, lo, hi = bootstrap_ci(cov)
            no = res[f"{split}_coverage_nonoverlap_{method}"].mean()
            w = res[f"{split}_width_{method}"].mean() * 100
            n_ok = int(((cov >= 0.75) & (cov <= 0.85)).sum())
            print(f"{method:<8}{split:<6}{m:.3f} [{lo:.3f},{hi:.3f}]   {no:<15.3f}{w:<12.2f}{n_ok}/{len(res)}")

    # ---- selection rule: VALIDATION only
    d_vol = abs(res["val_coverage_vol"].mean() - TARGET_COVERAGE)
    d_ml = abs(res["val_coverage_ml"].mean() - TARGET_COVERAGE)
    if abs(d_vol - d_ml) < 0.01:
        winner = "vol" if res["val_width_vol"].mean() <= res["val_width_ml"].mean() else "ml"
        why = "coverage within 1 point of each other -> narrower wins"
    else:
        winner = "vol" if d_vol < d_ml else "ml"
        why = "coverage closer to 80% on validation"
    test_cov = res[f"test_coverage_{winner}"].mean()
    print(f"\nSelected on VALIDATION: {winner.upper()}  ({why})")
    print(f"Its TEST coverage: {test_cov:.3f}  "
          f"({'within' if abs(test_cov - TARGET_COVERAGE) <= 0.03 else 'OUTSIDE'} +-3 points of 80%)")
    if horizon == 1:
        verdict = "KEEP" if abs(test_cov - TARGET_COVERAGE) <= 0.03 else "DROP"
        print(f"1-day keep/drop rule -> {verdict} the 1-day price range")
    return winner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stocks", nargs="+", default=SYMBOLS)
    parser.add_argument("--horizons", nargs="+", type=int, default=[1, 5, 10])
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=FutureWarning)
    df = load_all()
    cutoff_date = compute_cutoff_date(df)
    REPORT_DIR.mkdir(exist_ok=True)

    for horizon in args.horizons:
        print(f"\n### range per_stock, horizon = {horizon} day ###")
        res = run_horizon(horizon, df, cutoff_date, args.stocks)
        summarise(res, horizon)
        if len(args.stocks) == len(SYMBOLS):     # only save a full run
            res.to_csv(REPORT_DIR / f"range_per_stock_h{horizon}.csv", index=False)


if __name__ == "__main__":
    main()
