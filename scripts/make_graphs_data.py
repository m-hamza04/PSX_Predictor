"""
make_graphs_data.py  --  data for the two charts on the Graphs page (run once, offline).

Both charts must use the TEST block with models that never saw it, i.e. the Fit-1 models.
Those were not saved (only the v1 final-fit models were, and v1 has seen the test rows).
So this script REBUILDS the Fit-1 per_stock models exactly: same train rows, the SAME best
settings stored in the v1 model files (no new tuning), random_state 42.
Proof that the rebuild is exact: the test log loss must equal reports/final_metrics_per_stock_h*.csv.

Writes:
  reports/graphs_calibration.csv  -- test rows of all 20 stocks, put into 10 equal-size groups by
                                     predicted P(UP); per group: mean P(UP) vs share that really went UP
  reports/graphs_importance.csv   -- permutation importance on the test block: how much WORSE the
                                     log loss gets when one input is shuffled (bigger = model leans on it more)

Run from the repo root:   python scripts/make_graphs_data.py
"""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from analyze_common import MODELS, RANDOM_STATE, clf_metrics, fit_classifier, p_up, row_splits
from split_data import FEATURES, SYMBOLS, classification_rows, compute_cutoff_date, load_all, make_split

HORIZONS = [1, 5, 10]
N_GROUPS = 10          # calibration: 10 groups with the same number of rows
N_REPEATS = 5          # permutation importance: shuffle each input 5 times, take the mean
REPORTS = ROOT / "reports"


def xy(rows, label_col):
    return rows[FEATURES], (rows[label_col] == "UP").astype(int).to_numpy(), rows["date"].to_numpy()


def rebuild_one(sym, h, df, cutoff, params):
    """Fit-1 models for one stock and horizon, then test P(UP) and permutation importance."""
    train_df, test_df, label_col, _ = make_split(df[df["symbol"] == sym], h, cutoff)
    X, y, dates = xy(classification_rows(train_df, label_col), label_col)
    Xt, yt, _ = xy(classification_rows(test_df, label_col), label_col)
    preds, importance = [], []
    for name in MODELS:
        model, _ = fit_classifier(name, X, y, dates, row_splits, h, params[name])   # no tuning
        p = p_up(model, Xt)
        preds.append(pd.DataFrame({"horizon": h, "symbol": sym, "model": name, "p_up": p, "actual_up": yt}))
        imp = permutation_importance(model, Xt, yt, scoring="neg_log_loss", n_repeats=N_REPEATS,
                                     random_state=RANDOM_STATE)
        for feat, value in zip(FEATURES, imp.importances_mean):
            importance.append({"horizon": h, "symbol": sym, "model": name, "feature": feat,
                               "log_loss_increase": value})
    return preds, importance


def check_exact(preds: pd.DataFrame) -> None:
    """The rebuilt test log loss must equal the Stage C numbers (proves these ARE the Fit-1 models)."""
    worst = 0.0
    for h in HORIZONS:
        saved = pd.read_csv(REPORTS / f"final_metrics_per_stock_h{h}.csv")
        saved = saved[(saved["split"] == "test") & (saved["kind"] == "clf")].set_index(["symbol", "name"])
        for (sym, name), g in preds[preds["horizon"] == h].groupby(["symbol", "model"]):
            ll = clf_metrics(g["actual_up"].to_numpy(), g["p_up"].to_numpy())["log_loss"]
            worst = max(worst, abs(ll - saved.loc[(sym, name), "log_loss"]))
    print(f"rebuild check: largest difference from the Stage C test log loss = {worst:.2e}")
    assert worst < 1e-9, "the rebuilt models are NOT the Fit-1 models -- stop"


def calibration_table(preds: pd.DataFrame) -> pd.DataFrame:
    """Per horizon and model: 10 equal-size groups by predicted P(UP), all 20 stocks together."""
    out = []
    for (h, name), g in preds.groupby(["horizon", "model"]):
        group = pd.qcut(g["p_up"].rank(method="first"), N_GROUPS, labels=False)   # 0..9, equal sizes
        for k, part in g.groupby(group):
            out.append({"horizon": h, "model": name, "group": int(k) + 1, "n": len(part),
                        "mean_p_up": part["p_up"].mean(), "share_really_up": part["actual_up"].mean()})
    return pd.DataFrame(out)


def main() -> None:
    warnings.filterwarnings("ignore")
    df = load_all()
    cutoff = compute_cutoff_date(df)
    preds, importance = [], []
    for sym in SYMBOLS:
        params = joblib.load(ROOT / "models" / "per_stock" / f"{sym}.joblib")["horizons"]
        for h in HORIZONS:
            p, imp = rebuild_one(sym, h, df, cutoff, params[h]["best_params"])
            preds += p
            importance += imp
        print(f"[{sym}] done", flush=True)
    preds = pd.concat(preds, ignore_index=True)
    check_exact(preds)

    calibration_table(preds).to_csv(REPORTS / "graphs_calibration.csv", index=False)
    imp = pd.DataFrame(importance).groupby(["horizon", "model", "feature"], as_index=False)["log_loss_increase"].mean()
    imp.to_csv(REPORTS / "graphs_importance.csv", index=False)          # mean over the 20 stocks
    print("saved reports/graphs_calibration.csv and reports/graphs_importance.csv")
    top = imp[imp["horizon"] == 1].groupby("feature")["log_loss_increase"].mean().sort_values(ascending=False)
    print("\n1-day, average over the 4 models and 20 stocks (log loss increase when shuffled):")
    print(top.map(lambda v: f"{v:+.5f}").to_string())


if __name__ == "__main__":
    main()
