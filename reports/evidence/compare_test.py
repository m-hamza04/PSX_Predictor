"""
compare_test.py  --  THROWAWAY one-shot test comparison: per_stock vs pooled.
Saves NO models. Only writes a results CSV so the numbers can be reported.

For each horizon (1, 5, 10 days):
  per_stock : 20 separate model sets, each trained on its own stock's train rows
  pooled    : one model set trained on all 20 stocks stacked (SVM learns from 4000 rows)
Both are scored on EXACTLY the same test rows (checked by an assert), per stock.

Winner rule (CLAUDE.md section 10, FINAL):
  classifier : lower mean test log loss across 20 stocks AND better on >= 12 of 20 stocks
  range      : mean test coverage closer to 80% AND closer on >= 12 of 20 stocks
Run from the folder that contains data/features:  python scripts/compare_test.py
"""
import sys, time, warnings
import numpy as np
import pandas as pd

sys.path.insert(0, "scripts")
from analyze_common import (FEATURES, MODELS, SYMBOLS, classification_rows, clf_metrics, compute_cutoff_date,
                            date_splits, fit_classifier, fit_range_pair, load_all, make_split, p_up,
                            predict_range, regression_rows, row_splits, vol_range)

warnings.filterwarnings("ignore")
SVM_ROWS = 4000
OUT = "compare_test_results.csv"


def fit_all(train_df, label_col, ret_col, splitter, h, svm_rows):
    """Fit 4 classifiers + the quantile range pair on the given train rows. Returns the fitted objects."""
    c = classification_rows(train_df, label_col)
    X, y, d = c[FEATURES], (c[label_col] == "UP").astype(int).to_numpy(), c["date"].to_numpy()
    clfs = {n: fit_classifier(n, X, y, d, splitter, h, None, svm_rows)[0] for n in MODELS}
    r = regression_rows(train_df, ret_col)
    pair, _ = fit_range_pair(r[FEATURES], r[ret_col].to_numpy(), r["date"].to_numpy(), splitter, h)
    return clfs, pair, float(y.mean())


def score_stock(approach, sym, h, clfs, pair, up_share, test_df, label_col, ret_col):
    """Per-stock test rows for classifiers, baseline and range."""
    rows = []
    ct = classification_rows(test_df, label_col)
    ct = ct[ct["symbol"] == sym]
    Xt, yt = ct[FEATURES], (ct[label_col] == "UP").astype(int).to_numpy()
    keyc = f"{sym}|{ct['date'].min().date()}|{ct['date'].max().date()}|{len(ct)}"
    for n, m in clfs.items():
        met = clf_metrics(yt, p_up(m, Xt))
        rows.append(dict(approach=approach, symbol=sym, horizon=h, kind="clf", name=n, n=len(yt), key=keyc, **met))
    base = clf_metrics(yt, np.full(len(yt), up_share))
    rows.append(dict(approach=approach, symbol=sym, horizon=h, kind="clf", name="majority", n=len(yt), key=keyc, **base))
    rt = regression_rows(test_df, ret_col)
    rt = rt[rt["symbol"] == sym]
    Xr, yr = rt[FEATURES], rt[ret_col].to_numpy()
    keyr = f"{sym}|{rt['date'].min().date()}|{rt['date'].max().date()}|{len(rt)}"
    lo, hi = predict_range(pair, Xr, h)
    vlo, vhi = vol_range(Xr, h)
    for name, l, u in (("qgb", lo, hi), ("vol", vlo, vhi)):
        inside = (yr >= l) & (yr <= u)
        rows.append(dict(approach=approach, symbol=sym, horizon=h, kind="range", name=name, n=len(yr), key=keyr,
                         coverage=inside.mean(), width=(u - l).mean()))
    return rows


def main():
    df = load_all()
    cutoff = compute_cutoff_date(df)
    print(f"rows {len(df)}  cutoff {cutoff.date()}  last date {df['date'].max().date()}", flush=True)
    allrows = []
    for h in (1, 5, 10):
        t0 = time.time()
        # ---- pooled: fit ONCE
        tr, te, label_col, ret_col = make_split(df, h, cutoff)
        clfs, pair, share = fit_all(tr, label_col, ret_col, date_splits, h, SVM_ROWS)
        for sym in SYMBOLS:
            allrows += score_stock("pooled", sym, h, clfs, pair, share, te, label_col, ret_col)
        print(f"h={h} pooled done in {time.time() - t0:.0f}s", flush=True)
        # ---- per_stock: fit per stock
        for sym in SYMBOLS:
            sdf = df[df["symbol"] == sym]
            tr_s, te_s, lc, rc = make_split(sdf, h, cutoff)
            clfs_s, pair_s, share_s = fit_all(tr_s, lc, rc, row_splits, h, None)
            allrows += score_stock("per_stock", sym, h, clfs_s, pair_s, share_s, te_s, lc, rc)
            print(f"h={h} per_stock {sym} done  ({time.time() - t0:.0f}s)", flush=True)
        pd.DataFrame(allrows).to_csv(OUT, index=False)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
