"""
train_final.py  --  Stage C: the FINAL training script.

For each strategy (per_stock, pooled) and each horizon (1, 5, 10 days):

  FIT 1  (train period only: rows up to the cutoff 2024-05-22)
    1. Tune + calibrate the 4 classifiers (GridSearchCV, 5 time-ordered folds, log loss).
    2. Out-of-fold (validation) P(UP) -> validation log loss per stock
       -> HEADLINE model per stock = lowest validation log loss.
    3. Quantile GB range pair + volatility baseline -> validation coverage / width
       -> RANGE METHOD per horizon (coverage closest to 80%; within 1 point -> narrower wins).
    4. Score the TEST block ONCE with the Fit-1 models -> report tables + trust panel numbers.
       Nothing in steps 1-3 or in Fit 2 looks at these test numbers.

  FIT 2  (final fit, "v1")
    5. SAME settings as Fit 1 (no new tuning), refit on ALL usable rows up to 2026-11-13.
    6. Save with joblib: models/per_stock/<SYMBOL>.joblib (20 files) and models/pooled.joblib.

  At the end the WINNER RULE compares the two strategies on the SAME test rows.

Run from the repo root:
    python scripts/train_final.py                    # both strategies, all horizons
    python scripts/train_final.py --mode pooled      # one strategy only
Quick test run (writes into another folder, never into models/ or reports/):
    python scripts/train_final.py --symbols MCB FATIMA --horizons 1 --out-dir <folder>
"""
import argparse
import platform
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))   # so split_data and analyze_common can be imported

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import confusion_matrix

from analyze_common import (MODELS, RANDOM_STATE, UNCERTAIN_BAND, clf_metrics, date_splits, fit_classifier,
                            fit_range_pair, oof_classifier, oof_majority, oof_range, p_up, predict_range,
                            row_splits, vol_range)
from split_data import (FEATURES, FREEZE_DATE, SYMBOLS, bad_label_mask, classification_rows,
                        compute_cutoff_date, load_all, make_split, regression_rows)

VERSION = "v1"
HORIZONS = [1, 5, 10]
EXPECTED_CUTOFF = pd.Timestamp("2024-05-22")
DEAD_ZONE = 0.003
SVM_MAX_ROWS = 4000      # pooled SVM learns from 4,000 evenly spaced rows (FINAL)
RANGE_TARGET = 0.80      # an 80% range should contain the real return 80% of the time
ONE_POINT = 0.01         # "within 1 point" = 1 percentage point of coverage
MIN_STOCKS_TO_WIN = 12   # winner rule: better on at least 12 of the 20 stocks
LEAK_FLAG = 0.60         # mean accuracy or AUC above this -> assume leakage, stop and look
MAX_FILE_MB = 50
RANGE_ROW_NAME = {"quantile_gb": "quantile_gb", "vol": "vol_baseline"}   # method -> row name in the CSV

SUMMARY_LINES = []       # everything passed to say() also goes into final_summary.txt


def say(text=""):
    """Print a line AND keep it for the summary file."""
    print(text, flush=True)
    SUMMARY_LINES.append(text)


def progress(text):
    """Print a progress line only (not kept in the summary)."""
    print(text, flush=True)


# ---------------------------------------------------------------- small helpers
def sort_rows(rows):
    """Oldest first; on the same date, by stock name (matters only for the pooled table)."""
    return rows.sort_values(["date", "symbol"]).reset_index(drop=True)


def to_xy(rows, label_col):
    """The 9 inputs, the label (UP = 1, DOWN = 0), the dates and the stock names."""
    X = rows[FEATURES]
    y = (rows[label_col] == "UP").astype(int).to_numpy()
    return X, y, rows["date"].to_numpy(), rows["symbol"].to_numpy()


def fingerprint(rows):
    """A short ID of exactly which dates are in a test set.
    Used to prove both strategies are scored on the same test rows."""
    if len(rows) == 0:
        return "0"
    d = pd.to_datetime(rows["date"])
    day_numbers = (d - pd.Timestamp("1970-01-01")).dt.days     # each date as a whole number
    return f"{len(d)}|{d.min().date()}|{d.max().date()}|{int(day_numbers.sum())}"


def clf_row(strategy, h, sym, split, name, y, p):
    """One row of the metrics table for a classifier (or baseline)."""
    m = clf_metrics(y, p)
    tn, fp, fn, tp = confusion_matrix(y, (p > 0.5).astype(int), labels=[0, 1]).ravel()
    return dict(strategy=strategy, horizon=h, symbol=str(sym), split=split, kind="clf", name=name,
                n=len(y), **m, tn=tn, fp=fp, fn=fn, tp=tp)


def range_row(strategy, h, sym, split, name, y, lo, hi):
    """One row of the metrics table for a price-range method. Width is in percentage points."""
    inside = (y >= lo) & (y <= hi)
    return dict(strategy=strategy, horizon=h, symbol=str(sym), split=split, kind="range", name=name,
                n=len(y), coverage=inside.mean(), width_pct=(hi - lo).mean() * 100)


def test_parts(test_df, sym, h):
    """One stock's test rows; for 5/10 days also every h-th row (windows that do not overlap)."""
    stock = test_df[test_df["symbol"] == sym].sort_values("date")
    parts = [("test", stock)]
    if h > 1:
        parts.append(("test_nonoverlap", stock.iloc[::h]))
    return parts


def bootstrap_ci(values, n_boot=2000, seed=RANDOM_STATE):
    """Mean across stocks, with a 95% interval from resampling the per-stock scores."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)]
    return values.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


# ---------------------------------------------------------------- FIT 1: classifiers
def fit1_classifiers(train_df, label_col, h, splitter, svm_rows):
    """Tune + calibrate the 4 classifiers on the train rows, and get their out-of-fold P(UP)."""
    rows = sort_rows(classification_rows(train_df, label_col))
    X, y, dates, syms = to_xy(rows, label_col)
    fit = {"X": X, "y": y, "syms": syms, "models": {}, "params": {}, "oof": {}, "up_share": float(y.mean())}
    for name in MODELS:
        t0 = time.time()
        fit["models"][name], fit["params"][name] = fit_classifier(name, X, y, dates, splitter, h, None, svm_rows)
        fit["oof_idx"], fit["oof"][name] = oof_classifier(name, fit["params"][name], X, y, dates,
                                                          splitter, h, svm_rows)
        progress(f"      {name:<7} tuned + validated in {time.time() - t0:5.0f}s  best {fit['params'][name]}")
    fit["oof"]["majority"] = oof_majority(y, dates, splitter, h)
    return fit


def classifier_val_rows(fit, strategy, h):
    """Per stock: validation (out-of-fold) and train (in-sample) scores, and the headline model."""
    rows, headline, n_band, n_val = [], {}, 0, 0
    idx = fit["oof_idx"]
    y_val, syms_val = fit["y"][idx], fit["syms"][idx]
    for sym in np.unique(syms_val):
        m = syms_val == sym
        val_ll = {}
        for name in MODELS + ["majority"]:
            r = clf_row(strategy, h, sym, "val", name, y_val[m], fit["oof"][name][m])
            rows.append(r)
            val_ll[name] = r["log_loss"]
        best = min(MODELS, key=lambda n: val_ll[n])        # headline = lowest validation log loss
        headline[str(sym)] = best
        p_head = fit["oof"][best][m]
        n_band += int(((p_head >= UNCERTAIN_BAND[0]) & (p_head <= UNCERTAIN_BAND[1])).sum())
        n_val += int(m.sum())
        # train score = the Fit-1 model on the rows it learned from (for the overfitting check)
        t = fit["syms"] == sym
        for name in MODELS:
            rows.append(clf_row(strategy, h, sym, "train", name, fit["y"][t], p_up(fit["models"][name], fit["X"][t])))
    return rows, headline, n_band, n_val


def classifier_test_rows(fit, test_df, label_col, h, strategy, symbols):
    """Score the TEST block once: 4 classifiers + majority (+ same-as-yesterday at 1 day)."""
    rows = []
    for sym in symbols:
        for split, part in test_parts(test_df, sym, h):
            ct = classification_rows(part, label_col)
            X, y, _, _ = to_xy(ct, label_col)
            probs = {name: p_up(fit["models"][name], X) for name in MODELS}
            probs["majority"] = np.full(len(y), fit["up_share"])          # train share of UP
            if h == 1:
                probs["yesterday"] = np.where(X["ret_1d"].to_numpy() > 0, 0.99, 0.01)
            key = fingerprint(ct)
            for name, p in probs.items():
                r = clf_row(strategy, h, sym, split, name, y, p)
                r["test_key"] = key
                rows.append(r)
    return rows


# ---------------------------------------------------------------- FIT 1: price range
def fit1_range(train_df, ret_col, h, splitter, strategy):
    """Tune the quantile GB pair on the train rows; validation coverage/width for it and the vol baseline."""
    rows = sort_rows(regression_rows(train_df, ret_col))
    X, y, dates, syms = rows[FEATURES], rows[ret_col].to_numpy(), rows["date"].to_numpy(), rows["symbol"].to_numpy()
    t0 = time.time()
    pair, best = fit_range_pair(X, y, dates, splitter, h)
    idx, lo, hi, vlo, vhi = oof_range(best, X, y, dates, splitter, h, h)
    progress(f"      range   tuned + validated in {time.time() - t0:5.0f}s  best {best}")
    val_rows = []
    for sym in np.unique(syms[idx]):
        m = syms[idx] == sym
        val_rows.append(range_row(strategy, h, sym, "val", "quantile_gb", y[idx][m], lo[m], hi[m]))
        val_rows.append(range_row(strategy, h, sym, "val", "vol_baseline", y[idx][m], vlo[m], vhi[m]))
    return pair, best, val_rows


def range_test_rows(pair, test_df, ret_col, h, strategy, symbols):
    """Score the TEST block once for both range methods."""
    rows = []
    for sym in symbols:
        for split, part in test_parts(test_df, sym, h):
            rt = regression_rows(part, ret_col)
            X, y = rt[FEATURES], rt[ret_col].to_numpy()
            lo, hi = predict_range(pair, X, h)
            vlo, vhi = vol_range(X, h)
            key = fingerprint(rt)
            for name, l, u in (("quantile_gb", lo, hi), ("vol_baseline", vlo, vhi)):
                r = range_row(strategy, h, sym, split, name, y, l, u)
                r["test_key"] = key
                rows.append(r)
    return rows


def choose_range_method(rows):
    """VALIDATION only: mean coverage closest to 80% wins; if within 1 point, the narrower range wins."""
    v = rows[(rows["split"] == "val") & (rows["kind"] == "range")]
    q, b = v[v["name"] == "quantile_gb"], v[v["name"] == "vol_baseline"]
    dist_q = abs(q["coverage"].mean() - RANGE_TARGET)
    dist_b = abs(b["coverage"].mean() - RANGE_TARGET)
    if abs(dist_q - dist_b) <= ONE_POINT:
        return "quantile_gb" if q["width_pct"].mean() <= b["width_pct"].mean() else "vol"
    return "quantile_gb" if dist_q < dist_b else "vol"


# ---------------------------------------------------------------- FIT 2: final fit
def usable_rows(df, h):
    """ALL rows up to the freeze date that pass the bad-row rule (train + gap + test rows)."""
    parts = []
    for sym in df["symbol"].unique():
        stock = df[df["symbol"] == sym].sort_values("date").reset_index(drop=True)
        parts.append(stock[~bad_label_mask(stock, h)])
    rows = pd.concat(parts, ignore_index=True)
    assert rows["date"].max() <= FREEZE_DATE, "a row after the freeze date reached the final fit!"
    return rows


def fit2(df, label_col, ret_col, h, splitter, svm_rows, params, range_params):
    """Refit with the Fit-1 settings (no new tuning) on all usable rows."""
    full = usable_rows(df, h)
    c = sort_rows(classification_rows(full, label_col))
    X, y, dates, _ = to_xy(c, label_col)
    clfs = {name: fit_classifier(name, X, y, dates, splitter, h, params[name], svm_rows)[0] for name in MODELS}
    r = sort_rows(regression_rows(full, ret_col))
    pair, _ = fit_range_pair(r[FEATURES], r[ret_col].to_numpy(), r["date"].to_numpy(), splitter, h, range_params)
    return clfs, pair, len(y), len(r)


# ---------------------------------------------------------------- one unit = one model set
def run_unit(df_unit, h, cutoff, strategy, splitter, svm_rows):
    """Fit 1 + test scoring + Fit 2 for ONE model set (one stock for per_stock, all 20 for pooled)."""
    train_df, test_df, label_col, ret_col = make_split(df_unit, h, cutoff)
    assert train_df["date"].max() <= cutoff, "train leaked past the cutoff!"
    assert test_df["date"].min() > cutoff and test_df["date"].max() <= FREEZE_DATE
    symbols = [s for s in SYMBOLS if s in set(df_unit["symbol"])]

    fit = fit1_classifiers(train_df, label_col, h, splitter, svm_rows)
    val_rows, headline, n_band, n_val = classifier_val_rows(fit, strategy, h)     # headline chosen here,
    test_rows = classifier_test_rows(fit, test_df, label_col, h, strategy, symbols)  # BEFORE the test look
    pair, range_params, range_val = fit1_range(train_df, ret_col, h, splitter, strategy)
    range_test = range_test_rows(pair, test_df, ret_col, h, strategy, symbols)

    t0 = time.time()
    final_clfs, final_pair, n_c, n_r = fit2(df_unit, label_col, ret_col, h, splitter, svm_rows,
                                            fit["params"], range_params)
    progress(f"      final fit (v1) on {n_c} classification / {n_r} range rows in {time.time() - t0:.0f}s")
    return {"rows": val_rows + test_rows + range_val + range_test, "headline": headline,
            "band": (n_band, n_val), "params": fit["params"], "range_params": range_params,
            "final_clfs": final_clfs, "final_pair": final_pair}


# ---------------------------------------------------------------- summary printing
def summarise(strategy, h, rows, units, method):
    """Print the key numbers for one strategy and horizon (also kept for final_summary.txt)."""
    say(f"\n{'=' * 78}\n {strategy.upper()}  |  horizon {h} day(s)\n{'=' * 78}")
    heads = Counter(name for u in units.values() for name in u["headline"].values())
    n_band = sum(u["band"][0] for u in units.values())
    n_val = sum(u["band"][1] for u in units.values())
    say(f" Headline models (by validation log loss): {dict(heads)}")
    say(f" Validation rows with headline P(UP) inside {UNCERTAIN_BAND[0]}-{UNCERTAIN_BAND[1]}: "
        f"{n_band} of {n_val} = {100 * n_band / n_val:.1f}%")

    v = rows[(rows["split"] == "val") & (rows["kind"] == "range")]
    for name in ("quantile_gb", "vol_baseline"):
        s = v[v["name"] == name]
        say(f" Range validation {name:<13} coverage {s['coverage'].mean():.3f}  width {s['width_pct'].mean():.2f} pp")
    say(f" -> range method chosen on validation: {method}")

    t = rows[(rows["split"] == "test") & (rows["kind"] == "clf")]
    names = [n for n in MODELS + ["majority", "yesterday"] if n in set(t["name"])]
    say(f"\n TEST block, mean over {t['symbol'].nunique()} stocks [95% bootstrap CI]")
    say(f" {'model':<10}{'log loss':>26}{'ROC-AUC':>24}{'accuracy':>24}{'Brier':>8}")
    for name in names:
        s = t[t["name"] == name]
        ll, auc, acc = bootstrap_ci(s["log_loss"]), bootstrap_ci(s["auc"]), bootstrap_ci(s["acc"])
        say(f" {name:<10}{ll[0]:>8.4f} [{ll[1]:.4f},{ll[2]:.4f}]{auc[0]:>8.3f} [{auc[1]:.3f},{auc[2]:.3f}]"
            f"{acc[0]:>8.3f} [{acc[1]:.3f},{acc[2]:.3f}]{s['brier'].mean():>8.4f}")
        if name in MODELS and (auc[0] > LEAK_FLAG or acc[0] > LEAK_FLAG):
            say(f" !!! RED FLAG: {name} mean AUC or accuracy above {LEAK_FLAG} -> possible leakage, STOP and look.")

    if h > 1:
        n = rows[(rows["split"] == "test_nonoverlap") & (rows["kind"] == "clf")]
        say(f" Non-overlapping test rows (every {h}th row):")
        for name in MODELS + ["majority"]:
            s = n[n["name"] == name]
            say(f"   {name:<10} log loss {s['log_loss'].mean():.4f}  AUC {s['auc'].mean():.3f}  "
                f"acc {s['acc'].mean():.3f}  (about {s['n'].mean():.0f} rows per stock)")

    say(" Log loss train (in-sample) / validation (out-of-fold) / test, mean over stocks:")
    c = rows[rows["kind"] == "clf"]
    for name in MODELS:
        s = c[c["name"] == name].groupby("split")["log_loss"].mean()
        say(f"   {name:<8} {s['train']:.4f} / {s['val']:.4f} / {s['test']:.4f}")

    r = rows[(rows["kind"] == "range") & rows["split"].isin(["test", "test_nonoverlap"])]
    say(" Range on TEST (target coverage 0.800):")
    for name in ("quantile_gb", "vol_baseline"):
        s = r[(r["name"] == name) & (r["split"] == "test")]
        cov = bootstrap_ci(s["coverage"])
        extra = ""
        if h > 1:
            extra = f"  non-overlap cov {r[(r['name'] == name) & (r['split'] == 'test_nonoverlap')]['coverage'].mean():.3f}"
        say(f"   {name:<13} coverage {cov[0]:.3f} [{cov[1]:.3f},{cov[2]:.3f}]  width {s['width_pct'].mean():.2f} pp{extra}")


# ---------------------------------------------------------------- saving the model files
def library_versions():
    return {"python": platform.python_version(), "sklearn": sklearn.__version__,
            "xgboost": xgboost.__version__, "numpy": np.__version__, "pandas": pd.__version__}


def trust_block(rows, sym):
    """Test-block numbers for one stock, in the shape of the JSON 'trust' block (width in pp)."""
    t = rows[(rows["symbol"] == sym) & (rows["split"] == "test")]
    clf = t[t["kind"] == "clf"].set_index("name")
    rng = t[t["kind"] == "range"].set_index("name")
    base = clf.loc["majority"]
    classifiers = {name: {"log_loss": float(clf.loc[name, "log_loss"]), "roc_auc": float(clf.loc[name, "auc"]),
                          "accuracy": float(clf.loc[name, "acc"]),
                          "baseline_log_loss": float(base["log_loss"]), "baseline_accuracy": float(base["acc"])}
                   for name in MODELS}
    ranges = {name: {"coverage": float(rng.loc[name, "coverage"]), "width": float(rng.loc[name, "width_pct"])}
              for name in ("quantile_gb", "vol_baseline")}
    return {"classifiers": classifiers, "range": ranges}


def model_file(strategy, unit_key, symbols, info, cutoff):
    """The dict saved in one .joblib file (CLAUDE.md stage C, step 9)."""
    horizons, trust = {}, {}
    for h, hinfo in info.items():
        u = hinfo["units"][unit_key]
        horizons[h] = {"classifiers": u["final_clfs"],
                       "headline_model": {s: u["headline"][s] for s in symbols},
                       "best_params": u["params"],
                       "range": {"method": hinfo["method"], "q10": u["final_pair"][0.1],
                                 "q90": u["final_pair"][0.9], "best_params": u["range_params"]}}
        trust[h] = {s: trust_block(hinfo["rows"], s) for s in symbols}
    return {"version": VERSION, "strategy": strategy, "symbols": symbols,
            "trained_until": str(FREEZE_DATE.date()), "cutoff": str(cutoff.date()),
            "features": list(FEATURES), "dead_zone": DEAD_ZONE, "uncertain_band": list(UNCERTAIN_BAND),
            "random_state": RANDOM_STATE, "library_versions": library_versions(),
            "horizons": horizons, "trust": trust}


def save_file(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path, compress=3)
    mb = path.stat().st_size / 1e6
    flag = "" if mb < MAX_FILE_MB else f"   !!! OVER {MAX_FILE_MB} MB -- tell Ibbi, do not change anything yet"
    say(f"   saved {path.parent.name}/{path.name}  {mb:.2f} MB{flag}")


def save_models(strategy, info, symbols, cutoff, models_dir):
    say(f"\n Saving {strategy} model files (v1):")
    if strategy == "per_stock":
        for sym in symbols:
            save_file(model_file(strategy, sym, [sym], info, cutoff), models_dir / "per_stock" / f"{sym}.joblib")
    else:
        save_file(model_file(strategy, "pooled", symbols, info, cutoff), models_dir / "pooled.joblib")


# ---------------------------------------------------------------- one strategy
def run_strategy(strategy, df, cutoff, horizons, symbols, out_dir):
    info = {}
    for h in horizons:
        t0 = time.time()
        progress(f"\n### {strategy} | horizon {h} ###")
        units = {}
        if strategy == "per_stock":
            for sym in symbols:
                progress(f"   [{sym}]")
                units[sym] = run_unit(df[df["symbol"] == sym], h, cutoff, strategy, row_splits, None)
        else:
            units["pooled"] = run_unit(df[df["symbol"].isin(symbols)], h, cutoff, strategy, date_splits, SVM_MAX_ROWS)
        rows = pd.DataFrame([r for u in units.values() for r in u["rows"]])
        method = choose_range_method(rows)
        info[h] = {"units": units, "rows": rows, "method": method}
        rows.to_csv(out_dir / "reports" / f"final_metrics_{strategy}_h{h}.csv", index=False)
        summarise(strategy, h, rows, units, method)
        progress(f"### {strategy} | horizon {h} done in {(time.time() - t0) / 60:.1f} min ###")
    save_models(strategy, info, symbols, cutoff, out_dir / "models")


# ---------------------------------------------------------------- winner rule
def clf_result(per_stock, pooled):
    """Lower mean over the stocks AND better on at least 12 stocks, else tie. Inputs: one value per stock."""
    n_pooled = int((pooled < per_stock).sum())
    n_per = int((per_stock < pooled).sum())
    if pooled.mean() < per_stock.mean() and n_pooled >= MIN_STOCKS_TO_WIN:
        result = "pooled"
    elif per_stock.mean() < pooled.mean() and n_per >= MIN_STOCKS_TO_WIN:
        result = "per_stock"
    else:
        result = "tie"
    return per_stock.mean(), pooled.mean(), n_per, n_pooled, result


def range_result(cov_s, cov_p):
    """Range winner rule (Ibbi 2026-11-21, no width tie-break): mean coverage closer to 80%
    AND closer on at least 12 stocks, else tie. Inputs: one coverage per stock for each strategy."""
    d_s, d_p = (cov_s - RANGE_TARGET).abs(), (cov_p - RANGE_TARGET).abs()   # distance from 80%
    n_pooled = int((d_p < d_s).sum())
    n_per = int((d_s < d_p).sum())
    md_s, md_p = abs(cov_s.mean() - RANGE_TARGET), abs(cov_p.mean() - RANGE_TARGET)
    if md_p < md_s and n_pooled >= MIN_STOCKS_TO_WIN:
        result = "pooled"
    elif md_s < md_p and n_per >= MIN_STOCKS_TO_WIN:
        result = "per_stock"
    else:
        result = "tie"
    return cov_s.mean(), cov_p.mean(), n_per, n_pooled, result


def headline_log_loss(rows):
    """Per stock: TEST log loss of that strategy's headline model (picked on validation)."""
    val = rows[(rows["split"] == "val") & (rows["kind"] == "clf") & rows["name"].isin(MODELS)]
    best = val.loc[val.groupby("symbol")["log_loss"].idxmin(), ["symbol", "name"]]
    test = rows[(rows["split"] == "test") & (rows["kind"] == "clf")]
    return test.merge(best, on=["symbol", "name"]).set_index("symbol")["log_loss"]


def winner_rule(reports_dir, horizons):
    """Compare per_stock vs pooled on the SAME test rows -> final_comparison.csv."""
    say(f"\n{'=' * 78}\n WINNER RULE: per_stock vs pooled (TEST block)\n{'=' * 78}")
    out = []
    for h in horizons:
        r = {s: pd.read_csv(reports_dir / f"final_metrics_{s}_h{h}.csv") for s in ("per_stock", "pooled")}
        # same test rows for both strategies, for every stock and kind (classifier / range)
        keys = {s: r[s][r[s]["split"] == "test"].groupby(["symbol", "kind"])["test_key"].first() for s in r}
        assert keys["per_stock"].equals(keys["pooled"]), f"h={h}: the two strategies have different test rows!"
        say(f"\n horizon {h}: same test rows checked for {len(keys['pooled'])} stock/kind groups")

        test = {s: r[s][(r[s]["split"] == "test") & (r[s]["kind"] == "clf")] for s in r}
        readings = {"avg_of_4": {s: test[s][test[s]["name"].isin(MODELS)].groupby("symbol")["log_loss"].mean() for s in r},
                    "headline": {s: headline_log_loss(r[s]) for s in r}}
        for name in MODELS:
            readings[name] = {s: test[s][test[s]["name"] == name].set_index("symbol")["log_loss"] for s in r}
        say(f" {'classifier reading':<20}{'per_stock':>10}{'pooled':>9}{'per_stock better':>18}{'pooled better':>15}   result")
        for reading, vals in readings.items():
            ms, mp, ns, np_, res = clf_result(vals["per_stock"], vals["pooled"].reindex(vals["per_stock"].index))
            decides = reading == "avg_of_4"            # Ibbi 2026-11-21: the average of the 4 decides
            say(f" {reading + (' (decides)' if decides else ''):<20}{ms:>10.4f}{mp:>9.4f}{ns:>14}/20{np_:>11}/20   {res}")
            out.append(dict(horizon=h, kind="classifier", reading=reading, decides=decides,
                            per_stock_mean=ms, pooled_mean=mp, per_stock_better_on=ns, pooled_better_on=np_, result=res))

        cov = {}
        for s in r:
            method = choose_range_method(r[s])                      # same validation-only choice as before
            t = r[s][(r[s]["split"] == "test") & (r[s]["name"] == RANGE_ROW_NAME[method])].set_index("symbol")
            cov[s] = t["coverage"]
            say(f" range method used by {s}: {method}  (mean width {t['width_pct'].mean():.2f} pp, shown only)")
        ms, mp, ns, np_, res = range_result(cov["per_stock"], cov["pooled"].reindex(cov["per_stock"].index))
        say(f" {'range coverage':<20}{ms:>10.4f}{mp:>9.4f}{ns:>14}/20{np_:>11}/20   {res}")
        out.append(dict(horizon=h, kind="range", reading="chosen_method", decides=True,
                        per_stock_mean=ms, pooled_mean=mp, per_stock_better_on=ns, pooled_better_on=np_, result=res))
    pd.DataFrame(out).to_csv(reports_dir / "final_comparison.csv", index=False)
    say(f"\n saved {reports_dir / 'final_comparison.csv'}")


def replace_winner_section(path):
    """--compare-only: keep the training part of final_summary.txt, swap in the new winner section."""
    old = path.read_text(encoding="utf-8").splitlines()
    start = next(i for i, line in enumerate(old) if "WINNER RULE" in line) - 2   # blank line + '====' above it
    total = [line for line in old if line.startswith("Total time")]            # keep the training time line
    path.write_text("\n".join(old[:start] + SUMMARY_LINES + [""] + total) + "\n", encoding="utf-8")
    print(f"winner section replaced in {path}")


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["per_stock", "pooled", "both"], default="both")
    ap.add_argument("--horizons", nargs="+", type=int, default=HORIZONS)
    ap.add_argument("--symbols", nargs="+", default=SYMBOLS)
    ap.add_argument("--out-dir", default=str(ROOT), help="folder that gets models/ and reports/ (default: repo root)")
    ap.add_argument("--compare-only", action="store_true",
                    help="no training: re-run only the winner rule from the saved final_metrics CSVs")
    args = ap.parse_args()
    warnings.filterwarnings("ignore")                       # sklearn/xgboost FutureWarnings only
    out_dir = Path(args.out_dir)
    (out_dir / "reports").mkdir(parents=True, exist_ok=True)

    if args.compare_only:
        winner_rule(out_dir / "reports", args.horizons)
        replace_winner_section(out_dir / "reports" / "final_summary.txt")
        return

    df = load_all()                                         # freeze guard is inside load_all()
    cutoff = compute_cutoff_date(df)                        # always from all 20 stocks
    assert cutoff == EXPECTED_CUTOFF, f"cutoff {cutoff.date()} is not the FINAL 2024-05-22"
    assert df["date"].max() <= FREEZE_DATE, "a row after the freeze date was loaded!"
    say(f"PSX Compass final training ({VERSION})  |  {len(df)} rows  |  cutoff {cutoff.date()}  |  "
        f"freeze {FREEZE_DATE.date()}  |  {library_versions()}")
    say(f"mode {args.mode}  horizons {args.horizons}  stocks {len(args.symbols)}")

    t0 = time.time()
    modes = ["per_stock", "pooled"] if args.mode == "both" else [args.mode]
    for strategy in modes:
        run_strategy(strategy, df, cutoff, args.horizons, args.symbols, out_dir)

    reports_dir = out_dir / "reports"
    have_both = all((reports_dir / f"final_metrics_{s}_h{h}.csv").exists()
                    for s in ("per_stock", "pooled") for h in args.horizons)
    if have_both:
        winner_rule(reports_dir, args.horizons)
    say(f"\nTotal time {(time.time() - t0) / 60:.1f} min")
    name = "final_summary.txt" if args.mode == "both" else f"final_summary_{args.mode}.txt"
    (reports_dir / name).write_text("\n".join(SUMMARY_LINES) + "\n", encoding="utf-8")
    print(f"summary written to {reports_dir / name}")


if __name__ == "__main__":
    main()
