"""
train_per_stock.py
Stage 6 (per_stock mode, horizons 1/5/10): trains one set of models for
EACH stock separately. A stock's models never see another stock's rows.

What happens for one stock, one horizon:
  1. Take that stock's own train rows (from split_data.make_split).
  2. Tune each of the 4 classifiers with GridSearchCV, using TimeSeriesSplit
     (5 folds, gap=horizon) so tuning never peeks at the future.
  3. Refit the best version of each model and calibrate its probabilities
     (sigmoid calibration, per CLAUDE.md section 9).
  4. Score every model -- and two honest baselines -- on that stock's own
     test rows (the 25% held-out block, touched only now).
  5. Repeat for all 20 stocks, then report the AVERAGE across stocks with a
     bootstrap confidence interval (because one stock's score alone is noisy).

This script does NOT touch pooled mode. That is a separate script, started
only after this one is verified (agreed with Ibbi, 2026-11-16).

Usage:
    python scripts/train_per_stock.py
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, brier_score_loss, log_loss, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

from split_data import FEATURES, SYMBOLS, compute_cutoff_date, load_all, make_split, classification_rows

RANDOM_STATE = 42   # FINAL, CLAUDE.md section 9: fixed for reproducibility


def build_search(model_name: str, horizon: int):
    """One Pipeline (imputer -> scaler -> model) + its small tuning grid.
    Same grid for every stock -- CLAUDE.md section 9: 'no per-stock hand
    tuning'. Grids are deliberately small and regularised (shallow trees,
    large min_samples_leaf) because each stock only has ~1,500 train rows.
    """
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    if model_name == "logreg":
        model = LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)
        grid = {"model__C": [0.01, 0.1, 1.0]}
    elif model_name == "rf":
        model = RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE)
        grid = {"model__max_depth": [3, 5], "model__min_samples_leaf": [20, 50]}
    elif model_name == "xgb":
        model = XGBClassifier(
            n_estimators=100, eval_metric="logloss",
            random_state=RANDOM_STATE, verbosity=0,
        )
        grid = {"model__max_depth": [2, 3], "model__learning_rate": [0.05, 0.1]}
    elif model_name == "svm":
        model = SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)
        grid = {"model__C": [0.1, 1.0], "model__gamma": ["scale"]}
    else:
        raise ValueError(model_name)

    pipe = Pipeline([("imputer", imputer), ("scaler", scaler), ("model", model)])
    cv = TimeSeriesSplit(n_splits=5, gap=horizon)
    search = GridSearchCV(pipe, grid, scoring="neg_log_loss", cv=cv, n_jobs=-1)
    return search


def train_and_calibrate(model_name: str, X_train, y_train, horizon: int):
    """Find the best hyperparameters (step above), then wrap the tuned
    pipeline in sigmoid calibration (CLAUDE.md section 9: 'Probability
    calibration: sigmoid, isotonic overfits small data')."""
    search = build_search(model_name, horizon)
    search.fit(X_train, y_train)
    best_pipe = search.best_estimator_

    cv = TimeSeriesSplit(n_splits=5, gap=horizon)
    calibrated = CalibratedClassifierCV(best_pipe, method="sigmoid", cv=cv)
    calibrated.fit(X_train, y_train)
    return calibrated, search.best_params_


def to_binary(y: pd.Series) -> np.ndarray:
    """UP -> 1, DOWN -> 0. XGBoost's sklearn wrapper requires numeric
    labels; every model uses this same encoding so nothing drifts."""
    return (y == "UP").astype(int).to_numpy()


def baseline_majority(y_train_bin: np.ndarray, n_test: int):
    """Always predicts whichever class (UP=1/DOWN=0) was more common in train."""
    majority = int(round(y_train_bin.mean()))   # 1 if UP was more common, else 0
    p_up = y_train_bin.mean()
    p_up = min(max(p_up, 1e-6), 1 - 1e-6)        # avoid log(0) in log loss
    preds = np.full(n_test, majority)
    probs_up = np.full(n_test, p_up)
    return preds, probs_up


def baseline_yesterday(test_df):
    """1-day only: predicts the SAME direction as today's own return
    (ret_1d, already known at prediction time -- it is a feature, not a
    leak). 'Stock went up today -> assume up tomorrow.'"""
    preds = np.where(test_df["ret_1d"] > 0, 1, 0)
    probs_up = np.where(test_df["ret_1d"] > 0, 0.99, 0.01)   # a hard guess, clipped for log loss
    return preds, probs_up


def evaluate(y_true_bin: np.ndarray, preds_bin: np.ndarray, probs_up: np.ndarray) -> dict:
    return {
        "log_loss": log_loss(y_true_bin, probs_up, labels=[0, 1]),
        "roc_auc": roc_auc_score(y_true_bin, probs_up) if len(np.unique(y_true_bin)) > 1 else np.nan,
        "accuracy": accuracy_score(y_true_bin, preds_bin),
        "brier": brier_score_loss(y_true_bin, probs_up),
    }


def bootstrap_ci(values: list, n_boot: int = 2000, seed: int = RANDOM_STATE):
    """95% confidence interval on the MEAN across stocks, via bootstrap
    resampling of the per-stock scores (not of individual rows)."""
    rng = np.random.default_rng(seed)
    values = np.array(values)
    means = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(n_boot)]
    return np.mean(values), np.percentile(means, 2.5), np.percentile(means, 97.5)


def run_horizon(horizon: int, df: pd.DataFrame, cutoff_date: pd.Timestamp) -> dict:
    """Run the full per_stock pipeline for ONE horizon (1, 5 or 10 days).
    Same code for every horizon -- only the label column and the gap size
    change, both handled already inside make_split(). The 'same direction
    as yesterday' baseline only makes sense for the 1-day horizon (CLAUDE.md
    section 9), so it is skipped for 5/10-day."""
    MODEL_NAMES = ["logreg", "rf", "xgb", "svm"]   # FINAL, CLAUDE.md section 9: exactly these 4
    baseline_names = ["baseline_majority"] + (["baseline_yesterday"] if horizon == 1 else [])
    per_stock_results = {name: [] for name in MODEL_NAMES + baseline_names}

    for symbol in SYMBOLS:
        stock_df = df.loc[df["symbol"] == symbol]
        train_df, test_df, label_col, _ = make_split(stock_df, horizon, cutoff_date)
        train_clf = classification_rows(train_df, label_col)
        test_clf = classification_rows(test_df, label_col)

        X_train, y_train = train_clf[FEATURES], to_binary(train_clf[label_col])
        X_test, y_test = test_clf[FEATURES], to_binary(test_clf[label_col])

        # --- baselines ---
        preds, probs = baseline_majority(y_train, len(y_test))
        per_stock_results["baseline_majority"].append(evaluate(y_test, preds, probs))

        if horizon == 1:
            preds, probs = baseline_yesterday(test_clf)
            per_stock_results["baseline_yesterday"].append(evaluate(y_test, preds, probs))

        # --- the 4 classifiers ---
        for name in MODEL_NAMES:
            model, best_params = train_and_calibrate(name, X_train, y_train, horizon)
            probs_up = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
            preds = model.predict(X_test)
            metrics = evaluate(y_test, preds, probs_up)
            metrics["best_params"] = best_params
            per_stock_results[name].append(metrics)

        print(f"  {symbol}: train={len(X_train)} test={len(X_test)} done")

    # --- summary: average across stocks, with bootstrap CI ---
    print(f"\n{'='*70}")
    print(f"HORIZON = {horizon} day — averaged across {len(SYMBOLS)} stocks")
    print(f"{'='*70}")
    print(f"{'Model':<20}{'LogLoss':<22}{'ROC-AUC':<22}{'Accuracy':<10}")
    for name, results in per_stock_results.items():
        ll = [r["log_loss"] for r in results]
        auc = [r["roc_auc"] for r in results if not np.isnan(r["roc_auc"])]
        acc = [r["accuracy"] for r in results]
        ll_mean, ll_lo, ll_hi = bootstrap_ci(ll)
        auc_mean, auc_lo, auc_hi = bootstrap_ci(auc)
        acc_mean, acc_lo, acc_hi = bootstrap_ci(acc)
        print(f"{name:<20}"
              f"{ll_mean:.4f} [{ll_lo:.4f},{ll_hi:.4f}]  "
              f"{auc_mean:.4f} [{auc_lo:.4f},{auc_hi:.4f}]  "
              f"{acc_mean:.4f}")

    return per_stock_results


def main(horizons=(1, 5, 10)):
    warnings.filterwarnings("ignore", category=FutureWarning)   # noisy SVC(probability=True) notice only
    df = load_all()
    cutoff_date = compute_cutoff_date(df)

    all_results = {}
    for horizon in horizons:
        print(f"\n### per_stock, horizon = {horizon} day ###")
        all_results[horizon] = run_horizon(horizon, df, cutoff_date)
    return all_results


if __name__ == "__main__":
    main()
