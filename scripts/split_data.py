"""
split_data.py
Stage 5: the loader for the PSX Next-Session Predictor.

What this script does, in plain words:
  1. Loads all 20 stocks' feature CSVs into one table.
  2. Picks ONE cutoff date for every stock (CLAUDE.md section 9, FINAL 75/25).
  3. For each horizon (1, 5, 10 days), splits rows into train / gap / test,
     where the "gap" rows are dropped completely so no training label can
     ever look forward into the test period (see the big comment below).
  4. Drops "bad-label" rows (CLAUDE.md Known Data Issues table, FINAL): a
     row whose own price data is broken (is_anomaly, or a >15% 1-day move
     not caught by is_anomaly -- e.g. an unadjusted stock split), OR whose
     label looks forward exactly `horizon` rows into such a row. Dropped
     from BOTH train and test, for every horizon -- bad price data corrupts
     a label the same way whichever side of the split it lands on.
  5. For classification, keeps only UP/DOWN rows (drops NO_CHANGE and blank).
  6. For the range models, keeps all rows with a real continuous return
     (drops only the blank "future unknown" rows -- NO_CHANGE rows DO count
     for regression, they are not noise there).

This script does NOT train anything. It only builds and checks the splits.
Stage 6's training script will import make_split() from here.

Usage:
    python scripts/split_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

# Data lives one level up from scripts/ (repo_root/data/features). Using the file's own
# location means it works no matter which folder VS Code or the terminal is opened in.
FEATURES_DIR = Path(__file__).resolve().parent.parent / "data" / "features"

SYMBOLS = [
    "MCB", "MEBL", "UBL",
    "DGKC", "FCCL", "LUCK",
    "EFERT", "FATIMA", "FFC",
    "OGDC", "POL",
    "ATRL", "PRL",
    "APL", "PSO",
    "HUBC",
    "ISL", "MUGHAL",
    "HCAR", "INDU",
]

FEATURES = [
    "ret_1d", "ret_5d", "sma20_ratio", "vol_10d", "gap_pct",
    "vol_ratio", "rsi_14", "close_pos", "mkt_ret",
]

# horizon -> (classification label column, continuous return column)
HORIZON_COLUMNS = {
    1: ("target", "next_ret"),
    5: ("target_5d", "next_ret_5d"),
    10: ("target_10d", "next_ret_10d"),
}

TEST_FRACTION = 0.25   # FINAL, CLAUDE.md section 9

FREEZE_DATE = pd.Timestamp("2026-11-13")   # FINAL 2026-11-19, CLAUDE.md section 9: nothing newer than
                                            # this Friday may enter train, validation or test.

EXTREME_MOVE_THRESHOLD = 0.15   # FINAL 2026-11-18, CLAUDE.md Known Data Issues table:
                                 # a |ret_1d| this big is not caught by is_anomaly (which
                                 # only checks a row against its own high/low, not the
                                 # previous close) but is just as damaging to training.


def load_all(freeze_date: pd.Timestamp = FREEZE_DATE) -> pd.DataFrame:
    """Load all 20 stocks into one long table, each stock already sorted
    oldest -> newest (make_dataset.py guarantees this when it builds the CSV).

    FREEZE GUARD (CLAUDE.md section 9, FINAL): rows after `freeze_date` are
    dropped, and the labels of the last h rows are blanked for each horizon,
    because those labels would look at prices AFTER the freeze date. So even
    if a CSV is rebuilt on a later day, nothing newer than the freeze date
    can reach training, validation or test."""
    frames = []
    for symbol in SYMBOLS:
        df = pd.read_csv(FEATURES_DIR / f"{symbol}.csv", parse_dates=["date"])
        df = df[df["date"] <= freeze_date].sort_values("date").reset_index(drop=True)
        for h, (label_col, ret_col) in HORIZON_COLUMNS.items():
            df.loc[len(df) - h:, [label_col, ret_col]] = np.nan   # label looks past the freeze date
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def compute_cutoff_date(df: pd.DataFrame, test_fraction: float = TEST_FRACTION) -> pd.Timestamp:
    """One cutoff date for every stock (CLAUDE.md section 9).

    We take the sorted list of distinct calendar dates that appear anywhere
    in the pooled data, and put the first 75% of those dates in "train" and
    the last 25% in "test". The cutoff date is the last date in the train
    portion. Using distinct DATES (not row count) is what makes this "one
    cutoff date for all stocks" rather than a different cutoff per stock.
    """
    all_dates = np.sort(df["date"].unique())
    n_train_dates = round(len(all_dates) * (1 - test_fraction))
    cutoff_date = pd.Timestamp(all_dates[n_train_dates - 1])
    return cutoff_date


def bad_label_mask(stock: pd.DataFrame, horizon: int) -> np.ndarray:
    """True for a row that must be dropped for this horizon's model
    (CLAUDE.md Known Data Issues table, FINAL 2026-11-18).

    A row's OWN data is bad if either is true:
      - is_anomaly is True (psxdata flagged the row itself), or
      - |ret_1d| > 15% (an extreme move not caught by is_anomaly at all --
        e.g. LUCK's -79.5% and UBL's -50.1% are unadjusted stock splits,
        not real crashes, but the raw data has no way to know that).

    A row must ALSO be dropped if its own LABEL looks forward exactly
    `horizon` rows into a row that is bad by the rule above -- the label
    itself would then be built from broken price data. This mirrors the
    is_anomaly rule already decided on 2026-11-15, just widened to also
    catch the >15% rows that is_anomaly misses.

    `stock` must already be ONE stock's rows, sorted oldest -> newest.
    """
    own_bad = (stock["is_anomaly"].to_numpy() |
               (stock["ret_1d"].abs() > EXTREME_MOVE_THRESHOLD).to_numpy())
    n = len(stock)
    label_bad = np.zeros(n, dtype=bool)
    label_bad[: n - horizon] = own_bad[horizon:]   # row i's label looks at row i+horizon
    return own_bad | label_bad


def make_split(df: pd.DataFrame, horizon: int, cutoff_date: pd.Timestamp):
    """Split one horizon's rows into train and test, with a leakage gap.

    WHY THE GAP: next_ret_5d (say) for a row is already computed in the CSV
    as "close 5 trading rows ahead / close today - 1". If a training row
    sits only 2 rows before the cutoff, its label looks 3 rows PAST the
    cutoff -- i.e. the label is partly built from prices that belong to the
    test period. That is a leak: the model's training target would depend
    on data that is supposed to be unseen.

    The fix (same idea as sklearn's TimeSeriesSplit(gap=...), which CLAUDE.md
    section 9 already uses for the CV folds): drop the `horizon` rows right
    after the cutoff entirely. They go into neither train nor test. Once
    that gap exists, the furthest a training label can reach is exactly the
    last gap row -- never into test -- and test only ever looks at rows that
    start after the gap, so no leakage either direction.

    This has to be done PER STOCK (not on the pooled table) because "gap of
    h rows" means h TRADING rows of that specific stock, and because a row
    position in the pooled table means nothing (it mixes 20 stocks).
    """
    label_col, ret_col = HORIZON_COLUMNS[horizon]
    train_parts, test_parts = [], []

    for symbol in SYMBOLS:
        stock = df.loc[df["symbol"] == symbol].sort_values("date").reset_index(drop=True)
        dates = stock["date"].to_numpy()

        # last row position whose date is <= cutoff_date, for THIS stock
        cutoff_idx = np.searchsorted(dates, np.datetime64(cutoff_date), side="right") - 1

        keep = ~bad_label_mask(stock, horizon)   # drop bad-label rows, see docstring above

        train_rows = stock.iloc[: cutoff_idx + 1][keep[: cutoff_idx + 1]]
        # rows at position (cutoff_idx+1) .. (cutoff_idx+horizon) are the gap -> dropped
        test_rows = stock.iloc[cutoff_idx + 1 + horizon:][keep[cutoff_idx + 1 + horizon:]]

        train_parts.append(train_rows)
        test_parts.append(test_rows)

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    return train_df, test_df, label_col, ret_col


def classification_rows(split_df: pd.DataFrame, label_col: str) -> pd.DataFrame:
    """Keep only UP/DOWN rows (CLAUDE.md section 6). Drops NO_CHANGE and blank."""
    return split_df[split_df[label_col].isin(["UP", "DOWN"])]


def regression_rows(split_df: pd.DataFrame, ret_col: str) -> pd.DataFrame:
    """Keep every row with a real continuous return. Drops only the blank
    'future unknown' rows -- NO_CHANGE rows ARE kept here, they are a real
    outcome for the range model, not noise to filter out."""
    return split_df[split_df[ret_col].notna()]


def main() -> None:
    df = load_all()
    cutoff_date = compute_cutoff_date(df)
    print(f"Loaded {len(df)} rows across {df['symbol'].nunique()} stocks.")
    print(f"Cutoff date (75/25 split, FINAL): {cutoff_date.date()}\n")

    for horizon in (1, 5, 10):
        # how many rows the bad-label rule removes, summed across all 20 stocks,
        # BEFORE the gap/cutoff split -- printed once per horizon for verification
        n_bad = sum(
            bad_label_mask(df.loc[df["symbol"] == s].sort_values("date").reset_index(drop=True), horizon).sum()
            for s in SYMBOLS
        )
        train_df, test_df, label_col, ret_col = make_split(df, horizon, cutoff_date)

        train_clf = classification_rows(train_df, label_col)
        test_clf = classification_rows(test_df, label_col)
        train_reg = regression_rows(train_df, ret_col)
        test_reg = regression_rows(test_df, ret_col)

        # --- sanity checks: these must never fail ---
        assert train_df["date"].max() <= cutoff_date, "train leaked past cutoff!"
        assert test_df["date"].min() > cutoff_date, "test starts before cutoff!"
        gap_days = (test_df["date"].min() - train_df["date"].max()).days
        assert gap_days >= 0, "train/test overlap in calendar time!"

        print(f"--- Horizon {horizon} day(s) ---")
        print(f"  bad-label rows dropped (is_anomaly or |ret_1d|>{EXTREME_MOVE_THRESHOLD*100:.0f}%, own or label-contaminated): {n_bad}")
        print(f"  train rows (all labels):   {len(train_df):6d}   "
              f"({train_df['date'].min().date()} to {train_df['date'].max().date()})")
        print(f"  test  rows (all labels):   {len(test_df):6d}   "
              f"({test_df['date'].min().date()} to {test_df['date'].max().date()})")
        print(f"  classification: train={len(train_clf):6d} ({100*len(train_clf)/len(train_df):.1f}% kept)  "
              f"test={len(test_clf):6d} ({100*len(test_clf)/len(test_df):.1f}% kept)")
        print(f"  regression:     train={len(train_reg):6d} ({100*len(train_reg)/len(train_df):.1f}% kept)  "
              f"test={len(test_reg):6d} ({100*len(test_reg)/len(test_df):.1f}% kept)")
        print(f"  sanity check: last train date {train_df['date'].max().date()} -> "
              f"first test date {test_df['date'].min().date()}  (gap = {gap_days} calendar days)\n")


if __name__ == "__main__":
    main()
