"""
check_features.py  --  Stage B regression check.

Rebuilds the 25-column feature table IN MEMORY with src/features.py from
data/raw/<SYMBOL>_raw.csv + data/raw/KSE100_raw.csv, and compares it with
the frozen data/features/<SYMBOL>.csv (rows up to 2026-11-13).

It writes NOTHING. It only reads and compares.

Usage (from the repo root):
    python scripts/check_features.py              # all 20 stocks
    python scripts/check_features.py MCB FATIMA   # only these
"""
import sys
from pathlib import Path

# add the repo root to the import path, so "from src.features import ..." works
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.features import FINAL_COLUMNS, build_stock_frame, market_returns

RAW_DIR = ROOT / "data" / "raw"
FEAT_DIR = ROOT / "data" / "features"
FREEZE_DATE = pd.Timestamp("2026-11-13")
TOL = 1e-9          # largest allowed difference in a number column
SYMBOLS = ["MCB", "MEBL", "UBL", "DGKC", "FCCL", "LUCK", "EFERT", "FATIMA", "FFC",
           "OGDC", "POL", "ATRL", "PRL", "APL", "PSO", "HUBC", "ISL", "MUGHAL",
           "HCAR", "INDU"]


def compare(symbol: str, mkt: pd.DataFrame) -> bool:
    """Rebuild one stock in memory and compare it column by column with the saved CSV."""
    raw = pd.read_csv(RAW_DIR / f"{symbol}_raw.csv")
    new = build_stock_frame(raw, symbol, mkt)
    old = pd.read_csv(FEAT_DIR / f"{symbol}.csv", parse_dates=["date"])

    # keep only rows up to the freeze date, in both tables
    new = new[new["date"] <= FREEZE_DATE].reset_index(drop=True)
    old = old[old["date"] <= FREEZE_DATE].reset_index(drop=True)

    ok = True
    if list(new.columns) != FINAL_COLUMNS or list(old.columns) != FINAL_COLUMNS:
        print(f"  columns differ")
        return False
    if len(new) != len(old):
        print(f"  row count differs: rebuilt={len(new)} saved={len(old)}")
        return False
    if not (new["date"].values == old["date"].values).all():
        print(f"  dates differ")
        return False

    worst = 0.0                              # largest number difference seen
    for col in FINAL_COLUMNS:
        if col == "date":
            continue
        a, b = new[col], old[col]
        if pd.api.types.is_numeric_dtype(b) and not pd.api.types.is_bool_dtype(b):
            a = a.astype(float).to_numpy()
            b = b.astype(float).to_numpy()
            same_blank = np.isnan(a) == np.isnan(b)       # blanks in the same places
            diff = np.abs(a - b)[~np.isnan(a) & ~np.isnan(b)]
            col_worst = diff.max() if len(diff) else 0.0
            worst = max(worst, col_worst)
            if not same_blank.all() or col_worst > TOL:
                print(f"  {col}: blanks differ={int((~same_blank).sum())}  max diff={col_worst:.2e}")
                ok = False
        else:
            # text / True-False columns: must match exactly.
            # pandas says blank != blank, so count blanks separately:
            # a row is fine if both are blank, or both are filled and equal.
            both_blank = a.isna() & b.isna()
            both_equal = a.notna() & b.notna() & (a.astype(str) == b.astype(str))
            n_bad = int((~(both_blank | both_equal)).sum())
            if n_bad:
                print(f"  {col}: {n_bad} rows differ")
                ok = False

    print(f"  -> rows={len(new)}  {new['date'].min().date()} .. {new['date'].max().date()}  "
          f"max number diff={worst:.2e}  {'IDENTICAL' if ok else 'DIFFERENT'}")
    return ok


def main() -> None:
    symbols = sys.argv[1:] or SYMBOLS
    mkt = market_returns(pd.read_csv(RAW_DIR / "KSE100_raw.csv"))
    results = {}
    for s in symbols:
        print(f"[{s}]")
        results[s] = compare(s, mkt)
    n_ok = sum(results.values())
    print("=" * 60)
    print(f"{n_ok} of {len(results)} stocks IDENTICAL (tolerance {TOL})")
    bad = [s for s, ok in results.items() if not ok]
    if bad:
        print(f"DIFFERENT: {bad}")
        sys.exit(1)


if __name__ == "__main__":
    main()
