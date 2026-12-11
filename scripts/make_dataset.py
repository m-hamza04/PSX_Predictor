"""
make_dataset.py
One script: fetch from psxdata -> sort oldest->newest -> build features -> save CSV.

HOW TO USE
    1. Change SYMBOLS below (one or many).
    2. Run:  python make_dataset.py
    3. Find the files in  data/raw/  and  data/features/

This script does NOT train any model. It only produces CSV files.
The feature formulas and the today's-row guard live in src/features.py
(one copy, shared with the live app).

WARNING: do NOT re-run this over data/features/ -- those CSVs are the
frozen training snapshot (end 2026-11-13).
"""
import sys
import time
from pathlib import Path

# add the repo root to the import path, so "from src.features import ..." works
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import psxdata

from src.features import (
    MARKET_SYMBOL,
    build_stock_frame,
    market_returns,
)

# ============================================================================
# CHANGE THIS PART ONLY
# ============================================================================
# 27 candidates (stage 1). The final 20 are cut from this list using the
# data rules in CLAUDE.md section 4 -- never by accuracy or by how the
# price moved over the years.
SYMBOLS = [
    # Commercial banks
    "UBL", "MEBL", "MCB", "ABL",
    # Oil & gas exploration
    "MARI", "PPL", "OGDC", "POL",
    # Fertilizer
    "FATIMA", "FFC", "EFERT",
    # Cement
    "LUCK", "DGKC", "FCCL",
    # Refinery
    "CNERGY", "PRL", "NRL", "ATRL",
    # Oil & gas marketing
    "PSO", "APL",
    # Power generation
    "HUBC",
    # Food
    "NESTLE", "MFFL",
    # Steel
    "MUGHAL", "ISL",
    # Automobile
    "INDU", "HCAR",
]
# ============================================================================

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/features")


# ----------------------------------------------------------------------------
# 1. Fetch
# ----------------------------------------------------------------------------
def fetch(symbol: str) -> pd.DataFrame:
    """Download full history from psxdata. PSX's own site occasionally
    returns an empty/broken page if we hit it too fast (not a wrong ticker),
    so we wait and try once more before giving up."""
    for attempt in (1, 2):
        df = psxdata.stocks(symbol)
        if df is not None and not df.empty:
            return df
        if attempt == 1:
            print(f"[{symbol}] empty response from PSX, waiting 5s and retrying once...")
            time.sleep(5)
    raise RuntimeError(f"psxdata returned no data for '{symbol}' after 2 tries. Check the ticker.")


# ----------------------------------------------------------------------------
# 2. Market return (KSE-100)
# ----------------------------------------------------------------------------
def load_market() -> pd.DataFrame:
    """Fetch KSE-100, save the raw copy, return the daily KSE-100 return per date.
    Stops with a clear message if unavailable, because silently filling
    mkt_ret with blanks would corrupt the dataset."""
    try:
        raw = fetch(MARKET_SYMBOL)
    except Exception as e:
        raise SystemExit(
            f"\nCould not get '{MARKET_SYMBOL}' history from psxdata ({e}).\n"
            "The mkt_ret column needs it. Tell Claude what error you see "
            "so we can choose another source for market return."
        )
    raw.to_csv(RAW_DIR / f"{MARKET_SYMBOL}_raw.csv", index=False)
    return market_returns(raw)          # formula lives in src/features.py


# ----------------------------------------------------------------------------
# 3. Run
# ----------------------------------------------------------------------------
def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mkt = load_market()

    failed = []
    succeeded = []

    for symbol in SYMBOLS:
        time.sleep(1)      # be gentle with PSX's site -- a small gap between requests
        try:
            raw = fetch(symbol)
        except Exception as e:
            print(f"[{symbol}] FAILED TO FETCH: {e}")
            print(f"[{symbol}] -- check the ticker spelling, then skipping it for now.\n")
            failed.append(symbol)
            continue

        raw.to_csv(RAW_DIR / f"{symbol}_raw.csv", index=False)    # untouched original
        df = build_stock_frame(raw, symbol, mkt)

        path = OUT_DIR / f"{symbol}.csv"
        df.to_csv(path, index=False)

        print(f"[{symbol}] saved {path}  ({len(df)} rows, {len(df.columns)} columns)")
        for col in ("target", "target_5d", "target_10d"):
            counts = df[col].value_counts()
            print(f"[{symbol}] {col:10s} UP={counts.get('UP', 0)}  DOWN={counts.get('DOWN', 0)}  "
                  f"NO_CHANGE={counts.get('NO_CHANGE', 0)}  blank(future unknown)={df[col].isna().sum()}")
        print()
        succeeded.append(symbol)

    print("=" * 70)
    print(f"DONE. succeeded={len(succeeded)}  failed={len(failed)}")
    if failed:
        print(f"FAILED SYMBOLS (check spelling against PSX, then retry): {failed}")
    print("Next: run  python scripts/check_candidates.py  to see the selection-rule table.")


if __name__ == "__main__":
    main()
