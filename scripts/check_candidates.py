"""
check_candidates.py
Reads the CSVs already built by make_dataset.py and prints the
selection-rule table for CT-378 stage 1 (choosing the stock list).

Rule (CLAUDE.md section 4): stocks are kept or dropped by DATA QUALITY
ONLY -- never by accuracy, never by how much the price went up or down.
This script never looks at any model, probability or return quality;
it only checks whether the data itself is usable.

Usage:
    python check_candidates.py
(run this AFTER make_dataset.py has built data/raw/<SYMBOL>_raw.csv
 for every symbol in SYMBOLS)
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")
FEATURES_DIR = Path("data/features")

# Sector map, so we can apply the "max N per sector" cap.
SECTORS = {
    "UBL": "Commercial Banks", "MEBL": "Commercial Banks",
    "MCB": "Commercial Banks", "ABL": "Commercial Banks",
    "MARI": "Oil & Gas Exploration", "PPL": "Oil & Gas Exploration",
    "OGDC": "Oil & Gas Exploration", "POL": "Oil & Gas Exploration",
    "FATIMA": "Fertilizer", "FFC": "Fertilizer", "EFERT": "Fertilizer",
    "LUCK": "Cement", "DGKC": "Cement", "FCCL": "Cement",
    "CNERGY": "Refinery", "PRL": "Refinery", "NRL": "Refinery", "ATRL": "Refinery",
    "PSO": "Oil & Gas Marketing", "APL": "Oil & Gas Marketing",
    "HUBC": "Power Generation",
    "NESTLE": "Food", "MFFL": "Food",
    "MUGHAL": "Steel", "ISL": "Steel",
    "INDU": "Automobile", "HCAR": "Automobile",
}

# ---- thresholds (data rules, decided BEFORE looking at any result) --------
MIN_USABLE_YEARS = 8          # CLAUDE.md section 4, PROPOSED
MAX_ZERO_VOL_PCT = 5.0        # flag if more than 5% of days have zero volume
MAX_LONG_GAP_DAYS = 60        # flag if any single gap in trading is longer than this
SECTOR_CAP = 3                # max stocks kept per sector in the final 20


def analyse_one(symbol: str) -> dict | None:
    raw_path = RAW_DIR / f"{symbol}_raw.csv"
    if not raw_path.exists():
        return {"symbol": symbol, "status": "NO FILE -- fetch failed, check ticker"}

    df = pd.read_csv(raw_path)
    df.columns = [c.lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    df = df.drop_duplicates(subset="date").sort_values("date").reset_index(drop=True)

    years = (df["date"].max() - df["date"].min()).days / 365.25
    zero_vol = int((df["volume"] == 0).sum())
    zero_vol_pct = round(100 * zero_vol / len(df), 2)

    gaps = df["date"].diff().dt.days
    max_gap = int(gaps.max()) if gaps.notna().any() else 0
    n_long_gaps = int((gaps > 7).sum())

    ret = df["close"].pct_change()
    big_moves = int((ret.abs() > 0.10).sum())

    anomaly_count = int(df["is_anomaly"].astype(str).str.upper().eq("TRUE").sum()) \
        if "is_anomaly" in df.columns else 0

    # INFO ONLY -- never used to decide inclusion. Shown so you can see it,
    # not so it drives the cut.
    total_change_pct = round(100 * (df["close"].iloc[-1] / df["close"].iloc[0] - 1), 1)

    flags = []
    if years < MIN_USABLE_YEARS:
        flags.append(f"FAIL: only {years:.1f}y history (<{MIN_USABLE_YEARS}y)")
    if zero_vol_pct > MAX_ZERO_VOL_PCT:
        flags.append(f"FAIL: {zero_vol_pct}% zero-volume days (>{MAX_ZERO_VOL_PCT}%)")
    if max_gap > MAX_LONG_GAP_DAYS:
        flags.append(f"FLAG: {max_gap}-day trading gap (possible suspension -- check PSX news)")
    if big_moves > 15:
        flags.append(f"FLAG: {big_moves} days moved >10% (check for unadjusted bonus/split)")

    return {
        "symbol": symbol,
        "sector": SECTORS.get(symbol, "?"),
        "rows": len(df),
        "from": df["date"].min().date(),
        "to": df["date"].max().date(),
        "years": round(years, 1),
        "zero_vol_days": zero_vol,
        "zero_vol_pct": zero_vol_pct,
        "max_gap_days": max_gap,
        "n_gaps_gt7d": n_long_gaps,
        "moves_gt10pct": big_moves,
        "is_anomaly": anomaly_count,
        "total_change_pct (info only, NOT a selection criterion)": total_change_pct,
        "flags": "; ".join(flags) if flags else "ok",
    }


def main() -> None:
    rows = []
    for symbol in sorted(SECTORS.keys()):
        result = analyse_one(symbol)
        if result is not None:
            rows.append(result)

    table = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", None)

    print("=" * 100)
    print("SELECTION-RULE TABLE (data quality only -- never by price or accuracy)")
    print("=" * 100)
    print(table.to_string(index=False))

    print("\n" + "=" * 100)
    print("PER-SECTOR COUNT (cap is", SECTOR_CAP, "per sector for the final 20)")
    print("=" * 100)
    if "sector" in table.columns:
        print(table.groupby("sector")["symbol"].apply(list).to_string())

    failing = table[table["flags"].astype(str).str.contains("FAIL", na=False)] \
        if "flags" in table.columns else pd.DataFrame()
    print("\n" + "=" * 100)
    print("STOCKS FAILING A HARD RULE (candidates to drop first)")
    print("=" * 100)
    print(failing[["symbol", "sector", "flags"]].to_string(index=False) if len(failing) else "none")

    flagging = table[
        table["flags"].astype(str).str.contains("FLAG", na=False)
        & ~table["flags"].astype(str).str.contains("FAIL", na=False)
    ] if "flags" in table.columns else pd.DataFrame()
    print("\n" + "=" * 100)
    print("STOCKS WITH A SOFT FLAG (look at these manually before deciding)")
    print("=" * 100)
    print(flagging[["symbol", "sector", "flags"]].to_string(index=False) if len(flagging) else "none")


if __name__ == "__main__":
    main()
