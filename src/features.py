"""
src/features.py
The ONE copy of the feature code and the today's-row guard.

Used by:
    scripts/make_dataset.py   (built the frozen training CSVs)
    src/live.py               (Stage D: live prediction, same formulas)
    scripts/replay.py         (Stage D2)

This file never downloads anything and never writes files.
It only turns a raw price table into the 25-column feature table.
"""
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# PSX trading calendar (CLAUDE.md section 3, FINAL). All comparisons are in
# PKT (Pakistan time), never server time -- the server this script runs on
# could be anywhere.
PKT = ZoneInfo("Asia/Karachi")
CLOSE_TIME_MON_THU = (15, 30)   # Monday-Thursday: one session, closes 15:30 PKT
CLOSE_TIME_FRI = (16, 30)       # Friday: two sessions with a midday pause,
                                 # but the pause is NOT a close -- the day
                                 # only finishes at 16:30 PKT

MARKET_SYMBOL = "KSE100"      # index used for the mkt_ret column
DEADZONE = 0.003              # FINAL (locked 2026-11-15): 1-day moves smaller than +-0.3% are labelled NO_CHANGE
HORIZONS = (5, 10)            # extra label horizons in trading days (about 1 and 2 weeks)
# For a longer horizon h the dead zone grows with the square root of h:
#   5 days -> 0.3% x sqrt(5) = 0.67%,   10 days -> 0.3% x sqrt(10) = 0.95%

FINAL_COLUMNS = [
    "date", "symbol", "open", "high", "low", "close", "volume", "is_anomaly",
    "ldcp", "change_pct",
    "ret_1d", "ret_5d", "sma20_ratio", "vol_10d", "gap_pct", "vol_ratio",
    "rsi_14", "close_pos", "mkt_ret",
    "target", "next_ret",                       # 1-day label
    "target_5d", "next_ret_5d",                 # 5-day label
    "target_10d", "next_ret_10d",               # 10-day label
]

# The 9 columns the model will be allowed to read later.
FEATURES = [
    "ret_1d", "ret_5d", "sma20_ratio", "vol_10d", "gap_pct",
    "vol_ratio", "rsi_14", "close_pos", "mkt_ret",
]


# ----------------------------------------------------------------------------
# 1. Today's-row guard and sorting
# ----------------------------------------------------------------------------
def market_has_closed_today(now: datetime) -> bool:
    """True once the current PKT time is past TODAY's real close.
    now.weekday(): Monday=0 ... Sunday=6."""
    weekday = now.weekday()
    if weekday in (5, 6):                 # Saturday, Sunday: market is shut,
        return True                       # so there is no "today" row to worry about
    close_hour, close_minute = CLOSE_TIME_FRI if weekday == 4 else CLOSE_TIME_MON_THU
    close_time = now.replace(hour=close_hour, minute=close_minute, second=0, microsecond=0)
    return now >= close_time


def drop_unfinished_today_row(df: pd.DataFrame, now: datetime = None) -> pd.DataFrame:
    """The today's-row guard (CLAUDE.md section 3).
    psxdata can hand back TODAY's row while the market is still open (or
    during Friday's midday pause) -- that row's close is not final yet, so
    every feature/label built from it would be wrong. If the newest row in
    df is dated today AND today's session has not closed yet in PKT, drop
    that one row. Nothing else is ever dropped by this guard."""
    if now is None:
        now = datetime.now(PKT)
    if len(df) == 0:
        return df
    last_row_date = df["date"].iloc[-1].date()
    if last_row_date == now.date() and not market_has_closed_today(now):
        print(f"[guard] today's row ({last_row_date}) is not a completed "
              "session yet (PKT market hours) -- dropping it.")
        df = df.iloc[:-1].reset_index(drop=True)
    return df


def prepare_raw(raw: pd.DataFrame) -> pd.DataFrame:
    """Lower-case columns, drop duplicate dates, sort OLDEST -> NEWEST,
    then apply the today's-row guard."""
    df = raw.copy()
    df.columns = [c.lower() for c in df.columns]
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    if "is_anomaly" not in df.columns:
        df["is_anomaly"] = False

    df = df.drop_duplicates(subset="date", keep="last")
    df = df.sort_values("date").reset_index(drop=True)    # sort BEFORE any shift/rolling
    assert df["date"].is_monotonic_increasing, "dates must be oldest -> newest"
    df = drop_unfinished_today_row(df)                     # today's-row guard
    return df[["date", "open", "high", "low", "close", "volume", "is_anomaly"]]


def report_data_issues(df: pd.DataFrame, symbol: str) -> None:
    """Prints warnings only. Rows are NOT dropped, because removing a day
    would make 'previous close' span two days."""
    bad_ohlc = (
        (df["high"] < df["low"])
        | (df["close"] > df["high"]) | (df["close"] < df["low"])
        | (df["open"] > df["high"]) | (df["open"] < df["low"])
    ).sum()
    zero_vol = (df["volume"] == 0).sum()
    long_gaps = (df["date"].diff().dt.days > 7).sum()
    big_moves = (df["close"].pct_change().abs() > 0.10).sum()
    print(f"[{symbol}] rows={len(df)} from {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"[{symbol}] bad_ohlc={bad_ohlc} zero_volume={zero_vol} "
          f"gaps>7d={long_gaps} moves>10%={big_moves}  (check these)")


# ----------------------------------------------------------------------------
# 2. Market return (KSE-100)
# ----------------------------------------------------------------------------
def market_returns(raw_market: pd.DataFrame) -> pd.DataFrame:
    """Daily KSE-100 return per date, from the raw KSE-100 table.
    mkt_ret = today's KSE-100 close / previous trading day's close - 1."""
    k = prepare_raw(raw_market)
    k["mkt_ret"] = k["close"].pct_change()
    return k[["date", "mkt_ret"]]


# ----------------------------------------------------------------------------
# 3. Indicators
# ----------------------------------------------------------------------------
def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder RSI on a 0-100 scale. Uses only today and the past."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss
    return 100 - 100 / (1 + rs)


# ----------------------------------------------------------------------------
# 4. Build the 25-column table for one stock
# ----------------------------------------------------------------------------
def build_stock_frame(raw: pd.DataFrame, symbol: str, mkt: pd.DataFrame) -> pd.DataFrame:
    df = prepare_raw(raw)
    report_data_issues(df, symbol)
    df["symbol"] = symbol

    c, o, h, l, v = df["close"], df["open"], df["high"], df["low"], df["volume"]

    # derived by us: previous trading day's close, and the change from it
    df["ldcp"] = c.shift(1)
    df["change_pct"] = (c / df["ldcp"] - 1) * 100          # display only

    # features: today and the past ONLY
    df["ret_1d"] = c.pct_change()
    df["ret_5d"] = c.pct_change(5)
    df["sma20_ratio"] = c / c.rolling(20).mean()
    df["vol_10d"] = df["ret_1d"].rolling(10).std()
    df["gap_pct"] = o / df["ldcp"] - 1
    df["vol_ratio"] = v / v.rolling(20).mean()
    df["rsi_14"] = rsi(c, 14)
    day_range = h - l
    df["close_pos"] = np.where(day_range > 0, (c - l) / day_range, 0.5)

    # market return, matched by date
    df = df.merge(mkt, on="date", how="left")

    # the ONLY columns that look at tomorrow (next trading row, not next calendar day)
    df["next_ret"] = c.shift(-1) / c - 1
    # UP / DOWN / NO_CHANGE are written explicitly. A blank target means only one thing:
    # "the future is unknown" (the last rows of the file), never "no change".
    target = pd.Series(np.nan, index=df.index, dtype=object)
    target[df["next_ret"].notna()] = "NO_CHANGE"          # inside the dead zone
    target[df["next_ret"] > DEADZONE] = "UP"
    target[df["next_ret"] < -DEADZONE] = "DOWN"
    df["target"] = target

    # longer horizons: close h trading rows ahead vs today's close, dead zone scaled by sqrt(h)
    for h in HORIZONS:
        fut = df["close"].shift(-h) / df["close"] - 1
        zone = DEADZONE * np.sqrt(h)
        lab = pd.Series(np.nan, index=df.index, dtype=object)
        lab[fut.notna()] = "NO_CHANGE"
        lab[fut > zone] = "UP"
        lab[fut < -zone] = "DOWN"
        df[f"target_{h}d"] = lab                         # last h rows stay blank: future unknown
        df[f"next_ret_{h}d"] = fut

    # drop warm-up rows, but SAY how many were lost to a missing market date
    warm = df.dropna(subset=[f for f in FEATURES if f != "mkt_ret"])
    missing_mkt = warm["mkt_ret"].isna().sum()
    if missing_mkt:
        print(f"[{symbol}] WARNING: {missing_mkt} rows have no KSE-100 return "
              "for that date and will be dropped.")
    df = df.dropna(subset=FEATURES).reset_index(drop=True)

    return df[FINAL_COLUMNS]
