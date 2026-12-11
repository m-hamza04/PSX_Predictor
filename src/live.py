"""
src/live.py
Fetch FRESH data from psxdata and turn it into the same 25-column feature table
the models were trained on (same code: src/features.py).

Nothing here writes files and nothing here trains a model.
Any problem raises LiveDataError, so the caller can fall back to the saved result.
"""
import time

import pandas as pd
import psxdata

from src.features import FEATURES, MARKET_SYMBOL, build_stock_frame, market_returns

MIN_ROWS = 60          # fewer completed rows than this -> something is wrong with the fetch
RETRY_WAIT_SECONDS = 5


class LiveDataError(Exception):
    """Raised when the live path cannot produce a trustworthy latest row."""


def fetch_raw(symbol: str) -> pd.DataFrame:
    """Full price history from psxdata. PSX sometimes returns an empty page
    when hit too fast, so wait 5 s and try once more (same as make_dataset.fetch)."""
    for attempt in (1, 2):
        try:
            df = psxdata.stocks(symbol)
        except Exception as e:                       # network error, PSX down, ...
            df, error = None, e
        else:
            error = None
        if df is not None and not df.empty:
            return df
        if attempt == 1:
            time.sleep(RETRY_WAIT_SECONDS)
    raise LiveDataError(f"psxdata gave no data for {symbol} after 2 tries ({error or 'empty result'})")


def fetch_market() -> pd.DataFrame:
    """Daily KSE-100 return per date (the mkt_ret input)."""
    return market_returns(fetch_raw(MARKET_SYMBOL))


def fetch_stock(symbol: str, market: pd.DataFrame = None) -> pd.DataFrame:
    """Fresh 25-column feature table for one stock, oldest -> newest.
    The today's-row guard runs inside build_stock_frame (via prepare_raw).
    `market` can be passed in so KSE-100 is fetched only once for many stocks."""
    if market is None:
        market = fetch_market()
    raw = fetch_raw(symbol)
    frame = build_stock_frame(raw, symbol, market)
    if len(frame) < MIN_ROWS:
        raise LiveDataError(f"{symbol}: only {len(frame)} completed rows after building features")
    return frame


def live_quote(symbol: str):
    """DISPLAY ONLY (never fed to a model): delayed price snapshot from the PSX screener.
    Returns (price, change_pct) or None if it is unavailable."""
    try:
        q = psxdata.quote(symbol)
        if q is None or q.empty or pd.isna(q["price"].iloc[0]):
            return None
        return float(q["price"].iloc[0]), float(q["change_pct"].iloc[0])
    except Exception:
        return None                                   # screen shows "live price unavailable"


def latest_completed_row(frame: pd.DataFrame) -> pd.DataFrame:
    """The newest completed session, as a 1-row table. Its 9 inputs must all be real numbers."""
    row = frame.iloc[[-1]]
    if row[FEATURES].isna().any(axis=None):
        raise LiveDataError(f"latest row {row['date'].iloc[0].date()} has a missing input")
    return row
