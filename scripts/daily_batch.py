"""
daily_batch.py  --  run BY HAND on the laptop after the PSX close (then git push).

For each of the 20 stocks:
  1. fresh psxdata fetch -> features -> prediction (src/predict.py, frozen v1 models)
  2. write results/<SYMBOL>.json and results/<SYMBOL>_history.csv (last 1 year of prices)
  3. append the 1-day per_stock headline prediction to logs/predictions.csv (run_type = live)
Then fill in the real outcome for earlier log rows whose target day has now closed.

The log is append-only: a row's prediction side is never edited, only the actual_* columns.

Run from the repo root:   python scripts/daily_batch.py
"""
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd

from src import live
from src.features import PKT, market_has_closed_today
from src.predict import RESULTS_DIR, SYMBOLS, predict_from_frame
from src.prediction_log import LOG_COLUMNS, OUTCOME_COLUMNS, PREDICTION_COLUMNS, make_log_row, outcome

LOG_PATH = ROOT / "logs" / "predictions.csv"
HISTORY_DAYS = 365                  # price chart data: last 1 year


# ---------------------------------------------------------------- the log file
def read_log() -> pd.DataFrame:
    """The prediction log as text columns (empty table if it does not exist yet)."""
    if not LOG_PATH.exists():
        return pd.DataFrame(columns=LOG_COLUMNS)
    log = pd.read_csv(LOG_PATH, dtype=object, keep_default_na=False)   # everything as plain text
    return log.replace("", None)                                       # blank cell -> None


def write_log(new_log: pd.DataFrame, old_log: pd.DataFrame) -> None:
    """Write the log, after checking no existing row's prediction side was changed."""
    old_part = new_log.iloc[:len(old_log)][PREDICTION_COLUMNS].astype(str).reset_index(drop=True)
    assert old_part.equals(old_log[PREDICTION_COLUMNS].astype(str).reset_index(drop=True)), \
        "an existing prediction was edited -- the log is append-only!"
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    new_log[LOG_COLUMNS].to_csv(LOG_PATH, index=False)


def already_logged(log: pd.DataFrame, symbol: str, target: str) -> bool:
    """One 1-day per_stock prediction per stock and target date (re-running the batch adds nothing)."""
    return bool(((log["symbol"] == symbol) & (log["target_date"] == target)).any())


def target_has_closed(target: str, now: datetime) -> bool:
    """True if the target day is already over -> the prediction would not be a real 'live' one."""
    day = pd.Timestamp(target).date()
    return day < now.date() or (day == now.date() and market_has_closed_today(now))


def fill_outcomes(log: pd.DataFrame, frames: dict) -> int:
    """Fill actual_* columns for pending rows whose target day is now in the data. Returns how many."""
    filled = 0
    for i, row in log.iterrows():
        if pd.notna(row["actual_close"]) or row["symbol"] not in frames:   # already filled, or no data
            continue
        result = outcome(row, frames[row["symbol"]])
        if result is None:
            continue                                   # still pending (or no session that day)
        for col in OUTCOME_COLUMNS:
            log.at[i, col] = result[col]
        filled += 1
    return filled


# ---------------------------------------------------------------- results/ files
def write_result(result: dict, frame: pd.DataFrame) -> None:
    """results/<SYMBOL>.json and results/<SYMBOL>_history.csv (date, open, high, low, close)."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    sym = result["symbol"]
    (RESULTS_DIR / f"{sym}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    last = frame["date"].max()
    hist = frame[frame["date"] > last - pd.Timedelta(days=HISTORY_DAYS)]
    out = hist[["date", "open", "high", "low", "close"]].copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")
    out.to_csv(RESULTS_DIR / f"{sym}_history.csv", index=False)


# ---------------------------------------------------------------- main
def main() -> None:
    now = datetime.now(PKT)
    print(f"daily batch at {now:%Y-%m-%d %H:%M} PKT")
    market = live.fetch_market()                       # KSE-100 once, shared by all 20 stocks
    old_log = read_log()
    new_rows, frames, failed, skipped = [], {}, [], []

    for sym in SYMBOLS:
        try:
            frame = live.fetch_stock(sym, market)
            result = predict_from_frame(sym, frame, now)
        except Exception as e:                         # keep the old files for this stock
            print(f"[{sym}] FAILED: {e!r}  (old results/{sym}.json kept)")
            failed.append(sym)
            continue
        write_result(result, frame)
        frames[sym] = frame
        card = result["strategies"]["per_stock"]["horizons"]["1"]
        target = card["target_date"]
        if already_logged(old_log, sym, target):
            skipped.append(f"{sym} (already logged)")
        elif target_has_closed(target, now):
            skipped.append(f"{sym} (target {target} already closed)")
        else:
            new_rows.append(make_log_row(result, now, run_type="live"))
        print(f"[{sym}] session {result['latest_completed_session']}  close {result['last_close']:>9.2f}  "
              f"1-day target {target}: {card['headline_model']} P(UP) {card['headline_p_up']:.3f}")

    log = pd.concat([old_log, pd.DataFrame(new_rows, columns=LOG_COLUMNS)], ignore_index=True)
    n_filled = fill_outcomes(log, frames)
    write_log(log, old_log)
    print(f"\nresults written for {len(frames)} of {len(SYMBOLS)} stocks"
          f"{'  FAILED: ' + ', '.join(failed) if failed else ''}")
    print(f"log: {len(new_rows)} new live rows, {n_filled} outcomes filled, {len(log)} rows in total")
    if skipped:
        print(f"not logged: {', '.join(skipped)}")


if __name__ == "__main__":
    main()
