"""
src/prediction_log.py
Rows of logs/predictions.csv (CLAUDE.md section 6): 1-day, per_stock headline model only.

Pure functions only: they build or fill a row, they never read or write the file.
(scripts/daily_batch.py and scripts/replay.py do the file part on the laptop.)
"""
from datetime import datetime

import pandas as pd

from src.predict import HEADLINE_STRATEGY, label_from_p, real_label

LOG_COLUMNS = ["made_on_date", "made_on_time_pkt", "symbol", "strategy", "horizon", "model", "p_up",
               "label_shown", "range_low", "range_high", "target_date", "run_type",
               "actual_close", "actual_return", "actual_label", "direction_correct", "range_hit"]
PREDICTION_COLUMNS = LOG_COLUMNS[:12]        # written once, NEVER edited afterwards
OUTCOME_COLUMNS = LOG_COLUMNS[12:]           # filled in once the target day has closed


def make_log_row(result: dict, now: datetime, run_type: str) -> dict:
    """The 1-day per_stock headline prediction from a predict_stock() result, as one log row."""
    card = result["strategies"][HEADLINE_STRATEGY]["horizons"]["1"]
    row = {"made_on_date": now.strftime("%Y-%m-%d"), "made_on_time_pkt": now.strftime("%H:%M"),
           "symbol": result["symbol"], "strategy": HEADLINE_STRATEGY, "horizon": 1,
           "model": card["headline_model"], "p_up": card["headline_p_up"],
           "label_shown": label_from_p(card["headline_p_up"], result["uncertain_band"]),
           "range_low": card["range_rs"]["low"], "range_high": card["range_rs"]["high"],
           "target_date": card["target_date"], "run_type": run_type}
    row.update({col: None for col in OUTCOME_COLUMNS})
    return row


def outcome(row: pd.Series, frame: pd.DataFrame):
    """The real outcome for one log row, or None if the target day is not in the data yet
    (still pending, or no PSX session on that date, e.g. a holiday)."""
    match = frame[frame["date"] == pd.Timestamp(row["target_date"])]
    if match.empty:
        return None
    target = match.iloc[0]
    actual_close = float(target["close"])
    actual_return = float(target["ret_1d"])          # target close / previous session close - 1
    actual_label = real_label(actual_return, h=1)
    if row["label_shown"] == "UNCERTAIN" or actual_label == "NO_CHANGE":
        correct = None                                # not scored for direction (FINAL)
    else:
        correct = bool(row["label_shown"] == actual_label)
    hit = bool(float(row["range_low"]) <= actual_close <= float(row["range_high"]))
    return {"actual_close": round(actual_close, 2), "actual_return": round(actual_return, 6),
            "actual_label": actual_label, "direction_correct": correct, "range_hit": hit}
