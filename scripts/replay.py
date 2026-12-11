"""
replay.py  --  Stage D2: the Monday-Friday replay, 16-20 Nov 2026, for ALL 20 stocks.

The FROZEN v1 models (saved in Stage C, before these days were looked at) make the
1-day per_stock headline prediction for each origin day Fri 13 -> Thu 19 Nov
(targets Mon 16 -> Fri 20 Nov): 20 stocks x 5 days = 100 rows, run_type = "replay".
All 5 target days have already closed, so every real outcome is filled in at once.

Input row for each origin = that day's own completed row. Features are built with
src/features.py from the full history; they only use the past, so the origin row is
exactly what a live run on that evening would have seen.

Fresh data is saved in data/replay/ (never in data/features/ or data/raw/).
If data/replay/ already has the files, they are reused, so a re-run gives the same rows.

Run from the repo root:   python scripts/replay.py
"""
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import pandas as pd

from daily_batch import already_logged, read_log, write_log
from src import live
from src.features import MARKET_SYMBOL, PKT, build_stock_frame, market_returns
from src.predict import SYMBOLS, predict_from_frame
from src.prediction_log import LOG_COLUMNS, make_log_row, outcome

REPLAY_DIR = ROOT / "data" / "replay"
ORIGINS = ["2026-11-13", "2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19"]   # Fri, Mon-Thu
TARGETS = ["2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20"]   # Mon-Fri
SHORT_LABEL = {"UP": "U", "DOWN": "D", "UNCERTAIN": "?"}
DIRECTION_SE_NOTE ="about 100 predictions is a demo, not proof (standard error about 5 points)"


def raw_history(symbol: str) -> pd.DataFrame:
    """Raw psxdata history, fetched once and kept in data/replay/<SYMBOL>_raw.csv."""
    path = REPLAY_DIR / f"{symbol}_raw.csv"
    if not path.exists():
        REPLAY_DIR.mkdir(parents=True, exist_ok=True)
        live.fetch_raw(symbol).to_csv(path, index=False)
    return pd.read_csv(path)


def replay_rows(symbol: str, market: pd.DataFrame, now: datetime):
    """The 5 replay log rows for one stock, with real outcomes filled in."""
    frame = build_stock_frame(raw_history(symbol), symbol, market)
    rows = []
    for origin, target in zip(ORIGINS, TARGETS):
        upto = frame[frame["date"] <= pd.Timestamp(origin)]                # nothing after the origin day
        assert upto["date"].iloc[-1] == pd.Timestamp(origin), f"{symbol}: no completed row on {origin}"
        result = predict_from_frame(symbol, upto, now)
        row = make_log_row(result, now, run_type="replay")
        assert row["target_date"] == target, f"{symbol}: target {row['target_date']} is not {target}"
        filled = outcome(pd.Series(row), frame)                           # the real target-day row
        assert filled is not None, f"{symbol}: no real row on target {target}"
        row.update(filled)
        rows.append(row)
    return rows


def check_and_summarise(log: pd.DataFrame) -> None:
    """The Stage D2 checks, then 'direction right X of N scored, range hit Y of 100'."""
    rep = log[log["run_type"] == "replay"].copy()
    assert len(rep) == 100, f"expected 100 replay rows, found {len(rep)}"
    assert (rep.groupby("symbol").size() == 5).all() and rep["symbol"].nunique() == 20
    assert not rep.duplicated(["symbol", "target_date"]).any(), "duplicate replay rows"
    assert set(rep["target_date"]) == set(TARGETS), "a target date outside 16-20 Nov"
    not_scored = (rep["label_shown"] == "UNCERTAIN") | (rep["actual_label"] == "NO_CHANGE")
    assert rep.loc[not_scored, "direction_correct"].isna().all(), "UNCERTAIN / NO_CHANGE rows must not be scored"
    assert rep["actual_close"].notna().all() and rep["range_hit"].notna().all(), "an outcome is still pending"
    print("checks passed: 100 rows, 5 per stock, no duplicates, targets 16-20 Nov, scoring rules OK\n")

    rep["right"] = rep["direction_correct"].astype(str) == "True"
    rep["scored"] = rep["direction_correct"].notna()
    rep["hit"] = rep["range_hit"].astype(str) == "True"
    print(f"{'stock':<8}{'direction right':>18}{'range hit':>12}   labels shown")
    for sym in SYMBOLS:
        s = rep[rep["symbol"] == sym]
        print(f"{sym:<8}{int(s['right'].sum()):>9} of {int(s['scored'].sum()):<6}{int(s['hit'].sum()):>6} of 5   "
              f"{' '.join(s['label_shown'].map(SHORT_LABEL))}")
    n_scored, n_right = int(rep["scored"].sum()), int(rep["right"].sum())
    print(f"\nOVERALL: direction right {n_right} of {n_scored} scored "
          f"({100 * n_right / max(n_scored, 1):.0f}%), range hit {int(rep['hit'].sum())} of 100")
    print(f"labels shown: {rep['label_shown'].value_counts().to_dict()} | "
          f"real labels: {rep['actual_label'].value_counts().to_dict()}")
    se = 100 * (0.25 / max(n_scored, 1)) ** 0.5          # standard error of a share near 50%
    print(f"note: {DIRECTION_SE_NOTE}; with {n_scored} scored rows the direction share has a "
          f"standard error of about {se:.0f} points")


def main() -> None:
    now = datetime.now(PKT)
    market = market_returns(raw_history(MARKET_SYMBOL))
    old_log = read_log()
    new_rows = []
    for sym in SYMBOLS:
        for row in replay_rows(sym, market, now):
            if not already_logged(old_log, sym, row["target_date"]):
                new_rows.append(row)
    log = pd.concat([old_log, pd.DataFrame(new_rows, columns=LOG_COLUMNS)], ignore_index=True)
    write_log(log, old_log)
    print(f"\n{len(new_rows)} replay rows added ({len(log)} rows in the log)")
    check_and_summarise(read_log())


if __name__ == "__main__":
    main()
