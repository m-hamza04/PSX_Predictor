"""
check_results.py  --  checks every results/<SYMBOL>.json against the data contract
(CLAUDE.md section 5). Reads only, writes nothing.

Run from the repo root:   python scripts/check_results.py
"""
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.predict import HORIZONS, MODEL_NAMES, RESULTS_DIR, STRATEGIES, SYMBOLS

TOP_KEYS = ["symbol", "source", "generated_at_pkt", "latest_completed_session", "last_close", "live_price",
            "uncertain_band", "headline_strategy", "model_version", "trend", "strategies", "past", "trust"]
CARD_KEYS = ["target_date", "p_up", "headline_model", "headline_p_up", "uncertain", "models_agree",
             "low_confidence", "range_method", "range_pct", "range_rs", "expected_return_pct", "typical_move_pct"]
PERIOD_KEYS = ["return_pct", "high", "low", "max_drawdown_pct", "avg_return_pct"]
TRUST_CLF_KEYS = ["log_loss", "roc_auc", "accuracy", "baseline_log_loss", "baseline_accuracy"]


def is_iso_date(text) -> bool:
    try:
        date.fromisoformat(text)
        return True
    except (TypeError, ValueError):
        return False


def check_card(card, h, problems, where):
    missing = [k for k in CARD_KEYS if k not in card]
    if missing:
        problems.append(f"{where}: missing {missing}")
        return
    if not is_iso_date(card["target_date"]):
        problems.append(f"{where}: bad target_date")
    if sorted(card["p_up"]) != sorted(MODEL_NAMES) or not all(0 <= p <= 1 for p in card["p_up"].values()):
        problems.append(f"{where}: p_up must have the 4 models, each 0-1")
    if card["headline_model"] not in MODEL_NAMES or card["p_up"][card["headline_model"]] != card["headline_p_up"]:
        problems.append(f"{where}: headline model / P(UP) mismatch")
    if card["range_pct"]["low"] > card["range_pct"]["high"] or card["range_rs"]["low"] > card["range_rs"]["high"]:
        problems.append(f"{where}: range low above high")
    if h == 1 and (card["range_pct"]["low"] < -10 or card["range_pct"]["high"] > 10):
        problems.append(f"{where}: 1-day range not clipped to +-10%")
    if card["low_confidence"] != (h > 1) or card["expected_return_pct"] is not None:
        problems.append(f"{where}: low_confidence / expected_return_pct wrong")
    if card["range_method"] not in ("quantile_gb", "vol"):
        problems.append(f"{where}: unknown range_method")


def check_file(path: Path) -> list:
    r = json.loads(path.read_text(encoding="utf-8"))
    problems = [f"missing top-level key {k}" for k in TOP_KEYS if k not in r]
    if problems:
        return problems
    if r["source"] not in ("live", "saved"):
        problems.append("source must be live or saved")
    if not is_iso_date(r["latest_completed_session"]):
        problems.append("bad latest_completed_session")
    if r["trend"]["rsi_zone"] not in ("low", "neutral", "high"):
        problems.append("bad rsi_zone")
    for s in STRATEGIES:
        for h in HORIZONS:
            check_card(r["strategies"][s]["horizons"][str(h)], h, problems, f"{s} h{h}")
            t = r["trust"][s][str(h)]
            if sorted(t["classifiers"]) != sorted(MODEL_NAMES) or \
                    any(sorted(v) != sorted(TRUST_CLF_KEYS) for v in t["classifiers"].values()):
                problems.append(f"trust {s} h{h}: classifier fields wrong")
            if sorted(t["range"]) != ["quantile_gb", "vol_baseline"]:
                problems.append(f"trust {s} h{h}: range fields wrong")
    for p in ("1M", "6M", "1Y"):
        if sorted(r["past"][p]) != sorted(PERIOD_KEYS):
            problems.append(f"past {p}: fields wrong")
    for h in HORIZONS:
        if r["trust"]["winner"][str(h)]["classifier"] not in ("per_stock", "pooled", "tie"):
            problems.append(f"winner h{h} wrong")
    return problems


def main() -> None:
    bad = 0
    for sym in SYMBOLS:
        path = RESULTS_DIR / f"{sym}.json"
        problems = ["file missing"] if not path.exists() else check_file(path)
        hist = RESULTS_DIR / f"{sym}_history.csv"
        if not hist.exists():
            problems.append("history csv missing")
        print(f"{sym:<7} {'OK' if not problems else 'PROBLEMS: ' + '; '.join(problems)}")
        bad += bool(problems)
    print(f"\n{len(SYMBOLS) - bad} of {len(SYMBOLS)} result files valid")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
