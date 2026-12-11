"""
src/predict.py
THE one prediction function used by every app (Streamlit, Flask, Hugging Face):

    predict_stock(symbol) -> dict      (shape = CLAUDE.md section 5 = results/<SYMBOL>.json)

1. LIVE path first: fresh psxdata fetch -> today's-row guard -> same feature code
   -> latest COMPLETED session -> frozen v1 models (joblib.load + predict_proba / predict only).
2. If anything in the live path fails: load results/<SYMBOL>.json and mark it source = "saved".

This file NEVER trains (no .fit) and NEVER writes files.

Units in the output:
    probabilities, shares, accuracy, coverage ........ 0 to 1   (0.53 = 53%)
    every field ending in _pct, price_vs_sma20 ....... percent  (1.5 = 1.5%)
    volume_vs_normal ................................. ratio    (1.3 = 1.3 x the 20-day average)
    range "width" in the trust block ................. percentage points
    range_rs, last_close, high, low .................. Rs
"""
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src import live
from src.features import DEADZONE, FEATURES, PKT

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
COMPARISON_CSV = ROOT / "reports" / "final_comparison.csv"

SYMBOLS = ["MCB", "MEBL", "UBL", "DGKC", "FCCL", "LUCK", "EFERT", "FATIMA", "FFC", "OGDC",
           "POL", "ATRL", "PRL", "APL", "PSO", "HUBC", "ISL", "MUGHAL", "HCAR", "INDU"]
HORIZONS = [1, 5, 10]
MODEL_NAMES = ["logreg", "rf", "xgb", "svm"]
STRATEGIES = ["per_stock", "pooled"]
HEADLINE_STRATEGY = "per_stock"     # winner rule gave tie / per_stock -> per_stock stays headline
Z80 = 1.28                          # volatility range: +-1.28 sigma covers about 80%
CAP_1D = 0.10                       # 1-day range is clipped to +-10%
PERIODS = {"1M": 21, "6M": 126, "1Y": 252}   # trading sessions in each look-back period

_MODEL_CACHE = {}                   # loaded model files, so each is read from disk only once


# ---------------------------------------------------------------- loading
def load_model_file(strategy: str, symbol: str) -> dict:
    """The saved v1 model dict for this strategy (per_stock: one file per stock)."""
    key = "pooled" if strategy == "pooled" else symbol
    if key not in _MODEL_CACHE:
        path = MODELS_DIR / "pooled.joblib" if strategy == "pooled" else MODELS_DIR / "per_stock" / f"{symbol}.joblib"
        _MODEL_CACHE[key] = joblib.load(path)
    return _MODEL_CACHE[key]


def load_winner() -> dict:
    """Winner per horizon from the pre-set rule (reports/final_comparison.csv, rows that decide)."""
    table = pd.read_csv(COMPARISON_CSV)
    table = table[table["decides"]]
    winner = {}
    for h in HORIZONS:
        rows = table[table["horizon"] == h].set_index("kind")["result"]
        winner[str(h)] = {"classifier": rows["classifier"], "range": rows["range"]}
    return winner


# ---------------------------------------------------------------- small pieces
def label_from_p(p_up: float, band) -> str:
    """UNCERTAIN inside the band (inclusive), otherwise the side P(UP) leans to."""
    if band[0] <= p_up <= band[1]:
        return "UNCERTAIN"
    return "UP" if p_up > 0.5 else "DOWN"


def real_label(ret: float, h: int = 1) -> str:
    """The real outcome, with the same dead zone as training (0.3% x sqrt(h))."""
    zone = DEADZONE * np.sqrt(h)
    if ret > zone:
        return "UP"
    if ret < -zone:
        return "DOWN"
    return "NO_CHANGE"


def target_date(last_date: pd.Timestamp, h: int) -> str:
    """h-th weekday after the latest completed session (weekends skipped, PSX holidays NOT handled)."""
    d = np.busday_offset(np.datetime64(last_date.date()), h, roll="forward")
    return str(pd.Timestamp(d).date())


def prob_up(model, X: pd.DataFrame) -> float:
    """P(UP) for one row. UP was encoded as 1 in training."""
    return float(model.predict_proba(X)[0, list(model.classes_).index(1)])


def price_range(range_info: dict, X: pd.DataFrame, h: int):
    """80% range of the future RETURN (as a fraction), with the method chosen on validation."""
    if range_info["method"] == "quantile_gb":
        a = float(range_info["q10"].predict(X)[0])
        b = float(range_info["q90"].predict(X)[0])
        low, high = min(a, b), max(a, b)                      # sort the pair if they cross
    else:
        half = Z80 * float(X["vol_10d"].iloc[0]) * np.sqrt(h)
        low, high = -half, half
    if h == 1:
        low, high = max(low, -CAP_1D), min(high, CAP_1D)      # 1-day range clipped to +-10%
    return low, high


# ---------------------------------------------------------------- the blocks of the result
def horizon_block(hinfo: dict, symbol: str, X: pd.DataFrame, last_close: float,
                  last_date: pd.Timestamp, h: int, band) -> dict:
    """Everything shown on one 1/5/10-day card, for one strategy."""
    probs = {name: prob_up(hinfo["classifiers"][name], X) for name in MODEL_NAMES}
    head = hinfo["headline_model"][symbol]
    head_p = probs[head]
    agree = sum((p > 0.5) == (head_p > 0.5) for p in probs.values())   # models leaning the same way
    low, high = price_range(hinfo["range"], X, h)
    vol = float(X["vol_10d"].iloc[0])
    return {"target_date": target_date(last_date, h),
            "p_up": {name: round(p, 4) for name, p in probs.items()},
            "headline_model": head,
            "headline_p_up": round(head_p, 4),
            "uncertain": bool(band[0] <= head_p <= band[1]),
            "models_agree": f"{agree} of {len(MODEL_NAMES)}",
            "low_confidence": h > 1,
            "range_method": hinfo["range"]["method"],
            "range_pct": {"low": round(low * 100, 3), "high": round(high * 100, 3)},
            "range_rs": {"low": round(last_close * (1 + low), 2), "high": round(last_close * (1 + high), 2)},
            "expected_return_pct": None,                                  # skipped (FINAL)
            "typical_move_pct": round(vol * np.sqrt(h) * 100, 3)}


def trend_block(row: pd.DataFrame) -> dict:
    """Trend snapshot from the latest completed row."""
    rsi = float(row["rsi_14"].iloc[0])
    zone = "low" if rsi < 30 else ("high" if rsi > 70 else "neutral")
    return {"price_vs_sma20": round((float(row["sma20_ratio"].iloc[0]) - 1) * 100, 3),
            "rsi_14": round(rsi, 2), "rsi_zone": zone,
            "volume_vs_normal": round(float(row["vol_ratio"].iloc[0]), 3)}


def period_summary(frame: pd.DataFrame, n: int) -> dict:
    """Facts about the last n sessions (history, not a prediction)."""
    window = frame.tail(n)
    start_close = frame["close"].iloc[-(n + 1)] if len(frame) > n else window["close"].iloc[0]
    drawdown = window["close"] / window["close"].cummax() - 1       # fall from the highest close so far
    return {"return_pct": round(float(window["close"].iloc[-1] / start_close - 1) * 100, 3),
            "high": round(float(window["high"].max()), 2),
            "low": round(float(window["low"].min()), 2),
            "max_drawdown_pct": round(float(drawdown.min()) * 100, 3),
            "avg_return_pct": round(float(window["ret_1d"].mean()) * 100, 4)}


def past_block(frame: pd.DataFrame) -> dict:
    past = {name: period_summary(frame, n) for name, n in PERIODS.items()}
    past["big_moves"] = {"share_days_ge_3pct": round(float((frame["ret_1d"].abs() >= 0.03).mean()), 4),
                         "share_5d_windows_ge_5pct": round(float((frame["ret_5d"].abs() >= 0.05).mean()), 4)}
    return past


def trust_block(symbol: str) -> dict:
    """This stock's TEST-block numbers (Fit 1), read from the model files, plus the winner."""
    trust = {}
    for strategy in STRATEGIES:
        m = load_model_file(strategy, symbol)
        trust[strategy] = {str(h): m["trust"][h][symbol] for h in HORIZONS}
    trust["winner"] = load_winner()
    return trust


# ---------------------------------------------------------------- main functions
def predict_from_frame(symbol: str, frame: pd.DataFrame, now: datetime = None) -> dict:
    """Build the full result from an already-built feature table (live or replay)."""
    now = now or datetime.now(PKT)
    row = live.latest_completed_row(frame)
    X = row[FEATURES]
    last_close = float(row["close"].iloc[0])
    last_date = row["date"].iloc[0]
    band = load_model_file(HEADLINE_STRATEGY, symbol)["uncertain_band"]

    strategies = {}
    for strategy in STRATEGIES:
        m = load_model_file(strategy, symbol)
        strategies[strategy] = {"horizons": {str(h): horizon_block(m["horizons"][h], symbol, X, last_close,
                                                                   last_date, h, band)
                                             for h in HORIZONS}}
    return {"symbol": symbol, "source": "live",
            "generated_at_pkt": now.strftime("%Y-%m-%dT%H:%M"),
            "latest_completed_session": str(last_date.date()),
            "last_close": round(last_close, 2), "live_price": None,
            "uncertain_band": list(band), "headline_strategy": HEADLINE_STRATEGY,
            "model_version": load_model_file(HEADLINE_STRATEGY, symbol)["version"],
            "trend": trend_block(row), "strategies": strategies,
            "past": past_block(frame), "trust": trust_block(symbol)}


def load_saved(symbol: str, reason: str) -> dict:
    """Fallback: the last result written by daily_batch.py, clearly marked as saved."""
    path = RESULTS_DIR / f"{symbol}.json"
    if not path.exists():
        raise RuntimeError(f"Live data failed for {symbol} ({reason}) and there is no saved result {path.name}.")
    result = json.loads(path.read_text(encoding="utf-8"))
    result["source"] = "saved"           # the screen shows "using saved result from <date>"
    return result


def predict_stock(symbol: str, now: datetime = None, market: pd.DataFrame = None) -> dict:
    """Live prediction for one of the 20 stocks; saved result if the live path fails.
    `market` (KSE-100 returns) may be passed in so it is fetched only once for many stocks."""
    if symbol not in SYMBOLS:
        raise ValueError(f"Unknown symbol '{symbol}'. Choose one of: {', '.join(SYMBOLS)}")
    try:
        frame = live.fetch_stock(symbol, market)
        return predict_from_frame(symbol, frame, now)
    except Exception as e:               # PSX down, empty data, too few rows, NaN inputs, ...
        print(f"[predict] live path failed for {symbol}: {e!r} -> using saved result", file=sys.stderr)
        return load_saved(symbol, str(e))
