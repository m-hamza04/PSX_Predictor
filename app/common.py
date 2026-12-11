"""
app/common.py  --  shared pieces for the PSX Compass screens.

Screen code only: NO model logic here (that is all in src/), and NOTHING here writes
project files. It only reads the predict_stock() dict and the CSVs in reports/, logs/, results/.
"""
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # repo root, so paths work on any computer
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from src import live, predict
from src.features import PKT

SYMBOLS = predict.SYMBOLS
HORIZONS = predict.HORIZONS
MODEL_NAMES = predict.MODEL_NAMES
MODEL_LABEL = {"logreg": "LogReg", "rf": "RF", "xgb": "XGB", "svm": "SVM"}
MODEL_LONG = {"logreg": "Logistic Regression", "rf": "Random Forest", "xgb": "XGBoost", "svm": "SVM (RBF)"}
COMPANY = {"MCB": "MCB Bank", "MEBL": "Meezan Bank", "UBL": "United Bank", "DGKC": "D.G. Khan Cement",
           "FCCL": "Fauji Cement", "LUCK": "Lucky Cement", "EFERT": "Engro Fertilizers",
           "FATIMA": "Fatima Fertilizer", "FFC": "Fauji Fertilizer", "OGDC": "Oil & Gas Development Co.",
           "POL": "Pakistan Oilfields", "ATRL": "Attock Refinery", "PRL": "Pakistan Refinery",
           "APL": "Attock Petroleum", "PSO": "Pakistan State Oil", "HUBC": "Hub Power",
           "ISL": "International Steels", "MUGHAL": "Mughal Iron & Steel", "HCAR": "Honda Atlas Cars",
           "INDU": "Indus Motor"}
GREEN, ORANGE, RED, MUTED = "#2ee6a0", "#f0a53c", "#ff5a4e", "#8aa39c"
# Sector groups for the Home buttons (display only; same 20 stocks as SYMBOLS)
SECTORS = [("Banks", ["MCB", "MEBL", "UBL"]), ("Cement", ["DGKC", "FCCL", "LUCK"]),
           ("Fertilizer", ["EFERT", "FATIMA", "FFC"]), ("Oil & Gas Exploration", ["OGDC", "POL"]),
           ("Refinery", ["ATRL", "PRL"]), ("Oil & Gas Marketing", ["APL", "PSO"]),
           ("Power", ["HUBC"]), ("Steel", ["ISL", "MUGHAL"]), ("Automobile", ["HCAR", "INDU"])]
NOT_ADVICE = "Analysis tool, not advice. Probabilities are not a guarantee."

CSS = """
<style>
.pc-card {background:#0e1c19; border:1px solid #1f332e; border-radius:10px; padding:10px 12px; margin-bottom:8px;}
.pc-h {font-size:12px; color:#8aa39c; letter-spacing:.04em;}
.pc-big {font-size:24px; font-weight:600; line-height:1.2;}
.pc-mu {color:#8aa39c; font-size:13px;}
.pc-tag {font-size:11px; padding:1px 7px; border-radius:6px; background:#3a2c10; color:#f0a53c;}
.pc-tag2 {font-size:11px; padding:1px 7px; border-radius:6px; background:#16282a; color:#8aa39c;}
.pc-bar {height:8px; border-radius:4px; background:#ff5a4e; overflow:hidden; margin:6px 0;}
.pc-bar i {display:block; height:100%; background:#2ee6a0;}
.pc-table {width:100%; border-collapse:collapse; font-size:13px;}
.pc-table th, .pc-table td {padding:5px 6px; text-align:left; border-bottom:1px solid #1f332e;}
.pc-table th {color:#8aa39c; font-weight:500;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------- cached data (read only)
@st.cache_resource(show_spinner="Loading the saved models...")
def load_models() -> bool:
    """Load all 21 model files once per server (joblib.load only, never .fit)."""
    for sym in SYMBOLS:
        predict.load_model_file("per_stock", sym)
    predict.load_model_file("pooled", SYMBOLS[0])
    return True


@st.cache_data(ttl=900, show_spinner=False)
def market_returns():
    """KSE-100 returns, fetched once and shared by every stock for 15 minutes."""
    return live.fetch_market()


@st.cache_data(ttl=900, show_spinner="Fetching fresh PSX data and predicting...")
def get_prediction(symbol: str) -> dict:
    """predict_stock() for one stock, kept for 15 minutes. Falls back to the saved result itself."""
    load_models()
    try:
        market = market_returns()
    except Exception:
        market = None                  # predict_stock will try again, then use the saved result
    return predict.predict_stock(symbol, market=market)


@st.cache_data(ttl=900, show_spinner=False)
def get_quotes():
    """Delayed price snapshot for all 20 stocks (DISPLAY ONLY) and the PKT time it was taken.
    If the first one fails, PSX is probably down: stop early instead of waiting 20 times."""
    quotes = {}
    for sym in SYMBOLS:
        quotes[sym] = live.live_quote(sym)
        if quotes[sym] is None and sym == SYMBOLS[0]:
            quotes = {s: None for s in SYMBOLS}
            break
    return quotes, datetime.now(PKT).strftime("%H:%M")


@st.cache_data(ttl=300)
def read_log() -> pd.DataFrame:
    path = ROOT / "logs" / "predictions.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, dtype=str, keep_default_na=False)


@st.cache_data(ttl=300)
def read_price_history(symbol: str) -> pd.DataFrame:
    path = ROOT / "results" / f"{symbol}_history.csv"
    if not path.exists():
        return pd.DataFrame()
    return pd.read_csv(path, parse_dates=["date"])


@st.cache_data(ttl=300)
def read_saved_result(symbol: str):
    path = ROOT / "results" / f"{symbol}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


@st.cache_data
def read_report(name: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "reports" / name)


# ---------------------------------------------------------------- session state
def selected_symbol() -> str:
    return st.session_state.get("symbol", SYMBOLS[0])


def predicted_result():
    """The Predict result, but only if it is for the stock selected right now."""
    sym = st.session_state.get("predicted")
    if sym is None or sym != selected_symbol():
        return None
    return get_prediction(sym)


def need_predict_message() -> None:
    st.info(f"Press **Predict** in the sidebar to run both strategies for {selected_symbol()}.")


# ---------------------------------------------------------------- formatting
def nice_date(iso: str) -> str:
    """'2026-11-23' -> 'Mon 23 Nov 2026'"""
    return pd.Timestamp(iso).strftime("%a %d %b %Y")


def source_line(result: dict) -> None:
    """Where the numbers come from, which session, and the fixed warnings."""
    if result["source"] == "live":
        src = f"live data, fetched {result['generated_at_pkt'].replace('T', ' ')} PKT"
    else:
        src = f"<span style='color:{ORANGE}'>using saved result from {result['generated_at_pkt'].replace('T', ' ')} PKT</span>"
    st.markdown(f"<div class='pc-mu'>{src} &middot; last completed session "
                f"<b>{nice_date(result['latest_completed_session'])}</b> &middot; close Rs {result['last_close']:,.2f}"
                f" &middot; target dates assume no PSX holiday &middot; {NOT_ADVICE}</div>",
                unsafe_allow_html=True)


def verdict(p_up: float, band) -> tuple:
    """Plain-words verdict and its colour. The band (0.48 to 0.52) comes from the saved result, not from here."""
    if p_up < band[0]:
        return "Leans DOWN", RED
    if p_up > band[1]:
        return "Leans UP", GREEN
    return "UNCERTAIN (too close to call)", ORANGE      # inside the band (edges included)


def numbered_bar(p_up: float) -> str:
    """UP % on the left, the bar in the middle, DOWN % on the right. Both numbers are always visible."""
    return (f"<div style='display:flex;align-items:center;gap:8px'>"
            f"<b style='color:{GREEN};white-space:nowrap'>UP {p_up * 100:.1f}%</b>"
            f"<div class='pc-bar' style='flex:1'><i style='width:{p_up * 100:.1f}%'></i></div>"
            f"<b style='color:{RED};white-space:nowrap'>DOWN {(1 - p_up) * 100:.1f}%</b></div>")


def models_leaning_up(card: dict) -> int:
    """How many of the 4 classifiers have P(UP) above 0.5 (just a count of the numbers we already have)."""
    return sum(1 for m in MODEL_NAMES if card["p_up"][m] > 0.5)


# ---------------------------------------------------------------- cards and panels
def prediction_card(card: dict, h: int, model: str, band) -> None:
    """One 1/5/10-day card for the chosen model: verdict, both percentages, likely range."""
    p = card["p_up"][model]
    word, colour = verdict(p, band)
    # small tag for 5 and 10 days; the title attribute is the hover tooltip
    tag = ("<span class='pc-tag2' title='Longer horizon, weaker signal.'>low confidence</span>"
           if card["low_confidence"] else "")
    # if the chosen model is not the headline model, say which one is (the numbers shown stay the chosen model's)
    headline = ("" if model == card["headline_model"]
                else f"<div class='pc-mu'>Headline model for this stock: {MODEL_LABEL[card['headline_model']]}</div>")
    longer = "<div class='pc-mu'>Longer horizon, weaker signal.</div>" if card["low_confidence"] else ""
    st.markdown(
        f"<div class='pc-card'><div class='pc-h'>{h} DAY &middot; FOR {nice_date(card['target_date']).upper()} {tag}</div>"
        f"<div class='pc-big' style='color:{colour}'>{word}</div>{numbered_bar(p)}"
        f"<div class='pc-mu'>Model: {MODEL_LABEL[model]}</div>{headline}"
        f"<div class='pc-mu'>Models leaning UP: {models_leaning_up(card)} of 4</div>"
        f"<div style='margin-top:8px;font-size:16px'>Likely range: <b>Rs {card['range_rs']['low']:,.2f} to "
        f"{card['range_rs']['high']:,.2f}</b> ({card['range_pct']['low']:+.2f}% / {card['range_pct']['high']:+.2f}%)</div>"
        f"<div class='pc-mu'>Typical move {card['typical_move_pct']:.2f}%</div>{longer}</div>",
        unsafe_allow_html=True)


def strategy_cards(result: dict, strategy: str, model_key: str) -> None:
    """Model chooser + three cards (1, 5, 10 days) for one strategy."""
    first = result["strategies"][strategy]["horizons"]["1"]
    model = st.segmented_control("Model", MODEL_NAMES, default=first["headline_model"], required=True,
                                 format_func=lambda m: MODEL_LABEL[m], key=model_key)
    cols = st.columns(3)
    for col, h in zip(cols, HORIZONS):
        with col:
            prediction_card(result["strategies"][strategy]["horizons"][str(h)], h, model, result["uncertain_band"])
    st.caption("The range should contain the real price about 8 times out of 10.")


def trust_panel(result: dict, strategy: str) -> None:
    """This stock's TEST-block numbers for every model (history, not a promise)."""
    trust = result["trust"][strategy]
    header = "".join(f"<th>{h} day</th>" for h in HORIZONS)
    rows = ""
    for m in MODEL_NAMES:
        cells = ""
        for h in HORIZONS:
            t = trust[str(h)]["classifiers"][m]
            worse = t["log_loss"] >= t["baseline_log_loss"]          # not better than always-majority
            style = f" style='color:{ORANGE}'" if worse else ""
            cells += f"<td{style}>{t['log_loss']:.4f} &middot; {t['roc_auc']:.3f} &middot; {t['accuracy'] * 100:.1f}%</td>"
        rows += f"<tr><td>{MODEL_LONG[m]}</td>{cells}</tr>"
    base = "".join(f"<td>{trust[str(h)]['classifiers']['logreg']['baseline_log_loss']:.4f} &middot; 0.500 &middot; "
                   f"{trust[str(h)]['classifiers']['logreg']['baseline_accuracy'] * 100:.1f}%</td>" for h in HORIZONS)
    rows += f"<tr class='pc-mu'><td>Majority baseline</td>{base}</tr>"
    rng = ""
    for key, label in (("quantile_gb", "Quantile Gradient Boosting"), ("vol_baseline", "Volatility baseline")):
        cells = "".join(f"<td>coverage {trust[str(h)]['range'][key]['coverage'] * 100:.1f}% &middot; "
                        f"width {trust[str(h)]['range'][key]['width']:.2f} pp</td>" for h in HORIZONS)
        rng += f"<tr><td>{label}</td>{cells}</tr>"
    name = "Per Stock" if strategy == "per_stock" else "Pooled"
    with st.expander(f"Trust panel: {result['symbol']} ({name}) - past test results", expanded=False):   # collapsed by default
        st.write("These are past test results, not a promise. Lower log loss is better; "
                 "0.693 is the score of a coin flip.")
        st.caption("Orange = not better than the simple baseline.")
        _trust_tables(header, rows, rng)


def _trust_tables(header: str, rows: str, rng: str) -> None:
    """The two tables of the trust panel (numbers unchanged, only the wrapper is new)."""
    st.markdown(
        f"<div class='pc-card'>"
        f"<div class='pc-h' style='margin:8px 0 2px'>UP / DOWN CLASSIFIERS: log loss &middot; ROC-AUC &middot; accuracy</div>"
        f"<table class='pc-table'><tr><th>Model</th>{header}</tr>{rows}</table>"
        f"<div class='pc-h' style='margin:10px 0 2px'>PRICE RANGE: coverage (target 80%) and average width</div>"
        f"<table class='pc-table'><tr><th>Range method</th>{header}</tr>{rng}</table>"
        f"<div class='pc-mu' style='margin-top:6px'>Test period 2024-05-24 to 2026-11-13, models trained only on "
        f"data up to 2024-05-22. Lower log loss is better; 0.693 = coin flip.</div></div>",
        unsafe_allow_html=True)


def model_row(card: dict, m: str, band) -> str:
    """One model row: name, 'headline' tag, verdict word, and the bar with UP % and DOWN % printed on it."""
    p = card["p_up"][m]
    word, colour = verdict(p, band)
    head = " <span class='pc-tag2'>headline</span>" if m == card["headline_model"] else ""
    return (f"<div class='pc-card'><b>{MODEL_LONG[m]}</b>{head}"
            f"<span style='float:right;color:{colour};font-weight:600'>{word}</span>"
            f"{numbered_bar(p)}</div>")


def model_bars(card: dict, band) -> None:
    """Classifier view: one row per algorithm (2 x 2 grid)."""
    cols = st.columns(2)
    for i, m in enumerate(MODEL_NAMES):
        with cols[i % 2]:
            st.markdown(model_row(card, m, band), unsafe_allow_html=True)


def range_box(card: dict, h: int, last_close: float) -> None:
    """Regressor view: the 80% price range, with the last close marked on it."""
    low, high = card["range_rs"]["low"], card["range_rs"]["high"]
    where = 100 * (last_close - low) / (high - low) if high > low else 50     # last close position, in %
    method = "Quantile Gradient Boosting" if card["range_method"] == "quantile_gb" else "volatility baseline"
    st.markdown(
        f"<div class='pc-card'><div class='pc-h'>80% PRICE RANGE &middot; {h} DAY &middot; FOR "
        f"{nice_date(card['target_date']).upper()}</div>"
        f"<div class='pc-big'>Rs {low:,.2f} to Rs {high:,.2f}</div>"
        f"<div class='pc-mu'>{card['range_pct']['low']:+.2f}% / {card['range_pct']['high']:+.2f}% from the last close. "
        f"Never one single price. In past tests about 8 of 10 real closes landed inside a range like this.</div>"
        f"<div style='position:relative;height:26px;margin:12px 0 4px'>"
        f"<div style='position:absolute;top:9px;left:0;right:0;height:8px;border-radius:4px;background:#12342b'></div>"
        f"<div style='position:absolute;top:2px;left:{where:.1f}%;width:2px;height:22px;background:{ORANGE}'></div></div>"
        f"<div class='pc-mu' style='display:flex;justify-content:space-between'><span>low</span>"
        f"<span style='color:{ORANGE}'>last close Rs {last_close:,.2f}</span><span>high</span></div>"
        f"<div class='pc-mu' style='margin-top:6px'>Method: {method} (chosen on validation). "
        f"Typical move {card['typical_move_pct']:.2f}% (from recent volatility).</div></div>",
        unsafe_allow_html=True)


def strategy_page(strategy: str) -> None:
    """The Per Stock and Pooled pages (same layout, different strategy)."""
    name = "Per Stock" if strategy == "per_stock" else "Pooled"
    st.title(f"{name} Strategy")
    st.caption("per_stock = one model set per stock (headline strategy) · pooled = one model set for all 20 stocks"
               if strategy == "per_stock" else
               "pooled = one model set trained on all 20 stocks together (comparison strategy)")
    result = predicted_result()
    if result is None:
        need_predict_message()
        return
    source_line(result)
    c1, c2 = st.columns(2)
    with c1:
        view = st.segmented_control("View", ["Classifier", "Regressor"], default="Classifier", required=True,
                                    key=f"{strategy}_view")
    with c2:
        h = st.segmented_control("Horizon", HORIZONS, default=1, required=True,
                                 format_func=lambda x: f"{x} day", key=f"{strategy}_h")
    card = result["strategies"][strategy]["horizons"][str(h)]
    st.markdown(f"**{result['symbol']}** · {COMPANY[result['symbol']]} · "
                f"{'UP / DOWN' if view == 'Classifier' else 'price range'}, {h} day, for {nice_date(card['target_date'])}")
    if view == "Classifier":
        model_bars(card, result["uncertain_band"])
        low_conf = " Low confidence at this horizon." if card["low_confidence"] else ""
        band = result["uncertain_band"]
        st.caption(f"Models leaning UP: {models_leaning_up(card)} of 4. UNCERTAIN means P(UP) is "
                   f"between {band[0] * 100:.0f}% and {band[1] * 100:.0f}%.{low_conf} {NOT_ADVICE}")
    else:
        range_box(card, h, result["last_close"])
    trust_panel(result, strategy)


def period_picker(key: str) -> str:
    return st.segmented_control("Period", ["1M", "6M", "1Y"], default="6M", required=True, key=key)


def price_chart(symbol: str, period: str) -> None:
    """Close, high, low and the 20-day average for 1M / 6M / 1Y (history, display only)."""
    hist = read_price_history(symbol)
    if hist.empty:
        st.warning("No price history file for this stock yet.")
        return
    hist = hist.copy()
    hist["20-day average"] = hist["close"].rolling(20).mean()          # display only
    sessions = predict.PERIODS[period]
    show = hist.tail(sessions).set_index("date")[["close", "high", "low", "20-day average"]]
    st.line_chart(show, color=[GREEN, "#3d6b5e", "#5a3a36", ORANGE], height=300)
    st.caption(f"Close (green), daily high and low (dark lines), 20-day average (orange). "
               f"Last {sessions} sessions up to {hist['date'].max():%a %d %b %Y}. History, not a prediction.")
