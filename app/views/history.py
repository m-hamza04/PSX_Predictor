"""History: past 1-day predictions (per_stock headline model) with the REAL outcome beside each.
Reads logs/predictions.csv. Wording and layout only: no numbers are changed."""
from datetime import datetime

import streamlit as st

from app.common import (COMPANY, GREEN, MUTED, ORANGE, RED, SYMBOLS, nice_date, numbered_bar, read_log,
                        selected_symbol)
from src.features import PKT

# plain words for each label
WORDS = {"UP": "Leans UP", "DOWN": "Leans DOWN", "UNCERTAIN": "UNCERTAIN (too close to call)",
         "NO_CHANGE": "NO CHANGE (tiny move)"}
COLOUR = {"UP": GREEN, "DOWN": RED, "UNCERTAIN": ORANGE, "NO_CHANGE": MUTED}


def we_said(row) -> str:
    """Left box: what the model predicted (same verdict words and bar as the other pages)."""
    p = float(row["p_up"])
    return (f"<div class='pc-h'>We said</div>"
            f"<div style='margin:4px 0'><b style='color:{COLOUR[row['label_shown']]}'>{WORDS[row['label_shown']]}</b></div>"
            f"{numbered_bar(p)}"
            f"<div style='margin-top:6px'>Likely range: Rs {float(row['range_low']):,.2f} to {float(row['range_high']):,.2f}</div>"
            f"<div class='pc-mu'>Made {nice_date(row['made_on_date'])}, {row['made_on_time_pkt']} PKT "
            f"&middot; Model: {row['model'].upper()}</div>")


def what_happened(row) -> str:
    """Right side: the real result (or 'pending')."""
    if row["actual_close"] == "":
        return "<div class='pc-h'>What happened</div><div class='pc-mu'>Pending. Fills in after the day closes.</div>"
    ret = float(row["actual_return"]) * 100
    if row["direction_correct"] == "True":
        direction = f"<span style='color:{GREEN}'>&#10003; Direction right</span>"
    elif row["direction_correct"] == "False":
        direction = f"<span style='color:{RED}'>&#10007; Direction wrong</span>"
    else:
        direction = "<span class='pc-mu'>&ndash; Direction not scored</span>"
    inside = (f"<span style='color:{GREEN}'>&#10003; Price inside the range</span>" if row["range_hit"] == "True"
              else f"<span style='color:{RED}'>&#10007; Price outside the range</span>")
    return (f"<div class='pc-h'>What happened</div>"
            f"<div>Closed at Rs {float(row['actual_close']):,.2f} "
            f"(<span style='color:{GREEN if ret >= 0 else RED}'>{ret:+.2f}%</span>)</div>"
            f"<div>{direction}</div><div>{inside}</div>")


st.title("History")
st.caption("Past 1-day predictions and what really happened. Only the per-stock strategy is logged.")
symbol = st.selectbox("Stock", SYMBOLS, index=SYMBOLS.index(selected_symbol()), key="history_symbol",
                      format_func=lambda s: f"{s} · {COMPANY[s]}")
log = read_log()
rows = log[log["symbol"] == symbol] if not log.empty else log
if rows.empty:
    st.info("No prediction history for this stock.")
    st.stop()
rows = rows.sort_values(["target_date", "made_on_date"], ascending=False)    # newest day on top

# ---- short score summary (scored N of M)
done = rows[rows["actual_close"] != ""]
scored = done[done["direction_correct"] != ""]
right = int((scored["direction_correct"] == "True").sum())
hits = int((done["range_hit"] == "True").sum())
m1, m2 = st.columns(2)
with m1.container(border=True):
    st.metric("Direction right", f"{right} of {len(scored)}", help=f"Scored {len(scored)} of {len(rows)} predictions")
with m2.container(border=True):
    st.metric("Real price inside the range", f"{hits} of {len(done)}")
st.caption("UNCERTAIN and NO CHANGE days are not scored for direction. "
           "A small number of predictions is a demo, not proof. "
           "replay = predicted after the day was over (frozen model); live = predicted before the day closed.")

# ---- Today box: a prediction made earlier for today's session
today = datetime.now(PKT).strftime("%Y-%m-%d")
for _, row in rows[rows["target_date"] == today].iterrows():
    with st.container(border=True):
        st.markdown(f"**Today, {nice_date(today)}**")
        a, b = st.columns(2)
        with a.container(border=True):
            st.markdown(we_said(row), unsafe_allow_html=True)
        with b.container(border=True):
            st.markdown(what_happened(row), unsafe_allow_html=True)

# ---- one card per past day: left = we said, right = what happened
for _, row in rows[rows["target_date"] != today].iterrows():
    with st.container(border=True):
        top, tag = st.columns([6, 1])
        top.markdown(f"**{nice_date(row['target_date'])}**")
        tag.markdown(f"<span class='{'pc-tag' if row['run_type'] == 'live' else 'pc-tag2'}'>{row['run_type']}</span>",
                     unsafe_allow_html=True)
        a, b = st.columns(2)
        with a.container(border=True):
            st.markdown(we_said(row), unsafe_allow_html=True)
        with b.container(border=True):
            st.markdown(what_happened(row), unsafe_allow_html=True)
