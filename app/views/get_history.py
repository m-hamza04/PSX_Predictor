"""Get History: the stock's past (facts, not predictions): chart, period summary, big moves, trend."""
import streamlit as st

from app.common import (COMPANY, GREEN, RED, nice_date, period_picker, predicted_result, price_chart,
                        read_saved_result, selected_symbol)

sym = selected_symbol()
st.title("Get History")
st.markdown(f"**{sym}** · {COMPANY[sym]} <span class='pc-tag2'>history: facts from the past, not predictions</span>",
            unsafe_allow_html=True)

result = predicted_result()                     # fresh numbers if Predict was pressed for this stock
if result is None:
    result = read_saved_result(sym)             # otherwise the last daily batch
if result is None:
    st.warning("No saved result for this stock yet.")
    st.stop()
st.caption(f"Up to the session of {nice_date(result['latest_completed_session'])} "
           f"({'live data' if result['source'] == 'live' else 'saved result from ' + result['generated_at_pkt'].replace('T', ' ') + ' PKT'}).")

period = period_picker("gh_period")
price_chart(sym, period)

# ---- period summary
p = result["past"][period]
cols = st.columns(5)
values = [("RETURN", f"{p['return_pct']:+.2f}%", GREEN if p["return_pct"] >= 0 else RED),
          ("HIGH", f"Rs {p['high']:,.2f}", None), ("LOW", f"Rs {p['low']:,.2f}", None),
          ("MAX DRAWDOWN", f"{p['max_drawdown_pct']:.2f}%", RED),
          ("PAST AVG DAILY RETURN", f"{p['avg_return_pct']:+.3f}%", None)]
for col, (name, value, colour) in zip(cols, values):
    style = f" style='color:{colour}'" if colour else ""
    col.markdown(f"<div class='pc-card'><div class='pc-h'>{name}</div><div class='pc-big'{style}>{value}</div></div>",
                 unsafe_allow_html=True)
st.caption("Max drawdown = the biggest fall from a peak close to a later close inside the period.")

# ---- big moves and trend snapshot
b, t = st.columns(2)
big = result["past"]["big_moves"]
b.markdown(f"<div class='pc-card'><div class='pc-h'>BIG-MOVE HISTORY (FULL HISTORY)</div>"
           f"<div>Days moving 3% or more: <b>{big['share_days_ge_3pct'] * 100:.1f}%</b></div>"
           f"<div>5-day windows moving 5% or more: <b>{big['share_5d_windows_ge_5pct'] * 100:.1f}%</b></div>"
           f"<div class='pc-mu'>Share of past days and windows. History only.</div></div>", unsafe_allow_html=True)
tr = result["trend"]
t.markdown(f"<div class='pc-card'><div class='pc-h'>TREND SNAPSHOT (LATEST SESSION)</div>"
           f"<div>Price vs 20-day average: <b style='color:{GREEN if tr['price_vs_sma20'] >= 0 else RED}'>"
           f"{tr['price_vs_sma20']:+.2f}%</b></div>"
           f"<div>RSI (14 days): <b>{tr['rsi_14']:.1f}</b>, {tr['rsi_zone']} zone (low below 30, high above 70)</div>"
           f"<div>Volume vs normal (20-day average): <b>{tr['volume_vs_normal']:.2f}x</b></div></div>",
           unsafe_allow_html=True)
