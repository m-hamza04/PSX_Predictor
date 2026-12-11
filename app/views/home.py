"""Home: stock buttons grouped by sector, one small box for the selected stock, then the Per Stock and Pooled cards."""
import streamlit as st

from app.common import (COMPANY, SECTORS, get_quotes, need_predict_message, predicted_result,
                        read_price_history, selected_symbol, source_line, strategy_cards)


def choose(sym: str) -> None:
    """Button callback: select this stock (runs before the page redraws)."""
    st.session_state["symbol"] = sym


sym = selected_symbol()
quotes, quote_time = get_quotes()           # delayed prices, display only, cached for 15 minutes
st.title("PSX Compass")
st.write("Pick a stock, press Predict.")

# ---- stock buttons: only the symbol, grouped by sector (3 sectors per row)
for start in range(0, len(SECTORS), 3):
    for col, (sector, symbols) in zip(st.columns(3), SECTORS[start:start + 3]):
        with col:
            st.caption(sector)                                   # small sector label above its buttons
            for btn_col, s in zip(st.columns(len(symbols)), symbols):
                btn_col.button(s, key=f"strip_{s}", help=COMPANY[s], on_click=choose, args=(s,),
                               width="stretch", type="primary" if s == sym else "secondary")   # selected = highlighted

# ---- one small box for the selected stock
result = predicted_result()
if result is not None:
    last_close, last_date = result["last_close"], result["latest_completed_session"]
else:                                                            # before Predict: last close from the saved history file
    hist = read_price_history(sym)
    last_close = float(hist["close"].iloc[-1]) if not hist.empty else None
    last_date = f"{hist['date'].iloc[-1]:%Y-%m-%d}" if not hist.empty else None
q = quotes[sym]
close_txt = f"Last close: Rs {last_close:,.2f} ({last_date})" if last_close else "Last close: not available"
live_txt = (f"Delayed price: Rs {q[0]:,.2f} (snapshot {quote_time} PKT, display only)" if q
            else "Live price unavailable right now.")
st.markdown(f"<div class='pc-card'><div class='pc-big'>{sym}</div><div class='pc-mu'>{COMPANY[sym]}</div>"
            f"<div style='margin-top:6px'>{close_txt}</div><div class='pc-mu'>{live_txt}</div></div>",
            unsafe_allow_html=True)

# ---- prediction cards
if result is None:
    need_predict_message()
else:
    source_line(result)
    st.subheader("Per Stock  ·  headline strategy")
    strategy_cards(result, "per_stock", "home_model_per_stock")
    st.subheader("Pooled  ·  comparison strategy")
    strategy_cards(result, "pooled", "home_model_pooled")
