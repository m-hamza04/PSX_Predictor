"""
PSX Compass -- Streamlit app (main file).

Run from the repo root:   streamlit run app/streamlit_app.py

This file only sets up the page, the sidebar (stock picker + ONE Predict button) and the
7 pages. Every screen lives in app/views/, every model step lives in src/ (predict_stock).
The app never trains and never writes project files.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # repo root (relative paths only)
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from app.common import COMPANY, NOT_ADVICE, SYMBOLS, inject_css

st.set_page_config(page_title="PSX Compass", page_icon="🧭", layout="wide")
inject_css()

pages = [
    st.Page("views/home.py", title="Home", default=True),
    st.Page("views/pooled.py", title="Pooled Strategy"),
    st.Page("views/per_stock.py", title="Per Stock Strategy"),
    st.Page("views/history.py", title="History"),
    st.Page("views/comparison.py", title="Comparison"),
    st.Page("views/graphs.py", title="Graphs"),
    st.Page("views/get_history.py", title="Get History"),
]
navigation = st.navigation(pages)

with st.sidebar:
    st.markdown("### 🧭 PSX Compass")
    st.selectbox("Stock", SYMBOLS, key="symbol", format_func=lambda s: f"{s} · {COMPANY[s]}")
    if st.button("Predict", type="primary", width="stretch"):
        st.session_state["predicted"] = st.session_state["symbol"]     # pages read the result for this stock
    st.caption("Predict runs BOTH strategies (per_stock and pooled) for 1, 5 and 10 days "
               "from the latest completed PSX session.")
    st.caption(NOT_ADVICE)

navigation.run()
