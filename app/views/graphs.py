"""Graphs: calibration chart and input-importance chart (per_stock strategy, TEST block)."""
import pandas as pd
import streamlit as st

from app.common import GREEN, HORIZONS, MODEL_LONG, MODEL_NAMES, MUTED, ROOT, read_report

st.title("Graphs")
if not (ROOT / "reports" / "graphs_calibration.csv").exists() or not (ROOT / "reports" / "graphs_importance.csv").exists():
    st.warning("Chart data not built yet (run scripts/make_graphs_data.py on the laptop).")
    st.stop()
st.caption("Both charts use the per_stock (headline) models trained only on data up to 2024-05-22, "
           "scored on the test period 2024-05-24 to 2026-11-13 (all 20 stocks). History, not a promise.")
c1, c2 = st.columns(2)
with c1:
    h = st.segmented_control("Horizon", HORIZONS, default=1, required=True, format_func=lambda x: f"{x} day",
                             key="graphs_h")
with c2:
    model = st.segmented_control("Model", MODEL_NAMES, default="svm", required=True,
                                 format_func=lambda m: MODEL_LONG[m], key="graphs_model")

left, right = st.columns(2)

# ---- calibration: does "55% UP" really mean UP about 55% of the time?
with left:
    st.subheader("Calibration")
    cal = read_report("graphs_calibration.csv")
    cal = cal[(cal["horizon"] == h) & (cal["model"] == model)]
    chart = pd.DataFrame({"predicted P(UP) %": cal["mean_p_up"] * 100,
                          "share that really went UP %": cal["share_really_up"] * 100,
                          "perfect calibration": cal["mean_p_up"] * 100})
    st.line_chart(chart, x="predicted P(UP) %", y=["share that really went UP %", "perfect calibration"],
                  color=[GREEN, MUTED], height=320)
    st.caption(f"The test rows are sorted by predicted P(UP) and cut into 10 groups of equal size "
               f"(about {int(cal['n'].mean())} rows each). Each point: the group's average prediction vs how often "
               f"the stock really went UP. On the grey line the probabilities mean exactly what they say. "
               f"The points stay close to 50% because daily direction is very hard to predict.")

# ---- input importance: which of the 9 inputs does the model lean on?
with right:
    st.subheader("Input importance")
    imp = read_report("graphs_importance.csv")
    imp = imp[(imp["horizon"] == h) & (imp["model"] == model)].copy()
    imp["log loss increase x 1000"] = imp["log_loss_increase"] * 1000
    st.bar_chart(imp, x="feature", y="log loss increase x 1000", horizontal=True, color=GREEN,
                 sort="-log loss increase x 1000", height=320)
    st.caption("Permutation importance: shuffle one input in the test rows and see how much WORSE the log loss gets "
               "(average over the 20 stocks). Bigger = the model leans on it more. Near zero or negative = the input "
               "does not help on the test period.")
