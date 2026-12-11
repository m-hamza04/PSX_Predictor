"""Comparison: Pooled vs Per Stock for the predicted stock, the winner by the pre-set rule, and test metrics."""
import pandas as pd
import streamlit as st

from app.common import (HORIZONS, MODEL_LABEL, MODEL_LONG, MODEL_NAMES, numbered_bar, predicted_result, read_report,
                        need_predict_message, source_line, verdict)

STRATEGY_NAME = {"pooled": "Pooled", "per_stock": "Per Stock"}


def strategy_column(result: dict, strategy: str) -> None:
    """Today's predictions of one strategy: 1-day verdict per model (both percentages), and the 3 ranges."""
    cards = result["strategies"][strategy]["horizons"]
    band = result["uncertain_band"]
    rows = []
    for m in MODEL_NAMES:
        word, colour = verdict(cards["1"]["p_up"][m], band)
        head = " <span class='pc-tag2'>headline</span>" if m == cards["1"]["headline_model"] else ""
        rows.append(f"<div><b>{MODEL_LABEL[m]}</b>{head} <span style='float:right;color:{colour}'>{word}</span></div>"
                    f"{numbered_bar(cards['1']['p_up'][m])}")
    bars = "".join(rows)
    ranges = "".join(f"<div class='pc-mu'>{h} day ({cards[str(h)]['target_date']}): Rs {cards[str(h)]['range_rs']['low']:,.2f}"
                     f" to {cards[str(h)]['range_rs']['high']:,.2f}</div>" for h in HORIZONS)
    st.markdown(f"<div class='pc-card'><b>{STRATEGY_NAME[strategy]}</b>"
                f"<div class='pc-h' style='margin:6px 0 2px'>CLASSIFICATION, 1 DAY</div>{bars}"
                f"<div class='pc-h' style='margin:8px 0 2px'>REGRESSOR, 80% RANGE</div>{ranges}</div>",
                unsafe_allow_html=True)


st.title("Comparison")
result = predicted_result()
if result is None:
    need_predict_message()
else:
    source_line(result)
    left, right = st.columns(2)
    with left:
        strategy_column(result, "pooled")
    with right:
        strategy_column(result, "per_stock")

# ---- winner by the pre-set rule (decided before the results, on the test block)
st.subheader("Winner by the pre-set rule")
comp = read_report("final_comparison.csv")
decides = comp[comp["decides"]]
table = decides.pivot(index="horizon", columns="kind", values="result").rename(
    columns={"classifier": "UP / DOWN classifiers", "range": "Price range"})
table.index = [f"{h} day" for h in table.index]
st.dataframe(table, width="stretch")
st.caption("Classifiers: per stock, the average test log loss of the 4 models; a strategy wins if its mean over the "
           "20 stocks is lower AND it is better on at least 12 of 20 stocks. Range: mean coverage closer to 80% AND "
           "closer on at least 12 of 20. Otherwise tie. Ties keep per_stock as the headline strategy. "
           "Never decided by one live prediction.")

# ---- test metrics, mean over the 20 stocks
st.subheader("Test metrics, mean over the 20 stocks (history)")
h = st.segmented_control("Horizon", HORIZONS, default=1, required=True, format_func=lambda x: f"{x} day",
                         key="cmp_h")
rows = []
for strategy in ("per_stock", "pooled"):
    m = read_report(f"final_metrics_{strategy}_h{h}.csv")
    test = m[m["split"] == "test"]
    for name in MODEL_NAMES + ["majority"]:
        t = test[(test["kind"] == "clf") & (test["name"] == name)]
        rows.append({"strategy": STRATEGY_NAME[strategy], "model": MODEL_LONG.get(name, "Majority baseline"),
                     "log loss": round(t["log_loss"].mean(), 4), "ROC-AUC": round(t["auc"].mean(), 3),
                     "accuracy %": round(t["acc"].mean() * 100, 1), "precision": round(t["prec"].mean(), 3),
                     "recall": round(t["rec"].mean(), 3), "F1": round(t["f1"].mean(), 3),
                     "Brier": round(t["brier"].mean(), 4)})
    for name, label in (("quantile_gb", "Range: Quantile GB"), ("vol_baseline", "Range: volatility baseline")):
        t = test[(test["kind"] == "range") & (test["name"] == name)]
        rows.append({"strategy": STRATEGY_NAME[strategy], "model": label,
                     "coverage %": round(t["coverage"].mean() * 100, 1),
                     "width pp": round(t["width_pct"].mean(), 2)})
st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
st.caption("Test period 2024-05-24 to 2026-11-13. Models trained only on data up to 2024-05-22. "
           "Log loss 0.693 = coin flip, lower is better. Past test results, not a promise.")
