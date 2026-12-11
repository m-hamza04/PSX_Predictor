"""
eda.py
Stage 4: Exploratory Data Analysis for the PSX Next-Session Predictor.

This script does NOT train anything. It only looks at the data we already
built (data/features/<SYMBOL>.csv for the final 20 stocks) and saves plots
to reports/. Each plot answers one specific question we needed answered
before training -- see the comment above each plot function for the "why".

This covers the exact EDA checklist in "ML Project Status.pdf" section 9:
distributions, missing values, outliers, correlations, class balance,
at least 5 visualizations (we have 8).

Usage:
    python scripts/eda.py
Output:
    reports/eda_01_class_balance.png      <- class balance
    reports/eda_02_ret1d_hist.png         <- distributions
    reports/eda_03_feature_corr.png       <- correlations
    reports/eda_04_vol10d_boxplot.png     <- distributions (volatility by stock)
    reports/eda_05_anomaly_counts.png     <- outliers (data-quality angle)
    reports/eda_06_price_history.png      <- distributions (price levels)
    reports/eda_07_missing_values.png     <- missing values
    reports/eda_08_outliers_ret1d.png     <- outliers (return extremes)
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FEATURES_DIR = Path("data/features")
REPORTS_DIR = Path("reports")

# The final 20 stocks (CLAUDE.md section 4).
SYMBOLS = [
    "MCB", "MEBL", "UBL",
    "DGKC", "FCCL", "LUCK",
    "EFERT", "FATIMA", "FFC",
    "OGDC", "POL",
    "ATRL", "PRL",
    "APL", "PSO",
    "HUBC",
    "ISL", "MUGHAL",
    "HCAR", "INDU",
]

# The 9 model inputs (CLAUDE.md section 7).
FEATURES = [
    "ret_1d", "ret_5d", "sma20_ratio", "vol_10d", "gap_pct",
    "vol_ratio", "rsi_14", "close_pos", "mkt_ret",
]


def load_all() -> pd.DataFrame:
    """Load all 20 stocks into one long table (symbol column keeps them apart)."""
    frames = []
    for symbol in SYMBOLS:
        path = FEATURES_DIR / f"{symbol}.csv"
        df = pd.read_csv(path, parse_dates=["date"])
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------
# Plot 1: class balance -- shows the UP/DOWN/NO_CHANGE split at our 0.3% dead
# zone, for all three horizons. This is the visual proof of the dead-zone
# decision we made from the class-balance numbers (CLAUDE.md section 6).
# ----------------------------------------------------------------------------
def plot_class_balance(df: pd.DataFrame) -> None:
    labels = ["target", "target_5d", "target_10d"]
    order = ["UP", "DOWN", "NO_CHANGE"]
    counts = pd.DataFrame({lab: df[lab].value_counts() for lab in labels}).reindex(order)

    ax = counts.T.plot(kind="bar", figsize=(7, 5))
    ax.set_title("Class balance at the 0.3% dead zone (all 20 stocks pooled)")
    ax.set_ylabel("Number of rows")
    ax.set_xlabel("Label (horizon)")
    ax.legend(title="Class")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "eda_01_class_balance.png", dpi=150)
    plt.close()


# ----------------------------------------------------------------------------
# Plot 2: histogram of 1-day returns -- shows how small daily moves usually
# are. This is the actual evidence for why a dead zone is needed at all
# (a move of 0.01% is noise, not a real UP/DOWN).
# ----------------------------------------------------------------------------
def plot_ret1d_hist(df: pd.DataFrame) -> None:
    ret = df["ret_1d"].dropna() * 100       # convert to %
    ret = ret[ret.abs() < 10]               # drop the few >10% days so the plot is readable

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(ret, bins=100, color="#4472C4")
    ax.axvline(0.3, color="red", linestyle="--", label="dead zone (+-0.3%)")
    ax.axvline(-0.3, color="red", linestyle="--")
    ax.set_title("Distribution of 1-day returns (all 20 stocks pooled)")
    ax.set_xlabel("1-day return (%)")
    ax.set_ylabel("Number of rows")
    ax.legend()
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "eda_02_ret1d_hist.png", dpi=150)
    plt.close()


# ----------------------------------------------------------------------------
# Plot 3: correlation heatmap of the 9 model features -- standard check
# before training. Two features that are almost perfect copies of each
# other add noise, not information.
# ----------------------------------------------------------------------------
def plot_feature_corr(df: pd.DataFrame) -> None:
    corr = df[FEATURES].corr()

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FEATURES)))
    ax.set_yticks(range(len(FEATURES)))
    ax.set_xticklabels(FEATURES, rotation=45, ha="right")
    ax.set_yticklabels(FEATURES)
    for i in range(len(FEATURES)):
        for j in range(len(FEATURES)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=7)
    ax.set_title("Correlation between the 9 model features")
    fig.colorbar(im, ax=ax, shrink=0.8)
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "eda_03_feature_corr.png", dpi=150)
    plt.close()


# ----------------------------------------------------------------------------
# Plot 4: vol_10d boxplot per stock -- shows volatility is stock-specific.
# Relevant to the per_stock vs pooled question (section 10) and the
# Low/Medium/High risk level (section 8).
# ----------------------------------------------------------------------------
def plot_vol10d_boxplot(df: pd.DataFrame) -> None:
    data = [df.loc[df["symbol"] == s, "vol_10d"].dropna() * 100 for s in SYMBOLS]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.boxplot(data, tick_labels=SYMBOLS, showfliers=False)
    ax.set_title("10-day rolling volatility (vol_10d) by stock")
    ax.set_ylabel("vol_10d (%, std of daily returns)")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "eda_04_vol10d_boxplot.png", dpi=150)
    plt.close()


# ----------------------------------------------------------------------------
# Plot 5: is_anomaly count per stock -- the visual version of the exact
# numbers already written into CLAUDE.md's Known Data Issues table.
# ----------------------------------------------------------------------------
def plot_anomaly_counts(df: pd.DataFrame) -> None:
    counts = df.groupby("symbol")["is_anomaly"].sum().reindex(SYMBOLS)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(SYMBOLS, counts, color="#C0504D")
    ax.set_title("is_anomaly count per stock (final 20)")
    ax.set_ylabel("Number of anomalous rows")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "eda_05_anomaly_counts.png", dpi=150)
    plt.close()


# ----------------------------------------------------------------------------
# Plot 6: price history for a few stocks at very different price levels --
# ties into the "is 0.3% fair across stocks" discussion. Same % move looks
# like a different Rupee amount, but the same real change.
# ----------------------------------------------------------------------------
def plot_price_history(df: pd.DataFrame) -> None:
    sample = ["FCCL", "FATIMA", "OGDC", "INDU"]   # cheap -> expensive

    fig, ax = plt.subplots(figsize=(9, 5))
    for symbol in sample:
        sub = df.loc[df["symbol"] == symbol].sort_values("date")
        ax.plot(sub["date"], sub["close"], label=symbol)
    ax.set_title("10-year price history: stocks at different price levels")
    ax.set_ylabel("Close price (Rs)")
    ax.set_yscale("log")     # log scale so cheap and expensive stocks are both readable
    ax.legend()
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "eda_06_price_history.png", dpi=150)
    plt.close()


# ----------------------------------------------------------------------------
# Plot 7: missing values per column -- the PDF's EDA checklist asks for this
# explicitly. All 25 columns are checked, not just the 9 model features.
# We EXPECT the label columns (target*, next_ret*) to show a small % missing
# -- that is not a data problem, it is the "future unknown" blank rows
# (CLAUDE.md section 6). The 9 model features should show 0% missing,
# because make_dataset.py already drops any row missing one of them.
# ----------------------------------------------------------------------------
def plot_missing_values(df: pd.DataFrame) -> None:
    missing_pct = (df.isna().mean() * 100).sort_values(ascending=False)
    missing_pct = missing_pct[missing_pct.index != "date"]   # date is never missing, skip it

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#C0504D" if col in FEATURES else "#4472C4" for col in missing_pct.index]
    ax.barh(missing_pct.index, missing_pct.values, color=colors)
    ax.set_xlabel("% of rows missing")
    ax.set_title("Missing values per column (red = one of the 9 model features)")
    ax.invert_yaxis()
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "eda_07_missing_values.png", dpi=150)
    plt.close()

    feature_missing = df[FEATURES].isna().mean().max() * 100
    print(f"[missing-values check] worst case among the 9 model features: "
          f"{feature_missing:.2f}% missing (should be 0.00%)")


# ----------------------------------------------------------------------------
# Plot 8: outliers in ret_1d, shown properly this time (plot 2's histogram
# clipped them off for readability, and plot 4's boxplot had fliers turned
# off). A boxplot with fliers ON shows outliers as individual dots -- this
# is the direct "outliers" item from the PDF's EDA checklist.
# ----------------------------------------------------------------------------
def plot_outliers_ret1d(df: pd.DataFrame) -> None:
    ret = df["ret_1d"].dropna() * 100

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.boxplot(ret, tick_labels=["ret_1d (%)"], showfliers=True,
               flierprops={"marker": "o", "markersize": 3, "alpha": 0.4})
    ax.set_title("1-day return outliers (all 20 stocks pooled)")
    ax.set_ylabel("1-day return (%)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "eda_08_outliers_ret1d.png", dpi=150)
    plt.close()

    beyond_cap = (ret.abs() > 10).sum()
    print(f"[outliers check] {beyond_cap} rows have a 1-day move beyond PSX's "
          f"~10% price cap, out of {len(ret)} total")


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_all()
    print(f"Loaded {len(df)} rows across {df['symbol'].nunique()} stocks.")

    plot_class_balance(df)
    plot_ret1d_hist(df)
    plot_feature_corr(df)
    plot_vol10d_boxplot(df)
    plot_anomaly_counts(df)
    plot_price_history(df)
    plot_missing_values(df)
    plot_outliers_ret1d(df)

    print(f"Saved 8 plots to {REPORTS_DIR}/")


if __name__ == "__main__":
    main()
