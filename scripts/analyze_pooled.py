"""
analyze_pooled.py -- throwaway analysis of ONE stock using ONE model trained on all 20 stocks stacked together.
Run from the project folder (the one that contains data/ and scripts/):
    python scripts/analyze_pooled.py
Same output layout as analyze_per_stock.py, so the two can be compared side by side.
Also shows the numbers for all 20 stocks together. Saves nothing.
"""
import argparse

from analyze_common import run

# ---------------------------------------------------------------- settings
STOCK = "FATIMA"        # <-- CHANGE THIS ONE LINE to analyse another stock (any of the 20 final stocks)
HORIZONS = [1, 5, 10]   # days
USE_TEST = False        # False = the 25% test block is NEVER touched. True = one extra look at it (discard those numbers)
FINAL_FIT = "train"     # "train" = strict (train rows only)   |   "all" = refit on every row up to 2026-11-13
SVM_MAX_ROWS = 4000     # SPEED SHORTCUT: the SVM learns from this many evenly spaced rows (None = use all, very slow)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock", default=STOCK)
    ap.add_argument("--horizons", nargs="+", type=int, default=HORIZONS)
    ap.add_argument("--svm_rows", type=int, default=SVM_MAX_ROWS)
    a = ap.parse_args()
    run("pooled", a.stock, a.horizons, USE_TEST, FINAL_FIT, a.svm_rows)
