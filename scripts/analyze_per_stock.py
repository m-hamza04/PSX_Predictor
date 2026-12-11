"""
analyze_per_stock.py -- throwaway analysis of ONE stock using models trained on that stock ONLY.
Run from the project folder (the one that contains data/ and scripts/):
    python scripts/analyze_per_stock.py
Prints validation numbers (log loss, AUC, accuracy, ...), the 80% price range check,
and the latest UP/DOWN probabilities + price range. Saves nothing.
"""
import argparse

from analyze_common import run

# ---------------------------------------------------------------- settings
STOCK = "FATIMA"        # <-- CHANGE THIS ONE LINE to analyse another stock (any of the 20 final stocks)
HORIZONS = [1, 5, 10]   # days
USE_TEST = False        # False = the 25% test block is NEVER touched. True = one extra look at it (discard those numbers)
FINAL_FIT = "train"     # "train" = latest prediction from models fitted on train rows only (strict)
                        # "all"   = refit on every row up to 2026-11-13 for the latest prediction (sees the test period)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stock", default=STOCK)
    ap.add_argument("--horizons", nargs="+", type=int, default=HORIZONS)
    a = ap.parse_args()
    run("per_stock", a.stock, a.horizons, USE_TEST, FINAL_FIT)
