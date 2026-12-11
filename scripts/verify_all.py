"""
verify_all.py
Runs verify_dataset.py on every stock in the final 20-stock list (CLAUDE.md
section 4), one after another, and prints a short PASS/FAIL summary at the end.

This does NOT change verify_dataset.py -- it just calls it once per stock
and reads its output, the same as if you had typed the command 20 times.

Usage:
    python scripts\\verify_all.py
"""
import subprocess
import sys
from pathlib import Path

# The final 20 (CLAUDE.md section 4). Keep this in sync if the list ever changes.
SYMBOLS = [
    "MCB", "MEBL", "UBL",                 # Commercial Banks
    "DGKC", "FCCL", "LUCK",               # Cement
    "EFERT", "FATIMA", "FFC",             # Fertilizer
    "OGDC", "POL",                        # Oil & Gas Exploration
    "ATRL", "PRL",                        # Refinery
    "APL", "PSO",                         # Oil & Gas Marketing
    "HUBC",                               # Power Generation
    "ISL", "MUGHAL",                      # Steel
    "HCAR", "INDU",                       # Automobile
]

FEATURES_DIR = Path("data/features")
VERIFY_SCRIPT = Path("scripts/verify_dataset.py")


def main() -> None:
    results = []
    for symbol in SYMBOLS:
        csv_path = FEATURES_DIR / f"{symbol}.csv"
        if not csv_path.exists():
            print(f"[{symbol}] SKIPPED -- file not found: {csv_path}")
            results.append((symbol, "NO FILE"))
            continue

        print("=" * 70)
        print(f"Checking {symbol} ...")
        print("=" * 70)
        proc = subprocess.run(
            [sys.executable, str(VERIFY_SCRIPT), str(csv_path)],
            capture_output=True, text=True,
        )
        print(proc.stdout)
        if proc.stderr:
            print(proc.stderr)

        if "ALL CALC CHECKS PASS" in proc.stdout:
            results.append((symbol, "PASS"))
        else:
            results.append((symbol, "FAIL -- see output above"))
        print()

    print("=" * 70)
    print("SUMMARY")
    print("=" * 70)
    for symbol, status in results:
        print(f"{symbol:10s} {status}")

    n_fail = sum(1 for _, s in results if s != "PASS")
    print()
    if n_fail == 0:
        print("All 20 stocks passed. Stage 3 is done.")
    else:
        print(f"{n_fail} stock(s) did not pass -- do not move to stage 4 "
              "until these are understood.")


if __name__ == "__main__":
    main()
