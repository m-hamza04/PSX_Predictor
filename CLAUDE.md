# PSX Compass — Build Brief for Claude Code (CT-378)

> **Read this whole file before doing anything.** This is the ONLY instruction file for building the app.
> - `docs/PROJECT_HISTORY.md` = the full decision history (why things were decided). Read a section of it only when this file points you there or something is unclear. It is NOT a to-do list; old "next steps" in it are outdated.
> - `docs/interface_spec.md` = what each screen shows and the visual theme (written by the interface chat). Use it for screens. **Where it disagrees with this file, this file wins.**
> - `design/psx_compass_dark_preview.html` = a picture of the screens (fake numbers). Look only, never deploy it.
> - `docs/ML_Project_Status_text_copy.pdf` = the course requirements.
> Written 2026-11-21. Evaluation (live demo + viva) is **Monday 2026-11-23**.
> **Before ANY `git push`: follow the `HAMZA_SPLIT` section below. Hamza pushes his files first; you push only the rest.**

---

## HAMZA_SPLIT — who pushes what to GitHub [FINAL, Ibbi 2026-11-22] — DO THIS BEFORE ANY `git push`
**Trigger:** run this section FIRST (before any other git command) whenever a stage involves `git push`, GitHub or Stage F, or when Ibbi types **HAMZA_SPLIT**.

**Why:** the project is built by two people. Hamza (Ibbi's partner) built the data and interface parts. **Hamza pushes his part FIRST, from his own PC and his own GitHub account.** Claude Code on Ibbi's PC then pushes ONLY the remaining files. **No file is pushed twice.**

**Hamza's files (pushed by Hamza only). A ready copy of exactly these is in `hamza_git/`:**
- `data/raw/*_raw.csv` (20 stocks + `KSE100_raw.csv` = 21 files)
- `data/features/<SYMBOL>.csv` (20 files)
- `scripts/make_dataset.py`, `scripts/check_candidates.py`, `scripts/verify_dataset.py`, `scripts/verify_all.py`, `scripts/eda.py`
- `reports/eda_01_class_balance.png` ... `reports/eda_08_outliers_ret1d.png` (8 plots)
- `design/psx_compass_dark_preview.html`
- `docs/interface_spec.md`
- `.streamlit/config.toml`

**Ibbi's files (everything else), pushed from Ibbi's PC:** `src/`, `models/`, `results/`, `logs/`, `app/`, `flask_app/`, all other `scripts/` (`split_data.py`, `analyze_*.py`, `train_*.py`, `range_per_stock.py`, `check_features.py`, `check_results.py`, `daily_batch.py`, `replay.py`, `make_graphs_data.py`), `data/replay/`, the other `reports/` files, `docs/PROJECT_HISTORY.md`, `CLAUDE.md`, `.gitignore`, `.gitattributes`, `.python-version`, `requirements.txt`, and any README or notebooks Ibbi writes.

**Rules**
1. `hamza_git/` is only a handover folder for sending files to Hamza. **Never `git add`, commit or push it.** `.gitignore` must contain `hamza_git/`.
2. **Never commit or push any path in Hamza's list from Ibbi's PC.** Their content on GitHub comes from Hamza's commits. Never rewrite, amend or re-author Hamza's commits.
3. **Pre-push check (always).** Run `git fetch origin`, then `git ls-tree -r --name-only origin/main`.
   - If `origin/main` does not exist or has no `data/raw/` and `data/features/`: **STOP.** Tell Ibbi "Hamza has not pushed yet" and wait. Push nothing. Do not create the first commit on GitHub yourself.
   - If Hamza's commits are there: continue with rule 4.
4. **Rebuild on top of Hamza's commits.** Ibbi's old local commits also contain Hamza's files, so a plain push would be rejected or would push them twice. Do this instead:
   1. Back up: `git branch backup-before-hamza-split` (local only). Remind Ibbi to keep his own zip copy of the whole folder.
   2. `git checkout -b main-final origin/main`.
   3. Bring in only Ibbi's files, by explicit path: `git checkout backup-before-hamza-split -- <path>` for each Ibbi path above. **Never `git add .` or `git add -A`.** If both sides have a `.gitignore`, Ibbi's version wins (keep any extra lines Hamza added).
   4. Commit in groups that match the stages (environment, shared features, training and models, live prediction and results, replay and log, app, Stage F files). Short honest messages.
   5. Verify: every Ibbi file is identical to the backup branch (`git diff --stat backup-before-hamza-split main-final` must show differences only in Hamza's files, if any); `python scripts/verify_all.py` still all PASS; `python -c "from src.predict import predict_stock"` works.
   6. Show Ibbi `git log --format="%h %an %s"` and the file count, and **wait for his OK**.
   7. Push with `git push origin main-final:main` (a normal fast-forward push). **Never `--force`.**
   8. Only after the push succeeds, ask Ibbi's OK to point local `main` at `main-final`, then continue Stage F step 2.
5. If a file on GitHub from Hamza differs from the copy in `hamza_git/`, **GitHub's version wins**. Tell Ibbi. Do not overwrite it.
6. If Hamza pushes again later (README, notebooks, fixes): `git fetch origin` and `git pull --ff-only` (or rebase) before every push. Never overwrite his work.

## 0. How to work with Ibbi (follow always)
- Ibbi is a CS student. He must be able to **explain every line in the viva**. Simple code, short functions, a comment on every non-obvious line. No clever tricks, no extra frameworks.
- Simple English. Short answers. Maths step by step, one step per line.
- **One stage at a time** (section 4). Finish it, run its "Done when" checks, show Ibbi the result, then wait for his OK before the next stage.
- **Never claim a result you did not run.** Paste real numbers from real runs. Weak results are fine and expected (daily stock direction is noisy: accuracy 52–55%, AUC ~0.52–0.55, log loss close to 0.693). **If accuracy > 60% or AUC > 0.60, assume data leakage and stop to investigate.**
- **[FINAL] items in section 3 are locked.** Do not change, "improve" or reopen them. If something seems wrong, tell Ibbi and wait.
- **[OPEN] items (section 9): ask Ibbi, never decide silently.**
- If a stage is going to take much longer than planned, say so early.
- Challenge weak ideas politely and say why.

## 1. What we are building
A Streamlit app (plus a Flask page and a Hugging Face Space) for **20 PSX stocks**. The user picks one stock and presses **Predict**. The app shows:
- P(UP) / P(DOWN) for the next **1, 5 and 10 trading days**, from 4 classifiers, for two strategies (**per_stock** = headline, **pooled** = comparison).
- An **80% price range** (in Rs and %) for 1, 5 and 10 days. Never a single predicted price.
- Context: typical move size, trend snapshot, the stock's past (chart, period summary, big moves).
- A **trust panel** (this stock's test-set numbers vs baselines), a **Comparison** page, and a **History** page (past 1-day predictions with the real outcome beside each).
It is an analysis tool, **not advice**. No HOLD/BUY/SELL anywhere. Always show "not a guarantee".

## 2. Repository map (current state, 2026-11-21)
```
psx_compass/
├── CLAUDE.md                 <- this file
├── .gitignore
├── docs/                     <- PROJECT_HISTORY.md, interface_spec.md, course PDF copy
├── design/                   <- psx_compass_dark_preview.html (picture only)
├── data/
│   ├── raw/                  <- <SYMBOL>_raw.csv x20 + KSE100_raw.csv (untouched psxdata copies)
│   └── features/             <- <SYMBOL>.csv x20, 25 columns, 2016-12-13 .. 2026-11-13 (FROZEN training data)
├── scripts/                  <- pipeline scripts (see below)
├── reports/                  <- 8 EDA plots, range_per_stock_h{1,5,10}.csv, evidence/ (overview comparison run)
├── src/  models/  results/  logs/  app/  flask_app/   <- empty, to build (each has a .gitkeep)
├── hamza_git/                <- optional handover copy of Hamza's files; gitignored, never pushed (see HAMZA_SPLIT)
```
**Scripts that exist and work (checked 2026-11-21, run from the repo root):**
| Script | What it does | Status |
|---|---|---|
| `scripts/make_dataset.py` | fetch psxdata → sort oldest→newest → today's-row guard → features → CSVs | works; holds the FEATURE CODE and the guard (`market_has_closed_today`, `drop_unfinished_today_row`, `prepare_raw`, `load_market`, `rsi`, `build_stock_frame`) |
| `scripts/verify_dataset.py`, `scripts/verify_all.py` | re-computes every column independently | **all 20 PASS** (re-run 2026-11-21) |
| `scripts/check_candidates.py` | stock-selection data-quality table | done, history only |
| `scripts/eda.py` | the 8 EDA plots in `reports/` | done |
| `scripts/split_data.py` | `load_all()` (with freeze guard), `compute_cutoff_date()`, `make_split()`, `bad_label_mask()`, `classification_rows()`, `regression_rows()`, `FEATURES`, `SYMBOLS` | works (re-run 2026-11-21: cutoff 2024-05-22, bad rows 85/86/86) |
| `scripts/train_per_stock.py`, `scripts/range_per_stock.py` | earlier stage-6/7 per_stock evaluation runs | work; evidence for the report, NOT the final pipeline |
| `scripts/analyze_common.py` | **reusable model code**: `classifier_pipeline`, `fit_classifier`, `thin_for_svm`, `row_splits`, `date_splits`, `fit_range_pair`, `predict_range`, `vol_range`, `clip_1d`, `p_up`, `oof_classifier`, `oof_majority`, `oof_range`, `clf_metrics`, `cov_width`, `target_date` | works; reuse these in the final script instead of rewriting them |
| `scripts/analyze_per_stock.py`, `scripts/analyze_pooled.py`, `reports/evidence/*` | throwaway overview tools | evidence only, never imported by the app |

**Do NOT re-run `make_dataset.py` over `data/features/`.** Those CSVs are the frozen training snapshot (end 2026-11-13). Live and replay data are fetched in memory (stage D), never written over them.

## 3. Locked decisions [FINAL — do not change]
**Data**
- Source: `psxdata` only (`psxdata.stocks("SYMBOL")`, `psxdata.stocks("KSE100")`). No news, no other sources.
- 20 stocks: MCB, MEBL, UBL · DGKC, FCCL, LUCK · EFERT, FATIMA, FFC · OGDC, POL · ATRL, PRL · APL, PSO · HUBC · ISL, MUGHAL · HCAR, INDU.
- Dataset: 25 columns per stock CSV (`PROJECT_HISTORY.md` section 5 has the formulas). psxdata returns newest first → always sort oldest→newest before shift/rolling/ewm.
- **Exactly 9 model inputs:** `ret_1d, ret_5d, sma20_ratio, vol_10d, gap_pct, vol_ratio, rsi_14, close_pos, mkt_ret`. Never feed date, symbol, prices, volume, is_anomaly, ldcp, change_pct, or any label column. (`symbol` one-hot is NOT used.)
- Labels: UP if return > dead zone, DOWN if < −dead zone, else NO_CHANGE. Dead zone 0.003 × √h (1d 0.30%, 5d 0.67%, 10d 0.95%). Training/scoring of classifiers uses **UP/DOWN rows only**; encode UP=1, DOWN=0.
- **Bad-row rule:** drop a row from a horizon's train AND test if `is_anomaly` or `|ret_1d| > 15%` on its own row, or on the row its label looks forward into (row i+h). Already in `split_data.bad_label_mask()`.
- **Freeze date 2026-11-13:** nothing after it enters train, validation or test (guard in `split_data.load_all()`).

**Split and tuning**
- One cutoff DATE for all stocks: last 25% of distinct dates = test → **cutoff 2024-05-22**. Gap of h rows after the cutoff (in `make_split()`).
- Tuning only inside the train period: `GridSearchCV`, **5 folds**, scored by **log loss**. per_stock folds = `TimeSeriesSplit(5, gap=h)` (`row_splits`). pooled folds = 5 date blocks with a gap of h dates (`date_splits`) — never split by stock. Same small grids for every stock (`classifier_pipeline`).
- Every model is a scikit-learn **Pipeline** (median imputer → StandardScaler → model). Preprocessing fit on training data only. Probabilities calibrated with **sigmoid** `CalibratedClassifierCV`. `random_state = 42`.

**Models**
- Exactly **4 classifiers**: Logistic Regression (`logreg`), Random Forest (`rf`), XGBoost (`xgb`), SVM RBF (`svm`). (sklearn GradientBoostingClassifier was tested and is NOT used.)
- Baselines: always-majority (all horizons) and same-as-yesterday (1-day only).
- Price range: **quantile GradientBoostingRegressor** (alpha 0.1 and 0.9) on the future RETURN, vs the **volatility baseline** ±1.28 × `vol_10d` × √h. Sort the pair if they cross. **1-day range clipped to ±10%.** 1-day range is KEPT. Method pick per horizon: mean validation coverage closest to 80%; narrower width wins if within 1 point. (Earlier per_stock run picked quantile GB at all 3 horizons.)
- **Pooled SVM learns from 4,000 evenly spaced rows** (`thin_for_svm`), still predicts every row.
- **Two strategies only:** `per_stock` (one model set per stock, own rows only) and `pooled` (one model set for all 20 stacked, split by date). No third strategy, no transfer learning, no ARIMA, no extra algorithms.
- **Winner rule:** classifiers — per stock, take the **average test log loss of the 4 classifiers** (Ibbi 2026-11-21); a strategy wins a horizon if that mean over the 20 stocks is lower AND it is better on ≥ 12 of 20 stocks; range — mean coverage closer to 80% AND closer on ≥ 12 of 20 (**no width tie-break**, Ibbi 2026-11-21). Otherwise **tie → per_stock stays the headline.** Overview run 2026-11-21: tie at every horizon (`reports/evidence/`). Final Stage C run 2026-11-21 (`reports/final_comparison.csv`): classifier tie / tie / per_stock (1/5/10 days), range tie at all 3.
- **Headline model** (per stock, strategy, horizon) = the classifier with the lowest validation (out-of-fold, train period) log loss on that stock's rows.
- **UNCERTAIN** when the headline model's P(UP) is between **0.48 and 0.52** (one setting). Percentages are always shown too. 5-day and 10-day cards also always carry a "low confidence" tag.

**Final fit and freezing**
- **Fit 1 (train only, rows ≤ cutoff):** gives validation numbers, the headline model, the range method, and then ONE scoring on the test block → report tables, comparison table, trust panel numbers.
- **Fit 2 (final fit):** same chosen settings (no new tuning), refit on ALL usable rows up to 2026-11-13 → saved as **v1** in `models/`. The app uses v1. Each model file carries its own Fit-1 test metrics.
- Later tuning (v2) is allowed only after the app works, only on validation, never on the test block or on days after the freeze.

**App rules**
- App name: **PSX Compass** (FINAL, Ibbi 2026-11-21).
- **The app never retrains.** No `.fit()` anywhere in `src/predict.py`, `app/`, `flask_app/`. Only `joblib.load` + `predict_proba` / `predict`.
- **Predict is LIVE first:** fresh psxdata fetch → today's-row guard → same feature code → latest COMPLETED session → frozen models. If anything in the live path fails (PSX down, empty data, too few rows, NaN features), fall back to the saved `results/<SYMBOL>.json` and show **"using saved result from <date>"**. Never silently stale.
- Live price `psxdata.quote()` is display only, labelled "delayed snapshot" + timestamp, never fed to a model, wrapped in try/except ("live price unavailable").
- Trading calendar (PKT, Asia/Karachi): Mon–Thu close 15:30, Fri close 16:30 (12:00–14:30 pause is not a close). Before the close, today's row is dropped. Target date = h-th weekday after the latest completed session (weekends skipped, **PSX holidays NOT handled** → show "target date assumes no PSX holiday"). Always show the actual calendar date a prediction is for.
- Sidebar pages: **Home, Pooled Strategy, Per Stock Strategy, History, Comparison, Graphs, Get History.** No Forward-test page. No colour signal. No expected-return box (`expected_return_pct` stays `null`). No KSE-100 comparison chart.
- **History page = 1-day predictions only, per_stock strategy only** (that stock's headline model; pooled and 5/10-day are never logged), real outcome beside each. UNCERTAIN and NO_CHANGE rows are **not scored for direction**; any summary shows "scored N of M". Range hit is scored for every row.
- **History page layout [FINAL, Ibbi 2026-11-21]:** a **stock dropdown** at the top (the 20 stocks). Only the chosen stock's rows are shown, **newest target date on top**. Each row: left = PREDICTION (made on date + time PKT, target date, P(UP), label UP/DOWN/UNCERTAIN, 80% range Rs and %), right = REAL OUTCOME (real close, real return %, real label, tick/cross or "not scored", inside/outside range; "pending" until the target day has closed). If the chosen stock has no rows: show **"No prediction history for this stock."** Plus the "Today" box when a row targets today.
- **The app ships with the Mon 16 → Fri 20 Nov replay already in the log for ALL 20 stocks** (100 rows, stage D2), so every stock has history on demo day.
- **Risk level box: DROPPED (Ibbi 2026-11-21)** — no Low/Medium/High anywhere (overrides `docs/interface_spec.md`).
- Trust panel: only for the stock just predicted, on the Per Stock and Pooled pages, for all 4 classifiers (+ majority baseline) and the range (quantile GB + volatility baseline), for 1/5/10 days. Test-block numbers, labelled "past test results, not a promise".
- **Deploy order:** (1) Streamlit app → (2) push to GitHub (repo already exists; commits happen every stage) → Streamlit Community Cloud (stage F) → (3) local Flask `/predict` + HTML → (4) Hugging Face (model card + Space) last. If time runs out, stop where we got to. **Minimum for Monday: stages A → F (including the D2 replay), i.e. a working Streamlit link with History filled. All stages are planned for today (Sat 21 Nov).**

## 4. Build plan — do these stages IN ORDER
Each stage: build → run → paste real output → "Done when" all true → Ibbi's OK.

### Stage A — Environment (≈20 min)
1. Check `python --version`. Ibbi's PC may have Python 3.15 (old `__pycache__` showed `cpython-315`). Deploy targets may not support it. **Make a project venv with Python 3.12** (`py -3.12 -m venv .venv`; if 3.12 is not installed, tell Ibbi to install it from python.org — do not continue on 3.15 without asking).
2. Install: `pandas numpy scikit-learn xgboost joblib psxdata matplotlib streamlit flask huggingface_hub` (psxdata 1.2.0 needs Python ≥ 3.11).
3. Run `python scripts/verify_all.py` and `python scripts/split_data.py` in the venv. Numbers must match section 2 (all PASS; cutoff 2024-05-22; bad rows 85/86/86).
4. Write `requirements.txt` with **exact pinned versions** (`==`) of only what the code imports. Write `.python-version` / note the Python version in the README later. The SAME sklearn, xgboost and numpy versions must be used for training and every deployment (pickles break across versions).
5. **Git setup (do this in stage A, before any other stage):**
   - Remote repo: `https://github.com/ibti-21/PSX-Compass.git` (created by Ibbi; Hamza pushes his files into it first, see `HAMZA_SPLIT`). Ibbi does the GitHub login himself; never ask for or store a password or token.
   - `git init -b main` in `psx_compass`, `git remote add origin https://github.com/ibti-21/PSX-Compass.git`.
   - Check `.gitignore` excludes `.venv/`, `__pycache__/`, `data/replay/`, and `pooled_dataset.csv`.
   - First commit: all current project files, message `Stage A: project setup`. **Commit locally only. Do NOT push** until `HAMZA_SPLIT` says it is allowed.
6. **Commit after EVERY stage** (B, C, D, D2, E, F, G, H, J): one commit per stage, clear message (e.g. `Stage C: final training script`). **Push only as `HAMZA_SPLIT` describes** (nothing is pushed before Hamza's files are on GitHub; after the rebuild and Ibbi's OK, later stages are pushed normally). Stop and tell Ibbi if a push fails; never force-push.
   - Commit message style: first line = stage and what it does. No secrets, no API keys, no personal data.
**Done when:** venv works, both scripts match, `requirements.txt` pinned.

### Stage B — Shared feature code `src/features.py` (≈30 min)
1. MOVE (not copy) the feature and guard functions from `scripts/make_dataset.py` into `src/features.py`: `PKT`, `market_has_closed_today`, `drop_unfinished_today_row`, `prepare_raw`, `rsi`, `build_stock_frame`, the column lists and constants. Keep the code identical.
2. `make_dataset.py` imports them from `src/features.py` (add the repo root to `sys.path` at the top of each script).
3. Add `src/__init__.py`.
4. Regression check: for 2 stocks, rebuild features **in memory** from `data/raw/<SYMBOL>_raw.csv` + `KSE100_raw.csv` with `src/features.py` and compare to `data/features/<SYMBOL>.csv` (all 25 columns, rows up to 2026-11-13). Must be identical (tolerance 1e-9). Do not overwrite the CSVs.
**Done when:** the in-memory rebuild equals the saved CSVs; `verify_all.py` still all PASS.

### Stage C — Final training script `scripts/train_final.py` (≈1.5–2 h incl. run time)
One script, `--mode per_stock|pooled|both` (default both). Reuse `split_data.py` and `analyze_common.py` functions. For each strategy × horizon (1, 5, 10):
**Fit 1 (train only):**
1. `make_split(df, h, cutoff)` → train/test. Classification rows = UP/DOWN only. Pooled: `make_split` returns rows grouped by stock; sort by (date, symbol) before fitting and always use `date_splits` (never `TimeSeriesSplit` on the pooled table — it would leak across the fold boundary).
2. Tune + calibrate the 4 classifiers (`fit_classifier`; pooled SVM with `svm_max_rows=4000`).
3. Out-of-fold validation P(UP) (`oof_classifier`) → validation log loss per stock → **headline model** per stock. Also print the **share of validation rows whose headline P(UP) falls inside 0.48–0.52** (report it; do not change the band).
4. Range: `fit_range_pair` + `oof_range` → validation coverage/width for quantile GB and the volatility baseline → pick the method per horizon by the rule in section 3.
5. Score the TEST block ONCE: per stock — log loss, ROC-AUC, accuracy, precision, recall, F1, Brier, confusion matrix for each classifier + majority baseline (+ same-as-yesterday at 1-day); for 5/10-day also on non-overlapping rows (every h-th row); range coverage + width (+ non-overlapping coverage) for both methods. Averages across 20 stocks with bootstrap 95% CIs.
6. Also save **train-fold vs validation vs test log loss** (for the report's overfitting/underfitting discussion) and the per-stock confusion matrices (error analysis).
7. Apply the **winner rule** (section 3) → `reports/final_comparison.csv` + printed table (same test rows for both strategies — assert it, like `reports/evidence/apply_rule.py`).
**Fit 2 (final fit, v1):**
8. Refit every model with the SAME chosen params on all usable rows up to 2026-11-13 (train + gap + test rows, after the bad-row rule; classification = UP/DOWN rows). No new tuning.
9. Save with `joblib` (compress=3):
   - `models/per_stock/<SYMBOL>.joblib` (20 files) and `models/pooled.joblib`.
   - Each holds a dict: `version: "v1"`, `trained_until: "2026-11-13"`, `cutoff: "2024-05-22"`, `features` (the 9, in order), `dead_zone: 0.003`, `uncertain_band: [0.48, 0.52]`, `random_state: 42`, `library_versions` (python, sklearn, xgboost, numpy, pandas), and `horizons: {1|5|10: {"classifiers": {name: fitted_model}, "headline_model": {SYMBOL: name}, "best_params": {...}, "range": {"method": "quantile_gb"|"vol", "q10": model, "q90": model, "best_params": {...}}}}`, and `trust: {horizon: {SYMBOL: {test metrics as in the JSON trust block}}}`.
10. Print each file's size. **Every file must be < 50 MB** (GitHub limit 100 MB). If RF is too big, tell Ibbi before changing anything.
11. Write `reports/final_metrics_<mode>_h<h>.csv` and a short `reports/final_summary.txt`.
**Sanity checks to paste:** results close to `reports/evidence/compare_test_results.csv` and the 2026-11-16/18 numbers in `PROJECT_HISTORY.md` (1-day best per_stock log loss ≈ 0.690, AUC ≈ 0.54); nothing above the leakage red flag; test rows identical between strategies; no row dated after 2026-11-13 anywhere.
**Done when:** 21 joblib files saved, comparison table printed, sizes OK, Ibbi has seen the numbers.

### Stage D — Prediction engine `src/live.py`, `src/predict.py`, `scripts/daily_batch.py` (≈1.5 h)
- `src/live.py`: `fetch_stock(symbol)` and `fetch_market()` (psxdata, retry once after 5 s, like `make_dataset.fetch`) → `prepare_raw` (sort + today's-row guard) → `build_stock_frame` → full feature frame. `latest_completed_row(frame)`. Raise a clear exception on any failure.
- `src/predict.py` — the ONE function every app calls:
  `predict_stock(symbol: str, now=None) -> dict` returns exactly the JSON shape in section 5.
  1. Validate `symbol` is one of the 20 (else `ValueError`).
  2. Try the live path. On any exception → load `results/<SYMBOL>.json`, set `source: "saved"`, keep its dates, return it. If that file is missing too → raise a clear error.
  3. Load models once (module-level cache). Compute for both strategies, all horizons: P(UP) of the 4 classifiers, headline model + its P(UP), `uncertain`, `models_agree` ("N of 4" leaning the same way as the headline), range in % and Rs (Rs = last_close × (1 + return)), `typical_move_pct` = `vol_10d` × √h × 100, `target_date` (weekday offset).
  4. Context from the same feature frame: trend (`sma20_ratio − 1`, `rsi_14` with zone <30 / 30–70 / >70, `vol_ratio`), past periods 1M/6M/1Y = last 21/126/252 sessions (return, high, low, max drawdown, average daily return), big moves (share of days with |ret_1d| ≥ 3%, share of 5-day windows with |ret_5d| ≥ 5%, full history).
  5. Attach the `trust` block from the model files and the winner from `reports/final_comparison.csv`.
- **No `.fit()` in `src/`.** Pure functions; no Streamlit/Flask imports in `src/`.
- `scripts/daily_batch.py` (run by hand on the laptop after the close; time = OPEN item): for each of the 20 → `predict_stock` → write `results/<SYMBOL>.json` and `results/<SYMBOL>_history.csv` (date, open, high, low, close, last 1 year); append the 1-day per_stock headline prediction to `logs/predictions.csv` (`run_type: live`); fill in outcomes for earlier rows whose target date has now closed. Append-only: never edit a row's prediction side.
- Test: run `daily_batch.py` once → 20 JSON files exist and validate against section 5; run `predict_stock` with the network off (or a forced exception) → returns `source: "saved"`.
**Done when:** both paths work, 20 JSON files written, an example JSON pasted for Ibbi.

### Stage D2 — Mon–Fri replay for ALL 20 stocks (REQUIRED, ≈45 min)
- `scripts/replay.py`: the frozen v1 models (saved in stage C, BEFORE looking at these days) make the 1-day **per_stock** headline prediction for each origin Fri 13 → Thu 19 Nov (targets Mon 16 → Fri 20 Nov), **20 stocks × 5 days = 100 rows**, `run_type: replay`, then fill the real outcomes from the real rows (all 5 days have closed, so nothing stays pending).
- Input row for each origin = that day's own completed row, features built with `src/features.py` from the full history. Data fetched fresh on Ibbi's laptop (PSX is not reachable from a cloud sandbox) and saved in `data/replay/`. Never write it into `data/features/`.
- Write to `logs/predictions.csv`. Check: exactly 100 rows, 5 per stock, no duplicates, every target date 16–20 Nov, `direction_correct` blank for UNCERTAIN / NO_CHANGE rows. Print a per-stock and overall summary ("direction right X of N scored, range hit Y of 100").
- ~100 predictions is a demo, not proof (standard error ≈ 5 points). Say so on the History page in one small line.
**Done when:** the 100 rows exist and Ibbi has seen the summary.

### Stage E — Streamlit app `app/streamlit_app.py` (≈3 h)
- Screens and content: `docs/interface_spec.md` sections 2, 2a, 2e, 2f, 2g (with the overrides in section 3 of this file). Dark theme colours from 2g go in **`.streamlit/config.toml` at the repo root**.
- Pages with `st.navigation` + `st.Page`. Keep screen code in `app/` and ALL logic in `src/` (the screens only read the dict from `predict_stock` and the CSVs in `reports/` and `logs/`). This is what lets Ibbi redesign the look later without touching the ML.
- At the top of `streamlit_app.py`: add the repo root to `sys.path`, build every path from `ROOT = Path(__file__).resolve().parents[1]`. **Relative paths only, never `C:\...`.**
- Cache: models with `st.cache_resource`; predictions per symbol with `st.cache_data(ttl=900)`; KSE100 fetch shared.
- Show the `source` label ("live" / "using saved result from <date>"), the target date, "not a guarantee", and the holiday note.
- Remove every "FAKE DATA" badge — the app now uses real files.
- History page reads `logs/predictions.csv` read-only. **The app code never writes project files** (`results/`, `logs/`, `models/`) — cloud disks are temporary. (psxdata's own internal cache may write to a temp folder; that is fine.) The log is updated on the laptop by `daily_batch.py` / `replay.py` and committed.
- Ask Ibbi (OPEN) which charts go on the Graphs page before building it. Course minimum "at least one explanatory chart" is already met by the per-model P(UP) bars and the price chart.
- Test: `streamlit run app/streamlit_app.py` from the repo root; click through all 7 pages for 3 stocks; force the saved fallback once.
**Done when:** all pages work locally with real data, no errors in the terminal.

### Stage F — Deploy to Streamlit Community Cloud (≈45 min)
The GitHub repo already exists: https://github.com/ibti-21/PSX-Compass.git (private). It is NOT empty: Hamza pushed his data and interface files first (3 commits). Git setup is done in stage A, not here.
1. **Follow `HAMZA_SPLIT` first** (top of this file): fetch, back up, rebuild Ibbi's files on top of Hamza's commits, show Ibbi the commit list, wait for his OK, then a normal push (never force). Then check the repo on GitHub shows all the code and no file > 50 MB (`git ls-files -z | xargs -0 du -h | sort -h | tail`).
2. Streamlit Community Cloud → New app → repo `ibti-21/PSX-Compass`, branch `main`, main file `app/streamlit_app.py`, Advanced settings: Python 3.12. `requirements.txt` at the repo root.
3. Open the deployed URL, test 3 stocks. If the live psxdata fetch fails from the cloud, the saved fallback must show, which is acceptable; note it for the report.
4. Fresh-clone test: clone into an empty folder, new venv, `pip install -r requirements.txt`, run. Must work.
**Done when:** the public URL works and Ibbi has it.

### Stage G — Local Flask app `flask_app/` (≈1 h)
- `flask_app/app.py`: `GET /` → `templates/index.html` (stock dropdown + button); `GET /predict?symbol=FATIMA` → JSON from the SAME `predict_stock`.
- Validation and errors (course requirement): missing/unknown symbol → HTTP 400 `{"error": "..."}`; live fetch failed → saved result with `source: "saved"`; anything else → HTTP 500 `{"error": "..."}`, no crash, no stack trace to the user.
- The HTML page calls `/predict` with `fetch()` and shows the 1/5/10-day P(UP), UNCERTAIN, range, target dates, source label. Plain HTML/CSS, may reuse the theme colours.
- Runs locally only: `python flask_app/app.py` → http://localhost:5000. Not deployed online.
**Done when:** valid symbol works, invalid symbol returns 400, page shows results.

### Stage H — Hugging Face (≈1 h, last)
- **Model repo on the Hub** (course: "upload trained pipeline and model card"): upload `models/` + a `README.md` model card (purpose, data source + dates, 9 inputs, labels/dead zone, split, algorithms, test metrics with baselines, limitations: noisy, no holidays, unadjusted splits, not advice). Use `huggingface_hub.upload_folder` (handles large files).
- **Space:** the Streamlit SDK is deprecated on HF Spaces (since 2025-04-30) → create the Space with **SDK = Docker, Streamlit template**. Space `README.md` YAML: `sdk: docker`, `app_port: 8501`. `Dockerfile`: `python:3.12-slim`, copy the repo, `pip install -r requirements.txt`, run `streamlit run app/streamlit_app.py --server.port 8501 --server.address 0.0.0.0`. Same code and models as GitHub.
**Done when:** the Space URL works and the model page shows the card.

### Stage J — Deliverables (Sunday/Monday)
- `README.md`: what it is, data source + collection dates + licence note (psxdata, public PSX data), how to run every script, how to run each app, deployed URLs, honest results table, limitations.
- `notebooks/` (course deliverable): `01_eda.ipynb` (calls `scripts/eda.py`, shows the 8 plots) and `02_results.ipynb` (loads `reports/final_*` and shows tables). Thin wrappers, no new logic.
- Report 3–4 pages (hard max 4, ceiling 5) and viva notes. **Remind Ibbi to learn log loss with a worked example** (`PROJECT_HISTORY.md` section 11a).

## 5. Data contract — `predict_stock()` output = `results/<SYMBOL>.json`
Same shape as `docs/interface_spec.md` section 3, plus `source` and `generated_at_pkt`. Final field names:
```json
{
  "symbol": "FATIMA",
  "source": "live",                       // "live" or "saved"
  "generated_at_pkt": "2026-11-23T16:45",
  "latest_completed_session": "2026-11-20",
  "last_close": 0.0,
  "live_price": null,                     // display only; filled by the app, may stay null
  "uncertain_band": [0.48, 0.52],
  "headline_strategy": "per_stock",
  "model_version": "v1",
  "trend": {"price_vs_sma20": 0.0, "rsi_14": 0.0, "rsi_zone": "neutral", "volume_vs_normal": 0.0},
  "strategies": {
    "per_stock": {"horizons": {
      "1":  {"target_date": "2026-11-23",
             "p_up": {"logreg": 0.0, "rf": 0.0, "xgb": 0.0, "svm": 0.0},
             "headline_model": "svm", "headline_p_up": 0.0, "uncertain": false, "models_agree": "3 of 4",
             "low_confidence": false,
             "range_method": "quantile_gb",
             "range_pct": {"low": 0.0, "high": 0.0}, "range_rs": {"low": 0.0, "high": 0.0},
             "expected_return_pct": null, "typical_move_pct": 0.0},
      "5":  {"...": "same fields, low_confidence: true"},
      "10": {"...": "same fields, low_confidence: true"}}},
    "pooled": {"horizons": {"...": "same shape"}}
  },
  "past": {"1M": {"return_pct": 0.0, "high": 0.0, "low": 0.0, "max_drawdown_pct": 0.0, "avg_return_pct": 0.0},
           "6M": {"...": "same"}, "1Y": {"...": "same"},
           "big_moves": {"share_days_ge_3pct": 0.0, "share_5d_windows_ge_5pct": 0.0}},
  "trust": {
    "per_stock": {"1": {"classifiers": {"logreg": {"log_loss": 0.0, "roc_auc": 0.0, "accuracy": 0.0,
                                                   "baseline_log_loss": 0.0, "baseline_accuracy": 0.0},
                                        "rf": {}, "xgb": {}, "svm": {}},
                        "range": {"quantile_gb": {"coverage": 0.0, "width": 0.0},
                                  "vol_baseline": {"coverage": 0.0, "width": 0.0}}},
                  "5": {}, "10": {}},
    "pooled": {"...": "same shape"},
    "winner": {"1": {"classifier": "tie", "range": "tie"}, "5": {}, "10": {}}
  }
}
```
- Percent fields are in percent (1.5 = 1.5%). Probabilities are 0–1. Dates ISO `YYYY-MM-DD`.
- `low_confidence` = true for 5 and 10 days. `expected_return_pct` stays `null` (skipped).
- If a field name must change, change it here AND tell Ibbi (the interface spec copies this).
- Price chart data: `results/<SYMBOL>_history.csv` (date, open, high, low, close; last 1 year).

## 6. Prediction log — `logs/predictions.csv` (append-only, 1-day only)
Columns: `made_on_date, made_on_time_pkt, symbol, strategy, horizon, model, p_up, label_shown, range_low, range_high, target_date, run_type, actual_close, actual_return, actual_label, direction_correct, range_hit`
- `strategy` = per_stock, `horizon` = 1, `model` = that stock's headline model, `label_shown` ∈ UP / DOWN / UNCERTAIN, `range_low/high` in Rs.
- `run_type` is set ONCE when the row is written and never changes: `replay` = made after the target day had already closed (the Mon–Fri 16–20 Nov rows); `live` = made by `daily_batch.py` before the target day closed. Filling in the real outcome does NOT change `run_type`; it only fills the `actual_*` columns (the screen shows "pending" until then).
- The deployed app's Predict button does NOT write to the log (cloud disks are temporary). Live rows come only from `daily_batch.py` on the laptop, then git push.
- `direction_correct` blank when `label_shown` = UNCERTAIN or `actual_label` = NO_CHANGE. `range_hit` always filled once the outcome is known.
- Prediction-side columns are never edited after writing; only the `actual_*`, `direction_correct`, `range_hit` columns are filled later.

## 7. Deployment rules (all three must work from the same code)
- One `src/predict.py`, used by Streamlit, Flask and the HF Space. No ML logic in `app/` or `flask_app/`.
- Fresh-clone test before calling any deploy done: clone into a new folder, new venv, `pip install -r requirements.txt`, run. No hidden files from the old `ml\` folder.
- Paths: relative to the repo root only. No secrets, no API keys.
- Same Python (3.12) and pinned library versions everywhere (laptop venv, Streamlit Cloud, Docker).
- Models and `results/` are committed to git (each file < 50 MB). `results/` and `logs/` are refreshed on the laptop and re-pushed; the cloud apps only read them.
- Refresh `results/` with `daily_batch.py` after the Friday 20 Nov data is final and again on Monday morning before the demo, then push.

## 8. Course checklist (from the PDF) → where it is covered
| Requirement | Where |
|---|---|
| ≥ 5,000 rows, ≥ 15 columns, self-collected | 49,150 rows, 25 columns, psxdata (`data/`, `make_dataset.py`) |
| Document source, method, licence, dates; no personal data | README (stage J) |
| EDA: distributions, missing, outliers, correlations, class balance, ≥ 5 plots | `reports/eda_0*.png` (8), `notebooks/01_eda.ipynb` |
| Imputation, scaling, feature engineering, sklearn Pipeline, fit on train only | `classifier_pipeline`, stage C |
| Baseline + ≥ 3 course algorithms | majority + same-as-yesterday; LogReg, RF, XGB, SVM |
| 5-fold CV + GridSearchCV | stage C |
| Metrics, held-out test, over/underfitting, error analysis | stage C outputs → report |
| joblib save, pinned requirements | stage C, stage A |
| Streamlit Cloud (form, probability, ≥ 1 chart) | stages E–F |
| Hugging Face (pipeline + model card + Space) | stage H |
| Local Flask/FastAPI `/predict` + HTML, validation, errors | stage G |
| GitHub repo, notebooks, app code, models, README, report, viva | stages F, J |

## 9. Open items — ASK Ibbi, do not decide
1. Graphs page: which charts (calibration chart, input-importance chart, or none). Ask at the start of stage E.
2. Daily batch time (how soon after the close `daily_batch.py` is run).
3. Trust panel: add a 20-stock average column or not.
4. PSX holiday calendar (not handled; note on screen).
5. Anything not covered by this file or `docs/interface_spec.md`.
Not to be built unless Ibbi asks: decision-tree baseline, ARIMA, 80/20 experiment, expected-return model, colour signal, news, v2 tuning.

## 10. Never do
- Change any [FINAL] item, add models/features/data sources, or use the test block for any choice.
- Put `.fit()` in the app path, or let the app write project files (`results/`, `logs/`, `models/`) on the cloud.
- Overwrite `data/features/` or `data/raw/`.
- Commit or push `hamza_git/`, or any file on the `HAMZA_SPLIT` list, from Ibbi's PC. Force-push at any time.
- Invent numbers, or describe a prediction as certain ("will go up"). No HOLD/BUY/SELL.
- Generate the whole project at once. One stage at a time.
- Edit `docs/PROJECT_HISTORY.md` except to append a dated line to its decision log when Ibbi makes a new decision (also update this file if it changes a rule here).
