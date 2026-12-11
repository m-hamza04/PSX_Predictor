# PSX Predictor: INTERFACE rules and data contract (app/CLAUDE.md)

> Read the root `ml/CLAUDE.md` first (sections 1, 4a, 4b, 8, 8a, 11, 15). It is the single source of truth.
> **This file may be edited only from the interface chat.** The interface chat must NEVER edit the root `CLAUDE.md` and must never change models, features, data or any FINAL decision. If the interface needs something from the models, write it under "Requests to the model chat" at the bottom and tell Ibbi.
> Tags: **[FINAL]** binding · **[PROPOSED]** agreed, confirm · **[OPEN]** ask Ibbi, never decide silently.

## 0. Who and how
- Ibbi's friend builds the interface. Ibbi builds the models in another chat. Both chats are in the Project "ML".
- CT-378 project with a viva: the code must be simple and explainable. Use simple English, short answers, no over-engineering.
- The interface is built FIRST against fake data (section 3). Real models are connected later with Claude Code.

## 1. Hard rules [FINAL, from the course PDF and root CLAUDE.md]
- The app **never retrains**. No `.fit()` anywhere. It only loads saved `joblib` files and calls `predict_proba` / range prediction.
- All deployments use the SAME trained pipeline, no different ML logic per deployment:
  1. Streamlit Community Cloud (input form, prediction with probability, at least one explanatory chart).
  2. Hugging Face Spaces (Gradio or Streamlit).
  3. Local Flask/FastAPI with a `/predict` endpoint and an HTML frontend (input validation, error handling).
  Also a GitHub repository, pinned `requirements.txt`, README.
- Three components stay separate: Prediction Engine, Price Estimation, Decision-Support. No HOLD/INVEST/SELL (dropped 2026-11-16).
- It is an analysis tool, not advice. Never write "will go up". Always show probabilities with a "not a guarantee" note.
- Always show the actual calendar date a prediction is FOR (never just "tomorrow"). Friday evening targets Monday.
- Live price is display only, shown with a timestamp and "delayed snapshot". Never used by a model.

## 2. What the screen shows [content lists FINAL, layout details PROPOSED; root section 8]
- ONE stock picker + ONE **Predict** button. Predict runs BOTH strategies (per_stock and pooled) for that stock from the same latest completed row.
- **Screens [PROPOSED 2026-11-20, from the friend's hand sketches in `app/UI/`, see 2e; updated 2026-11-21]:** sidebar pages **Home, Pooled Strategy, Per Stock Strategy, History, Comparison, Graphs, Get History**. This replaces the earlier "four tabs" idea. The Forward test page was REMOVED on 2026-11-21 (Ibbi): the forward-test results now live in the History page (prediction log with the real outcome beside each row). **per_stock is the headline strategy** (the winner rule gave a tie, root section 10); the Comparison page shows the winner by the pre-set rule, currently "tie", never by one live prediction.
- **FUTURE group (predictions, made by the models) [FINAL, Ibbi 2026-11-19]:**
  1. P(UP)/P(DOWN) for 1, 5, 10 days, the 4 classifiers side by side, one headline model, "N of M models agree", **UNCERTAIN flag when P(UP) is between 48% and 52%** [Ibbi 2026-11-21, replaces the root starting guess 45-55%; shown instead of a verdict, the percentages are always shown too], and the "low confidence" tag on the 5-day and 10-day cards (in addition to UNCERTAIN when it applies).
  2. Price range (80%) in Rs and %: headline for 5 and 10 days, also shown for 1 day. Never one single predicted price.
  3. **Expected (median) return: SKIPPED FOR NOW [Ibbi 2026-11-21].** The box is hidden at every horizon. The JSON field `expected_return_pct` stays in the file and stays `null`. The screen must still handle a number later without an error, but nothing is drawn today.
  4. Typical move size (sigma x sqrt(h)).
- **PAST / PRESENT group (facts from history, NOT predictions, label them "history") [FINAL]:** price chart with high and low with a period selector **1 month / 6 months / 1 year**; period summary (return, high, low, max drawdown); past average return for the period; big-move history (share of days with a move of 3% or more, share of 5-day windows with 5% or more); risk box (Low/Medium/High); latest price and date (last completed session), live price (display only), trend snapshot (price vs 20-day average, RSI zone, volume vs normal). (The trust panel is its own item below, it is NOT a history fact.)
- **Dropped:** stock vs KSE-100 comparison, HOLD/INVEST/SELL, colour signal (for now), any forecast-style "expected return" that is not the model-backed one above. No news, no fundamentals.
- **Charts [OPEN, the interface chat and Ibbi's friend decide, and the interface chat must REMIND them to decide it]:** which extra charts to show besides the price chart, for example a calibration chart (does "60% UP" really mean about 60%) or an input-importance bar chart (which of the 9 inputs matter). Course minimum: at least one explanatory chart.
- **History page = the prediction log [FINAL content, Ibbi 2026-11-21].** ONE row per prediction with the REAL OUTCOME BESIDE it, same form on both sides. **1-DAY predictions only**: the 5-day and 10-day predictions are shown live on the other pages but are never logged. Source: `logs/predictions.csv`.
  - Prediction side: date and time (PKT) it was made, target date, P(UP) and label (UP / DOWN / UNCERTAIN), 80% range in Rs and %.
  - Outcome side: real close, real return %, real label (UP / DOWN / NO_CHANGE), a tick or cross for direction (NO_CHANGE is NOT scored), and inside / outside the range.
  - A row whose target date has not closed yet shows "pending" and fills in later. Every row is marked `replay` or `live`. The first 100 rows (20 stocks x 5 days) are the Monday to Friday replay, 16 to 20 Nov. The page shows the rows of the chosen stock.
  - Plus a **"Today" box**: the prediction made earlier for today, "pending" until the close.
  - [OPEN, asked of Ibbi / the model chat] (a) how a tick or cross is scored when the label shown was UNCERTAIN (my reading: not scored, same as NO_CHANGE); (b) which strategy and model the rows use (my reading: the per_stock headline model, the log has a `strategy` column).
- **Trust panel [FINAL content, Ibbi 2026-11-21].** Shown ONLY for the stock just predicted (after the Predict button), on the **Per Stock** and **Pooled** pages, for ALL models of that page, for 1, 5 and 10 days. It shows exam (test block) numbers: classifiers (Logistic Regression, Random Forest, XGBoost, SVM) = log loss, ROC-AUC, accuracy, with the always-majority baseline beside them; range (quantile Gradient Boosting) = coverage against 80% and width, with the volatility baseline beside them. A 20-stock average column is **proposed, not decided [OPEN]**. These are history numbers, not a promise.

## 2a. Plain-words glossary (use these meanings in the screen text)
- **Typical move size:** how much this stock usually moves over that many days. Formula (no model): sigma = `vol_10d` (the spread of the last 10 daily returns); typical move over h days = sigma x sqrt(h). Example with sigma = 1.5%: 1 day = 1.5%, 5 days = 1.5 x 2.24 = 3.4%, 10 days = 1.5 x 3.16 = 4.7%. It is a size-of-move guide from recent history, NOT a prediction of direction. Label it "typical move (from recent volatility)".
- **80% price range:** a band built so that, in past tests, about 8 times out of 10 the real price landed inside it (the model chat reports how often it really held). About 2 times out of 10 the price lands outside. Never a single price.
- **P(UP) / P(DOWN):** the model's probability, not a promise. Near 50% means it has no real lean. **UNCERTAIN** is shown when P(UP) is between 48% and 52%.
- **N of M models agree:** how many of the 4 classifiers lean the same way.
- **Expected (median) return:** skipped for now (2026-11-21), nothing is shown. Meaning if it returns: the middle guess of the return over that horizon.
- **Risk level (Low / Medium / High):** today's volatility compared with this stock's own history.
- **Big-move history:** share of past days where the stock moved 3% or more, and share of past 5-day windows that moved 5% or more. History only.
- **Max drawdown:** the biggest fall from a peak to a later low inside the chosen period.
- **replay / live:** `replay` = predicted after the fact (the day was already over); `live` = predicted before the day closed.

## 2b. The 20 stocks (fake data must cover all 20)
| Sector | Stocks |
|---|---|
| Commercial Banks | MCB, MEBL, UBL |
| Cement | DGKC, FCCL, LUCK |
| Fertilizer | EFERT, FATIMA, FFC |
| Oil & Gas Exploration | OGDC, POL |
| Refinery | ATRL, PRL |
| Oil & Gas Marketing | APL, PSO |
| Power Generation | HUBC |
| Steel | ISL, MUGHAL |
| Automobile | HCAR, INDU |

## 2c. What exists today and what does not (everything on screen is FAKE until the models are saved)
| Part | State on 2026-11-21 (as told by Ibbi) |
|---|---|
| UP/DOWN models and price range, BOTH strategies (per_stock and pooled), 1/5/10 days | trained and evaluated as an overview. NOT yet saved as joblib files. The final training script and the saved files come in stage 8 |
| winner rule per_stock vs pooled | gave a tie, so per_stock is the headline strategy |
| expected (median) return model | skipped for now, hidden, JSON field stays `null` |
| `results/<SYMBOL>.json`, `results/<SYMBOL>_history.csv` | do NOT exist yet (fake versions are made by the interface chat) |
| prediction log `logs/predictions.csv` (1-day only) | does NOT exist yet. The Mon to Fri 16-20 Nov replay (first 100 rows) is planned. Fake rows for now |

## 2d. Time rule the screen must respect (root section 4a)
- The prediction is always from the LAST COMPLETED session. PSX closes Mon-Thu 15:30 and Friday 16:30 (PKT). Before that, the newest row is unfinished and is not used.
- Always show the date the prediction is FOR. Friday evening targets Monday. PSX holidays are not handled yet, so show a small note "target date assumes no PSX holiday".
- Numbers can change after the close when the new row is final. That is normal, not a bug.

## 2e. Screen map from the friend's sketches [PROPOSED 2026-11-20, confirm with Ibbi and the friend]
Source: 7 hand-drawn pages in `app/UI/` (read-only reference photos). The sidebar (opened with a toggle) lists the pages. Content of every page stays the FINAL content list in section 2; only the arrangement changed.
- **Home** (app name on the sketch: "PSX Compass" [OPEN, name not confirmed]):
  - A strip of stock buttons with the current (delayed) price on each; on hover the full company name shows. The sketch calls it a "slide show".
  - A price chart with period buttons (1M / 6M / 1Y), next to a box with the selected stock and its live price, and the **Predict** button under it.
  - A "Per Stock" section (the HEADLINE strategy): algorithm buttons (Log Reg, RF, SVM, XGB) and three cards: 1 day, 5 day, 10 day. Cards follow section 2 (UNCERTAIN 48-52%, "low confidence" on 5 and 10 day).
  - A "Pooled" section: an algorithm dropdown and the same three cards.
- **Pooled Strategy page** and **Per Stock Strategy page** (same layout; the pooled sketch says "same as" per stock): the stock name, a **Classifier** (UP/DOWN) / **Regressor** (price prediction) switch, and for the classifier one UP/DOWN bar per algorithm (4 bars). Regressor view: the 80% price range box. Horizon buttons 1 / 5 / 10 day (added by the interface chat, the sketch is silent). Under the content: the **trust panel** (section 2), shown only for the stock just predicted.
- **Comparison:** Pooled on the left, Per stock on the right. Classification part: stock + Algo 1 to 4 with predictions. Regressor part below: stock + algorithm ranges. A winner table per horizon by the pre-set rule (root section 10): currently **"tie"** at every horizon, so per_stock stays the headline. Never a made-up winner, never decided by one live prediction.
- **History** [FINAL content 2026-11-21]: the prediction log with the real outcome beside each row, plus the "Today" box (section 2). **Get History** [FINAL content 2026-11-21]: the stock's past: price chart with high and low, period buttons 1M / 6M / 1Y, period summary (return, high, low, max drawdown, past average return), big-move history, risk box, trend snapshot. Everything on it is a fact from history, labelled "history", never a prediction.
- **Graphs:** the extra explanatory charts. Which charts is still [OPEN] (section 6a).
- Streamlit limits to tell the friend: the "slide show" strip becomes a plain row of buttons (a moving strip needs custom HTML, not worth it for now); hover names use the button's help tooltip; sidebar pages use Streamlit's page navigation; the page look is set by a dark theme in `.streamlit/config.toml` plus a little CSS.

## 2f. Visual theme [PROPOSED 2026-11-20, from the reference image the friend supplied]
- Dark teal/black background, rounded cards with a thin darker border, small grey labels, big numbers.
- Colours: green = UP / positive, red = DOWN / negative, orange = averages and warnings (for example UNCERTAIN, the 20-day average line), grey-teal for neutral text. These are model-side meanings only: no buy/sell colour signal (dropped, section 2).
- Charts: line chart (green) with the 20-day average (orange) and volume bars; no candlesticks (the data supports them, but not needed yet [OPEN]).
- Not copied from the reference image: market indices (KSE 100, KMI 30...), Top gainers / losers, sector tiles, news. They are not in the content list and have no data source.
- Keep it Streamlit-feasible: columns, metrics, bordered containers, native charts, small CSS. Theme colours go in `.streamlit/config.toml`.
- The FAKE DATA badge stays visible on every screen during development.

## 2g. Design preview file [PROPOSED 2026-11-21, picture only]
- File: `app/psx_compass_dark_preview.html` (same folder as this file, no extra folder). Open it in any browser. It shows the 7 screens (Home, Pooled Strategy, Per Stock Strategy, History, Comparison, Graphs, Get History) as a clickable picture. Updated 2026-11-21 (no Forward test, new History / Get History, trust panel, no expected return, UNCERTAIN 48-52%, Comparison shows "tie"). The fake scenario is Monday 23 Nov 2026 11:00 PKT, last completed session Fri 20 Nov.
- It is a DESIGN REFERENCE only. All numbers are FAKE. It is not the app and must not be deployed. Streamlit cannot import it; the real app copies its look and layout.
- Exact colours: page #05100d, frame #08120f, sidebar #0a1714, card #0e1c19, border #1f332e, text #e6efec, muted #8aa39c, green #2ee6a0 (UP, positive), orange #f0a53c (averages, warnings, UNCERTAIN), red #ff5a4e (DOWN, negative).
- Layout per screen: Home = stock button strip, price chart (1M/6M/1Y) + selected stock and live price (delayed) + Predict button, then Per Stock cards (headline strategy, 1/5/10 day) with algo buttons, then Pooled cards with algo dropdown. Pooled / Per Stock = stock selector, Classifier/Regressor switch, 1/5/10 buttons, trust panel under the content (only after Predict, for that stock). Comparison = Pooled left, Per stock right, winner table (tie), test-metrics table. History = Today box + prediction log table (prediction side and real-outcome side, replay/live marks). Get History = chart with high and low, 1M/6M/1Y, summary cards, big-move box, risk box, trend snapshot. Graphs = candidate charts (calibration, input importance), still to decide.
- If this file and the text above disagree, the text in this md wins; fix the HTML later.

## 3. Data contract [PROPOSED, mock only until the models are saved]
The interface reads ONLY these. Build against a fake file with the same shape.
- `results/<SYMBOL>.json` (one per stock, written once per trading day after the close):
```json
{
  "symbol": "FATIMA",
  "latest_completed_session": "2026-11-13",
  "last_close": 0.0,
  "uncertain_band": [0.48, 0.52],
  "headline_strategy": "per_stock",
  "risk_level": "Medium",
  "trend": {"price_vs_sma20": 0.0, "rsi_14": 0.0, "volume_vs_normal": 0.0},
  "strategies": {
    "per_stock": {
      "horizons": {
        "1":  {"target_date": "2026-11-16",
               "p_up": {"logreg": 0.0, "rf": 0.0, "xgb": 0.0, "svm": 0.0},
               "headline_model": "svm", "uncertain": false, "models_agree": "3 of 4",
               "range_pct": {"low": 0.0, "high": 0.0}, "range_rs": {"low": 0.0, "high": 0.0},
               "expected_return_pct": null, "typical_move_pct": 0.0},
        "5":  {"...": "same fields"},
        "10": {"...": "same fields"}
      }
    },
    "pooled": {"horizons": {"...": "same shape as per_stock"}}
  },
  "past": {"1M": {"return_pct": 0.0, "high": 0.0, "low": 0.0, "max_drawdown_pct": 0.0, "avg_return_pct": 0.0},
           "6M": {"...": "same"}, "1Y": {"...": "same"},
           "big_moves": {"share_days_ge_3pct": 0.0, "share_5d_windows_ge_5pct": 0.0}},
  "trust": {
    "per_stock": {"1": {"classifiers": {"logreg": {"log_loss": 0.0, "roc_auc": 0.0, "accuracy": 0.0,
                                                   "baseline_log_loss": 0.0, "baseline_accuracy": 0.0},
                                        "rf": {"...": "same fields"}, "xgb": {"...": "same fields"}, "svm": {"...": "same fields"}},
                        "range": {"quantile_gb": {"coverage": 0.0, "width": 0.0,
                                                  "baseline_coverage": 0.0, "baseline_width": 0.0}}},
                  "5": {"...": "same shape"}, "10": {"...": "same shape"}},
    "pooled": {"1": {"...": "same shape as per_stock"}, "5": {"...": "same"}, "10": {"...": "same"}},
    "winner": {"1": {"classifier": "tie", "range": "tie"}, "5": {"...": "same"}, "10": {"...": "same"}}
  }
}
```
- **Trust block [PROPOSED 2026-11-21, field names are a draft until the models are saved]:** per strategy, per horizon, per model. Classifiers: `log_loss`, `roc_auc`, `accuracy`, `baseline_log_loss`, `baseline_accuracy` (baseline = always-majority). Range: `coverage`, `width`, `baseline_coverage`, `baseline_width` (baseline = volatility range). These are the exam (test block) numbers for THIS stock. An optional 20-stock average (same fields) is proposed, not decided.
- Field names and values here are a draft. The model chat will freeze the real file; any change is announced in the root `CLAUDE.md` and copied here.
- Price chart data: `results/<SYMBOL>_history.csv` with columns date, open, high, low, close (last 1 year of completed sessions), fake data for now.
- `expected_return_pct` stays `null` for now (the expected-return model is skipped, 2026-11-21). The screen draws no box for it at any horizon.
- Prediction history log: `logs/predictions.csv`, append-only, **1-day predictions only** (5-day and 10-day are shown live, never logged). The History page needs these columns: `made_on_date`, `made_on_time_pkt`, `symbol`, `strategy` (per_stock / pooled), `horizon` (always 1), `model`, `P(UP)`, `label_shown` (UP / DOWN / UNCERTAIN), `range_low`, `range_high` (Rs, the % is computed), `target_date`, `run_type` (`replay` / `live`), then filled in later: `actual_close`, `actual_return`, `actual_label` (UP / DOWN / NO_CHANGE), `direction_correct` (blank for NO_CHANGE), `range_hit`. Root section 4b still lists horizons 1/5/10 and `colour_shown`; see 6.

## 4. Tool choice [FINAL, decided by Ibbi 2026-11-19 night: Streamlit DIRECTLY, no Figma/HTML mockup]
- The course needs the app DEPLOYED on Streamlit Community Cloud and Hugging Face, plus a Flask/FastAPI + HTML version. So the design must be buildable in Streamlit first (Streamlit styling is limited: columns, tabs, metrics, charts, custom CSS only in small amounts).
- No Figma/HTML mockup step (Ibbi's decision). Keep the design Streamlit-feasible (no custom widgets Streamlit cannot draw). The Flask/FastAPI HTML page is built second with the same JSON shape.
- **Design tools [updated 2026-11-20]:** the Streamlit app is built DIRECTLY in code (a design tool's output is a picture or canvas, Streamlit cannot import it). Claude Design is optional and only for making the Flask/FastAPI HTML page look nice (step 2 below). It is NOT used for the Streamlit app. Layout sketches made in Canva or as inline previews are pictures for discussion only (reference for the friend and the report); they never replace the code build and must never delay it.
- Order: (1) Streamlit app against the fake JSON, (2) Flask/FastAPI /predict + HTML page using the same JSON shape, (3) real models connected later with Claude Code. The Hugging Face Space reuses the Streamlit or Gradio code.

## 4a. Deployability checklist (so it deploys on Streamlit Community Cloud easily) [derived from the FINAL deployment requirement]
- Streamlit Community Cloud deploys from a GitHub repository. Keep one clear entry file (for example `app/streamlit_app.py`) and say its path in the README.
- A pinned `requirements.txt` (exact versions) with ONLY the packages the app really imports. Pin the same scikit-learn and xgboost versions the models were saved with (the model chat will give them).
- Only RELATIVE paths (for example `results/FATIMA.json`), never `C:\Users\...`. The app must run from a fresh clone of the repo.
- No secrets, no API keys, no `.fit()`, no training code in the app. Load models and JSON once (use Streamlit caching), not on every click.
- Keep every file well under GitHub's 100 MB per-file limit. The saved models go in `models/` and the daily JSON in `results/`, both inside the repo.
- The live price (`psxdata.quote()`) needs the internet and can fail: wrap it in try/except and show "live price unavailable" instead of crashing.
- The same loading code is reused by the Hugging Face Space and by the Flask/FastAPI app, so keep the loading and the screen code in separate functions.
- Before calling the Streamlit step finished: run it once from a clean folder with only `requirements.txt` installed.

## 5. Not allowed for the interface chat
- Editing root `CLAUDE.md`, models, scripts in `scripts/`, data files, or `models/`.
- Retraining, tuning, or adding any ML logic. Adding news or other data sources.
- Inventing numbers. Fake data must be clearly labelled FAKE on screen during development.

## 6. Requests to the model chat (interface chat writes here)
- (none blocking, nothing is blocked)
- Please align root section 4b / 8 / 13 (the interface chat cannot edit them): log is 1-day only, `colour_shown` is gone (colour signal dropped), `run_type` column needed, UNCERTAIN band is 48-52%, pages are sidebar pages without Forward test, `expected_return_pct` stays null. Question for Ibbi / the model chat: how is direction scored when the label shown was UNCERTAIN, and which strategy / model do the History rows use?
- Conditional, ONLY if the friend and Ibbi choose these charts (see 6a): (a) calibration chart needs, per strategy and horizon, binned predicted P(UP) against the real share of UP days on the TEST set; (b) input-importance chart needs one importance value per each of the 9 inputs, per model. Do not build anything for these until they are chosen.

## 6a. Decisions the interface chat MUST raise with Ibbi and his friend (do not forget)
- Which extra charts to show (calibration chart, input-importance chart, others). Ask before the first build is called finished. The sketches now have a Graphs page waiting for them. REMINDER given to Ibbi and the friend on 2026-11-20: still not decided.
- Confirm the screen map in 2e: the app name "PSX Compass" (History / Get History meaning and the 1M button are settled by Ibbi's 2026-11-21 message; Forward test was removed).
- Confirm the dark theme (2f) and which Home sections show which algorithm cards.
- Exact JSON field names, once the model chat saves the real files.

## 6b. Working copies and hand-off [PROPOSED]
- Ibbi's friend works from his own copy of the files. The root `CLAUDE.md` copy in his folder is READ-ONLY reference and may be older than Ibbi's. When Ibbi sends a new root file, replace it.
- The friend's chat edits only `app/` (this file and the app code). Ibbi's chat never edits `app/`. That keeps the two sides from clashing.
- What is shared is the data contract (section 3). If the real JSON fields change, the model chat writes it in the root `CLAUDE.md` and Ibbi copies it here.
- Better than zip files: one GitHub repository (the course needs one anyway). Friend works in `app/` on his own branch, Ibbi on a `models` branch, then merge.

## 7. Interface decisions log
- 2026-11-19: file created by the model chat from root CLAUDE.md sections 1, 4a, 4b, 8, 8a, 11 and the PDF deployment section. Everything above is a starting point; the interface chat updates it as decisions are made.
- 2026-11-19 (night): Ibbi decided: Streamlit directly (section 4), 4th tab Forward test, colour signal dropped for now. (Analysis panel scope was settled later the same night, see next line.)
- 2026-11-19 (late night): content list FINAL (future group, past group, periods 1M/6M/1Y, KSE-100 comparison dropped, expected return optional by data). Charts left open for this chat to raise.
- 2026-11-19 (late night): added glossary (2a), the 20 stocks (2b), what exists vs not built (2c), time rule (2d) and working-copy rules (6b) after Ibbi's review.
- 2026-11-19 (late night): added the deployability checklist (4a) and the Claude Design note (section 4, PROPOSED).
- 2026-11-20: the interface chat summarised its understanding (8 bullets) and proposed a first layout (sidebar + 4 tabs). The friend then supplied hand-drawn sketches (`app/UI/`, 7 photos) and a dark dashboard reference image.
- 2026-11-20: made an editable layout sketch in Canva (picture only, for discussion) and an inline dark-theme clickable preview of all 8 screens. Both use FAKE numbers. Nothing is built in code yet.
- 2026-11-20: updated this file: screens are now sidebar pages from the friend's sketches (section 2, new 2e), dark theme noted (new 2f), section 4 design-tool note changed from PROPOSED to the final wording (Streamlit directly in code; Claude Design optional, only for the Flask/FastAPI HTML page), conditional chart requests added (section 6), open confirmations added (6a). No FINAL content decision was changed. Still waiting for approval before any code.
- 2026-11-21: added section 2g and `app/psx_compass_dark_preview.html` (dark design reference, fake data, picture only). Still waiting for Ibbi and the friend to confirm the OPEN items in 6a and the dark theme before code step 1.
- 2026-11-21 (aligned with Ibbi's root decisions of 2026-11-21, as told to the interface chat; the root copy in the Project still reads 2026-11-19, so the root wording could not be checked): (1) Forward test page removed everywhere (pages, 2c, 2e, 6a, preview); 7 pages remain. (2) History page = 1-day prediction log with the real outcome beside each row, replay/live marks, Today box; 5-day and 10-day never logged. (3) Get History = the stock's past (chart, 1M/6M/1Y, summary, big moves, risk, trend), labelled history. (4) Trust panel added for the stock just predicted, on Per Stock and Pooled pages, all models, 1/5/10 day, exam numbers with baselines; 20-stock average proposed. (5) Expected (median) return skipped, hidden, JSON stays null. (6) UNCERTAIN = P(UP) 48-52%; 5- and 10-day cards also "low confidence". (7) per_stock is the headline strategy; Comparison shows the winner by the pre-set rule, currently "tie". (8) 2c now says both strategies are trained and evaluated as an overview, not saved as joblib; saving comes in stage 8. (9) Section 3: `uncertain_band`, `headline_strategy`, trust block field names (draft), log columns. (10) HTML preview rebuilt to match (fake scenario Mon 23 Nov 2026 11:00 PKT). Kept unchanged: sidebar pages, dark theme (2f, 2g), charts still OPEN, app name still OPEN.
