"""PSX Compass - local Flask app (Stage G).

GET /                       -> the HTML page (stock dropdown + Predict button)
GET /predict?symbol=FATIMA  -> JSON from src.predict.predict_stock (the SAME function the Streamlit app uses)

No ML logic here: this file only checks the input, calls predict_stock and turns errors into HTTP codes.
Run from the repo root:  python flask_app/app.py   then open http://localhost:5000
"""
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).resolve().parents[1]         # repo root (relative to this file, never C:\...)
sys.path.insert(0, str(ROOT))                      # so "from src..." works when run as a script

from src.predict import STRATEGIES, SYMBOLS, predict_stock     # noqa: E402  (import after the sys.path line)

app = Flask(__name__)                              # templates/ next to this file is found automatically
app.json.sort_keys = False                         # keep the JSON fields in the data-contract order


@app.get("/")
def index():
    """The page: the 20 stocks go into the dropdown."""
    return render_template("index.html", symbols=SYMBOLS)


@app.get("/predict")
def predict():
    """Validate the input (never trust the browser alone), then return predict_stock's dict as JSON.
    The JSON always holds BOTH strategies; `strategy` only says which one the page shows first."""
    symbol = request.args.get("symbol", "").strip().upper()   # " fatima " -> "FATIMA"
    strategy = request.args.get("strategy", "per_stock").strip().lower()
    if not symbol:
        return jsonify(error="Please enter a stock symbol. Example: /predict?symbol=FATIMA"), 400
    if symbol not in SYMBOLS:
        return jsonify(error=f"{symbol} is not one of the 20 PSX stocks in this project. "
                             f"Valid symbols: {', '.join(SYMBOLS)}"), 400
    if strategy not in STRATEGIES:
        return jsonify(error=f"Unknown strategy '{strategy}'. Use per_stock or pooled."), 400
    try:
        result = predict_stock(symbol)             # live first; saved result if the live path fails
    except Exception as e:                         # live failed AND no saved file, or anything unexpected
        print(f"[flask] predict failed for {symbol}: {e!r}", file=sys.stderr)   # details stay in the terminal
        return jsonify(error=f"Prediction failed and no saved result is available for {symbol}."), 500
    return jsonify(result)


if __name__ == "__main__":
    # debug=False: errors never show a stack trace in the browser. Local only (127.0.0.1).
    app.run(host="127.0.0.1", port=5000, debug=False)
