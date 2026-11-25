from pathlib import Path
import sys

from flask import Flask, jsonify, request, send_from_directory


ROOT = Path(__file__).resolve().parent
ML_ROOT = ROOT / "Semua-Project" / "used-car-price-prediction-bigdata"
SCRIPT_DIR = ML_ROOT / "script"
sys.path.insert(0, str(SCRIPT_DIR))

from tahap5_prediksi import prediksi_harga_mobil


app = Flask(__name__)


def normalize(value, fallback="missing"):
    if value is None:
        return fallback
    value = str(value).strip().lower()
    return value if value else fallback


def map_cylinders(cc):
    cc = int(cc)
    if cc <= 1000:
        return "3 cylinders"
    if cc <= 1800:
        return "4 cylinders"
    if cc <= 2500:
        return "6 cylinders"
    if cc <= 3500:
        return "6 cylinders"
    return "8 cylinders"


def map_condition(condition, accident, flood):
    if flood == "Ya" or accident == "Ya":
        return "fair"
    return {
        "Sangat Baik": "excellent",
        "Baik": "good",
        "Cukup": "fair",
        "Buruk": "salvage",
    }.get(condition, "good")


def map_body_type(body_type):
    value = normalize(body_type)
    return {
        "mpv": "van",
        "suv": "suv",
        "hatchback": "hatchback",
        "sedan": "sedan",
        "city car": "hatchback",
        "crossover": "crossover",
        "coupe": "coupe",
        "pickup / double cabin": "pickup",
        "van": "van",
    }.get(value, "sedan")


def map_fuel(fuel):
    return {
        "bensin": "gas",
        "diesel": "diesel",
        "hibrida": "hybrid",
        "listrik": "electric",
    }.get(normalize(fuel), "gas")


def map_transmission(transmission):
    return "automatic" if normalize(transmission) == "otomatis" else "manual"


def map_color(color):
    value = normalize(color)
    return {
        "hitam": "black",
        "putih": "white",
        "perak (silver)": "silver",
        "abu-abu (grey)": "grey",
        "merah": "red",
        "biru": "blue",
        "cokelat": "brown",
    }.get(value, "unknown")


@app.route("/")
def index():
    return send_from_directory(ROOT, "index.html")


@app.route("/<path:filename>")
def static_files(filename):
    return send_from_directory(ROOT, filename)


@app.route("/api/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    try:
        year = int(data["year"])
        km = float(data["odometer_km"])
        cc = int(data["engine_cc"])
        buy_price = int(data["buy_price_idr"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Data prediksi tidak lengkap atau tidak valid."}), 400

    if year < 1990 or km < 0 or cc < 0 or buy_price < 0:
        return jsonify({"error": "Nilai numerik prediksi tidak valid."}), 400

    title_status = "salvage" if data.get("flood") == "Ya" else "rebuilt" if data.get("accident") == "Ya" else "clean"
    car = {
        "year": year,
        "odometer": km * 0.621371,
        "manufacturer": normalize(data.get("manufacturer")),
        "model": normalize(data.get("model")),
        "condition": map_condition(data.get("condition"), data.get("accident"), data.get("flood")),
        "transmission": map_transmission(data.get("transmission")),
        "fuel": map_fuel(data.get("fuel")),
        "type": map_body_type(data.get("body_type")),
        "cylinders": map_cylinders(cc),
        "drive": normalize(data.get("drive")),
        "paint_color": map_color(data.get("paint_color")),
        "title_status": title_status,
        "size": "mid-size",
        "price": buy_price / 16000,
    }

    try:
        result = prediksi_harga_mobil(car, varian="craigslist")
        mean_idr = round(float(result["estimasi_usd"]) * 16000)
        low_idr = round(float(result["rentang_bawah_usd"]) * 16000)
        high_idr = round(float(result["rentang_atas_usd"]) * 16000)
    except Exception:
        app.logger.exception("Prediksi tiga model gagal dijalankan.")
        return jsonify({"error": "Model ML gagal dijalankan. Periksa model dan dependensi server."}), 500

    profit = mean_idr - buy_price
    model_predictions_idr = {
        name: round(float(value) * 16000)
        for name, value in result["prediksi_model_usd"].items()
    }
    return jsonify({
        "estimate_idr": mean_idr,
        "low_idr": low_idr,
        "high_idr": high_idr,
        "model_predictions_idr": model_predictions_idr,
        "fast_idr": round(low_idr),
        "fair_idr": mean_idr,
        "maximum_idr": round(high_idr),
        "profit_idr": profit,
        "model": "CatBoost, XGBoost, LightGBM",
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
