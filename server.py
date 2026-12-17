from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import sys

from catboost import Pool
from flask import Flask, Response, jsonify, make_response, redirect, request, send_from_directory
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
ML_ROOT = ROOT / "Semua-Project" / "used-car-price-prediction-bigdata"
SCRIPT_DIR = ML_ROOT / "script"
STATIC_DATA_DIR = ROOT / "static" / "data"
sys.path.insert(0, str(SCRIPT_DIR))

import config
from tahap5_prediksi import _muat_artifacts_final, matriks_final, muat_model, prediksi_harga_mobil


app = Flask(__name__)
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0


def normalize(value, fallback="missing"):
    if value is None:
        return fallback
    value = str(value).strip().lower()
    return value if value else fallback


def map_cylinders(cc, custom_cylinders=None):
    if custom_cylinders and custom_cylinders not in ("auto", "missing", ""):
        c = str(custom_cylinders).strip().lower()
        if "cyl" in c:
            return c
        if c in ["3", "4", "5", "6", "8", "10", "12"]:
            return f"{c} cylinders"

    try:
        cc = int(cc)
    except (TypeError, ValueError):
        return "4 cylinders"

    if cc <= 1000:
        return "3 cylinders"
    if cc <= 2500:
        return "4 cylinders"
    if cc <= 3500:
        return "6 cylinders"
    return "8 cylinders"


def map_drive(drive):
    val = normalize(drive)
    if "fwd" in val:
        return "fwd"
    if "rwd" in val:
        return "rwd"
    if "4wd" in val or "awd" in val:
        return "4wd"
    return "fwd"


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
        "crossover": "suv",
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


def _build_car_dict(data):
    year = int(data["year"])
    km = float(data["odometer_km"])
    cc = int(data.get("engine_cc", 1500))
    buy_price = int(data.get("buy_price_idr", 0))
    title_status = (
        "salvage"
        if data.get("flood") == "Ya"
        else "rebuilt"
        if data.get("accident") == "Ya"
        else "clean"
    )
    return {
        "year": year,
        "odometer": km / config.MILE_TO_KM,
        "manufacturer": normalize(data.get("manufacturer")),
        "model": normalize(data.get("model")),
        "condition": map_condition(data.get("condition"), data.get("accident"), data.get("flood")),
        "transmission": map_transmission(data.get("transmission")),
        "fuel": map_fuel(data.get("fuel")),
        "type": map_body_type(data.get("body_type")),
        "cylinders": map_cylinders(cc, data.get("cylinders")),
        "drive": map_drive(data.get("drive")),
        "paint_color": map_color(data.get("paint_color")),
        "title_status": title_status,
        "size": "mid-size",
        "price": buy_price / config.USD_TO_IDR if buy_price > 0 else None,
    }, buy_price


def _cache_key(prefix, payload):
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=True)
    return f"{prefix}:{hashlib.sha256(raw.encode('utf-8')).hexdigest()}"


@lru_cache(maxsize=256)
def _cached_predict_core(car_key_json):
    car = json.loads(car_key_json)
    # Satu varian "final" (protokol LAPORAN_AKHIR): konsensus median 3 model
    # + rentang nominal 80% XGBoost terkalibrasi.
    return {"final": prediksi_harga_mobil(car, varian="final")}


@lru_cache(maxsize=256)
def _cached_resale_core(car_key_json, km_per_year):
    car = json.loads(car_key_json)
    cbm_mean, model_xgb, model_lgb, xgb_q10, xgb_q90 = muat_model("final")
    artifacts = _muat_artifacts_final()
    if artifacts is None:
        raise FileNotFoundError("preprocessor_artifacts.json model final tidak ditemukan")
    cal = (artifacts.get("calibrasi") or {}).get("XGBoost", {})

    base_year = int(car["year"])
    base_odo_miles = float(car["odometer"])
    delta_miles = float(km_per_year) / config.MILE_TO_KM

    rows = []
    for n in range(4):
        c = dict(car)
        c["year"] = max(1990, base_year - n)
        c["odometer"] = max(100.0, base_odo_miles + n * delta_miles)
        rows.append(c)

    df_batch = pd.DataFrame(rows)
    X_batch = matriks_final(df_batch, artifacts)
    p_cb = cbm_mean.predict(X_batch)
    p_xg = model_xgb.predict(X_batch)
    p_lg = model_lgb.predict(X_batch)
    p_mean = np.median(np.vstack([p_cb, p_xg, p_lg]), axis=0)
    p_q10 = xgb_q10.predict(X_batch)
    p_q90 = xgb_q90.predict(X_batch)
    if cal.get("keputusan") == "terapkan":
        p_q10 = p_q10 + float(cal.get("delta_q10", 0.0))
        p_q90 = p_q90 + float(cal.get("delta_q90", 0.0))

    est_0 = max(1.0, float(p_mean[0]))
    lo_0 = max(1.0, float(min(p_q10[0], p_q90[0])))
    hi_0 = max(est_0, float(max(p_q10[0], p_q90[0])))

    def _fit_decay_slope(vals, anchor_v, min_decay=-0.015):
        # Regresi log-linear terjangkar di t=0: ln(y_t / y_0) = b * t
        num = sum(t * float(np.log(max(1.0, float(v)) / anchor_v)) for t, v in enumerate(vals))
        den = sum(t * t for t in range(len(vals)))  # 0 + 1 + 4 + 9 = 14
        b = num / max(1.0, float(den))
        return min(b, min_decay)

    b_est = _fit_decay_slope(p_mean, est_0, min_decay=-0.015)
    raw_lo = [min(p_q10[i], p_q90[i]) for i in range(4)]
    raw_hi = [max(p_q10[i], p_q90[i]) for i in range(4)]
    b_lo = _fit_decay_slope(raw_lo, lo_0, min_decay=-0.01)
    b_hi = _fit_decay_slope(raw_hi, hi_0, min_decay=-0.01)

    points = []
    for n in range(4):
        est_u = est_0 if n == 0 else est_0 * float(np.exp(b_est * n))
        lo_u = lo_0 if n == 0 else min(est_u * 0.96, lo_0 * float(np.exp(b_lo * n)))
        hi_u = hi_0 if n == 0 else max(est_u * 1.04, hi_0 * float(np.exp(b_hi * n)))
        # Pastikan menurun monoton terhadap titik sebelumnya
        if n > 0:
            est_u = min(est_u, points[-1]["estimate_usd"] * 0.985)
            lo_u = min(lo_u, points[-1]["low_usd"] * 0.985, est_u * 0.96)
            hi_u = min(hi_u, points[-1]["high_usd"] * 0.985)
            hi_u = max(hi_u, est_u * 1.04)

        sim_miles = base_odo_miles + n * delta_miles
        loss_pct = round((1.0 - est_u / est_0) * 100.0, 1) if n > 0 else 0.0
        points.append({
            "offset_year": n,
            "simulated_odo_miles": round(sim_miles, 1),
            "simulated_odo_km": round(sim_miles * config.MILE_TO_KM),
            "estimate_usd": round(est_u, 2),
            "low_usd": round(lo_u, 2),
            "high_usd": round(hi_u, 2),
            "estimate_idr": round(est_u * config.USD_TO_IDR),
            "low_idr": round(lo_u * config.USD_TO_IDR),
            "high_idr": round(hi_u * config.USD_TO_IDR),
            "cumulative_loss_pct": loss_pct,
        })
    return points


@lru_cache(maxsize=256)
def _cached_explain_core(car_key_json, active_adv_tuple=()):
    car = json.loads(car_key_json)
    cbm_mean, _, _, _, _ = muat_model("final")
    artifacts = _muat_artifacts_final()
    if artifacts is None:
        raise FileNotFoundError("preprocessor_artifacts.json model final tidak ditemukan")

    df_single = pd.DataFrame([car])
    X = matriks_final(df_single, artifacts)
    # SHAP pada matriks encoded 77 kolom (CatBoost final memakai fitur numerik
    # + target/frequency encoding, tanpa kolom kategori mentah). API CatBoost
    # tetap mewajibkan data berupa Pool meski tanpa cat_features.
    shap_row = cbm_mean.get_feature_importance(Pool(X), type="ShapValues")[0]
    feat_names = list(artifacts["feature_names"])
    contrib = dict(zip(feat_names, [float(v) for v in shap_row[:-1]]))
    base_usd = float(shap_row[-1])
    pred_usd = float(shap_row.sum())

    km_val = round(float(car["odometer"]) * config.MILE_TO_KM)
    km_str = f"{km_val:,}".replace(",", ".")
    active_adv = set(active_adv_tuple)

    def kolom_prefiks(prefix):
        return [c for c in feat_names if c.startswith(prefix)]

    # Faktor dasar yang selalu diisi pengguna
    user_groups = [
        ("brand_model", f"{car['manufacturer'].title()} {car['model'].title()}",
         ["manufacturer_te", "manufacturer_freq", "model_te", "model_freq",
          "brand_model_te", "brand_model_freq"]),
        ("year", f"Tahun {car['year']}", ["year", "vehicle_age"]),
        ("odometer", f"Jarak {km_str} km", ["odometer", "log_odometer", "miles_per_year"]),
    ]
    # Faktor lanjutan hanya ditampilkan bila user mengisi opsi lanjutan
    adv_candidates = [
        ("transmission", "Transmisi", f"Transmisi {car['transmission'].title()}", kolom_prefiks("transmission__")),
        ("drive", "Penggerak", f"Penggerak {car['drive'].upper()}", kolom_prefiks("drive__")),
        ("body_type", "Tipe bodi", f"Bodi {car['type'].upper()}", kolom_prefiks("type__")),
        ("fuel", "Bahan bakar", f"Bahan bakar {car['fuel'].title()}", kolom_prefiks("fuel__")),
        ("cylinders", "Silinder", f"Mesin {car['cylinders']}", kolom_prefiks("cylinders__")),
        ("paint_color", "Warna", f"Warna {car['paint_color']}", kolom_prefiks("paint_color__")),
    ]
    for key, _, label_val, cols in adv_candidates:
        if key in active_adv:
            user_groups.append((key, label_val, cols))

    used_cols = set()
    user_steps = []
    other_usd = 0.0
    for _, label_val, cols in user_groups:
        used_cols.update(cols)
        val_usd = sum(contrib.get(c, 0.0) for c in cols)
        # Sembunyikan faktor di bawah 1% harga (gabung ke batang penutup)
        if abs(val_usd) < 0.01 * max(pred_usd, 1.0):
            other_usd += val_usd
            continue
        user_steps.append({
            "label": label_val,
            "impact_usd": round(val_usd, 2),
            "impact_idr": round(val_usd * config.USD_TO_IDR),
            "direction": "up" if val_usd >= 0 else "down",
        })

    # Semua kolom otomatis yang tidak diisi user masuk ke batang gabungan
    auto_cols = [c for c in feat_names if c not in used_cols]
    auto_usd = sum(contrib.get(c, 0.0) for c in auto_cols) + other_usd
    has_auto = len(auto_cols) > 0
    closing_label = "Data lain yang diisi otomatis" if has_auto else "Faktor lain"

    # Urutkan faktor penaik dan penurun terbesar
    user_steps.sort(key=lambda x: abs(x["impact_usd"]), reverse=True)

    return {
        "base_usd": round(base_usd, 2),
        "base_idr": round(base_usd * config.USD_TO_IDR),
        "pred_usd": round(pred_usd, 2),
        "pred_idr": round(pred_usd * config.USD_TO_IDR),
        "steps": user_steps,
        "closing": {
            "label": closing_label,
            "impact_usd": round(auto_usd, 2),
            "impact_idr": round(auto_usd * config.USD_TO_IDR),
            "direction": "up" if auto_usd >= 0 else "down",
        },
        "has_auto": has_auto,
    }


def _rupiah(nilai):
    return f"Rp {int(round(nilai)):,}".replace(",", ".")


def _referensi_km():
    meta_file = STATIC_DATA_DIR / "meta.json"
    if not meta_file.exists():
        return None
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        miles = float(meta.get("median_odo_miles") or 0)
    except (json.JSONDecodeError, OSError, TypeError, ValueError):
        return None
    return round(miles * config.MILE_TO_KM) if miles > 0 else None


def _harga_konsensus_usd(car_dict):
    cl = _cached_predict_core(json.dumps(car_dict, sort_keys=True))["final"]
    vals = [float(v) for v in cl["prediksi_model_usd"].values() if v is not None]
    if not vals:
        raise ValueError("Ketiga model tidak menghasilkan estimasi.")
    return float(np.median(vals))


def _susun_dampak_faktor(data, car, base_usd, ref_km):
    # Konterfaktual: prediksi ulang dengan satu faktor dinetralkan, selisihnya = dampak faktor itu.
    rate = config.USD_TO_IDR
    rows = []
    flood = data.get("flood") == "Ya"
    accident = data.get("accident") == "Ya"

    def catat(faktor, cf_car=None, keterangan_tanpa=None):
        if cf_car is not None:
            cf_usd = _harga_konsensus_usd(cf_car)
            delta_usd = base_usd - cf_usd
            dampak_idr = round(delta_usd * rate)
            dampak_pct = round(delta_usd / max(base_usd, 1.0) * 100.0, 1)
            keterangan = f"{keterangan_tanpa}, estimasi menjadi {_rupiah(cf_usd * rate)}"
            berlaku = True
        else:
            dampak_idr, dampak_pct = 0, 0.0
            keterangan = keterangan_tanpa or "Tidak berlaku untuk kendaraan ini"
            berlaku = False
        rows.append({
            "faktor": faktor,
            "dampak_idr": dampak_idr,
            "dampak_pct": dampak_pct,
            "berlaku": berlaku,
            "keterangan": keterangan,
        })

    if flood:
        cf, _ = _build_car_dict({**data, "flood": "Tidak"})
        catat("Riwayat banjir", cf, "Tanpa riwayat banjir")
    else:
        catat("Riwayat banjir", None, "Tidak ada riwayat banjir pada kendaraan ini")

    if accident:
        cf, _ = _build_car_dict({**data, "accident": "Tidak"})
        catat("Riwayat kecelakaan", cf, "Tanpa riwayat kecelakaan")
    else:
        catat("Riwayat kecelakaan", None, "Tidak ada riwayat kecelakaan pada kendaraan ini")

    if ref_km:
        cf = dict(car)
        cf["odometer"] = ref_km / config.MILE_TO_KM
        km_str = f"{ref_km:,}".replace(",", ".")
        catat("Jarak tempuh", cf, f"Jika jarak tempuh disetarakan ke median data ({km_str} km)")
    else:
        catat("Jarak tempuh", None, "Referensi jarak tempuh median data tidak tersedia")

    if flood or accident:
        catat("Kondisi mobil", None, "Terhitung dalam dampak riwayat banjir atau kecelakaan")
    elif car.get("condition") != "good":
        cf = dict(car)
        cf["condition"] = "good"
        catat("Kondisi mobil", cf, "Jika kondisi disetarakan ke Baik")
    else:
        catat("Kondisi mobil", None, "Kondisi Baik, sesuai baseline data")

    return rows


@app.route("/")
def index():
    return send_from_directory(ROOT, "index.html")


@app.route("/dashboard")
def legacy_dashboard_redirect():
    return redirect("/#wawasan-pasar", code=301)


@app.route("/static/data/<path:filename>")
def static_data(filename):
    target = STATIC_DATA_DIR / filename
    if not target.exists() or not target.is_file():
        return jsonify({"error": "File agregat tidak ditemukan."}), 404
    raw = target.read_bytes()
    etag = hashlib.md5(raw).hexdigest()
    if request.headers.get("If-None-Match") == etag:
        return Response(status=304)

    accepts_gzip = "gzip" in request.headers.get("Accept-Encoding", "").lower()
    if accepts_gzip:
        body = gzip.compress(raw, compresslevel=6)
        resp = make_response(body)
        resp.headers["Content-Encoding"] = "gzip"
    else:
        resp = make_response(raw)

    resp.headers["Content-Type"] = "application/json; charset=utf-8"
    resp.headers["Cache-Control"] = "no-cache, must-revalidate"
    resp.headers["ETag"] = etag
    resp.headers["Vary"] = "Accept-Encoding"
    return resp


@app.route("/<path:filename>")
def static_files(filename):
    return send_from_directory(ROOT, filename)


@app.route("/api/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/api/meta")
def api_meta():
    meta_file = STATIC_DATA_DIR / "meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8")) if meta_file.exists() else {}
    meta["usd_to_idr"] = int(config.USD_TO_IDR)
    meta["mile_to_km"] = float(config.MILE_TO_KM)
    return jsonify(meta)


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    try:
        year = int(data["year"])
        km = float(data["odometer_km"])
        cc = int(data.get("engine_cc", 1500))
        buy_price = int(data["buy_price_idr"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Data prediksi tidak lengkap atau tidak valid."}), 400

    if year < 1990 or km < 0 or cc < 0 or buy_price < 0:
        return jsonify({"error": "Nilai numerik prediksi tidak valid."}), 400

    car, _ = _build_car_dict(data)
    try:
        fin = _cached_predict_core(json.dumps(car, sort_keys=True))["final"]
        vals_3m = [float(v) for v in fin["prediksi_model_usd"].values() if v is not None]
        if not vals_3m:
            raise ValueError("Ketiga model tidak menghasilkan estimasi.")
        ref_km = _referensi_km()
        dampak = _susun_dampak_faktor(data, car, float(np.median(vals_3m)), ref_km)
    except Exception:
        app.logger.exception("Prediksi model gagal dijalankan.")
        return jsonify({"error": "Model ML gagal dijalankan. Periksa model dan dependensi server."}), 500

    rate = config.USD_TO_IDR
    cons_low_idr = round(min(vals_3m) * rate)
    cons_mid_idr = round(float(np.median(vals_3m)) * rate)
    cons_high_idr = round(max(vals_3m) * rate)
    spread_idr = cons_high_idr - cons_low_idr
    disagreement_pct = round(spread_idr / max(cons_mid_idr, 1) * 100.0, 1)
    kurang_pasti = disagreement_pct >= 15.0

    model_predictions_idr = {
        name: round(float(value) * rate)
        for name, value in fin["prediksi_model_usd"].items()
        if value is not None
    }

    profit_idr = cons_mid_idr - buy_price
    profit_pct = round(profit_idr / buy_price * 100.0, 1) if buy_price > 0 else None
    span = cons_high_idr - cons_low_idr
    buy_position_pct = (
        round(min(100.0, max(0.0, (buy_price - cons_low_idr) / span * 100.0)), 1)
        if span > 0
        else 50.0
    )

    if buy_price < cons_low_idr:
        status_code = "DI_BAWAH_RENTANG"
        verdict = "Harga di bawah batas bawah rentang 3 model. Peluang tawar murah, periksa kondisi fisik dan kelengkapan dokumen."
    elif buy_price > cons_high_idr:
        status_code = "DI_ATAS_RENTANG"
        verdict = "Harga di atas batas atas rentang 3 model. Cenderung kemahalan, layak ditawar ulang."
    else:
        status_code = "WAJAR"
        verdict = "Harga berada dalam rentang kesepakatan XGBoost, CatBoost, dan LightGBM."

    return jsonify({
        "consensus_low_idr": cons_low_idr,
        "consensus_mid_idr": cons_mid_idr,
        "consensus_high_idr": cons_high_idr,
        "spread_idr": spread_idr,
        "disagreement_pct": disagreement_pct,
        "perkiraan_kurang_pasti": kurang_pasti,
        "model_predictions_idr": model_predictions_idr,
        "bigdata": {
            "estimate_idr": round(float(fin["estimasi_usd"]) * rate),
            "low_idr": round(float(fin["rentang_bawah_usd"]) * rate),
            "high_idr": round(float(fin["rentang_atas_usd"]) * rate),
        },
        "estimate_usd": round(float(fin["estimasi_usd"]), 2),
        "low_usd": round(float(fin["rentang_bawah_usd"]), 2),
        "high_usd": round(float(fin["rentang_atas_usd"]), 2),
        "buy_price_idr": buy_price,
        "profit_idr": profit_idr,
        "profit_pct": profit_pct,
        "buy_position_pct": buy_position_pct,
        "dampak_faktor": dampak,
        "ref_odo_km": ref_km,
        "status_code": status_code,
        "verdict": verdict,
        "model": "Konsensus XGBoost, CatBoost, LightGBM (median) + rentang XGBoost terkalibrasi",
    })


@app.route("/api/resale", methods=["POST"])
def api_resale():
    data = request.get_json(silent=True) or {}
    try:
        year = int(data["year"])
        km = float(data["odometer_km"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Data kendaraan tidak lengkap."}), 400

    age_now = max(1, 2026 - year)
    default_km_yr = min(30000, max(5000, round(km / age_now / 1000) * 1000)) if km > 0 else 15000
    km_per_year = float(data.get("km_per_year", default_km_yr))
    car, _ = _build_car_dict(data)
    points = _cached_resale_core(json.dumps(car, sort_keys=True), round(km_per_year))
    return jsonify({
        "km_per_year": round(km_per_year),
        "smoothed": True,
        "points": points,
    })


@app.route("/api/explain", methods=["POST"])
def api_explain():
    data = request.get_json(silent=True) or {}
    try:
        int(data["year"])
        float(data["odometer_km"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "Data kendaraan tidak lengkap."}), 400

    active_adv = tuple(sorted(str(x) for x in (data.get("active_adv") or [])))
    car, _ = _build_car_dict(data)
    explanation = _cached_explain_core(json.dumps(car, sort_keys=True), active_adv)
    return jsonify(explanation)


if __name__ == "__main__":
    # Muat model sekali saat startup agar respons API instan
    muat_model("final")
    app.run(host="127.0.0.1", port=5000, debug=False)
