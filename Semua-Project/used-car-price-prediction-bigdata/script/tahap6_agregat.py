import json
import time
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, Pool

import config
from tahap2_fitur import FITUR_KATEGORI_BIGDATA, susun_fitur_bigdata, tambah_fitur_catboost
from tahap5_prediksi import _muat_metadata_bigdata, muat_model, prediksi_harga_mobil


def bangun_semua_agregat():
    t0 = time.time()
    out_dir = config.AKAR.parent.parent / "static" / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = str(config.DATA_BIGDATA).replace("\\", "/")

    print("=" * 80)
    print("TAHAP 6: PRA-AGREGASI STATIS DASHBOARD AIRIRA (DUCKDB + PARTIAL DEPENDENCE)")
    print(f"Sumber Parquet : {parquet_path}")
    print(f"Folder Output  : {out_dir}")
    print("=" * 80)

    con = duckdb.connect()

    # 1. Meta statistik dataset & metrik model
    stats = con.execute(f"""
        SELECT
            COUNT(*) AS total_rows,
            SUM(CASE WHEN sumber_data = 'craigslist' THEN 1 ELSE 0 END) AS n_craigslist,
            SUM(CASE WHEN sumber_data = 'illinois_dealer' THEN 1 ELSE 0 END) AS n_illinois,
            MIN(year) AS min_year,
            MAX(year) AS max_year,
            MEDIAN(price) AS median_price_usd,
            MEDIAN(odometer) AS median_odo_miles
        FROM read_parquet('{parquet_path}')
    """).fetchone()

    total_rows, n_cl, n_il, min_year, max_year, med_price, med_odo = stats
    snapshot_year = int(max_year)

    meta_bd = {}
    meta_bd_path = config.MODEL_BD_DIR / "metrik_model.json"
    if meta_bd_path.exists():
        meta_bd = json.loads(meta_bd_path.read_text(encoding="utf-8"))

    # 2. M2: Grid Budget (price bin x age band) + ringkasan type & transmission
    print("\n[1/4] Menghitung grid budget (M2)...")
    bin_edges = list(range(1000, 45001, 2500)) + list(range(50000, 95001, 5000))
    # Buat query SQL CASE untuk bin harga
    case_bin = "CASE\n"
    for i in range(len(bin_edges) - 1):
        lo, hi = bin_edges[i], bin_edges[i + 1]
        op = "<=" if i == len(bin_edges) - 2 else "<"
        case_bin += f"        WHEN price >= {lo} AND price {op} {hi} THEN {i}\n"
    case_bin += "        ELSE -1 END"

    age_sql = f"""
        CASE
            WHEN ({snapshot_year} - year) <= 3 THEN '0-3'
            WHEN ({snapshot_year} - year) <= 6 THEN '4-6'
            WHEN ({snapshot_year} - year) <= 10 THEN '7-10'
            ELSE '>10'
        END
    """

    rows_grid = con.execute(f"""
        WITH base AS (
            SELECT
                {case_bin} AS bin_idx,
                {age_sql} AS age_band,
                price,
                year,
                odometer,
                type,
                transmission
            FROM read_parquet('{parquet_path}')
        )
        SELECT
            bin_idx,
            age_band,
            COUNT(*) AS n,
            QUANTILE_CONT(odometer, 0.25) AS p25_odo,
            MEDIAN(odometer) AS p50_odo,
            QUANTILE_CONT(odometer, 0.75) AS p75_odo,
            MEDIAN(year) AS p50_year
        FROM base
        WHERE bin_idx >= 0
        GROUP BY 1, 2
        ORDER BY 1, 2
    """).fetchall()

    rows_type = con.execute(f"""
        WITH base AS (
            SELECT {case_bin} AS bin_idx, type, COUNT(*) AS n
            FROM read_parquet('{parquet_path}')
            GROUP BY 1, 2
        )
        SELECT bin_idx, type, n FROM base WHERE bin_idx >= 0 ORDER BY bin_idx, n DESC
    """).fetchall()

    rows_trans = con.execute(f"""
        WITH base AS (
            SELECT {case_bin} AS bin_idx, transmission, COUNT(*) AS n
            FROM read_parquet('{parquet_path}')
            GROUP BY 1, 2
        )
        SELECT bin_idx, transmission, n FROM base WHERE bin_idx >= 0 ORDER BY bin_idx, n DESC
    """).fetchall()

    bins_meta = [
        {"idx": i, "min_usd": bin_edges[i], "max_usd": bin_edges[i + 1]}
        for i in range(len(bin_edges) - 1)
    ]
    grid_cells = [
        {
            "bin_idx": int(r[0]),
            "age_band": r[1],
            "n": int(r[2]),
            "p25_odo": round(float(r[3]), 0) if r[3] is not None else None,
            "p50_odo": round(float(r[4]), 0) if r[4] is not None else None,
            "p75_odo": round(float(r[5]), 0) if r[5] is not None else None,
            "p50_year": int(round(float(r[6]))) if r[6] is not None else None,
            "limited": int(r[2]) < 30,
        }
        for r in rows_grid
    ]
    type_by_bin = {}
    for b_idx, t_name, cnt in rows_type:
        type_by_bin.setdefault(str(int(b_idx)), []).append({"type": t_name, "n": int(cnt)})
    trans_by_bin = {}
    for b_idx, tr_name, cnt in rows_trans:
        trans_by_bin.setdefault(str(int(b_idx)), []).append({"transmission": tr_name, "n": int(cnt)})

    budget_payload = {
        "snapshot_year": snapshot_year,
        "age_bands": ["0-3", "4-6", "7-10", ">10"],
        "bins": bins_meta,
        "cells": grid_cells,
        "type_by_bin": type_by_bin,
        "trans_by_bin": trans_by_bin,
    }
    (out_dir / "budget_grid.json").write_text(json.dumps(budget_payload), encoding="utf-8")

    # 3. Bab 2: Kurva Penyusutan & Efek Kilometer (data AS)
    print("[2/4] Menghitung kurva penyusutan & partial dependence km (Bab 2)...")
    top_brands = [
        r[0]
        for r in con.execute(f"""
            SELECT manufacturer, COUNT(*) AS n
            FROM read_parquet('{parquet_path}')
            WHERE manufacturer NOT IN ('missing', 'unknown', 'other', '')
            GROUP BY 1
            ORDER BY n DESC
            LIMIT 25
        """).fetchall()
    ]

    min_curve_year = snapshot_year - 20
    age_overall = con.execute(f"""
        SELECT
            year,
            COUNT(*) AS n,
            QUANTILE_CONT(price, 0.25) AS p25,
            MEDIAN(price) AS p50,
            QUANTILE_CONT(price, 0.75) AS p75
        FROM read_parquet('{parquet_path}')
        WHERE year BETWEEN {min_curve_year} AND {snapshot_year}
        GROUP BY 1
        HAVING COUNT(*) >= 30
        ORDER BY 1 DESC
    """).fetchall()

    brand_placeholders = ",".join([f"'{b.replace(chr(39), chr(39)*2)}'" for b in top_brands])
    age_by_brand_rows = con.execute(f"""
        SELECT
            manufacturer,
            year,
            COUNT(*) AS n,
            QUANTILE_CONT(price, 0.25) AS p25,
            MEDIAN(price) AS p50,
            QUANTILE_CONT(price, 0.75) AS p75
        FROM read_parquet('{parquet_path}')
        WHERE manufacturer IN ({brand_placeholders})
          AND year BETWEEN {min_curve_year} AND {snapshot_year}
        GROUP BY 1, 2
        HAVING COUNT(*) >= 30
        ORDER BY 1, 2 DESC
    """).fetchall()

    def _pava_non_increasing(vals):
        # Pool Adjacent Violators Algorithm untuk menjaga urutan tidak naik (dari terbaru ke terlama)
        blocks = [[float(v), 1] for v in vals]
        i = 0
        while i < len(blocks) - 1:
            avg_cur = blocks[i][0] / blocks[i][1]
            avg_nxt = blocks[i + 1][0] / blocks[i + 1][1]
            if avg_cur < avg_nxt:
                blocks[i] = [blocks[i][0] + blocks[i + 1][0], blocks[i][1] + blocks[i + 1][1]]
                blocks.pop(i + 1)
                if i > 0:
                    i -= 1
            else:
                i += 1
        out = []
        for s, w in blocks:
            out.extend([s / w] * w)
        return out

    def normalize_age_series(rows, brand_filter=None):
        if not rows or len(rows) < 2:
            return [], None
        # Basis 100% = median gabungan 2 tahun produksi terbaru yang n >= 30
        y1, y2 = int(rows[0][0]), int(rows[1][0])
        where_mfg = ""
        if brand_filter:
            esc = brand_filter.replace("'", "''")
            where_mfg = f"AND manufacturer = '{esc}'"
        base_p50 = con.execute(f"""
            SELECT MEDIAN(price)
            FROM read_parquet('{parquet_path}')
            WHERE year IN ({y1}, {y2}) {where_mfg}
        """).fetchone()[0]
        base_p50 = float(base_p50) if base_p50 and float(base_p50) > 0 else float(rows[0][3])

        raw_p25 = [min(100.0, max(0.0, float(r[2]) / base_p50 * 100.0)) for r in rows]
        raw_p50 = [min(100.0, max(0.0, float(r[3]) / base_p50 * 100.0)) for r in rows]
        raw_p75 = [min(100.0, max(0.0, float(r[4]) / base_p50 * 100.0)) for r in rows]

        iso_p50 = [min(100.0, v) for v in _pava_non_increasing(raw_p50)]
        iso_p25 = [min(iso_p50[i], v) for i, v in enumerate(_pava_non_increasing(raw_p25))]
        iso_p75 = [min(100.0, max(iso_p50[i], v)) for i, v in enumerate(_pava_non_increasing(raw_p75))]

        out = []
        for idx_i, (yr, n, _, _, _) in enumerate(rows):
            out.append({
                "year": int(yr),
                "n": int(n),
                "idx_p25": round(iso_p25[idx_i], 1),
                "idx_p50": round(iso_p50[idx_i], 1),
                "idx_p75": round(iso_p75[idx_i], 1),
            })

        target_yr = int(rows[0][0]) - 3
        row_3y = next((p for p in out if p["year"] <= target_yr), out[-1])
        drop_3yr = round(100.0 - row_3y["idx_p50"], 1)
        return out, drop_3yr

    all_curve, drop_3yr_all = normalize_age_series(age_overall)
    brand_curves = {"all": all_curve} if all_curve else {}
    grouped_brand = {}
    for mfg, yr, n, p25, p50, p75 in age_by_brand_rows:
        grouped_brand.setdefault(mfg, []).append((yr, n, p25, p50, p75))
    for mfg in top_brands:
        if mfg in grouped_brand and len(grouped_brand[mfg]) >= 5:
            curve, _ = normalize_age_series(grouped_brand[mfg], brand_filter=mfg)
            if curve:
                brand_curves[mfg] = curve

    # Efek km dengan grid km presisi agar nilai slider selalu identik dengan teks
    cbm = CatBoostRegressor()
    cbm.load_model(str(config.MODEL_BD_DIR / "catboost_mean.cbm"))
    med_bd = meta_bd.get("medians", {"year": 2015.0, "odometer": 57004.5})
    km_grid = [20000, 40000, 60000, 80000, 100000, 120000, 140000, 160000, 180000, 200000, 240000, 280000, 320000]
    seg_types = ["all", "sedan", "suv", "truck", "pickup", "hatchback", "van"]
    km_effect = {}

    for seg in seg_types:
        where_seg = "" if seg == "all" else f"AND type = '{seg}'"
        df_sample = con.execute(f"""
            SELECT year, odometer, cylinders, fuel, transmission, drive, type, paint_color, manufacturer, model
            FROM read_parquet('{parquet_path}')
            WHERE odometer IS NOT NULL {where_seg}
            USING SAMPLE 1200 ROWS (reservoir, 42)
        """).df()
        if len(df_sample) < 30:
            continue
        base_x = susun_fitur_bigdata(df_sample, median_train=med_bd, sertakan_flag_hilang=True)
        base_x["odometer_missing"] = 0.0
        means = []
        for km_val in km_grid:
            x_tmp = base_x.copy()
            x_tmp["odometer"] = float(km_val) / config.MILE_TO_KM
            x_tmp_cb = tambah_fitur_catboost(x_tmp)
            preds = cbm.predict(x_tmp_cb)
            means.append(float(np.mean(preds)))
        base_mean = means[0] if means[0] > 0 else 1.0
        raw_idx = [min(100.0, max(0.0, m / base_mean * 100.0)) for m in means]
        iso_idx = _pava_non_increasing(raw_idx)
        span_10k_km = (km_grid[-1] - km_grid[0]) / 10000.0
        pct_drop_per_10k_km = round(max(0.0, iso_idx[0] - iso_idx[-1]) / span_10k_km, 1)
        km_effect[seg] = {
            "n_sample": int(len(df_sample)),
            "pct_drop_per_10k_km": pct_drop_per_10k_km,
            "points": [
                {
                    "km": int(kv),
                    "idx": round(float(idx_v), 1),
                }
                for kv, idx_v in zip(km_grid, iso_idx)
            ],
        }

    dep_payload = {
        "snapshot_year": snapshot_year,
        "min_year": int(all_curve[-1]["year"]) if all_curve else min_curve_year,
        "max_year": int(all_curve[0]["year"]) if all_curve else snapshot_year,
        "drop_3yr_pct": drop_3yr_all,
        "brands": [b for b in top_brands if b in brand_curves],
        "age_curves": brand_curves,
        "km_effect": km_effect,
    }
    (out_dir / "depreciation.json").write_text(json.dumps(dep_payload), encoding="utf-8")

    # 4. Bab 3: Perorangan vs Dealer (kombinasi merek x model x tahun dengan n >= 30 di kedua sumber)
    print("[3/4] Menghitung selisih Perorangan vs Dealer (Bab 3)...")
    matched_rows = con.execute(f"""
        WITH agg AS (
            SELECT
                manufacturer,
                model,
                year,
                SUM(CASE WHEN sumber_data = 'craigslist' THEN 1 ELSE 0 END) AS n_cl,
                SUM(CASE WHEN sumber_data = 'illinois_dealer' THEN 1 ELSE 0 END) AS n_il,
                MEDIAN(CASE WHEN sumber_data = 'craigslist' THEN price END) AS med_cl,
                MEDIAN(CASE WHEN sumber_data = 'illinois_dealer' THEN price END) AS med_il
            FROM read_parquet('{parquet_path}')
            GROUP BY 1, 2, 3
        )
        SELECT
            manufacturer,
            model,
            year,
            n_cl,
            n_il,
            med_cl,
            med_il,
            med_il / med_cl AS ratio
        FROM agg
        WHERE n_cl >= 30 AND n_il >= 30 AND med_cl > 0
    """).df()

    if len(matched_rows) > 0:
        overall_ratio = float(matched_rows["ratio"].median())
        overall_pct = round((overall_ratio - 1.0) * 100.0, 1)
        by_mfg = (
            matched_rows.groupby("manufacturer", as_index=False)
            .agg(
                n_cells=("ratio", "count"),
                n_cl=("n_cl", "sum"),
                n_il=("n_il", "sum"),
                med_ratio=("ratio", "median"),
            )
        )
        by_mfg["pct_diff"] = ((by_mfg["med_ratio"] - 1.0) * 100.0).round(1)
        by_mfg = by_mfg.sort_values("n_cells", ascending=False).head(8).sort_values("pct_diff", ascending=False)
        brands_m6 = [
            {
                "manufacturer": row["manufacturer"],
                "n_cells": int(row["n_cells"]),
                "pct_diff": float(row["pct_diff"]),
            }
            for _, row in by_mfg.iterrows()
        ]
        m6_payload = {
            "available": True,
            "n_cells": int(len(matched_rows)),
            "n_cl_total": int(matched_rows["n_cl"].sum()),
            "n_il_total": int(matched_rows["n_il"].sum()),
            "overall_pct_diff": overall_pct,
            "brands": brands_m6,
        }
    else:
        m6_payload = {"available": False, "n_cells": 0}

    (out_dir / "dealer_vs_c2c.json").write_text(json.dumps(m6_payload), encoding="utf-8")

    # 5. Prakomputasi contoh bawaan Bab 3 (#cek-iklan) agar langsung tampil tanpa memanggil API
    print("[4/4] Menghitung contoh bawaan Toyota Camry 2019 (default_check.json)...")
    default_car = {
        "year": 2019,
        "odometer": 105000.0 / config.MILE_TO_KM,
        "manufacturer": "toyota",
        "model": "camry",
        "condition": "good",
        "transmission": "automatic",
        "fuel": "gas",
        "type": "sedan",
        "cylinders": "4 cylinders",
        "drive": "fwd",
        "paint_color": "unknown",
        "title_status": "clean",
        "size": "mid-size",
        "price": 296000000.0 / config.USD_TO_IDR,
    }
    bd_def = prediksi_harga_mobil(default_car, varian="bigdata")
    cl_def = prediksi_harga_mobil(default_car, varian="craigslist")
    vals_3m = list(cl_def["prediksi_model_usd"].values())
    med_3m = float(np.median(vals_3m)) if vals_3m else float(bd_def["estimasi_usd"])
    dis_pct = round((max(vals_3m) - min(vals_3m)) / max(med_3m, 1.0) * 100.0, 1) if vals_3m else 0.0

    cb_mean, cb_q10, cb_q90 = muat_model("bigdata")
    meta_inf = _muat_metadata_bigdata()
    medians_inf = meta_inf.get("medians")
    pakai_flag_inf = bool(meta_inf.get("pakai_flag_missing", False))
    pakai_turunan_inf = bool(meta_inf.get("catboost_pakai_turunan", False))

    df_single = pd.DataFrame([default_car])
    X_single = susun_fitur_bigdata(df_single, median_train=medians_inf, sertakan_flag_hilang=pakai_flag_inf)
    if pakai_turunan_inf:
        X_single = tambah_fitur_catboost(X_single)
    cats_inf = list(FITUR_KATEGORI_BIGDATA) + (["brand_model"] if pakai_turunan_inf else [])
    shap_row = cb_mean.get_feature_importance(Pool(X_single, cat_features=cats_inf), type="ShapValues")[0]
    feat_names = list(X_single.columns)
    contrib = dict(zip(feat_names, [float(v) for v in shap_row[:-1]]))
    base_usd = float(shap_row[-1])
    pred_usd = float(shap_row.sum())

    user_groups = [
        ("Toyota Camry", ["manufacturer", "model", "brand_model"]),
        ("Tahun 2019", ["year", "vehicle_age"]),
        ("Jarak 105.000 km", ["odometer", "log_odometer", "miles_per_year", "odometer_missing"]),
    ]
    used_cols = set()
    user_steps = []
    other_usd = 0.0
    for lbl, cols in user_groups:
        used_cols.update(cols)
        val_u = sum(contrib.get(c, 0.0) for c in cols)
        if abs(val_u) < 0.01 * max(pred_usd, 1.0):
            other_usd += val_u
        else:
            user_steps.append({
                "label": lbl,
                "impact_usd": round(val_u, 2),
                "impact_idr": round(val_u * config.USD_TO_IDR),
                "direction": "up" if val_u >= 0 else "down",
            })
    auto_cols = [c for c in feat_names if c not in used_cols]
    auto_usd = sum(contrib.get(c, 0.0) for c in auto_cols) + other_usd
    user_steps.sort(key=lambda x: abs(x["impact_usd"]), reverse=True)

    # Resale 4 titik dengan kurva peluruhan eksponensial (regresi log-linear)
    km_per_year_def = 15000.0
    delta_miles = km_per_year_def / config.MILE_TO_KM
    rows_r = [
        dict(default_car, year=default_car["year"] - n, odometer=default_car["odometer"] + n * delta_miles)
        for n in range(4)
    ]
    X_r = susun_fitur_bigdata(pd.DataFrame(rows_r), median_train=medians_inf, sertakan_flag_hilang=pakai_flag_inf)
    if pakai_turunan_inf:
        X_r = tambah_fitur_catboost(X_r)
    p_m = cb_mean.predict(X_r)
    p_lo = cb_q10.predict(X_r)
    p_hi = cb_q90.predict(X_r)
    est_0 = max(1.0, float(p_m[0]))
    lo_0 = max(1.0, float(min(p_lo[0], p_hi[0])))
    hi_0 = max(est_0, float(max(p_lo[0], p_hi[0])))

    def _fit_decay(vals, anch, mdec=-0.015):
        num = sum(t * float(np.log(max(1.0, float(v)) / anch)) for t, v in enumerate(vals))
        return min(num / 14.0, mdec)

    b_e = _fit_decay(p_m, est_0, -0.015)
    b_l = _fit_decay([min(p_lo[i], p_hi[i]) for i in range(4)], lo_0, -0.01)
    b_h = _fit_decay([max(p_lo[i], p_hi[i]) for i in range(4)], hi_0, -0.01)
    resale_pts = []
    for n in range(4):
        eu = est_0 if n == 0 else est_0 * float(np.exp(b_e * n))
        lu = lo_0 if n == 0 else min(eu * 0.96, lo_0 * float(np.exp(b_l * n)))
        hu = hi_0 if n == 0 else max(eu * 1.04, hi_0 * float(np.exp(b_h * n)))
        if n > 0:
            eu = min(eu, resale_pts[-1]["estimate_usd"] * 0.985)
            lu = min(lu, resale_pts[-1]["low_usd"] * 0.985, eu * 0.96)
            hu = max(min(hu, resale_pts[-1]["high_usd"] * 0.985), eu * 1.04)
        sm = default_car["odometer"] + n * delta_miles
        resale_pts.append({
            "offset_year": n,
            "simulated_odo_miles": round(sm, 1),
            "simulated_odo_km": round(sm * config.MILE_TO_KM),
            "estimate_usd": round(eu, 2),
            "low_usd": round(lu, 2),
            "high_usd": round(hu, 2),
            "estimate_idr": round(eu * config.USD_TO_IDR),
            "low_idr": round(lu * config.USD_TO_IDR),
            "high_idr": round(hu * config.USD_TO_IDR),
            "cumulative_loss_pct": round((1.0 - eu / est_0) * 100.0, 1) if n > 0 else 0.0,
        })

    default_payload = {
        "input": {
            "manufacturer": "Toyota",
            "model": "Camry",
            "year": 2019,
            "odometer_km": 105000,
            "buy_price_idr": 296000000,
            "km_per_year": 15000,
        },
        "predict": {
            "estimate_usd": round(float(bd_def["estimasi_usd"]), 2),
            "low_usd": round(float(bd_def["rentang_bawah_usd"]), 2),
            "high_usd": round(float(bd_def["rentang_atas_usd"]), 2),
            "disagreement_pct": dis_pct,
            "perkiraan_kurang_pasti": dis_pct >= 15.0,
        },
        "explain": {
            "base_usd": round(base_usd, 2),
            "base_idr": round(base_usd * config.USD_TO_IDR),
            "pred_usd": round(pred_usd, 2),
            "pred_idr": round(pred_usd * config.USD_TO_IDR),
            "steps": user_steps,
            "closing": {
                "label": "Data lain yang diisi otomatis",
                "impact_usd": round(auto_usd, 2),
                "impact_idr": round(auto_usd * config.USD_TO_IDR),
                "direction": "up" if auto_usd >= 0 else "down",
            },
            "has_auto": True,
        },
        "resale": {
            "km_per_year": 15000,
            "smoothed": True,
            "points": resale_pts,
        },
    }
    (out_dir / "default_check.json").write_text(json.dumps(default_payload), encoding="utf-8")

    # Simpan meta.json terakhir
    meta_payload = {
        "dataset_version": "bigdata_clean_v3",
        "total_rows": int(total_rows),
        "n_craigslist": int(n_cl),
        "n_illinois": int(n_il),
        "min_year": int(min_year),
        "snapshot_year": snapshot_year,
        "median_price_usd": round(float(med_price), 0),
        "median_odo_miles": round(float(med_odo), 0),
        "usd_to_idr": int(config.USD_TO_IDR),
        "mile_to_km": float(config.MILE_TO_KM),
        "coverage_80_pct": float(meta_bd.get("cakupan_90", 79.87)),
        "within_20_pct": float(meta_bd.get("within_20_pct", 74.78)),
        "xgb_within_20_pct": 76.42,
    }
    (out_dir / "meta.json").write_text(json.dumps(meta_payload, indent=2), encoding="utf-8")

    con.close()
    print("\nUkuran berkas JSON yang dihasilkan:")
    for f in sorted(out_dir.glob("*.json")):
        print(f"  {f.name:<24} -> {f.stat().st_size / 1024:.1f} KB")
    print(f"Pra-agregasi selesai dalam {time.time() - t0:.1f} detik.")


if __name__ == "__main__":
    bangun_semua_agregat()
