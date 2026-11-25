import os
import sys
import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import config
from tahap2_fitur import susun_fitur_craigslist, susun_fitur_bigdata

def format_rp(nilai_usd):
    return config.rupiah(config.ke_rupiah(nilai_usd))

def format_usd(nilai_usd):
    return f"${nilai_usd:,.2f}"

def evaluasi_kedua_model():
    print("=" * 75)
    print("TAHAP 4: EVALUASI DAN KOMPARASI DUA MODEL CARPRICE AI")
    print("1. Model Spesialis C2C (Craigslist - 13 Fitur)")
    print("2. Model Big Data Masif (Craigslist + Illinois - 10 Fitur Bersama)")
    print("=" * 75)

    folder_cl = config.MODEL_CL_DIR
    folder_bd = config.MODEL_BD_DIR

    # --------------------------------------------------------------------------
    # 1. Evaluasi Model Craigslist
    # --------------------------------------------------------------------------
    print("\n[A] Mengevaluasi Model 1: Spesialis Craigslist...")
    model_cl_mean = CatBoostRegressor()
    model_cl_mean.load_model(str(folder_cl / "catboost_mean.cbm"))
    model_cl_q10 = CatBoostRegressor()
    model_cl_q10.load_model(str(folder_cl / "catboost_q10.cbm"))
    model_cl_q90 = CatBoostRegressor()
    model_cl_q90.load_model(str(folder_cl / "catboost_q90.cbm"))

    df_cl = pd.read_parquet(config.DATA_CRAIGSLIST)
    X_cl = susun_fitur_craigslist(df_cl)
    y_cl = df_cl["price"].astype(float).to_numpy()

    # Split 20% test
    vin_cl = df_cl["VIN"].fillna("").astype(str)
    mask = (vin_cl == "") | (vin_cl.str.lower() == "nan")
    fallback = df_cl["manufacturer"].fillna("unknown").astype(str) + "_" + df_cl["model"].fillna("unknown").astype(str) + "_" + df_cl["year"].fillna(2010).astype(str)
    vin_cl[mask] = fallback[mask]
    grup_cl = vin_cl.to_numpy()

    gss_cl = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    _, test_idx_cl = next(gss_cl.split(X_cl, y_cl, groups=grup_cl))

    X_test_cl = X_cl.iloc[test_idx_cl]
    y_test_cl = y_cl[test_idx_cl]

    pred_cl_mean = model_cl_mean.predict(X_test_cl)
    pred_cl_q10 = model_cl_q10.predict(X_test_cl)
    pred_cl_q90 = model_cl_q90.predict(X_test_cl)
    q10_cl = np.minimum(pred_cl_q10, pred_cl_q90)
    q90_cl = np.maximum(pred_cl_q10, pred_cl_q90)

    mae_cl = float(mean_absolute_error(y_test_cl, pred_cl_mean))
    rmse_cl = float(np.sqrt(mean_squared_error(y_test_cl, pred_cl_mean)))
    r2_cl = float(r2_score(y_test_cl, pred_cl_mean))
    cov_cl = float(np.mean((y_test_cl >= q10_cl) & (y_test_cl <= q90_cl)) * 100)
    lebar_cl = float(np.mean(q90_cl - q10_cl))

    # --------------------------------------------------------------------------
    # 2. Evaluasi Model Big Data
    # --------------------------------------------------------------------------
    print("\n[B] Mengevaluasi Model 2: Big Data Skala Penuh...")
    hasil_bd_tersedia = (folder_bd / "catboost_mean.cbm").exists()
    
    if hasil_bd_tersedia:
        model_bd_mean = CatBoostRegressor()
        model_bd_mean.load_model(str(folder_bd / "catboost_mean.cbm"))
        model_bd_q10 = CatBoostRegressor()
        model_bd_q10.load_model(str(folder_bd / "catboost_q10.cbm"))
        model_bd_q90 = CatBoostRegressor()
        model_bd_q90.load_model(str(folder_bd / "catboost_q90.cbm"))

        df_bd = pd.read_parquet(config.DATA_BIGDATA)
        X_bd = susun_fitur_bigdata(df_bd)
        y_bd = df_bd["price"].astype(float).to_numpy()

        vin_bd = df_bd["VIN"].fillna("").astype(str)
        mask_bd = (vin_bd == "") | (vin_bd.str.lower() == "nan")
        fallback_bd = df_bd["manufacturer"].fillna("unknown").astype(str) + "_" + df_bd["model"].fillna("unknown").astype(str) + "_" + df_bd["year"].fillna(2015).astype(str)
        vin_bd[mask_bd] = fallback_bd[mask_bd]
        grup_bd = vin_bd.to_numpy()

        gss_bd = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
        _, test_idx_bd = next(gss_bd.split(X_bd, y_bd, groups=grup_bd))

        X_test_bd = X_bd.iloc[test_idx_bd]
        y_test_bd = y_bd[test_idx_bd]

        pred_bd_mean = model_bd_mean.predict(X_test_bd)
        pred_bd_q10 = model_bd_q10.predict(X_test_bd)
        pred_bd_q90 = model_bd_q90.predict(X_test_bd)
        q10_bd = np.minimum(pred_bd_q10, pred_bd_q90)
        q90_bd = np.maximum(pred_bd_q10, pred_bd_q90)

        mae_bd = float(mean_absolute_error(y_test_bd, pred_bd_mean))
        rmse_bd = float(np.sqrt(mean_squared_error(y_test_bd, pred_bd_mean)))
        r2_bd = float(r2_score(y_test_bd, pred_bd_mean))
        cov_bd = float(np.mean((y_test_bd >= q10_bd) & (y_test_bd <= q90_bd)) * 100)
        lebar_bd = float(np.mean(q90_bd - q10_bd))
        n_test_bd = len(y_test_bd)
    else:
        mae_bd, rmse_bd, r2_bd, cov_bd, lebar_bd, n_test_bd = 0, 0, 0, 0, 0, 0

    # --------------------------------------------------------------------------
    # 3. Cetak Tabel Komparasi untuk Presentasi
    # --------------------------------------------------------------------------
    print("\n" + "=" * 75)
    print("TABEL KOMPARASI DUA MODEL UNTUK PRESENTASI BIG DATA")
    print("=" * 75)
    print(f"{'Metrik / Dimensi':<28} | {'Model 1 (Craigslist)':<22} | {'Model 2 (Big Data)':<20}")
    print("-" * 75)
    print(f"{'Volume Data Total':<28} | {'222.838 baris':<22} | {'1.072.918 baris':<20}")
    print(f"{'Sumber Data':<28} | {'Craigslist (C2C)':<22} | {'Craigslist + Illinois':<20}")
    print(f"{'Jumlah Fitur':<28} | {'13 Fitur Detail':<22} | {'10 Fitur Bersama':<20}")
    print(f"{'Ukuran Test Set':<28} | {f'{len(y_test_cl):,} baris':<22} | {f'{n_test_bd:,} baris':<20}")
    print(f"{'Test MAE (USD)':<28} | {format_usd(mae_cl):<22} | {format_usd(mae_bd):<20}")
    print(f"{'Test MAE (Rupiah)':<28} | {format_rp(mae_cl):<22} | {format_rp(mae_bd):<20}")
    print(f"{'Test RMSE (USD)':<28} | {format_usd(rmse_cl):<22} | {format_usd(rmse_bd):<20}")
    print(f"{'Koefisien Determinasi (R²)':<28} | {f'{r2_cl:.4f}':<22} | {f'{r2_bd:.4f}':<20}")
    print(f"{'Cakupan Rentang 90%':<28} | {f'{cov_cl:.2f}%':<22} | {f'{cov_bd:.2f}%':<20}")
    print(f"{'Rata Lebar Rentang':<28} | {format_usd(lebar_cl):<22} | {format_usd(lebar_bd):<20}")
    print("=" * 75)

    ringkasan_komparasi = {
        "model_craigslist": {
            "volume_data": len(df_cl),
            "n_test": len(y_test_cl),
            "mae": round(mae_cl, 2),
            "rmse": round(rmse_cl, 2),
            "r2": round(r2_cl, 4),
            "coverage_pct": round(cov_cl, 2),
            "lebar_rentang": round(lebar_cl, 2)
        },
        "model_bigdata": {
            "volume_data": 1072918 if hasil_bd_tersedia else 0,
            "n_test": n_test_bd,
            "mae": round(mae_bd, 2),
            "rmse": round(rmse_bd, 2),
            "r2": round(r2_bd, 4),
            "coverage_pct": round(cov_bd, 2),
            "lebar_rentang": round(lebar_bd, 2)
        }
    }
    jalur_simpan_json = config.RUNS_DIR / "komparasi_dua_model.json"
    with open(jalur_simpan_json, "w") as f:
        json.dump(ringkasan_komparasi, f, indent=2)

    return ringkasan_komparasi

if __name__ == "__main__":
    evaluasi_kedua_model()
