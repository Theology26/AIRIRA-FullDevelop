import os
import sys
import time
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from catboost import CatBoostRegressor
import xgboost as xgb
import lightgbm as lgb

import config
from tahap2_fitur import susun_fitur_craigslist, FITUR_KATEGORI_CRAIGSLIST, SEMUA_FITUR_CRAIGSLIST

def latih_tiga_model_utama():
    t0_all = time.time()
    folder_model = config.MODEL_CL_DIR
    folder_model.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("TAHAP 3: PELATIHAN 3 MODEL REGRESI UTAMA SESUAI PROPOSAL PBL")
    print("Model Utama: CatBoost (GPU), XGBoost (GPU), LightGBM")
    print("Perbandingan hanya mencakup tiga model utama.")
    print(f"Direktori Simpan Model: {folder_model}")
    print("=" * 75)

    # 1. Pemuatan Data Craigslist
    jalur_data = config.DATA_CRAIGSLIST
    print(f"\nMembaca dataset: {jalur_data}")
    df = pd.read_parquet(jalur_data)
    print(f"Total baris data: {len(df):,}")

    X = susun_fitur_craigslist(df)
    y = df["price"].astype(float).to_numpy()

    # Identitas grup VIN untuk anti-kebocoran
    vin_bersih = df["VIN"].fillna("").astype(str)
    mask = (vin_bersih == "") | (vin_bersih.str.lower() == "nan")
    fallback = df["manufacturer"].fillna("unknown").astype(str) + "_" + df["model"].fillna("unknown").astype(str) + "_" + df["year"].fillna(2010).astype(str)
    vin_bersih[mask] = fallback[mask]
    grup_id = vin_bersih.to_numpy()

    # Split 80% Train, 20% Test
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=grup_id))

    X_train, y_train = X.iloc[train_idx].copy(), y[train_idx]
    X_test, y_test = X.iloc[test_idx].copy(), y[test_idx]

    # Split Train menjadi Fit (85%) dan Kalibrasi (15%)
    gss_cal = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    fit_idx, cal_idx = next(gss_cal.split(X_train, y_train, groups=grup_id[train_idx]))

    X_fit, y_fit = X_train.iloc[fit_idx].copy(), y_train[fit_idx]
    X_cal, y_cal = X_train.iloc[cal_idx].copy(), y_train[cal_idx]

    print(f"Set Latih Fit  : {len(X_fit):,} baris")
    print(f"Set Kalibrasi  : {len(X_cal):,} baris")
    print(f"Set Uji Sakral : {len(X_test):,} baris")

    # Encoding kategori terpadu untuk XGBoost dan LightGBM
    print("\nMenyiapkan encoding kategori terpadu...")
    X_fit_enc = X_fit.copy()
    X_cal_enc = X_cal.copy()
    X_test_enc = X_test.copy()
    peta_kategori = {}

    for col in FITUR_KATEGORI_CRAIGSLIST:
        kategori = X_fit_enc[col].astype(str).unique()
        peta_kategori[col] = {nilai: int(indeks) for indeks, nilai in enumerate(kategori)}
        X_fit_enc[col] = X_fit_enc[col].astype(str).map(peta_kategori[col]).fillna(9999).astype(int)
        X_cal_enc[col] = X_cal_enc[col].astype(str).map(peta_kategori[col]).fillna(9999).astype(int)
        X_test_enc[col] = X_test_enc[col].astype(str).map(peta_kategori[col]).fillna(9999).astype(int)

    hasil_evaluasi = {}

    # ==========================================================================
    # MODEL UTAMA 1: CATBOOST (GPU) + ESTIMASI HARGA PAS, TERENDAH & TERTINGGI
    # ==========================================================================
    print("\n" + "-" * 70)
    print("[1/3] Melatih MODEL UTAMA 1: CatBoost Regressor di GPU...")
    print("-" * 70)
    params_cb = {
        "iterations": 800,
        "depth": 10,
        "learning_rate": 0.05,
        "l2_leaf_reg": 1,
        "random_seed": 42,
        "verbose": 200,
        "cat_features": FITUR_KATEGORI_CRAIGSLIST
    }

    t0 = time.time()
    try:
        cb_mean = CatBoostRegressor(loss_function="RMSE", task_type="GPU", **params_cb)
        cb_mean.fit(X_fit, y_fit, eval_set=(X_cal, y_cal), verbose=200)
    except Exception:
        cb_mean = CatBoostRegressor(loss_function="RMSE", **params_cb)
        cb_mean.fit(X_fit, y_fit, eval_set=(X_cal, y_cal), verbose=200)

    cb_mean.save_model(str(folder_model / "catboost_mean.cbm"))
    waktu_cb = time.time() - t0

    # Latih kuantil q10 (Harga Terendah) dan q90 (Harga Tertinggi)
    print("Melatih CatBoost Kuantil q10 (Harga Terendah) di GPU...")
    try:
        cb_q10 = CatBoostRegressor(loss_function="Quantile:alpha=0.10", task_type="GPU", **params_cb)
        cb_q10.fit(X_fit, y_fit, verbose=False)
    except Exception:
        cb_q10 = CatBoostRegressor(loss_function="Quantile:alpha=0.10", **params_cb)
        cb_q10.fit(X_fit, y_fit, verbose=200)
    cb_q10.save_model(str(folder_model / "catboost_q10.cbm"))

    print("Melatih CatBoost Kuantil q90 (Harga Tertinggi) di GPU...")
    try:
        cb_q90 = CatBoostRegressor(loss_function="Quantile:alpha=0.90", task_type="GPU", **params_cb)
        cb_q90.fit(X_fit, y_fit, verbose=False)
    except Exception:
        cb_q90 = CatBoostRegressor(loss_function="Quantile:alpha=0.90", **params_cb)
        cb_q90.fit(X_fit, y_fit, verbose=200)
    cb_q90.save_model(str(folder_model / "catboost_q90.cbm"))

    pred_cb = cb_mean.predict(X_test)
    pred_q10 = cb_q10.predict(X_test)
    pred_q90 = cb_q90.predict(X_test)
    q10_bersih = np.minimum(pred_q10, pred_q90)
    q90_bersih = np.maximum(pred_q10, pred_q90)

    mae_cb = float(mean_absolute_error(y_test, pred_cb))
    rmse_cb = float(np.sqrt(mean_squared_error(y_test, pred_cb)))
    r2_cb = float(r2_score(y_test, pred_cb))
    cov_cb = float(np.mean((y_test >= q10_bersih) & (y_test <= q90_bersih)) * 100)

    hasil_evaluasi["CatBoost"] = {
        "mae": round(mae_cb, 2),
        "rmse": round(rmse_cb, 2),
        "r2": round(r2_cb, 4),
        "cakupan_90": round(cov_cb, 2),
        "waktu_detik": round(waktu_cb, 2),
        "tipe": "Ordered Boosting (GPU)"
    }
    print(f"CatBoost Selesai -> MAE: ${mae_cb:,.2f} | RMSE: ${rmse_cb:,.2f} | R2: {r2_cb:.4f} | Cakupan: {cov_cb:.2f}%")

    # ==========================================================================
    # MODEL UTAMA 2: XGBOOST (GPU / CUDA)
    # ==========================================================================
    print("\n" + "-" * 70)
    print("[2/3] Melatih MODEL UTAMA 2: XGBoost Regressor di GPU...")
    print("-" * 70)
    t0 = time.time()
    try:
        model_xgb = xgb.XGBRegressor(
            n_estimators=400,
            max_depth=8,
            learning_rate=0.08,
            tree_method="hist",
            device="cuda",
            random_state=42
        )
        model_xgb.fit(X_fit_enc, y_fit, eval_set=[(X_cal_enc, y_cal)], verbose=False)
    except Exception:
        model_xgb = xgb.XGBRegressor(
            n_estimators=400,
            max_depth=8,
            learning_rate=0.08,
            tree_method="hist",
            random_state=42
        )
        model_xgb.fit(X_fit_enc, y_fit, eval_set=[(X_cal_enc, y_cal)], verbose=False)

    waktu_xgb = time.time() - t0
    model_xgb.save_model(str(folder_model / "xgboost_model.json"))

    pred_xgb = model_xgb.predict(X_test_enc)
    mae_xgb = float(mean_absolute_error(y_test, pred_xgb))
    rmse_xgb = float(np.sqrt(mean_squared_error(y_test, pred_xgb)))
    r2_xgb = float(r2_score(y_test, pred_xgb))

    hasil_evaluasi["XGBoost"] = {
        "mae": round(mae_xgb, 2),
        "rmse": round(rmse_xgb, 2),
        "r2": round(r2_xgb, 4),
        "cakupan_90": "N/A",
        "waktu_detik": round(waktu_xgb, 2),
        "tipe": "Histogram Gradient Boosting (GPU)"
    }
    print(f"XGBoost Selesai  -> MAE: ${mae_xgb:,.2f} | RMSE: ${rmse_xgb:,.2f} | R2: {r2_xgb:.4f}")

    # ==========================================================================
    # MODEL UTAMA 3: LIGHTGBM REGRESSOR
    # ==========================================================================
    print("\n" + "-" * 70)
    print("[3/3] Melatih MODEL UTAMA 3: LightGBM Regressor...")
    print("-" * 70)
    t0 = time.time()
    model_lgb = lgb.LGBMRegressor(
        n_estimators=400,
        max_depth=8,
        learning_rate=0.08,
        num_leaves=63,
        random_state=42,
        verbosity=-1
    )
    model_lgb.fit(X_fit_enc, y_fit)
    waktu_lgb = time.time() - t0

    model_lgb.booster_.save_model(str(folder_model / "lightgbm_model.txt"))
    with open(folder_model / "peta_kategori.json", "w", encoding="utf-8") as f:
        json.dump(peta_kategori, f, ensure_ascii=False)

    pred_lgb = model_lgb.predict(X_test_enc)
    mae_lgb = float(mean_absolute_error(y_test, pred_lgb))
    rmse_lgb = float(np.sqrt(mean_squared_error(y_test, pred_lgb)))
    r2_lgb = float(r2_score(y_test, pred_lgb))

    hasil_evaluasi["LightGBM"] = {
        "mae": round(mae_lgb, 2),
        "rmse": round(rmse_lgb, 2),
        "r2": round(r2_lgb, 4),
        "cakupan_90": "N/A",
        "waktu_detik": round(waktu_lgb, 2),
        "tipe": "Histogram Gradient Boosting"
    }
    print(f"LightGBM Selesai -> MAE: ${mae_lgb:,.2f} | RMSE: ${rmse_lgb:,.2f} | R2: {r2_lgb:.4f}")

    # Simpan laporan JSON
    with open(folder_model / "hasil_evaluasi_3model.json", "w") as f:
        json.dump(hasil_evaluasi, f, indent=2)

    # Cetak tabel perbandingan utama
    df_tabel = pd.DataFrame(hasil_evaluasi).T
    print("\n" + "=" * 75)
    print("TABEL PERBANDINGAN TIGA MODEL UTAMA (PROPOSAL PBL KELAS LA20)")
    print("=" * 75)
    print(df_tabel[["mae", "rmse", "r2", "cakupan_90", "waktu_detik", "tipe"]].to_string())
    print("=" * 75)

    durasi_total = time.time() - t0_all
    print(f"\nSeluruh pelatihan 3 model selesai dalam {durasi_total:.1f} detik.")
    return hasil_evaluasi

if __name__ == "__main__":
    latih_tiga_model_utama()
