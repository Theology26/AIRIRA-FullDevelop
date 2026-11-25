import os
import sys
import time
import json
from pathlib import Path
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import config
from tahap2_fitur import FITUR_KATEGORI_CRAIGSLIST, susun_fitur_craigslist

def latih_model_craigslist():
    t0_total = time.time()
    folder_model = Path("hasil/model_craigslist")
    folder_model.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("TAHAP 3: PELATIHAN MODEL 1 (SPESIALIS CRAIGSLIST - 13 FITUR)")
    print(f"Direktori Penyimpanan Model: {folder_model}")
    print("=" * 70)

    jalur_data = os.path.join(config.HASIL_DIR, "craigslist_final_v2.parquet")
    print(f"Membaca dataset Craigslist: {jalur_data}")
    df = pd.read_parquet(jalur_data)
    print(f"Total baris data: {len(df):,}")

    # Susun 13 Fitur
    X = susun_fitur_craigslist(df)
    y = df["price"].astype(float).to_numpy()

    # Identitas grup VIN untuk anti-leakage
    vin_bersih = df["VIN"].fillna("").astype(str)
    mask_kosong = (vin_bersih == "") | (vin_bersih.str.lower() == "nan") | (vin_bersih.str.lower() == "none")
    fallback_id = df["manufacturer"].fillna("unknown").astype(str) + "_" + df["model"].fillna("unknown").astype(str) + "_" + df["year"].fillna(2010).astype(str)
    vin_bersih[mask_kosong] = fallback_id[mask_kosong]
    grup_id = vin_bersih.to_numpy()

    # Split Train 80% dan Test 20%
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=grup_id))

    X_train, y_train = X.iloc[train_idx].copy(), y[train_idx]
    X_test, y_test = X.iloc[test_idx].copy(), y[test_idx]

    # Bagi Train menjadi Fit (85%) dan Kalibrasi (15%)
    gss_cal = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42)
    fit_idx, cal_idx = next(gss_cal.split(X_train, y_train, groups=grup_id[train_idx]))

    X_fit, y_fit = X_train.iloc[fit_idx].copy(), y_train[fit_idx]
    X_cal, y_cal = X_train.iloc[cal_idx].copy(), y_train[cal_idx]

    print(f"Set Latih Fit  : {len(X_fit):,} baris")
    print(f"Set Kalibrasi  : {len(X_cal):,} baris")
    print(f"Set Uji Sakral : {len(X_test):,} baris")

    # Hyperparameter optimal (Depth 10, LR 0.05, L2 1)
    params_dasar = {
        "iterations": 800,
        "depth": 10,
        "learning_rate": 0.05,
        "l2_leaf_reg": 1,
        "random_seed": 42,
        "verbose": 200,
        "cat_features": FITUR_KATEGORI_CRAIGSLIST
    }

    # 1. Model Titik Tengah (RMSE)
    print("\n--- Melatih Model Titik Tengah CatBoost (RMSE) di GPU ---")
    t0 = time.time()
    try:
        model_mean = CatBoostRegressor(loss_function="RMSE", task_type="GPU", **params_dasar)
        model_mean.fit(X_fit, y_fit, eval_set=(X_cal, y_cal), verbose=200)
    except Exception as e:
        print(f"GPU fallback ke CPU: {e}")
        model_mean = CatBoostRegressor(loss_function="RMSE", **params_dasar)
        model_mean.fit(X_fit, y_fit, eval_set=(X_cal, y_cal), verbose=200)

    jalur_mean = folder_model / "catboost_mean.cbm"
    model_mean.save_model(str(jalur_mean))
    print(f"Model titik tengah tersimpan di: {jalur_mean} ({time.time() - t0:.1f} detik)")

    # 2. Model Kuantil Bawah (q10)
    print("\n--- Melatih Model Kuantil Bawah (q10) di GPU ---")
    t0 = time.time()
    try:
        model_q10 = CatBoostRegressor(loss_function="Quantile:alpha=0.10", task_type="GPU", **params_dasar)
        model_q10.fit(X_fit, y_fit, verbose=False)
    except Exception:
        model_q10 = CatBoostRegressor(loss_function="Quantile:alpha=0.10", **params_dasar)
        model_q10.fit(X_fit, y_fit, verbose=200)

    jalur_q10 = folder_model / "catboost_q10.cbm"
    model_q10.save_model(str(jalur_q10))
    print(f"Model kuantil q10 tersimpan di: {jalur_q10} ({time.time() - t0:.1f} detik)")

    # 3. Model Kuantil Atas (q90)
    print("\n--- Melatih Model Kuantil Atas (q90) di GPU ---")
    t0 = time.time()
    try:
        model_q90 = CatBoostRegressor(loss_function="Quantile:alpha=0.90", task_type="GPU", **params_dasar)
        model_q90.fit(X_fit, y_fit, verbose=False)
    except Exception:
        model_q90 = CatBoostRegressor(loss_function="Quantile:alpha=0.90", **params_dasar)
        model_q90.fit(X_fit, y_fit, verbose=200)

    jalur_q90 = folder_model / "catboost_q90.cbm"
    model_q90.save_model(str(jalur_q90))
    print(f"Model kuantil q90 tersimpan di: {jalur_q90} ({time.time() - t0:.1f} detik)")

    # Evaluasi pada data uji
    pred_mean = model_mean.predict(X_test)
    pred_q10 = model_q10.predict(X_test)
    pred_q90 = model_q90.predict(X_test)
    q10_bersih = np.minimum(pred_q10, pred_q90)
    q90_bersih = np.maximum(pred_q10, pred_q90)

    mae_test = float(mean_absolute_error(y_test, pred_mean))
    rmse_test = float(np.sqrt(mean_squared_error(y_test, pred_mean)))
    r2_test = float(r2_score(y_test, pred_mean))
    coverage = float(np.mean((y_test >= q10_bersih) & (y_test <= q90_bersih)) * 100)

    metrik = {
        "model_tipe": "craigslist_13_fitur",
        "total_data": len(df),
        "test_mae": round(mae_test, 2),
        "test_rmse": round(rmse_test, 2),
        "test_r2": round(r2_test, 4),
        "coverage_90": round(coverage, 2),
        "durasi_total_detik": round(time.time() - t0_total, 1)
    }
    with open(folder_model / "metrik_model.json", "w") as f:
        json.dump(metrik, f, indent=2)

    print("\nEvaluasi Model Craigslist pada Test Set:")
    print(f"- MAE  : ${mae_test:,.2f}")
    print(f"- RMSE : ${rmse_test:,.2f}")
    print(f"- R2   : {r2_test:.4f}")
    print(f"- Cakupan Kuantil: {coverage:.2f}%")
    print(f"Pelatihan Model 1 Selesai dalam {time.time() - t0_total:.1f} detik.")

if __name__ == "__main__":
    latih_model_craigslist()
