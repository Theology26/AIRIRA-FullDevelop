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
from tahap2_fitur import FITUR_KATEGORI_BIGDATA, susun_fitur_bigdata

def latih_model_bigdata():
    t0_total = time.time()
    folder_model = Path("hasil/model_bigdata")
    folder_model.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("TAHAP 3: PELATIHAN MODEL 2 (BIG DATA SKALA PENUH >1 JUTA BARIS)")
    print(f"Direktori Penyimpanan Model: {folder_model}")
    print("=" * 70)

    jalur_data = os.path.join(config.HASIL_DIR, "bigdata_1juta.parquet")
    print(f"Membaca dataset Big Data: {jalur_data}")
    df = pd.read_parquet(jalur_data)
    total_baris = len(df)
    print(f"Total baris data Big Data: {total_baris:,}")

    # Susun 10 Fitur Bersama
    print("\nMenyusun 10 fitur bersama...")
    X = susun_fitur_bigdata(df)
    y = df["price"].astype(float).to_numpy()

    # Identitas grup VIN untuk anti-kebocoran
    vin_bersih = df["VIN"].fillna("").astype(str)
    mask_kosong = (vin_bersih == "") | (vin_bersih.str.lower() == "nan") | (vin_bersih.str.lower() == "none")
    fallback_id = df["manufacturer"].fillna("unknown").astype(str) + "_" + df["model"].fillna("unknown").astype(str) + "_" + df["year"].fillna(2015).astype(str)
    vin_bersih[mask_kosong] = fallback_id[mask_kosong]
    grup_id = vin_bersih.to_numpy()

    # Split Train 80% dan Test 20%
    print("Melakukan GroupShuffleSplit (Train 80% / Test 20%)...")
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=grup_id))

    X_train, y_train = X.iloc[train_idx].copy(), y[train_idx]
    X_test, y_test = X.iloc[test_idx].copy(), y[test_idx]

    # Bagi Train menjadi Fit (90%) dan Kalibrasi (10%)
    gss_cal = GroupShuffleSplit(n_splits=1, test_size=0.10, random_state=42)
    fit_idx, cal_idx = next(gss_cal.split(X_train, y_train, groups=grup_id[train_idx]))

    X_fit, y_fit = X_train.iloc[fit_idx].copy(), y_train[fit_idx]
    X_cal, y_cal = X_train.iloc[cal_idx].copy(), y_train[cal_idx]

    print(f"Set Latih Fit  : {len(X_fit):,} baris")
    print(f"Set Kalibrasi  : {len(X_cal):,} baris")
    print(f"Set Uji Sakral : {len(X_test):,} baris")

    # Hyperparameter Big Data di GPU (Depth 8, LR 0.08, Iterasi 600)
    params_bigdata = {
        "iterations": 600,
        "depth": 8,
        "learning_rate": 0.08,
        "l2_leaf_reg": 3,
        "random_seed": 42,
        "verbose": 100,
        "cat_features": FITUR_KATEGORI_BIGDATA
    }

    # 1. Model Titik Tengah (RMSE)
    print("\n--- Melatih Model Titik Tengah Big Data (CatBoost RMSE) di GPU ---")
    t0 = time.time()
    try:
        model_mean = CatBoostRegressor(loss_function="RMSE", task_type="GPU", **params_bigdata)
        model_mean.fit(X_fit, y_fit, eval_set=(X_cal, y_cal), verbose=100)
    except Exception as e:
        print(f"GPU fallback ke CPU: {e}")
        model_mean = CatBoostRegressor(loss_function="RMSE", **params_bigdata)
        model_mean.fit(X_fit, y_fit, eval_set=(X_cal, y_cal), verbose=100)

    jalur_mean = folder_model / "catboost_mean.cbm"
    model_mean.save_model(str(jalur_mean))
    durasi_mean = time.time() - t0
    print(f"Model titik tengah Big Data tersimpan: {jalur_mean} ({durasi_mean:.1f} detik)")

    # 2. Model Kuantil Bawah (q10)
    print("\n--- Melatih Model Kuantil Bawah (q10) di GPU ---")
    t0 = time.time()
    try:
        model_q10 = CatBoostRegressor(loss_function="Quantile:alpha=0.10", task_type="GPU", **params_bigdata)
        model_q10.fit(X_fit, y_fit, verbose=False)
    except Exception:
        model_q10 = CatBoostRegressor(loss_function="Quantile:alpha=0.10", **params_bigdata)
        model_q10.fit(X_fit, y_fit, verbose=100)

    jalur_q10 = folder_model / "catboost_q10.cbm"
    model_q10.save_model(str(jalur_q10))
    durasi_q10 = time.time() - t0
    print(f"Model kuantil q10 Big Data tersimpan: {jalur_q10} ({durasi_q10:.1f} detik)")

    # 3. Model Kuantil Atas (q90)
    print("\n--- Melatih Model Kuantil Atas (q90) di GPU ---")
    t0 = time.time()
    try:
        model_q90 = CatBoostRegressor(loss_function="Quantile:alpha=0.90", task_type="GPU", **params_bigdata)
        model_q90.fit(X_fit, y_fit, verbose=False)
    except Exception:
        model_q90 = CatBoostRegressor(loss_function="Quantile:alpha=0.90", **params_bigdata)
        model_q90.fit(X_fit, y_fit, verbose=100)

    jalur_q90 = folder_model / "catboost_q90.cbm"
    model_q90.save_model(str(jalur_q90))
    durasi_q90 = time.time() - t0
    print(f"Model kuantil q90 Big Data tersimpan: {jalur_q90} ({durasi_q90:.1f} detik)")

    # Evaluasi pada data uji Big Data
    print("\nMengevaluasi pada set uji sakral Big Data...")
    pred_mean = model_mean.predict(X_test)
    pred_q10 = model_q10.predict(X_test)
    pred_q90 = model_q90.predict(X_test)
    q10_bersih = np.minimum(pred_q10, pred_q90)
    q90_bersih = np.maximum(pred_q10, pred_q90)

    mae_test = float(mean_absolute_error(y_test, pred_mean))
    rmse_test = float(np.sqrt(mean_squared_error(y_test, pred_mean)))
    r2_test = float(r2_score(y_test, pred_mean))
    coverage = float(np.mean((y_test >= q10_bersih) & (y_test <= q90_bersih)) * 100)
    lebar_rentang = float(np.mean(q90_bersih - q10_bersih))

    # Baseline Dummy (Median train)
    dummy_pred = np.median(y_fit)
    mae_dummy = float(np.mean(np.abs(y_test - dummy_pred)))
    pengurangan_error_pct = float(((mae_dummy - mae_test) / mae_dummy) * 100)

    throughput = round(len(X_fit) / durasi_mean, 0)
    total_waktu = time.time() - t0_total

    metrik = {
        "model_tipe": "bigdata_10_fitur_gabungan",
        "total_data": total_baris,
        "n_train_fit": len(X_fit),
        "n_cal": len(X_cal),
        "n_test": len(X_test),
        "test_mae": round(mae_test, 2),
        "test_rmse": round(rmse_test, 2),
        "test_r2": round(r2_test, 4),
        "coverage_90": round(coverage, 2),
        "rata_lebar_rentang": round(lebar_rentang, 2),
        "baseline_mae": round(mae_dummy, 2),
        "reduksi_error_pct": round(pengurangan_error_pct, 2),
        "throughput_baris_per_detik": throughput,
        "durasi_mean_detik": round(durasi_mean, 1),
        "durasi_total_detik": round(total_waktu, 1)
    }

    with open(folder_model / "metrik_model.json", "w") as f:
        json.dump(metrik, f, indent=2)

    print("\nHASIL AKHIR MODEL BIG DATA (>1 JUTA BARIS):")
    print(f"- Data Dilatih : {len(X_fit):,} baris")
    print(f"- Throughput   : {throughput:,.0f} baris/detik di GPU")
    print(f"- Test MAE     : ${mae_test:,.2f}")
    print(f"- Test RMSE    : ${rmse_test:,.2f}")
    print(f"- Test R2      : {r2_test:.4f}")
    print(f"- Cakupan 90%  : {coverage:.2f}%")
    print(f"- Reduksi Error: {pengurangan_error_pct:.2f}%")
    print(f"- Waktu Total  : {total_waktu:.1f} detik ({total_waktu / 60:.2f} menit)")

if __name__ == "__main__":
    latih_model_bigdata()
