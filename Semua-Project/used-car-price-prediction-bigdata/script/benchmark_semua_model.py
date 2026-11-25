import os
import sys
import time
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from catboost import CatBoostRegressor
import xgboost as xgb
import lightgbm as lgb

import config
from tahap2_fitur import susun_fitur_craigslist, FITUR_KATEGORI_CRAIGSLIST, SEMUA_FITUR_CRAIGSLIST

def jalankan_benchmark_lengkap():
    t0_all = time.time()
    folder_figur = config.FIGUR_DIR
    folder_figur.mkdir(parents=True, exist_ok=True)
    folder_docs_figur = config.DOCS_DIR / "figur"
    folder_docs_figur.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("BENCHMARK SEMUA MODEL REGRESI & PEMBUATAN KURVA VISUALISASI")
    print("Model: CatBoost, XGBoost, LightGBM")
    print(f"Direktori Figur: {folder_figur} & {folder_docs_figur}")
    print("=" * 75)

    # 1. Pemuatan Data
    jalur_data = config.DATA_CRAIGSLIST
    print(f"Membaca dataset: {jalur_data}")
    df = pd.read_parquet(jalur_data)
    print(f"Total baris data: {len(df):,}")

    X = susun_fitur_craigslist(df)
    y = df["price"].astype(float).to_numpy()

    # Identitas grup VIN untuk split
    vin_bersih = df["VIN"].fillna("").astype(str)
    mask = (vin_bersih == "") | (vin_bersih.str.lower() == "nan")
    fallback = df["manufacturer"].fillna("unknown").astype(str) + "_" + df["model"].fillna("unknown").astype(str) + "_" + df["year"].fillna(2010).astype(str)
    vin_bersih[mask] = fallback[mask]
    grup_id = vin_bersih.to_numpy()

    # Split GroupShuffleSplit: 80% Train, 20% Test
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train_idx, test_idx = next(gss.split(X, y, groups=grup_id))

    X_train, y_train = X.iloc[train_idx].copy(), y[train_idx]
    X_test, y_test = X.iloc[test_idx].copy(), y[test_idx]

    # Encoding kategori untuk XGBoost dan LightGBM
    print("\nMenyiapkan encoding kategori terpadu...")
    X_train_enc = X_train.copy()
    X_test_enc = X_test.copy()

    for col in FITUR_KATEGORI_CRAIGSLIST:
        kategori = X_train_enc[col].astype(str).unique()
        peta_kategori = {nilai: indeks for indeks, nilai in enumerate(kategori)}
        X_train_enc[col] = X_train_enc[col].astype(str).map(peta_kategori).astype(int)
        X_test_enc[col] = X_test_enc[col].astype(str).map(peta_kategori).fillna(9999).astype(int)

    # Ubah -1 (kategori baru) menjadi 9999
    X_train_enc[X_train_enc < 0] = 9999
    X_test_enc[X_test_enc < 0] = 9999

    hasil_model = []

    # --------------------------------------------------------------------------
    # MODEL 1: XGBoost
    # --------------------------------------------------------------------------
    print("\n[1/3] Menguji XGBoost Regressor...")
    t0 = time.time()
    try:
        model_xgb = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.08,
            tree_method="hist",
            device="cuda",
            random_state=42
        )
        model_xgb.fit(X_train_enc, y_train, eval_set=[(X_test_enc, y_test)], verbose=False)
    except Exception:
        model_xgb = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=8,
            learning_rate=0.08,
            tree_method="hist",
            random_state=42
        )
        model_xgb.fit(X_train_enc, y_train, eval_set=[(X_test_enc, y_test)], verbose=False)

    pred_xgb = model_xgb.predict(X_test_enc)
    durasi_xgb = time.time() - t0

    mae_xgb = float(mean_absolute_error(y_test, pred_xgb))
    rmse_xgb = float(np.sqrt(mean_squared_error(y_test, pred_xgb)))
    r2_xgb = float(r2_score(y_test, pred_xgb))
    hasil_model.append({
        "model": "XGBoost",
        "mae": round(mae_xgb, 2),
        "rmse": round(rmse_xgb, 2),
        "r2": round(r2_xgb, 4),
        "durasi_detik": round(durasi_xgb, 2),
        "tipe": "Gradient Boosting"
    })
    print(f"XGBoost -> MAE: ${mae_xgb:,.2f} | RMSE: ${rmse_xgb:,.2f} | R2: {r2_xgb:.4f} ({durasi_xgb:.1f}s)")

    # --------------------------------------------------------------------------
    # MODEL 2: LightGBM
    # --------------------------------------------------------------------------
    print("\n[2/3] Menguji LightGBM Regressor...")
    t0 = time.time()
    model_lgb = lgb.LGBMRegressor(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.08,
        num_leaves=63,
        random_state=42,
        verbosity=-1
    )
    model_lgb.fit(X_train_enc, y_train)
    pred_lgb = model_lgb.predict(X_test_enc)
    durasi_lgb = time.time() - t0

    mae_lgb = float(mean_absolute_error(y_test, pred_lgb))
    rmse_lgb = float(np.sqrt(mean_squared_error(y_test, pred_lgb)))
    r2_lgb = float(r2_score(y_test, pred_lgb))
    hasil_model.append({
        "model": "LightGBM",
        "mae": round(mae_lgb, 2),
        "rmse": round(rmse_lgb, 2),
        "r2": round(r2_lgb, 4),
        "durasi_detik": round(durasi_lgb, 2),
        "tipe": "Histogram Boosting"
    })
    print(f"LightGBM -> MAE: ${mae_lgb:,.2f} | RMSE: ${rmse_lgb:,.2f} | R2: {r2_lgb:.4f} ({durasi_lgb:.1f}s)")

    # --------------------------------------------------------------------------
    # MODEL 3: CatBoost
    # --------------------------------------------------------------------------
    print("\n[3/3] Menguji CatBoost Regressor...")
    t0 = time.time()
    # Muat model resmi yang sudah dilatih
    cbm = CatBoostRegressor()
    jalur_cbm = config.MODEL_CL_DIR / "catboost_mean.cbm"
    cbm.load_model(str(jalur_cbm))
    pred_cb = cbm.predict(X_test)
    durasi_cb = time.time() - t0

    mae_cb = float(mean_absolute_error(y_test, pred_cb))
    rmse_cb = float(np.sqrt(mean_squared_error(y_test, pred_cb)))
    r2_cb = float(r2_score(y_test, pred_cb))
    # Muat juga kuantil untuk visualisasi rentang
    q10_model = CatBoostRegressor()
    q10_model.load_model(str(config.MODEL_CL_DIR / "catboost_q10.cbm"))
    q90_model = CatBoostRegressor()
    q90_model.load_model(str(config.MODEL_CL_DIR / "catboost_q90.cbm"))
    pred_q10 = q10_model.predict(X_test)
    pred_q90 = q90_model.predict(X_test)

    hasil_model.append({
        "model": "CatBoost (GPU)",
        "mae": round(mae_cb, 2),
        "rmse": round(rmse_cb, 2),
        "r2": round(r2_cb, 4),
        "durasi_detik": round(durasi_cb, 2),
        "tipe": "Ordered Boosting (Kategorikal Lengkap)"
    })
    print(f"CatBoost -> MAE: ${mae_cb:,.2f} | RMSE: ${rmse_cb:,.2f} | R2: {r2_cb:.4f}")

    # Simpan JSON benchmark
    urutan_model = ["CatBoost (GPU)", "XGBoost", "LightGBM"]
    df_hasil = pd.DataFrame(hasil_model).set_index("model").loc[urutan_model].reset_index()
    hasil_model = df_hasil.to_dict(orient="records")
    print("\n" + "=" * 75)
    print("HASIL KOMPARASI KESELURUHAN MODEL REGRESI")
    print("=" * 75)
    print(df_hasil.to_string(index=False))

    jalur_json = config.RUNS_DIR / "benchmark_semua_model.json"
    with open(jalur_json, "w") as f:
        json.dump(hasil_model, f, indent=2)

    # --------------------------------------------------------------------------
    # PEMBUATAN 6 KURVA VISUALISASI
    # --------------------------------------------------------------------------
    print("\n" + "=" * 75)
    print("MEMBUAT 6 KURVA VISUALISASI PUBLIKASI")
    print("=" * 75)

    def simpan_dua_folder(nama_file):
        p1 = folder_figur / nama_file
        p2 = folder_docs_figur / nama_file
        plt.tight_layout()
        plt.savefig(p1, dpi=300)
        plt.savefig(p2, dpi=300)
        plt.close()
        print(f"Tersimpan: {p1} & {p2}")

    # KURVA 1: Perbandingan RMSE & MAE Seluruh Model
    fig, ax1 = plt.subplots(figsize=(10, 6))
    warna_mae = "#1f77b4"
    warna_rmse = "#d62728"
    x_pos = np.arange(len(df_hasil))
    lebar = 0.35

    ax1.bar(x_pos - lebar/2, df_hasil["mae"], lebar, label="MAE (USD)", color=warna_mae, alpha=0.85)
    ax1.bar(x_pos + lebar/2, df_hasil["rmse"], lebar, label="RMSE (USD)", color=warna_rmse, alpha=0.85)
    ax1.set_ylabel("Nilai Error (USD)", fontsize=11, fontweight="bold")
    ax1.set_title("Komparasi Error Semua Model Regresi Prediksi Harga Mobil Bekas", fontsize=13, fontweight="bold")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(df_hasil["model"], rotation=15, ha="right", fontsize=10)
    ax1.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax1.legend(frameon=True)
    simpan_dua_folder("01_komparasi_model_rmse_mae.png")

    # KURVA 2: Scatter Plot Harga Aktual vs Prediksi (CatBoost)
    plt.figure(figsize=(8, 8))
    # Ambil 5.000 titik acak untuk kejernihan scatter plot
    idx_sample = np.random.choice(len(y_test), size=min(5000, len(y_test)), replace=False)
    y_sample_true = y_test[idx_sample]
    y_sample_pred = pred_cb[idx_sample]

    plt.scatter(y_sample_true, y_sample_pred, alpha=0.3, color="#2ca02c", s=18, edgecolors="none")
    plt.plot([0, 95000], [0, 95000], "r--", linewidth=2, label="Garis Ideal (y = x)")
    plt.xlabel("Harga Aktual (USD)", fontsize=11, fontweight="bold")
    plt.ylabel("Harga Prediksi CatBoost (USD)", fontsize=11, fontweight="bold")
    plt.title(f"Scatter Plot Harga Aktual vs Prediksi CatBoost (R² = {r2_cb:.4f})", fontsize=13, fontweight="bold")
    plt.xlim(0, 95000)
    plt.ylim(0, 95000)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(frameon=True)
    simpan_dua_folder("02_scatter_aktual_vs_prediksi.png")

    # KURVA 3: Distribusi Residual Error
    plt.figure(figsize=(10, 6))
    residual_cb = y_test - pred_cb
    # Batasi -25k s/d 25k untuk tampilan histogram yang informatif
    res_clip = np.clip(residual_cb, -25000, 25000)
    sns.histplot(res_clip, bins=60, kde=True, color="#1f77b4", stat="density", alpha=0.6)
    plt.axvline(0, color="red", linestyle="--", linewidth=2, label="Residual Nol (Ideal)")
    plt.axvline(np.mean(residual_cb), color="orange", linestyle=":", linewidth=2, label=f"Rata-rata Residual (${np.mean(residual_cb):,.0f})")
    plt.xlabel("Residual Error [Harga Aktual - Prediksi] (USD)", fontsize=11, fontweight="bold")
    plt.ylabel("Densitas Frekuensi", fontsize=11, fontweight="bold")
    plt.title("Distribusi Residual Error Model CatBoost (Simetris & Terpusat di Nol)", fontsize=13, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(frameon=True)
    simpan_dua_folder("03_distribusi_residual_error.png")

    # KURVA 4: Visualisasi Rentang Kuantil 90% (Uncertainty Ribbon)
    plt.figure(figsize=(12, 6))
    # Urutkan 100 mobil uji berdasarkan harga aktual
    idx_urut = np.argsort(y_test[:100])
    y_100 = y_test[:100][idx_urut]
    pred_100 = pred_cb[:100][idx_urut]
    q10_100 = np.minimum(pred_q10[:100], pred_q90[:100])[idx_urut]
    q90_100 = np.maximum(pred_q10[:100], pred_q90[:100])[idx_urut]
    x_axis = np.arange(100)

    plt.fill_between(x_axis, q10_100, q90_100, color="#aec7e8", alpha=0.6, label="Rentang Wajar 90% [q10, q90]")
    plt.plot(x_axis, pred_100, color="#1f77b4", linewidth=1.8, label="Estimasi Titik CatBoost")
    plt.scatter(x_axis, y_100, color="#d62728", s=25, label="Harga Aktual Pasar", zorder=5)
    plt.xlabel("Sampel Mobil Uji (Diurutkan Berdasarkan Harga)", fontsize=11, fontweight="bold")
    plt.ylabel("Harga (USD)", fontsize=11, fontweight="bold")
    plt.title("Visualisasi Rentang Ketidakpastian Kuantil 90% pada Mobil Uji", fontsize=13, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(frameon=True)
    simpan_dua_folder("04_rentang_kuantil_uncertainty.png")

    # KURVA 5: Perbandingan R² Antara Seluruh Model (Diperbaiki: Tanpa Tabrakan Teks)
    fig, ax = plt.subplots(figsize=(10, 6))
    warna_r2 = ["#ff7f0e", "#2ca02c", "#1f77b4"]
    bars = ax.bar(df_hasil["model"], df_hasil["r2"], color=warna_r2, width=0.52, alpha=0.90, edgecolor="black", linewidth=0.8)
    ax.set_ylabel("Koefisien Determinasi (R²)", fontsize=11, fontweight="bold")
    ax.set_title("Perbandingan Daya Jelas (R²) Seluruh Model Regresi", fontsize=13, fontweight="bold")
    ax.set_ylim(-0.25, 1.05)
    ax.axhline(0, color="black", linewidth=1.0)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")

    for bar in bars:
        h = bar.get_height()
        if h >= 0:
            pos_y = h + 0.03
            va = "bottom"
        else:
            pos_y = h - 0.05
            va = "top"
        ax.text(bar.get_x() + bar.get_width()/2., pos_y, f"{h:.4f}", ha="center", va=va, fontsize=10, fontweight="bold")

    ax.tick_params(axis="x", pad=12)
    plt.xticks(rotation=15, ha="right", fontsize=10)
    simpan_dua_folder("05_perbandingan_r2_model.png")

    # KURVA 5B: Khusus 3 Model Regresi Utama Sesuai Proposal PBL (CatBoost vs XGBoost vs LightGBM)
    df_3model = df_hasil.copy()
    fig, ax = plt.subplots(figsize=(8, 6))
    warna_3m = ["#ff7f0e", "#2ca02c", "#1f77b4"]
    bars_3m = ax.bar(df_3model["model"], df_3model["r2"], color=warna_3m, width=0.45, alpha=0.92, edgecolor="black", linewidth=1.0)
    ax.set_ylabel("Koefisien Determinasi (R²)", fontsize=11, fontweight="bold")
    ax.set_title("Perbandingan 3 Model Regresi Utama (Sesuai Proposal PBL)", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")

    for bar in bars_3m:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., h + 0.02, f"{h:.4f} ({h*100:.1f}%)", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.tick_params(axis="x", pad=8)
    plt.xticks(fontsize=11, fontweight="bold")
    simpan_dua_folder("05b_perbandingan_3_model_utama.png")

    # KURVA 6: Komparasi Model Craigslist (222k) vs Model Big Data (1,07 Juta)
    plt.figure(figsize=(10, 5.5))
    kategori_komparasi = ["Volume Data (Ratusan Ribu)", "Test R² (x100 %)", "Test MAE (Ribuan USD)"]
    skor_cl = [2.228, 79.30, 3.448]
    skor_bd = [10.729, 85.89, 2.813]

    x_k = np.arange(len(kategori_komparasi))
    w_k = 0.35

    plt.bar(x_k - w_k/2, skor_cl, w_k, label="Model 1: Craigslist (222k baris)", color="#1f77b4", alpha=0.85)
    plt.bar(x_k + w_k/2, skor_bd, w_k, label="Model 2: Big Data (>1 Juta baris)", color="#2ca02c", alpha=0.85)
    plt.title("Komparasi Skalabilitas: Model Craigslist vs Model Big Data", fontsize=13, fontweight="bold")
    plt.xticks(x_k, kategori_komparasi, fontsize=10, fontweight="bold")
    plt.grid(True, linestyle="--", alpha=0.5, axis="y")
    plt.legend(frameon=True)
    simpan_dua_folder("06_komparasi_bigdata_vs_craigslist.png")

    durasi_total = time.time() - t0_all
    print(f"\nSeluruh benchmark dan 6 kurva visualisasi selesai dalam {durasi_total:.1f} detik ({durasi_total / 60:.2f} menit).")

if __name__ == "__main__":
    jalankan_benchmark_lengkap()
