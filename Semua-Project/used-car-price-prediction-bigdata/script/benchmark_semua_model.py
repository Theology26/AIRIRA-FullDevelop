import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from catboost import CatBoostRegressor
import xgboost as xgb
import lightgbm as lgb

import config
from metrik_evaluasi import hitung_metrik_kuantil, hitung_metrik_regresi
from tahap2_fitur import (
    FITUR_NUMERIK_BIGDATA,
    FITUR_NUMERIK_CRAIGSLIST,
    bagi_data_grup,
    fit_tabular_preprocessor,
    hitung_median_fit,
    muat_preprocessor_artifacts,
    susun_fitur_bigdata,
    susun_fitur_craigslist,
    tambah_fitur_catboost,
    transform_tabular_preprocessor,
)


def _bersihkan_figur_usang(folder_figur):
    """Menghapus figur lama versi v1 agar figur/ dan docs/figur/ sinkron."""
    usang = [
        "evaluasi.png",
        "fig_aktual_vs_prediksi.png",
        "fig_distribusi_harga.png",
        "fig_feature_importance.png",
        "fig_rentang_harga.png",
        "lightgbm_epoch.png",
        "random_forest_epoch.png",
        "ridge_epoch.png",
        "xgboost_epoch.png",
    ]
    for nama in usang:
        p = folder_figur / nama
        if p.exists():
            p.unlink()


def jalankan_benchmark_lengkap():
    t0_all = time.time()
    folder_figur = config.FIGUR_DIR
    folder_figur.mkdir(parents=True, exist_ok=True)
    folder_docs_figur = config.DOCS_DIR / "figur"
    folder_docs_figur.mkdir(parents=True, exist_ok=True)
    config.RUNS_DIR.mkdir(parents=True, exist_ok=True)

    _bersihkan_figur_usang(folder_figur)
    _bersihkan_figur_usang(folder_docs_figur)

    plt.rcParams.update({
        "axes.edgecolor": "#cccccc",
        "axes.linewidth": 0.8,
        "font.size": 10,
    })

    print("=" * 80)
    print("BENCHMARK LENGKAP & VISUALISASI XGBOOST + MULTI-MODEL + BIG DATA 1M")
    print("=" * 80)

    # --------------------------------------------------------------------------
    # 1. DATA & MODEL CRAIGSLIST (202.493 BARIS)
    # --------------------------------------------------------------------------
    df_cl = pd.read_parquet(config.DATA_CRAIGSLIST)
    fit_idx, val_idx, test_idx, grup_id, _ = bagi_data_grup(
        df_cl, target_col="price", test_size=0.20, val_size=0.15, random_state=42
    )
    print(f"Craigslist -> Total: {len(df_cl):,} | Fit: {len(fit_idx):,} | Val: {len(val_idx):,} | Test: {len(test_idx):,}")

    art_cl_path = config.MODEL_CL_DIR / "preprocessor_artifacts.json"
    if art_cl_path.exists():
        art_cl = muat_preprocessor_artifacts(art_cl_path)
        medians_cl = art_cl["medians"]
    else:
        medians_cl = hitung_median_fit(df_cl.iloc[fit_idx], FITUR_NUMERIK_CRAIGSLIST)

    X_fit_cl = susun_fitur_craigslist(df_cl.iloc[fit_idx], median_train=medians_cl)
    X_val_cl = susun_fitur_craigslist(df_cl.iloc[val_idx], median_train=medians_cl)
    X_test_cl = susun_fitur_craigslist(df_cl.iloc[test_idx], median_train=medians_cl)
    y_fit_cl = df_cl.iloc[fit_idx]["price"].astype(float).to_numpy()
    y_val_cl = df_cl.iloc[val_idx]["price"].astype(float).to_numpy()
    y_test_cl = df_cl.iloc[test_idx]["price"].astype(float).to_numpy()

    # Gunakan OOF encoding untuk X_fit agar tidak terjadi target leakage internal saat fit RF/Quantile/LearningCurve
    Xf_cl_mat, art_cl_oof = fit_tabular_preprocessor(X_fit_cl, y_fit_cl, grup_id[fit_idx])
    art_use_cl = art_cl if art_cl_path.exists() else art_cl_oof
    Xv_cl_mat = transform_tabular_preprocessor(X_val_cl, art_use_cl)
    Xt_cl_mat = transform_tabular_preprocessor(X_test_cl, art_use_cl)
    art_cl = art_use_cl

    hasil_model = []

    print("\n[1/5] Menguji Baseline Dummy (Median)...")
    t0 = time.time()
    dummy = DummyRegressor(strategy="median").fit(Xf_cl_mat, y_fit_cl)
    pred_dummy = dummy.predict(Xt_cl_mat)
    hasil_model.append({
        "model": "Baseline Dummy (Median)",
        **hitung_metrik_regresi(y_test_cl, pred_dummy, n_features=1),
        "durasi_detik": round(time.time() - t0, 2),
        "tipe": "Acuan Dasar",
    })

    print("[2/5] Menguji Random Forest Regressor...")
    t0 = time.time()
    rf = RandomForestRegressor(
        n_estimators=150, max_depth=18, min_samples_leaf=5, max_features=0.5, n_jobs=-1, random_state=42
    )
    rf.fit(Xf_cl_mat, y_fit_cl)
    pred_rf = rf.predict(Xt_cl_mat)
    hasil_model.append({
        "model": "Random Forest",
        **hitung_metrik_regresi(y_test_cl, pred_rf, n_features=Xf_cl_mat.shape[1]),
        "durasi_detik": round(time.time() - t0, 2),
        "tipe": "Ensemble Bagging (OOF TE/OHE)",
    })

    print("[3/5] Mengevaluasi XGBoost Regressor (Craigslist)...")
    t0 = time.time()
    model_xgb_cl = xgb.XGBRegressor()
    model_xgb_cl.load_model(bytearray((config.MODEL_CL_DIR / "xgboost_model.json").read_bytes()))
    pred_xgb_cl = model_xgb_cl.predict(Xt_cl_mat)
    hasil_model.append({
        "model": "XGBoost",
        **hitung_metrik_regresi(y_test_cl, pred_xgb_cl, n_features=Xf_cl_mat.shape[1]),
        "durasi_detik": round(time.time() - t0, 2),
        "tipe": "Histogram Gradient Boosting",
    })

    print("[4/5] Mengevaluasi LightGBM Regressor...")
    t0 = time.time()
    model_lgb_cl = lgb.Booster(model_str=(config.MODEL_CL_DIR / "lightgbm_model.txt").read_text(encoding="utf-8"))
    pred_lgb_cl = model_lgb_cl.predict(Xt_cl_mat)
    hasil_model.append({
        "model": "LightGBM",
        **hitung_metrik_regresi(y_test_cl, pred_lgb_cl, n_features=Xf_cl_mat.shape[1]),
        "durasi_detik": round(time.time() - t0, 2),
        "tipe": "Leaf-wise Histogram Boosting",
    })

    print("[5/5] Mengevaluasi CatBoost Regressor...")
    t0 = time.time()
    X_test_cb = tambah_fitur_catboost(X_test_cl) if art_cl.get("catboost_pakai_turunan") else X_test_cl
    cbm = CatBoostRegressor()
    cbm.load_model(str(config.MODEL_CL_DIR / "catboost_mean.cbm"))
    pred_cb_cl = cbm.predict(X_test_cb)
    hasil_model.append({
        "model": "CatBoost",
        **hitung_metrik_regresi(y_test_cl, pred_cb_cl, n_features=X_test_cb.shape[1]),
        "durasi_detik": round(time.time() - t0, 2),
        "tipe": "Ordered Boosting",
    })

    df_hasil = pd.DataFrame(hasil_model)
    with open(config.RUNS_DIR / "benchmark_semua_model.json", "w", encoding="utf-8") as f:
        json.dump(hasil_model, f, indent=2)

    # --------------------------------------------------------------------------
    # 2. DATA & MODEL BIG DATA (1.051.451 BARIS) + KURVA BELAJAR XGBOOST
    # --------------------------------------------------------------------------
    print("\nMemuat dataset & model XGBoost Big Data (>1 juta baris)...")
    df_bd = pd.read_parquet(config.DATA_BIGDATA)
    f_bd, v_bd, t_bd, g_bd, _ = bagi_data_grup(df_bd, target_col="price", test_size=0.20, val_size=0.10, random_state=42)
    art_bd = muat_preprocessor_artifacts(config.MODEL_BD_DIR / "preprocessor_artifacts.json")
    med_bd = art_bd["medians"]
    X_fit_bd = susun_fitur_bigdata(df_bd.iloc[f_bd], median_train=med_bd, sertakan_flag_hilang=True)
    X_val_bd = susun_fitur_bigdata(df_bd.iloc[v_bd], median_train=med_bd, sertakan_flag_hilang=True)
    X_test_bd = susun_fitur_bigdata(df_bd.iloc[t_bd], median_train=med_bd, sertakan_flag_hilang=True)
    y_fit_bd = df_bd.iloc[f_bd]["price"].astype(float).to_numpy()
    y_val_bd = df_bd.iloc[v_bd]["price"].astype(float).to_numpy()
    y_test_bd = df_bd.iloc[t_bd]["price"].astype(float).to_numpy()

    from tahap2_fitur import FITUR_KATEGORI_LOW_BIGDATA
    Xf_bd_mat, _ = fit_tabular_preprocessor(
        X_fit_bd,
        y_fit_bd,
        g_bd[f_bd],
        low_card_cols=FITUR_KATEGORI_LOW_BIGDATA,
        extra_num_cols=["odometer_missing"],
    )
    Xv_bd_mat = transform_tabular_preprocessor(X_val_bd, art_bd)
    Xt_bd_mat = transform_tabular_preprocessor(X_test_bd, art_bd)

    model_xgb_bd = xgb.XGBRegressor()
    model_xgb_bd.load_model(bytearray((config.MODEL_BD_DIR / "xgboost_model.json").read_bytes()))
    pred_xgb_bd = model_xgb_bd.predict(Xt_bd_mat)
    met_xgb_bd = hitung_metrik_regresi(y_test_bd, pred_xgb_bd, n_features=Xf_bd_mat.shape[1])

    # Latih XGBoost Kuantil (q10 & q90) pada Craigslist untuk visualisasi rentang XGBoost
    print("Melatih XGBoost Quantile (q10 & q90) di CUDA untuk figur rentang ketidakpastian...")
    try:
        xgb_dev = "cuda"
        xgb.XGBRegressor(n_estimators=2, device="cuda", tree_method="hist").fit(Xf_cl_mat[:32], y_fit_cl[:32], verbose=False)
    except Exception:
        xgb_dev = "cpu"

    q_kwargs = dict(
        n_estimators=1200, max_depth=8, learning_rate=0.04,
        subsample=0.85, colsample_bytree=0.80, tree_method="hist",
        device=xgb_dev, early_stopping_rounds=60, random_state=42,
    )
    xgb_q10 = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=0.10, **q_kwargs)
    xgb_q10.fit(Xf_cl_mat, y_fit_cl, eval_set=[(Xv_cl_mat, y_val_cl)], verbose=False)
    xgb_q90 = xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=0.90, **q_kwargs)
    xgb_q90.fit(Xf_cl_mat, y_fit_cl, eval_set=[(Xv_cl_mat, y_val_cl)], verbose=False)
    pred_xgb_q10 = xgb_q10.predict(Xt_cl_mat)
    pred_xgb_q90 = xgb_q90.predict(Xt_cl_mat)
    met_q_xgb = hitung_metrik_kuantil(y_test_cl, pred_xgb_q10, pred_xgb_q90)
    print(f"XGBoost Kuantil Test -> Cakupan 90%: {met_q_xgb['cakupan_90']:.2f}% | Lebar: ${met_q_xgb['lebar_rentang_usd']:,.2f}")

    # Kurva learning XGBoost (Train vs Val RMSE) pada Craigslist & Big Data
    print("Menghitung kurva konvergensi XGBoost (Train vs Validation RMSE)...")
    lc_cl = xgb.XGBRegressor(
        n_estimators=1500, max_depth=10, learning_rate=0.03,
        subsample=0.85, colsample_bytree=0.75, min_child_weight=5, reg_lambda=3.0,
        tree_method="hist", device=xgb_dev, early_stopping_rounds=100, random_state=42,
    )
    lc_cl.fit(Xf_cl_mat, y_fit_cl, eval_set=[(Xf_cl_mat, y_fit_cl), (Xv_cl_mat, y_val_cl)], verbose=False)
    hist_cl = lc_cl.evals_result()

    lc_bd = xgb.XGBRegressor(
        n_estimators=1500, max_depth=9, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.80,
        tree_method="hist", device=xgb_dev, early_stopping_rounds=80, random_state=42,
    )
    lc_bd.fit(Xf_bd_mat, y_fit_bd, eval_set=[(Xf_bd_mat, y_fit_bd), (Xv_bd_mat, y_val_bd)], verbose=False)
    hist_bd = lc_bd.evals_result()

    # Muat ringkasan Big Data 3 model & metrik Craigslist 3 model
    bd_3m_json = json.loads((config.RUNS_DIR / "hasil_evaluasi_bigdata_3model.json").read_text(encoding="utf-8"))["test"]
    cl_3m_json = json.loads((config.RUNS_DIR / "hasil_evaluasi_3model_lengkap.json").read_text(encoding="utf-8"))["test"]

    # --------------------------------------------------------------------------
    # 3. PEMBUATAN 11 GRAFIK PUBLIKASI (300 DPI) BERBASIS XGBOOST & MULTI-MODEL
    # --------------------------------------------------------------------------
    print("\nMembuat 11 grafik publikasi (300 DPI) ke figur/ dan docs/figur/...")

    def simpan_dua_folder(nama_file):
        p1 = folder_figur / nama_file
        p2 = folder_docs_figur / nama_file
        plt.tight_layout()
        plt.savefig(p1, dpi=300)
        plt.savefig(p2, dpi=300)
        plt.close()
        print(f"  Tersimpan: {nama_file}")

    # FIGUR 01: Komparasi MAE, RMSE, MedAE (5 Model Craigslist)
    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(df_hasil))
    w = 0.26
    b1 = ax.bar(x - w, df_hasil["mae"], w, label="MAE (USD)", color="#1f77b4", alpha=0.88)
    b2 = ax.bar(x, df_hasil["rmse"], w, label="RMSE (USD)", color="#d62728", alpha=0.88)
    b3 = ax.bar(x + w, df_hasil["medae"], w, label="MedAE (USD)", color="#2ca02c", alpha=0.88)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 150, f"${h:,.0f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_ylabel("Nilai Error (USD)", fontweight="bold")
    ax.set_title("01. Komparasi MAE, RMSE, dan MedAE Seluruh Model (Craigslist v3 - Sacred Test)", fontsize=12.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(df_hasil["model"], rotation=12, ha="right")
    ax.grid(True, linestyle="--", alpha=0.45, axis="y")
    ax.legend(frameon=True)
    simpan_dua_folder("01_komparasi_model_rmse_mae.png")

    # FIGUR 02: Scatter Aktual vs Prediksi XGBoost (Craigslist 202k vs Big Data 1.05M)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    rng = np.random.default_rng(42)
    idx_cl = rng.choice(len(y_test_cl), size=min(5000, len(y_test_cl)), replace=False)
    idx_bd = rng.choice(len(y_test_bd), size=min(5000, len(y_test_bd)), replace=False)
    met_xgb_cl = df_hasil[df_hasil["model"] == "XGBoost"].iloc[0]

    for ax, yt_s, yp_s, judul, color in [
        (axes[0], y_test_cl[idx_cl], pred_xgb_cl[idx_cl],
         f"XGBoost Craigslist (40.308 Test)\nR² = {met_xgb_cl['r2']:.4f} | MAE = ${met_xgb_cl['mae']:,.0f} | MdAPE = {met_xgb_cl['mdape_pct']:.2f}%", "#1f77b4"),
        (axes[1], y_test_bd[idx_bd], pred_xgb_bd[idx_bd],
         f"XGBoost Big Data 1.05M (211.161 Test)\nR² = {met_xgb_bd['r2']:.4f} | MAE = ${met_xgb_bd['mae']:,.0f} | MdAPE = {met_xgb_bd['mdape_pct']:.2f}%", "#2ca02c"),
    ]:
        ax.scatter(yt_s, yp_s, alpha=0.28, color=color, s=16, edgecolors="none")
        ax.plot([0, 95000], [0, 95000], "r--", linewidth=2, label="Garis Ideal (y = x)")
        ax.set_xlabel("Harga Aktual (USD)", fontweight="bold")
        ax.set_ylabel("Harga Prediksi XGBoost (USD)", fontweight="bold")
        ax.set_title(judul, fontsize=11.5, fontweight="bold")
        ax.set_xlim(0, 95000)
        ax.set_ylim(0, 95000)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(frameon=True)
    fig.suptitle("02. Scatter Plot Harga Aktual vs Prediksi XGBoost (Craigslist vs Big Data >1 Juta Baris)", fontsize=13, fontweight="bold")
    simpan_dua_folder("02_scatter_aktual_vs_prediksi.png")

    # FIGUR 03: Distribusi Residual Error XGBoost (Craigslist & Big Data 1.05M)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    for ax, res_arr, judul, col in [
        (axes[0], y_test_cl - pred_xgb_cl, "XGBoost Craigslist (40.308 Test)", "#1f77b4"),
        (axes[1], y_test_bd - pred_xgb_bd, "XGBoost Big Data 1.05M (211.161 Test)", "#2ca02c"),
    ]:
        res_clip = np.clip(res_arr, -20000, 20000)
        sns.histplot(res_clip, bins=60, kde=True, color=col, stat="density", alpha=0.55, ax=ax)
        ax.axvline(0, color="red", linestyle="--", linewidth=2, label="Residual Nol (Ideal)")
        ax.axvline(np.mean(res_arr), color="orange", linestyle=":", linewidth=2, label=f"Mean Bias (${np.mean(res_arr):,.0f})")
        ax.axvline(np.median(res_arr), color="purple", linestyle="-.", linewidth=1.8, label=f"Median (${np.median(res_arr):,.0f})")
        ax.set_xlabel("Residual [Aktual - Prediksi XGBoost] (USD)", fontweight="bold")
        ax.set_ylabel("Densitas Frekuensi", fontweight="bold")
        ax.set_title(judul, fontsize=11.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(frameon=True, fontsize=8.5)
    fig.suptitle("03. Distribusi Residual Error Model XGBoost", fontsize=13, fontweight="bold")
    simpan_dua_folder("03_distribusi_residual_error.png")

    # FIGUR 04: Rentang Ketidakpastian Kuantil XGBoost [q10, q90]
    plt.figure(figsize=(12, 6))
    idx_urut = np.argsort(y_test_cl[:100])
    y_100 = y_test_cl[:100][idx_urut]
    pred_100 = pred_xgb_cl[:100][idx_urut]
    q10_100 = np.minimum(pred_xgb_q10[:100], pred_xgb_q90[:100])[idx_urut]
    q90_100 = np.maximum(pred_xgb_q10[:100], pred_xgb_q90[:100])[idx_urut]
    x_axis = np.arange(100)
    plt.fill_between(x_axis, q10_100, q90_100, color="#aec7e8", alpha=0.65, label="Interval Nominal 80% XGBoost [q10, q90]")
    plt.plot(x_axis, pred_100, color="#1f77b4", linewidth=1.8, label="Estimasi Titik XGBoost")
    plt.scatter(x_axis, y_100, color="#d62728", s=26, label="Harga Aktual Pasar", zorder=5)
    plt.xlabel("Sampel 100 Mobil Uji (Diurutkan Berdasarkan Harga Aktual)", fontweight="bold")
    plt.ylabel("Harga (USD)", fontweight="bold")
    plt.title(
        f"04. Interval Ketidakpastian Nominal 80% XGBoost [q10, q90] (Cakupan Empiris: {met_q_xgb['cakupan_90']:.2f}%, Lebar: ${met_q_xgb['lebar_rentang_usd']:,.0f})",
        fontsize=11.5, fontweight="bold",
    )
    plt.grid(True, linestyle="--", alpha=0.45)
    plt.legend(frameon=True)
    simpan_dua_folder("04_rentang_kuantil_uncertainty.png")

    # FIGUR 05: Perbandingan R² & Adjusted R² (5 Model Craigslist)
    fig, ax = plt.subplots(figsize=(10, 6))
    x5 = np.arange(len(df_hasil))
    w5 = 0.36
    br1 = ax.bar(x5 - w5 / 2, df_hasil["r2"], w5, label="R²", color="#1f77b4", alpha=0.90, edgecolor="black", linewidth=0.6)
    br2 = ax.bar(x5 + w5 / 2, df_hasil["adj_r2"], w5, label="Adjusted R²", color="#ff7f0e", alpha=0.90, edgecolor="black", linewidth=0.6)
    for bar in br1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + (0.025 if h >= 0 else -0.045), f"{h:.4f}", ha="center", va="bottom" if h >= 0 else "top", fontsize=9, fontweight="bold")
    ax.set_ylabel("Skor Determinasi", fontweight="bold")
    ax.set_title("05. Perbandingan R² dan Adjusted R² Seluruh Model (Craigslist v3)", fontsize=13, fontweight="bold")
    ax.set_ylim(-0.22, 1.05)
    ax.axhline(0, color="black", linewidth=1.0)
    ax.set_xticks(x5)
    ax.set_xticklabels(df_hasil["model"], rotation=12, ha="right")
    ax.grid(True, linestyle="--", alpha=0.45, axis="y")
    ax.legend(frameon=True)
    simpan_dua_folder("05_perbandingan_r2_model.png")

    # FIGUR 05B: Komparasi 3 Model Utama (Craigslist 202k vs Big Data 1.05M)
    models_3 = ["XGBoost", "LightGBM", "CatBoost"]
    r2_cl_3 = [cl_3m_json[m]["r2"] for m in models_3]
    r2_bd_3 = [bd_3m_json[m]["r2"] for m in models_3]
    mae_cl_3 = [cl_3m_json[m]["mae"] for m in models_3]
    mae_bd_3 = [bd_3m_json[m]["mae"] for m in models_3]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.8))
    xm = np.arange(len(models_3))
    wm = 0.35
    b_cl = axes[0].bar(xm - wm / 2, r2_cl_3, wm, label="Craigslist (202k)", color="#1f77b4", alpha=0.88)
    b_bd = axes[0].bar(xm + wm / 2, r2_bd_3, wm, label="Big Data (1.05M)", color="#2ca02c", alpha=0.88)
    for b in list(b_cl) + list(b_bd):
        v = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.4f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[0].set_ylim(0.75, 0.96)
    axes[0].set_xticks(xm)
    axes[0].set_xticklabels(models_3, fontweight="bold")
    axes[0].set_ylabel("R² Score (Lebih tinggi lebih baik)", fontweight="bold")
    axes[0].set_title("Perbandingan R²: Craigslist vs Big Data", fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.45, axis="y")
    axes[0].legend(frameon=True)

    m_cl = axes[1].bar(xm - wm / 2, mae_cl_3, wm, label="Craigslist (202k)", color="#1f77b4", alpha=0.88)
    m_bd = axes[1].bar(xm + wm / 2, mae_bd_3, wm, label="Big Data (1.05M)", color="#2ca02c", alpha=0.88)
    for b in list(m_cl) + list(m_bd):
        v = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, v + 35, f"${v:,.0f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    axes[1].set_ylim(0, 3400)
    axes[1].set_xticks(xm)
    axes[1].set_xticklabels(models_3, fontweight="bold")
    axes[1].set_ylabel("MAE USD (Lebih rendah lebih baik)", fontweight="bold")
    axes[1].set_title("Perbandingan MAE: Craigslist vs Big Data", fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.45, axis="y")
    axes[1].legend(frameon=True)
    fig.suptitle("05b. Perbandingan 3 Model Utama: Craigslist v3 vs Big Data 1.05 Juta Baris", fontsize=13, fontweight="bold")
    simpan_dua_folder("05b_perbandingan_3_model_utama.png")

    # FIGUR 06: Skalabilitas Lengkap XGBoost (Craigslist 202k vs Big Data 1.05M)
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.5))
    panel_skala = [
        ("mae", "MAE (USD) - Lebih rendah lebih baik", "${:,.0f}"),
        ("rmse", "RMSE (USD) - Lebih rendah lebih baik", "${:,.0f}"),
        ("r2", "R² Score - Lebih tinggi lebih baik", "{:.4f}"),
        ("mdape_pct", "MdAPE (%) - Lebih rendah lebih baik", "{:.2f}%"),
        ("rmsle", "RMSLE - Lebih rendah lebih baik", "{:.4f}"),
        ("within_20_pct", "Akurasi Within ±20% (%) - Lebih tinggi lebih baik", "{:.2f}%"),
    ]
    for ax, (key, judul, fmt) in zip(axes.ravel(), panel_skala):
        vals = [cl_3m_json["XGBoost"][key], bd_3m_json["XGBoost"][key]]
        bars_s = ax.bar(["Craigslist\n(202.493 baris)", "Big Data\n(1.051.451 baris)"], vals, color=["#1f77b4", "#2ca02c"], width=0.5, alpha=0.9)
        ax.set_title(judul, fontsize=10.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.45, axis="y")
        ax.set_ylim(0, max(vals) * 1.22)
        for b in bars_s:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v * 1.03, fmt.format(v), ha="center", va="bottom", fontsize=10, fontweight="bold")
    fig.suptitle("06. Dampak Skalabilitas Big Data pada Model Utama XGBoost (202k vs 1.05 Juta Baris)", fontsize=13, fontweight="bold")
    simpan_dua_folder("06_komparasi_bigdata_vs_craigslist.png")

    # FIGUR 07: Dashboard 8 Metrik Tambahan (Di Luar R² & MAE)
    fig, axes = plt.subplots(2, 4, figsize=(17, 9))
    metrik_plot = [
        ("medae", "MedAE (USD)", "Lebih rendah lebih baik", "#1f77b4"),
        ("mape_pct", "MAPE (%)", "Lebih rendah lebih baik", "#ff7f0e"),
        ("mdape_pct", "MdAPE (%)", "Lebih rendah lebih baik", "#d62728"),
        ("smape_pct", "sMAPE (%)", "Lebih rendah lebih baik", "#8c564b"),
        ("rmsle", "RMSLE", "Lebih rendah lebih baik", "#9467bd"),
        ("p95_error", "P95 Abs Error (USD)", "Lebih rendah lebih baik", "#e377c2"),
        ("within_15_pct", "Within ±15% (%)", "Lebih tinggi lebih baik", "#17becf"),
        ("within_20_pct", "Within ±20% (%)", "Lebih tinggi lebih baik", "#2ca02c"),
    ]
    short_labels = ["Dummy", "RF", "XGBoost", "LightGBM", "CatBoost"]
    for ax, (col, judul, sub, warna) in zip(axes.ravel(), metrik_plot):
        bars_m = ax.bar(short_labels, df_hasil[col], color=warna, alpha=0.86, edgecolor="black", linewidth=0.6)
        ax.set_title(f"{judul}\n({sub})", fontsize=10, fontweight="bold")
        ax.tick_params(axis="x", rotation=18, labelsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.45, axis="y")
        ax.set_ylim(0, df_hasil[col].max() * 1.18)
        for b in bars_m:
            v = b.get_height()
            lbl = f"{v:,.0f}" if col in {"medae", "p95_error"} else f"{v:,.2f}"
            ax.text(b.get_x() + b.get_width() / 2, v * 1.02, lbl, ha="center", va="bottom", fontsize=8, fontweight="bold")
    fig.suptitle("07. Evaluasi 8 Metrik Tambahan Di Luar R² & MAE (Seluruh Model Craigslist v3)", fontsize=13.5, fontweight="bold")
    simpan_dua_folder("07_komparasi_metrik_tambahan.png")

    # FIGUR 08: Feature Importance XGBoost (Craigslist vs Big Data 1.05M)
    fig, axes = plt.subplots(1, 2, figsize=(15, 7))
    for ax, mdl, fnames, judul, col in [
        (axes[0], model_xgb_cl, art_cl["feature_names"], "Top 15 Fitur XGBoost - Craigslist (77 Fitur)", "#1f77b4"),
        (axes[1], model_xgb_bd, art_bd["feature_names"], "Top 15 Fitur XGBoost - Big Data 1.05M (58 Fitur)", "#2ca02c"),
    ]:
        imp = mdl.feature_importances_
        idx_top = np.argsort(imp)[-15:]
        names_top = [fnames[i] for i in idx_top]
        vals_top = imp[idx_top]
        ax.barh(names_top, vals_top, color=col, alpha=0.88, edgecolor="black", linewidth=0.5)
        ax.set_title(judul, fontsize=11.5, fontweight="bold")
        ax.set_xlabel("Importance Score (Gain Ratio)", fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.45, axis="x")
    fig.suptitle("08. Feature Importance Model XGBoost (Craigslist & Big Data)", fontsize=13, fontweight="bold")
    simpan_dua_folder("08_feature_importance_xgboost.png")

    # FIGUR 09: Learning Curve XGBoost (Train vs Validation RMSE)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.8))
    for ax, hist, best_it, judul in [
        (axes[0], hist_cl, lc_cl.best_iteration, "XGBoost Learning Curve - Craigslist v3"),
        (axes[1], hist_bd, lc_bd.best_iteration, "XGBoost Learning Curve - Big Data 1.05M"),
    ]:
        tr_rmse = hist["validation_0"]["rmse"]
        va_rmse = hist["validation_1"]["rmse"]
        ep = np.arange(1, len(tr_rmse) + 1)
        ax.plot(ep, tr_rmse, label="Train Fit RMSE", color="#1f77b4", linewidth=1.8)
        ax.plot(ep, va_rmse, label="Validation RMSE", color="#d62728", linewidth=1.8)
        ax.axvline(best_it + 1, color="#2ca02c", linestyle="--", linewidth=1.6, label=f"Best Iter ({best_it+1}): ${va_rmse[best_it]:,.0f}")
        ax.set_xlabel("Iterasi Boosting (Trees)", fontweight="bold")
        ax.set_ylabel("RMSE (USD)", fontweight="bold")
        ax.set_title(judul, fontsize=11.5, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(frameon=True)
    fig.suptitle("09. Kurva Konvergensi Pelatihan XGBoost (Train Fit vs Validation)", fontsize=13, fontweight="bold")
    simpan_dua_folder("09_learning_curve_xgboost.png")

    # FIGUR 10: Distribusi Harga Dataset & Error Segmen XGBoost (Big Data 1.05M)
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.4))
    axes[0].hist(y_test_cl, bins=40, density=True, alpha=0.55, color="#1f77b4", label="Craigslist (202k)")
    axes[0].hist(y_test_bd, bins=40, density=True, alpha=0.50, color="#2ca02c", label="Big Data (1.05M)")
    axes[0].set_xlabel("Harga Aktual (USD)", fontweight="bold")
    axes[0].set_ylabel("Densitas", fontweight="bold")
    axes[0].set_title("Distribusi Harga Dataset Bersih v3", fontsize=11, fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.45)
    axes[0].legend(frameon=True)

    df_seg = pd.DataFrame({
        "price": y_test_bd,
        "pred": pred_xgb_bd,
        "year": X_test_bd["year"].to_numpy(),
    })
    df_seg["abs_err"] = np.abs(df_seg["price"] - df_seg["pred"])
    df_seg["ape"] = df_seg["abs_err"] / df_seg["price"] * 100.0
    df_seg["bracket"] = pd.cut(
        df_seg["price"],
        bins=[0, 10000, 20000, 35000, 100000],
        labels=["1k-10k USD", "10k-20k USD", "20k-35k USD", ">35k USD"],
    )
    seg_p = df_seg.groupby("bracket", observed=False)["ape"].median()
    bars_sp = axes[1].bar(seg_p.index.astype(str), seg_p.values, color="#ff7f0e", alpha=0.88, edgecolor="black", linewidth=0.6)
    for b in bars_sp:
        v = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.2f}%", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[1].set_xlabel("Segmen Harga Mobil", fontweight="bold")
    axes[1].set_ylabel("MdAPE (%)", fontweight="bold")
    axes[1].set_title("XGBoost Big Data: MdAPE per Segmen Harga", fontsize=11, fontweight="bold")
    axes[1].set_ylim(0, seg_p.max() * 1.25)
    axes[1].grid(True, linestyle="--", alpha=0.45, axis="y")

    df_seg["era"] = pd.cut(
        df_seg["year"],
        bins=[1989, 2009, 2015, 2026],
        labels=["1990-2009", "2010-2015", "2016-2026"],
    )
    seg_y = df_seg.groupby("era", observed=False)["abs_err"].mean()
    bars_sy = axes[2].bar(seg_y.index.astype(str), seg_y.values, color="#9467bd", alpha=0.88, edgecolor="black", linewidth=0.6)
    for b in bars_sy:
        v = b.get_height()
        axes[2].text(b.get_x() + b.get_width() / 2, v + 60, f"${v:,.0f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[2].set_xlabel("Kelompok Tahun Produksi", fontweight="bold")
    axes[2].set_ylabel("MAE (USD)", fontweight="bold")
    axes[2].set_title("XGBoost Big Data: MAE per Era Tahun", fontsize=11, fontweight="bold")
    axes[2].set_ylim(0, seg_y.max() * 1.22)
    axes[2].grid(True, linestyle="--", alpha=0.45, axis="y")

    fig.suptitle("10. Distribusi Harga & Analisis Error Segmen Model XGBoost", fontsize=13, fontweight="bold")
    simpan_dua_folder("10_distribusi_harga_dan_error_segmen.png")

    print(f"\nSeluruh 11 grafik XGBoost & multi-model selesai dalam {time.time() - t0_all:.1f} detik.")
    return hasil_model


if __name__ == "__main__":
    jalankan_benchmark_lengkap()
