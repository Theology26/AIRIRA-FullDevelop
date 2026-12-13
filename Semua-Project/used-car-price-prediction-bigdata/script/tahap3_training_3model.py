import json
import time
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
import xgboost as xgb
import lightgbm as lgb

import config
from metrik_evaluasi import hitung_metrik_kuantil, hitung_metrik_regresi
from tahap2_fitur import (
    FITUR_KATEGORI_CRAIGSLIST,
    FITUR_NUMERIK_CRAIGSLIST,
    SEMUA_FITUR_CRAIGSLIST,
    bagi_data_grup,
    fit_tabular_preprocessor,
    hitung_median_fit,
    simpan_preprocessor_artifacts,
    susun_fitur_craigslist,
    tambah_fitur_catboost,
    transform_tabular_preprocessor,
)


def latih_tiga_model_utama():
    t0_all = time.time()
    folder_model = config.MODEL_CL_DIR
    folder_model.mkdir(parents=True, exist_ok=True)
    config.RUNS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("TAHAP 3 (REVISI v3): PELATIHAN 3 MODEL REGRESI UTAMA")
    print("Model Utama : CatBoost, XGBoost (CUDA), LightGBM")
    print("Split Data  : GroupShuffleSplit 3-Partisi (Train Fit / Val / Sacred Test)")
    print("Metrik      : MAE, RMSE, MedAE, R2, Adj R2, MAPE, MdAPE, sMAPE, RMSLE,")
    print("              P95 Error, Within +/-15% & +/-20%, MBE, Cakupan & Pinball")
    print("=" * 80)

    # 1. Pemuatan Dataset Bersih v3
    jalur_data = config.DATA_CRAIGSLIST
    print(f"\nMembaca dataset: {jalur_data}")
    df = pd.read_parquet(jalur_data)
    print(f"Total baris data bersih: {len(df):,}")

    # 2. Pembagian Data Berbasis Grup VIN (Anti-Leakage 3 Partisi)
    fit_idx, val_idx, test_idx, grup_id, split_info = bagi_data_grup(
        df, target_col="price", test_size=0.20, val_size=0.15, random_state=42
    )
    print(
        f"Partisi Data -> Fit: {split_info['n_fit']:,} ({split_info['proporsi_fit_pct']}%) | "
        f"Val: {split_info['n_val']:,} ({split_info['proporsi_val_pct']}%) | "
        f"Test: {split_info['n_test']:,} ({split_info['proporsi_test_pct']}%)"
    )
    print(
        f"Verifikasi Anti-Leakage -> Irisan Fit-Val={split_info['irisan_fit_val']}, "
        f"Fit-Test={split_info['irisan_fit_test']}, Val-Test={split_info['irisan_val_test']}"
    )

    with open(config.RUNS_DIR / "split_manifest.json", "w", encoding="utf-8") as f:
        json.dump(split_info, f, indent=2)

    # 3. Penyusunan Fitur & Imputasi Median Khusus dari Train Fit
    medians = hitung_median_fit(df.iloc[fit_idx], FITUR_NUMERIK_CRAIGSLIST)
    X_fit = susun_fitur_craigslist(df.iloc[fit_idx], median_train=medians)
    X_val = susun_fitur_craigslist(df.iloc[val_idx], median_train=medians)
    X_test = susun_fitur_craigslist(df.iloc[test_idx], median_train=medians)

    y_fit = df.iloc[fit_idx]["price"].astype(float).to_numpy()
    y_val = df.iloc[val_idx]["price"].astype(float).to_numpy()
    y_test = df.iloc[test_idx]["price"].astype(float).to_numpy()

    # 4. Preprocessing Tabular (OOF GroupKFold Target Encoding + Frequency + OHE) untuk XGBoost & LightGBM
    print("\nMenyiapkan preprocessing tabular bebas kebocoran (OOF Target Encoding + OHE)...")
    X_fit_mat, artifacts = fit_tabular_preprocessor(X_fit, y_fit, grup_id[fit_idx], smooth=20.0, n_splits=5)
    artifacts["medians"] = medians
    artifacts["catboost_pakai_turunan"] = True
    X_val_mat = transform_tabular_preprocessor(X_val, artifacts)
    X_test_mat = transform_tabular_preprocessor(X_test, artifacts)
    simpan_preprocessor_artifacts(artifacts, folder_model / "preprocessor_artifacts.json")
    print(f"Dimensi matriks fitur tabular: {X_fit_mat.shape[1]} kolom")

    X_fit_cb = tambah_fitur_catboost(X_fit)
    X_val_cb = tambah_fitur_catboost(X_val)
    X_test_cb = tambah_fitur_catboost(X_test)
    cats_cb = FITUR_KATEGORI_CRAIGSLIST + ["brand_model"]

    hasil_evaluasi = {}
    hasil_validasi = {}

    # ==========================================================================
    # MODEL 1: CATBOOST REGRESSOR (Depth 10 + Fitur Turunan + Early Stopping)
    # ==========================================================================
    print("\n" + "-" * 80)
    print("[1/3] Melatih MODEL UTAMA 1: CatBoost Regressor (Depth 10 + Early Stopping)...")
    print("-" * 80)
    params_cb_mean = {
        "iterations": 2000,
        "depth": 10,
        "learning_rate": 0.05,
        "l2_leaf_reg": 1,
        "random_seed": 42,
        "thread_count": -1,
        "early_stopping_rounds": 100,
        "verbose": 250,
        "cat_features": cats_cb,
    }
    t0 = time.time()
    cb_mean = CatBoostRegressor(loss_function="RMSE", **params_cb_mean)
    cb_mean.fit(X_fit_cb, y_fit, eval_set=(X_val_cb, y_val), use_best_model=True)
    cb_mean.save_model(str(folder_model / "catboost_mean.cbm"))
    waktu_cb = time.time() - t0

    params_cb_q = {
        "iterations": 1000,
        "depth": 8,
        "learning_rate": 0.06,
        "l2_leaf_reg": 2,
        "random_seed": 42,
        "thread_count": -1,
        "early_stopping_rounds": 80,
        "verbose": 250,
        "cat_features": cats_cb,
    }
    print("Melatih CatBoost Kuantil q10...")
    cb_q10 = CatBoostRegressor(loss_function="Quantile:alpha=0.10", **params_cb_q)
    cb_q10.fit(X_fit_cb, y_fit, eval_set=(X_val_cb, y_val), use_best_model=True)
    cb_q10.save_model(str(folder_model / "catboost_q10.cbm"))

    print("Melatih CatBoost Kuantil q90...")
    cb_q90 = CatBoostRegressor(loss_function="Quantile:alpha=0.90", **params_cb_q)
    cb_q90.fit(X_fit_cb, y_fit, eval_set=(X_val_cb, y_val), use_best_model=True)
    cb_q90.save_model(str(folder_model / "catboost_q90.cbm"))

    val_pred_cb = cb_mean.predict(X_val_cb)
    test_pred_cb = cb_mean.predict(X_test_cb)
    test_q10 = cb_q10.predict(X_test_cb)
    test_q90 = cb_q90.predict(X_test_cb)

    met_val_cb = hitung_metrik_regresi(y_val, val_pred_cb, n_features=X_fit_cb.shape[1])
    met_test_cb = hitung_metrik_regresi(y_test, test_pred_cb, n_features=X_fit_cb.shape[1])
    met_q_cb = hitung_metrik_kuantil(y_test, test_q10, test_q90)

    hasil_validasi["CatBoost"] = met_val_cb
    hasil_evaluasi["CatBoost"] = {
        **met_test_cb,
        **met_q_cb,
        "best_iteration": int(cb_mean.get_best_iteration()),
        "waktu_detik": round(waktu_cb, 2),
        "tipe": "Ordered Boosting Depth 10 (CPU Multi-Thread)",
        "parameter": {"iterations": 2000, "depth": 10, "learning_rate": 0.05, "l2_leaf_reg": 1},
    }
    print(
        f"CatBoost Test -> MAE: ${met_test_cb['mae']:,.2f} | RMSE: ${met_test_cb['rmse']:,.2f} | "
        f"R2: {met_test_cb['r2']:.4f} | MdAPE: {met_test_cb['mdape_pct']:.2f}% | "
        f"RMSLE: {met_test_cb['rmsle']:.4f} | Within 20%: {met_test_cb['within_20_pct']:.2f}% | "
        f"Cakupan 90%: {met_q_cb['cakupan_90']:.2f}%"
    )

    # ==========================================================================
    # MODEL 2: XGBOOST REGRESSOR (CUDA + OOF Target Encoding + OHE)
    # ==========================================================================
    print("\n" + "-" * 80)
    print("[2/3] Melatih MODEL UTAMA 2: XGBoost Regressor (Tuned + Early Stopping)...")
    print("-" * 80)
    xgb_params = {
        "n_estimators": 2500,
        "max_depth": 10,
        "learning_rate": 0.03,
        "subsample": 0.85,
        "colsample_bytree": 0.75,
        "min_child_weight": 5,
        "reg_lambda": 3.0,
        "tree_method": "hist",
        "early_stopping_rounds": 100,
        "random_state": 42,
    }
    t0 = time.time()
    try:
        model_xgb = xgb.XGBRegressor(device="cuda", **xgb_params)
        model_xgb.fit(X_fit_mat, y_fit, eval_set=[(X_val_mat, y_val)], verbose=False)
        xgb_tipe = "Histogram Gradient Boosting (CUDA + OOF TE/OHE)"
    except Exception:
        model_xgb = xgb.XGBRegressor(n_jobs=-1, **xgb_params)
        model_xgb.fit(X_fit_mat, y_fit, eval_set=[(X_val_mat, y_val)], verbose=False)
        xgb_tipe = "Histogram Gradient Boosting (CPU + OOF TE/OHE)"

    waktu_xgb = time.time() - t0
    model_xgb.save_model(str(folder_model / "xgboost_model.json"))

    val_pred_xgb = model_xgb.predict(X_val_mat)
    test_pred_xgb = model_xgb.predict(X_test_mat)
    met_val_xgb = hitung_metrik_regresi(y_val, val_pred_xgb, n_features=X_fit_mat.shape[1])
    met_test_xgb = hitung_metrik_regresi(y_test, test_pred_xgb, n_features=X_fit_mat.shape[1])

    hasil_validasi["XGBoost"] = met_val_xgb
    hasil_evaluasi["XGBoost"] = {
        **met_test_xgb,
        "cakupan_90": "N/A",
        "best_iteration": int(model_xgb.best_iteration),
        "waktu_detik": round(waktu_xgb, 2),
        "tipe": xgb_tipe,
        "parameter": {k: v for k, v in xgb_params.items() if k not in {"tree_method", "early_stopping_rounds", "random_state"}},
    }
    print(
        f"XGBoost Test  -> MAE: ${met_test_xgb['mae']:,.2f} | RMSE: ${met_test_xgb['rmse']:,.2f} | "
        f"R2: {met_test_xgb['r2']:.4f} | MdAPE: {met_test_xgb['mdape_pct']:.2f}% | "
        f"RMSLE: {met_test_xgb['rmsle']:.4f} | Within 20%: {met_test_xgb['within_20_pct']:.2f}%"
    )

    # ==========================================================================
    # MODEL 3: LIGHTGBM REGRESSOR (Tuned + OOF Target Encoding + OHE)
    # ==========================================================================
    print("\n" + "-" * 80)
    print("[3/3] Melatih MODEL UTAMA 3: LightGBM Regressor (Tuned + Early Stopping)...")
    print("-" * 80)
    lgb_params = {
        "n_estimators": 2500,
        "num_leaves": 255,
        "max_depth": 12,
        "learning_rate": 0.03,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.75,
        "min_child_samples": 25,
        "reg_lambda": 5.0,
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": -1,
    }
    t0 = time.time()
    model_lgb = lgb.LGBMRegressor(**lgb_params)
    model_lgb.fit(
        X_fit_mat,
        y_fit,
        eval_set=[(X_val_mat, y_val)],
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    waktu_lgb = time.time() - t0
    model_lgb.booster_.save_model(str(folder_model / "lightgbm_model.txt"))

    val_pred_lgb = model_lgb.predict(X_val_mat)
    test_pred_lgb = model_lgb.predict(X_test_mat)
    met_val_lgb = hitung_metrik_regresi(y_val, val_pred_lgb, n_features=X_fit_mat.shape[1])
    met_test_lgb = hitung_metrik_regresi(y_test, test_pred_lgb, n_features=X_fit_mat.shape[1])

    hasil_validasi["LightGBM"] = met_val_lgb
    hasil_evaluasi["LightGBM"] = {
        **met_test_lgb,
        "cakupan_90": "N/A",
        "best_iteration": int(model_lgb.best_iteration_),
        "waktu_detik": round(waktu_lgb, 2),
        "tipe": "Leaf-wise Histogram Boosting (OOF TE/OHE)",
        "parameter": {k: v for k, v in lgb_params.items() if k not in {"random_state", "n_jobs", "verbosity"}},
    }
    print(
        f"LightGBM Test -> MAE: ${met_test_lgb['mae']:,.2f} | RMSE: ${met_test_lgb['rmse']:,.2f} | "
        f"R2: {met_test_lgb['r2']:.4f} | MdAPE: {met_test_lgb['mdape_pct']:.2f}% | "
        f"RMSLE: {met_test_lgb['rmsle']:.4f} | Within 20%: {met_test_lgb['within_20_pct']:.2f}%"
    )

    # Simpan laporan lengkap
    laporan_lengkap = {
        "dataset": str(jalur_data.name),
        "split": split_info,
        "validasi": hasil_validasi,
        "test": hasil_evaluasi,
    }
    with open(folder_model / "hasil_evaluasi_3model.json", "w", encoding="utf-8") as f:
        json.dump(hasil_evaluasi, f, indent=2)
    with open(config.RUNS_DIR / "hasil_evaluasi_3model_lengkap.json", "w", encoding="utf-8") as f:
        json.dump(laporan_lengkap, f, indent=2)

    cols_tampil = [
        "mae", "rmse", "medae", "r2", "adj_r2",
        "mape_pct", "mdape_pct", "smape_pct", "rmsle",
        "within_15_pct", "within_20_pct", "p95_error", "mbe", "waktu_detik",
    ]
    df_tabel = pd.DataFrame(hasil_evaluasi).T
    print("\n" + "=" * 80)
    print("TABEL EVALUASI LENGKAP TIGA MODEL UTAMA PADA SACRED TEST SET")
    print("=" * 80)
    print(df_tabel[cols_tampil].to_string())
    print("=" * 80)

    durasi_total = time.time() - t0_all
    print(f"\nSeluruh pelatihan & evaluasi 3 model selesai dalam {durasi_total:.1f} detik.")
    return hasil_evaluasi


if __name__ == "__main__":
    latih_tiga_model_utama()
