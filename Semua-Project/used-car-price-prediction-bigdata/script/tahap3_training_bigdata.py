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
    FITUR_KATEGORI_BIGDATA,
    FITUR_KATEGORI_LOW_BIGDATA,
    FITUR_NUMERIK_BIGDATA,
    bagi_data_grup,
    fit_tabular_preprocessor,
    hitung_median_fit,
    simpan_preprocessor_artifacts,
    susun_fitur_bigdata,
    tambah_fitur_catboost,
    transform_tabular_preprocessor,
)


def latih_model_bigdata():
    t0_total = time.time()
    folder_model = config.MODEL_BD_DIR
    folder_model.mkdir(parents=True, exist_ok=True)
    config.RUNS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print("TAHAP 3 (REVISI v3): PELATIHAN & KOMPARASI 3 MODEL BIG DATA (>1 JUTA BARIS)")
    print(f"Direktori Penyimpanan Model: {folder_model}")
    print("=" * 80)

    jalur_data = config.DATA_BIGDATA
    print(f"Membaca dataset Big Data: {jalur_data}")
    df = pd.read_parquet(jalur_data)
    print(f"Total baris data Big Data: {len(df):,}")

    fit_idx, val_idx, test_idx, grup_id, split_info = bagi_data_grup(
        df, target_col="price", test_size=0.20, val_size=0.10, random_state=42
    )
    print(
        f"Partisi Big Data -> Fit: {split_info['n_fit']:,} | Val: {split_info['n_val']:,} | "
        f"Test: {split_info['n_test']:,} | Irisan Fit-Test={split_info['irisan_fit_test']}"
    )

    medians = hitung_median_fit(df.iloc[fit_idx], FITUR_NUMERIK_BIGDATA)
    X_fit = susun_fitur_bigdata(df.iloc[fit_idx], median_train=medians, sertakan_flag_hilang=True)
    X_val = susun_fitur_bigdata(df.iloc[val_idx], median_train=medians, sertakan_flag_hilang=True)
    X_test = susun_fitur_bigdata(df.iloc[test_idx], median_train=medians, sertakan_flag_hilang=True)

    y_fit = df.iloc[fit_idx]["price"].astype(float).to_numpy()
    y_val = df.iloc[val_idx]["price"].astype(float).to_numpy()
    y_test = df.iloc[test_idx]["price"].astype(float).to_numpy()

    # Preprocessing tabular untuk XGBoost & LightGBM pada skala Big Data
    print("\nMenyiapkan preprocessing tabular Big Data (OOF Target Encoding + OHE)...")
    X_fit_mat, artifacts = fit_tabular_preprocessor(
        X_fit,
        y_fit,
        grup_id[fit_idx],
        low_card_cols=FITUR_KATEGORI_LOW_BIGDATA,
        extra_num_cols=["odometer_missing"],
        smooth=20.0,
        n_splits=5,
    )
    artifacts["medians"] = medians
    artifacts["pakai_flag_missing"] = True
    X_val_mat = transform_tabular_preprocessor(X_val, artifacts)
    X_test_mat = transform_tabular_preprocessor(X_test, artifacts)
    simpan_preprocessor_artifacts(artifacts, folder_model / "preprocessor_artifacts.json")

    X_fit_cb = tambah_fitur_catboost(X_fit)
    X_val_cb = tambah_fitur_catboost(X_val)
    X_test_cb = tambah_fitur_catboost(X_test)
    cats_cb = FITUR_KATEGORI_BIGDATA + ["brand_model"]

    # 1. CatBoost Big Data
    params_mean = {
        "iterations": 800,
        "depth": 8,
        "learning_rate": 0.08,
        "l2_leaf_reg": 2,
        "random_seed": 42,
        "thread_count": -1,
        "early_stopping_rounds": 60,
        "verbose": 200,
        "cat_features": cats_cb,
    }
    print("\n--- [1/3] Melatih CatBoost Big Data (RMSE) ---")
    t0 = time.time()
    model_mean = CatBoostRegressor(loss_function="RMSE", **params_mean)
    model_mean.fit(X_fit_cb, y_fit, eval_set=(X_val_cb, y_val), use_best_model=True)
    model_mean.save_model(str(folder_model / "catboost_mean.cbm"))
    durasi_cb = time.time() - t0

    params_q = {
        "iterations": 400,
        "depth": 7,
        "learning_rate": 0.09,
        "l2_leaf_reg": 3,
        "random_seed": 42,
        "thread_count": -1,
        "early_stopping_rounds": 40,
        "verbose": 200,
        "cat_features": cats_cb,
    }
    print("Melatih CatBoost Kuantil q10 & q90 Big Data...")
    model_q10 = CatBoostRegressor(loss_function="Quantile:alpha=0.10", **params_q)
    model_q10.fit(X_fit_cb, y_fit, eval_set=(X_val_cb, y_val), use_best_model=True)
    model_q10.save_model(str(folder_model / "catboost_q10.cbm"))

    model_q90 = CatBoostRegressor(loss_function="Quantile:alpha=0.90", **params_q)
    model_q90.fit(X_fit_cb, y_fit, eval_set=(X_val_cb, y_val), use_best_model=True)
    model_q90.save_model(str(folder_model / "catboost_q90.cbm"))

    pred_cb = model_mean.predict(X_test_cb)
    pred_q10 = model_q10.predict(X_test_cb)
    pred_q90 = model_q90.predict(X_test_cb)
    met_cb = hitung_metrik_regresi(y_test, pred_cb, n_features=X_fit_cb.shape[1])
    met_q = hitung_metrik_kuantil(y_test, pred_q10, pred_q90)

    # 2. XGBoost Big Data
    print("\n--- [2/3] Melatih XGBoost Big Data (CUDA + OOF TE/OHE) ---")
    t0 = time.time()
    xgb_params = {
        "n_estimators": 1500,
        "max_depth": 9,
        "learning_rate": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.80,
        "tree_method": "hist",
        "early_stopping_rounds": 80,
        "random_state": 42,
    }
    try:
        model_xgb = xgb.XGBRegressor(device="cuda", **xgb_params)
        model_xgb.fit(X_fit_mat, y_fit, eval_set=[(X_val_mat, y_val)], verbose=False)
    except Exception:
        model_xgb = xgb.XGBRegressor(n_jobs=-1, **xgb_params)
        model_xgb.fit(X_fit_mat, y_fit, eval_set=[(X_val_mat, y_val)], verbose=False)
    durasi_xgb = time.time() - t0
    model_xgb.save_model(str(folder_model / "xgboost_model.json"))
    pred_xgb = model_xgb.predict(X_test_mat)
    met_xgb = hitung_metrik_regresi(y_test, pred_xgb, n_features=X_fit_mat.shape[1])

    # 3. LightGBM Big Data
    print("\n--- [3/3] Melatih LightGBM Big Data (OOF TE/OHE) ---")
    t0 = time.time()
    model_lgb = lgb.LGBMRegressor(
        n_estimators=1500,
        num_leaves=127,
        max_depth=10,
        learning_rate=0.05,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.80,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )
    model_lgb.fit(
        X_fit_mat,
        y_fit,
        eval_set=[(X_val_mat, y_val)],
        callbacks=[lgb.early_stopping(80, verbose=False)],
    )
    durasi_lgb = time.time() - t0
    model_lgb.booster_.save_model(str(folder_model / "lightgbm_model.txt"))
    pred_lgb = model_lgb.predict(X_test_mat)
    met_lgb = hitung_metrik_regresi(y_test, pred_lgb, n_features=X_fit_mat.shape[1])

    hasil_3model = {
        "CatBoost": {**met_cb, **met_q, "waktu_detik": round(durasi_cb, 2)},
        "XGBoost": {**met_xgb, "cakupan_90": "N/A", "waktu_detik": round(durasi_xgb, 2)},
        "LightGBM": {**met_lgb, "cakupan_90": "N/A", "waktu_detik": round(durasi_lgb, 2)},
    }
    with open(folder_model / "hasil_evaluasi_3model.json", "w", encoding="utf-8") as f:
        json.dump(hasil_3model, f, indent=2)
    with open(config.RUNS_DIR / "hasil_evaluasi_bigdata_3model.json", "w", encoding="utf-8") as f:
        json.dump({"split": split_info, "test": hasil_3model}, f, indent=2)

    dummy_pred = np.full_like(y_test, float(np.median(y_fit)))
    metrik_dummy = hitung_metrik_regresi(y_test, dummy_pred, n_features=1)
    reduksi_mae = float(((metrik_dummy["mae"] - met_cb["mae"]) / metrik_dummy["mae"]) * 100.0)

    metrik = {
        "model_tipe": "bigdata_v3_turunan",
        "pakai_flag_missing": True,
        "catboost_pakai_turunan": True,
        "medians": medians,
        "split": split_info,
        **met_cb,
        **met_q,
        "baseline_mae": metrik_dummy["mae"],
        "reduksi_error_pct": round(reduksi_mae, 2),
        "throughput_baris_per_detik": round(len(X_fit) / max(durasi_cb, 0.1), 0),
        "durasi_mean_detik": round(durasi_cb, 1),
        "durasi_total_detik": round(time.time() - t0_total, 1),
    }
    with open(folder_model / "metrik_model.json", "w", encoding="utf-8") as f:
        json.dump(metrik, f, indent=2)

    print("\nTABEL KOMPARASI 3 MODEL BIG DATA (>1 JUTA BARIS, TEST SET):")
    print(pd.DataFrame(hasil_3model).T[["mae", "rmse", "medae", "r2", "adj_r2", "mdape_pct", "rmsle", "within_20_pct", "waktu_detik"]].to_string())
    return hasil_3model


if __name__ == "__main__":
    latih_model_bigdata()
