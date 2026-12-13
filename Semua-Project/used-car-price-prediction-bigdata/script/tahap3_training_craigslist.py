import json
import time
from catboost import CatBoostRegressor

import config
from metrik_evaluasi import hitung_metrik_kuantil, hitung_metrik_regresi
from tahap2_fitur import (
    FITUR_KATEGORI_CRAIGSLIST,
    FITUR_NUMERIK_CRAIGSLIST,
    SEMUA_FITUR_CRAIGSLIST,
    bagi_data_grup,
    hitung_median_fit,
    susun_fitur_craigslist,
)


def latih_model_craigslist():
    t0_total = time.time()
    folder_model = config.MODEL_CL_DIR
    folder_model.mkdir(parents=True, exist_ok=True)

    print("=" * 75)
    print("TAHAP 3 (REVISI v3): PELATIHAN MODEL SPESIALIS CRAIGSLIST (CATBOOST)")
    print(f"Direktori Penyimpanan Model: {folder_model}")
    print("=" * 75)

    import pandas as pd

    df = pd.read_parquet(config.DATA_CRAIGSLIST)
    fit_idx, val_idx, test_idx, _, split_info = bagi_data_grup(
        df, target_col="price", test_size=0.20, val_size=0.15, random_state=42
    )
    medians = hitung_median_fit(df.iloc[fit_idx], FITUR_NUMERIK_CRAIGSLIST)

    X_fit = susun_fitur_craigslist(df.iloc[fit_idx], median_train=medians)
    X_val = susun_fitur_craigslist(df.iloc[val_idx], median_train=medians)
    X_test = susun_fitur_craigslist(df.iloc[test_idx], median_train=medians)

    y_fit = df.iloc[fit_idx]["price"].astype(float).to_numpy()
    y_val = df.iloc[val_idx]["price"].astype(float).to_numpy()
    y_test = df.iloc[test_idx]["price"].astype(float).to_numpy()

    params_mean = {
        "iterations": 1600,
        "depth": 8,
        "learning_rate": 0.05,
        "l2_leaf_reg": 3,
        "random_seed": 42,
        "thread_count": -1,
        "early_stopping_rounds": 100,
        "verbose": 200,
        "cat_features": FITUR_KATEGORI_CRAIGSLIST,
    }
    model_mean = CatBoostRegressor(loss_function="RMSE", **params_mean)
    model_mean.fit(X_fit, y_fit, eval_set=(X_val, y_val), use_best_model=True)
    model_mean.save_model(str(folder_model / "catboost_mean.cbm"))

    params_q = {
        "iterations": 1000,
        "depth": 8,
        "learning_rate": 0.06,
        "l2_leaf_reg": 3,
        "random_seed": 42,
        "thread_count": -1,
        "early_stopping_rounds": 80,
        "verbose": 250,
        "cat_features": FITUR_KATEGORI_CRAIGSLIST,
    }
    model_q10 = CatBoostRegressor(loss_function="Quantile:alpha=0.10", **params_q)
    model_q10.fit(X_fit, y_fit, eval_set=(X_val, y_val), use_best_model=True)
    model_q10.save_model(str(folder_model / "catboost_q10.cbm"))

    model_q90 = CatBoostRegressor(loss_function="Quantile:alpha=0.90", **params_q)
    model_q90.fit(X_fit, y_fit, eval_set=(X_val, y_val), use_best_model=True)
    model_q90.save_model(str(folder_model / "catboost_q90.cbm"))

    pred_mean = model_mean.predict(X_test)
    pred_q10 = model_q10.predict(X_test)
    pred_q90 = model_q90.predict(X_test)

    metrik_reg = hitung_metrik_regresi(y_test, pred_mean, n_features=len(SEMUA_FITUR_CRAIGSLIST))
    metrik_q = hitung_metrik_kuantil(y_test, pred_q10, pred_q90)

    metrik = {
        "model_tipe": "craigslist_v3",
        "split": split_info,
        "medians": medians,
        **metrik_reg,
        **metrik_q,
        "durasi_total_detik": round(time.time() - t0_total, 1),
    }
    with open(folder_model / "metrik_model.json", "w", encoding="utf-8") as f:
        json.dump(metrik, f, indent=2)

    print("Evaluasi Model Craigslist v3:", metrik)
    return metrik


if __name__ == "__main__":
    latih_model_craigslist()
