import json
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

import config
from metrik_evaluasi import hitung_metrik_kuantil, hitung_metrik_regresi
from tahap2_fitur import (
    FITUR_NUMERIK_BIGDATA,
    FITUR_NUMERIK_CRAIGSLIST,
    bagi_data_grup,
    hitung_median_fit,
    muat_preprocessor_artifacts,
    susun_fitur_bigdata,
    susun_fitur_craigslist,
    tambah_fitur_catboost,
)


def format_rp(nilai_usd):
    return config.rupiah(config.ke_rupiah(nilai_usd))


def format_usd(nilai_usd):
    return f"${nilai_usd:,.2f}"


def evaluasi_kedua_model():
    print("=" * 80)
    print("TAHAP 4 (REVISI v3): EVALUASI LENGKAP & KOMPARASI DUA MODEL CARPRICE AI")
    print("=" * 80)

    folder_cl = config.MODEL_CL_DIR
    folder_bd = config.MODEL_BD_DIR

    # 1. Evaluasi Model Craigslist
    print("\n[A] Mengevaluasi Model 1: Spesialis Craigslist (v3)...")
    model_cl_mean = CatBoostRegressor()
    model_cl_mean.load_model(str(folder_cl / "catboost_mean.cbm"))
    model_cl_q10 = CatBoostRegressor()
    model_cl_q10.load_model(str(folder_cl / "catboost_q10.cbm"))
    model_cl_q90 = CatBoostRegressor()
    model_cl_q90.load_model(str(folder_cl / "catboost_q90.cbm"))

    df_cl = pd.read_parquet(config.DATA_CRAIGSLIST)
    fit_cl, _, test_cl, _, split_cl = bagi_data_grup(df_cl, target_col="price", test_size=0.20, val_size=0.15, random_state=42)
    medians_cl = hitung_median_fit(df_cl.iloc[fit_cl], FITUR_NUMERIK_CRAIGSLIST)
    X_test_cl = susun_fitur_craigslist(df_cl.iloc[test_cl], median_train=medians_cl)
    art_cl_path = folder_cl / "preprocessor_artifacts.json"
    if art_cl_path.exists() and muat_preprocessor_artifacts(art_cl_path).get("catboost_pakai_turunan", False):
        X_test_cl = tambah_fitur_catboost(X_test_cl)
    y_test_cl = df_cl.iloc[test_cl]["price"].astype(float).to_numpy()

    pred_cl_mean = model_cl_mean.predict(X_test_cl)
    pred_cl_q10 = model_cl_q10.predict(X_test_cl)
    pred_cl_q90 = model_cl_q90.predict(X_test_cl)

    met_cl = {
        "volume_data": len(df_cl),
        "n_test": len(y_test_cl),
        **hitung_metrik_regresi(y_test_cl, pred_cl_mean, n_features=X_test_cl.shape[1]),
        **hitung_metrik_kuantil(y_test_cl, pred_cl_q10, pred_cl_q90),
    }

    # 2. Evaluasi Model Big Data
    print("\n[B] Mengevaluasi Model 2: Big Data Skala Penuh (v3)...")
    hasil_bd_tersedia = (folder_bd / "catboost_mean.cbm").exists()
    if hasil_bd_tersedia:
        meta_bd = {}
        meta_path = folder_bd / "metrik_model.json"
        if meta_path.exists():
            meta_bd = json.loads(meta_path.read_text(encoding="utf-8"))
        pakai_flag = bool(meta_bd.get("pakai_flag_missing", False))

        model_bd_mean = CatBoostRegressor()
        model_bd_mean.load_model(str(folder_bd / "catboost_mean.cbm"))
        model_bd_q10 = CatBoostRegressor()
        model_bd_q10.load_model(str(folder_bd / "catboost_q10.cbm"))
        model_bd_q90 = CatBoostRegressor()
        model_bd_q90.load_model(str(folder_bd / "catboost_q90.cbm"))

        df_bd = pd.read_parquet(config.DATA_BIGDATA)
        fit_bd, _, test_bd, _, _ = bagi_data_grup(df_bd, target_col="price", test_size=0.20, val_size=0.10, random_state=42)
        medians_bd = meta_bd.get("medians") or hitung_median_fit(df_bd.iloc[fit_bd], FITUR_NUMERIK_BIGDATA)
        X_test_bd = susun_fitur_bigdata(df_bd.iloc[test_bd], median_train=medians_bd, sertakan_flag_hilang=pakai_flag)
        if meta_bd.get("catboost_pakai_turunan", False):
            X_test_bd = tambah_fitur_catboost(X_test_bd)
        y_test_bd = df_bd.iloc[test_bd]["price"].astype(float).to_numpy()

        pred_bd_mean = model_bd_mean.predict(X_test_bd)
        pred_bd_q10 = model_bd_q10.predict(X_test_bd)
        pred_bd_q90 = model_bd_q90.predict(X_test_bd)

        met_bd = {
            "volume_data": len(df_bd),
            "n_test": len(y_test_bd),
            **hitung_metrik_regresi(y_test_bd, pred_bd_mean, n_features=X_test_bd.shape[1]),
            **hitung_metrik_kuantil(y_test_bd, pred_bd_q10, pred_bd_q90),
        }
    else:
        met_bd = {"volume_data": 0, "n_test": 0}

    print("\n" + "=" * 80)
    print("TABEL KOMPARASI METRIK LENGKAP: MODEL CRAIGSLIST VS MODEL BIG DATA")
    print("=" * 80)
    baris_tampil = [
        ("Volume Data", f"{met_cl['volume_data']:,}", f"{met_bd.get('volume_data', 0):,}"),
        ("Ukuran Test Set", f"{met_cl['n_test']:,}", f"{met_bd.get('n_test', 0):,}"),
        ("MAE (USD)", format_usd(met_cl["mae"]), format_usd(met_bd.get("mae", 0))),
        ("RMSE (USD)", format_usd(met_cl["rmse"]), format_usd(met_bd.get("rmse", 0))),
        ("MedAE (USD)", format_usd(met_cl["medae"]), format_usd(met_bd.get("medae", 0))),
        ("R2", f"{met_cl['r2']:.4f}", f"{met_bd.get('r2', 0):.4f}"),
        ("Adjusted R2", f"{met_cl['adj_r2']:.4f}", f"{met_bd.get('adj_r2', 0):.4f}"),
        ("MAPE (%)", f"{met_cl['mape_pct']:.2f}%", f"{met_bd.get('mape_pct', 0):.2f}%"),
        ("MdAPE (%)", f"{met_cl['mdape_pct']:.2f}%", f"{met_bd.get('mdape_pct', 0):.2f}%"),
        ("sMAPE (%)", f"{met_cl['smape_pct']:.2f}%", f"{met_bd.get('smape_pct', 0):.2f}%"),
        ("RMSLE", f"{met_cl['rmsle']:.4f}", f"{met_bd.get('rmsle', 0):.4f}"),
        ("Within +/-15%", f"{met_cl['within_15_pct']:.2f}%", f"{met_bd.get('within_15_pct', 0):.2f}%"),
        ("Within +/-20%", f"{met_cl['within_20_pct']:.2f}%", f"{met_bd.get('within_20_pct', 0):.2f}%"),
        ("P95 Abs Error", format_usd(met_cl["p95_error"]), format_usd(met_bd.get("p95_error", 0))),
        ("Mean Bias Error", format_usd(met_cl["mbe"]), format_usd(met_bd.get("mbe", 0))),
        ("Cakupan 90%", f"{met_cl['cakupan_90']:.2f}%", f"{met_bd.get('cakupan_90', 0):.2f}%"),
        ("Lebar Rentang 90%", format_usd(met_cl["lebar_rentang_usd"]), format_usd(met_bd.get("lebar_rentang_usd", 0))),
    ]
    print(f"{'Metrik':<24} | {'Model 1 (Craigslist)':<24} | {'Model 2 (Big Data)':<24}")
    print("-" * 80)
    for k, v1, v2 in baris_tampil:
        print(f"{k:<24} | {v1:<24} | {v2:<24}")
    print("=" * 80)

    ringkasan = {"model_craigslist": met_cl, "model_bigdata": met_bd}
    config.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.RUNS_DIR / "komparasi_dua_model.json", "w", encoding="utf-8") as f:
        json.dump(ringkasan, f, indent=2)
    return ringkasan


if __name__ == "__main__":
    evaluasi_kedua_model()
