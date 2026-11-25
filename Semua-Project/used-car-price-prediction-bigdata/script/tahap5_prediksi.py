import os
import sys
import argparse
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from catboost import CatBoostRegressor
import xgboost as xgb
import lightgbm as lgb

import config
from tahap2_fitur import (
    susun_fitur_craigslist,
    susun_fitur_bigdata,
    FITUR_KATEGORI_CRAIGSLIST,
)

def format_rupiah(nilai_usd):
    return config.rupiah(config.ke_rupiah(nilai_usd))

def format_usd(nilai_usd):
    return f"${nilai_usd:,.2f}"

@lru_cache(maxsize=1)
def _muat_peta_kategori():
    jalur_peta = config.MODEL_CL_DIR / "peta_kategori.json"
    if jalur_peta.exists():
        with open(jalur_peta, encoding="utf-8") as f:
            return json.load(f)

    df = pd.read_parquet(config.DATA_CRAIGSLIST)
    X = susun_fitur_craigslist(df)
    y = df["price"].astype(float).to_numpy()
    vin_bersih = df["VIN"].fillna("").astype(str)
    mask = (vin_bersih == "") | (vin_bersih.str.lower() == "nan")
    fallback = (
        df["manufacturer"].fillna("unknown").astype(str) + "_" +
        df["model"].fillna("unknown").astype(str) + "_" +
        df["year"].fillna(2010).astype(str)
    )
    vin_bersih[mask] = fallback[mask]

    train_idx, _ = next(
        GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42).split(
            X, y, groups=vin_bersih.to_numpy()
        )
    )
    X_train, y_train = X.iloc[train_idx], y[train_idx]
    fit_idx, _ = next(
        GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=42).split(
            X_train, y_train, groups=vin_bersih.to_numpy()[train_idx]
        )
    )
    X_fit = X_train.iloc[fit_idx]
    return {
        col: {value: index for index, value in enumerate(X_fit[col].astype(str).unique())}
        for col in FITUR_KATEGORI_CRAIGSLIST
    }

def _encode_fitur(X):
    peta_kategori = _muat_peta_kategori()
    hasil = X.copy()
    for col in FITUR_KATEGORI_CRAIGSLIST:
        hasil[col] = X[col].astype(str).map(peta_kategori[col]).fillna(9999).astype(int)
    return hasil

def muat_model(varian="craigslist"):
    if varian == "bigdata":
        folder = config.MODEL_BD_DIR
    else:
        folder = config.MODEL_CL_DIR

    jalur_mean = folder / "catboost_mean.cbm"
    if not jalur_mean.exists():
        raise FileNotFoundError(f"Model {varian} belum dilatih di: {jalur_mean}")

    cbm_mean = CatBoostRegressor()
    cbm_mean.load_model(str(jalur_mean))

    if varian == "bigdata":
        cbm_q10 = CatBoostRegressor()
        cbm_q10.load_model(str(folder / "catboost_q10.cbm"))
        cbm_q90 = CatBoostRegressor()
        cbm_q90.load_model(str(folder / "catboost_q90.cbm"))
        return cbm_mean, cbm_q10, cbm_q90

    model_xgb = xgb.XGBRegressor()
    model_xgb.load_model(str(folder / "xgboost_model.json"))
    model_lgb = lgb.Booster(model_str=(folder / "lightgbm_model.txt").read_text(encoding="utf-8"))
    return cbm_mean, model_xgb, model_lgb

def prediksi_harga_mobil(data_mobil, varian="craigslist"):
    df_single = pd.DataFrame([data_mobil])
    if varian == "bigdata":
        cbm_mean, cbm_q10, cbm_q90 = muat_model(varian)
        X = susun_fitur_bigdata(df_single)
        pred_mean = float(cbm_mean.predict(X)[0])
        pred_q10 = float(cbm_q10.predict(X)[0])
        pred_q90 = float(cbm_q90.predict(X)[0])
        prediksi_model = {"CatBoost": pred_mean}
        batas_bawah = min(pred_q10, pred_q90)
        batas_atas = max(pred_q10, pred_q90)
    else:
        cbm_mean, model_xgb, model_lgb = muat_model(varian)
        X = susun_fitur_craigslist(df_single)
        X_encoded = _encode_fitur(X)
        prediksi_model = {
            "CatBoost": float(cbm_mean.predict(X)[0]),
            "XGBoost": float(model_xgb.predict(X_encoded)[0]),
            "LightGBM": float(model_lgb.predict(X_encoded)[0]),
        }
        nilai_model = list(prediksi_model.values())
        pred_mean = float(np.median(nilai_model))
        batas_bawah = min(nilai_model)
        batas_atas = max(nilai_model)

    # Analisis posisi harga listing (jika dicantumkan)
    harga_listing = data_mobil.get("price")
    posisi_listing = None
    if harga_listing is not None and float(harga_listing) > 0:
        hl = float(harga_listing)
        if hl < batas_bawah:
            posisi_listing = "DI_BAWAH_RENTANG (Peluang tawar murah / Cek kelengkapan fisik)"
        elif hl > batas_atas:
            posisi_listing = "DI_ATAS_RENTANG (Harga kemahalan / Overpriced)"
        else:
            posisi_listing = (
                "WAJAR (Berada dalam interval ketidakpastian 90%)"
                if varian == "bigdata"
                else "WAJAR (Berada dalam rentang perbandingan model)"
            )

    return {
        "varian_model": varian,
        "estimasi_usd": round(pred_mean, 2),
        "rentang_bawah_usd": round(batas_bawah, 2),
        "rentang_atas_usd": round(batas_atas, 2),
        "prediksi_model_usd": {nama: round(nilai, 2) for nama, nilai in prediksi_model.items()},
        "estimasi_idr": format_rupiah(pred_mean),
        "rentang_bawah_idr": format_rupiah(batas_bawah),
        "rentang_atas_idr": format_rupiah(batas_atas),
        "posisi_listing": posisi_listing
    }

def main():
    parser = argparse.ArgumentParser(description="Antarmuka Prediksi Harga Mobil: CarPrice AI")
    parser.add_argument("--model", choices=["craigslist", "bigdata"], default="craigslist", help="Varian model")
    parser.add_argument("--tahun", type=int, default=2018, help="Tahun perakitan mobil")
    parser.add_argument("--odometer", type=float, default=None, help="Jarak tempuh (mil)")
    parser.add_argument("--km", type=float, default=None, help="Jarak tempuh (kilometer)")
    parser.add_argument("--pabrikan", type=str, default="toyota", help="Merek pabrikan mobil")
    parser.add_argument("--tipe_mobil", type=str, default="camry", help="Nama model mobil")
    parser.add_argument("--kondisi", type=str, default="good", help="Kondisi fisik (good, excellent, like new)")
    parser.add_argument("--transmisi", type=str, default="automatic", help="Transmisi")
    parser.add_argument("--bbm", type=str, default="gas", help="Bahan bakar")
    parser.add_argument("--bodi", type=str, default="sedan", help="Tipe bodi")
    parser.add_argument("--silinder", type=str, default="4 cylinders", help="Silinder mesin")
    parser.add_argument("--penggerak", type=str, default="fwd", help="Sistem penggerak")
    parser.add_argument("--warna", type=str, default="silver", help="Warna cat")
    parser.add_argument("--harga_listing", type=float, default=None, help="Harga tawaran penjual (USD)")
    parser.add_argument("--contoh", action="store_true", help="Jalankan contoh demonstrasi")

    args = parser.parse_args()

    # Hitung jarak tempuh
    if args.odometer is not None:
        mil = args.odometer
    elif args.km is not None:
        mil = args.km * 0.621371
    else:
        mil = 45000.0

    mobil = {
        "year": args.tahun,
        "odometer": mil,
        "manufacturer": args.pabrikan,
        "model": args.tipe_mobil,
        "condition": args.kondisi,
        "transmission": args.transmisi,
        "fuel": args.bbm,
        "type": args.bodi,
        "cylinders": args.silinder,
        "drive": args.penggerak,
        "paint_color": args.warna,
        "title_status": "clean",
        "size": "mid-size",
        "price": args.harga_listing
    }

    hasil = prediksi_harga_mobil(mobil, varian=args.model)

    print("\n" + "=" * 68)
    print(f"HASIL ESTIMASI HARGA CARPRICE AI ({hasil['varian_model'].upper()})")
    print("=" * 68)
    print(f"Kendaraan       : {mobil['year']} {mobil['manufacturer'].title()} {mobil['model'].title()} ({mobil['type'].title()})")
    print(f"Jarak Tempuh    : {mobil['odometer']:,.0f} mil (~{mobil['odometer'] / 0.621371:,.0f} km)")
    print(f"Kondisi/BBM     : {mobil['condition'].title()} | {mobil['fuel'].title()} | Transmisi: {mobil['transmission'].title()}")
    print("-" * 68)
    print("Perbandingan estimasi model:")
    for nama, nilai in hasil["prediksi_model_usd"].items():
        print(f"    {nama:10}: {format_usd(nilai)} ({format_rupiah(nilai)})")
    print("-" * 68)
    print(f"[1] HARGA KONSENSUS : {format_usd(hasil['estimasi_usd'])} ({hasil['estimasi_idr']})")
    if args.model == "craigslist":
        print("    -> Median dari tiga estimasi model")
    else:
        print("    -> Estimasi titik CatBoost")
    print(f"[2] BATAS BAWAH     : {format_usd(hasil['rentang_bawah_usd'])} ({hasil['rentang_bawah_idr']})")
    print(f"[3] BATAS ATAS      : {format_usd(hasil['rentang_atas_usd'])} ({hasil['rentang_atas_idr']})")
    print("-" * 68)
    if args.model == "craigslist":
        print("Rentang di atas menunjukkan selisih estimasi tiga model, bukan interval kepastian statistik.")
    else:
        print("Rentang di atas berasal dari prediksi kuantil CatBoost q10 hingga q90.")
    if hasil["posisi_listing"]:
        print(f"Status Tawaran    : {hasil['posisi_listing']}")
    print("=" * 68)

if __name__ == "__main__":
    main()
