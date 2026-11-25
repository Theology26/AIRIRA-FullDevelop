import os
import pandas as pd
import numpy as np

import config

def bersihkan_craigslist(jalur_mentah=None, jalur_keluaran=None):
    """
    ETL TAHAP 1A: Pembersihan Data Mentah Craigslist (vehicles.csv):
    1. Membaca 426.880 baris data mentah Craigslist.
    2. Menyaring kondisi 'new' dan 'salvage' (fokus mobil bekas pakai).
    3. Menyaring anomali harga di bawah $100 dan di atas persentil 99,9 ($119.991).
    4. Deduplikasi dua cabang (Cabang VIN dan Cabang non-VIN).
    5. Menerapkan ambang batas atas harga data latih ($95.000).
    6. Menyimpan ke Apache Parquet (craigslist_final_v2.parquet, 222.838 baris).
    """
    if jalur_mentah is None:
        jalur_mentah = config.DATA_MENTAH_CRAIGSLIST
    if jalur_keluaran is None:
        jalur_keluaran = os.path.join(config.HASIL_DIR, "craigslist_final_v2.parquet")

    print("=" * 70)
    print("ETL TAHAP 1A: PEMBERSIHAN DATA CRAIGSLIST")
    print(f"Jalur Mentah   : {jalur_mentah}")
    print(f"Jalur Keluaran : {jalur_keluaran}")
    print("=" * 70)

    print("Membaca data mentah...")
    df = pd.read_csv(jalur_mentah)
    baris_awal = len(df)
    print(f"Total baris mentah: {baris_awal:,}")

    # Langkah 1: Saring kondisi kendaraan
    kondisi_norm = df["condition"].astype(str).str.strip().str.lower()
    mask_kondisi = ~kondisi_norm.isin(["new", "salvage"])
    df = df[mask_kondisi].copy()
    print(f"1. Pasca filter kondisi (buang new & salvage): {len(df):,} baris")

    # Langkah 2: Saring anomali harga ($100 sampai $119.991)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    p999_awal = float(df["price"].quantile(0.999))
    df = df[(df["price"] >= 100) & (df["price"] <= p999_awal)].copy()
    print(f"2. Pasca filter harga ($100 s/d persentil 99,9): {len(df):,} baris")

    # Langkah 3: Deduplikasi dua cabang
    has_vin = df["VIN"].notna() & (df["VIN"].astype(str).str.strip() != "")
    df_vin = df[has_vin].drop_duplicates(subset=["VIN", "price", "odometer"]).copy()
    df_novin = df[~has_vin].drop_duplicates(subset=["manufacturer", "model", "year", "odometer", "price"]).copy()
    df_gabung = pd.concat([df_vin, df_novin], ignore_index=True)
    print(f"3. Pasca deduplikasi VIN dan non-VIN: {len(df_gabung):,} baris")

    # Langkah 4: Terapkan batas atas harga ($95.000)
    BATAS_ATAS_TRAIN = 95_000.0
    df_bersih = df_gabung[df_gabung["price"] <= BATAS_ATAS_TRAIN].copy()
    print(f"4. Pasca batas atas train ($95.000): {len(df_bersih):,} baris")

    # Simpan hasil pembersihan
    df_bersih.to_parquet(jalur_keluaran, index=False)
    print(f"Data bersih berhasil disimpan ke: {jalur_keluaran}")
    return df_bersih

if __name__ == "__main__":
    bersihkan_craigslist()
