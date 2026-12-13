from pathlib import Path
import pandas as pd

import config


def bersihkan_craigslist(jalur_mentah=None, jalur_keluaran=None):
    """
    ETL TAHAP 1A (Revisi v3): Pembersihan Data Craigslist:
    1. Membaca vehicles.csv mentah jika tersedia, atau fallback ke craigslist_final_v2.parquet.
    2. Menyaring kondisi 'new' dan 'salvage'.
    3. Menyaring anomali harga ($1.000 s/d $95.000) agar listing DP/iklan palsu tidak mendistorsi MAPE/RMSE.
    4. Menyaring tahun produksi (1990 s/d 2026) sesuai cakupan mobil bekas modern & validasi aplikasi.
    5. Menyaring jarak tempuh (100 s/d 500.000 mil) untuk membuang odometer 0 atau salah ketik jutaan mil.
    6. Deduplikasi dua cabang (VIN dan non-VIN) lalu menyimpan ke craigslist_clean_v3.parquet.
    """
    if jalur_keluaran is None:
        jalur_keluaran = config.DATA_CRAIGSLIST
    jalur_keluaran = Path(jalur_keluaran)
    jalur_keluaran.parent.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("ETL TAHAP 1A (REVISI v3): PEMBERSIHAN DATA CRAIGSLIST")
    print(f"Jalur Keluaran : {jalur_keluaran}")
    print("=" * 70)

    if jalur_mentah is None:
        jalur_mentah = config.DATA_MENTAH_CRAIGSLIST

    if Path(jalur_mentah).exists():
        print(f"Membaca data mentah CSV: {jalur_mentah}")
        df = pd.read_csv(jalur_mentah)
    elif config.DATA_CRAIGSLIST_V2.exists():
        print(f"Data mentah CSV tidak ditemukan; membaca basis bersih v2: {config.DATA_CRAIGSLIST_V2}")
        df = pd.read_parquet(config.DATA_CRAIGSLIST_V2)
    else:
        raise FileNotFoundError(f"Tidak menemukan sumber data di {jalur_mentah} maupun {config.DATA_CRAIGSLIST_V2}")

    print(f"Total baris awal: {len(df):,}")

    # 1. Saring kondisi kendaraan
    kondisi_norm = df["condition"].astype(str).str.strip().str.lower()
    df = df[~kondisi_norm.isin(["new", "salvage"])].copy()
    print(f"1. Pasca filter kondisi (buang new & salvage): {len(df):,} baris")

    # 2. Saring anomali harga ($1.000 - $95.000)
    df["price"] = pd.to_numeric(df["price"], errors="coerce")
    df = df[df["price"].between(1_000.0, 95_000.0)].copy()
    print(f"2. Pasca filter harga ($1.000 s/d $95.000): {len(df):,} baris")

    # 3. Saring tahun perakitan (1990 - 2026)
    df["year"] = pd.to_numeric(df["year"], errors="coerce")
    df = df[df["year"].between(1990, 2026)].copy()
    df["year"] = df["year"].astype(int)
    print(f"3. Pasca filter tahun (1990 s/d 2026): {len(df):,} baris")

    # 4. Saring odometer (100 - 500.000 mil)
    df["odometer"] = pd.to_numeric(df["odometer"], errors="coerce")
    df = df[df["odometer"].between(100.0, 500_000.0)].copy()
    print(f"4. Pasca filter odometer (100 s/d 500.000 mil): {len(df):,} baris")

    # 5. Deduplikasi dua cabang (VIN & non-VIN)
    vin_str = df["VIN"].fillna("").astype(str).str.strip()
    has_vin = (vin_str != "") & (~vin_str.str.lower().isin(["nan", "none"]))
    df_vin = df[has_vin].drop_duplicates(subset=["VIN", "price", "odometer"]).copy()
    df_novin = df[~has_vin].drop_duplicates(subset=["manufacturer", "model", "year", "odometer", "price"]).copy()
    df_bersih = pd.concat([df_vin, df_novin], ignore_index=True)
    print(f"5. Pasca deduplikasi VIN dan non-VIN: {len(df_bersih):,} baris")

    df_bersih.to_parquet(jalur_keluaran, index=False, compression="snappy")
    print(f"Data bersih v3 tersimpan ke: {jalur_keluaran}")
    return df_bersih


if __name__ == "__main__":
    bersihkan_craigslist()
