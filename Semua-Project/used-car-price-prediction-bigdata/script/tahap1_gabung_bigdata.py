import os
import sys
import time
import numpy as np
import pandas as pd

import config

def harmonisasi_cis_ke_standar(df_cis, median_odometer_craigslist):
    """
    Menyelaraskan skema data dealer Illinois (850.080 baris) ke format 10 fitur bersama.
    """
    df_out = pd.DataFrame()

    # 1. Target Harga (askPrice)
    df_out["price"] = pd.to_numeric(df_cis["askPrice"], errors="coerce").astype(float)

    # 2. Tahun Pembuatan (year)
    df_out["year"] = pd.to_numeric(df_cis["year"], errors="coerce").fillna(2015).astype(int)

    # 3. Jarak Tempuh (odometer / mileage)
    # Imputasi jarak tempuh yang kosong / nol menggunakan median Craigslist
    odo = pd.to_numeric(df_cis["mileage"], errors="coerce")
    mask_odo_kosong = odo.isna() | (odo <= 0)
    odo[mask_odo_kosong] = median_odometer_craigslist
    df_out["odometer"] = odo.astype(float)

    # 4. Pabrikan Kendaraan (manufacturer)
    df_out["manufacturer"] = df_cis["manufacturer"].fillna("unknown").astype(str).str.lower().str.strip()

    # 5. Model Kendaraan (model)
    df_out["model"] = df_cis["model"].fillna("unknown").astype(str).str.lower().str.strip()

    # 6. Transmisi (transmission)
    def petakan_transmisi(val):
        s = str(val).lower()
        if "manual" in s:
            return "manual"
        elif "auto" in s or "cvt" in s or "amt" in s or "dct" in s:
            return "automatic"
        return "other"
    df_out["transmission"] = df_cis["transmission"].apply(petakan_transmisi)

    # 7. Bahan Bakar (fuel)
    def petakan_fuel(val):
        s = str(val).lower()
        if "gas" in s or "ffv" in s or "ethanol" in s or "petrol" in s:
            return "gas"
        elif "diesel" in s:
            return "diesel"
        elif "elec" in s:
            return "electric"
        elif "hyb" in s:
            return "hybrid"
        return "other"
    df_out["fuel"] = df_cis["fuel"].apply(petakan_fuel)

    # 8. Tipe Bodi (type / body_class)
    def petakan_tipe(val):
        s = str(val).lower()
        if "suv" in s or "sport utility" in s:
            return "suv"
        elif "sedan" in s:
            return "sedan"
        elif "truck" in s or "pickup" in s:
            return "truck"
        elif "coupe" in s:
            return "coupe"
        elif "hatchback" in s or "liftback" in s:
            return "hatchback"
        elif "van" in s or "minivan" in s:
            return "van"
        elif "wagon" in s:
            return "wagon"
        elif "convert" in s or "cabrio" in s:
            return "convertible"
        return "other"
    df_out["type"] = df_cis["body_class"].apply(petakan_tipe)

    # 9. Jumlah Silinder (cylinders)
    def petakan_silinder(val):
        if pd.isna(val):
            return "other"
        try:
            n = int(float(val))
            if n in [3, 4, 5, 6, 8, 10, 12]:
                return f"{n} cylinders"
        except (ValueError, TypeError):
            pass
        return "other"
    df_out["cylinders"] = df_cis["cylinders"].apply(petakan_silinder)

    # 10. Sistem Penggerak Roda (drive)
    def petakan_drive(val):
        s = str(val).lower()
        if "4wd" in s or "4x4" in s or "awd" in s:
            return "4wd"
        elif "fwd" in s or "front" in s:
            return "fwd"
        elif "rwd" in s or "rear" in s:
            return "rwd"
        return "other"
    df_out["drive"] = df_cis["drive"].apply(petakan_drive)

    # 11. Warna Cat (paint_color / color)
    def petakan_warna(val):
        s = str(val).lower().strip()
        warna_valid = {"white", "black", "silver", "grey", "gray", "blue", "red", "green", "brown", "yellow"}
        if s in warna_valid:
            return "grey" if s == "gray" else s
        return "unknown"
    df_out["paint_color"] = df_cis["color"].apply(petakan_warna)

    # Kolom Identitas & Asal
    df_out["VIN"] = df_cis["vin"].fillna("").astype(str).str.lower().str.strip()
    df_out["sumber_data"] = "illinois_dealer"

    return df_out

def gabungkan_dataset_bigdata():
    t0 = time.time()
    print("=" * 70)
    print("ETL TAHAP 1: PENYATUAN DATASET BIG DATA (CRAIGSLIST + ILLINOIS DEALER)")
    print("=" * 70)

    jalur_craigslist = os.path.join(config.HASIL_DIR, "craigslist_final_v2.parquet")
    jalur_cis = os.path.join(config.HASIL_DIR, "cis_clean_v2.parquet")
    jalur_simpan = os.path.join(config.HASIL_DIR, "bigdata_1juta.parquet")

    print(f"Membaca data Craigslist: {jalur_craigslist}")
    df_cl = pd.read_parquet(jalur_craigslist)
    print(f"Baris Craigslist: {len(df_cl):,}")

    print(f"Membaca data Dealer Illinois: {jalur_cis}")
    df_cis = pd.read_parquet(jalur_cis)
    print(f"Baris Dealer Illinois: {len(df_cis):,}")

    median_odo = float(df_cl["odometer"].median())
    print(f"Median jarak tempuh Craigslist untuk imputasi: {median_odo:,.0f} mil")

    print("\nMelakukan harmonisasi skema data Dealer Illinois...")
    df_cis_standar = harmonisasi_cis_ke_standar(df_cis, median_odo)

    # Ambil 10 fitur bersama dari Craigslist
    print("Menyiapkan 10 fitur bersama pada data Craigslist...")
    df_cl_standar = pd.DataFrame()
    df_cl_standar["price"] = pd.to_numeric(df_cl["price"], errors="coerce").fillna(10000.0).astype(float)
    df_cl_standar["year"] = pd.to_numeric(df_cl["year"], errors="coerce").fillna(2010).astype(int)
    df_cl_standar["odometer"] = pd.to_numeric(df_cl["odometer"], errors="coerce").fillna(median_odo).astype(float)
    df_cl_standar["manufacturer"] = df_cl["manufacturer"].fillna("unknown").astype(str).str.lower().str.strip()
    df_cl_standar["model"] = df_cl["model"].fillna("unknown").astype(str).str.lower().str.strip()
    df_cl_standar["transmission"] = df_cl["transmission"].fillna("other").astype(str).str.lower().str.strip()
    df_cl_standar["fuel"] = df_cl["fuel"].fillna("other").astype(str).str.lower().str.strip()
    df_cl_standar["type"] = df_cl["type"].fillna("other").astype(str).str.lower().str.strip()
    df_cl_standar["cylinders"] = df_cl["cylinders"].fillna("other").astype(str).str.lower().str.strip()
    df_cl_standar["drive"] = df_cl["drive"].fillna("other").astype(str).str.lower().str.strip()
    df_cl_standar["paint_color"] = df_cl["paint_color"].fillna("unknown").astype(str).str.lower().str.strip()
    df_cl_standar["VIN"] = df_cl["VIN"].fillna("").astype(str).str.lower().str.strip()
    df_cl_standar["sumber_data"] = "craigslist"

    # Gabungkan kedua data
    print("\nMenggabungkan kedua dataset...")
    df_bigdata = pd.concat([df_cl_standar, df_cis_standar], ignore_index=True)
    total_baris = len(df_bigdata)
    print(f"Total baris gabungan Big Data: {total_baris:,}")

    # Simpan ke Parquet
    print(f"Menyimpan ke file Parquet: {jalur_simpan}")
    df_bigdata.to_parquet(jalur_simpan, index=False, compression="snappy")
    ukuran_mb = os.path.getsize(jalur_simpan) / (1024 * 1024)
    print(f"Selesai tersimpan ({ukuran_mb:.1f} MB) dalam {time.time() - t0:.1f} detik.")

    return df_bigdata

if __name__ == "__main__":
    gabungkan_dataset_bigdata()
