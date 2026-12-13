import time
from pathlib import Path
import numpy as np
import pandas as pd

import config


def harmonisasi_cis_ke_standar(df_cis):
    """
    Menyelaraskan skema data dealer Illinois ke format 10 fitur bersama.
    Menyaring anomali harga ($1.000-$95.000), tahun (1990-2026), dan menjaga
    odometer kosong sebagai NaN agar imputasi hanya dilakukan pada set latih pasca-split.
    """
    df_out = pd.DataFrame()

    df_out["price"] = pd.to_numeric(df_cis["askPrice"], errors="coerce").astype(float)
    df_out["year"] = pd.to_numeric(df_cis["year"], errors="coerce")

    odo = pd.to_numeric(df_cis["mileage"], errors="coerce")
    odo = odo.where((odo >= 100.0) & (odo <= 500_000.0), np.nan)
    df_out["odometer"] = odo.astype(float)

    df_out["manufacturer"] = df_cis["manufacturer"].fillna("unknown").astype(str).str.lower().str.strip()
    df_out["model"] = df_cis["model"].fillna("unknown").astype(str).str.lower().str.strip()

    def petakan_transmisi(val):
        s = str(val).lower()
        if "manual" in s:
            return "manual"
        if "auto" in s or "cvt" in s or "amt" in s or "dct" in s:
            return "automatic"
        return "other"

    def petakan_fuel(val):
        s = str(val).lower()
        if "gas" in s or "ffv" in s or "ethanol" in s or "petrol" in s:
            return "gas"
        if "diesel" in s:
            return "diesel"
        if "elec" in s:
            return "electric"
        if "hyb" in s:
            return "hybrid"
        return "other"

    def petakan_tipe(val):
        s = str(val).lower()
        if "suv" in s or "sport utility" in s:
            return "suv"
        if "sedan" in s:
            return "sedan"
        if "truck" in s or "pickup" in s:
            return "truck"
        if "coupe" in s:
            return "coupe"
        if "hatchback" in s or "liftback" in s:
            return "hatchback"
        if "van" in s or "minivan" in s:
            return "van"
        if "wagon" in s:
            return "wagon"
        if "convert" in s or "cabrio" in s:
            return "convertible"
        return "other"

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

    def petakan_drive(val):
        s = str(val).lower()
        if "4wd" in s or "4x4" in s or "awd" in s:
            return "4wd"
        if "fwd" in s or "front" in s:
            return "fwd"
        if "rwd" in s or "rear" in s:
            return "rwd"
        return "other"

    def petakan_warna(val):
        s = str(val).lower().strip()
        warna_valid = {"white", "black", "silver", "grey", "gray", "blue", "red", "green", "brown", "yellow"}
        if s in warna_valid:
            return "grey" if s == "gray" else s
        return "unknown"

    df_out["transmission"] = df_cis["transmission"].apply(petakan_transmisi)
    df_out["fuel"] = df_cis["fuel"].apply(petakan_fuel)
    df_out["type"] = df_cis["body_class"].apply(petakan_tipe)
    df_out["cylinders"] = df_cis["cylinders"].apply(petakan_silinder)
    df_out["drive"] = df_cis["drive"].apply(petakan_drive)
    df_out["paint_color"] = df_cis["color"].apply(petakan_warna)

    df_out["VIN"] = df_cis["vin"].fillna("").astype(str).str.lower().str.strip()
    df_out["sumber_data"] = "illinois_dealer"

    # Filter rentang harga dan tahun yang valid
    df_out = df_out[
        df_out["price"].between(1_000.0, 95_000.0)
        & df_out["year"].between(1990, 2026)
    ].copy()
    df_out["year"] = df_out["year"].astype(int)
    return df_out


def gabungkan_dataset_bigdata(jalur_simpan=None):
    t0 = time.time()
    print("=" * 70)
    print("ETL TAHAP 1 (REVISI v3): PENYATUAN DATASET BIG DATA (BEBAS KEBOCORAN)")
    print("=" * 70)

    jalur_craigslist = Path(config.DATA_CRAIGSLIST)
    jalur_cis = Path(config.DATA_ILLINOIS)
    if jalur_simpan is None:
        jalur_simpan = Path(config.DATA_BIGDATA)

    print(f"Membaca data Craigslist v3 : {jalur_craigslist}")
    df_cl = pd.read_parquet(jalur_craigslist)
    print(f"Baris Craigslist v3        : {len(df_cl):,}")

    print(f"Membaca data Dealer Illinois: {jalur_cis}")
    df_cis = pd.read_parquet(jalur_cis)
    print(f"Baris Dealer Illinois awal : {len(df_cis):,}")

    print("\nMelakukan harmonisasi skema data Dealer Illinois (tanpa imputasi pra-split)...")
    df_cis_standar = harmonisasi_cis_ke_standar(df_cis)
    print(f"Baris Dealer Illinois bersih: {len(df_cis_standar):,}")

    df_cl_standar = pd.DataFrame({
        "price": pd.to_numeric(df_cl["price"], errors="coerce").astype(float),
        "year": pd.to_numeric(df_cl["year"], errors="coerce").astype(int),
        "odometer": pd.to_numeric(df_cl["odometer"], errors="coerce").astype(float),
        "manufacturer": df_cl["manufacturer"].fillna("unknown").astype(str).str.lower().str.strip(),
        "model": df_cl["model"].fillna("unknown").astype(str).str.lower().str.strip(),
        "transmission": df_cl["transmission"].fillna("other").astype(str).str.lower().str.strip(),
        "fuel": df_cl["fuel"].fillna("other").astype(str).str.lower().str.strip(),
        "type": df_cl["type"].fillna("other").astype(str).str.lower().str.strip(),
        "cylinders": df_cl["cylinders"].fillna("other").astype(str).str.lower().str.strip(),
        "drive": df_cl["drive"].fillna("other").astype(str).str.lower().str.strip(),
        "paint_color": df_cl["paint_color"].fillna("unknown").astype(str).str.lower().str.strip(),
        "VIN": df_cl["VIN"].fillna("").astype(str).str.lower().str.strip(),
        "sumber_data": "craigslist",
    })

    df_bigdata = pd.concat([df_cl_standar, df_cis_standar], ignore_index=True)
    print(f"\nTotal baris gabungan Big Data v3: {len(df_bigdata):,}")

    jalur_simpan.parent.mkdir(parents=True, exist_ok=True)
    df_bigdata.to_parquet(jalur_simpan, index=False, compression="snappy")
    ukuran_mb = jalur_simpan.stat().st_size / (1024 * 1024)
    print(f"Selesai tersimpan di {jalur_simpan} ({ukuran_mb:.1f} MB) dalam {time.time() - t0:.1f} detik.")
    return df_bigdata


if __name__ == "__main__":
    gabungkan_dataset_bigdata()
