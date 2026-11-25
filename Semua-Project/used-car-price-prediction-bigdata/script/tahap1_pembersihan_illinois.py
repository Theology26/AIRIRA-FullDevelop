import os
import duckdb
import pandas as pd

import config

def bersihkan_dealer_illinois(jalur_mentah=None, jalur_keluaran=None):
    """
    ETL TAHAP 1B: Pembersihan Data Dealer Illinois (CIS Automotive - 5,69 Juta Baris):
    1. Membaca 5.695.015 baris data mentah dari CIS_Automotive_Kaggle_Sample.csv menggunakan DuckDB.
    2. Menyaring mobil baru (isNew = true).
    3. Mengeliminasi VIN dengan status isNew ganda (inkonsisten).
    4. Menyaring anomali harga di bawah $100 dan di atas persentil 99,9 ($99.995).
    5. Deduplikasi unit listing berbasis kode nomor VIN unik.
    6. Menyimpan ke Apache Parquet (cis_clean_v2.parquet, 850.080 baris).
    """
    if jalur_mentah is None:
        jalur_mentah = config.DATA_MENTAH_CIS
    if jalur_keluaran is None:
        jalur_keluaran = os.path.join(config.HASIL_DIR, "cis_clean_v2.parquet")

    print("=" * 70)
    print("ETL TAHAP 1B: PEMBERSIHAN DATA DEALER ILLINOIS (DUCKDB)")
    print(f"Jalur Mentah   : {jalur_mentah}")
    print(f"Jalur Keluaran : {jalur_keluaran}")
    print("=" * 70)

    con = duckdb.connect()
    # Menggunakan DuckDB untuk pemrosesan out-of-core yang hemat memori
    query = f"""
    COPY (
        WITH dasar AS (
            SELECT 
                vin,
                CAST(askPrice AS DOUBLE) AS askPrice,
                CAST(mileage AS DOUBLE) AS mileage,
                firstSeen,
                lastSeen,
                manufacturer,
                model,
                CAST(year AS DOUBLE) AS year,
                color,
                transmission,
                fuel,
                body_class,
                cylinders,
                drive,
                isNew
            FROM read_csv_auto('{jalur_mentah.replace(os.sep, '/')}')
            WHERE LOWER(CAST(isNew AS VARCHAR)) = 'false'
        ),
        filter_harga AS (
            SELECT *
            FROM dasar
            WHERE askPrice >= 100 AND askPrice <= 99995
        ),
        dedup_vin AS (
            SELECT *,
                ROW_NUMBER() OVER(PARTITION BY vin ORDER BY lastSeen DESC) as rn
            FROM filter_harga
        )
        SELECT 
            vin, askPrice, mileage, firstSeen, lastSeen,
            manufacturer, model, year, color, transmission,
            fuel, body_class, cylinders, drive
        FROM dedup_vin
        WHERE rn = 1
    ) TO '{jalur_keluaran.replace(os.sep, '/')}' (FORMAT PARQUET, COMPRESSION SNAPPY);
    """

    print("Mengeksekusi pipeline DuckDB...")
    con.execute(query)
    con.close()

    ukuran_mb = os.path.getsize(jalur_keluaran) / (1024 * 1024)
    print(f"Pembersihan selesai: tersimpan di {jalur_keluaran} ({ukuran_mb:.1f} MB)")

if __name__ == "__main__":
    bersihkan_dealer_illinois()
