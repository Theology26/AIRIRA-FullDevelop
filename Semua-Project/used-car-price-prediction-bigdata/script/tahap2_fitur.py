import numpy as np
import pandas as pd

# ==============================================================================
# DEFINISI FITUR DAN STANDARISASI: CARPRICE AI
# ==============================================================================

# ------------------------------------------------------------------------------
# 1. FITUR MODEL CRAIGSLIST (13 Fitur Lengkap untuk Transaksi C2C / Perorangan)
# ------------------------------------------------------------------------------
# Penjelasan masing-masing fitur:
# 1.  year         : Tahun perakitan mobil (numerik). Menentukan tingkat depresiasi usia kendaraan.
# 2.  odometer     : Jarak tempuh dalam satuan mil (numerik). Menentukan keausan mekanis mesin.
# 3.  condition    : Kondisi fisik mobil (kategori: like new, excellent, good, fair, salvage, missing).
# 4.  cylinders    : Konfigurasi silinder mesin (kategori: 4 cylinders, 6 cylinders, 8 cylinders, dll).
# 5.  fuel         : Jenis bahan bakar (kategori: gas, diesel, hybrid, electric, other).
# 6.  title_status : Status hukum dokumen kepemilikan (kategori: clean, rebuilt, salvage, dll).
# 7.  transmission : Sistem transmisi penggerak (kategori: automatic, manual, other).
# 8.  drive        : Sistem penggerak roda (kategori: fwd, rwd, 4wd).
# 9.  size         : Klasifikasi dimensi bodi kendaraan (kategori: compact, mid-size, full-size).
# 10. type         : Model bentuk bodi mobil (kategori: sedan, suv, pickup, truck, coupe, hatchback, van, wagon).
# 11. paint_color  : Warna cat eksterior (kategori: white, black, silver, blue, red, grey, dll).
# 12. manufacturer : Pabrikan pembuat mobil (kategori kardinalitas tinggi: toyota, honda, ford, chevrolet, nissan).
# 13. model        : Varian nama tipe mobil (kategori kardinalitas tinggi: camry, civic, f-150, accord).

FITUR_NUMERIK_CRAIGSLIST = ["year", "odometer"]
FITUR_KATEGORI_CRAIGSLIST = [
    "condition", "cylinders", "fuel", "title_status", "transmission",
    "drive", "size", "type", "paint_color", "manufacturer", "model"
]
SEMUA_FITUR_CRAIGSLIST = FITUR_NUMERIK_CRAIGSLIST + FITUR_KATEGORI_CRAIGSLIST

# ------------------------------------------------------------------------------
# 2. FITUR MODEL BIG DATA (10 Fitur Bersama untuk Skala Masif >1 Juta Baris)
# ------------------------------------------------------------------------------
# Menyelaraskan kolom yang tersedia di kedua platform (Craigslist dan Dealer Illinois):
# Tanpa condition, title_status, dan size karena tidak dicatat oleh sistem dealer B2C.

FITUR_NUMERIK_BIGDATA = ["year", "odometer"]
FITUR_KATEGORI_BIGDATA = [
    "cylinders", "fuel", "transmission", "drive",
    "type", "paint_color", "manufacturer", "model"
]
SEMUA_FITUR_BIGDATA = FITUR_NUMERIK_BIGDATA + FITUR_KATEGORI_BIGDATA

# ------------------------------------------------------------------------------
# 3. FUNGSI PREPROCESSING DAN PENATAAN FITUR
# ------------------------------------------------------------------------------

def normalisasi_teks(nilai):
    """Menyeragamkan format teks menjadi huruf kecil dan membuang spasi kosong."""
    if pd.isna(nilai) or nilai is None:
        return "missing"
    s = str(nilai).strip().lower()
    return s if s and s != "nan" and s != "unknown" else "missing"

def susun_fitur_craigslist(df, median_train=None):
    """
    Menata tabel data menjadi 13 kolom fitur standar model Craigslist.
    """
    d = df.copy()
    if median_train is None:
        median_train = {"year": 2012.0, "odometer": 101500.0}

    for kolom in FITUR_KATEGORI_CRAIGSLIST:
        if kolom not in d.columns:
            d[kolom] = "missing"
        else:
            d[kolom] = d[kolom].apply(normalisasi_teks).astype(object)

    for kolom in FITUR_NUMERIK_CRAIGSLIST:
        if kolom not in d.columns:
            d[kolom] = median_train.get(kolom, 0.0)
        else:
            d[kolom] = pd.to_numeric(d[kolom], errors="coerce").fillna(median_train.get(kolom, 0.0)).astype(float)

    return d[SEMUA_FITUR_CRAIGSLIST]

def susun_fitur_bigdata(df, median_train=None):
    """
    Menata tabel data menjadi 10 kolom fitur standar model Big Data.
    """
    d = df.copy()
    if median_train is None:
        median_train = {"year": 2015.0, "odometer": 75000.0}

    for kolom in FITUR_KATEGORI_BIGDATA:
        if kolom not in d.columns:
            d[kolom] = "missing"
        else:
            d[kolom] = d[kolom].apply(normalisasi_teks).astype(object)

    for kolom in FITUR_NUMERIK_BIGDATA:
        if kolom not in d.columns:
            d[kolom] = median_train.get(kolom, 0.0)
        else:
            d[kolom] = pd.to_numeric(d[kolom], errors="coerce").fillna(median_train.get(kolom, 0.0)).astype(float)

    return d[SEMUA_FITUR_BIGDATA]

# Kompatibilitas dengan modul lama
susun_fitur = susun_fitur_craigslist
FITUR_KATEGORI = FITUR_KATEGORI_CRAIGSLIST
SEMUA_FITUR = SEMUA_FITUR_CRAIGSLIST
