import os
from pathlib import Path

# Akar direktori kerja CARPRICEPREDICTION (Self-contained)
AKAR = Path(__file__).resolve().parent.parent

# Jalur subfolder utama
SCRIPT_DIR = AKAR / "script"
DATASET_DIR = AKAR / "dataset"
HASIL_DIR = DATASET_DIR
MODEL_DIR = AKAR / "model"
MODEL_CL_DIR = MODEL_DIR / "model_craigslist"
MODEL_BD_DIR = MODEL_DIR / "model_bigdata"
MODEL_FINAL_DIR = MODEL_DIR / "model_final"
FIGUR_DIR = AKAR / "figur"
DOCS_DIR = AKAR / "docs"
RUNS_DIR = AKAR / "runs"

# Jalur dataset bersih (v3: hasil revisi pembersihan anomali harga, tahun, dan odometer)
DATA_CRAIGSLIST_V2 = DATASET_DIR / "craigslist_final_v2.parquet"
DATA_BIGDATA_V2 = DATASET_DIR / "bigdata_1juta.parquet"
DATA_CRAIGSLIST = DATASET_DIR / "craigslist_clean_v3.parquet"
DATA_ILLINOIS = DATASET_DIR / "cis_clean_v2.parquet"
DATA_BIGDATA = DATASET_DIR / "bigdata_clean_v3.parquet"

# Jalur data mentah asli di root workspace (jika ingin ETL ulang dari nol)
AKAR_ROOT = AKAR.parent
DATA_MENTAH_CRAIGSLIST = AKAR_ROOT / "data_mentah" / "vehicles.csv"
DATA_MENTAH_CIS = AKAR_ROOT / "Automotive Price Prediction Dataset" / "CIS_Automotive_Kaggle_Sample.csv"

# Konstanta konversi mata uang dan jarak
USD_TO_IDR = 16_000
MILE_TO_KM = 1.60934

def ke_rupiah(dolar):
    """Mengonversi nilai USD ke Rupiah."""
    return float(dolar) * USD_TO_IDR

def ke_dolar(rupiah):
    """Mengonversi nilai Rupiah ke USD."""
    return float(rupiah) / USD_TO_IDR

def ke_km(mil):
    """Mengonversi jarak mil ke kilometer."""
    return float(mil) * MILE_TO_KM

def ke_mil(km):
    """Mengonversi jarak kilometer ke mil."""
    return float(km) / MILE_TO_KM

def rupiah(angka):
    """Format angka menjadi teks mata uang Rupiah."""
    return "Rp " + f"{round(angka):,}".replace(",", ".")

def format_usd(angka):
    """Format angka menjadi teks mata uang USD."""
    return f"${float(angka):,.2f}"

def km(angka):
    """Format angka jarak tempuh kilometer."""
    return f"{round(angka):,}".replace(",", ".") + " km"
