"""Konfigurasi tunggal untuk Latih_Model_setara.ipynb / Latih_Model_Setara.py.

Semua path & konstanta perbandingan ada di file ini — jangan menulis path
absolut atau angka protokol di tempat lain.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET_DIR = ROOT / "dataset"
HASIL_DIR = ROOT / "hasil"

# Snapshot Bab 3: 426.880 baris. Berkas `vehicles.csv` lokal (295.451 baris)
# adalah snapshot berbeda; jangan dihapus, hanya tidak dipakai di protokol ini.
DATA_CRAIGSLIST = DATASET_DIR / "vehicles2.csv"
DATA_CIS = DATASET_DIR / "CIS_Automotive_Kaggle_Sample.csv"
DATA_CARSOME = DATASET_DIR / "used_car.csv"
HASIL_JSON = HASIL_DIR / "hasil_final.json"

RANDOM_STATE = 42
N_ITER = 8
N_ESTIMATORS_MAX = 1500
EARLY_STOPPING_ROUNDS = 50

HARGA_MIN = 100.0
HARGA_PERSENTIL = 99.9

TEST_SIZE = 0.20
VAL_SIZE = 0.10
UJI_FOLD = 3
KALIBRASI_RATIO = 0.20

USD_TO_IDR = 16000
MILE_TO_KM = 1.60934
SNAPSHOT_MOBIL_INDONESIA = 2023

FITUR_NUMERIK = ["year", "odometer"]
FITUR_KATEGORI_LOW = [
    "condition",
    "cylinders",
    "fuel",
    "title_status",
    "transmission",
    "drive",
    "size",
    "type",
    "paint_color",
]
FITUR_KATEGORI_HIGH = ["manufacturer", "model"]
FITUR_CRAIGSLIST = FITUR_NUMERIK + FITUR_KATEGORI_LOW + FITUR_KATEGORI_HIGH

KOL_CRAIGSLIST = [
    "price",
    "year",
    "condition",
    "cylinders",
    "fuel",
    "title_status",
    "transmission",
    "drive",
    "size",
    "type",
    "paint_color",
    "manufacturer",
    "model",
    "VIN",
    "odometer",
]

MODEL_NAMES = ["CatBoost", "XGBoost", "LightGBM"]
QUANTILE = (0.10, 0.90)
