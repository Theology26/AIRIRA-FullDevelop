# Panduan Training ML: Prediksi Harga Mobil Bekas (Revisi v3)

**Untuk:** Tim Proyek COMP6678004 Big Data Analytics for Business  
**Lingkungan Eksekusi:** Python 3.12, CUDA GPU untuk XGBoost, CPU Multi-Thread untuk CatBoost & LightGBM

---

## 0. Aturan Baku Pelatihan

1. Split data (`Train Fit`, `Validation`, `Sacred Test`) wajib dilakukan sebelum imputasi median, encoding target, atau pelatihan model.
2. Seluruh pemisahan wajib memakai `bagi_data_grup()` berbasis nomor VIN dengan verifikasi asersi irisan grup = `0`.
3. `Sacred Test` hanya dievaluasi satu kali setelah parameter dikunci.
4. Seluruh angka metrik diambil langsung dari berkas JSON di `runs/` dan `model/`.
5. Pengujian setara wajib memakai protokol di `config.py` dan mencatat seluruh angka ke `hasil/hasil_setara.json`; CIS hanya sebagai validasi eksternal.

---

## 1. Dataset dan Pipeline Pembersihan v3

| Dataset | Berkas | Jumlah Baris Bersih | Keterangan |
|---|---|---|---|
| Craigslist Spesialis v3 | `dataset/craigslist_clean_v3.parquet` | 202.493 | Filter harga `$1.000-$95.000`, tahun `1990-2026`, odometer `100-500.000` mil |
| CIS Dealer Illinois | `dataset/cis_clean_v2.parquet` | 850.080 | Hasil ETL DuckDB dari 5.695.015 baris mentah |
| Big Data Gabungan v3 | `dataset/bigdata_clean_v3.parquet` | 1.051.451 | 202.493 Craigslist + 848.958 Illinois; odometer kosong dijaga sebagai `NaN` hingga pasca-split |

Perintah membangun ulang dataset bersih v3:
```powershell
python script/tahap1_pembersihan_craigslist.py
python script/tahap1_gabung_bigdata.py
```

---

## 2. Pemisahan Data dan Rekayasa Fitur (`script/tahap2_fitur.py`)

```python
from tahap2_fitur import bagi_data_grup, hitung_median_fit, fit_tabular_preprocessor

fit_idx, val_idx, test_idx, grup_id, split_info = bagi_data_grup(
    df, target_col="price", test_size=0.20, val_size=0.15, random_state=42
)
medians = hitung_median_fit(df.iloc[fit_idx], FITUR_NUMERIK_CRAIGSLIST)
X_fit_mat, artifacts = fit_tabular_preprocessor(X_fit, y_fit, grup_id[fit_idx])
```

Fitur yang disusun:
- **Numerik dasar (2):** `year`, `odometer` (diimputasi memakai median `Train Fit`).
- **Turunan non-target (4):** `vehicle_age`, `log_odometer`, `miles_per_year`, `brand_model` (ditambah `odometer_missing` untuk Big Data).
- **Encoding untuk XGBoost & LightGBM:** 5-fold *GroupKFold Out-of-Fold Smoothed Target Encoding* (`smooth=20`), *Frequency Encoding*, dan *One-Hot Encoding* kategori rendah. Artefak disimpan ke `preprocessor_artifacts.json`.
- **Fitur untuk CatBoost:** Fitur kategorikal asli plus `brand_model` diproses langsung oleh Ordered Boosting, ditambah 4 fitur turunan numerik.

---

## 3. Menjalankan Pelatihan dan Evaluasi

```powershell
# 1. Pelatihan 3 model Craigslist (CatBoost depth=10 + q10/q90, XGBoost CUDA, LightGBM)
python script/tahap3_training_3model.py

# 2. Pelatihan & komparasi 3 model Big Data (1.051.451 baris)
python script/tahap3_training_bigdata.py

# 3. Komparasi Craigslist vs Big Data pada semua metrik
python script/tahap4_evaluasi.py

# 4. Benchmark 5 model (Dummy, Random Forest, XGBoost, LightGBM, CatBoost) + 7 grafik
python script/benchmark_semua_model.py
```

---

## 4. Metrik Evaluasi (`script/metrik_evaluasi.py`)

Setiap eksekusi mencatat metrik lengkap ke folder `runs/` dan `model/`:
- **Titik & Skala:** `MAE`, `RMSE`, `MedAE`, `R²`, `Adjusted R²`, `P95 Abs Error`, `MBE`.
- **Persentase & Log:** `MAPE`, `MdAPE`, `sMAPE`, `RMSLE`.
- **Toleransi Bisnis:** `Within ±15%` dan `Within ±20%`.
- **Interval Nominal 80% CatBoost (`[q10, q90]`):** `Cakupan 80%`, `Lebar Rentang`, `Pinball q10`, `Pinball q90`.

---

## 5. Inferensi CLI dan Aplikasi Web

```powershell
# Uji prediksi CLI varian Craigslist (konsensus 3 model)
python script/tahap5_prediksi.py --contoh

# Uji prediksi CLI varian Big Data (CatBoost + rentang q10/q90)
python script/tahap5_prediksi.py --model bigdata --contoh

# Jalankan server web AIRIRA dari folder AIRIRA-Web
python server.py
```

---

## 6. Pelatihan Penyetaraan 3 Model (`Latih_Model_setara.ipynb`)

Pengujian ini menyamakan perlakuan ketiga algoritma agar perbandingan tidak dipengaruhi perbedaan input fitur atau anggaran tuning. Rincian perbedaan terhadap pipeline v3 ada di `audit_perbedaan.md`.

| Dimensi | Nilai |
|---|---|
| Protokol | Harga >= $100, batas atas persentil 99,9 data latih, tahun 1990-2026, odometer 100.000-500.000 mil |
| Data | `dataset/vehicles.csv` 295.451 baris -> 101.215 baris bersih (fit 72.908 / val 8.067 / test 20.141) |
| Fitur | Satu matriks 73 kolom untuk ketiga model |
| Tuning | `RandomizedSearch` manual 8 percobaan per model, `random_state=42`, seleksi RMSE validation |
| Anggaran | early stopping 50, maksimum 1.500 pohon, XGBoost CPU (`tree_method=hist`) |
| Validasi eksternal | CIS 831.912 baris, evaluasi sekali setelah model terkunci |
| Output | `hasil/hasil_setara.json` (552 detik eksekusi penuh) |

```powershell
# Instalasi lingkungan dengan versi eksak
pip install -r requirements.txt

# Eksekusi lokal
jupyter nbconvert --to notebook --execute Latih_Model_setara.ipynb --output Latih_Model_setara_tereksekusi.ipynb
```

Untuk Colab: unggah `Latih_Model_setara.ipynb` ke Google Drive, mount Drive, arahkan `ROOT` ke folder proyek, lalu jalankan sel Setup (otomatis memakai `config.py` bila ada, SimpleNamespace bila tidak) dan Run All.
