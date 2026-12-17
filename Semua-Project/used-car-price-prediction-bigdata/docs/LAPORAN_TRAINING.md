# Laporan Pelatihan Model: CarPrice AI (Revisi v3)

**Tanggal Eksekusi:** 4 Desember 2026 (pipeline v3); 15 Desember 2026 (penyetaraan)  
**Sumber Bukti Run:** `runs/hasil_evaluasi_3model_lengkap.json`, `runs/hasil_evaluasi_bigdata_3model.json`, `runs/split_manifest.json`, `hasil/hasil_setara.json`  
**Sumber Data:** `dataset/craigslist_clean_v3.parquet` (202.493 baris), `dataset/bigdata_clean_v3.parquet` (1.051.451 baris), dan `dataset/vehicles.csv` (295.451 baris untuk pengujian setara)

---

## 1. Ringkasan Eksekutif

Pelatihan ulang v3 menerapkan pembersihan anomali data (harga `$1.000-$95.000`, tahun `1990-2026`, odometer `100-500.000` mil), pemisahan 3-partisi berbasis VIN (`Train Fit`, `Validation`, `Sacred Test`), rekayasa fitur non-target, serta *early stopping* pada set validasi untuk seluruh model utama (CatBoost, XGBoost CUDA, dan LightGBM).

Pada 15 Desember 2026 pelatihan penyetaraan dijalankan ulang dengan perlakuan identik untuk ketiga algoritma (satu matriks fitur, tuning 8 percobaan per model, anggaran pohon sama). Hasilnya memperlihatkan ketiga model berhimpit rapat pada $R^2$ `0,7470-0,7507` dengan selisih RMSE test `28,82` USD, ditambah evaluasi eksternal CIS `831.912` baris. Rincian ada di bagian 7.

| Dimensi / Metrik | Craigslist v3 (Terbaik / CatBoost) | Big Data v3 (Terbaik / CatBoost) |
|---|---|---|
| Total Baris Bersih | 202.493 baris | 1.051.451 baris |
| Partisi Fit / Val / Test | 138.117 / 24.068 / 40.308 | 755.921 / 84.369 / 211.161 |
| Test MAE Terbaik | $2.834,56 (XGB) / $2.841,87 (CB) | $2.480,62 (XGB) / $2.600,30 (CB) |
| Test RMSE Terbaik | $4.905,43 (XGB) / $4.947,05 (CB) | $3.806,91 (XGB) / $3.983,87 (CB) |
| Test MedAE Terbaik | $1.651,33 (CB) / $1.657,09 (XGB) | $1.664,62 (XGB) / $1.748,19 (CB) |
| Test $R^2$ Terbaik | 0,8564 (XGB) / 0,8539 (CB) | 0,9003 (XGB) / 0,8908 (CB) |
| MdAPE Terbaik | 14,59% (XGB) / 14,63% (CB) | 10,56% (XGB) / 11,10% (CB) |
| RMSLE Terbaik | 0,3774 (XGB) / 0,3805 (CB) | 0,2373 (XGB) / 0,2471 (CB) |
| Akurasi Within ±20% | 62,96% (XGB) / 62,71% (CB) | 76,42% (XGB) / 74,78% (CB) |
| Cakupan Nominal 80% [q10, q90] (CB) | 77,85% (lebar $8.978,73) | 79,87% (lebar $8.665,78) |

---

## 2. Pemisahan Data dan Verifikasi Bebas Kebocoran

Pemisahan dilakukan oleh `bagi_data_grup()` di `script/tahap2_fitur.py` menggunakan pengelompokan nomor VIN (cadangan `manufacturer_model_year`).

```text
Craigslist Clean v3: 202.493 baris
├── Train Fit (68,21%) : 138.117 baris (88.526 grup unik)
├── Validation (11,89%):  24.068 baris (15.623 grup unik)
└── Sacred Test (19,91%): 40.308 baris (26.038 grup unik)

Big Data Clean v3: 1.051.451 baris
├── Train Fit (71,89%) : 755.921 baris (704.984 grup unik)
├── Validation (8,02%) :  84.369 baris (78.332 grup unik)
└── Sacred Test (20,08%): 211.161 baris (195.829 grup unik)
```

**Hasil Uji Irisan Grup (`assert` di kode):**
* Irisan Train Fit dan Validation: **0** (Craigslist & Big Data)
* Irisan Train Fit dan Sacred Test: **0** (Craigslist & Big Data)
* Irisan Validation dan Sacred Test: **0** (Craigslist & Big Data)

---

## 3. Rekayasa Fitur dan Penyetaraan Preprocessing

Seluruh transformasi numerik (median imputasi) dan kategorikal dilatih eksklusif pada `Train Fit`:
1. **Fitur Turunan (`_tambah_fitur_turunan_tabular`):** `vehicle_age`, `log_odometer`, `miles_per_year`, dan `brand_model`.
2. **Preprocessing Tabular untuk XGBoost & LightGBM:**
   - 5-fold *GroupKFold Out-of-Fold Smoothed Target Encoding* (`smooth=20`) dan *Frequency Encoding* untuk `manufacturer`, `model`, dan `brand_model`.
   - *One-Hot Encoding* untuk kategori kardinalitas rendah (total 77 kolom untuk Craigslist; 58 kolom untuk Big Data termasuk `odometer_missing`).
   - Artefak disimpan ke `model/model_craigslist/preprocessor_artifacts.json` dan `model/model_bigdata/preprocessor_artifacts.json`.
3. **Fitur CatBoost:** Menggunakan fitur kategori asli ditambah `brand_model`, `vehicle_age`, `log_odometer`, dan `miles_per_year` (`cat_features` diproses secara Ordered Boosting di CPU multi-thread karena CatBoost 1.2.10 GPU mengalami hang pada arsitektur GPU Blackwell RTX 5050).

---

## 4. Perbandingan Performa di Set Validasi vs Sacred Test (Craigslist v3)

Pengujian pada set validasi memastikan model tidak mengalami overfitting sebelum menyentuh `Sacred Test`:

| Model | Val MAE | Test MAE | Val RMSE | Test RMSE | Val $R^2$ | Test $R^2$ | Best Iter | Waktu Latih |
|---|---|---|---|---|---|---|---|---|
| **CatBoost (`depth=10`)** | $2.812,94 | $2.841,87 | $4.716,98 | $4.947,05 | 0,8612 | 0,8539 | 1997 | 651,93 dtk |
| **XGBoost (CUDA)** | $2.780,27 | $2.834,56 | $4.621,70 | $4.905,43 | 0,8668 | 0,8564 | 1232 | 24,43 dtk |
| **LightGBM** | $2.797,09 | $2.854,46 | $4.644,34 | $4.936,41 | 0,8655 | 0,8546 | 1203 | 20,63 dtk |

Selisih performa antara partisi validasi dan *sacred test* sangat rapat (gap MAE hanya `$28-$57`), menandakan kapasitas generalisasi yang stabil tanpa kebocoran data.

---

## 5. Ringkasan Metrik Lengkap pada Sacred Test Set

### 5.1 Craigslist v3 (40.308 baris uji)
| Metrik | CatBoost | XGBoost | LightGBM |
|---|---:|---:|---:|
| MAE (USD) | 2.841,87 | **2.834,56** | 2.854,46 |
| RMSE (USD) | 4.947,05 | **4.905,43** | 4.936,41 |
| MedAE (USD) | **1.651,33** | 1.657,09 | 1.672,58 |
| $R^2$ | 0,8539 | **0,8564** | 0,8546 |
| Adjusted $R^2$ | 0,8539 | **0,8561** | 0,8543 |
| MAPE (%) | 31,05% | **31,02%** | 31,12% |
| MdAPE (%) | 14,63% | **14,59%** | 14,74% |
| sMAPE (%) | 21,68% | **21,67%** | 21,75% |
| RMSLE | 0,3805 | **0,3774** | 0,3803 |
| Within ±15% (%) | 50,99% | **51,07%** | 50,76% |
| Within ±20% (%) | 62,71% | **62,96%** | 62,51% |
| P95 Abs Error (USD) | **9.282,98** | 9.364,61 | 9.420,62 |
| Mean Bias Error (USD) | **+35,85** | +164,34 | +190,34 |

### 5.2 Big Data v3 (211.161 baris uji dari 1.051.451 baris)
| Metrik | CatBoost | XGBoost | LightGBM |
|---|---:|---:|---:|
| MAE (USD) | 2.600,30 | **2.480,62** | 2.492,20 |
| RMSE (USD) | 3.983,87 | **3.806,91** | 3.808,88 |
| MedAE (USD) | 1.748,19 | **1.664,62** | 1.681,38 |
| $R^2$ | 0,8908 | **0,9003** | 0,9002 |
| Adjusted $R^2$ | 0,8908 | **0,9002** | 0,9001 |
| MAPE (%) | 18,26% | **17,49%** | 17,60% |
| MdAPE (%) | 11,10% | **10,56%** | 10,65% |
| sMAPE (%) | 15,50% | **14,86%** | 14,97% |
| RMSLE | 0,2471 | **0,2373** | 0,2419 |
| Within ±15% (%) | 62,77% | **64,74%** | 64,41% |
| Within ±20% (%) | 74,78% | **76,42%** | 76,19% |
| P95 Abs Error (USD) | 7.769,84 | **7.426,58** | 7.450,15 |
| Mean Bias Error (USD) | -27,69 | +16,36 | **+16,19** |

---

## 6. Diagnosis dan Catatan Operasional

1. **Pembersihan Anomali & Split Bebas Kebocoran:** Menghapus harga `< $1.000` dan odometer/tahun tak wajar memangkas `P95 Error` dan menstabilkan `RMSLE` (`0,3774` di Craigslist dan `0,2373` di Big Data).
2. **Keunggulan Komplementer Model:** Pada Craigslist, CatBoost mencatat `MedAE`, `P95 Error`, dan `MBE` terbaik sekaligus menyediakan interval kuantil `[q10, q90]`, sementara XGBoost CUDA mencetak `MAE`, `RMSE`, dan `R²` terbaik dengan waktu latih hanya 24,43 detik (34,81 detik pada 1 juta baris).
3. **Integritas Data:** Seluruh angka bersumber langsung dari keluaran eksekusi di folder `runs/` dan `model/` per 4 Desember 2026.

---

## 7. Pelatihan Penyetaraan (15 Desember 2026)

Sumber: `Latih_Model_setara.ipynb` (dieksekusi penuh dalam 552 detik tanpa galat) dan `hasil/hasil_setara.json`. Perbedaan perlakuan terhadap pipeline v3 tercatat di `audit_perbedaan.md`.

| Dimensi | Nilai |
|---|---|
| Protokol | Harga >= $100, batas atas persentil 99,9 data latih ($79.951), tahun 1990-2026, odometer 100.000-500.000 mil, buang kondisi new/salvage |
| Partisi | fit 72.908 / val 8.067 / test 20.141 (validasi 10% dari partition latih) |
| Tuning | 8 percobaan per model, `random_state=42`, seleksi berdasarkan RMSE validation |
| Anggaran | early stopping 50, maksimum 1.500 pohon, XGBoost `tree_method=hist` CPU saja |
| Fitur | 73 kolom matriks bersama: imputasi median fit-only, OOF target encoding, frequency, one-hot |
| Lingkungan | Python 3.12.10, CatBoost 1.2.10, XGBoost 3.4.1, LightGBM 4.7.0, scikit-learn 1.9.1 |

### 7.1 Parameter Terbaik dan RMSE Validation

| Model | Parameter terbaik | Val RMSE (USD) | Asal percobaan |
|---|---|---:|---|
| CatBoost | `depth=8`, `lr=0,0661`, `l2_leaf_reg=1,43`, `random_strength=0,58` | 3.981,51 | percobaan ke-2 |
| XGBoost | `max_depth=10`, `lr=0,0555`, `min_child_weight=7,35`, `reg_lambda=1,59`, `subsample=0,883`, `colsample_bytree=0,608` | 3.982,80 | percobaan ke-2 |
| LightGBM | `max_depth=10`, `num_leaves=31`, `lr=0,0646`, `min_child_samples=7`, `reg_lambda=0,11`, `subsample=0,988`, `colsample_bytree=0,933` | 4.026,15 | percobaan ke-2 |

### 7.2 Metrik Test Set (20.141 baris)

| Metrik | CatBoost | XGBoost | LightGBM |
|---|---:|---:|---:|
| MAE (USD) | 2.384,06 | **2.381,82** | 2.415,95 |
| RMSE (USD) | **3.891,66** | 3.900,10 | 3.920,48 |
| MedAE (USD) | 1.529,54 | **1.512,68** | 1.553,20 |
| $R^2$ | **0,7507** | 0,7496 | 0,7470 |
| Adjusted $R^2$ | **0,7498** | 0,7487 | 0,7460 |
| MdAPE (%) | 19,09% | **18,85%** | 19,41% |
| RMSLE | 0,4559 | **0,4464** | 0,4474 |
| Within ±15% (%) | 40,83% | **41,21%** | 40,27% |
| Within ±20% (%) | 51,86% | **52,42%** | 51,17% |
| P95 Abs Error (USD) | **7.346,59** | 7.424,19 | 7.468,30 |
| Mean Bias Error (USD) | **+24,45** | +25,72 | +16,65 |
| Cakupan [q10, q90] (%) | 75,44% | 72,43% | **75,57%** |
| Lebar rentang (USD) | 6.852,61 | **6.328,48** | 6.991,92 |

Selisih RMSE test antar model hanya 28,82 USD. Angka absolut lebih rendah dari pipeline v3 karena populasi berbeda (101.215 baris, batas atas $79.951, data latih 72.908 baris), bukan karena pelatihan gagal.

### 7.3 Validasi Eksternal CIS (831.912 baris)

| Metrik | CatBoost | XGBoost | LightGBM |
|---|---:|---:|---:|
| RMSE (USD) | **14.063,09** | 14.210,31 | 14.181,82 |
| $R^2$ | **-0,5373** | -0,5697 | -0,5634 |
| MdAPE (%) | **55,65%** | 56,48% | 56,63% |
| Within ±20% (%) | 8,11% | **8,50%** | 7,76% |
| Mean Bias Error (USD) | **-10.840,80** | -10.890,36 | -10.982,02 |
| Cakupan [q10, q90] (%) | 13,64% | 14,91% | **15,86%** |

CIS tidak pernah dipakai untuk latih, tuning, atau pemilihan fitur. $R^2$ negatif dan MBE sekitar -$10.800 menunjukkan domain shift: inventori dealer CIS harganya jauh di atas iklan perorangan Craigslist, sehingga model Craigslist sistematis memprediksi terlalu rendah untuk populasi tersebut.
