# Laporan Pengujian dan Evaluasi: Prediksi Harga Mobil Bekas (Revisi v3)

**Tanggal:** 15 Desember 2026  
**Status:** Hasil Pengujian Final Terverifikasi (Sumber: `runs/`, `model/`, `hasil/hasil_setara.json`, dan `docs/figur/`)

---

## 1. Protokol Evaluasi

Pengujian model dijalankan dengan protokol pemisahan 3-partisi berbasis nomor VIN melalui `bagi_data_grup()` untuk mencegah kebocoran data:

| Tahap | Data Craigslist v3 | Data Big Data v3 | Aturan |
|---|---|---|---|
| **Train Fit** | 138.117 baris (68,21%) | 755.921 baris (71,89%) | Fitting model, median imputasi, dan OOF target encoding |
| **Validation** | 24.068 baris (11,89%) | 84.369 baris (8,02%) | *Early stopping* dan penalaan parameter tanpa menyentuh test set |
| **Sacred Test** | 40.308 baris (19,91%) | 211.161 baris (20,08%) | Pengujian akhir satu kali pada model terkunci |

Verifikasi asersi irisan grup VIN antar seluruh pasangan partisi bernilai **0** (nol kebocoran data).

---

## 2. Daftar Metrik Evaluasi (Di Luar $R^2$ dan MAE)

| Metrik | Definisi | Kegunaan Praktis |
|---|---|---|
| **MAE (USD)** | Rata-rata selisih absolut harga aktual dan prediksi | Rata-rata deviasi harga dalam satuan dolar |
| **RMSE (USD)** | Akar rata-rata kuadrat selisih error | Peka terhadap kesalahan prediksi besar |
| **MedAE (USD)** | Nilai tengah (median) selisih absolut | Mengukur error tipikal tanpa terpengaruh outlier mewah |
| **$R^2$ & Adjusted $R^2$** | Proporsi varians target yang dijelaskan model (disesuaikan jumlah fitur) | Menilai kekuatan penjelas model terhadap skala dataset |
| **MAPE & MdAPE (%)** | Rata-rata dan median persentase error absolut | Mengukur akurasi relatif antara mobil murah dan mahal |
| **sMAPE (%)** | Rata-rata persentase error simetris | Mengurangi bias skala persentase |
| **RMSLE** | RMSE pada skala `log1p(harga)` | Menilai proporsionalitas error lintas rentang harga |
| **Within ±15% & ±20%** | Persentase prediksi yang meleset maksimal 15% / 20% | Metrik kesiapan bisnis yang mudah dibaca pengguna |
| **P95 Abs Error (USD)** | Persentil ke-95 error absolut | Memantau batas error terburuk pada 5% kasus tersulit |
| **MBE (USD)** | Rata-rata `prediksi - aktual` | Mendeteksi kecenderungan overprice atau underprice |
| **Cakupan 80% & Pinball** | Persentase data di dalam `[q10, q90]` (target nominal 80%), lebar rentang, dan pinball loss | Menilai kualitas interval ketidakpastian (sekitar 8 dari 10 mobil sejenis) |

---

## 3. Hasil Benchmark 5 Model pada Craigslist v3 (40.308 unit uji)

Sumber: [benchmark_semua_model.json](../runs/benchmark_semua_model.json)

| Model Regresi | MAE (USD) | RMSE (USD) | MedAE (USD) | $R^2$ | Adj. $R^2$ | MdAPE | sMAPE | RMSLE | Within ±20% | P95 Error |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline Dummy (Median) | 9.287,39 | 13.460,42 | 6.600,00 | -0,0813 | -0,0813 | 55,25% | 63,23% | 0,8513 | 16,16% | 28.600,00 |
| Random Forest | 3.655,54 | 6.524,03 | 1.986,00 | 0,7460 | 0,7455 | 17,38% | 26,95% | 0,4508 | 55,51% | 12.221,23 |
| **XGBoost (CUDA)** | **2.834,56** | **4.905,43** | 1.657,08 | **0,8564** | **0,8561** | **14,59%** | **21,67%** | **0,3774** | **62,96%** | 9.364,61 |
| **CatBoost (`depth=10`)** | 2.841,87 | 4.947,05 | **1.651,33** | 0,8539 | 0,8539 | 14,63% | 21,68% | 0,3805 | 62,71% | **9.282,98** |
| **LightGBM** | 2.854,46 | 4.936,41 | 1.672,58 | 0,8546 | 0,8543 | 14,74% | 21,75% | 0,3803 | 62,51% | 9.420,62 |

Grafik visualisasi hasil benchmark:
* [figur/01_komparasi_model_rmse_mae.png](./figur/01_komparasi_model_rmse_mae.png): Perbandingan MAE, RMSE, dan MedAE seluruh model.
* [figur/05_perbandingan_r2_model.png](./figur/05_perbandingan_r2_model.png): Perbandingan $R^2$ dan Adjusted $R^2$ kelima model.
* [figur/05b_perbandingan_3_model_utama.png](./figur/05b_perbandingan_3_model_utama.png): Perbandingan $R^2$ dan MAE tiga model utama pada Craigslist v3 vs Big Data 1,05 juta baris.
* [figur/07_komparasi_metrik_tambahan.png](./figur/07_komparasi_metrik_tambahan.png): Dashboard 8 metrik tambahan di luar $R^2$ dan MAE (MedAE, MAPE, MdAPE, sMAPE, RMSLE, P95 Abs Error, Within ±15%, Within ±20%).

---

## 4. Visualisasi Uji Akhir XGBoost (Craigslist & Big Data)

* [figur/02_scatter_aktual_vs_prediksi.png](./figur/02_scatter_aktual_vs_prediksi.png): Scatter plot harga aktual vs prediksi XGBoost pada Craigslist ($R^2 = 0,8564$) dan Big Data 1,05M ($R^2 = 0,9003$).
* [figur/03_distribusi_residual_error.png](./figur/03_distribusi_residual_error.png): Distribusi residual error XGBoost pada Craigslist dan Big Data 1,05M.
* [figur/04_rentang_kuantil_uncertainty.png](./figur/04_rentang_kuantil_uncertainty.png): Pita ketidakpastian kuantil XGBoost `[q10, q90]` pada 100 mobil uji.
* [figur/08_feature_importance_xgboost.png](./figur/08_feature_importance_xgboost.png): Top 15 fitur paling berpengaruh pada model XGBoost (Craigslist dan Big Data 1,05M).
* [figur/09_learning_curve_xgboost.png](./figur/09_learning_curve_xgboost.png): Kurva konvergensi pelatihan XGBoost (`Train Fit` vs `Validation RMSE`) pada Craigslist dan Big Data 1,05M.
* [figur/10_distribusi_harga_dan_error_segmen.png](./figur/10_distribusi_harga_dan_error_segmen.png): Distribusi harga dataset bersih v3 serta rincian MdAPE per segmen harga dan MAE per era tahun pada XGBoost Big Data.

---

## 5. Komparasi Skalabilitas: Craigslist (202k) vs Big Data (>1 Juta Baris)

Sumber: [komparasi_dua_model.json](../runs/komparasi_dua_model.json) dan [hasil_evaluasi_bigdata_3model.json](../runs/hasil_evaluasi_bigdata_3model.json).

### 5.1 Perbandingan Model CatBoost (Craigslist vs Big Data)
| Dimensi Pengujian | Model 1: Craigslist (v3) | Model 2: Big Data (v3) | Perubahan |
|---|---|---|---|
| Volume Data Total | 202.493 baris | **1.051.451 baris** | +419% volume data |
| Ukuran Test Set Sakral | 40.308 baris | **211.161 baris** | 5,2x sampel uji |
| Test MAE (USD) | $2.841,87 | **$2.600,30** | Turun $241,57 |
| Test RMSE (USD) | $4.947,05 | **$3.983,87** | Turun 19,5% |
| Koefisien Determinasi ($R^2$) | 0,8539 | **0,8908** | Naik +3,69 poin |
| MdAPE (%) | 14,63% | **11,10%** | Error relatif menyusut |
| RMSLE | 0,3805 | **0,2471** | Jauh lebih presisi |
| Akurasi Within ±20% | 62,71% | **74,78%** | Naik +12,07 poin |
| Cakupan Interval 80% (`[q10, q90]`) | 77,85% (lebar $8.978,73) | **79,87%** (lebar $8.665,78) | Tepat sesuai target nominal 80% |

### 5.2 Perbandingan 3 Model pada Skala Big Data (211.161 baris uji)
| Model | MAE (USD) | RMSE (USD) | MedAE (USD) | $R^2$ | MdAPE | RMSLE | Within ±15% | Within ±20% | Waktu Latih |
|---|---|---|---|---|---|---|---|---|---|
| **XGBoost (CUDA)** | **2.480,62** | **3.806,91** | **1.664,62** | **0,9003** | **10,56%** | **0,2373** | **64,74%** | **76,42%** | 34,81 dtk |
| **LightGBM** | 2.492,20 | 3.808,88 | 1.681,38 | 0,9002 | 10,65% | 0,2419 | 64,41% | 76,19% | 78,29 dtk |
| **CatBoost** | 2.600,30 | 3.983,87 | 1.748,19 | 0,8908 | 11,10% | 0,2471 | 62,77% | 74,78% | 1.107,72 dtk |

Visualisasi perbandingan skalabilitas:
* [figur/06_komparasi_bigdata_vs_craigslist.png](./figur/06_komparasi_bigdata_vs_craigslist.png)

---

## 6. Verifikasi Integrasi Web (`AIRIRA-Web`)

Pengujian antarmuka Flask (`AIRIRA-Web/server.py`) melalui `app.test_client()` pasca pembaruan:
* `GET /api/health` -> `200 OK`
* `GET /` -> `200 OK`
* `GET /dashboard` -> `301 Moved Permanently` (mengarah ke `/#wawasan-pasar`)
* `POST /api/predict` (Contoh data latih: 2019 Toyota Camry 2.500 cc, 105.000 km) -> `200 OK` (titik tengah Big Data Rp 325.434.560, konsensus XGBoost Rp 322.458.400)
* `POST /api/predict` (Contoh data latih: 2018 Honda CR-V 1.500 cc, 80.000 km) -> `200 OK` (titik tengah Big Data Rp 351.539.680, konsensus XGBoost Rp 352.011.200)

---

## 7. Pengujian Penyetaraan Perlakuan 3 Model (15 Desember 2026)

Sumber: [hasil/hasil_setara.json](../hasil/hasil_setara.json), [audit_perbedaan.md](../audit_perbedaan.md), dan [Latih_Model_setara.ipynb](../Latih_Model_setara.ipynb).

Bagian ini menjawab keraguan apakah perbandingan tiga model sudah memakai perlakuan yang sama. Perbedaan perlakuan versi lama (input fitur, anggaran tuning, early stopping, ukuran validasi) tercatat di `audit_perbedaan.md` sebanyak 23 baris. Versi setara memakai satu matriks fitur bersama untuk ketiga algoritma, tuning 8 percobaan per model, `random_state=42`, early stopping 50, dan maksimum 1.500 pohon.

### 7.1 Protokol dan Data

| Dimensi | Nilai |
|---|---|
| Lantai harga / batas atas | $100 / persentil 99,9 data latih ($79.951) |
| Filter tahun & odometer | 1990-2026; 100.000-500.000 mil (dikonfirmasi ada di Bab 3) |
| Craigslist bersih | 101.215 baris (fit 72.908 / val 8.067 / test 20.141) |
| Matriks fitur | 73 kolom, identik untuk ketiga model |
| Validasi eksternal | CIS 831.912 baris, dievaluasi sekali dengan model terkunci |
| Durasi eksekusi penuh | 552 detik (24 percobaan tuning, 3 model mean, 3 model kuantil) |

### 7.2 Hasil Test Set Craigslist (20.141 baris)

| Model | MAE (USD) | RMSE (USD) | MedAE (USD) | $R^2$ | MdAPE | Within ±20% | Cakupan [q10, q90] |
|---|---:|---:|---:|---:|---:|---:|---:|
| CatBoost | 2.384,06 | 3.891,66 | 1.529,54 | 0,7507 | 19,09% | 51,86% | 75,44% |
| XGBoost | 2.381,82 | 3.900,10 | 1.512,68 | 0,7496 | 18,85% | 52,42% | 72,43% |
| LightGBM | 2.415,95 | 3.920,48 | 1.553,20 | 0,7470 | 19,41% | 51,17% | 75,57% |

Selisih RMSE test antar model hanya 28,82 USD atau 0,7% dari RMSE terbaik, sebanding dengan selisih rapat pada pipeline v3. Angka absolut lebih rendah dari pipeline v3 karena populasi datanya berbeda: 101.215 baris dengan batas atas $79.951 dan data latih 72.908 baris, bukan karena model memburuk.

### 7.3 Evaluasi Eksternal CIS (831.912 baris)

| Model | RMSE (USD) | $R^2$ | MdAPE | Within ±20% | MBE (USD) |
|---|---:|---:|---:|---:|---:|
| CatBoost | 14.063,09 | -0,5373 | 55,65% | 8,11% | -10.840,80 |
| XGBoost | 14.210,31 | -0,5697 | 56,48% | 8,50% | -10.890,36 |
| LightGBM | 14.181,82 | -0,5634 | 56,63% | 7,76% | -10.982,02 |

$R^2$ negatif berarti prediksi model lebih buruk daripada rata-rata harga CIS sebagai konstanta. MBE sekitar -$10.800 menunjukkan model sistematis memprediksi terlalu rendah untuk inventori dealer, yang harganya jauh di atas iklan perorangan Craigslist. Temuan ini adalah perbedaan distribusi antar platform (domain shift), bukan kegagalan pipeline.

---

## 8. Kesimpulan Evaluasi

1. Penyetaraan fitur melalui *OOF Target Encoding + OHE* untuk XGBoost/LightGBM dan `depth=10` plus fitur turunan untuk CatBoost membawa ketiga model pada performa ketat di Craigslist ($R^2 \approx 0,854\text{-}0,856$, MdAPE $\approx 14,6\%$), dengan CatBoost unggul pada MedAE (`$1.651,33`), P95 Error (`$9.282,98`), dan bias terkecil (`+$35,85`).
2. Pada skala Big Data (`1.051.451` baris), performa melonjak hingga **$R^2 = 0,9003$** (MAE `$2.480,62`, MdAPE `10,56%`, Within ±20% `76,42%`), mengonfirmasi kontribusi volume data terhadap generalisasi harga mobil bekas.
3. Pada uji silang eksploratif (`runs/uji_silang_indonesia.json`): dari 609 iklan Carsome (sekitar 2023), hanya 68 (11,17%) yang modelnya ada di data latih AS. Pada 68 iklan yang dapat diuji, XGBoost cenderung memperkirakan lebih tinggi dari harga iklan (median rasio 1,22 sampai 1,31).
4. Pengujian penyetaraan (bagian 7) mengonfirmasi ketiga model berhimpit rapat dengan selisih RMSE 28,82 USD ketika perlakuan disamakan, sekaligus menetapkan batas generalisasi: model Craigslist tidak berlaku langsung untuk dealer CIS ($R^2$ negatif, MBE -$10.840 sampai -$10.982).
