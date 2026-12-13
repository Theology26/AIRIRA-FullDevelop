# Panduan Presentasi Proyek Big Data: CarPrice AI / AIRIRA (Revisi v3)

Dokumen ini menjadi panduan penjelasan teknis saat presentasi di depan dosen penguji mata kuliah Big Data Analytics for Business.

---

## 1. Narasi Utama Big Data (Konsep 4V)

1. **Volume (6,12 Juta Baris / 6,81 GB Data Mentah -> 1,05 Juta Baris Bersih)**:
   * Menggabungkan 5.695.015 baris CIS Automotive Illinois (5,36 GB) dan 426.880 baris Craigslist (1,45 GB).
   * Diproses secara *out-of-core* menggunakan DuckDB dan format kolumnar Apache Parquet Snappy karena melampaui batas kapasitas spreadsheet konvensional.
2. **Variety (Data Multi-Platform Heterogen)**:
   * Menyelaraskan data iklan perorangan (C2C Craigslist, 13 fitur) dan inventori dealer resmi (B2C Illinois, 10 fitur bersama) lewat *schema mapping* di `tahap1_gabung_bigdata.py`.
3. **Veracity (Pembersihan Anomali & Anti-Leakage)**:
   * Menyaring iklan harga anomali (`< $1.000` atau `> $95.000`), tahun salah ketik (`< 1990`), odometer tak wajar (`< 100` atau `> 500.000` mil), dan menduplikasi berbasis VIN hingga tersisa **1.051.451 unit mobil bekas bersih**.
   * Menjaga odometer kosong Illinois sebagai `NaN` plus flag `odometer_missing`, sehingga imputasi median hanya dihitung pada partisi `Train Fit` pasca-split.
4. **Value (Multi-Model Konsensus + Rentang Ketidakpastian + Aplikasi Web AIRIRA)**:
   * Membandingkan 3 arsitektur boosting pada Craigslist dan Big Data, dilengkapi aplikasi web Flask dengan input silinder standar Indonesia serta daftar merek lokal dan global.

---

## 2. Alur Skrip Pipeline (`script/`)

```text
script/
├── config.py                         <- Pengaturan jalur dataset v3, model, runs, dan kurs
├── metrik_evaluasi.py                <- 13 metrik regresi + 4 metrik kuantil (di luar R2 & MAE)
├── tahap1_pembersihan_craigslist.py  <- Filter & dedup Craigslist -> craigslist_clean_v3.parquet (202.493 baris)
├── tahap1_pembersihan_illinois.py    <- DuckDB SQL pada 5,7M data dealer Illinois -> cis_clean_v2.parquet
├── tahap1_gabung_bigdata.py          <- Harmonisasi & penggabungan -> bigdata_clean_v3.parquet (1.051.451 baris)
├── tahap2_fitur.py                   <- Split 3-partisi VIN (Fit/Val/Test) & OOF Target Encoding + OHE
├── tahap3_training_3model.py         <- Latih CatBoost, XGBoost (CUDA), LightGBM di Craigslist v3
├── tahap3_training_bigdata.py        <- Latih & bandingkan 3 model pada 1.051.451 baris Big Data v3
├── tahap4_evaluasi.py                <- Komparasi metrik lengkap Craigslist vs Big Data
├── benchmark_semua_model.py          <- Benchmark 5 model + 7 grafik 300 DPI (figur/ & docs/figur/)
├── tahap5_prediksi.py                <- Engine inferensi CLI dan API server web AIRIRA
├── tahap6_agregat.py                 <- Pra-agregasi DuckDB & kurva statis untuk #wawasan-pasar
└── tahap7_uji_silang_indonesia.py    <- Uji eksploratif lintas pasar pada 609 iklan Carsome
```

---

## 3. Tabel Performa Utama untuk Slide Presentasi

### 3.1 Komparasi Skala: Craigslist (202k) vs Big Data (1,05 Juta Baris)
| Dimensi Evaluasi | Craigslist v3 (CatBoost) | Big Data v3 (CatBoost) | Big Data v3 (XGBoost CUDA) |
|---|---:|---:|---:|
| Volume Data Bersih | 202.493 baris | 1.051.451 baris | 1.051.451 baris |
| Ukuran Sacred Test | 40.308 baris | 211.161 baris | 211.161 baris |
| Test MAE (USD) | $2.841,87 | $2.600,30 | **$2.480,62** |
| Test RMSE (USD) | $4.947,05 | $3.983,87 | **$3.806,91** |
| Test MedAE (USD) | **$1.651,33** | $1.748,19 | $1.664,62 |
| $R^2$ / Adjusted $R^2$ | 0,8539 / 0,8539 | 0,8908 / 0,8908 | **0,9003 / 0,9002** |
| MdAPE (%) | 14,63% | 11,10% | **10,56%** |
| RMSLE | 0,3805 | 0,2471 | **0,2373** |
| Akurasi Within ±20% | 62,71% | 74,78% | **76,42%** |
| Cakupan Interval 80% (`[q10, q90]`) | 77,85% | **79,87%** | N/A |

---

## 4. Cara Menjawab Pertanyaan Penguji

**Q1: Mengapa metrik evaluasi diperluas di luar $R^2$ dan MAE?**  
> *"Pada harga mobil yang rentangnya lebar ($1.000 hingga $95.000), MAE sangat dipengaruhi mobil mahal sementara R² tidak menunjukkan seberapa sering meleset dalam persentase. Karena itu kami menambahkan MedAE, MdAPE, sMAPE, RMSLE, P95 Error, Mean Bias Error, dan persentase prediksi dalam toleransi ±15% dan ±20%."*

**Q2: Bagaimana menjamin data training tidak bocor ke validasi atau test?**  
> *"Kami membagi data lewat GroupShuffleSplit berbasis nomor VIN menjadi tiga partisi: Train Fit, Validation (untuk early stopping dan tuning), dan Sacred Test. Irisan grup antar seluruh partisi diuji dengan assert bernilai tepat 0, dan median imputasi serta 5-fold GroupKFold Target Encoding hanya dihitung dari Train Fit."*

**Q3: Apa kontribusi Big Data (>1 juta baris) dibanding dataset 202 ribu baris?**  
> *"Ekspansi ke 1.051.451 baris menaikkan R² dari ~0,856 menjadi 0,9003, menurunkan MdAPE dari 14,6% menjadi 10,56%, serta menaikkan akurasi dalam toleransi ±20% dari 62,96% menjadi 76,42%."*

**Q4: Mengapa data latih berasal dari AS jika antarmukanya berbahasa Indonesia?**  
> *"Dataset transaksi Indonesia berskala besar tidak tersedia, dan dosen menyetujui lokalisasi data AS lewat konversi kurs Rp 16.000/USD. Pada uji eksploratif di runs/uji_silang_indonesia.json, dari 609 iklan Carsome (sekitar 2023), hanya 68 (11,17%) yang modelnya ada di data latih AS. Pada 68 iklan yang dapat diuji, XGBoost cenderung memperkirakan lebih tinggi dari harga iklan (median rasio 1,22 sampai 1,31)."*

---

## 5. Perintah Demonstrasi Langsung

```powershell
# 1. Komparasi Craigslist vs Big Data dengan seluruh metrik
python script/tahap4_evaluasi.py

# 2. Uji prediksi CLI (varian Craigslist & Big Data)
python script/tahap5_prediksi.py --contoh
python script/tahap5_prediksi.py --model bigdata --contoh

# 3. Menjalankan Web AIRIRA (dari folder AIRIRA-Web)
python server.py
```
