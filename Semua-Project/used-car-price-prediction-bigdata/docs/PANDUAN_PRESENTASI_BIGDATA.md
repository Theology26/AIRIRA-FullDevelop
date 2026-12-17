# Panduan Presentasi Proyek Big Data: CarPrice AI / AIRIRA (Protokol Final)

Dokumen ini menjadi panduan penjelasan teknis saat presentasi di depan dosen penguji mata kuliah Big Data Analytics for Business. Seluruh angka di bawah bersumber dari `hasil/hasil_final.json` (run `2026-12-16`, seed `42`, 8 trial Optuna per model).

---

## 1. Narasi Utama Big Data (Konsep 4V)

1. **Volume (6,12 Juta Baris / 6,81 GB Data Mentah -> 222.838 Craigslist + 850.080 CIS Bersih)**:
   * Menggabungkan **426.880** baris Craigslist (`1,45 GB`) dan **5.695.015** baris CIS Automotive Illinois (`5,36 GB`).
   * Diproses secara *out-of-core* menggunakan DuckDB dan format kolumnar Apache Parquet karena melampaui batas kapasitas spreadsheet konvensional.
2. **Variety (Data Multi-Platform Heterogen)**:
   * Menyelaraskan data iklan perorangan (C2C Craigslist) dan inventori dealer resmi (B2C CIS Automotive) pada 10 fitur bersama (*shared schema*) untuk uji transfer lintas domain, serta 13 fitur penuh (*full schema*) untuk pelatihan utama Craigslist.
3. **Veracity (Pembersihan Anomali & Anti-Leakage)**:
   * **Craigslist**: `426.880` -> `424.974` (kondisi) -> `388.998` (lantai `$100`) -> `388.573` (persentil 99,9 `$119.991,11`) -> `223.052` (dedup) -> **`222.838`** (kap `$95.000`).
   * **CIS Automotive**: `5.695.015` -> `3.738.202` (`isNew == False`) -> `3.580.570` (tanpa VIN campuran) -> `2.898.767` (filter harga) -> **`850.080`** (dedup).
   * **Anti-Leakage**: Split berbasis grup (`178.273` latih = `160.581` fit [`129.389` fit_model + `31.192` kalibrasi] + `17.692` validasi; `44.565` test; matriks `77` kolom). Imputasi median, OOF target encoding, frequency encoding, dan OHE hanya di-fit pada partisi latih.
4. **Value (Multi-Model Konsensus + Interval Terkalibrasi + Aplikasi Web AIRIRA)**:
   * Membandingkan 4 model (CatBoost, XGBoost, LightGBM, Random Forest) pada protokol yang setara, dilengkapi kalibrasi interval 80% dan aplikasi web Flask (`server.py`) yang melayani model final (`model/model_final/`).

---

## 2. Alur Skrip Pipeline

```text
Latih_Model_Setara.py              <- Skrip tunggal protokol final (full & shared ablation), mengekspor model/model_final/
config.py                          <- Jalur dataset, lantai harga, seed=42, konstanta protokol
g5_report.py / g3_diff.py          <- Gerbang verifikasi angka laporan (315/0 PASS) & paritas notebook (865/865 IDENTIK)

script/
├── config.py                      <- Pengaturan jalur model_final, model_craigslist, model_bigdata, dan kurs
├── tahap2_fitur.py                <- Transformasi fitur & preprocessor artifacts (77 kolom)
├── tahap5_prediksi.py             <- Engine inferensi CLI dan API server web AIRIRA (varian "final")
└── tahap7_uji_silang_indonesia.py <- Uji eksploratif lintas pasar pada 609 iklan Carsome (60 terpetakan / 9,85%)
```

---

## 3. Tabel Performa Utama untuk Slide Presentasi

### 3.1 Performa Test Set Craigslist (44.565 baris, 77 kolom)

| Model | Test MAE (USD) | Test RMSE (USD) | Test R2 | MdAPE (%) | Within 20% (%) | Cov 80% (%) |
|---|---:|---:|---:|---:|---:|---:|
| **XGBoost** | **$3.485,90** | $6.165,81 | 0,7737 | **16,62%** | **57,15%** | 72,16% -> **79,82%** (calib) |
| **CatBoost** | $3.513,63 | **$6.163,81** | **0,7739** | 17,03% | 56,25% | 75,75% |
| **LightGBM** | $3.551,85 | $6.209,15 | 0,7705 | 17,17% | 55,75% | 76,87% |
| **Random Forest** | $3.834,49 | $6.630,79 | 0,7383 | 18,59% | 52,95% | — (tanpa kuantil) |
| *Baseline Mean* (`$15.209,94`) | $9.751,54 | — | — | — | — | — |

### 3.2 Uji Transfer Lintas Domain: CIS Automotive (850.080 baris)

| Model | CIS R2 | CIS MAE (USD) | CIS MBE (USD) | Cov 80% (%) |
|---|---:|---:|---:|---:|
| **Random Forest** | **0,5410** | **$5.150,64** | **-$3.959,08** | — |
| **XGBoost** | 0,1050 | $7.938,53 | -$7.425,20 | 55,99% -> **62,16%** (calib) |
| **CatBoost** | 0,0456 | $8.510,29 | -$8.144,02 | 55,83% |
| **LightGBM** | -0,0045 | $8.648,87 | -$8.268,23 | 61,31% |
| *Baseline Mean* | — | $8.816,75 | — | — |

**Temuan Kunci**: Model GBDT yang unggul di domain asal (R2 ~0,77) mengalami penurunan tajam saat ditransfer ke inventori dealer CIS (R2 <= 0,105, MBE negatif besar -$7.425 s/d -$8.268), sedangkan Random Forest bertahan lebih baik (R2 0,5410) karena tidak mengekstrapolasi nilai ekstrem.

### 3.3 Uji Eksploratif Indonesia (Carsome: 609 baris -> 60 terpetakan / 9,85%)

* **Varian A (tanpa penyesuaian)**: Rasio median prediksi/aktual — XGBoost `1,24`, Konsensus `1,33`, CatBoost `1,35`, LightGBM `1,42`.
* **Varian B**: LightGBM `1,04`, XGBoost `1,05`, Konsensus `1,11`, CatBoost `1,17`.

---

## 4. Poin Tanya-Jawab Singkat untuk Sidang

1. **Mengapa `XGBoost` dipilih untuk interval kalibrasi di web?**
   * Pada protokol final, kalibrasi kuantil XGBoost (`delta_q10 = -472,48`, `delta_q90 = +606,58`, keputusan `"terapkan"`) mengangkat cakupan interval 80% di test set dari `72,16%` menjadi `79,82%` (sangat dekat dengan target nominal 80%).
2. **Mengapa performa CIS rendah padahal test set Craigslist tinggi?**
   * Perbedaan distribusi C2C (Craigslist) vs B2C dealer resmi (CIS) serta pergeseran struktur fitur menyebabkan bias sistematis negatif (MBE ~ -$7.425 s/d -$8.268). Temuan ini menjadi kontribusi utama analisis *domain shift* di laporan akhir.
3. **Apa arsitektur inferensi web saat ini?**
   * `server.py` memuat `muat_model("final")` dari `model/model_final/` melalui `script/tahap5_prediksi.py`: titik estimasi menggunakan **konsensus median** dari CatBoost, XGBoost, dan LightGBM pada matriks 77 kolom, sedangkan batas bawah/atas menggunakan **interval 80% XGBoost terkalibrasi**.
