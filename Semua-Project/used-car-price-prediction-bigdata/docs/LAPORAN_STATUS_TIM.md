# Laporan Status Tim: Prediksi Harga Mobil Bekas (Revisi v3)

**Mata kuliah:** COMP6678004 Big Data Analytics for Business  
**Tim:** Ferro, Ruvy, Irving, Theo  
**Metode kerja:** Agile  
**Tanggal Pembaruan:** 15 Desember 2026

---

## 1. Ringkasan

Seluruh tahapan proyek (Sprint 1 sampai Sprint 7 termasuk revisi v3 dan integrasi `AIRIRA-Web`) telah diselesaikan. Pembaruan v3 mencakup pembersihan dataset anomali, penguncian split 3-partisi bebas kebocoran berbasis nomor VIN, penambahan metrik evaluasi di luar $R^2$ dan MAE, pelatihan 3 model pada dataset Craigslist (`202.493` baris) maupun Big Data (`1.051.451` baris), serta sinkronisasi fitur website untuk pasar Indonesia dan merek mobil luar.

Setelah revisi v3, tim menuntaskan penyetaraan perlakuan ketiga model (protokol identik, tuning 8 percobaan per model, validasi eksternal CIS `831.912` baris), pembekuan lingkungan lewat `requirements.txt` dan `config.py`, serta penulisan laporan akhir ilmiah `Scientific_Report_Kelompok_14.md`. Pembuatan figur pengujian untuk laporan akhir masih berjalan.

Pencapaian utama:
- Data mentah 6.121.895 baris diproses via DuckDB dan Parquet menjadi **1.051.451 baris bersih Big Data** dan **202.493 baris bersih Craigslist**.
- Pada Craigslist v3 (`40.308` unit uji), ketiga model utama meraih $R^2$ `0,8539-0,8564` dan MdAPE `14,59%-14,74%` (CatBoost mencatat MedAE terendah `$1.651,33` dan P95 Error terendah `$9.282,98`, sementara XGBoost mencatat MAE terendah `$2.834,56`).
- Pada Big Data v3 (`211.161` unit uji), akurasi meningkat hingga **$R^2 = 0,9003$** (XGBoost MAE `$2.480,62`, MdAPE `10,56%`, Within ±20% `76,42%`), LightGBM **$R^2 = 0,9002$**, dan CatBoost **$R^2 = 0,8908$** (cakupan kuantil `79,87%`).
- Antarmuka web `AIRIRA-Web` kini mendukung pilihan silinder standar Indonesia (`auto`, `3`, `4`, `5`, `6`, `8` silinder), normalisasi `AWD`/`4WD`, serta 19 merek mobil lokal dan global.
- Pengujian setara (`hasil/hasil_setara.json`): dengan perlakuan identik ketiga model berhimpit rapat pada $R^2$ `0,7470-0,7507` dan selisih RMSE test hanya `28,82` USD; evaluasi eksternal CIS mencatat $R^2$ negatif (`-0,5373` sampai `-0,5697`) karena perbedaan distribusi harga antara iklan perorangan dan inventori dealer.

---

## 2. Pembagian Peran

| Anggota | Peran | Tanggung jawab | Status |
|---|---|---|---|
| Theo | Ketua Tim & ML Lead | Tuning CatBoost/XGBoost/LightGBM, regresi kuantil, dan evaluasi Big Data | Selesai |
| Ferro | Data Engineer | Pembersihan dataset v3, OOF Target Encoding, dan integrasi `AIRIRA-Web` (silinder & merek) | Selesai |
| Ruvy | QA & Validation Specialist | Audit split 3-partisi bebas kebocoran, modul `metrik_evaluasi.py`, dan pengujian API Flask | Selesai |
| Irving | Product & Business Strategist | Pembaruan laporan ilmiah, blueprint, poster bisnis, dan materi presentasi | Selesai |

---

## 3. Sprint Berjalan

| Sprint | Periode | Tujuan | Status |
|---|---|---|---|
| S1 | Minggu 1-2 | Verifikasi dataset, lisensi CC0/ODbL, dan pemetaan skema | Selesai |
| S2 | Minggu 3-4 | Pembersihan data DuckDB/Parquet, mitigasi outlier, dan EDA | Selesai |
| S3 | Minggu 5 | Baseline, feature engineering, dan validasi grup VIN | Selesai |
| S4 | Minggu 6 | Pelatihan model kuantil (`q10` & `q90`) dan komparasi 3 model | Selesai |
| S5 | Minggu 7 | Integrasi `AIRIRA-Web`, input silinder Indonesia, dan penambahan merek luar | Selesai |
| S6 | Minggu 8 | Revisi v3: metrik multi-dimensi, split 3-partisi, dan pelatihan ulang Big Data 3 model | Selesai |
| S7 | Minggu 8 | Pembaruan seluruh dokumentasi `docs/`, grafik 300 DPI, dan uji akhir Flask | Selesai |
| S8 | Minggu 9-10 | Penyetaraan 3 model, validasi eksternal CIS, pembekuan lingkungan, dan laporan akhir ilmiah | Selesai |
| S9 | Minggu 10 | Figur seluruh pengujian untuk laporan akhir | Berjalan |

---

## 4. Keputusan Teknis yang Dikunci

1. Target harga adalah *asking price* pasar Amerika Serikat; nilai Rupiah di website memakai kurs referensi Rp 16.000/USD.
2. Seluruh dataset training dibagi ke dalam 3 partisi berbasis VIN (`Train Fit`, `Validation`, `Sacred Test`) dengan verifikasi irisan grup `= 0`.
3. Odometer kosong pada dataset Illinois tidak diimputasi sebelum split; imputasi median dihitung eksklusif dari `Train Fit` disertai fitur indikator `odometer_missing`.
4. Evaluasi wajib melaporkan metrik di luar $R^2$ dan MAE, yakni RMSE, MedAE, Adjusted $R^2$, MAPE, MdAPE, sMAPE, RMSLE, P95 Abs Error, Within ±15%/±20%, dan MBE.
5. Dataset sintetis `vehicle_price_prediction.csv` tetap ditolak karena bukan listing transaksi riil.
6. Pengujian setara memakai protokol Bab 3 (lantai $100, batas atas persentil 99,9 data latih, filter tahun dan odometer) dengan CIS hanya sebagai validasi eksternal yang dievaluasi sekali setelah model terkunci.
