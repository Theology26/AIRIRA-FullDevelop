# BLUEPRINT PERUSAHAAN: CAR PRICE / AIRIRA (Estimasi Harga Wajar Mobil Bekas)

## Master Blueprint Lintas Divisi

Aplikasi dan layanan estimasi harga wajar mobil bekas dengan komparasi tiga model AI serta rentang harga terukur.
Entitas: Proyek Akhir COMP6678004 Big Data Analytics for Business (BINUS), terintegrasi dengan antarmuka web `AIRIRA-Web`.
**Versi:** 3.1 (Penyetaraan Perlakuan 3 Model & Validasi Eksternal CIS) · 15 Desember 2026
**Dokumen induk teknis:** `Laporan_Pengujian.md`, `LAPORAN_TRAINING.md`, `PANDUAN_TRAINING_ML_UsedCar.md`, `Latih_Model_setara.ipynb`
**Status:** Seluruh angka model dan validasi telah teruji empiris melalui berkas eksekusi di `runs/`, `model/`, dan `hasil/hasil_setara.json`.

**Standar label dokumen:**
- **[Terverifikasi]**: Data bersumber langsung dari berkas hasil eksekusi atau referensi publik resmi.
- **[Asumsi]**: Hipotesis bisnis yang diselaraskan dengan hasil pengujian empiris.

---

## RINGKASAN EKSEKUTIF

AIRIRA / Car Price menghadirkan estimasi harga mobil bekas berdasarkan interaksi pabrikan, model kendaraan, tahun produksi, jarak tempuh (odometer), jumlah silinder, transmisi, bahan bakar, penggerak roda, tipe bodi, warna, dan kondisi fisik. Selain menyajikan estimasi konsensus tiga model (`CatBoost`, `XGBoost`, `LightGBM`), pipelinenya juga menyediakan interval ketidakpastian nominal 80% (`q10` sampai `q90`, mencakup sekitar 8 dari 10 mobil sejenis) serta evaluasi posisi harga listing terhadap pasar.

| Dimensi | Deskripsi |
|---|---|
| Masalah Utama | Penjual dan pembeli perorangan mengalami asimetri informasi dan kesulitan menilai kewajaran harga mobil bekas |
| Solusi Produk | Prediksi konsensus 3 model ML + interval kuantil nominal 80% (`q10`–`q90`) + proyeksi untung/rugi terhadap harga beli di aplikasi web AIRIRA |
| Pengguna Sasaran | Pembeli mobil bekas, penjual perorangan, dan pemilik dealer skala kecil |
| Model Bisnis | Freemium (pengecekan harian gratis, tier berbayar untuk analitik inventaris dan laporan PDF) |
| Keunggulan Teknis | Dilatih hingga skala Big Data 1.051.451 baris ($R^2 = 0,9003$, MdAPE 10,56%, akurasi Within ±20% sebesar 76,42%) |
| Batasan Kritis | Model dilatih pada data listing Amerika Serikat (Craigslist & Illinois); implementasi komersial di Indonesia memerlukan data transaksi lokal |
| Status Fase | Fase 1 + Revisi v3 Selesai (Split 3-partisi anti-leakage, 13 metrik regresi, UI web silinder & merek global) |

---

## BAGIAN 1: DIVISI STRATEGI & EKSEKUTIF

### 1.1 Visi, Misi, Nilai

| Aspek | Pernyataan |
|---|---|
| Visi | Menjadi acuan estimasi harga mobil bekas yang transparan, terukur, dan dapat dipertanggungjawabkan secara statistik |
| Misi | Menyediakan perkiraan harga beserta sebaran ketidakpastian berbasis data publik berlisensi resmi |
| Nilai Pokok | (1) Keterbukaan terhadap ketidakpastian, (2) Pembuktian empiris lintas metrik, (3) Kepatuhan lisensi data, (4) Pendukung keputusan pengguna |

### 1.2 Posisi Pasar & Analisis Kompetitor

| Kategori Platform | Contoh Entitas | Fokus Layanan | Wilayah | Kelebihan AIRIRA Dibanding Kompetitor |
|---|---|---|---|---|
| Marketplace Indonesia | OLX Autos, Mobil123, Carmudi | Iklan listing dan titip jual | Indonesia | Menyediakan komparasi 3 model AI, rentang batas bawah-atas, dan kalkulasi potensi untung/rugi |
| Valuasi Pasar Global | Kelley Blue Book (KBB), Edmunds | Panduan nilai tukar dan retail | Amerika Serikat | Pipeline terbuka dan dapat diaudit langsung di kode sumber |
| Dealer Digital Terintegrasi | Carvana, Vroom | Jual beli daring | Amerika Serikat | Tidak terikat margin pembelian dealer internal |

### 1.3 Diferensiasi Produk

| # | Pilar Diferensiasi | Bukti Empiris | Status |
|---|---|---|---|
| D1 | Komparasi langsung 3 arsitektur boosting pada web | CatBoost, XGBoost, dan LightGBM aktif di `AIRIRA-Web/server.py` | [Terverifikasi] |
| D2 | Skala Big Data >1 juta baris dari 6,12 juta baris mentah | 1.051.451 baris bersih (`R² = 0,9003`, `MAE = $2.480,62`, `MdAPE = 10,56%`) | [Terverifikasi] |
| D3 | Protokol split 3-partisi berbasis nomor VIN bebas kebocoran | `Train Fit` / `Validation` / `Sacred Test`, irisan grup = 0 | [Terverifikasi] |
| D4 | Evaluasi 13 metrik regresi dan 4 metrik kuantil | Melampaui $R^2$ dan MAE lewat MedAE, MdAPE, sMAPE, RMSLE, Within ±20% | [Terverifikasi] |
| D5 | Antarmuka web adaptif pasar Indonesia dan merek global | Pilihan silinder standar Indonesia, drivetrain AWD/4WD, serta 19 merek mobil | [Terverifikasi] |
| D6 | Penyetaraan perlakuan 3 model dan validasi eksternal CIS | Tuning 8 percobaan identik per model (seed 42), selisih RMSE test 28,82 USD; CIS 831.912 baris hanya untuk evaluasi akhir | [Terverifikasi] |

---

## BAGIAN 2: DIVISI BISNIS & MONETISASI

### 2.1 Model Pendapatan & Harga

| Tingkatan Layanan | Biaya Langganan | Fasilitas yang Diberikan | Target Pengguna |
|---|---|---|---|
| Basic (Gratis) | Rp 0 | 3 estimasi per hari, perbandingan 3 model, status untung/rugi | Pembeli perorangan |
| Pro (Bulanan) | Rp 49.000 / bulan | Estimasi tanpa batas, komparasi multi-listing, ekspor ringkasan | Pembeli aktif & penjual unit |
| Dealer Partner | Rp 399.000 / bulan | Valuasi inventaris massal (hingga 100 unit/hari), akses API | Dealer mobil bekas mandiri |

### 2.2 Kerangka Unit Economics [Asumsi]

| Metrik | Formula | Target Operasional |
|---|---|---|
| Customer Acquisition Cost (CAC) | Total biaya akuisisi / pelanggan berbayar baru | < Rp 75.000 |
| Average Revenue Per User (ARPU) | Total pendapatan bulanan / pelanggan aktif berbayar | Rp 49.000 - Rp 99.000 |
| Monthly Churn Rate | Jumlah pelanggan berhenti / total pelanggan aktif awal bulan | < 5% per bulan |
| Lifetime Value (LTV) | ARPU x Margin Kotor / Churn Rate | > Rp 300.000 |
| Rasio LTV : CAC | LTV / CAC | > 3 : 1 |

---

## BAGIAN 3: DIVISI ENGINEERING (ML & PLATFORM)

### 3.1 Arsitektur Model & Aplikasi Web
- **Runtime:** Python 3.12, CatBoost 1.2.10, XGBoost (CUDA), LightGBM, Scikit-Learn, DuckDB, Flask.
- **Preprocessing Tabular Bebas Kebocoran:** 5-fold *GroupKFold Out-of-Fold Smoothed Target Encoding*, *Frequency Encoding*, dan *One-Hot Encoding* yang disimpan ke `preprocessor_artifacts.json`.
- **Web App (`AIRIRA-Web`):** Halaman responsif (`index.html`, `main.js`, `style.css`) terhubung ke API Flask (`server.py` -> `/api/predict`) yang memanggil `tahap5_prediksi.py`.

### 3.2 Metrik Kinerja Model pada Sacred Test Set

**A. Craigslist v3 (202.493 baris, 40.308 unit uji):**

| Model | MAE (USD) | RMSE (USD) | MedAE (USD) | $R^2$ | MdAPE | RMSLE | Within ±20% | P95 Error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline Dummy (Median) | 9.287,39 | 13.460,42 | 6.600,00 | -0,0813 | 55,25% | 0,8513 | 16,16% | 28.600,00 |
| Random Forest | 3.655,54 | 6.524,03 | 1.986,00 | 0,7460 | 17,38% | 0,4508 | 55,51% | 12.221,23 |
| **XGBoost (CUDA)** | **2.834,56** | **4.905,43** | 1.657,08 | **0,8564** | **14,59%** | **0,3774** | **62,96%** | 9.364,61 |
| **CatBoost (`depth=10`)** | 2.841,87 | 4.947,05 | **1.651,33** | 0,8539 | 14,63% | 0,3805 | 62,71% | **9.282,98** |
| **LightGBM** | 2.854,46 | 4.936,41 | 1.672,58 | 0,8546 | 14,74% | 0,3803 | 62,51% | 9.420,62 |

**B. Big Data v3 (1.051.451 baris, 211.161 unit uji):**

| Model | MAE (USD) | RMSE (USD) | MedAE (USD) | $R^2$ | MdAPE | RMSLE | Within ±20% | Cakupan 80% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost (CUDA)** | **2.480,62** | **3.806,91** | **1.664,62** | **0,9003** | **10,56%** | **0,2373** | **76,42%** | N/A |
| **LightGBM** | 2.492,20 | 3.808,88 | 1.681,38 | 0,9002 | 10,65% | 0,2419 | 76,19% | N/A |
| **CatBoost** | 2.600,30 | 3.983,87 | 1.748,19 | 0,8908 | 11,10% | 0,2471 | 74,78% | **79,87%** |

---

## BAGIAN 4: DIVISI LEGAL & KEPATUHAN

| Sumber Data | Lisensi Resmi | Kepatuhan Penggunaan |
|---|---|---|
| Craigslist `vehicles.csv` (Kaggle) | Public Domain (CC0) | Bebas digunakan untuk riset akademik dan pengembangan analitik |
| CIS Automotive Kaggle Sample (Illinois) | Open Data Commons (ODbL) | Diizinkan untuk pelatihan skala Big Data dan validasi lintas platform |
| Pustaka ML (CatBoost, XGBoost, LightGBM, Scikit-Learn, Flask) | Apache 2.0 / MIT / BSD | Diizinkan untuk riset dan deployment |

---

## BAGIAN 5: PAPAN KPI DIVISI & STATUS AKHIR

| Kode | Indikator Kinerja Utama | Target Minimal | Hasil Nyata (v3) | Status |
|---|---|---|---|---|
| K1 | Penurunan MAE terhadap baseline | > 40% | 69,48% (Craigslist XGB) / 70,68% (Big Data CB) | HIJAU |
| K2 | Cakupan interval nominal 80% (`q10`–`q90`) Big Data | Mendekati 80% (8 dari 10 mobil) | 79,87% (lebar rata-rata $8.665,78) | HIJAU |
| K3 | Uji kebocoran data (irisan grup VIN) | Tepat 0 irisan | 0 irisan antara Fit, Val, dan Test | HIJAU |
| K4 | Perluasan metrik evaluasi di luar $R^2$ & MAE | > 5 metrik tambahan | 13 metrik regresi + 4 metrik kuantil aktif | HIJAU |
| K5 | Verifikasi API Flask `AIRIRA-Web` | HTTP 200 OK | `/api/health`, `/`, dan `/api/predict` lulus uji | HIJAU |
| K6 | Kesetaraan perlakuan antar model | Anggaran tuning identik | 8 percobaan per model, seed 42, early stopping 50, selisih RMSE test 28,82 USD | HIJAU |
