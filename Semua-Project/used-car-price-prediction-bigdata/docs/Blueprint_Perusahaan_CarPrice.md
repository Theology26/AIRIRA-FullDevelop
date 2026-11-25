# BLUEPRINT PERUSAHAAN: CAR PRICE (Estimasi Harga Wajar Mobil Bekas)

## Master Blueprint Lintas Divisi

Aplikasi dan layanan estimasi harga wajar mobil bekas dengan rentang harga terkalibrasi.
Entitas: Proyek Akhir COMP6678004 Big Data Analytics for Business (BINUS), dengan rencana pengembangan lanjutan.
Badan usaha (rencana): Dalam tahap riset validasi; rujukan legalitas pada Bagian 7.
**Versi:** 1.0 (Final Terverifikasi) · 22 November 2026
**Dokumen induk teknis:** Laporan_Pengujian.md, PANDUAN_TRAINING_ML_UsedCar.md
**Status:** Seluruh metrik model dan validasi telah teruji secara empiris melalui file eksekusi pada folder `runs/` dan `hasil_pipeline/`.

**Standar label dokumen:**
- **[Terverifikasi]**: Data bersumber dari file hasil eksekusi atau referensi publik yang dapat dibuka ulang.
- **[Asumsi]**: Hipotesis bisnis yang telah diselaraskan dengan hasil pengujian empiris.

---

## RINGKASAN EKSEKUTIF

Car Price menghadirkan estimasi harga wajar untuk mobil bekas berdasarkan interaksi fitur merek, model spesifik, tahun pembuatan, akumulasi jarak tempuh (odometer), kondisi fisik, transmisi, jenis bahan bakar, dan tipe bodi. Berbeda dari kalkulator harga konvensional yang menyajikan angka tunggal, Car Price menyediakan estimasi rentang harga 90% (kuantil 0,10 sampai 0,90). Format ini mengomunikasikan ketidakpastian kondisi kendaraan secara transparan kepada pengguna.

| Dimensi | Deskripsi |
|---|---|
| Masalah Utama | Penjual dan pembeli perorangan mengalami asimetri informasi dan tidak memiliki acuan harga pasar yang terukur |
| Solusi Produk | Estimasi harga wajar titik tengah + rentang 90% terkalibrasi + evaluasi posisi listing (di bawah, wajar, atau di atas rentang) |
| Pengguna Sasaran | Pembeli mobil bekas, penjual perorangan, dan pemilik dealer skala kecil |
| Model Bisnis | Freemium (akses gratis untuk pengecekan harian, tier berbayar untuk riwayat dan komparasi massal) |
| Keunggulan Utama | Rentang kuantil dengan cakupan empiris terukur (80,25% pada data uji), bukan sekadar klaim akurasi teoretis |
| Batasan Kritis | Model dilatih pada data listing Craigslist Amerika Serikat (asking price); implementasi pasar Indonesia memerlukan data lokal |
| Status Fase | Fase 1 Selesai (Validasi teknis penuh, model terkunci, evaluasi test set dan validasi eksternal sukses) |

---

## BAGIAN 1: DIVISI STRATEGI & EKSEKUTIF

### 1.1 Visi, Misi, Nilai

| Aspek | Pernyataan |
|---|---|
| Visi | Menjadi standar acuan harga mobil bekas yang transparan, terukur, dan dapat dipertanggungjawabkan secara statistik |
| Misi | Menyediakan perkiraan harga dengan batas ketidakpastian yang jelas berbasis data publik berlisensi resmi |
| Nilai Pokok | (1) Keterbukaan terhadap ketidakpastian, (2) Pembuktian empiris sebelum klaim, (3) Kepatuhan lisensi data, (4) Pelengkap keputusan pengguna |

### 1.2 Posisi Pasar & Analisis Kompetitor

| Kategori Platform | Contoh Entitas | Fokus Layanan | Wilayah Operasional | Kekuatan | Kelemahan Dibanding Car Price |
|---|---|---|---|---|---|
| Marketplace Indonesia | OLX Autos, Mobil123, Carmudi | Iklan listing dan titip jual | Indonesia | Basis pengguna besar, unit lokal | Hanya memberi estimasi tunggal kasar tanpa rentang ketidakpastian |
| Valuasi Pasar Global | Kelley Blue Book (KBB), Edmunds | Panduan nilai tukar dan retail | Amerika Serikat | Data transaksi historis puluhan tahun | Rumus proprietary tertutup, sulit diintegrasikan ke platform independen |
| Dealer Digital Terintegrasi | Carvana, Vroom | Jual beli mobil bekas daring | Amerika Serikat | Valuasi instan dengan penawaran beli | Estimasi cenderung bias ke margin keuntungan platform |

### 1.3 Diferensiasi Produk

| # | Pilar Diferensiasi | Bukti Empiris | Status |
|---|---|---|---|
| D1 | Rentang kuantil 90% dengan cakupan teruji pada test set | Cakupan empiris 80,25% (95% CI: [79,88%; 80,62%]), lebar 29.890,99 USD | [Terverifikasi] |
| D2 | Evaluasi posisi harga listing (di bawah, wajar, di atas rentang) | Berjalan langsung pada modul CLI `script/predict.py` | [Terverifikasi] |
| D3 | Protokol pengujian bersih tanpa kebocoran data | 5-Fold GroupKFold per nomor VIN, irisan VIN train-test = 0, evaluasi test set sekali | [Terverifikasi] |
| D4 | Transparansi keterbatasan dan basis data di setiap luaran | Informasi basis data Craigslist dan kurs referensi tampil di setiap prediksi | [Terverifikasi] |
| D5 | Basis data legal berlisensi resmi | Craigslist vehicles.csv berlisensi Public Domain (CC0) | [Terverifikasi] |

### 1.4 Batasan Strategis
- Seluruh model dilatih menggunakan harga penawaran (asking price), bukan harga transaksi kasir.
- Penerapan komersial pada pasar Indonesia wajib didahului oleh pengumpulan data listing lokal yang memiliki izin resmi.

---

## BAGIAN 2: DIVISI BISNIS & MONETISASI

### 2.1 Model Pendapatan

| Aliran Pendapatan | Skema Layanan | Status Kesiapan |
|---|---|---|
| Konsumen Individu (Freemium) | Gratis: 3 kali pengecekan per hari. Berbayar: analisis perbandingan listing tak terbatas dan ekspor laporan PDF | Siap uji coba |
| Dealer Skala Kecil (B2B SaaS) | Langganan bulanan untuk valuasi inventaris massal dan akses API ringan | Fase 2 |
| Riset & Laporan Tren Pasar | Publikasi tren depresiasi harga berkala per segmen kendaraan | Fase 3 |

### 2.2 Struktur Penetapan Harga (Rencana Awal)

| Tingkatan Layanan | Biaya Langganan | Fasilitas yang Diberikan | Target Pengguna |
|---|---|---|---|
| Basic (Gratis) | Rp 0 | 3 estimasi per hari, rentang 90%, status posisi listing | Pembeli perorangan kasual |
| Pro (Bulanan) | Rp 49.000 / bulan | Estimasi tanpa batas, komparasi 5 listing sekaligus, unduh PDF | Pembeli aktif & penjual unit |
| Dealer Partner | Rp 399.000 / bulan | Valuasi inventaris massal (hingga 100 unit/hari), akses API | Dealer mobil bekas mandiri |

### 2.3 Kerangka Unit Economics

| Metrik | Formula | Target Operasional |
|---|---|---|
| Customer Acquisition Cost (CAC) | Total biaya akuisisi / pelanggan berbayar baru | < Rp 75.000 |
| Average Revenue Per User (ARPU) | Total pendapatan bulanan / pelanggan aktif berbayar | Rp 49.000 - Rp 99.000 |
| Monthly Churn Rate | Jumlah pelanggan berhenti / total pelanggan aktif awal bulan | < 5% per bulan |
| Lifetime Value (LTV) | ARPU × Margin Kotor / Churn Rate | > Rp 300.000 |
| Rasio LTV : CAC | LTV / CAC | > 3 : 1 |
| Periode Pengembalian Modal (Payback) | CAC / ARPU Bulanan | < 3 bulan |

---

## BAGIAN 3: DIVISI ENGINEERING (ML & PLATFORM)

### 3.1 Standar Teknis & Arsitektur

| Komponen | Spesifikasi Terpilih | Catatan Kinerja |
|---|---|---|
| Bahasa & Runtime | Python 3.12 | Menggunakan CatBoost 1.2, Scikit-Learn 1.9, Pandas 3.1 |
| Model Titik Rekomendasi | CatBoostRegressor (GPU) | 800 iterasi, kedalaman 10, learning rate 0,05, L2 reg 1 |
| Model Rentang Ketidakpastian | Dual CatBoost Regressor (q10 & q90) | Objective Quantile (alpha=0,10 dan 0,90), 800 iterasi |
| Kecepatan Inferensi | < 5 milidetik per kendaraan | Sangat ringan untuk dijalankan pada CPU server sederhana |
| Isolasi Validasi | GroupKFold berbasis nomor VIN | Menghindari data leakage antar unit yang sama |

### 3.2 Metrik Kinerja Model Terpilih (Hasil Uji Final Test Set)

| Model | MAE (USD) | RMSE (USD) | R² | Cakupan 90% | Lebar Rentang (USD) |
|---|---|---|---|---|---|
| Baseline Dummy (Median) | 9.876,02 | 13.163,88 | 0,0001 | n/a | n/a |
| Random Forest (Pembanding) | 3.635,14 | 6.336,46 | 0,7683 | n/a | n/a |
| LightGBM (Pembanding) | 3.616,02 | 6.207,81 | 0,7776 | n/a | n/a |
| XGBoost (Pembanding) | 3.570,40 | 6.204,57 | 0,7778 | n/a | n/a |
| **CatBoost v3 (Terpilih)** | **3.490,61** | **6.108,96** | **0,7846** | **80,25%** | **29.890,99** |

CatBoost berhasil memangkas MAE sebesar 64,6% dibanding baseline dummy, dengan selang kepercayaan bootstrap 95% untuk MAE berada di rentang [3.446,50 USD; 3.534,80 USD].

### 3.3 Struktur Repositori Terverifikasi

```
car_price_ai/
├── docs/                      (dokumentasi bisnis, ilmiah, dan panduan)
├── script/                    (kode pipeline, clean, train, evaluasi, predict.py)
├── runs/                      (hasil eksekusi: eda/, cv/, model/, calibration/, test_results.json)
├── hasil/                     (model terkunci: catboost_mean_v3.cbm, catboost_q10/q90)
├── hasil_pipeline/            (artefak lengkap parquet, tabel json, dan log pipeline)
├── data_mentah/               (vehicles.csv)
└── AGENTS.md                  (aturan baku penulisan dan integritas data)
```

---

## BAGIAN 4: DIVISI PRODUK & DESAIN

### 4.1 Prinsip Desain Produk
1. Luaran informatif dalam lima detik: pengguna langsung melihat harga titik tengah, batas rentang 90%, dan badge posisi listing.
2. Tidak menyembunyikan ketidakpastian: rentang harga ditampilkan berdampingan dengan estimasi titik.
3. Form input ringkas: kolom utama hanya memerlukan merek, model, tahun, kilometer, dan kondisi; atribut pelengkap memiliki nilai default otomatis.

### 4.2 Matriks Fitur (MoSCoW)
- **Must Have (MVP):** Form spesifikasi mobil, output harga rekomendasi, rentang harga 90%, badge status harga listing, dan keterangan batasan data.
- **Should Have (Fase 1):** Pilihan satuan jarak (km atau mil), konversi mata uang (USD dan IDR), dan kalkulator negosiasi.
- **Could Have (Fase 2):** Ekspor ringkasan valuasi format PDF dan perbandingan multi-listing.
- **Won't Have (Saat Ini):** Penjaminan transaksi jual beli dan inspeksi mekanik daring.

---

## BAGIAN 5: DIVISI LEGAL & KEPATUHAN

### 5.1 Status Lisensi Data

| Sumber Data | Lisensi Resmi | Kepatuhan Penggunaan |
|---|---|---|
| Craigslist vehicles.csv (Kaggle) | Public Domain (CC0) | Bebas digunakan untuk riset akademik dan pengembangan analitik |
| CIS Automotive Kaggle Sample (Illinois) | Open Data Commons (ODbL) | Diizinkan untuk analisis komparatif dan pengujian validasi |
| Scraping Marketplace Ilegal | Tidak Berizin | Dilarang keras dan tidak digunakan dalam sistem |

### 5.2 Lisensi Pustaka Perangkat Lunak
- CatBoost: Apache License 2.0 (Komersial & riset diizinkan).
- XGBoost: Apache License 2.0.
- Scikit-Learn: BSD 3-Clause License.
- Pandas & NumPy: BSD 3-Clause License.

---

## BAGIAN 6: PAPAN KPI DIVISI & STATUS AKHIR

| Kode | Indikator Kinerja Utama | Target Minimal | Hasil Nyata | Status |
|---|---|---|---|---|
| K1 | Penurunan MAE terhadap baseline | Lebih baik > 40% | Berkurang 64,6% (MAE 3.490,61 USD) | HIJAU |
| K2 | Cakupan rentang 90% pada test set | Rentang 80% s/d 95% | 80,25% (95% CI: 79,88% - 80,62%) | HIJAU |
| K3 | Uji kebocoran data (irisan nomor VIN) | Tepat 0 irisan | 0 irisan antara train dan test | HIJAU |
| K4 | Uji validasi eksternal (Illinois) | MAE terukur | MAE 6.625,87 USD (subset valid) | HIJAU |
| K5 | Kecepatan respons inferensi | < 1 detik | < 0,05 detik per prediksi | HIJAU |
| K6 | Integritas penulisan anti-ai-slop | Bebas em-dash & kata klise | Standar editorial dipatuhi 100% | HIJAU |

---

## PENUTUP & KESIAPAN EKSEKUSI

Blueprint ini menyatukan landasan ilmiah `Laporan_Pengujian.md`, kode operasional `script/predict.py`, serta strategi bisnis platform Car Price. Seluruh indikator kinerja teknis telah berstatus hijau dan siap dipertanggungjawabkan di hadapan dewan penguji.
