# Prediksi Harga Tawar Mobil Bekas Berbasis Gradient Boosting dengan Evaluasi Multi-Metrik dan Skala Big Data

**Mata kuliah:** COMP6678004 Big Data Analytics for Business, BINUS, 2026/2027
**Tim Peneliti:** Ferro, Ruvy, Irving, Theo
**Tanggal Pembaruan:** 15 Desember 2026
**Status Dokumen:** Laporan Akhir Ilmiah Terverifikasi (Sumber Angka: `runs/`, `model/`, dan `hasil/hasil_setara.json`)

---

## Abstrak

Penetapan harga mobil bekas kerap diwarnai asimetri informasi antara penjual dan pembeli. Penelitian ini membangun pipeline pembelajaran mesin skala Big Data untuk memprediksi harga tawar (asking price) mobil bekas sekaligus mengestimasi interval harga nominal 80% (`q10` sampai `q90`, mencakup sekitar 8 dari 10 mobil sejenis). Data mentah berjumlah 6.121.895 baris dari Craigslist Amerika Serikat (426.880 baris) dan CIS Automotive Dealer Illinois (5.695.015 baris) diproses menggunakan DuckDB dan Apache Parquet, menghasilkan dua tingkat dataset bersih v3: Craigslist Spesialis (202.493 baris, 13 fitur) dan Big Data Gabungan (1.051.451 baris, 10 fitur bersama plus indikator nilai kosong). Seluruh pemisahan data dikunci ke dalam tiga partisi terisolasi berbasis nomor VIN (`Train Fit`, `Validation`, dan `Sacred Test`) dengan irisan grup tepat sama dengan nol. Pengujian membandingkan tiga arsitektur utama (CatBoost, XGBoost CUDA, dan LightGBM) terhadap Random Forest serta Baseline Median menggunakan metrik lengkap di luar $R^2$ dan MAE, mencakup RMSE, MedAE, Adjusted $R^2$, MAPE, MdAPE, sMAPE, RMSLE, akurasi toleransi `±15%` dan `±20%`, P95 Error, dan Mean Bias Error (MBE). Pada data uji Craigslist (40.308 unit), ketiga model utama mencapai performa berdekatan: XGBoost meraih MAE 2.834,56 USD ($R^2 = 0,8564$, MdAPE 14,59%), LightGBM meraih MAE 2.854,46 USD ($R^2 = 0,8546$), sedangkan CatBoost (`depth=10`) mencatat MedAE terendah sebesar 1.651,33 USD, P95 Error terendah 9.282,98 USD, bias terkecil (+35,85 USD), MAE 2.841,87 USD, $R^2 = 0,8539$, serta cakupan rentang kuantil 77,85%. Pada skala Big Data (211.161 unit uji dari 1.051.451 baris), ekspansi volume mendorong akurasi melampaui batas Craigslist: XGBoost mencapai $R^2 = 0,9003$ (MAE 2.480,62 USD, MdAPE 10,56%, Within ±20% sebesar 76,42%), LightGBM mencapai $R^2 = 0,9002$ (MAE 2.492,20 USD), dan CatBoost mencapai $R^2 = 0,8908$ (MAE 2.600,30 USD, cakupan kuantil 79,87%). Sistem juga terintegrasi ke aplikasi web Flask (`AIRIRA-Web`) dengan dukungan pilihan silinder standar Indonesia dan daftar merek global.

---

## 1. Pendahuluan

### 1.1 Latar Belakang
Nilai pasar mobil bekas dipengaruhi interaksi banyak faktor: pabrikan, model spesifik, tahun perakitan, jarak tempuh (odometer), transmisi, bahan bakar, konfigurasi silinder, penggerak roda, tipe bodi, serta riwayat dokumen. Platform jual beli umumnya hanya menampilkan satu angka estimasi tanpa menunjukkan sebaran error maupun rentang ketidakpastian kondisi kendaraan. Di sisi pemodelan, evaluasi yang hanya bergantung pada $R^2$ dan MAE sering menutupi ketimpangan error persentase pada mobil berharga terjangkau maupun kesalahan ekor (tail error) pada kendaraan berharga tinggi.

### 1.2 Rumusan Masalah
1. Bagaimana performa ketiga arsitektur gradient boosting (CatBoost, XGBoost, LightGBM) ketika diuji secara adil menggunakan split 3-partisi berbasis VIN dan rekayasa fitur bebas kebocoran?
2. Bagaimana gambaran akurasi model jika dievaluasi memakai metrik persentase (MAPE, MdAPE, sMAPE), metrik logaritmik (RMSLE), metrik tahan outlier (MedAE), dan akurasi bisnis (`Within ±15%` dan `±20%`)?
3. Seberapa besar peningkatan daya prediksi ketika pelatihan diskalakan dari 202.493 baris Craigslist menjadi 1.051.451 baris dataset Big Data gabungan?

### 1.3 Relevansi dengan Pembangunan Berkelanjutan (SDG)
Penilaian harga yang transparan mendukung SDG Nomor 12 (Konsumsi dan Produksi yang Bertanggung Jawab) dengan memperpanjang masa pakai kendaraan bekas layak jalan dan membantu pembeli serta penjual bertransaksi berdasarkan data empiris.

### 1.4 Batasan Ruang Lingkup
- Target pemodelan adalah harga tawar (asking price) dari iklan listing, bukan harga transaksi akhir setelah negosiasi.
- Data berasal dari listing Amerika Serikat (Craigslist dan CIS Automotive Illinois). Konversi Rupiah pada antarmuka web (Rp 16.000/USD) berfungsi sebagai alat bantu simulasi dan memerlukan pelatihan ulang pada dataset Indonesia sebelum digunakan sebagai acuan transaksi domestik.

---

## 2. Tinjauan Pustaka

| No | Penulis & Tahun | Metode | Fokus Kajian | Relevansi Terhadap Proyek |
|---|---|---|---|---|
| 1 | Prokhorenkova dkk. (2018) | CatBoost Regressor | Ordered target statistics | Penanganan fitur kategorikal berkardinalitas tinggi tanpa target leakage |
| 2 | Chen & Guestrin (2016) | XGBoost | Histogram gradient boosting | Pembanding utama dengan akselerasi CUDA pada fitur hasil target encoding |
| 3 | Ke dkk. (2017) | LightGBM | Leaf-wise histogram boosting | Pembanding berkecepatan tinggi dengan kompleksitas daun terukur |
| 4 | Breiman (2001) | Random Forest | Bagging ensemble | Pembanding non-boosting pada matriks fitur yang sama |
| 5 | Koenker & Bassett (1978) | Quantile Regression | Pinball loss | Landasan pembentukan batas bawah (`q10`) dan batas atas (`q90`) |
| 6 | Romano, Patterson, & Candès (2019) | Conformalized Quantile Regression | Cakupan interval empiris | Protokol validasi cakupan interval ketidakpastian pada set terpisah |
| 7 | Hastie, Tibshirani, & Friedman (2009) | Statistical Learning | Isolasi validasi & test set | Dasar pemisahan 3 partisi (`Fit`, `Val`, `Test`) bebas kebocoran |

---

## 3. Data, Pembersihan v3, dan Pemisahan Partisi

### 3.1 Sumber dan Pembersihan Dataset
| Karakteristik | Craigslist Spesialis (v3) | Big Data Gabungan (v3) |
|---|---|---|
| Berkas Parquet | `dataset/craigslist_clean_v3.parquet` | `dataset/bigdata_clean_v3.parquet` |
| Sumber Mentah | `vehicles.csv` (426.880 baris) | Craigslist + `CIS_Automotive_Kaggle_Sample.csv` (6.121.895 baris total) |
| Aturan Filter v3 | Harga `$1.000-$95.000`, tahun `1990-2026`, odometer `100-500.000` mil, non-new/salvage, dedup VIN | Skema harmonisasi 10 fitur + `odometer_missing`, tanpa imputasi median pra-split |
| Jumlah Baris Bersih | **202.493 baris** | **1.051.451 baris** (202.493 Craigslist + 848.958 Illinois) |

Pemangkasan iklan anomali di bawah `$1.000` (seperti iklan uang muka `$100-$500`), tahun salah ketik (`< 1990`), dan odometer ekstrem (`0` atau `> 500.000` mil) mencegah distorsi pada metrik persentase seperti MAPE dan RMSLE.

### 3.2 Pemisahan Data 3-Partisi Anti-Kebocoran
Fungsi `bagi_data_grup` di `script/tahap2_fitur.py` mengelompokkan baris berdasarkan nomor VIN (dengan cadangan `manufacturer_model_year`), lalu membagi data melalui dua tahap `GroupShuffleSplit` (`random_state=42`):

| Partisi | Craigslist v3 (Baris / Grup) | Big Data v3 (Baris / Grup) | Peran dalam Pipeline |
|---|---|---|---|
| **Train Fit** | 138.117 baris (68,21%) / 88.526 grup | 755.921 baris (71,89%) / 704.984 grup | Fitting model, median imputasi, dan target encoding 5-fold |
| **Validation** | 24.068 baris (11,89%) / 15.623 grup | 84.369 baris (8,02%) / 78.332 grup | *Early stopping* dan seleksi hyperparameter |
| **Sacred Test** | 40.308 baris (19,91%) / 26.038 grup | 211.161 baris (20,08%) / 195.829 grup | Pengujian akhir satu kali setelah parameter dikunci |
| **Irisan Grup** | Fit-Val=0, Fit-Test=0, Val-Test=0 | Fit-Val=0, Fit-Test=0, Val-Test=0 | Terverifikasi bebas kebocoran oleh asersi kode |

---

## 4. Metode Penelitian dan Rekayasa Fitur

### 4.1 Rekayasa Fitur dan Penyetaraan Encoding
- **Fitur Turunan Non-Target:** `vehicle_age` (`2026 - year`), `log_odometer` (`log1p(odometer)`), `miles_per_year` (`odometer / max(vehicle_age, 1)`), dan `brand_model` (`manufacturer_model`).
- **Preprocessor XGBoost & LightGBM:** Mengganti integer label encoding lama menjadi *5-fold GroupKFold Out-of-Fold Smoothed Target Encoding* (`smooth=20`) dan *Frequency Encoding* untuk `manufacturer`, `model`, dan `brand_model`, digabung *One-Hot Encoding* kategori rendah (total 77 kolom fitur pada Craigslist). Seluruh statistik hanya dihitung dari `Train Fit` dan disimpan ke `preprocessor_artifacts.json`.
- **Konfigurasi Model Utama (Craigslist v3):**
  - **CatBoost:** `iterations=2000`, `depth=10`, `learning_rate=0,05`, `l2_leaf_reg=1`, `early_stopping_rounds=100` (berhenti terbaik di iterasi `1997`), ditambah model kuantil `q10` dan `q90`.
  - **XGBoost (CUDA):** `n_estimators=2500`, `max_depth=10`, `learning_rate=0,03`, `subsample=0,85`, `colsample_bytree=0,75`, `min_child_weight=5`, `reg_lambda=3,0`, `early_stopping_rounds=100` (terbaik di iterasi `1232`).
  - **LightGBM:** `n_estimators=2500`, `num_leaves=255`, `max_depth=12`, `learning_rate=0,03`, `subsample=0,85`, `colsample_bytree=0,75`, `min_child_samples=25`, `reg_lambda=5,0`, `early_stopping(100)` (terbaik di iterasi `1203`).

### 4.2 Metrik Evaluasi Multi-Dimensi
Modul `script/metrik_evaluasi.py` menghitung 13 metrik regresi (`MAE`, `RMSE`, `MedAE`, `R²`, `Adjusted R²`, `MAPE`, `MdAPE`, `sMAPE`, `RMSLE`, `P95 Abs Error`, `Within ±15%`, `Within ±20%`, `MBE`) serta 4 metrik kuantil (`Cakupan 80%`, `Lebar Rentang`, `Pinball Loss q10`, `Pinball Loss q90`).

---

## 5. Hasil Pengujian Empiris

### 5.1 Hasil Benchmark pada Sacred Test Set Craigslist (40.308 baris)
Sumber: `runs/benchmark_semua_model.json` dan `runs/hasil_evaluasi_3model_lengkap.json`.

| Model | MAE (USD) | RMSE (USD) | MedAE (USD) | $R^2$ | Adj. $R^2$ | MAPE | MdAPE | sMAPE | RMSLE | Within ±20% | P95 Error | MBE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Baseline Median | 9.287,39 | 13.460,42 | 6.600,00 | -0,0813 | -0,0813 | 96,91% | 55,25% | 63,23% | 0,8513 | 16,16% | 28.600,00 | -3.690,62 |
| Random Forest | 3.655,54 | 6.524,03 | 1.986,00 | 0,7460 | 0,7455 | 41,37% | 17,38% | 26,95% | 0,4508 | 55,51% | 12.221,23 | -107,28 |
| **XGBoost (CUDA)** | **2.834,56** | **4.905,43** | 1.657,08 | **0,8564** | **0,8561** | **31,02%** | **14,59%** | **21,67%** | **0,3774** | **62,96%** | 9.364,61 | +164,33 |
| **CatBoost (`depth=10`)** | 2.841,87 | 4.947,05 | **1.651,33** | 0,8539 | 0,8539 | 31,05% | 14,63% | 21,68% | 0,3805 | 62,71% | **9.282,98** | **+35,85** |
| **LightGBM** | 2.854,46 | 4.936,41 | 1.672,58 | 0,8546 | 0,8543 | 31,12% | 14,74% | 21,75% | 0,3803 | 62,51% | 9.420,62 | +190,34 |

Interval kuantil `[q10, q90]` CatBoost Craigslist mencatat cakupan empiris **77,85%** dengan rata-rata lebar rentang **8.978,73 USD** (Pinball Loss `q10` = 638,85 USD, `q90` = 816,92 USD).

### 5.2 Hasil Komparasi 3 Model pada Skala Big Data (211.161 baris uji dari 1.051.451 baris)
Sumber: `runs/hasil_evaluasi_bigdata_3model.json` dan `model/model_bigdata/metrik_model.json`.

| Model | MAE (USD) | RMSE (USD) | MedAE (USD) | $R^2$ | Adj. $R^2$ | MAPE | MdAPE | sMAPE | RMSLE | Within ±15% | Within ±20% | P95 Error | MBE |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **XGBoost (CUDA)** | **2.480,62** | **3.806,91** | **1.664,62** | **0,9003** | **0,9002** | **17,49%** | **10,56%** | **14,86%** | **0,2373** | **64,74%** | **76,42%** | **7.426,58** | +16,36 |
| **LightGBM** | 2.492,20 | 3.808,88 | 1.681,38 | 0,9002 | 0,9001 | 17,60% | 10,65% | 14,97% | 0,2419 | 64,41% | 76,19% | 7.450,15 | **+16,19** |
| **CatBoost** | 2.600,30 | 3.983,87 | 1.748,19 | 0,8908 | 0,8908 | 18,26% | 11,10% | 15,50% | 0,2471 | 62,77% | 74,78% | 7.769,84 | -27,69 |

CatBoost Big Data memangkas MAE sebesar **70,68%** dari Baseline Median (8.867,39 USD) dan menghasilkan interval kuantil `[q10, q90]` dengan cakupan **79,87%** dan lebar rata-rata **8.665,78 USD** (Pinball `q10` = 560,96 USD, `q90` = 685,69 USD).

### 5.3 Pengujian Penyetaraan Perlakuan 3 Model (Tambahan, 15 Desember 2026)

Sumber: `hasil/hasil_setara.json` dan `audit_perbedaan.md`. Audit 23 baris pada pipeline v3 menemukan perlakuan berbeda antar model (input fitur, anggaran tuning, early stopping, ukuran validasi). Pengujian ulang berikutnya menyamakan seluruh perlakuan: satu matriks fitur 73 kolom untuk ketiga algoritma, tuning 8 percobaan per model dengan `random_state=42`, early stopping 50, maksimum 1.500 pohon, dan XGBoost CPU saja.

Pada test set Craigslist baru (20.141 baris dari 101.215 baris bersih, batas atas persentil 99,9 sebesar $79.951), ketiga model berhimpit rapat: CatBoost $R^2 = 0,7507$ (RMSE 3.891,66 USD), XGBoost $R^2 = 0,7496$ (MAE terendah 2.381,82 USD), dan LightGBM $R^2 = 0,7470$. Selisih RMSE test antar model hanya 28,82 USD. Cakupan interval `[q10, q90]` ketiga model berada di 72,43% sampai 75,57%.

Evaluasi eksternal pada 831.912 baris CIS (tidak pernah dipakai untuk latih atau tuning) menghasilkan $R^2$ negatif antara -0,5373 dan -0,5697 dengan MBE sekitar -$10.800, bukti bahwa model yang dilatih pada iklan perorangan Craigslist tidak berlaku langsung untuk inventori dealer berharga lebih tinggi. Angka absolut pengujian setara lebih rendah dari bagian 5.1 karena populasi datanya berbeda, sehingga keduanya tidak dibandingkan lintas tabel.

---

## 6. Diskusi

1. **Kesetaraan Rekayasa Fitur:** Setelah XGBoost dan LightGBM dibekali *OOF Target Encoding* dan *One-Hot Encoding*, selisih akurasi ketiga model gradient boosting menyempit di bawah 0,3 poin $R^2$ pada Craigslist. XGBoost memimpin tipis pada MAE (2.834,56 USD) dan RMSE (4.905,43 USD), sementara CatBoost memimpin pada MedAE (1.651,33 USD), P95 Error (9.282,98 USD), serta bias terkecil (+35,85 USD).
2. **Dampak Skala Big Data:** Penambahan volume data dari 202.493 menjadi 1.051.451 baris menurunkan MdAPE dari kisaran 14,6% menjadi 10,56%-11,10%, menaikkan proporsi prediksi dalam toleransi `±20%` dari ~62,9% menjadi **76,42%**, dan menaikkan $R^2$ hingga **0,9003**.
3. **Kesiapan Aplikasi Web (`AIRIRA-Web`):** Aplikasi web Flask menyajikan prediksi konsensus (median dari CatBoost, XGBoost, dan LightGBM), mendukung input jumlah silinder standar Indonesia (`<=1000 cc` 3 silinder, `1001-2500 cc` 4 silinder, `2501-3500 cc` 6 silinder, `>3500 cc` 8 silinder), normalisasi drivetrain (`AWD`/`4WD`), serta pilihan merek lokal dan global.
4. **Bukti Kesetaraan Perlakuan:** Pengujian penyetaraan pada bagian 5.3 memperlihatkan selisih RMSE test 28,82 USD antar model ketika input fitur dan anggaran tuning disamakan. Posisi peringkat yang rapat pada bagian 5.1 karena itu tidak lepas dari perlakuan fitur masing-masing model pada pipeline v3.

---

## 7. Kesimpulan

Revisi pipeline v3 menuntaskan dua kelemahan utama versi terdahulu: keterbatasan metrik evaluasi dan potensi distorsi anomali dataset pada pelatihan. Pada dataset Craigslist bersih v3, ketiga model gradient boosting mencatat $R^2$ di kisaran **0,8539-0,8564** dan MdAPE **14,59%-14,74%**. Pada skala Big Data (>1 juta baris), performa meningkat hingga **$R^2 = 0,9003$** (MAE **2.480,62 USD**, MdAPE **10,56%**, Within ±20% **76,42%**), membuktikan efektivitas pengolahan data masif dengan protokol split anti-kebocoran berbasis VIN.

---

## 8. Keterbatasan dan Integritas Data

1. Target prediksi tetap berupa *asking price* pasar Amerika Serikat; estimasi Rupiah di aplikasi web merupakan hasil konversi kurs Rp 16.000/USD sebagai demonstrasi konsep.
2. Dari 609 iklan Carsome (sekitar 2023), hanya 68 (11,17%) yang modelnya ada di data latih AS (`runs/uji_silang_indonesia.json`). Pada 68 iklan yang dapat diuji, XGBoost cenderung memperkirakan lebih tinggi dari harga iklan (median rasio 1,22 sampai 1,31).
3. Pada dataset Illinois, sekitar separuh baris tidak mencantumkan jarak tempuh asli, sehingga ditangani melalui indikator `odometer_missing` dan imputasi median khusus dari `Train Fit`.
4. Seluruh angka dalam laporan ini diambil langsung dari berkas JSON di `runs/` dan `model/` hasil eksekusi aktual tanggal 4 Desember 2026, kecuali bagian 5.3 yang diambil dari `hasil/hasil_setara.json` (eksekusi 15 Desember 2026).
5. Berkas `dataset/vehicles.csv` lokal kini berisi 295.451 baris, berbeda dari snapshot 426.880 baris pada dokumen tahap 1. Selisih snapshot ini tercatat di `audit_perbedaan.md` baris 21.
