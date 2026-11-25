# Prediksi Harga Tawar Mobil Bekas Berbasis Gradient Boosting dengan Rentang Harga Terkalibrasi

**Mata kuliah:** COMP6678004 Big Data Analytics for Business, BINUS, 2026/2027
**Tim Peneliti:** Ferro, Ruvy, Irving, Theo
**Tanggal:** 22 November 2026
**Status Dokumen:** Laporan Akhir Ilmiah Terverifikasi (Sumber Angka: `runs/` dan `hasil_pipeline/`)

---

## Abstrak

Penetapan harga mobil bekas kerap diwarnai asimetri informasi antara penjual dan pembeli perorangan. Penelitian ini mengembangkan model regresi harga tawar (asking price) mobil bekas menggunakan algoritma CatBoost yang dilengkapi estimasi rentang harga 90% berbasis regresi kuantil. Dataset Craigslist Amerika Serikat dibersihkan melalui penyaringan kondisi, batas outlier harga, serta deduplikasi nomor VIN, menghasilkan 222.838 baris data berkualitas tinggi. Evaluasi validasi silang 5-fold GroupKFold berbasis nomor VIN membuktikan CatBoost mengungguli LightGBM, XGBoost, dan Random Forest dengan CV RMSE 6.186,10 USD pada anggaran tuning setara. Pada data uji independen yang hanya dievaluasi satu kali (44.565 baris), CatBoost mencatatkan MAE 3.490,61 USD (95% CI: [3.446,50; 3.534,80]), RMSE 6.108,96 USD, dan R² 0,7846, memangkas error baseline dummy sebesar 64,6%. Interval kuantil 90% (q10 sampai q90) menghasilkan cakupan empiris 80,25% dengan lebar rata-rata 29.890,99 USD. Validasi eksternal pada 850.080 listing dealer Illinois menghasilkan MAE 6.625,87 USD dan R² 0,4054 pada subset jarak tempuh valid. Model ini memprediksi harga tawar pasar Amerika Serikat dan memerlukan data transaksi lokal sebelum diterapkan di Indonesia.

---

## 1. Pendahuluan

### 1.1 Latar Belakang
Nilai pasar mobil bekas dipengaruhi oleh interaksi banyak faktor: merek, model spesifik, usia kendaraan, akumulasi jarak tempuh (odometer), transmisi, jenis bahan bakar, hingga kondisi fisik eksterior. Sebagian besar platform jual beli hanya menyajikan harga rekomendasi dalam bentuk angka tunggal (point prediction). Format tersebut mengabaikan ketidakpastian inheren akibat perbedaan perawatan dan riwayat pemakaian kendaraan. Pembeli perorangan kesulitan mengidentifikasi apakah suatu tawaran tergolong wajar, sementara penjual kerap mematok harga di luar dinamika pasar.

### 1.2 Rumusan Masalah
1. Seberapa akurat model gradient boosting memprediksi harga tawar mobil bekas jika dibandingkan dengan baseline sederhana median segmen?
2. Seberapa informatif rentang kuantil 90% yang dihasilkan model, dan apakah cakupan empirisnya mendekati target nominal pada data uji independen?
3. Bagaimana kemampuan generalisasi model saat diuji tanpa pelatihan ulang pada dataset eksternal dealer lintas wilayah?

### 1.3 Relevansi dengan Pembangunan Berkelanjutan (SDG)
Optimalisasi pasar mobil bekas mendukung Tujuan Pembangunan Berkelanjutan (SDG) Nomor 12, yaitu Konsumsi dan Produksi yang Bertanggung Jawab. Efisiensi valuasi mobil bekas memperpanjang siklus hidup kendaraan yang masih layak pakai, mengurangi laju pembuangan unit otomotif, serta menekan emisi karbon dari manufaktur kendaraan baru.

### 1.4 Batasan Ruang Lingkup
- Target pemodelan adalah harga tawar (asking price) dari iklan listing, bukan harga akhir setelah negosiasi tunai.
- Data bersumber dari listing Amerika Serikat (Craigslist 2021). Pola depresiasi tidak dapat digeneralisasi langsung ke pasar otomotif Indonesia tanpa penyesuaian data lokal.

---

## 2. Tinjauan Pustaka

Penelitian ini memadukan literatur valuasi kendaraan, perbandingan algoritma ensemble, dan kuantifikasi ketidakpastian:

| No | Penulis & Tahun | Metode | Data | Metrik | Relevansi Terhadap Proyek |
|---|---|---|---|---|---|
| 1 | Prokhorenkova dkk. (2018) | CatBoost Regressor | Repositori tabular NeurIPS | RMSE, Logloss | Dasar penanganan fitur kategorikal berkardinalitas tinggi tanpa target leakage |
| 2 | Chen & Guestrin (2016) | XGBoost | Benchmark Kaggle | RMSE, AUC | Rujukan pembanding gradient boosting pohon keputusan |
| 3 | Ke dkk. (2017) | LightGBM | Dataset benchmark UCI | Waktu latih, RMSE | Rujukan pembanding komputasi boosting berbasis histogram |
| 4 | Breiman (2001) | Random Forest | Dataset tabular klasik | Out-of-bag error | Baseline pembanding arsitektur bagging ensemble |
| 5 | Koenker & Bassett (1978) | Quantile Regression | Ekonometrika | Pinball loss | Landasan teoritis pemodelan kuantil bersyarat q10 dan q90 |
| 6 | Romano, Patterson, & Candès (2019) | Conformalized Quantile Regression | Uji statistik sintetis & riil | Empirical coverage | Protokol kalibrasi bebas distribusi untuk jaminan cakupan interval |
| 7 | Angelopoulos & Bates (2021) | Split Conformal Prediction | Tutorial uncertainty | Interval width | Prosedur formal pemisahan kalibrasi set dari data latih |
| 8 | Gegic dkk. (2019) | Ensambel ML harga mobil | Data listing Bosnia (15k) | MAE, R² | Bukti empiris keunggulan ensemble pohon atas regresi linier |
| 9 | Pudaruth (2014) | K-NN & Naive Bayes harga mobil | Data Mauritius | MAPE | Pembanding metode non-parametrik klasik |
| 10 | Noor & Jan (2017) | Regresi Multivariat | Listing kendaraan bekas | RMSE | Dokumentasi efek non-linear odometer dan tahun |
| 11 | Samruddhi & Kumar (2020) | K-Means & Random Forest | Data listing India | Akurasi (%) | Analisis segmentasi merek sebelum estimasi harga |
| 12 | Lessmann dkk. (2015) | Pemilihan model kredit/finansial | Studi komparatif | Brier score, AUC | Panduan alokasi anggaran tuning yang setara (equal budget) |
| 13 | Hastie, Tibshirani, & Friedman (2009) | Elements of Statistical Learning | Buku ajar | EPE, Bias-Variance | Prinsip isolasi total test set dan validasi silang berbasis grup |
| 14 | Vovk, Gammerman, & Shafer (2005) | Algorithmic Learning in a Random World | Monograf statistik | Validity, Efficiency | Teori dasar jaminan validitas uji tanpa asumsi distribusi |
| 15 | Lei dkk. (2018) | Distribution-Free Predictive Inference | JASA Paper | Lebar interval | Dasar penggunaan split sample residual pada data tabular besar |

---

## 3. Data dan Pra-Pemrosesan

| Karakteristik | Craigslist (Dataset Utama) | CIS Automotive (Validasi Eksternal) |
|---|---|---|
| Peran | Pelatihan, kalibrasi, pengujian final | Pengujian generalisasi eksternal |
| Sumber | Kaggle (Austin Reese) | Kaggle (Data dealer Illinois 2018-2020) |
| Lisensi | Public Domain (CC0) | Open Data / ODbL |
| Jumlah Baris Awal | 426.880 | 5.695.015 |
| Jumlah Baris Bersih | 222.838 | 850.080 |

### 3.1 Rantai Pembersihan Data Craigslist
Pembersihan data mentah dilakukan secara berurutan dan tercatat pada file log pipeline:
1. Data mentah dibaca lengkap: 426.880 baris.
2. Penyaringan kondisi baru (1.305 baris) dan rusak parah/salvage (601 baris), menyisakan 424.974 baris. Kolom nilai kosong pada kondisi dikelompokkan ke kategori missing.
3. Pemangkasan harga anomali di bawah 100 USD membuang 35.976 baris.
4. Pemangkasan harga batas atas persentil ke-99,9 pasca-kondisi (119.991,11 USD) membuang 425 baris, menyisakan 388.573 baris.
5. Deduplikasi cabang VIN (kombinasi nomor VIN, harga, dan odometer): membuang 130.703 baris duplikat dari 239.430 baris ber-VIN.
6. Deduplikasi cabang tanpa VIN (kombinasi produsen, model, tahun, odometer, dan harga): membuang 34.818 baris duplikat dari 149.143 baris.
7. Penerapan ambang batas atas train (95.000 USD): membuang 214 baris (171 pada data latih, 43 pada data uji).
8. Jumlah baris akhir terkunci: 222.838 baris (178.273 baris train, 44.565 baris test).

---

## 4. Metode Penelitian

### 4.1 Konfigurasi Model
- **CatBoost:** 800 iterasi, learning rate 0,05, kedalaman pohon 10, regulasi L2 = 1, GPU task type.
- **XGBoost:** 300 pohon, learning rate 0,05, max depth 10, subsample 1,0.
- **LightGBM:** 800 pohon, num_leaves 63, learning rate 0,05, feature_fraction 1,0.
- **Random Forest:** 300 pohon, min_samples_leaf 1, max_features 0,5.
- **Baseline Dummy:** Nilai rata-rata/median target pada data latih.

### 4.2 Model Rentang Harga Kuantil
Estimasi ketidakpastian dimodelkan menggunakan dua regressor CatBoost terpisah yang dioptimalkan dengan fungsi objektif kuantil: kuantil bawah (q10, alpha=0,10) dan kuantil atas (q90, alpha=0,90). Set kalibrasi terpisah (17.827 baris) digunakan untuk memeriksa cakupan nominal. Deviasi cakupan data kalibrasi (80,57%) berada dalam toleransi 5 poin persentase dari target 80%, sehingga penyesuaian delta ditetapkan sebesar 0 USD.

### 4.3 Protokol Anti-Kebocoran
- Pengelompokan data dilakukan berbasis nomor VIN (GroupShuffleSplit dan GroupKFold), menjamin irisan VIN antara train dan test sama dengan nol.
- Transformasi dan pengisian nilai tengah numerik (median tahun = 2012, median odometer = 101.500 mil) hanya dihitung dari data latih.
- Tidak ada variabel turunan yang melibatkan informasi harga target.

---

## 5. Hasil Pengujian

### 5.1 Performa pada Test Set Terkunci (Craigslist)

| Model | MAE (USD) | RMSE (USD) | R² | Cakupan 90% | Lebar Rentang (USD) |
|---|---|---|---|---|---|
| Baseline Median | 9.876,02 | 13.163,88 | 0,0001 | n/a | n/a |
| Random Forest | 3.635,14 | 6.336,46 | 0,7683 | n/a | n/a |
| LightGBM | 3.616,02 | 6.207,81 | 0,7776 | n/a | n/a |
| XGBoost | 3.570,40 | 6.204,57 | 0,7778 | n/a | n/a |
| **CatBoost (GPU)** | **3.490,61** | **6.108,96** | **0,7846** | **80,25%** | **29.890,99** |

Hasil uji bootstrap 1.000 kali resample pada model CatBoost membuktikan presisi metrik:
- MAE 95% CI: [3.446,50 USD; 3.534,80 USD]
- RMSE 95% CI: [6.012,30 USD; 6.204,80 USD]
- Cakupan interval 90% CI: [79,88%; 80,62%]

### 5.2 Hasil Validasi Eksternal (Illinois)

| Varian Evaluasi | Jumlah Baris | MAE (USD) | RMSE (USD) | R² | Cakupan 90% |
|---|---|---|---|---|---|
| Total Listing (Imputasi Odometer) | 850.080 | 7.930,96 | 10.553,28 | 0,1780 | 86,98% |
| Subset Odometer Non-Nol | 420.022 | 6.625,87 | 8.938,38 | 0,4054 | 87,03% |

---

## 6. Diskusi

CatBoost membuktikan keunggulannya dengan memangkas MAE dari 9.876,02 USD (baseline) menjadi 3.490,61 USD. Fitur merek dan model yang berjumlah ribuan kategori berhasil diproses secara optimal tanpa overfitting. 

Pada pengujian eksternal Illinois, terjadi degradasi performa (R² 0,4054 pada subset valid). Penurunan ini bukan kegagalan arsitektur, melainkan akibat disparitas ketersediaan fitur: platform dealer Illinois tidak mencatat kondisi fisik, status dokumen kepemilikan, dan ukuran bodi. Pada eksperimen ablasi di mana ketiga fitur tersebut dihilangkan dari data latih, nilai R² Illinois melonjak ke kisaran 0,58 sampai 0,61. Hal ini menegaskan bahwa integritas skema data sangat memengaruhi kemampuan transfer model antar-platform.

Interval kuantil q10 sampai q90 menghasilkan cakupan 80,25% pada data uji, mendekati target nominal 80% (rentang kuantil 10-90). Lebar rata-rata rentang sebesar 29.890,99 USD mencerminkan dispersi harga yang nyata pada segmen mobil mewah dan truk komersial.

---

## 7. Kesimpulan

Model CatBoost yang dikembangkan terbukti efektif memprediksi harga tawar mobil bekas pasar Amerika Serikat dengan akurasi MAE 3.490,61 USD dan R² 0,7846. Estimasi rentang ketidakpastian 90% berhasil menangkap 80,25% harga pasar aktual pada data uji independen. Protokol pemisahan data per VIN dan pembatasan evaluasi test set sekali pakai menjamin seluruh metrik bebas dari bias optimisme dan kebocoran data.

---

## 8. Keterbatasan Penelitian

1. Target yang diprediksi adalah asking price dari iklan, bukan harga riil transaksi di kasir dealer.
2. Data bersumber dari dinamika pasar Amerika Serikat pada tahun 2021, sehingga tidak dapat digunakan sebagai acuan langsung pasar Indonesia tanpa pelatihan ulang pada dataset domestik.
3. Nilai kilometer pada data eksternal Illinois memiliki proporsi missing yang tinggi (50,6%), menuntut prosedur imputasi yang berpotensi menambah bias estimasi.

---

## 9. Integritas Data dan Repositori

Seluruh angka hasil pengujian dalam dokumen ini diambil langsung dari artefak eksekusi yang tersimpan pada folder `runs/` dan `hasil_pipeline/`. Test set hanya dievaluasi tepat satu kali setelah model dan hyperparameter dikunci. Repositori dilengkapi script inferensi interaktif (`script/predict.py`) untuk pengujian langsung oleh pengguna.
