# Draf Business Poster dan Pitch Deck: Prediksi Harga Mobil Bekas (Revisi v3)

**Status:** Final Revisi v3 + Penyetaraan (15 Desember 2026). Seluruh angka hasil pengujian terverifikasi langsung dari `runs/`, `model/`, dan `hasil/hasil_setara.json`.

---

## 1. Judul

**Berapa Harga Wajar Mobil Bekasmu? Prediksi Multi-Model AI dengan Rentang Terukur**

Subjudul: Sistem AIRIRA membandingkan CatBoost, XGBoost, dan LightGBM pada skala Big Data (>1 juta baris) dengan evaluasi 13 metrik dan antarmuka web interaktif.

---

## 2. Masalah Bisnis

- Penjual perorangan kesulitan menetapkan harga tawar yang kompetitif tanpa menjual terlalu murah.
- Pembeli mobil bekas tidak punya acuan objektif untuk mengenali iklan kemahalan maupun iklan terlalu murah yang berisiko menyimpan kerusakan tersembunyi.
- Kalkulator harga konvensional hanya memberi satu angka tunggal tanpa menunjukkan konsensus antar-model atau seberapa sering prediksi meleset dalam persentase.

---

## 3. Solusi (Aplikasi Web AIRIRA)

Platform AIRIRA memprediksi harga wajar menggunakan tiga model sekaligus (CatBoost, XGBoost, LightGBM), menampilkan harga konsensus (median), batas bawah sampai batas atas, serta menghitung potensi untung atau rugi terhadap harga beli pengguna. Formulir web mendukung pilihan merek lokal dan global (19 merek), jumlah silinder standar Indonesia (3 sampai 8 silinder), serta sistem penggerak `FWD`, `RWD`, `AWD`, dan `4WD`.

---

## 4. Pengguna Sasaran

| Pengguna | Kebutuhan Utama | Output Sistem |
|---|---|---|
| Penjual Perorangan | Acuan memasang harga jual yang realistis | Harga konsensus + batas atas/bawah |
| Pembeli Mobil Bekas | Mendeteksi iklan overpriced atau mencurigakan | Perbandingan 3 model + posisi harga terhadap rentang |
| Dealer Mobil Mandiri | Evaluasi stok dan proyeksi margin keuntungan | Estimasi potensi untung/rugi terhadap harga beli |

---

## 5. Angka Kunci Hasil Pengujian (v3)

| Indikator | Nilai Empiris | Keterangan |
|---|---|---|
| Volume Data Big Data | **1.051.451 baris bersih** | Disaring dari 6.121.895 baris mentah (Craigslist + Illinois) |
| Akurasi Big Data (XGBoost CUDA) | **$R^2 = 0,9003$ \| MAE $2.480,62** | MdAPE **10,56%**, RMSLE **0,2373**, Within ±20% **76,42%** |
| Akurasi Big Data (CatBoost) | **$R^2 = 0,8908$ \| MAE $2.600,30** | Reduksi error **70,68%** dari baseline; cakupan interval nominal 80% **79,87%** (sekitar 8 dari 10 mobil) |
| Akurasi Craigslist (3 Model) | **$R^2 = 0,8539\text{-}0,8564$** | CatBoost MedAE terendah **$1.651,33**; XGBoost MAE **$2.834,56** |
| Integritas Split Data | **0 irisan grup VIN** | Pemisahan 3-partisi (`Train Fit`, `Validation`, `Sacred Test`) |
| Kesetaraan 3 Model | **Selisih RMSE test 28,82 USD** | Tuning identik 8 percobaan per model (seed 42); $R^2$ test 0,7470-0,7507 pada 101.215 baris |

---

## 6. Batasan yang Ditampilkan di Poster

1. Data target adalah harga tawar (*asking price*) iklan Amerika Serikat, bukan harga negosiasi final di Indonesia.
2. Konversi Rupiah di web memakai kurs Rp 16.000/USD sebagai bukti konsep akademik dengan persetujuan dosen pembimbing sebelum dataset transaksi Indonesia berskala besar tersedia.
3. Dari 609 iklan Carsome (sekitar 2023), hanya 68 (11,17%) yang modelnya ada di data latih AS. Pada 68 iklan yang dapat diuji, XGBoost cenderung memperkirakan lebih tinggi dari harga iklan (median rasio 1,22 sampai 1,31).
4. Estimasi AI tidak menggantikan inspeksi mekanik fisik pada mesin, transmisi, dan rangka kendaraan.
5. Model yang dilatih pada iklan perorangan Craigslist tidak berlaku langsung untuk inventori dealer CIS ($R^2$ negatif pada uji eksternal), sehingga klaim kelayakan komersial dibatasi pada populasi Craigslist.

---

## 7. Outline Pitch Deck (8 Slide)

- **Slide 1: Masalah dan Asimetri Informasi**
  Penjual dan pembeli mobil bekas membutuhkan referensi harga berbasis data sebagai acuan transaksi.
- **Slide 2: Solusi AIRIRA Web**
  Demo formulir input kendaraan (merek Indonesia dan luar, jumlah silinder, kondisi fisik) hingga halaman hasil komparasi 3 model.
- **Slide 3: Arsitektur Big Data (4V)**
  Pemrosesan DuckDB + Parquet atas 6,12 juta baris mentah menjadi 1,05 juta baris bersih bebas anomali.
- **Slide 4: Protokol Anti-Leakage & Rekayasa Fitur**
  Split 3-partisi berbasis VIN (`Fit`, `Val`, `Test`), 0 irisan grup, serta OOF Target Encoding + One-Hot Encoding di dalam partisi latih.
- **Slide 5: Evaluasi Multi-Metrik (Di Luar $R^2$ & MAE)**
  Menampilkan RMSE, MedAE, Adjusted $R^2$, MAPE, MdAPE, sMAPE, RMSLE, P95 Error, dan akurasi Within ±20%.
- **Slide 6: Benchmark Craigslist vs Skala Big Data**
  Pada 1,05 juta baris, $R^2$ menembus `0,9003` dan prediksi dalam toleransi ±20% naik dari 62,96% ke `76,42%`.
- **Slide 7: Interval Ketidakpastian Nominal 80% (`q10-q90`)**
  Model kuantil `q10-q90` CatBoost menangkap **79,87%** harga pasar aktual pada test set Big Data (sekitar 8 dari 10 mobil sejenis, tepat sesuai target nominal 80%) dengan lebar rata-rata $8.665,78.
- **Slide 8: Roadmap & Batasan Nyata**
  Rencana kemitraan pengumpulan data mobil bekas Indonesia agar konversi nilai mencerminkan pasar domestik.

---

## 8. Naskah Presentasi Live (Durasi 3 Menit)

- **Menit 0.00 - 0.30 (Slide 1-2):**
  "Selamat pagi rekan-rekan dan dosen penguji. Menentukan harga mobil bekas sering membingungkan pembeli maupun penjual. Kami membangun AIRIRA, aplikasi web yang memprediksi harga mobil bekas menggunakan tiga model AI sekaligus, yaitu CatBoost, XGBoost, dan LightGBM, lengkap dengan rentang harga serta estimasi potensi untung atau rugi."
- **Menit 0.31 - 1.15 (Slide 3-4):**
  "Untuk menjawab tantangan Big Data, kami mengolah 6,12 juta baris data mentah dari Craigslist dan dealer Illinois memakai DuckDB serta Apache Parquet menjadi 1,05 juta baris bersih. Seluruh data kami bagi berdasarkan nomor VIN menjadi tiga partisi, Train Fit, Validation, dan Sacred Test, dengan verifikasi nol kebocoran data antar partisi."
- **Menit 1.16 - 2.15 (Slide 5-6):**
  "Kami mengukur 13 metrik regresi, mencakup R-squared, MAE, MedAE, MdAPE, RMSLE, P95 Error, dan akurasi dalam toleransi 20 persen. Ketika data diskalakan ke 1,05 juta baris, R-squared melonjak ke 0,9003 dengan MdAPE turun ke 10,56 persen dan 76,4 persen prediksi berada dalam rentang 20 persen dari harga aktual."
- **Menit 2.16 - 3.00 (Slide 7-8):**
  "Di antarmuka web AIRIRA, kami sudah menyesuaikan pilihan jumlah silinder standar mobil Indonesia dan menambahkan merek mobil luar. Kami tetap transparan bahwa data latih masih bersumber dari pasar Amerika Serikat, sehingga tahap berikutnya adalah pelatihan ulang memakai dataset transaksi lokal Indonesia. Terima kasih."

---

## 9. Checklist Sebelum Presentasi

- [x] Semua angka metrik identik dengan berkas JSON di `runs/` dan `model/`.
- [x] Evaluasi mencakup 13 metrik regresi dan 4 metrik kuantil di luar $R^2$ dan MAE.
- [x] Split 3-partisi berbasis VIN (0 irisan grup) terdokumentasi jelas.
- [x] Batasan pasar Amerika Serikat dan target *asking price* dicantumkan eksplisit.
- [x] Naskah mematuhi standar penulisan pada `PANDUAN_DAN_ATURAN_PROYEK.md`.
- [x] Pengujian penyetaraan 3 model dan validasi eksternal CIS tercatat di `hasil/hasil_setara.json`.
