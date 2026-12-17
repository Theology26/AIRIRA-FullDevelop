# AIRIRA Web: Prediksi Harga Mobil Bekas

AIRIRA adalah aplikasi web untuk memperkirakan harga mobil bekas. Pengguna mengisi informasi kendaraan dan harga beli; aplikasi lalu menampilkan prediksi dari tiga model machine learning, rentang harga, serta perkiraan untung atau rugi terhadap harga beli.

> **Catatan penting:** model dilatih menggunakan data listing Amerika Serikat (Craigslist dan dealer Illinois). Harga Rupiah adalah hasil konversi dari USD dengan kurs tetap Rp 16.000 per USD sebagai pendekatan lokalisasi akademik. Dari 609 iklan Carsome (sekitar 2023), hanya 68 (11,17%) yang modelnya ada di data latih AS. Pada 68 iklan yang dapat diuji, XGBoost cenderung memperkirakan lebih tinggi dari harga iklan (median rasio 1,22 sampai 1,31).

## Model yang Digunakan

Aplikasi membandingkan tiga model regresi:

1. **CatBoost**: menangani fitur kategori secara langsung.
2. **XGBoost**: menggunakan fitur kategori yang diubah menjadi angka.
3. **LightGBM**: menggunakan encoding kategori yang sama dengan XGBoost.

Harga konsensus memakai estimasi model dan **interval kuantil nominal 80% (`q10`–`q90`)** dari CatBoost Big Data (mencakup sekitar **8 dari 10 mobil sejenis**, dengan cakupan empiris 79,87%). Perbandingan tiga model (`CatBoost`, `XGBoost`, `LightGBM`) digunakan sebagai penanda tingkat kesepakatan antar-model ("perkiraan kurang pasti" bila selisih antar-model melebar), bukan sebagai interval ketidakpastian statistik.

Benchmark pada *sacred test set* (split 3-partisi berbasis grup VIN tanpa kebocoran data) menghasilkan:

**1. Model Spesialis Craigslist (202.493 baris bersih, 13 fitur, 40.308 unit uji):**

| Model | MAE (USD) | RMSE (USD) | MedAE (USD) | R² | Adj. R² | MdAPE | sMAPE | RMSLE | Within ±20% | P95 Error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | 2,834.56 | 4,905.43 | 1,657.09 | 0.8564 | 0.8561 | 14.59% | 21.67% | 0.3774 | 62.96% | 9,364.61 |
| CatBoost | 2,841.87 | 4,947.05 | 1,651.33 | 0.8539 | 0.8539 | 14.63% | 21.68% | 0.3805 | 62.71% | 9,282.98 |
| LightGBM | 2,854.46 | 4,936.41 | 1,672.58 | 0.8546 | 0.8543 | 14.74% | 21.75% | 0.3803 | 62.51% | 9,420.62 |

**2. Model Big Data Skala Penuh (1.051.451 baris bersih dari 6,12 juta baris mentah, 211.161 unit uji):**

| Model | MAE (USD) | RMSE (USD) | MedAE (USD) | R² | Adj. R² | MdAPE | RMSLE | Within ±20% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| XGBoost | 2,480.62 | 3,806.91 | 1,664.62 | 0.9003 | 0.9002 | 10.56% | 0.2373 | 76.42% |
| LightGBM | 2,492.20 | 3,808.88 | 1,681.38 | 0.9002 | 0.9001 | 10.65% | 0.2419 | 76.19% |
| CatBoost | 2,600.30 | 3,983.87 | 1,748.19 | 0.8908 | 0.8908 | 11.10% | 0.2471 | 74.78% |

Ringkasan lengkap seluruh metrik tersimpan pada [hasil_evaluasi_3model_lengkap.json](./Semua-Project/used-car-price-prediction-bigdata/runs/hasil_evaluasi_3model_lengkap.json), [hasil_evaluasi_bigdata_3model.json](./Semua-Project/used-car-price-prediction-bigdata/runs/hasil_evaluasi_bigdata_3model.json), dan [benchmark_semua_model.json](./Semua-Project/used-car-price-prediction-bigdata/runs/benchmark_semua_model.json).

## Menjalankan Aplikasi di Windows

Pastikan Python 3.12 tersedia. Jalankan perintah berikut dari folder utama proyek di PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r .\Semua-Project\used-car-price-prediction-bigdata\requirements.txt
python .\server.py
```

Kemudian buka **http://127.0.0.1:5000** di browser. Server Flask berjalan lokal untuk pengembangan.

Model yang dipakai aplikasi harus tersedia di:

```text
Semua-Project\used-car-price-prediction-bigdata\model\model_craigslist\
```

Jika berkas model belum tersedia, latih model terlebih dahulu:

```powershell
python .\Semua-Project\used-car-price-prediction-bigdata\script\tahap3_training_3model.py
```

Proses pelatihan memerlukan dataset di folder `dataset`. Encoding kategori untuk XGBoost dan LightGBM disimpan bersama model.

## Cara Menggunakan

1. Klik **Mulai Prediksi**.
2. Isi spesifikasi mobil, kondisi, harga beli, dan tahun pembelian.
3. Klik **Lihat Estimasi**.
4. Bandingkan harga CatBoost, XGBoost, dan LightGBM. Halaman hasil juga menampilkan harga konsensus, rentang prediksi, dan selisih terhadap harga beli.
5. Gunakan **Prediksi Ulang** untuk kembali ke formulir atau **Kembali ke Beranda** untuk kembali ke halaman utama.

Contoh isian untuk mencoba aplikasi:

| Kolom | Contoh |
|---|---|
| Merek dan model | Toyota Avanza |
| Tahun produksi | 2018 |
| Kilometer | 72.000 |
| Transmisi / bahan bakar | Otomatis / Bensin |
| Kapasitas mesin | 1.500 cc |
| Warna / drivetrain / tipe bodi | Hitam / FWD / MPV |
| Lokasi | Jabodetabek |
| Harga beli / tahun pembelian | Rp250.000.000 / 2022 |
| Kecelakaan / banjir / goresan | Tidak / Tidak / Tidak |
| Kondisi mobil / mesin | Baik / Baik |

## Data yang Dipakai Model

Model menerima tahun, jarak tempuh, merek, model kendaraan, kondisi, konfigurasi silinder, bahan bakar, status dokumen, transmisi, drivetrain, ukuran dan tipe bodi, serta warna. Formulir web menerjemahkan beberapa isian ke format fitur tersebut. Harga beli digunakan untuk menghitung potensi untung/rugi; lokasi, tahun pembelian, goresan, dan kondisi mesin belum menjadi fitur langsung model saat ini.

Karena data berasal dari listing Amerika Serikat, hasil prediksi sebaiknya dipakai sebagai demonstrasi perbandingan model, bukan acuan transaksi lokal sebelum model dilatih atau divalidasi dengan data Indonesia.

## Berkas Utama

- `index.html`: halaman beranda, section cerita `#wawasan-pasar`, dan formulir web.
- `style.css`: tampilan serta tata letak responsif.
- `main.js`: navigasi halaman, logika `#wawasan-pasar`, validasi formulir, dan grafik Chart.js.
- `server.py`: API Flask, redirect `/dashboard` -> `/#wawasan-pasar`, dan penghubung ke model.
- `Semua-Project\used-car-price-prediction-bigdata\script\tahap5_prediksi.py`: pemuatan model dan prediksi.
- `Semua-Project\used-car-price-prediction-bigdata\script\tahap6_agregat.py`: pra-agregasi DuckDB dan contoh bawaan `#wawasan-pasar`.
- `Semua-Project\used-car-price-prediction-bigdata\script\tahap7_uji_silang_indonesia.py`: uji eksploratif lintas pasar (Carsome Indonesia).
- `Semua-Project\used-car-price-prediction-bigdata\script\tahap3_training_3model.py`: pelatihan CatBoost, XGBoost, dan LightGBM.

Dokumentasi pipeline machine learning lebih lengkap tersedia di [README proyek model](./Semua-Project/used-car-price-prediction-bigdata/README.md).

## Tim Proyek

Dikembangkan untuk mata kuliah **COMP6678004 Big Data Analytics for Business** di **BINUS University Malang** (Kelas LA20, Kelompok 14):

- **Ferro Aprianto** (2802456246)
- **Valentino Irving** (2802429730)
- **Ruvy Rizqullah Ammar Hidayat** (2802485832)
- **Yosia Gractheo Boimau** (2802396354)
