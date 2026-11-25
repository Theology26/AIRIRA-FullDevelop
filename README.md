# AIRIRA Web — Prediksi Harga Mobil Bekas

AIRIRA adalah aplikasi web untuk memperkirakan harga mobil bekas. Pengguna mengisi informasi kendaraan dan harga beli; aplikasi lalu menampilkan prediksi dari tiga model machine learning, rentang harga, serta perkiraan untung atau rugi terhadap harga beli.

> **Catatan penting:** model saat ini dilatih menggunakan data listing Craigslist Amerika Serikat. Harga Rupiah hanya hasil konversi dari USD dengan kurs tetap Rp16.000 per USD, sehingga belum tervalidasi sebagai harga pasar mobil di Indonesia.

## Model yang Digunakan

Aplikasi membandingkan tiga model regresi:

1. **CatBoost** — menangani fitur kategori secara langsung.
2. **XGBoost** — menggunakan fitur kategori yang diubah menjadi angka.
3. **LightGBM** — menggunakan encoding kategori yang sama dengan XGBoost.

Harga konsensus adalah **median** dari ketiga prediksi. Batas bawah dan atas adalah prediksi terkecil dan terbesar. Rentang ini menunjukkan perbedaan prediksi antar-model, **bukan** interval kepastian statistik CatBoost q10–q90.

Benchmark pada data uji menghasilkan:

| Model | MAE (USD) | R² |
|---|---:|---:|
| CatBoost | 3,526.36 | 0.7821 |
| XGBoost | 3,673.72 | 0.7699 |
| LightGBM | 3,765.04 | 0.7617 |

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

- `index.html` — halaman dan formulir web.
- `style.css` — tampilan serta tata letak responsif.
- `main.js` — navigasi halaman, validasi formulir, dan tampilan hasil.
- `server.py` — API Flask dan penghubung ke model.
- `Semua-Project\used-car-price-prediction-bigdata\script\tahap5_prediksi.py` — pemuatan model dan prediksi.
- `Semua-Project\used-car-price-prediction-bigdata\script\tahap3_training_3model.py` — pelatihan CatBoost, XGBoost, dan LightGBM.

Dokumentasi pipeline machine learning lebih lengkap tersedia di [README proyek model](./Semua-Project/used-car-price-prediction-bigdata/README.md).
