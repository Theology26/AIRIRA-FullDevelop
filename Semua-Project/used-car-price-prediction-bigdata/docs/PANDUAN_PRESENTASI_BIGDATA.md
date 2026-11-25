# Panduan Presentasi Proyek Big Data: CarPrice AI

Dokumen ini disusun sebagai panduan berbicara dan penjelasan teknis saat presentasi di depan dosen penguji mata kuliah Big Data.

---

## 1. Narasi Utama Big Data (Konsep 4V)

Saat membuka presentasi, jelaskan bahwa proyek ini menyelesaikan tantangan Big Data riil dengan karakteristik:

1. **Volume (6,12 Juta Baris / 6,81 GB Data Mentah)**:
   * Menggabungkan dua sumber data raksasa: 5.695.015 baris CIS Automotive Illinois (5,36 GB) dan 426.880 baris Craigslist (1,45 GB).
   * Data tidak dapat diproses menggunakan perangkat lunak spreadsheet konvensional (batas Excel 1.048.576 baris) dan menyebabkan *Out-of-Memory* jika dibuka sekaligus di memori RAM tanpa strategi *out-of-core*.
2. **Variety (Data Multi-Platform Heterogen)**:
   * Menyelaraskan dua ekosistem pasar yang berbeda: transaksi perorangan (C2C Craigslist) dan inventori dealer berlisensi (B2C Illinois) melalui standardisasi skema (*schema mapping*).
3. **Veracity (Pembersihan Anomali Masif)**:
   * Mengeliminasi 1,73 juta data anomali odometer nol, memotong outlier harga ekstrem menggunakan kuantil $p_{99,9}$, dan melakukan deduplikasi berbasis nomor VIN unik hingga menyisakan **1.072.918 unit mobil bekas bersih**.
4. **Value (Prediksi Harga & Estimasi Ketidakpastian 90%)**:
   * Menghasilkan estimasi harga pasar wajar dalam USD dan Rupiah serta rentang kuantil $[q_{10}, q_{90}]$ untuk melindungi pembeli dan penjual.

---

## 2. Struktur Modul per Tahap Pipeline (Sangat Mudah Dijelaskan)

Seluruh kode telah dipisahkan per tahapan alur kerja di dalam folder `script/`:

```
script/
├── config.py                         <- Pengaturan jalur, kurs Rp 16.000, konstanta konversi
│
├── tahap1_pembersihan_craigslist.py  <- [ETL] Filter & dedup Craigslist (426k -> 222k Parquet)
├── tahap1_pembersihan_illinois.py    <- [ETL] DuckDB query memproses 5,7M data dealer Illinois
├── tahap1_gabung_bigdata.py          <- [ETL] Harmonisasi & penggabungan -> 1.072.918 baris Parquet
│
├── tahap2_fitur.py                   <- [Feature] Standarisasi 13 fitur Craigslist & 10 fitur Big Data
│
├── tahap3_training_craigslist.py     <- [Training] Latih Model 1 Spesialis (222k baris) di GPU
├── tahap3_training_bigdata.py        <- [Training] Latih Model 2 Big Data (>1 Juta baris) di GPU
│
├── tahap4_evaluasi.py                <- [Evaluation] Uji sacral test set, bootstrap CI & komparasi
└── tahap5_prediksi.py                <- [Inference] CLI demo prediksi interaktif (USD & IDR)
```

---

## 3. Pemisahan Model Resmi

Tersedia dua folder penyimpanan model mandiri di direktori `hasil/`:

* **`hasil/model_craigslist/`**:
  * `catboost_mean.cbm` (Model regresi titik tengah)
  * `catboost_q10.cbm` (Model batas bawah kuantil 10%)
  * `catboost_q90.cbm` (Model batas atas kuantil 90%)
  * `metrik_model.json` (Laporan evaluasi spesifik)
* **`hasil/model_bigdata/`**:
  * `catboost_mean.cbm` (Model Big Data titik tengah)
  * `catboost_q10.cbm` (Model Big Data batas bawah kuantil 10%)
  * `catboost_q90.cbm` (Model Big Data batas atas kuantil 90%)
  * `metrik_model.json` (Laporan evaluasi spesifik)

---

## 4. Tabel Komparasi Dua Model (Poin Utama Slide Presentasi)

| Dimensi Evaluasi | Model 1: Spesialis Craigslist | Model 2: Big Data Skala Penuh | Analisis Pembelajaran |
|---|---|---|---|
| **Volume Data Dilatih** | 222.838 baris | **1.072.918 baris** | Model 2 membuktikan skalabilitas komputasi Big Data |
| **Cakupan Ekosistem** | Peer-to-Peer (C2C) | C2C + Dealer Resmi (B2C) | Model 2 merefleksikan pasar mobil nasional |
| **Jumlah Fitur Input** | 13 Fitur Detail | 10 Fitur Bersama | Trade-off: kedalaman fitur vs volume data |
| **Throughput Komputasi GPU** | ±3.200 baris/detik | **13.928 baris/detik** | Efisiensi paralelisasi GPU RTX pada data masif |
| **Waktu Pelatihan GPU** | 43 detik | 127 detik (2,1 menit) | Sangat cepat berkat representasi Parquet Snappy |
| **Test Set Sakral (Isolasi VIN)** | 45.353 baris | **215.512 baris** | Irisan VIN antar partisi = 0 (Anti-leakage) |
| **Test MAE (USD)** | $3.448,38 | **$2.813,65** | Error menurun tajam pada model Big Data |
| **Test MAE (Rupiah)** | Rp 55.174.118 | **Rp 45.018.373** | Akurasi lebih presisi sebesar Rp 10,1 juta |
| **Koefisien Determinasi ($R^2$)** | 0,7930 (79,3%) | **0,8589 (85,9%)** | Daya jelas harga meningkat 6,6 poin persentase |
| **Cakupan Interval 90%** | 81,27% | 80,23% | Kuantil stabil menangkap ketidakpastian harga |

---

## 5. Cara Menjawab Pertanyaan Dosen Penguji

**Q1: Mengapa fitur kondisi fisik tidak dimasukkan ke Model Big Data?**  
> *"Data dealer Illinois tidak mencatat kondisi fisik secara terbuka karena seluruh mobil inventori dealer dianggap siap jual. Untuk menggabungkan data skala masif tanpa bias data buatan, kami menyelaraskan 10 fitur bersama. Terbukti bahwa peningkatan volume menjadi 1,07 juta baris mampu menutupi ketiadaan 3 fitur tersebut, ditunjukkan oleh naiknya nilai $R^2$ dari 0,79 menjadi 0,86."*

**Q2: Bagaimana Anda memastikan tidak terjadi data leakage (kebocoran data)?**  
> *"Kami menerapkan Group VIN Split. Nomor identifikasi kendaraan (VIN) unik dikelompokkan secara ketat sehingga mobil yang sama tidak akan pernah terbelah antara data latih dan data uji. Uji irisan kode VIN antara set train dan test menghasilkan angka tepat nol."*

**Q3: Kenapa menggunakan CatBoost dibanding XGBoost atau Random Forest?**  
> *"Data mobil memiliki fitur kategorikal berkardinalitas sangat tinggi, terutama pada merek dan tipe model mobil (ribuan varian). CatBoost mengolah fitur kategorikal menggunakan Ordered Target Statistics secara langsung di GPU tanpa perlu melakukan one-hot encoding yang akan meledakkan dimensi matriks memori."*

---

## 6. Perintah Demonstrasi Langsung (Live Demo)

Jalankan perintah ini di terminal saat sesi demonstrasi:

```powershell
# 1. Menampilkan Tabel Komparasi Kedua Model
python script/tahap4_evaluasi.py

# 2. Uji Prediksi Model 1 (Craigslist)
python script/tahap5_prediksi.py --model craigslist --contoh

# 3. Uji Prediksi Model 2 (Big Data)
python script/tahap5_prediksi.py --model bigdata --contoh

# 4. Prediksi Mobil Kustom (Contoh: Honda Civic 2019)
python script/tahap5_prediksi.py --model bigdata --tahun 2019 --pabrikan honda --tipe_mobil civic --odometer 35000 --harga_listing 21000
```
