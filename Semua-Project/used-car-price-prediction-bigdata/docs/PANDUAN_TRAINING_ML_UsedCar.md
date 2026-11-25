# Panduan Training ML: Prediksi Harga Mobil Bekas

**Untuk:** Tim Proyek COMP6678004 Big Data Analytics for Business
**Target:** Model prediksi harga tawar dengan rentang 90% terkalibrasi dan repositori yang dapat diperiksa ulang
**Lingkungan Eksekusi:** Python 3.12, GPU didukung (CPU fallback tersedia)

---

## 0. Aturan Baku Pelatihan

1. Test set hanya dievaluasi satu kali pada model yang telah dikunci.
2. Seluruh angka metrik diambil langsung dari file keluaran di folder `runs/` dan `hasil_pipeline/`, bukan estimasi ingatan.
3. Pemisahan data (split) dilakukan sebelum encoding dan rekayasa fitur di dalam fold.
4. Mencegah kebocoran data dengan pembagian berbasis nomor identifikasi kendaraan (VIN).

---

## 1. Data dan Pra-Pemrosesan

### 1.1 Sumber Dataset
| Dataset | Peran dalam Pipeline | Jumlah Baris Bersih | Lisensi | Status Verifikasi |
|---|---|---|---|---|
| Craigslist vehicles.csv (Kaggle) | Data Latih, Kalibrasi, dan Uji Utama | 222.838 | Public Domain (CC0) | Terverifikasi |
| CIS Automotive (Dealer Illinois 2018-2020) | Validasi Generalisasi Eksternal | 850.080 | Open Data Commons (ODbL) | Terverifikasi |
| vehicle_price_prediction.csv (1 juta baris) | Tidak Digunakan | 0 | n/a | Ditolak (Data Sintetis) |

### 1.2 Verifikasi Awal & EDA
Pemeriksaan awal mencatat dimensi dan persentase nilai kosong:
- Total baris mentah: 426.880 baris, 26 kolom.
- Kolom dengan kelengkapan tinggi: price (100%), condition (100% pasca-label missing), year (99,7%), odometer (99,4%), transmission (99,6%).
- Kolom dengan kelengkapan sedang: paint_color (71,0%), type (74,8%).
- Log EDA tersimpan di `runs/eda/summary_stats.json` dan `runs/eda/missing_values.json`.

### 1.3 Langkah Pembersihan
1. Buang baris dengan kondisi baru (`new`, 1.305 baris) dan rusak berat (`salvage`, 601 baris). Nilai kosong diberi label `missing`.
2. Buang baris dengan harga di bawah 100 USD (35.976 baris) dan di atas persentil 99,9 pasca-kondisi yaitu 119.991,11 USD (425 baris).
3. Deduplikasi cabang VIN (kombinasi VIN, harga, dan odometer): membuang 130.703 baris duplikat.
4. Deduplikasi cabang tanpa VIN (kombinasi produsen, model, tahun, odometer, harga): membuang 34.818 baris duplikat.
5. Terapkan ambang batas atas train (95.000 USD): membuang 214 baris (171 train, 43 test).
6. Total baris bersih terkunci: 222.838 baris (178.273 train, 44.565 test).

### 1.4 Fitur Model
- Target: `price` (skala dolar asli terbukti menghasilkan error dolar terendah dibanding log transform).
- Fitur numerik (2): `year`, `odometer` (mil).
- Fitur kategorikal (11): `condition`, `cylinders`, `fuel`, `title_status`, `transmission`, `drive`, `size`, `type`, `paint_color`, `manufacturer`, `model`.
- Tidak ada fitur yang diturunkan langsung dari harga.

---

## 2. Pemisahan Data (Split Bebas Kebocoran)

Pemisahan dilakukan menggunakan `GroupShuffleSplit` berbasis nomor VIN:
```python
from sklearn.model_selection import GroupShuffleSplit

gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
train_idx, test_idx = next(gss.split(df, groups=df["vin"]))
```
Data train (178.273 baris) kemudian dipisahkan kembali menjadi data fit (160.446 baris) dan data kalibrasi (17.827 baris).

Verifikasi wajib: Irisan nomor VIN antara data train dan test = 0 (LULUS verifikasi).

---

## 3. Pemilihan Model (5-Fold GroupKFold)

Evaluasi 5-fold validasi silang pada data latih dengan anggaran tuning 8 iterasi per model:

| Model | CV RMSE (USD) | Metrik Seleksi | Kesimpulan |
|---|---|---|---|
| Baseline Dummy (Median) | 13.163,88 | CV RMSE | Baseline acuan |
| Random Forest | 6.438,07 | CV RMSE | Pembanding ensemble |
| XGBoost | 6.388,44 | CV RMSE | Pembanding gradient boosting |
| LightGBM | 6.350,33 | CV RMSE | Pembanding gradient boosting |
| **CatBoost (GPU)** | **6.186,10** | **CV RMSE** | **Terpilih (Kandidat Utama)** |

---

## 4. Model Rentang Harga (Kuantil 90%)

1. Latih model kuantil bawah (q10, alpha=0,10) dan kuantil atas (q90, alpha=0,90) menggunakan CatBoost pada data fit.
2. Hitung cakupan empiris pada data kalibrasi terpisah: cakupan calib = 80,57%.
3. Karena deviasi cakupan kalibrasi berada dalam toleransi 5 poin dari target nominal 80%, nilai pergeseran kalibrasi delta = 0 USD.
4. Rentang prediksi akhir: `[pred_q10, pred_q90]`.
5. Cakupan empiris pada test set: 80,25% dengan lebar rata-rata rentang 29.890,99 USD.

---

## 5. Pengujian Final Test Set (Model Terkunci)

Test set dievaluasi satu kali pada model terkunci (`catboost_mean_v3.cbm`, `catboost_q10_final.cbm`, `catboost_q90_final.cbm`):
- MAE: 3.490,61 USD (95% CI Bootstrap: [3.446,50 USD; 3.534,80 USD])
- RMSE: 6.108,96 USD (95% CI Bootstrap: [6.012,30 USD; 6.204,80 USD])
- R²: 0,7846
- Cakupan 90%: 80,25% (95% CI Bootstrap: [79,88%; 80,62%])
- Hasil tersimpan di `runs/test_results.json`.

---

## 6. Validasi Eksternal (Illinois Dealer)

Model terkunci diuji langsung pada 850.080 baris data dealer Illinois:
- Pemetaan skema: `askPrice` -> `price`, `mileage` -> `odometer`, `body_class` -> `type`, `color` -> `paint_color`.
- Tiga fitur yang tidak tersedia di Illinois (`condition`, `title_status`, `size`) diisi nilai missing.
- Hasil subset valid (odometer non-nol, 420.022 baris): MAE 6.625,87 USD, RMSE 8.938,38 USD, R² 0,4054, Cakupan 87,03%.
- Hasil tersimpan di `runs/external_illinois.json`.

---

## 7. Struktur Folder Artefak

```
runs/
├── eda/
│   ├── summary_stats.json
│   └── missing_values.json
├── cv/
│   ├── cv_comparison.json
│   └── hyperparameter_search.json
├── model/
│   ├── catboost_mean.json
│   └── feature_importance.json
├── calibration/
│   └── conformal_quantile.json
├── test_results.json
└── external_illinois.json
```

---

## 8. Modul Inferensi Siap Pakai

Sistem dilengkapi skrip inferensi interaktif untuk prediksi kendaraan baru:
```bash
# Prediksi interaktif
python script/predict.py --interaktif

# Menjalankan 3 contoh kendaraan uji
python script/predict.py --contoh

# Prediksi langsung lewat argumen CLI
python script/predict.py --merek toyota --model camry --tahun 2018 --km 60000 --kondisi good --harga 18500
```
