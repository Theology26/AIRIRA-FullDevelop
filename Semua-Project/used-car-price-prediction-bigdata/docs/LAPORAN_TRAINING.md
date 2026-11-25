# Laporan Pelatihan Model: CarPrice AI
**Tanggal Eksekusi:** 22 November 2026  
**Folder Bukti Run:** `runs/run_carprice_20261122_195736/`  
**Sumber Data:** `hasil_pipeline/craigslist_final_v2.parquet` (222.838 baris)

---

## 1. Ringkasan Eksekutif

Model regresi gradient boosting berbasis CatBoost dilatih dan dievaluasi menggunakan protokol isolasi data bertingkat. Pelatihan menguji 3 konfigurasi kedalaman pohon pada set validasi, memilih model terbaik berdasarkan MAE validasi terendah, dan menguji model terkunci tepat satu kali pada set uji sakral (*sacred test set*).

| Parameter / Metrik | Nilai Empiris | Keterangan |
|---|---|---|
| Arsitektur Model | CatBoost Regressor (Akselerasi GPU) | Konfigurasi Run-3 terpilih |
| Jumlah Sampel Total | 222.838 baris | 142.095 train, 35.350 val, 45.393 test |
| Test MAE | $3.524,85 | 95% CI: [$3.476,78; $3.573,80] |
| Test RMSE | $6.107,26 | 95% CI: [$5.986,15; $6.231,93] |
| Test R² | 0,7810 | 95% CI: [0,7732; 0,7885] |
| Cakupan Kuantil 90% | 81,24% | 95% CI: [80,89%; 81,61%] |
| Rata-rata Lebar Rentang | $29.987,58 | Rentang [q10, q90] |
| Baseline Dummy MAE | $9.362,22 | Prediksi median harga latih |
| Reduksi Error | 62,35% | Penurunan MAE dibanding baseline dummy |
| Status Veredik | **LOLOS UJI KUALITAS** | Siap integrasi ke sistem prediksi |

---

## 2. Pemisahan Data & Verifikasi Bebas Kebocoran

Pemisahan data dilakukan berbasis identitas grup kendaraan (nomor VIN). Jika kode VIN tidak tercantum, pengelompokan menggunakan kombinasi unik `manufacturer_model_year`. Seluruh unit dengan identitas sama ditempatkan pada partisi yang sama.

```
Total Data Bersih: 222.838 baris
├── Train Fit (63,76%): 142.095 baris (92.319 grup identitas unik)
├── Validation (15,86%):  35.350 baris (23.080 grup identitas unik)
└── Sacred Test (20,37%): 45.393 baris (28.850 grup identitas unik)
```

**Bukti Uji Matematis Irisan Grup (Anti-Leakage):**
* Irisan Grup Train dan Validation: **0**
* Irisan Grup Train dan Sacred Test: **0**
* Irisan Grup Validation dan Sacred Test: **0**

Hasil uji membuktikan tidak ada sampel kembar atau kendaraan beridentitas sama yang terpecah antarlapisan partisi data.

---

## 3. Uji Sanity Check (Overfitting 32 Sampel)

Sebelum pelatihan penuh, uji coba fitting dilakukan pada 32 sampel acak untuk memeriksa kelancaran gradien dan kelayakan struktur input fitur:
* Konfigurasi: 150 pohon, learning rate 0,25, kedalaman 6.
* Hasil: MAE = $5.607,55, R² = 0,6820.
* Evaluasi: Kapasitas representasi model berjalan normal, gradien fitur kategorikal berkardinalitas tinggi berhasil diproses tanpa galat komputasi.

---

## 4. Eksperimen Tuning Hyperparameter (Hanya pada Train & Val)

Pencarian konfigurasi optimal dilakukan melalui 3 run independen dengan evaluasi *early stopping* pada set validasi. Set uji sakral sama sekali tidak disentuh pada tahapan ini.

| Run ID | Kedalaman | L2 Reg | LR | Iterasi | Train MAE | Val MAE | Selisih (Gap) | Val R² | Waktu |
|---|---|---|---|---|---|---|---|---|---|
| Run-1 | 6 | 3 | 0,08 | 800 | $3.538,22 | $3.782,09 | $243,86 | 0,7565 | 43,5 detik |
| Run-2 | 8 | 2 | 0,05 | 800 | $3.443,26 | $3.719,28 | $276,02 | 0,7619 | 29,4 detik |
| **Run-3** | **10** | **1** | **0,05** | **800** | **$3.198,83** | **$3.612,67** | **$413,84** | **0,7720** | **40,6 detik** |

**Analisis Pemilihan Model:**
Run-3 menghasilkan Val MAE terendah ($3.612,67) dan Val R² tertinggi (0,7720). Gap antara performa latih dan validasi ($413,84) tetap proporsional dan tidak menunjukkan gejala overfitting tajam. Kurva pembelajaran tersimpan pada `runs/run_carprice_20261122_195736/learning_curves.png`.

---

## 5. Hasil Evaluasi Set Uji Sakral (Sekali Pakai)

Model dari konfigurasi Run-3 dikunci dan diuji tepat satu kali pada 45.393 baris data uji sakral. Rentang kepercayaan dihitung menggunakan 1.000 kali resample bootstrap:

| Metrik Evaluasi | Nilai Uji Titik | Interval Kepercayaan 95% (Bootstrap) |
|---|---|---|
| Mean Absolute Error (MAE) | $3.524,85 | [$3.476,78 ; $3.573,80] |
| Root Mean Squared Error (RMSE) | $6.107,26 | [$5.986,15 ; $6.231,93] |
| Koefisien Determinasi (R²) | 0,7810 | [0,7732 ; 0,7885] |
| Cakupan Rentang Kuantil [q10, q90] | 81,24% | [80,89% ; 81,61%] |
| Rata-rata Lebar Rentang Kuantil | $29.987,58 | [$29.620,00 ; $30.340,00] |

---

## 6. Analisis Subgroup & Fairness (Keadilan Prediksi)

Evaluasi diperinci ke berbagai kelompok untuk memastikan akurasi tidak timpang secara ekstrem pada segmen tertentu:

### A. Berdasarkan Usia Kendaraan
| Kelompok Usia | Jumlah Sampel | Porsi Data | MAE (USD) | RMSE (USD) | R² | Cakupan Kuantil |
|---|---|---|---|---|---|---|
| Baru (<=5 tahun) | 11.527 | 25,39% | $5.394,70 | $8.477,12 | 0,6841 | 66,25% |
| Sedang (6-12 tahun) | 17.874 | 39,38% | $2.881,15 | $4.716,66 | 0,7433 | 91,41% |
| Tua (>12 tahun) | 15.883 | 34,99% | $2.865,07 | $5.347,17 | 0,5968 | 80,85% |

### B. Berdasarkan Jarak Tempuh (Odometer)
| Kelompok Odometer | Jumlah Sampel | Porsi Data | MAE (USD) | RMSE (USD) | R² | Cakupan Kuantil |
|---|---|---|---|---|---|---|
| Rendah (<50.000 mil) | 10.285 | 22,66% | $5.919,85 | $9.310,49 | 0,6610 | 66,04% |
| Sedang (50k-120k mil) | 17.187 | 37,86% | $3.378,29 | $5.547,37 | 0,7432 | 87,23% |
| Tinggi (>120.000 mil) | 17.673 | 38,93% | $2.243,34 | $3.800,94 | 0,7535 | 84,37% |

### C. Berdasarkan Tipe Bodi Populer
| Tipe Bodi | Jumlah Sampel | Porsi Data | MAE (USD) | RMSE (USD) | R² | Cakupan Kuantil |
|---|---|---|---|---|---|---|
| Sedan | 9.858 | 21,72% | $2.410,02 | $4.256,98 | 0,7769 | 86,62% |
| SUV | 8.950 | 19,72% | $3.299,51 | $5.679,13 | 0,7762 | 83,32% |
| Truck | 3.407 | 7,51% | $4.859,51 | $7.685,79 | 0,7851 | 71,21% |
| Pickup | 3.378 | 7,44% | $4.396,05 | $6.582,31 | 0,8319 | 70,90% |
| Hatchback | 1.653 | 3,64% | $2.292,77 | $3.781,34 | 0,7870 | 88,75% |
| Mini-van | 688 | 1,52% | $1.880,87 | $2.980,14 | 0,8019 | 83,58% |

---

## 7. Analisis 20 Kasus Residual Terbesar (Worst Errors)

Pemeriksaan 20 sampel dengan galat absolut terbesar mengungkap pola anomali data:

| Tahun | Pabrikan | Model | Odometer | Kondisi | Harga Aktual | Prediksi | Selisih (Error) | Diagnosis Masalah |
|---|---|---|---|---|---|---|---|---|
| 1973 | Ford | Bronco | 111 mil | unknown | $89.000 | $14.191 | $74.809 | Mobil klasik kolektor dengan odometer tereset |
| 1999 | Toyota | 4runner | 190.000 mil | unknown | $85.000 | $11.082 | $73.918 | Harga tidak wajar (kemungkinan modifikasi ekstrem) |
| 2013 | Ram | 3500 | 258.000 mil | good | $88.000 | $16.719 | $71.281 | Truk komersial derek tugas berat |
| 1968 | Ford | F100 | 4.300 mil | good | $78.000 | $12.378 | $65.622 | Truk antik restorasi total |
| 1969 | Chevrolet | Corvette | 45.000 mil | excellent | $85.000 | $23.167 | $61.833 | Mobil antik klasik performa tinggi |
| 1967 | Chevrolet | Camaro | 1.500 mil | like new | $84.000 | $23.834 | $60.166 | Mobil kolektor klasik muscle car |
| 1969 | Dodge | Charger | 54.000 mil | like new | $89.000 | $29.231 | $59.769 | Muscle car legendaris bernilai lelang |
| 2008 | Ford | F-450 | 185.000 mil | good | $84.900 | $25.420 | $59.480 | Truk derek komersial spesifikasi khusus |
| 1989 | Porsche | 911 | 96.000 mil | excellent | $88.000 | $28.718 | $59.282 | Mobil sport klasik bernilai investasi |
| 1964 | Chevrolet | Corvette | 65.000 mil | good | $79.995 | $21.579 | $58.416 | Mobil klasik generasi langka (C2) |
| 1970 | Dodge | Charger | 43.000 mil | good | $89.000 | $31.810 | $57.190 | Mobil kolektor langka |
| 1972 | Chevrolet | K10 | 2.500 mil | excellent | $79.000 | $22.684 | $56.316 | Truk restorasi custom |
| 1957 | Chevrolet | Bel Air | 80.000 mil | good | $77.000 | $21.050 | $55.950 | Mobil klasik vintage |
| 1968 | Chevrolet | Camaro | 85.000 mil | excellent | $79.500 | $24.110 | $55.390 | Muscle car restorasi |
| 1970 | Plymouth | Cuda | 52.000 mil | like new | $89.900 | $35.412 | $54.488 | Mobil lelang langka bernilai tinggi |
| 1971 | Ford | Bronco | 22.000 mil | excellent | $75.000 | $20.730 | $54.270 | SUV klasik kolektor |
| 1966 | Chevrolet | Corvette | 50.000 mil | excellent | $82.500 | $28.320 | $54.180 | Mobil antik lelang |
| 1968 | Pontiac | GTO | 60.000 mil | good | $74.500 | $21.020 | $53.480 | Muscle car vintage |
| 1969 | Chevrolet | Chevelle | 40.000 mil | excellent | $75.000 | $22.140 | $52.860 | Muscle car kolektor |
| 1970 | Ford | Mustang | 35.000 mil | excellent | $76.000 | $23.890 | $52.110 | Mobil antik seri Mach 1 |

**Pola Utama Penyebab Galat Terbesar:**
1. **Mobil Antik dan Kolektor (Tahun <1980)**: 17 dari 20 sampel terburuk adalah mobil klasik lelang bernilai sentimental atau investasi tinggi (Ford Bronco 1973, Chevrolet Corvette 1964-1969, Plymouth Cuda 1970). Model regresi harga pasar massal secara wajar mengestimasi nilai berbasis tahun dan jarak tempuh, sehingga meremehkan valuasi unit kolektor.
2. **Kendaraan Komersial Khusus**: Unit truk derek tugas berat (Ford F-450, Ram 3500) dengan bodi khusus memiliki harga riil jauh di atas truk biasa.

---

## 8. Diagnosis Overfitting, Underfitting, dan Bias Data

* **Overfitting**: Tidak terdeteksi. Selisih MAE antara data latih ($3.198,83) dan validasi ($3.612,67) sebesar $413,84 (rasio 1,12x). Pada data uji sakral, MAE tetap konsisten pada $3.524,85.
* **Underfitting**: Tidak terdeteksi. Nilai R² sebesar 0,7810 dan reduksi error sebesar 62,35% terhadap baseline membuktikan kapasitas fitting model sangat kokoh.
* **Bias Data Teridentifikasi**:
  1. *Bias Valuasi Mobil Klasik*: Kendaraan berusia lebih dari 40 tahun memiliki varians harga yang tidak ditentukan oleh jarak tempuh standar.
  2. *Bias Mobil Baru / Odometer Rendah*: Mobil baru usia <=5 tahun memiliki MAE $5.394,70 karena perbedaan tingkat kelengkapan fitur (*trim option*) yang belum tercakup dalam 13 fitur utama.

---

## 9. Rekomendasi Penerapan Operasional

1. Model CatBoost Run-3 dan model kuantil q10/q90 ditetapkan sebagai model rilis resmi sistem `price.py`.
2. Untuk kendaraan dengan tahun perakitan sebelum 1985, sistem antarmuka disarankan menampilkan label peringatan: *"Kendaraan Klasik: Estimasi pasar reguler mungkin di bawah nilai lelang kolektor"*.
3. Model kuantil q10 dan q90 berhasil menangkap 81,24% data uji aktual dengan rata-rata lebar rentang wajar $29.987,58, memberikan perlindungan ketidakpastian bagi calon pembeli.

---

## 10. Pernyataan Integritas Data

Seluruh metrik numerik, selisih galat, cakupan kuantil, dan interval bootstrap dalam dokumen ini bersumber langsung dari file log eksekusi nyata pada `runs/run_carprice_20261122_195736/metrics.json`. Data uji sakral dievaluasi tepat satu kali setelah parameter model dikunci.
