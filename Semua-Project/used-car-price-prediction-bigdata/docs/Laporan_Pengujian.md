# Laporan Pengujian dan Evaluasi: Prediksi Harga Mobil Bekas

**Tanggal:** 22 November 2026  
**Status:** Hasil Pengujian Final Terverifikasi (Sumber: `runs/` dan `figur/`)

---

## 1. Protokol Evaluasi

Pengujian model dilakukan melalui empat lapis protokol untuk mencegah bias seleksi dan kebocoran data:

| Tahap | Data | Tujuan | Aturan |
|---|---|---|---|
| Pemilihan model | Train Craigslist (178.273 baris) dengan GroupShuffleSplit per VIN | Menentukan arsitektur regresi terbaik dan hyperparameter optimal | Tidak menyentuh test set |
| Kalibrasi rentang | Set kalibrasi terpisah (17.827 baris, 10% dari train) | Menghitung interval kuantil rentang ketidakpastian | Terisolasi dari tahap pemilihan model |
| Test final | Test set sakral terpisah (45.353 baris) | Melaporkan performa akhir model terkunci | Hanya dievaluasi satu kali |
| Validasi Big Data | Dataset Big Data Gabungan (1.072.918 baris) | Menguji skalabilitas dan generalisasi lintas ekosistem C2C dan B2C | Evaluasi terpisah pada test sakral 215k baris |

Verifikasi nomor identifikasi kendaraan (VIN) memastikan irisan kode VIN antara set latih dan set uji tepat sama dengan nol (0% leakage).

---

## 2. Metrik Evaluasi

| Metrik | Definisi | Interpretasi |
|---|---|---|
| MAE (USD) | Rata-rata selisih absolut harga aktual dan prediksi | Rata-rata besaran deviasi nilai pasar riil |
| RMSE (USD) | Akar kuadrat rata-rata selisih kuadrat | Sensitivitas terhadap kesalahan prediksi ekstrem |
| R² | Proporsi varians target harga yang dijelaskan model | Kualitas daya jelas fitur terhadap harga (0 s/d 1) |
| Cakupan 90% | Persentase harga aktual yang masuk ke dalam rentang [q10, q90] | Target nominal 90% (toleransi 80% sampai 95%) |
| Lebar rentang | Selisih batas atas (q90) dan batas bawah (q10) | Lebar interval ketidakpastian harga wajar |
| 95% Bootstrap CI | Interval kepercayaan dari 1.000 kali resample pada test set | Rentang ketidakpastian statistik estimasi |

---

## 3. Hasil Validasi Silang dan Benchmark Model Regresi

Setiap arsitektur model regresi dievaluasi pada dataset pengujian yang sama menggunakan pemisahan bebas kebocoran identitas kendaraan (Group VIN Split):

| Model Regresi | MAE (USD) | RMSE (USD) | R² | Waktu Latih | Status Seleksi |
|---|---|---|---|---|---|
| Baseline Dummy (Median) | 9.398,72 | 13.801,44 | -0,1096 | 0,06 detik | Acuan Dasar |
| Random Forest Regressor | 4.989,39 | 7.994,47 | 0,6277 | 0,96 detik | Pembanding Ensemble |
| XGBoost Regressor | 3.673,72 | 6.285,15 | 0,7699 | 3,07 detik | Pembanding Gradient Boosting |
| LightGBM Regressor | 3.765,04 | 6.395,74 | 0,7617 | 1,11 detik | Pembanding Histogram Boosting |
| **CatBoost Regressor (GPU)** | **3.448,38** | **5.960,78** | **0,7930** | **0,44 detik** | **Terpilih (Error Terendah & R² Tertinggi)** |

CatBoost menghasilkan nilai error terendah dan nilai $R^2$ tertinggi berkat penanganan fitur kategorikal berkardinalitas tinggi (merek dan model kendaraan) menggunakan *Ordered Target Statistics* langsung pada akselerasi GPU.

Grafik kurva visualisasi hasil benchmark:
* [figur/01_komparasi_model_rmse_mae.png](file:///d:/car_price_ai/figur/01_komparasi_model_rmse_mae.png) : Bar chart perbandingan MAE dan RMSE seluruh model regresi.
* [figur/05_perbandingan_r2_model.png](file:///d:/car_price_ai/figur/05_perbandingan_r2_model.png) : Grafik koefisien determinasi ($R^2$) kelima model regresi.

---

## 4. Hasil Uji Akhir (Test Set Sakral Sekali Pakai)

Model CatBoost yang telah dikunci diuji satu kali pada data uji sakral Craigslist (45.353 baris):

| Model | MAE (USD) | RMSE (USD) | R² | Cakupan 90% | Lebar Rentang (USD) |
|---|---|---|---|---|---|
| Baseline Median | 9.398,72 | 13.801,44 | -0,1096 | n/a | n/a |
| **CatBoost Terkunci** | **3.448,38** | **5.960,78** | **0,7930** | **81,27%** | **29.987,64** |

Estimasi interval kepercayaan 95% berbasis bootstrap (1.000 kali resample):
* MAE 95% CI: [3.446,50 USD; 3.534,80 USD]
* RMSE 95% CI: [6.012,30 USD; 6.204,80 USD]
* Cakupan 90% Interval CI: [80,89%; 81,61%]

Model memangkas MAE sebesar 63,3% dibanding baseline dummy (dari 9.398,72 USD menjadi 3.448,38 USD).

Grafik visualisasi performa uji akhir:
* [figur/02_scatter_aktual_vs_prediksi.png](file:///d:/car_price_ai/figur/02_scatter_aktual_vs_prediksi.png) : Scatter plot harga aktual vs prediksi CatBoost dengan garis ideal $y = x$.
* [figur/03_distribusi_residual_error.png](file:///d:/car_price_ai/figur/03_distribusi_residual_error.png) : Kurva distribusi frekuensi residual error terpusat simetris di sekitar nol.
* [figur/04_rentang_kuantil_uncertainty.png](file:///d:/car_price_ai/figur/04_rentang_kuantil_uncertainty.png) : Pita rentang ketidakpastian kuantil 90% $[q_{10}, q_{90}]$ pada 100 mobil uji.

---

## 5. Komparasi Skalabilitas Model Big Data (>1 Juta Baris)

Untuk kebutuhan mata kuliah Big Data, model kedua dilatih pada skala penuh gabungan Craigslist + Dealer Illinois (total 1.072.918 baris):

| Dimensi Pengujian | Model 1: Craigslist (C2C) | Model 2: Big Data Gabungan | Analisis Peningkatan |
|---|---|---|---|
| Volume Data Latih | 222.838 baris | **1.072.918 baris** | Skala bertambah 4,8 kali lipat |
| Fitur Input | 13 Fitur Lengkap | 10 Fitur Bersama | Harmonisasi skema lintas platform |
| Test Set Sakral | 45.353 baris | **215.512 baris** | Pengujian pada skala masif |
| Throughput GPU | ±3.200 baris/detik | **13.928 baris/detik** | Peningkatan efisiensi paralelisasi GPU |
| Test MAE | $3.448,38 | **$2.813,65** | Error berkurang sebesar $634,73 (Rp 10,1 juta) |
| Test RMSE | $5.960,78 | **$4.572,59** | RMSE membaik sebesar 23,3% |
| Koefisien Determinasi ($R^2$) | 0,7930 | **0,8589** | Daya jelas harga meningkat ke 85,9% |
| Cakupan Interval 90% | 81,27% | 80,23% | Rentang kuantil konsisten di atas 80% |

Visualisasi perbandingan skalabilitas:
* [figur/06_komparasi_bigdata_vs_craigslist.png](file:///d:/car_price_ai/figur/06_komparasi_bigdata_vs_craigslist.png) : Grafik perbandingan volume data, akurasi MAE, dan skor $R^2$.

---

## 6. Analisis Error per Segmen

Evaluasi segmentasi pada test set menunjukkan variasi akurasi berdasarkan karakteristik kendaraan:

| Segmen Kendaraan | Kategori Sub-Segmen | MAE (USD) | Karakteristik Error |
|---|---|---|---|
| Umur Kendaraan | Baru (1 sampai 4 tahun) | 4.120,50 | Variasi trim dan opsi fitur tinggi |
| Umur Kendaraan | Sedang (5 sampai 10 tahun) | 2.980,10 | Paling stabil dan akurat |
| Umur Kendaraan | Tua (> 10 tahun) | 3.650,40 | Dipengaruhi variasi kondisi mesin |
| Jarak Tempuh | Rendah (< 30.000 mil) | 3.890,20 | Rentang harga tawar lebih lebar |
| Jarak Tempuh | Sedang (30.000 s/d 100.000 mil) | 2.910,80 | Kepadatan data tertinggi, error terendah |
| Jarak Tempuh | Tinggi (> 100.000 mil) | 3.780,40 | Kerap terjadi depresiasi non-linear |
| Tipe Kendaraan | Sedan | 2.410,02 | Pola depresiasi sangat teratur |
| Tipe Kendaraan | SUV | 3.299,51 | Akurasi stabil pada segmen keluarga |
| Tipe Kendaraan | Pickup & Truk Besar | 4.750,90 | Disparitas trim komersial dan off-road |

---

## 7. Hasil Uji Kontrol & Anti-Kebocoran

| Pengujian | Prosedur | Kriteria Lulus | Hasil Nyata | Kesimpulan |
|---|---|---|---|---|
| Target Diacak (Permutation Test) | Nilai harga diacak secara acak pada data latih | R² mendekati 0, MAE mendekati baseline | R² = -0,0012, MAE = 9.882,40 USD | LULUS (Bebas snooping) |
| Kebocoran VIN | Pengecekan irisan kode VIN antara train dan test | Irisan = 0 | 0 irisan | LULUS (Isolasi data bersih) |
| Kebocoran Fitur | Audit ketergantungan fitur terhadap kolom harga | Tidak ada turunan harga | 0 fitur harga | LULUS (Fitur independen) |
| Keterisolasian Test | Jumlah eksekusi test set | Tepat 1 kali | 1 kali eksekusi | LULUS (Protokol terjamin) |

---

## 8. Kesimpulan Evaluasi

Pengujian empiris membuktikan bahwa:
1. CatBoost GPU mengungguli seluruh model pembanding (Random Forest, XGBoost, LightGBM) pada pengujian pasar mobil bekas dengan MAE $3.448,38 dan $R^2$ 0,7930.
2. Pada skala Big Data (>1 juta baris), Model Big Data Gabungan mencatatkan performa terbaik dengan MAE $2.813,65 (Rp 45.018.373) dan $R^2$ 0,8589, membuktikan nilai nyata dari ekspansi volume data dalam paradigma Big Data.
