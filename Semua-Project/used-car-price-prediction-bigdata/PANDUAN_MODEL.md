# PANDUAN_MODEL.md

Panduan alur pelatihan dan evaluasi model harga mobil bekas untuk Kelompok 14. Semua penjelasan di dokumen ini memakai contoh dan nomor baris dari `Latih_Model_Setara.py` (1.752 baris) dan cocok dengan komentar di `Latih_Model_setara.ipynb`. Setiap angka hasil di sini berasal dari `hasil/hasil_final.json` run final 16 Desember 2026 (15:20:21+07:00, durasi 581 detik, mode `full`) dan diverifikasi ulang oleh `g5_report.py` (315 pemeriksaan, 0 gagal).

## Daftar istilah (dijelaskan sekali di sini)

| Istilah | Arti |
| :---- | :---- |
| VIN | Nomor rangka unik kendaraan; dipakai sebagai kunci pengelompokan agar iklan ganda tidak bocor antar split |
| MAE / RMSE | Rata-rata selisih absolut / akar rata-rata kuadrat selisih prediksi terhadap nilai asli, dalam USD; makin kecil makin baik |
| R² | Seberapa besar variasi harga yang dijelaskan model (1 = sempurna, 0 = sama dengan rata-rata) |
| MdAPE | Median dari selisih absolut dalam persen; tahan outlier karena pakai median, bukan rata-rata |
| MBE | Mean Bias Error: rata-rata (prediksi − aktual); negatif = model cenderung melemahkan harga |
| Target encoding | Mengganti kategori (mis. merek) dengan rata-rata harga kategori itu; di sini dihaluskan (smoothing 20) dan dihitung out-of-fold agar tidak bocor |
| OOF (out-of-fold) | Nilai fitur untuk baris validasi dihitung dari model/fold lain, bukan dari baris itu sendiri, supaya harga baris itu tidak ikut "mengajarkan" fiturnya |
| One-hot | Mengubah kategori menjadi kolom 0/1 per nilai kategori |
| Early stopping | Berhenti menambah pohon ketika skor validation tidak membaik selama 50 putaran (patience), untuk mencegah overfitting |
| Seed (random state) | Angka awal pembangkit acak; seed 42 membuat hasil bisa diulang identik |
| Quantile regression | Model yang memprediksi kuantil harga, bukan rata-rata; α = 0.10 menghasilkan batas bawah (q10), α = 0.90 batas atas (q90) |
| Cakupan | Persentase harga asli yang jatuh di dalam rentang [q10, q90]; target nominal 80% |
| Pinball loss | Kerugian khusus untuk prediksi kuantil; semakin kecil semakin baik |
| Kalibrasi rentang | Geser ekor [q10, q90] berdasar cakupan di irisan kalibrasi (bukan test), bila menyimpang >5 poin dari 80% |
| Overfitting | Model hafal data latih sehingga jelek di data uji: ciri-cirinya dijelaskan di bagian 6 |
| Kebocoran (leakage) | Informasi dari data uji/validasi ikut memengaruhi pelatihan; dicegah lewat split per VIN dan encoding OOF |
| Post-hoc | Analisis yang dijalankan SETELAH angka protokol dikunci (ablation `shared`, diagnostik CIS); tidak mengubah hasil utama |
| `FEATURE_SET` | Argumen mode script: `full` (protokol utama, 77 kolom) atau `shared` (ablation post-hoc, hanya 10 fitur bersama) |

## 1. Gambaran alur

```text
data mentah (vehicles2.csv 426.880 baris; CIS 5.695.015 baris)
        |
        v
pembersihan Craigslist bertahap [bagian 3]:
   426.880 -> 424.974 (buang kondisi new/salvage)
           -> 388.998 (harga >= $100)
           -> 388.573 (kap p999 $119.991,11)
           -> 223.052 (dedup dua cabang)
           -> 222.838 (kap $95.000)
        |
        v
split per VIN (GroupShuffleSplit, seed 42) [bagian 4]:
   latih 178.273 = fit 160.581 (fit_model 129.389 + kalibrasi 31.192)
                + val 17.692
   test 44.565, iris grup = 0
        |
        v
encoding seragam (hanya dari data fit) [bagian 5]:
   median imputasi -> fitur turunan -> target encoding OOF 5-fold
   -> frequency -> one-hot -> satu matriks 77 kolom untuk keempat model
        |
        v
tuning: 8 trial acak per algoritma (XGB, CB, LGBM, RF), seed 42,
   early stopping 50, maks 1.500 pohon; val RMSE terendah menang [bagian 6]
        |
        v
model rata-rata (mean): CatBoost, XGBoost, LightGBM, RandomForest
model rentang: q10 dan q90 per boosting dgn parameter terbaik [bagian 7]
        |
        v
kalibrasi rentang di irisan 31.192 baris (ambang 5 poin) [bagian 8]
        |
        v
evaluasi uji sekali di test 44.565 baris: 13 metrik + kuantil [bagian 9]
        |
        v
validasi CIS eksternal: 850.080 baris, model terkunci [bagian 10]
        |
        v
diagnostik post-hoc: sebaran harga, missing, MBE desil/tahun,
   subset kosakata -> diagnostik_cis.json / diagnostik_full.json
        |
        uji lintas pasar Carsome: 609 listing -> 60 terpetakan [bagian 11]
        |
        v
simpan hasil: hasil/hasil_final.json (+ salinan run, mode shared) [bagian 12]
```

Dua data tidak pernah dicampur: CIS hanya masuk di bagian 10 sebagai evaluasi eksternal, tidak pernah masuk split maupun pelatihan. Mode `shared` (argumen kedua run) hanya mengganti daftar fitur menjadi 10 kolom bersama; angkanya dilaporkan terpisah sebagai ablation post-hoc.

## 2. Penjelasan setiap fungsi

Semua fungsi di `Latih_Model_Setara.py`, urut kemunculan.

**`bersihkan_craigslist(data)` (baris 149)**
Input: DataFrame mentah `vehicles2.csv`. Output: DataFrame bersih. Buang baris `condition` = new/salvage, lalu harga di bawah `cfg.HARGA_MIN` ($100), kap p999 ($119.991,11), dedup dua cabang (ber-VIN: dedup per (VIN, price, odometer); tanpa-VIN: per (manufacturer, model, year, odometer, price)), dan kap akhir $95.000. Tidak ada filter tahun atau odometer (perbaikan B5).

**`buat_grup_vin(data)` (baris 210)**
Input: DataFrame dengan kolom VIN/manufacturer/model/year. Output: array string kunci grup per baris. Pakai VIN bila ada; iklan tanpa VIN memakai cadangan `merek_model_tahun`. Kunci ini yang dijaga tidak bocor antar split.

**`normalisasi_teks(nilai)` (baris 284)**
Input: satu nilai kategori. Output: string huruf kecil, atau `"missing"` bila NA/kosong/tak baku. Menyeragamkan kategori sebelum encoding.

**`hitung_median_fit(data_fit, kolom)` (baris 291)**
Input: data fit dan daftar kolom numerik. Output: dict median per kolom. Median hanya dihitung dari data fit; nilai inilah yang dipakai mengimputasi partition lain (anti kebocoran).

**`susun_fitur(data, median_train)` (baris 300)**
Input: DataFrame partition mana pun + median dari fit. Output: DataFrame fitur mode berjalan (`full` 13 kolom sumber, `shared` 10 kolom bersama), kategori ternormalisasi, numerik terimputasi. Kolom yang hilang (condition, title_status, size di data CIS/Carsome) otomatis diisi "missing"/median.

**`tambah_fitur_turunan(X)` (baris 321)**
Input: DataFrame fitur. Output: DataFrame + `vehicle_age` (2026 − year), `log_odometer` (log(1+odo)), `miles_per_year` (odo / umur, pembagi minimal 1), `brand_model` (gabung merek+model). Fitur turunan ini dipakai keempat model secara identik.

**`fit_preprocessor(X_fit, y_fit, grup_data, smooth=20.0, n_splits=5)` (baris 335)**
Input: fit, target fit, kunci grup fit. Output: matriks numpy (77 kolom di mode `full`) + dict `artifacts` (peta encoding). Isi: 5 kolom numerik (2 asli + 3 turunan), target encoding OOF 5-fold + frequency untuk manufacturer/model/brand_model (6 kolom), sisanya one-hot. Karena OOF, harga baris validasi tidak pernah dipakai menghitung encoding baris itu sendiri.

**`transform_preprocessor(X, artifacts)` (baris 398)**
Input: partition lain + artefak dari fit. Output: matriks dengan kolom dan urutan identik. Hanya memakai peta dari data fit; kategori baru di luar vocab diabaikan (dianggap tak ada).

**`acak_parameter(ruang, rng)` (baris 497)**
Input: ruang parameter satu model + RandomState. Output: dict satu konfigurasi acak. Mendukung tipe `int`, `logint`, `log`, `unif`; nilai acak dihasilkan RNG berseed sehingga urutan trial sama di setiap run.

**`buat_model(nama, params, tujuan="mean", alpha=None)` (baris 511)**
Input: nama model, parameter, tujuan (`mean`/`quantile`), alpha. Output: estimator CatBoost/XGBoost/LightGBM/RandomForest siap latih. Batas pohon 1.500 dan early stopping 50 berlaku untuk semua; loss quantile dipilih sesuai pustaka (`Quantile:alpha=`, `reg:quantileerror`, `objective="quantile"`).

**`latih_model(nama, model, X, y, Xv, yv)` (baris 550)**
Input: model + data latih + data validasi. Output: model terlatih. Cara pasang early stopping berbeda per pustaka (callback LightGBM, `eval_set` XGBoost, `use_best_model` CatBoost); parameternya sama.

**`jumlah_pohon(nama, model)` (baris 612)**
Input: model terlatih. Output: jumlah pohon efektif setelah early stopping. Atribut berbeda per pustaka (`best_iteration`, `tree_count_`, `best_iteration_`).

**`metrik_regresi(y_true, y_pred, n_features=None)` (baris 660)**
Input: nilai asli, prediksi, jumlah fitur. Output: dict 13 metrik (mae, rmse, medae, r2, adj_r2, mape, mdape, smape, rmsle, p95, within_15, within_20, mbe) yang sudah dibulatkan sesuai format laporan.

**`metrik_kuantil(y_true, pred_q10, pred_q90)` (baris 718)**
Input: nilai asli, prediksi q10 dan q90. Output: dict cakupan (%), lebar rata-rata (USD), pinball q10, pinball q90. Bila q10 > q90 karena anomali, keduanya ditukar dulu (`np.minimum`/`np.maximum`).

**`interval_terkalibrasi(nama, q10, q90)` (baris 788)**
Input: nama model + prediksi q10/q90 di irisan kalibrasi. Output: keputusan `terapkan`/`tidak_diterapkan` dan delta ekor. Hanya XGBoost yang menyimpang >5 poin (−7,69) sehingga kalibrasinya diterapkan; keputusan disimpan di JSON `evaluasi_kalibrasi`.

**`petakan_transmisi/petakan_fuel/petakan_tipe/petakan_silinder/petakan_drive/petakan_warna` (baris 1018–1084)**
Input: satu nilai kolom mentah CIS. Output: kategori setara kamus Craigslist (`manual`/`automatic`, `gas`/`diesel`/..., `suv`/`sedan`/..., `4 cylinders` dst., `4wd`/`fwd`/`rwd`, warna daftar pendek). Fungsi pemetaan inline supaya script berjalan mandiri tanpa notebook.

**`ringkas_harga(nilai)` (baris 1161)** dan **`normalisasi_vektor(seri)` (baris 1199)**
Helper diagnostik post-hoc: memecah string harga mentah (mis. `17,788`) menjadi dict (median, mean, kuartil, IQR) dan menormalkan vektor fitur untuk perbandingan sebaran. Dipakai blok In[13] yang menulis `diagnostik_cis.json` (mode `full`) dan `diagnostik_full.json`.

**`parse_km_indonesia(nilai)` (baris 1347)**
Input: string kilometer Indonesia (mis. `10.508`). Output: angka km atau NaN; titik ribuan diparse sebagai pemisah ribuan.

**`normalisasi_nama_merek(teks)` / `ekstrak_model_dasar(brand, car_name, vocab_ge30)` (baris 1367 / 1371)**
Menyeragamkan nama mobil Carsome ke kosakata `brand_model` data latih; kandidat model wajib punya ≥30 baris di data latih (aturan tahap 7) agar pemetaan berarti.

**`paket_metrik_carsome(yt_rp, yp_rp, q10_rp, q90_rp, q10c_rp, q90c_rp)` (baris 1388)**
Input: aktual dan prediksi dalam Rupiah (+ rentang mentah/terkalibrasi). Output: rasio prediksi/aktual, MdAPE, within-20%, cakupan rentang — dipakai per model per varian A/B.

**`label_tahun(y)` (baris 1564)**
Input: satu tahun. Output: pita `<=2009`, `2010-2015`, `2016-2026`, `>2026`, atau `tanpa tahun`. Dipakai analisis segmen di bagian 12.

## 3. Penjelasan blok kode per bagian

**Bagian 1. Setup (mulai baris 46).** Membaca `config.py`, menyetel `SEED = cfg.RANDOM_STATE` (42), membaca argumen mode `FEATURE_SET` (`full`/`shared`, baris 94–97), dan mencetak ringkasan protokol. Mode `shared` menyaring daftar fitur menjadi 10 kolom bersama (baris 99–107).

**Bagian 2. Load data (mulai baris 120).** `pd.read_csv(..., usecols=...)` membaca hanya kolom yang dipakai dari `vehicles2.csv`, sehingga file besar tidak perlu termuat seluruhnya.

**Bagian 3. Clean (mulai baris 136).** Urutan pembersihan penting untuk angka: (1) buang new/salvage → 424.974, (2) `price >= $100` → 388.998, (3) kap p999 → 388.573, (4) dedup dua cabang → 223.052, (5) kap $95.000 → 222.838 (JSON `langkah_bersih`). Tidak ada filter tahun/odometer; itu perbaikan B5.

**Bagian 4. Split, validation carve, calibration carve, price cap (mulai baris 195).** `GroupShuffleSplit(test_size=0.2, random_state=42)` memisahkan test 20% per grup VIN (44.565), lalu `val_size=0.1` memecah sisi latih menjadi fit/val; dari grup fit dipotong irisan kalibrasi 20% (31.192 baris) yang **tidak pernah dipakai fitting**. Asersi `irisan == 0` menggagalkan run bila ada grup VIN silang. Kap $95.000 dipasang setelah dedup: 223.052 → 222.838.

**Bagian 5. Features (mulai baris 273).** `hitung_median_fit` → `susun_fitur` untuk ketiga partition → `fit_preprocessor` di data fit saja → `transform_preprocessor` untuk partition lain. Cetak akhir memastikan matriks berbentuk `(baris, 77)` dan keempat model memakai matriks identik (perbaikan B3; CatBoost tidak memakai kategori mentah).

**Bagian 6. Tuning (mulai baris 451).** `RUANG_PARAMETER` mendefinisikan ruang acak per algoritma. Untuk tiap model (termasuk RandomForest): `rng` di-reset ke seed 42, lalu 8 trial `acak_parameter` → `buat_model` → `latih_model` → RMSE di validation. Trial terbaik disimpan sebagai `parameter_terbaik` dan daftar lengkap per trial di JSON `tuning`. Tidak ada parameter yang ditulis tangan (perbaikan B2).

**Bagian 7. Final models (mulai baris 598).** Model mean terbaik dari tuning dipakai ulang (bukan dilatih ulang). Untuk ketiga boosting, dua model quantile (α 0.10 dan 0.90) dilatih dengan parameter terbaik algoritma itu, seed dan early stopping sama. Jumlah pohon tiap model masuk JSON `evaluasi_test.*.pohon` (perbaikan B4).

**Bagian 8. Calibration set (mulai baris 643).** Prediksi q10/q90 di irisan kalibrasi 31.192 baris → cakupan vs target 80% → `interval_terkalibrasi`. XGBoost: 72,31% (deviasi −7,69 poin) → diterapkan (test naik 72,16% → 79,82%); CatBoost −4,42 poin → tidak diterapkan. Keputusan dan alasan tersimpan di JSON `evaluasi_kalibrasi`.

**Bagian 9. Test evaluation (mulai baris 795).** Sekali saja lewat test: prediksi mean + q10 + q90 → `metrik_regresi` dan `metrik_kuantil` → `hasil_test` + tabel tercetak. Test tidak dipakai memilih apa pun.

**Bagian 10. CIS external validation (mulai baris 831).** DuckDB membaca file CIS (sekitar 5 GB) out-of-core. SQL di blok In[11] (mulai baris 840) berurutan: `dasar`, `vin_campuran` (VIN dengan status isNew campuran dibuang; perbaikan B6), `filter_harga` ($100 ≤ askPrice ≤ $95.000, sebelum dedup), `satu_vin` (`ROW_NUMBER` total-order — membuat hasil identik antar eksekusi), akhirnya `urut = 1` → tepat 850.080 baris. Setelah SQL: mileage ≤ 0 → NaN, pemetaan kolom `petakan_*`, lalu `susun_fitur` + `transform_preprocessor` memakai artefak yang sama. Model tidak disentuh: tidak ada latih ulang.

**Bagian 10b. Diagnostik post-hoc (blok In[13, mulai baris 1121]).** Menghitung sebaran harga fit vs CIS (`ringkas_harga`, `normalisasi_vektor`), missing per kolom, MBE per desil harga dan per pita tahun, plus subset kosakata merek/model. Menulis `diagnostik_cis.json` (identik byte dengan `diagnostik_shared1.json`) dan `diagnostik_full.json`. Status post-hoc: tidak mengubah model atau angka protokol.

**Bagian 11. Carsome cross-market probe (mulai baris 1331).** Memuat 609 listing Indonesia (`dataset/used_car.csv`), memetakan nama ke kosakata `brand_model` (≥30 baris), menghitung metrik dalam Rupiah (kurs tetap 16.000/USD) untuk dua varian tahun (A apa adanya, B +3 tahun). Hasil: 60 baris terpetakan (9,85%) masuk JSON `evaluasi_carsome`. Eksploratif, tidak dipakai tuning.

**Bagian 12. Final results (mulai baris 1510).** Baseline rata-rata = `np.mean(y_fit)` ($15.209,94) dievaluasi di test dan CIS. `analisis_fitur`: pangsa importance 10 fitur teratas per model. `analisis_segmen`: MAE dan MdAPE per pita harga dan pita tahun. Payload JSON lengkap ditulis ke `hasil/hasil_final.json`.

## 4. Cara kerja model

**Gradient boosting.** Membangun pohon secara berurutan: pohon pertama menebak harga, pohon berikutnya melatih sisa kesalahan (residual) pohon sebelumnya, hingga batas 1.500 pohon atau early stopping. Kombinasi banyak pohon dangkal menangkap pola non-linear (umur, jarak tempuh, merek) tanpa butuh normalisasi fitur.

**CatBoost.** Pustaka yang menangani kategori sendiri dan punya `random_strength`. Di protokol ini CatBoost **tidak** memakai kategori mentah: ia menerima matriks 77 kolom yang sama seperti model lain (perbaikan B3). Konfigurasi menang: depth 9, learning rate 0,07150664592404099, L2 3,2676417657817622, random strength 5,924145688620425 (JSON `tuning.CatBoost.parameter_terbaik`).

**XGBoost.** Pustaka dengan regularisasi bawaan (`min_child_weight`, `reg_lambda`), dijalankan CPU (`device="cpu"`, `tree_method="hist"`). Konfigurasi menang: max depth 10, learning rate 0,0554840098004973, min child weight 7,348118405270449, lambda 1,5930522616241019, subsample 0,8832290311184181, colsample 0,608233797718321.

**LightGBM.** Pustaka leaf-wise (`num_leaves`) + histogram gradient, paling cepat per pohon. Konfigurasi menang: max depth 10, leaves 31, learning rate 0,06458653672756898, min child samples 7, lambda 0,10994335574766201, subsample 0,9879639408647978, colsample 0,9329770563201687.

**Random Forest (comparison model).** Satu pohon dilatih pada bootstrap acak dengan fitur acak, hasil semua pohon dirata-ratakan; varians antar pohon saling menetralkan. Di protokol final RF **dijalankan dengan perlakuan yang sama** (8 trial, matriks identik): n_estimators 569, max_depth 17, min_samples_leaf 6, max_features 0,3005. RF tidak punya model kuantil, jadi tidak diberi baris cakupan.

**Quantile regression.** Model mean meminimalkan RMSE. Model quantile meminimalkan pinball loss asimetris: α = 0.10 menghukum salah tebak tinggi 10% (condong murah → q10), α = 0.90 kebalikannya (q90). Rentang [q10, q90] seharusnya memuat 80% harga asli; selisihnya terukur sebagai "cakupan".

**Baseline rata-rata.** Semua listing ditebak sama dengan rata-rata harga latih ($15.209,94). Di test MAE-nya 9.751,54; di CIS 8.816,75 (JSON `evaluasi_baseline`).

## 5. Cara menjalankan

**Dependensi** (tercatat di JSON `meta.pustaka`): Python 3.12.10; numpy 2.5.5; pandas 3.1.1; scikit-learn 1.9.1; catboost 1.2.10; xgboost 3.4.1; lightgbm 4.7.0; duckdb 2.0.1. Data yang harus ada: `dataset/vehicles2.csv`, `dataset/CIS_Automotive_Kaggle_Sample.csv`, dan `dataset/used_car.csv`; path diambil dari `config.py`.

**Perintah** (dari root proyek, Windows; argumen wajib `full` atau `shared`):

```powershell
python -m py_compile Latih_Model_Setara.py
python -u Latih_Model_Setara.py full 2>&1 | Tee-Object -FilePath hasil\log_full1.txt
python -u Latih_Model_Setara.py shared 2>&1 | Tee-Object -FilePath hasil\log_shared1.txt
```

**Waktu perkiraan:** mode `full` 581–848 detik (≈ 10–14 menit), mode `shared` ±475 detik (≈ 8 menit) pada mesin run final; didominasi tuning 4×8 trial dan SQL CIS.

**File output:** `hasil/hasil_final.json` (kanonik, salinan run: `hasil_final_full1/full2.json`, `hasil_final_notebook.json`), `hasil/hasil_ablation_shared.json` (mode `shared`), `hasil/diagnostik_cis.json` + `diagnostik_full.json`, dan log stdout (`log_full1/2.txt`, `log_shared1/2.txt`). JSON berisi `meta`, `protokol` (jumlah baris tiap tahap, 77 fitur), `tuning` (8 trial + parameter terbaik per model), `evaluasi_kalibrasi`, `evaluasi_test`, `evaluasi_cis`, `evaluasi_carsome`, `evaluasi_baseline`, `analisis_fitur`, `analisis_segmen`, `tabel_akhir`.

**Ekspor model web (mode `full`):** setelah `hasil/hasil_final.json` ditulis, `Latih_Model_Setara.py` mengekspor model protokol final ke `model/model_final/` (`catboost_mean.cbm`, `xgboost_model.json`, `lightgbm_model.txt`, `xgboost_q10.json`, `xgboost_q90.json`, `preprocessor_artifacts.json`, `metrik_model.json`) untuk dilayani oleh `script/tahap5_prediksi.py --model final` dan `server.py` (konsensus median 3 model + interval 80% XGBoost terkalibrasi).

**Reproducibility:** dua run `full` berturut-turut identik (865/865 daun, `g3_diff.py`), dua run `shared` identik (863/863), dan `hasil_final.json` identik dengan `hasil_final_notebook.json` (865/865). Semua angka laporan dicek otomatis `g5_report.py` (315 pemeriksaan, 0 gagal).

## 6. Cara membaca hasil

**MAE**: rata-rata kesalahan absolut dalam USD. Contoh: XGBoost test MAE 3.485,90 berarti rata-rata prediksi meleset ±$3.485 dari harga iklan.

**RMSE**: seperti MAE tapi menaikkan kuadrat, jadi lebih sensitif terhadap kesalahan besar; selisih RMSE−MAE yang lebar menandakan ada beberapa prediksi yang meleset jauh.

**R²**: 0,7739 (CatBoost test, tertinggi) berarti 77,39% variasi harga test dijelaskan model; ketiga boosting berada di 0,7705–0,7739; baseline rata-rata menghasilkan ≈0 (−0,0000).

**MdAPE**: median kesalahan relatif. 16,62% (XGBoost) berarti setengah listing meleset lebih dari 16,62% dari harga aslinya. Dipakai karena MAPE rata-rata bisa meledak oleh listing murah (MAPE baseline 247,05%).

**Cakupan** [q10, q90]: 72,16%–76,87% di test (target 80%); setelah kalibrasi XGBoost mencapai 79,82%. Di CIS turun ke 55,83%–61,31% untuk boosting — tanda rentang tidak transfer ke data dealer.

**MBE**: negatif berarti model melemahkan harga. Di CIS: −7.425,20 (XGB) sampai −8.268,23 (LightGBM); RF "hanya" −3.959,08.

**Lebar rentang**: rata-rata q90−q10 (USD). Rentang lebar = aman tapi kurang tajam; sempit tapi cakupan rendah = percaya diri tapi sering salah.

**Tanda overfitting:** val RMSE jauh lebih baik dari test RMSE, atau jumlah pohon selalu mentok di maksimum (early stopping tidak aktif), atau metrik test memburuk drastis sementara tuning terlihat bagus.

**Tanda kebocoran:** iris grup VIN ≠ 0 (run akan berhenti karena `assert`), encoding yang dihitung dari seluruh data (di sini hanya dari fit), atau irisan kalibrasi yang ikut dipakai fitting (di sini tidak). Bila ketiganya lolos, angka test boleh dipercaya sebagai estimasi generalisasi.

**Tanda kecocokan protokol:** `protokol.jumlah_baris` harus 426.880 / 424.974 / 388.998 / 388.573 / 223.052 / 222.838 / 178.273 / 160.581 / 17.692 / 44.565 / 129.389 / 31.192 / 5.695.015 / 850.080 dan `jumlah_fitur_matriks` = 77 (mode `full`). Selisih apa pun = data atau kode berubah; periksa dulu sebelum percaya angka laporan.

## 7. Daftar bug yang sudah diperbaiki

| No | Bug (dari prompt Bagian B) | Perbaikan di kode | Dampak angka |
| :---- | :---- | :---- | :---- |
| B1 | Notebook menggabungkan CIS ke latih/uji | CIS hanya dibaca di bagian 10 setelah model terkunci; split hanya dari Craigslist | Uji jadi benar-benar eksternal; CIS 850.080 tidak pernah melatih |
| B2 | Hyperparameter ditulis tangan, beda antar model | Random search 8 trial per model (termasuk RF), seed 42, ruang acak per algoritma | JSON `tuning` berisi 8 trial lengkap per model; parameter terbaik bisa diverifikasi |
| B3 | CatBoost pakai kategori mentah | Satu `fit_preprocessor` untuk keempat model, matriks 77 kolom identik | Perbandingan setara; cetak `jumlah_fitur_matriks: 77` |
| B4 | q10/q90 hanya CatBoost | Loop `cfg.QUANTILE` untuk ketiga boosting (bagian 7) | Cakupan bisa dibandingkan antar model (Tabel 6 laporan) |
| B5 | Batas $1.000–$95.000, tahun 1990–2026, odometer 100–500.000 | Filter tahun/odometer dihapus; lantai $100 + kap p999 + kap $95.000 (bagian 3–4) | 223.052 baris dedup → 222.838 setelah kap |
| B6 | VIN `isNew` campuran tidak dibuang | SQL `vin_campuran` + filter harga sebelum dedup + `ROW_NUMBER` total-order (blok In[11]) | Tepat 850.080 baris, identik antar run |
| B7 | Script bergantung `cis`/`cis_ke_standar` dari notebook | Tidak berlaku: script memakai `petakan_*` inline dan berjalan mandiri | `cis_utils.py` tidak dibuat; run penuh tanpa notebook membuktikannya |
| B8 | Angka laporan tidak dari satu run tersimpan | JSON `meta` (waktu, versi pustaka, seed, n_iter, durasi) + dua run identik per mode | Semua angka laporan telusur ke `hasil/hasil_final.json` |

## 8. Hal yang belum dilakukan

- **Tuning lebih besar.** 8 trial per model masih sampel kecil dari ruang parameter; 50–100 trial atau Bayesian search kemungkinan menurunkan val RMSE dan memperkecil selisih antar model (spread MAE ketiga boosting sekarang USD 65,95).
- **Uji signifikansi.** Semua perbandingan memakai satu split dan satu seed, sehingga selisih kecil dinyatakan "tidak diuji signifikansi". Uji yang tepat: beberapa seed / cross-validation + uji perbedaan metrik.
- **Kalibrasi rentang.** Cakupan test mentah 72,16%–76,87% (XGBoost terkalibrasi 79,82%) dan CIS 55,83%–61,31% masih di bawah 80%; conformal prediction atau kalibrasi per segmen bisa menarik rentang ke target tanpa melatih ulang model.
- **Data pasar Indonesia.** Uji Carsome (60 dari 609 listing terpetakan, 9,85%) menunjukkan prediksi sistematis terlalu tinggi; model perlu dilatih ulang pada data lokal (harga, pajak, selera berbeda) sebelum dipakai di Indonesia.
- **Aplikasi web.** Sudah diperbarui untuk melayani model protokol final (`model/model_final/` melalui `tahap5_prediksi.py --model final` dan `server.py`, dengan konsensus median 3 model + interval 80% XGBoost terkalibrasi). Yang belum dilakukan hanya validasi akurasi khusus listing Indonesia dan konversi kurs dinamis (masih tetap Rp 16.000/USD).
- **Ablation post-hoc.** Baru dijalankan satu mode (`shared`) pada satu split; replikasi lintas seed diperlukan sebelum klaim efeknya kuat.