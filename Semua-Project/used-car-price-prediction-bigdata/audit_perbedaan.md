# Audit Perlakuan 3 Model — Kode Lama vs Aturan Setara

Sumber yang diaudit (tidak diubah):

- `script/tahap1_pembersihan_craigslist.py`, `script/tahap1_pembersihan_illinois.py`, `script/tahap1_gabung_bigdata.py`
- `script/tahap2_fitur.py`, `script/tahap3_training_3model.py`, `script/tahap3_training_bigdata.py`
- `script/tahap4_evaluasi.py`, `script/benchmark_semua_model.py`, `script/metrik_evaluasi.py`
- `Latih_Model_Colab.ipynb`

Aturan acuan: prompt "Samakan perlakuan 3 model" (protokol Bab 3 + syarat setara).

## Tabel perbedaan

| # | Bagian kode | Perbedaan vs aturan / Bab 3 | Dampak ke perbandingan | Status di versi setara |
|---|---|---|---|---|
| 1 | `tahap3_training_3model.py:96-132,165-236`; `tahap3_training_bigdata.py:80-173`; Colab sel-14 | Input tidak sama: CatBoost memakai kategori mentah + fitur turunan (`tambah_fitur_catboost`), XGBoost/LightGBM memakai matriks encoded (OOF TE + freq + OHE) | Keunggulan CatBoost bisa berasal dari representasi fitur, bukan algoritma | Satu matriks bersama dari fit untuk ketiga algoritma |
| 2 | `tahap3_training_3model.py:96-140,178-204,268-291`; `tahap3_training_bigdata.py:80-100,137-173`; Colab sel-15 | Tidak ada pencarian hiperparameter; semua parameter ditulis tangan (mis. CB `depth=10, lr=0.05`; XGB `depth=10, lr=0.03`; LGB `num_leaves=255, depth=12, lr=0.03`; bigdata: CB 800 iter, XGB 1500 iter, dst.) | Anggaran & ruang parameter tidak setara; hasil tidak bisa disebut "tuning" | `RandomizedSearchCV` manual, N_ITER=8, `random_state=42`, ruang parameter setara, seleksi RMSE validation |
| 3 | `tahap3_training_3model.py:321-322`; `tahap3_training_bigdata.py:150-155,163-173`; benchmark sel-200-220 | Model kuantil q10/q90 hanya ada untuk CatBoost; XGBoost/LightGBM di tabel lama bernilai `"N/A"` | Rentang prediksi tidak bisa dibandingkan lintas algoritma | q10 + q90 dilatih untuk ketiga algoritma dengan parameter terbaik masing-masing |
| 4 | `tahap3_training_3model.py:107,115,186,188,261,266`; `tahap3_training_bigdata.py:95,97,146,168,170` | Early stopping berbeda-beda: 100 (CB mean), 80 (CB kuantil), 100 (XGB), 100 (LGB); versi bigdata: 60/40/80/80 | Kesabaran berhenti tidak setara antar model | `EARLY_STOPPING_ROUNDS = 50` untuk semua model dan semua tujuan (mean & kuantil) |
| 5 | `tahap3_training_3model.py:106,114,185,255`; `tahap3_training_bigdata.py:94,96,145,167` | `n_estimators` berbeda: 2000/1000/2500/2500 (Craigslist), 800/400/1500/1500 (bigdata) | Anggaran iterasi maksimum tidak setara | `N_ESTIMATORS_MAX = 1500` untuk ketiga algoritma |
| 6 | `script/tahap2_fitur.py:54` (default `val_size=0.15`), dipakai di `tahap3_training_3model.py:47`, `tahap4_evaluasi.py:46`, `benchmark_semua_model.py:77` | Validation 15% dari data latih (≈12% total) untuk Craigslist; Bab 3: 10% dari data latih (≈8% total) | Ukuran validation beda → early stopping & seleksi parameter pada data berbeda | `val_size=0.10` (10% dari partition latih), sama seperti versi bigdata/Colab |
| 7 | `tahap1_pembersihan_craigslist.py:48`; `tahap1_gabung_bigdata.py:107`; Colab sel-6 | Lantai harga $1.000; Bab 3: buang di bawah $100 | Listing $100–$999 dibuang di kode lama padahal protocol mengizinkan | Lantai `$100` (HARGA_MIN di `config.py`) |
| 8 | `tahap1_pembersihan_craigslist.py:49` (angka tetap $95.000); `tahap1_gabung_bigdata.py:107` ($95.000); `tahap1_pembersihan_illinois.py:54-55` (SQL `$100–$99.995`) | Batas atas harga = angka tetap, bukan persentil 99,9 dari data latih; Bab 3: batas atas dari p99.9 data latih | Batas tidak adaptif terhadap distribusi latih; kode lama tidak menghitung p99.9 sama sekali | Batas atas = `np.percentile(y_fit, 99.9)`; nilai p99.9 dicatat di `hasil/hasil_setara.json` dan dipakai untuk fit/validation/test/CIS |
| 9 | Seluruh tahap1 | **p999 pasca-kondisi (tahap awal) tidak ada di kode mana pun** — tahap1 hanya memakai angka tetap $95.000, tidak ada `np.percentile` | Diminta untuk dicatat: tidak ada nilai p999 awal yang bisa dilaporkan | Dicatat di sini; versi setara memakai p99.9 data latih (lihat #8) |
| 10 | `tahap1_pembersihan_illinois.py:30-68` | Docstring langkah 3 menyebut pembuangan VIN ganda (isNew campuran), tetapi query hanya `WHERE is_new='false'` lalu dedup terakhir → VIN dengan isNew campuran tidak dibuang | Validasi CIS membocorkan baris yang seharusnya gugur seluruhnya | Seluruh baris VIN dengan isNew campuran dibuang dari CIS |
| 11 | `tahap1_pembersihan_illinois.py:54-55`; `tahap1_gabung_bigdata.py:107` | Batas harga CIS dari angka hardcoded SQL ($100–$99.995) lalu pandas ($1.000–$95.000), bukan dari data latih | Distribusi evaluasi CIS tidak terikat ke data latih | CIS memakai lantai $100 + batas atas p99.9 data latih yang sama |
| 12 | `tahap1_pembersihan_craigslist.py:53`; `tahap1_gabung_bigdata.py:108`; Colab sel-6/7 | Filter tahun 1990–2026 ada di kode lama; aturan prompt tidak menyebut filter ini (dilarang menambahkan kecuali ada di Bab 3) | Menambah/menghapus mengubah populasi data & semua angka hasil | **DITANYAKAN ke pengguna** (lihat bagian "Menunggu keputusan") |
| 13 | `tahap1_pembersihan_craigslist.py:59`; `tahap1_gabung_bigdata.py:21` (CIS: di luar rentang jadi NaN, tidak dibuang); Colab sel-6 | Filter odometer 100.000–500.000 ada di kode lama; aturan prompt tidak menyebut filter ini | Sama seperti #12 | **DITANYAKAN ke pengguna** |
| 14 | `script/tahap2_fitur.py:30-35` (`normalisasi_teks` memetakan kosong/NaN → `"missing"`) | Bab 3: kondisi kosong jadi kategori `unknown`; kode lama: `missing` | Perbedaan label saja (nilai OHE identik, dampak metrik nol) | `condition` kosong/hilang → `"unknown"`; kategori lain tetap `"missing"` |
| 15 | `tahap3_training_3model.py:179`; `tahap3_training_bigdata.py:139`; benchmark sel-202-206; Colab sel-15 | XGBoost memakai `device="cuda"` dengan fallback diam-diam | Hasil bisa berbeda antar mesin; tidak semua mesin punya GPU → reproducibility turun | CPU saja (`tree_method="hist"`, `device="cpu"`) |
| 16 | `tahap3_training_bigdata.py:75-77` (data latih = gabungan Craigslist + CIS, 1.051.451 baris); Colab sel-11 | Data CIS ikut melatih model | Bertentangan dengan aturan baru: CIS hanya validasi eksternal, tidak untuk latih/tuning/pemilihan | Latih hanya Craigslist; CIS dibaca & dievaluasi **sekali** di akhir dengan model terkunci |
| 17 | Semua skrip lama & Colab | `random_state`/`seed` = 42 sudah konsisten | — | Dipertahankan: `RANDOM_STATE = 42` |
| 18 | `script/metrik_evaluasi.py` (13 metrik + kuantil) | Formula metrik sudah baku & dipakai semua skrip lama | Angka lama dan baru tetap sebanding | Formula identik diimplementasikan inline di notebook (self-contained) |
| 19 | `script/tahap2_fitur.py:190-265` (OOF TE smooth=20 fold=5, frekuensi, OHE; imputasi median fit-only) | Preprocessor sudah benar menurut aturan (fit hanya dari partition latih) | — | Dipertahankan, dipakai bersama oleh ketiga algoritma |
| 20 | `script/tahap1_pembersihan_craigslist.py:62-68` | Dedup dua cabang (VIN+price+odometer / manufacturer+model+year+odometer+price) sudah sesuai Bab 3 | — | Dipertahankan |
| 21 | `dataset/vehicles.csv` vs dokumen `tahap1_pembersihan_craigslist.py:5` (426.880 baris) | File lokal sekarang 295.451 baris — snapshot data berbeda dari dokumen | Angka hasil baru tidak dibandingkan persis dengan angka lama | Dicatat; semua angka baru berasal dari data lokal yang ada |
| 22 | `benchmark_semua_model.py:115-127` | Random Forest hanya baseline tak-tuning (`n_estimators=150, max_depth=18`) di benchmark; tidak bagian dari 3 model utama | Prompt: "Random Forest hanya baseline" | Tidak dimasukkan ke tabel akhir (output meminta 3 model); bisa ditambahkan bila diminta |
| 23 | `requirements.txt` | Isi lama memakai pin longgar `>=` (catboost>=1.2.0, dst.) | Reproduksi tidak terjamin versi persisnya | Diperbarui in-place ke pin eksak versi terpasang (permintaan output eksplisit `requirements.txt`); isi lama tetap ada di riwayat git (`852db63`) |

## Keputusan pengguna

- **Filter tahun 1990–2026 & odometer 100.000–500.000** (#12, #13): dikonfirmasi **ada di Bab 3** → versi setara **memakai keduanya**, sama seperti kode lama (Craigslist: baris di luar rentang dibuang; CIS: di luar rentang jadi NaN lalu diimputasi median latih — perilaku lama dipertahankan).
