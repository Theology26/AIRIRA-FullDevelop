# Checklist Rubrik: Samakan Perlakuan 3 Model

Semua status di bawah diverifikasi dari eksekusi nyata notebook
(`Latih_Model_setara.ipynb`, durasi 552 detik) dan isi `hasil/hasil_setara.json`.

## Perlakuan setara

| Syarat | Status | Bukti |
|---|---|---|
| Matriks fitur sama untuk ketiga algoritma (fitur dari `tahap2_fitur.py`) | ✓ | Sel "5. Features": satu `fit_preprocessor` (median fit-only, OOF TE smooth=20 fold=5, frekuensi, OHE) → `fit (72908, 73)` dipakai CatBoost, XGBoost, dan LightGBM |
| Tuning `N_ITER=8` per model, `random_state=42` sama | ✓ | JSON `tuning.*.trials` tepat 8 trial per model; `meta.random_state=42` |
| Bukan parameter yang ditulis tangan | ✓ | Sel "6. Tuning": `RUANG_PARAMETER` + `acak_parameter` (RandomState per model); parameter terbaik muncul dari seleksi val RMSE, tercatat di JSON `parameter_terbaik` |
| Model kuantil q10 dan q90 untuk ketiga algoritma | ✓ | Sel "7. Final models": 6 model kuantil (3 algoritma × 2); metrik cakupan/lebar terisi untuk semua baris tabel |
| Early stopping kesabaran sama untuk semua model | ✓ | `config.EARLY_STOPPING_ROUNDS = 50` dipakai di `buat_model` ketiga algoritma (mean & kuantil) |
| `random_state`/`seed` = 42 di mana pun | ✓ | `config.RANDOM_STATE=42`: seed numpy, RandomState tuning, `random_seed` CatBoost, `random_state` XGBoost/LightGBM, `GroupShuffleSplit` |
| Anggaran iterasi maksimum sama | ✓ | `N_ESTIMATORS_MAX=1500` untuk ketiga algoritma |

## Protokol Bab 3 (Craigslist)

| Syarat | Status | Bukti |
|---|---|---|
| Buang kondisi `new` dan `salvage` | ✓ | Sel "3. Clean": `~kondisi.isin(["new","salvage"])` |
| Kondisi kosong jadi `unknown` | ✓ | `condition` kosong → `"unknown"` (bukan `missing`); tercetak di value_counts: `unknown 35152` |
| Lantai harga $100 | ✓ | `config.HARGA_MIN=100`; JSON `protokol.harga_min` |
| Batas atas = persentil 99,9 data latih | ✓ | `batas_atas = percentile(fit, 99.9) = $79,951.00`, dicetak di notebook & JSON `batas_atas_p999`; dipakai untuk fit/val/test/CIS |
| Filter tahun 1990-2026 & odometer 100k-500k | ✓ (ditanyakan) | Ditanyakan ke pengguna; jawaban: "ada di Bab 3 → pakai keduanya"; `config.TAHUN_*`/`ODOMETER_*` |
| Dedup dua cabang (VIN / tanpa VIN) | ✓ | Sel "3. Clean": `drop_duplicates` VIN+price+odometer dan manufacturer+model+year+odometer+price |
| Split 80/20 per VIN, lalu 10% latih sebagai validasi | ✓ | `TEST_SIZE=0.20`, `VAL_SIZE=0.10`; proporsi tercetak 72.0/8.0/19.9%; 3 assert nol kebocoran grup lolos |
| p999 pasca-kondisi di tahap awal kode lama | ✓ dicatat | `audit_perbedaan.md` baris #9: tidak ada di kode mana pun (kode lama memakai angka tetap $95.000) |

## Validasi CIS (sekali, model terkunci)

| Syarat | Status | Bukti |
|---|---|---|
| CIS tidak dipakai untuk latih/tuning/pemilihan | ✓ | Sel "9. CIS": hanya `predict`; tidak ada `fit` di sel CIS |
| Buang mobil baru + VIN isNew campuran + 1 baris terbaru per VIN | ✓ | SQL `vin_campuran` CTE (`HAVING COUNT(DISTINCT is_new) > 1`) + `is_new='false'` + `ROW_NUMBER ... urut=1`; 1.035.941 baris terpilih |
| Batas harga CIS dari data latih (bukan hardcoded) | ✓ | Lantai $100 + batas atas $79,951 (p99.9 fit); tercetak `CIS bersih: 1.035.941 -> 831.912` |
| Skema CIS menyesuaikan (header polos/vf_) terdeteksi otomatis | ✓ | `PETA_KOLOM` (mis. `vf_ModelYear`); `brandName`/`modelName` kandidat cadangan |
| Hasil CIS dilaporkan sekali di akhir | ✓ | Sel "9" + kolom `cis_rmse`/`cis_cakupan` di tabel akhir |

## Output & higiene

| Syarat | Status | Bukti |
|---|---|---|
| `Latih_Model_setara.ipynb` bisa dieksekusi via nbconvert | ✓ | `python -m nbconvert --to notebook --execute ...` selesai 552 detik, 0 error |
| Judul markdown + tujuan singkat dalam bahasa Inggris | ✓ | 11 sel markdown, setiap bagian ada "Purpose:" |
| Versi Python & library dicetak di awal | ✓ | Sel 2: Python 3.12.10 + 7 pustaka |
| Tabel akhir dicetak dari kode (bukan diketik) | ✓ | Sel 10: `pd.DataFrame(...).to_string()` → model, RMSE, MAE, R², cakupan, lebar, hasil CIS |
| Angka hasil dari eksekusi nyata, bukan karangan | ✓ | Semua angka dari JSON hasil run; 8 trial × 3 model tercatat lengkap |
| `config.py` tunggal, tanpa path absolut di kode | ✓ | `config.py` (baru, root proyek) memakai `Path(__file__)`; `script/config.py` asli tidak diubah |
| `requirements.txt` pakai versi terpasang | ✓ | Pin eksak (catboost 1.2.10, xgboost 3.4.1, lightgbm 4.7.0, dst.); konten `>=` lama terdokumentasi di audit & riwayat git |
| File lama tidak dihapus | ✓ | Seluruh `script/*` utuh; `Latih_Model_Colab.ipynb` utuh; perubahan requirements dicatat di `audit_perbedaan.md` |
| `audit_perbedaan.md` ada (tabel perbedaan + dampak) | ✓ | 22 baris perbedaan + keputusan pengguna + catatan p999 |
| `hasil/hasil_setara.json` lengkap | ✓ | meta, protokol (termasuk p99.9=$79,951), tuning 24 trial, evaluasi test & CIS, tabel akhir |
| CPU-only untuk reproducibility | ✓ | XGBoost `device="cpu"` tanpa fallback cuda; CatBoost `thread_count=-1`, tanpa GPU |
