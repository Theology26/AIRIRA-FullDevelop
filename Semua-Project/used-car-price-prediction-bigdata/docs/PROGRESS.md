# PROGRESS: Prediksi Harga Mobil Bekas (CarPrice AI / AIRIRA)

**Terakhir diperbarui:** 15 Desember 2026  
**Tim:** Ferro, Ruvy, Irving, Theo

---

## Status Tahap

| Tahap | Isi | Status |
|---|---|---|
| T0 | Penetapan topik, ruang lingkup, dan lisensi dataset (CC0 / ODbL) | Selesai |
| T1 | ETL DuckDB/Parquet & pembersihan data v3 (Craigslist 202.493 baris; Big Data 1.051.451 baris) | Selesai |
| T2 | Split 3-partisi berbasis VIN (0 irisan grup) & OOF Target Encoding + OHE | Selesai |
| T3 | Pelatihan 3 model Craigslist (`R² = 0,8539-0,8564`, `MdAPE = 14,59%-14,74%`) | Selesai |
| T4 | Pelatihan & komparasi 3 model Big Data (`R² = 0,8908-0,9003`, `MdAPE = 10,56%-11,10%`) | Selesai |
| T5 | Perluasan 13 metrik regresi + 4 metrik kuantil & pembuatan 7 grafik 300 DPI | Selesai |
| T6 | Integrasi `AIRIRA-Web` (silinder standar Indonesia, drivetrain AWD/4WD, 19 merek global) | Selesai |
| T7 | Verifikasi API Flask (`/api/health`, `/`, `/api/predict`) & pembaruan seluruh dokumen `docs/` | Selesai |
| T8 | Penyetaraan perlakuan 3 model: satu matriks fitur bersama, tuning 8 percobaan per model, validasi eksternal CIS 831.912 baris (`Latih_Model_setara.ipynb`, `hasil/hasil_setara.json`) | Selesai |
| T9 | Pembekuan lingkungan (`requirements.txt` pin eksak, `config.py`) dan dukungan eksekusi Google Colab | Selesai |
| T10 | Laporan akhir ilmiah `Scientific_Report_Kelompok_14.md` (IMRAD bahasa Inggris) | Selesai |
| T11 | Pembuatan figur seluruh pengujian untuk laporan akhir | Berjalan |

---

## Log Keputusan

| Tanggal | Keputusan |
|---|---|
| 22 Nov 2026 | Topik: harga tawar mobil bekas (`asking price`), dataset sintetis `vehicle_price_prediction.csv` ditolak |
| 26 Nov 2026 | Penambahan input jumlah silinder standar Indonesia, drivetrain AWD/4WD, dan integrasi `AIRIRA-Web` |
| 4 Des 2026 | Revisi v3 dataset: filter `$1.000-$95.000`, tahun `1990-2026`, odometer `100-500.000` mil; hapus imputasi pra-split Big Data |
| 4 Des 2026 | Implementasi `metrik_evaluasi.py` (13 metrik regresi + 4 metrik kuantil di luar $R^2$ & MAE) |
| 4 Des 2026 | Penyetaraan fitur: OOF GroupKFold Target Encoding + OHE (XGB/LGB) dan `depth=10` + fitur turunan (CatBoost) |
| 4 Des 2026 | Penambahan merek mobil luar di website & pembaruan seluruh laporan di `docs/` merujuk ke `runs/` |
| 14 Des 2026 | Protokol setara: lantai harga $100, batas atas persentil 99,9 data latih ($79.951), filter tahun 1990-2026 dan odometer 100.000-500.000 mil dipertahankan karena dikonfirmasi ada di Bab 3; CIS hanya validasi eksternal |
| 15 Des 2026 | Anggaran tuning setara disamakan: 8 percobaan per model, `random_state=42`, early stopping 50, maksimum 1.500 pohon, XGBoost CPU saja; `requirements.txt` disimpan dengan pin versi eksak |
| 15 Des 2026 | Laporan akhir ilmiah ditulis memakai angka pipeline v3 yang terverifikasi di `runs/`; pengujian setara dilampirkan sebagai bukti kesetaraan perlakuan |

---

## Catatan Integritas

Seluruh angka metrik dalam seluruh dokumen `docs/` diambil langsung dari eksekusi aktual pada `runs/` (`benchmark_semua_model.json`, `hasil_evaluasi_3model_lengkap.json`, `hasil_evaluasi_bigdata_3model.json`, `komparasi_dua_model.json`, `split_manifest.json`) dan `model/model_bigdata/metrik_model.json`. Angka pengujian setara diambil dari `hasil/hasil_setara.json` (eksekusi penuh 552 detik, 15 Desember 2026).

Catatan snapshot data: `dataset/vehicles.csv` lokal kini berisi 295.451 baris, berbeda dari 426.880 baris pada dokumen `script/tahap1_pembersihan_craigslist.py`. Selisih ini tercatat di `audit_perbedaan.md` baris 21 dan menjadi alasan angka setara tidak dibandingkan persis dengan angka v3.
