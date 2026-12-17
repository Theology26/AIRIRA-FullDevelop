# Ringkasan Post-hoc Analisis CIS

Tanggal: 16 Desember 2026. Semua angka di bawah diambil langsung dari keluaran run (`hasil/hasil_final.json`, `hasil/hasil_ablation_shared.json`, `hasil/diagnostik_cis.json`).

## Status

Analisis ini **post-hoc**: dirancang setelah angka protokol (§3.1–§3.2) dikunci, **tidak mengubah model utama** maupun angka tabel 1–9, dan tidak masuk kembali ke proses training, tuning, atau kalibrasi. Model utama tetap XGBoost (MAE uji USD 3.485,90, R² 0,7737) seperti sebelumnya; Random Forest dilabeli *comparison model*.

## Yang dijalankan

- `python Latih_Model_Setara.py full` dua run (848 dtk dan 581 dtk) dan `python Latih_Model_Setara.py shared` dua run (473 dtk dan 477 dtk), semuanya exit 0.
- Mode `full` = 77 kolom protokol; mode `shared` = 10 kolom mentah yang ada di kedua sumber (condition, title status, size dihapus dari training karena di CIS selalu hilang).
- Determinisme terverifikasi: full1 vs full2 **IDENTIK 865/865 daun**; shared1 vs shared2 **IDENTIK 863/863 daun**; full1 vs notebook lama **IDENTIK 865/865** (angka protokol tidak berubah). Diagnostik dua run shared byte-identik.

## Hasil ablation (Tabel 10 laporan)

| Model | MAE uji | R² uji | MAE CIS | R² CIS |
| :---- | ----- | ----- | ----- | ----- |
| Random Forest | 3.927,38 | 0,7289 | 4.664,46 | 0,6066 |
| XGBoost | 3.684,58 | 0,7549 | 5.439,05 | 0,5045 |
| CatBoost | 3.721,06 | 0,7548 | 5.281,96 | 0,5495 |
| LightGBM | 3.724,09 | 0,7525 | 5.591,39 | 0,4837 |

Arahnya jujur dan berlawanan: di uji, akurasi sedikit turun (XGBoost R² 0,7737 → 0,7549); di CIS, **semua model membaik** (Random Forest R² 0,5410 → 0,6066; boosting dari −0,0045–0,1050 menjadi 0,4837–0,5495; bias mean membaik di kedua ujung, model paling negatif bergerak dari −8.268,23 (full) ke −4.417,67 (shared) dan yang paling ringan dari −3.959,08 ke −3.040,59 USD). Artinya, tiga kolom yang hanya ada di data sumber ikut menurunkan transfer ke dealer.

## Diagnostik CIS (Tabel 11 laporan)

- **Sebaran harga**: median CIS 17.788 vs fit 10.999 USD; rata-rata 20.106,97 vs 15.209,94; kuartil 11.999–25.967 vs 5.990–20.500.
- **Kualitas kolom bersama di CIS**: transmission hilang/other 75,1%, paint color 86,79%, drive 42,67%; minimal satu kategori bersama 98,55% baris; manufacturer 0,02% dan model 0,08%; condition, title status, size tidak ada (fallback missing 100%).
- **Kosakata**: 833.909 dari 850.080 baris CIS memakai merek/model yang pernah dilatih; hanya 16.171 baris (1,90%) di luar, dan 654 baris (0,08%) tanpa merek/model.
- **MBE per desil harga** (full): Random Forest dari +1.351,20 (desil termurah) ke −15.800,71 (termahal); XGBoost dari −431,22 ke −21.847,61; pola sama di shared (1.273,59 → −13.550,95).
- **MBE per tahun** (full, Random Forest): ≤2012 −372,61 (212.446 baris), 2013–2017 −4.600,52 (522.995), ≥2018 −7.673,86 (114.474); XGBoost urutannya sama (−2.605,07 / −8.087,90 / −13.337,31).
- **Subset dalam kosakata** (833.909 baris): full tetap rendah (Random Forest R² 0,5551; XGBoost 0,0995); shared membaik (0,6204 dan 0,5227).

## Pembagian penyebab penurunan CIS

1. **Didukung data**: (a) geseran tingkat harga (median CIS lebih tinggi, bias makin negatif seiring harga naik); (b) geseran tahun model (bias lebih buruk pada mobil lebih baru); (c) gap kolom hilang (arah ablation di atas).
2. **Ditolak sebagai penyebab utama**: kosakata merek/model tak terlihat (hanya 1,90% baris; subset analisis nyaris tidak bergerak).
3. **Masih hipotesis (belum diuji)**: konvensi dealer berbeda dari penjual pribadi (cara mencatat odometer, negosiasi harga); analisis ini tidak memisahkan efek tersebut.

## Artefak

- Run & log: `hasil/log_full1.txt`, `log_full2.txt`, `log_shared1.txt`, `log_shared2.txt`; salinan `hasil_final_full1/full2.json`, `hasil_ablation_shared_run1/run2.json`.
- Diagnostik gabungan: `hasil/diagnostik_cis.json` (blok `data_cis`, `definisi`, `full`, `parameter`, `shared`); snapshot `diagnostik_full.json`, `diagnostik_shared1.json`.
- Laporan: `LAPORAN_AKHIR.md` §4.7 (Tabel 10 dan 11), label di abstrak/§2.5/§3/§4/kesimpulan, keterbatasan §5.2.
- Gerbang: `python g5_report.py` → **315 pemeriksaan, 0 gagal** (G5+G7+G8); bukti G6 di `status_gerbang.md`.
