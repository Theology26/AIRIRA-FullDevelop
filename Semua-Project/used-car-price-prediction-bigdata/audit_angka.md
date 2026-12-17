# Audit Angka: LAPORAN_AKHIR.md

Audit ini mencocokkan setiap angka run di `LAPORAN_AKHIR.md` dengan sumbernya, sesuai prompt `Selesaikan Deviasi Protokol, Bukti Audit, dan Revisi Laporan Akhir` (G5). Tanggal audit: 16 Desember 2026. Audit lama (`laporan_revisi.md` / run setara) disimpan sebagai `audit_angka_run_setara.md`.

## 1. Sumber kanonik

| Sumber | Isi | Peran |
| :---- | :---- | :---- |
| `hasil/hasil_final.json` | Output run final (file kanonik): meta, protokol (langkah_bersih, langkah_cis, jumlah_baris), tuning, evaluasi_kalibrasi, evaluasi_test, evaluasi_cis, evaluasi_carsome, evaluasi_baseline, analisis_fitur, analisis_segmen, tabel_akhir. **Ditulis langsung oleh eksekusi notebook** (`jupyter nbconvert`, `waktu_run` 01:45:59+07:00); salinan byte-identik dengan nama eksplisit: `hasil/hasil_final_notebook.json` | Sumber utama hampir semua angka laporan |
| `hasil/log_run1.txt`, `hasil/log_run2.txt` | Log dua run skrip penuh | Pendukung: cetakan rantai, proporsi, waktu |
| `hasil/verify_cis_sql.txt` | Probe SQL independen (DuckDB) untuk hitungan tahap CIS | `157.632` baris VIN campuran berstatus isNew false |
| `config.py` | Konstanta protokol (seed, fold, rasio, kurs, ambang) | Rp 16.000/USD, fold uji 3, ambang 5 poin |
| `audit_perbedaan.md` baris 21 | Catatan 295.451 vs 426.880 baris | §2.1 dan §5.2 (file berbeda, bukan data utama) |
| `runs/uji_silang_indonesia.json` | Hasil uji silang Carsome lama | Hanya untuk Langkah 4.1 (verifikasi Tabel 9 lama); **digantikan** oleh `evaluasi_carsome` |

Empat run penuh pada 16 Desember 2026 (tiga run skrip + satu run notebook; semua seed 42, 8 trial per model, early stopping 50, maksimum 1.500 pohon, Python 3.12.10, 77 kolom fitur, 4 model: CatBoost, XGBoost, LightGBM, RandomForest), metrik IDENTIK, hanya field waktu berbeda:

| Run | Produsen | `waktu_run` (selesai) | `durasi_total_detik` | Bukti file |
| :---- | :---- | :---- | :---- | :---- |
| 1 | skrip | 01:08:18+07:00 (mtime log) | 467 (cetakan "Total durasi") | `hasil/log_run1.txt` |
| A | skrip | 01:16:50+07:00 | 462,1 | `hasil/hasil_final_runA.json` |
| Kanonik | skrip | 01:26:41+07:00 | 458,9 | `hasil/hasil_final_script_run3.json`, `hasil/log_run2.txt` ("Total durasi: 459 detik") |
| Notebook | `jupyter nbconvert` | 01:45:59+07:00 | 462,6 | `hasil/hasil_final.json` = `hasil/hasil_final_notebook.json`, `hasil/log_nbconvert.txt` |

Urutan waktu koheren: run skrip selesai 01:08, 01:16, dan 01:26 → eksekusi notebook ±01:38–01:45:59 → probe SQL independen 01:46:57 (`verify_cis_sql.txt`) → laporan ditulis 02:01. JSON run 1 tidak disimpan (hanya lognya); pasangan log membuktikan metriknya identik dengan run kanonik.

Reproducibility (B8): semua pasangan run dibandingkan setelah membuang `waktu_run`, `durasi_total_detik`, dan `durasi_detik` per trial, **perbandingan penuh seluruh daun JSON (865/865 per file)**: run A vs skrip kanonik **IDENTIK** (G3, `g3_diff.py`); skrip kanonik vs notebook **IDENTIK** (G4, `g4_diff.py`, `hasil_final_script_run3.json` vs `hasil_final_notebook.json`); run A vs notebook juga **IDENTIK** (865/865). Pasangan log `log_run1.txt` vs `log_run2.txt` identik setelah normalisasi durasi (118 baris, 0 beda). Notebook dijalankan ulang penuh lewat `jupyter nbconvert` tanpa output error; 28 sel (15 kode, 12 markdown bagian, 1 judul).

## 2. Tabel audit per lokasi laporan

Status: **diganti** = angka run lama diganti angka run baru; **cocok** = angka tetap dan masih benar; **turunan** = dihitung aritmetika dari angka run (rumus dicantumkan); **rujukan** = angka dari luar run dengan sumber eksplisit; **dihapus** = angka lama dibuang.

### Abstract

| Angka lama | Angka baru | Sumber baru | Status |
| :---- | :---- | :---- | :---- |
| 295,451 / 179,190 (mentah/bersih) | 426,880 / 223,052 | JSON `protokol.langkah_bersih.craigslist_mentah`, `pasca_dedup` | diganti |
| 5,695,015 / 850,080 | tetap | JSON `langkah_cis.cis_mentah`, `cis_dedup` | cocok |
| split 128,939 / 14,176 / 35,893 | latih 178,273 / test 44,565 / kalibrasi 31,192 | JSON `protokol.jumlah_baris` | diganti |
| MAE 3,723.26, R² 0.7605, MdAPE 18.27% | XGBoost MAE 3,485.90, MdAPE 16.62%; CatBoost R² 0.7739 | JSON `evaluasi_test.*.regresi` | diganti |
| selisih R² 0.0025 | selisih R² 0.0034 | turunan: 0.7739 − 0.7705 | turunan |
| baseline MAE 9,934.84; rentang 3,723.26–3,805.50 | baseline 9,751.54; rentang 3,485.90–3,551.85 | JSON `evaluasi_baseline.test.mae`, `evaluasi_test` | diganti |
| cakupan 72.63%–76.95% | 72.16%–76.87%; kalibrasi XGBoost 79.82% | JSON `kuantil.cakupan_90`, `kuantil_terkalibrasi` | diganti |
| R² CIS 0.2624–0.3892; cakupan 47.90%–54.83% | boosting −0.0045–0.1050; RF 0.5410; cakupan 55.83%–61.31% | JSON `evaluasi_cis` | diganti |
| 68 listing Carsome (11.17%) | 60 listing (9.85%) | JSON `evaluasi_carsome.cakupan_pemetaan` | diganti |
| (tidak ada) | kalibrasi 31,192 baris tidak dipakai melatih | JSON `jumlah_baris.kalibrasi` | tambahan |

### Tabel 1 (Dataset)

| Angka | Sumber | Status |
| :---- | :---- | :---- |
| 426,880 / 223,052 / 13 fitur sumber | JSON `langkah_bersih`; 13 kolom Craigslist = `fitur_numerik` + `fitur_kategori` | diganti |
| 5,695,015 / 850,080 / 10 fitur sumber | JSON `langkah_cis`; 10 kolom bersama CIS | diganti (baris tetap, angka Craigslist berubah) |
| 77 kolom matriks | JSON `protokol.jumlah_fitur_matriks = 77` | diganti (dari 73) |

### Tabel 2 (Split)

| Angka | Sumber | Status |
| :---- | :---- | :---- |
| 129,389 / 31,192 / 17,692 / 44,565 / total 222,838 | JSON `jumlah_baris.fit_model`, `kalibrasi`, `val`, `test`, `total_setelah_kap` | diganti (struktur tabel baru) |
| latih 178,273; fit 160,581 | JSON `jumlah_baris.latih`, `fit` | diganti |
| Test share 20.0% | turunan: 44.565 ÷ 222.838 = 20.0% | turunan |
| Group overlap 0 | klaim asersi kode (GroupKFold + GroupShuffleSplit, iris grup = 0) | cocok |
| kap USD 95,000.00; pengurangan 214 | JSON `protokol.batas_atas_p999 = 95000.0`; turunan: 223.052 − 222.838 | diganti + turunan |

Angka lama kap 211.060,58 dan pengurangan 130/19/33 dihapus (tidak ada di run baru).

### Tabel 3 (Konfigurasi)

| Angka | Sumber | Status |
| :---- | :---- | :---- |
| val RMSE 5,960.51 / 5,964.34 / 6,022.23 / 6,481.84 | JSON `tuning.*.trials` → `min(val_rmse)` | diganti |
| Parameter terbaik ketiga boosting (identik angka parameter lama) | JSON trial terkait; seed dan ruang acak sama → hasil acak sama | cocok (nilai RMSE yang berubah) |
| Baris RandomForest (trees 569; depth 17; leaf 6; max features 0.3005...) | JSON `tuning.RandomForest.trials` trial 4 | diganti (baru; RF kini dijalankan protokol identik) |

### Tabel 4 (Test Craigslist)

| Angka | Sumber | Status |
| :---- | :---- | :---- |
| Baseline 9,751.54 / 12,962.51 / −0.0000 / 59.87% / 18.36% | JSON `evaluasi_baseline.test` | diganti |
| Rata-rata latih 15,209.94 | JSON `evaluasi_baseline.rata_latih` | diganti |
| RandomForest 3,834.49 / 6,630.79 / 0.7383 / 18.59% / 52.95% | JSON `evaluasi_test.RandomForest.regresi` | diganti (dari rujukan docs, kini run sendiri) |
| XGBoost 3,485.90 / 6,165.81 / 0.7737 / 16.62% / 57.15% | JSON `evaluasi_test.XGBoost.regresi` | diganti |
| CatBoost 3,513.63 / 6,163.81 / 0.7739 / 17.03% / 56.25% | JSON `evaluasi_test.CatBoost.regresi` | diganti |
| LightGBM 3,551.85 / 6,209.15 / 0.7705 / 17.17% / 55.75% | JSON `evaluasi_test.LightGBM.regresi` | diganti |
| MedAE 1,857.46; P95 12,240.30; bias +185.57 / +184.85 | JSON `medae`, `p95_error`, `mbe` | diganti |
| 44,565 baris uji | JSON `jumlah_baris.test` | diganti (dari 35.893) |

### Tabel 5 (CIS)

| Angka | Sumber | Status |
| :---- | :---- | :---- |
| Baseline 8,816.75 / 12,634.89 / −0.1768 / 38.21% / 29.50% | JSON `evaluasi_baseline.cis` | diganti |
| RandomForest 5,150.64 / 7,890.97 / 0.5410 / 20.95% / 47.80% | JSON `evaluasi_cis.RandomForest.regresi` | diganti (baru) |
| XGBoost 7,938.53 / 11,018.60 / 0.1050 / 35.91% / 24.70% | JSON `evaluasi_cis.XGBoost.regresi` | diganti |
| CatBoost 8,510.29 / 11,378.85 / 0.0456 / 39.84% / 19.47% | JSON `evaluasi_cis.CatBoost.regresi` | diganti |
| LightGBM 8,648.87 / 11,673.22 / −0.0045 / 39.87% / 20.50% | JSON `evaluasi_cis.LightGBM.regresi` | diganti |
| Bias −7,425.20 s.d. −8,268.23; RF −3,959.08 | JSON `mbe` | diganti |

### Tabel 6 (Rentang kuantil)

Seluruh 6 baris (3 model × test/CIS: cakupan, lebar, pinball q10/q90) diganti dari JSON `evaluasi_test.*.kuantil` dan `evaluasi_cis.*.kuantil`. Tambahannya: kalibrasi XGBoost test 79.82% / lebar 10.240,99 dan CIS 62.16% / 13.843,15 dari `kuantil_terkalibrasi`. Angka lama (72.63–76.95; 47.90–54.83; lebar 9.556,36 dst.) dihapus.

### Tabel 7 (Fitur) dan Tabel 8 (Segmen)

Keduanya diganti seluruhnya dari JSON `analisis_fitur` (top-5 kini 4 model, termasuk RandomForest) dan `analisis_segmen.XGBoost` (5 pita harga + 4 pita tahun; pita ">2026" tidak muncul karena n = 0). Angka lama dihapus.

### Tabel 9 (Carsome)

Langkah 4.1 (verifikasi lama): keenam baris Tabel 9 lama dihitung baris per baris terhadap `runs/uji_silang_indonesia.json` (`metrik_keseluruhan.varian_a`/`varian_b`) sebelum ditulis ulang: **cocok semua** (2.3021→2.30; 1.3106→1.31; 1.3569→1.36; 1.9018→1.90; 1.2210→1.22; 1.3664→1.37; MdAPE dan within-20 identik; cakupan 10.29/14.71 hanya CatBoost). Sumber lama itu sendiri berasal dari run protokol lama (68 baris, 11,17%) dan kini **digantikan** oleh `evaluasi_carsome` run final (60 baris, 9.85%, tiga model boosting + Konsensus, kolom cakupan raw dan terkalibrasi). Tabel baru diverifikasi otomatis oleh skrip G5 terhadap JSON.

### §2.2, §4.x, Bab 5, Bab 6

| Angka | Sumber | Status |
| :---- | :---- | :---- |
| 424.974 / 388.998 / 388.573 / 223.052 (rantai) | JSON `protokol.langkah_bersih` | diganti |
| p99.9 pasca-kondisi USD 119.991,11 | JSON `protokol.p999_pasca_kondisi` | diganti |
| kap USD 95.000,00 | JSON `protokol.batas_atas_p999` | diganti |
| CIS: 3.738.202 → 3.580.570 → 2.898.767 → 850.080; VIN campuran 53.577 | JSON `protokol.langkah_cis` | diganti (kini bertahap, gate G2) |
| 157.632 baris isNew false pada VIN campuran | turunan: 3.738.202 − 3.580.570; tercetak di `hasil/verify_cis_sql.txt` (probe independen, disebut di §2.2) | turunan + rujukan probe |
| pengurangan kap 214 | turunan: 223.052 − 222.838 | turunan |
| kalibrasi 75.58 / 72.31 / 76.57; deviasi −4.42 / −7.69 / −3.43; delta −472.48 / +606.58; 80.00% | JSON `evaluasi_kalibrasi` | diganti (baru) |
| selisih MAE 27.73 (0.80%); spread 65.95; reduksi baseline 64.25%; selisih RF 348.59 | turunan dari `evaluasi_test`/`evaluasi_baseline` | turunan |
| kekurangan cakupan 7.84 / 4.25 / 3.13 (test); 18.69–24.17 (CIS); miss kalibrasi 37.84% | turunan: 80 − cakupan (raw/terkalibrasi) | turunan |
| 16 Desember 2026 | JSON `meta.waktu_run` | diganti (dari 15 Desember) |
| Rp 16.000/USD; ambang 5 poin; fold uji 3 | `config.py` (`USD_TO_IDR`, `AMBANG_CAKUPAN` via protokol, `UJI_FOLD`) | cocok |
| 295.451 baris vehicles.csv | `audit_perbedaan.md` baris 21; disebut sebagai file berbeda yang tidak dipakai (§2.1, §5.2) | rujukan (maks 2 kemunculan) |
| pemetaan cc → silinder; HTTP 200 | kode aplikasi Flask; hasil smoke test | cocok (deskriptif) |
| seluruh angka literatur (0.903; 0.035; 3.41%; 0.973; dst.) | daftar referensi, tidak diubah | cocok |

### Angka lama yang dihapus (tidak boleh muncul)

Skrip G5 memeriksa ketiadaan: 202.493, 40.308, 211.060 (termasuk 211.060,58), 179.190, 128.939, 14.176, 35.893, 3.723,26, 9.934,84, 7.497,97, 72.63, 76.95, 47.90, 54.83, 0.7605, 0.2624, 0.3892, 15.511,62; semuanya **tidak ada** di `LAPORAN_AKHIR.md` (0 temuan). Baseline median, angka v3/Big Data, dan angka gambar lama tetap tidak dipakai.

## 3. Selisih terhadap protokol Bab 3 (G1: 0 selisih)

| Metrik | Bab 3 (syarat) | Run final | Selisih |
| :---- | :---- | :---- | :---- |
| Snapshot mentah | 426.880 | 426.880 | **0** |
| Pasca-kondisi | 424.974 | 424.974 | **0** |
| Lantai $100 | 388.998 | 388.998 | **0** |
| Kap p99.9 pasca-kondisi | 388.573 | 388.573 | **0** |
| Pasca-dedup | 223.052 | 223.052 | **0** |
| Total pasca-kap | 222.838 | 222.838 | **0** |
| Data latih | 178.273 | 178.273 | **0** |
| Uji | 44.565 | 44.565 | **0** |
| Kap latih | $95.000,00 | $95.000,00 | **0** |
| CIS (mentah → bersih) | 5.695.015 → 850.080 | 5.695.015 → 850.080 | **0** |

Selisih lama (file lokal 295.451 baris) selesai dengan menjalankan protokol pada `vehicles2.csv` (snapshot 426.880). Karena G1–G4 lulus, seksi §2.8 Deviasi Protokol tidak dibuat di laporan (lihat `status_gerbang.md`).

## 4. Status bug B1–B8

| No | Status | Keterangan |
| :---- | :---- | :---- |
| B1 | sesuai | CIS tidak pernah masuk split; SQL CIS hanya untuk `evaluasi_cis` setelah model terkunci |
| B2 | sesuai | Random search 8 trial per model, seed 42, ruang sama-sama acak; JSON `meta.n_iter = 8` |
| B3 | sesuai | Satu matriks **77 kolom** dipakai semua model; JSON `protokol.jumlah_fitur_matriks = 77`; statistik dari blok fit (160.581) |
| B4 | sesuai | q10/q90 dilatih untuk ketiga boosting; JSON `pohon.q10/q90` |
| B5 | sesuai | Tanpa filter tahun/odometer; lantai $100; kap p999 dari sisi latih; JSON `harga_min`, `batas_atas_p999` |
| B6 | sesuai | SQL CIS bertahap (5 tahap), `ROW_NUMBER` total-order → 850.080; hitungan direproduksi probe independen (`verify_cis_sql.txt`) |
| B7 | tidak berlaku | script berjalan mandiri; tidak ada `cis_ke_standar`/`cis_utils` |
| B8 | sesuai | JSON `meta` lengkap; G3 (dua run skrip) dan G4 (skrip vs notebook) identik; ketiga run skrip terbukti identik lewat pasangan log + JSON (lihat §1) |

## 5. Konflik sumber Random Forest (selesai)

Tiga angka RF berbeda pernah ada (`runs/benchmark_semua_model.json` 3.200,69; `docs/LAPORAN_AKHIR.md` baris 96 3.655,54; angka prompt 3.635,14). Semua kini **digantikan** oleh run protokol identik di sesi ini: test MAE 3.834,49 / R² 0.7383 dan CIS MAE 5.150,64 / R² 0.5410 (JSON `evaluasi_test`/`evaluasi_cis`). Tidak ada baris RF lagi yang dikutip dari sumber lama.

## 6. Catatan lain

- Setiap tabel `LAPORAN_AKHIR.md` punya keterangan dengan nama file + kunci JSON, sesuai prompt.
- Angka 157.632 disebut di §2.2 dengan sumber probe (`hasil/verify_cis_sql.txt`), bukan JSON run; seluruh angka run lain ada di `hasil_final.json`.
- Gambar sampul (`image1`) dipertahankan dari laporan sebelumnya; gambar 1–3 v3 tetap tidak dipakai.
- Skrip verifikasi G5 (`g5_report.py`, di root proyek): **308 pemeriksaan, 0 gagal** (angka tabel, angka naratif, turunan berformula, larangan angka lama).
- Notebook diregenerasi dari skrip (`transform_nb.py`, di root proyek): 28 sel, 19 penanda PROTOKOL, 16 penanda Output, 12/12 markdown bagian lengkap, tanpa error eksekusi; salinan notebook lama disimpan sebagai `Latih_Model_setara_prev.ipynb` di root proyek (dump isi lamanya di `nb_sources.txt`).
- Skrip diff G3/G4 (`g3_diff.py`, `g4_diff.py`) membandingkan seluruh pohon JSON secara rekursif (865 daun per file, abai `waktu_run`/`durasi_total_detik`/`durasi_detik`); baselinenya `hasil/hasil_final_runA.json` dan `hasil/hasil_final_script_run3.json`.
- Tidak ada angka yang dibulatkan atau diperkirakan di laporan; seluruh turunan dicantumkan rumusnya di audit ini.
