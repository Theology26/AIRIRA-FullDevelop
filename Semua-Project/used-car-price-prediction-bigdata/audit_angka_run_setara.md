# Audit Angka: laporan_revisi.md

Audit ini mencocokkan setiap angka di `laporan_revisi.md` dengan sumbernya, sesuai BAGIAN A prompt (langkah 4 dan 5). Tanggal audit: 15 Desember 2026.

## 1. Sumber kanonik

| Sumber | Isi | Peran |
| :---- | :---- | :---- |
| `hasil/hasil_setara.json` | Output run final: meta, protokol, tuning, evaluasi_test, evaluasi_cis, evaluasi_baseline, analisis_fitur, analisis_segmen, tabel_akhir | Sumber utama hampir semua angka laporan |
| `hasil/log_setara.txt` | Log run final (bagian yang dicetak script) | Pendukung: proporsi split, urutan pembersihan, waktu |
| `docs/LAPORAN_AKHIR.md` baris 96 | Baris Random Forest v3 | Sumber baris RF di Tabel 4 (dipilih, lihat §6) |
| `runs/uji_silang_indonesia.json` | Hasil uji silang Carsome | Seluruh Tabel 9 |
| `audit_perbedaan.md` baris 21 | Catatan 295.451 vs 426.880 baris | §5.2 dan penjelasan selisih Bab 3 |
| Instruksi prompt (BAGIAN A) | Angka protokol Bab 3 final (222.838; 178.273; 44.565) | Dikutip sebagai rujukan Bab 3, bukan angka run |

Run final: 15 Desember 2026 22:36:43+07:00, durasi 227,0 detik, seed 42, 8 trial per model, early stopping 50, maksimum 1.500 pohon, Python 3.12.10.

Reproducibility (B8): script dijalankan dua kali penuh. `hasil/hasil_setara.json` dari run pertama (disalin ke file sementara) dibandingkan dengan run kedua setelah membuang `waktu_run`, `durasi_total_detik`, dan `durasi_detik` per trial: **IDENTIK** (selisih 0 bidang). Log run kedua yang tersimpan di `hasil/log_setara.txt`.

## 2. Tabel audit per lokasi laporan

Status: **cocok** = angka lama sudah benar dan tetap; **diganti** = angka lama diganti angka run; **dihapus** = angka lama dibuang; **turunan** = dihitung aritmetika dari angka run (dicantumkan rumusnya); **rujukan** = angka dari luar run dengan sumber eksplisit.

### Abstract

| Angka | Sumber | Status |
| :---- | :---- | :---- |
| 295,451 / 179,190 (Craigslist mentah/bersih) | JSON `protokol.jumlah_baris.craigslist_mentah/bersih` | diganti |
| 5,695,015 / 850,080 (CIS mentah/bersih) | JSON `cis_mentah/cis` | diganti |
| 128,939 / 14,176 / 35,893 (split) | JSON `fit/val/test` | diganti |
| MAE 3,723.26, R² 0.7605, MdAPE 18,27% | JSON `evaluasi_test.XGBoost.regresi` | diganti |
| selisih R² 0,0025 | turunan: 0,7605 − 0,7580 | turunan |
| MAE baseline 9,934.84; rentang 3,723,26–3,805,50 | JSON `evaluasi_baseline.test.mae`; `evaluasi_test` | diganti |
| cakupan 72,63%–76,95% | JSON `kuantil.cakupan_90` test | diganti |
| R² 0,2624–0,3892; cakupan 47,90%–54,83% (CIS) | JSON `evaluasi_cis`, `kuantil.cakupan_90` CIS | diganti |
| 68 listing Carsome | `runs/uji_silang_indonesia.json` `cakupan_pemetaan.baris_terpetakan` | cocok |

### Tabel 1 (Dataset)

| Angka | Sumber | Status |
| :---- | :---- | :---- |
| 295,451 / 179,190 / 13 fitur | JSON `jumlah_baris` + `fitur_numerik/kategori` (13 kolom Craigslist) | diganti |
| 5,695,015 / 850,080 / 10 fitur | JSON `jumlah_baris`; 10 fitur bersama = 2 numerik + 9 kategori − condition, title_status, size (kolom CIS yang tidak ada) | diganti |

Baris "Big Data (combined)" (6.121.895 / 1.051.451) dihapus karena tidak ada di protokol final.

### Tabel 2 (Split)

| Angka | Sumber | Status |
| :---- | :---- | :---- |
| 128,939 / 14,176 / 35,893 | JSON `fit/val/test` | diganti |
| Test share 20,0% | log (`proporsi: ... test 20.0%`) | diganti |
| Group overlap 0 | klaim asersi kode (GroupShuffleSplit, JSON `test_size`/`val_size`) | cocok |
| Kap 211,060,58; pengurangan 130 / 19 / 33 | JSON `batas_atas_p999`; turunan: selisih sebelum–sesudah kap dari log (129.069−128.939; 14.195−14.176; 35.926−35.893) | diganti + turunan |

Baris Big Data (755.921 / 84.369 / 211.161) dan angka lama Craigslist (138.117 / 24.068 / 40.308 / 19,91%) dihapus.

### Tabel 3 (Konfigurasi)

| Angka | Sumber | Status |
| :---- | :---- | :---- |
| Parameter terbaik ketiga model + val RMSE 7,497.97 / 7,529.32 / 7,535.16 | JSON `tuning.*.parameter_terbaik`, trial terkait `val_rmse` | diganti |

Seluruh konfigurasi v3 manual (2000 iterasi dst., kolom Big Data, GPU/CUDA) dihapus; tidak ada di run final.

### Tabel 4 (Test Craigslist)

| Angka | Sumber | Status |
| :---- | :---- | :---- |
| Mean baseline: 9,934.84 / 14,759.38 / −0.0003 / 59,92% / 18,47% | JSON `evaluasi_baseline.test` | diganti (median → rata-rata, sesuai prompt) |
| Rata-rata latih 15,511,62 | JSON `evaluasi_baseline.rata_latih` | diganti |
| XGBoost 3,723.26 / 7,222.28 / 0.7605 / 18,27% / 53,67% | JSON `evaluasi_test.XGBoost.regresi` | diganti |
| CatBoost 3,767.79 / 7,260.05 / 0.7580 / 18,64% / 52,72% | JSON `evaluasi_test.CatBoost.regresi` | diganti |
| LightGBM 3,805.50 / 7,227.08 / 0.7602 / 19,17% / 51.64% | JSON `evaluasi_test.LightGBM.regresi` | diganti |
| P95 terendah 12,636.15; bias terkecil +83.67 | JSON `p95_error`, `mbe` CatBoost | diganti |
| Random Forest 3,655.54 / 6,524.03 / 0.7460 / 17,38% / 55,51% | `docs/LAPORAN_AKHIR.md` baris 96 | rujukan (lihat §6) |

Angka lama (2.835 / 4.905 / 0.8564 dst., baseline median 9.287) dihapus.

### Tabel 5 (CIS)

| Angka | Sumber | Status |
| :---- | :---- | :---- |
| Baseline CIS: 8,751.99 / 12,521.05 / −0.1557 / 37,43% / 28,96% | JSON `evaluasi_baseline.cis` | diganti |
| XGBoost 6,149.21 / 9,102.97 / 0.3892 / 25,71% / 39,57% | JSON `evaluasi_cis.XGBoost.regresi` | diganti |
| CatBoost 6,624.99 / 9,628.20 / 0.3167 / 28,54% / 34.94% | JSON `evaluasi_cis.CatBoost.regresi` | diganti |
| LightGBM 7,040.48 / 10,003.26 / 0.2624 / 31,15% / 30.47% | JSON `evaluasi_cis.LightGBM.regresi` | diganti |

Tabel 5 lama adalah hasil Big Data (2.481 dst.) dan dihapus seluruhnya.

### Tabel 6 (Rentang kuantil)

| Angka | Sumber | Status |
| :---- | :---- | :---- |
| 6 baris (3 model × test/CIS): cakupan, lebar, pinball q10/q90 | JSON `evaluasi_test.*.kuantil`, `evaluasi_cis.*.kuantil` | diganti |

Angka lama CatBoost 77,85% / 79,87%, lebar 8.978,73 / 8.665,78, pinball 638,85 dst. dihapus (hanya CatBoost, data lama).

### Tabel 7 (Fitur) dan Tabel 8 (Segmen)

Keduanya tabel baru (pengganti Gambar 2 dan Gambar 3 yang dihapus). Seluruh angka dari JSON `analisis_fitur` (pangsa importance top-5 per model) dan `analisis_segmen.XGBoost` (n, MAE, MdAPE per pita harga dan tahun). Status: **diganti** (dari angka gambar lama: 38%/17%/6%, MdAPE 17,02%, MAE 1.926/2.268/2.907 yang semuanya dihapus).

### Tabel 9 (Carsome)

Seluruh angka (rasio 2.30/1.31/1.36; 1.90/1.22/1.37; MdAPE 130,21% dst.; cakupan 10,29%/14,71%; n=68, Honda 35, 609 listing, 11,17%) diverifikasi baris per baris terhadap `runs/uji_silang_indonesia.json` (`metrik_keseluruhan.varian_a` dan `varian_b`): **cocok**, tidak ada yang berubah. Nomor tabel bergeser dari 7 menjadi 9 karena penambahan Tabel 7 dan 8; isi seksi §4.6 tidak berubah.

### §2.2, §4.x, Bab 5, Bab 6

| Angka | Sumber | Status |
| :---- | :---- | :---- |
| 222.838 (lantai $100) | instruksi prompt §2.2 / protokol Bab 3 final; ditulis sebagai angka dokumentasi stage-1, bukan angka run lokal | rujukan |
| 179.190 hasil $100 pada file lokal | JSON `craigslist_bersih` | diganti |
| 426.880 baris snapshot | `audit_perbedaan.md` baris 21 | cocok |
| "batas $1.000–$95.000 dan tahun 1990–2026 tidak dipakai" | negasi protokol; sesuai kode (filter dihapus, B5) | cocok |
| USD 211.060,58 kap p999 | JSON `batas_atas_p999` | diganti |
| Selisih MAE 44,53 (1,20%) | turunan: 3.767,79 − 3.723.26; 44,53 ÷ 3.723,26 | turunan |
| Pangkasan baseline 62,53% | turunan: (9.934,84 − 3.723,26) ÷ 9.934,84 | turunan |
| 15 Desember 2026 (pelaksanaan protokol) | JSON `meta.waktu_run` | cocok |
| Kekurangan cakupan 7,37 / 4,80 / 3,05 poin | turunan: 80 − 72,63 / 75,20 / 76,95 | turunan |
| Selisih MAE 82,24 (Bab 6) | turunan: 3.805,50 − 3.723,26 | turunan |
| Bias CIS −4.207,28 s.d. −5.892,37 | JSON `mbe` evaluasi_cis | diganti |
| Rp 16.000/USD | `config.py` `USD_IDR` (konstanta aplikasi web) | cocok |
| Pemetaan cc → silinder; HTTP 200 | kode aplikasi Flask; hasil smoke test | cocok (deskriptif) |
| Seluruh angka literatur (0.903; 0.035; 3,41%; 0.973; dst.) | daftar referensi, tidak diubah (prompt langkah 4) | cocok |

### Angka v3/Big Data yang dihapus (prompt BAGIAN A langkah 3)

Hasil grep pada `laporan_revisi.md` (0 kemunculan untuk masing-masing): 202.493, 40.308, 211.161, 1.051.451, 848.958, 831.912, "median baseline", 3.900,10, 101.215, 20.141, 79.951, 3.891,66, "77 columns", "Big Data (combined)". Selain itu dihapus: seluruh metrik Big Data (0.9003 dst.), waktu latih v3 (34,81 s dst.), angka gambar 1–3, klaim "XGBoost terbaik" tanpa kualifikasi, angka §4.1 lama (0,8539–0,8564; 7,31; 69,5%; −0,5373 dst.), baseline median, dan "roughly half of the Illinois dealer rows" (tidak punya sumber di run).

## 3. Selisih terhadap Bab 3 final (prompt langkah 5)

| Metrik | Bab 3 final (prompt) | Run final | Selisih |
| :---- | :---- | :---- | :---- |
| Data latih | 178.273 | 128.939 | −49.334 |
| Validasi | 17.8xx (angka prompt tidak eksak) | 14.176 | sekitar −3.6xx |
| Uji | 44.565 | 35.893 | −8.672 |
| Total pasca-kap | 178.273 + 17.8xx + 44.565 ≈ 240.7xx | 179.008 | sekitar −61.7xx |
| Lantai $100 (pra-split) | 222.838 (snapshot 426.880) | 179.190 (file lokal 295.451) | −43.648 |
| CIS | 850.080 | 850.080 | **0 (cocok)** |

Penyebab utama: file `vehicles.csv` lokal sekarang 295.451 baris, bukan snapshot stage-1 426.880 (`audit_perbedaan.md` baris 21). Split memakai data yang lebih kecil sehingga ketiga partition lebih kecil; rasio test tetap 20%. Selisih dicatat, tidak disamarkan; laporan menulis angka run dan merujuk selisih ini di §5.2.

## 4. Status bug B1–B8 (Bagian B)

| No | Status | Keterangan |
| :---- | :---- | :---- |
| B1 | sudah sesuai | CIS tidak pernah masuk split: SQL CIS hanya untuk `evaluasi_cis` setelah model terkunci; split hanya dari data Craigslist |
| B2 | sudah sesuai | Random search 8 trial per model, seed 42, ruang parameter sama-sama acak; JSON `meta.n_iter = 8`, `random_state = 42` |
| B3 | sudah sesuai | Satu matriks 73 kolom dipakai ketiga model, termasuk CatBoost; JSON `protokol.jumlah_fitur_matriks = 73` |
| B4 | sudah sesuai | q10 dan q90 dilatih untuk ketiga model; JSON `pohon.q10/q90` per model |
| B5 | diperbaiki | Filter tahun (1990–2026) dan odometer (100–500.000) dihapus dari `bersihkan_craigslist`; lantai $100 dan kap p999 train; JSON `harga_min = 100.0`, `batas_atas_p999` |
| B6 | diperbaiki | SQL CIS: buang VIN `isNew` campuran (53.577 VIN, terverifikasi probe `verify_cis_sql.py`), filter harga [100, 95000] **sebelum** dedup, `ROW_NUMBER` total-order (seluruh kolom keluaran sebagai tiebreak) → tepat 850,080 baris, identik antar eksekusi |
| B7 | tidak berlaku | `grep` seluruh repo: `cis_ke_standar` dan variabel `cis` hanya ada di `Latih_Model_Colab.ipynb` dan `script\tahap1_gabung_bigdata.py`, bukan di `Latih_Model_Setara.py`. Script memetakan kolom CIS lewat fungsi inline `petakan_*` dan berjalan mandiri (terbukti: run penuh tanpa notebook). `cis_utils.py` tidak dibuat karena tidak ada yang perlu dipindahkan |
| B8 | diperbaiki | JSON menyimpan `meta`: waktu_run, versi Python, versi setiap pustaka, seed, n_iter, early stopping, maksimum pohon, durasi. Dua run penuh menghasilkan JSON identik (kecuali field waktu), lihat §1 |

## 5. Konflik sumber Random Forest (prompt BAGIAN A, butir RF)

Tiga angka RF berbeda pernah ada:

| Sumber | MAE | R² | Status |
| :---- | :---- | :---- | :---- |
| `runs/benchmark_semua_model.json` | 3.200,69 | 0,8283 | tidak dipakai (konflik tercatat) |
| `docs/LAPORAN_AKHIR.md` baris 96 | 3.655,54 | 0,7460 | **dipakai** (catatan record v3, diverifikasi baris 96) |
| Bab 3 final (prompt) | 3.635,14 | 0,7683 | tidak dipakai (tidak ada di file mana pun, tidak bisa diverifikasi) |

Keputusan: pakai `docs/LAPORAN_AKHIR.md` baris 96, tulis asalnya di keterangan Tabel 4, dan beri catatan bahwa RF tidak dijalankan ulang dengan protokol final sehingga barisnya tidak langsung dibandingkan.

## 6. Catatan lain

- Angka "53.577 VIN campuran" dan "179.190 = pembersih $100" berasal dari probe SQL terpisah (`verify_cis_sql.py`, `probe_counts.py`) yang dijalankan di sesi ini; angka 179.190 juga terkonfirmasi JSON run. 53.577 tidak dimasukkan ke laporan karena tidak ada di `hasil/` (prompt BAGIAN A langkah 1).
- Setiap tabel di `laporan_revisi.md` kini punya keterangan dengan nama file sumber, sesuai prompt struktur ("setiap tabel harus punya sumber file di keterangan").
- Gambar 1–3 dihapus (angka v3, tidak bisa direproduksi); gambar sampul (`image1`) dipertahankan.
- Angka turunan di §2 dicantumkan rumusnya; tidak ada angka yang dibulatkan atau diperkirakan.
