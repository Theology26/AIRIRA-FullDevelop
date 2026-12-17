# Status Gerbang

## Prompt saat ini: `Uji penjelasan hasil CIS, samakan perlakuan model, dan revisi laporan`

Tanggal: 16 Desember 2026. File kanonik `hasil/hasil_final.json` tidak berubah isinya (angka protokol utama sama persis dengan run sebelumnya).

| Gerbang | Isi | Status | Bukti |
| :---- | :---- | :---- | :---- |
| G5 | Angka laporan (tabel 1–9, naratif, turunan, larangan angka lama) dari `hasil_final.json` | **PASS** | `g5_report.py`: **315 pemeriksaan, 0 gagal** (gabungan G5+G7+G8) |
| G6 | Determinisme: mode full 2 run + mode shared 2 run | **PASS (IDENTIK)** | `g3_diff.py hasil/hasil_final_full1.json hasil/hasil_final_full2.json` → 865/865 daun, 0 selisih; `g3_diff.py hasil/hasil_ablation_shared_run1.json hasil/hasil_ablation_shared_run2.json` → 863/863 daun, 0 selisih; snapshot diagnostik shared1 byte-identik dengan `diagnostik_cis.json` hasil shared2 (sha256 `6731CAF4…`) |
| G7 | Setiap angka §4.7 berasal dari JSON post-hoc | **PASS** | bagian `## **4.7 Post-hoc CIS Analysis**` ada + label post-hoc; seluruh token angka cocok dengan `hasil_ablation_shared.json`, `diagnostik_cis.json`, dan `hasil_final.json` (rujukan Section/Table dinormalkan dulu) |
| G8 | Disclaimer, larangan superlatif, abstrak/kesimpulan bersih | **PASS** | frasa `does not change the main model` ada di laporan; 0 frasa terlarang (`strongest model`, `held up best`, dst.); abstrak dan kesimpulan masing-masing memuat kalimat CIS/dealer tanpa `best`/`strongest` |

Bukti A1 (angka full tidak berubah setelah penambahan mode shared/diagnostik): `g3_diff.py hasil/hasil_final_full1.json hasil/hasil_final_notebook.json` → **IDENTIK, 865/865 daun** (abai 3 field waktu).

Run: full1 848 dtk, full2 581 dtk, shared1 473 dtk, shared2 477 dtk; semuanya exit 0; log `hasil/log_full1.txt`, `log_full2.txt`, `log_shared1.txt`, `log_shared2.txt`. Salinan JSON: `hasil_final_full1/full2.json`, `hasil_ablation_shared_run1/run2.json`, snapshot `diagnostik_full.json` (blok full saja) dan `diagnostik_shared1.json`. `hasil/diagnostik_cis.json` (22.569 byte) = gabungan `[data_cis, definisi, full, parameter, shared]`; blok `full` + `data_cis` utuh setelah merge.

Hasil ablation (dilaporkan apa adanya, post-hoc): test sedikit turun (XGB MAE 3.485,90 → 3.684,58; R² 0,7737 → 0,7549), CIS membaik untuk semua model (RF R² 0,5410 → 0,6066; boosting dari −0,0045–0,1050 menjadi 0,4837–0,5495). Model utama TIDAK berubah.

Revisi laporan: label RF menjadi comparison model (abstrak, §2.5, §3.1, §3.2, §4.1, §4.2, tabel 4–5, kesimpulan), abstrak/kesimpulan tanpa superlatif + penyebab divergensi, §4.7 baru (tabel 10 ablation, tabel 11 MBE desil, sebaran harga, missing kategori, gradient desil/tahun, subset merek/model, pembagian penyebab: 3 didukung, 1 ditolak, 1 hipotesis), §5.2 (satu sumber dealer, rentang kurang 18,69–24,17 poin sebagai keterbatasan utama, cakupan ablation), §4.6 label Carsome, TOC + nomor halaman menyesuaikan.

## Prompt sebelumnya: `Selesaikan Deviasi Protokol, Bukti Audit, dan Revisi Laporan Akhir`

Tanggal: 16 Desember 2026. File kanonik: `hasil/hasil_final.json`, **ditulis langsung oleh eksekusi notebook** (`jupyter nbconvert`) dengan `waktu_run` 01:45:59+07:00, 462,6 detik; salinan ber-nama eksplisit: `hasil/hasil_final_notebook.json` (byte identik). Dua run skrip pembanding: 01:16:50 (462,1 detik, → `hasil/hasil_final_runA.json`) dan 01:26:41 (458,9 detik, → `hasil/hasil_final_script_run3.json`, log `log_run2.txt` "Total durasi: 459 detik").

## Ringkasan gerbang

| Gerbang | Isi | Status | Bukti |
| :---- | :---- | :---- | :---- |
| G1 | Rekonstruksi rantai Bab 3 pada `vehicles2.csv` | **PASS (0 selisih)** | 426.880 → 424.974 → 388.998 → 388.573 → 223.052 → kap $95.000,00 → 222.838 (latih 178.273 / test 44.565); semua angka ada di JSON `protokol.langkah_bersih` + `jumlah_baris`; audit `audit_angka.md` §3 |
| G2 | Hitungan bertahap CIS | **PASS** | JSON `protokol.langkah_cis`: 5.695.015 → 3.738.202 → 3.580.570 → 2.898.767 → 850.080; VIN campuran 53.577; probe independen `hasil/verify_cis_sql.txt` (termasuk 157.632 baris isNew false pada VIN campuran) |
| G3 | Determinisme dua run penuh | **PASS (IDENTIK)** | JSON run A vs run skrip kanonik: `g3_diff.py` 0 selisih, 865 daun (abai 3 field waktu); pasangan log `log_run1.txt`/`log_run2.txt` identik setelah normalisasi durasi |
| G4 | Notebooks = skrip | **PASS (IDENTIK)** | Notebook diregenerasi (`transform_nb.py`, 28 sel) dan dieksekusi penuh (`nbconvert`, tanpa error); JSON notebook (`hasil_final_notebook.json`, identik byte dengan `hasil_final.json`) vs JSON skrip (`hasil_final_script_run3.json`): `g4_diff.py` 865/865 daun, 0 selisih (abai 3 field waktu) |
| G5 | Angka laporan dari `hasil_final.json` | **PASS** | `g5_report.py`: **308 pemeriksaan, 0 gagal** (tabel 1–9, naratif, turunan berformula, larangan angka lama) |

## Keputusan §2.8 Deviasi Protokol

Karena G1–G4 lulus, **seksi §2.8 Deviasi Protokol tidak dibuat** di `LAPORAN_AKHIR.md`. Protokol dijalankan persis pada snapshot Bab 3 (`vehicles2.csv`, 426.880 baris) sehingga seluruh angka Bab 3 tereproduksi tanpa selisih; tidak ada deviasi yang perlu dilaporkan. Keputusan ini dicatat di sini sesuai instruksi prompt.

## Catatan pelaksanaan

1. **Data**: protokol dijalankan pada `dataset/vehicles2.csv` (426.880 baris, snapshot Bab 3). `dataset/vehicles.csv` (295.451 baris) adalah file berbeda (`audit_perbedaan.md` baris 21) dan tidak dipakai; catatan ini tetap disimpan di §2.1 dan §5.2 laporan.
2. **Backup notebook**: salinan notebook sebelum regenerasi disimpan sebagai `Latih_Model_setara_prev.ipynb` di root proyek; isi lama juga tercatat di `nb_sources.txt`. File asli tidak dihapus.
3. **Backup audit**: `audit_angka.md` lama (12.645 byte) disimpan sebagai `audit_angka_run_setara.md`.
4. **File baru**: `LAPORAN_AKHIR.md` (root), `hasil/hasil_final.json`, `hasil/log_run1.txt`, `hasil/log_run2.txt`, `hasil/verify_cis_sql.txt`, `verify_cis_sql.py`, `audit_angka.md` (tulis ulang), `status_gerbang.md` (file ini). File lama (`laporan_revisi.md`, `hasil/hasil_setara.json`, `hasil/log_setara.txt`, `docs/LAPORAN_AKHIR.md`) tidak diubah atau dihapus.
5. **Kalibrasi**: keputusan kalibrasi hanya dari set kalibrasi 31.192 baris (ambang 5 poin): CatBoost tidak_diterapkan (75,58%), XGBoost terapkan (72,31%, delta −472,48 / +606,58), LightGBM tidak_diterapkan (76,57%). Test dan CIS tidak dipakai untuk keputusan.
6. **Random Forest**: dijalankan dengan protokol, matriks, dan partisi yang sama persis (bukan kutipan lama), sehingga konflik sumber RF diselesaikan (lihat `audit_angka.md` §5).
7. **Verifikasi independen**: Tabel 9 lama diverifikasi baris per baris terhadap `runs/uji_silang_indonesia.json` sebelum digantikan (Langkah 4.1): cocok semua pada sumbernya; sumber itu sendiri berasal dari run protokol lama dan kini digantikan `evaluasi_carsome`.
8. **File verifikasi di proyek** (semua path relatif terhadap lokasi script, bisa dijalankan ulang di komputer lain; tidak ada path absolut):
   - `g3_diff.py`: bandingkan `hasil/hasil_final_runA.json` vs `hasil/hasil_final_script_run3.json` (perbandingan penuh seluruh daun JSON, abai 3 field waktu).
   - `g4_diff.py <A> <B>`: bandingkan dua JSON apa pun; jalankan dengan `python g4_diff.py hasil\hasil_final_script_run3.json hasil\hasil_final_notebook.json`.
   - `g5_report.py`: 308 pemeriksaan angka `LAPORAN_AKHIR.md` terhadap `hasil/hasil_final.json`.
   - `transform_nb.py`: pembangkit notebook dari `Latih_Model_Setara.py`.
   - **Provenance tiga JSON** (semua isi metric IDENTIK, hanya `waktu_run`/`durasi_total_detik`/`durasi_detik` berbeda):
     | File | Produsen | waktu_run | durasi |
     | :---- | :---- | :---- | :---- |
     | `hasil/hasil_final_runA.json` | skrip (JSON disimpan) | 01:16:50+07:00 | 462,1 dtk |
     | `hasil/hasil_final_script_run3.json` | skrip run kanonik | 01:26:41+07:00 | 458,9 dtk |
     | `hasil/hasil_final.json` = `hasil/hasil_final_notebook.json` | **notebook (nbconvert)** | 01:45:59+07:00 | 462,6 dtk |
   - Catatan: `hasil/log_run1.txt` berasal dari run skrip terpisah (selesai 01:08:18, "Total durasi: 467 detik"); JSON run itu tidak disimpan, tapi lognya identik dengan `log_run2.txt` setelah normalisasi durasi (118 baris, 0 beda).
   - Jalankan ulang: `python g3_diff.py`, `python g4_diff.py hasil\hasil_final_script_run3.json hasil\hasil_final_notebook.json`, `python g5_report.py`.

## Kesimpulan

**Prompt sebelumnya: G1: PASS. G2: PASS. G3: PASS. G4: PASS. G5: PASS.**  
**Prompt saat ini: G5: PASS (315 pemeriksaan). G6: PASS (IDENTIK). G7: PASS. G8: PASS.**  
Tidak ada gerbang yang gagal; tidak ada bagian yang dihentikan. Deliverable kedua prompt lengkap.
