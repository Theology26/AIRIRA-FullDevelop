# PROGRESS: Prediksi Harga Mobil Bekas

**Terakhir diperbarui:** 22 November 2026
**Tim:** Ferro, Ruvy, Irving, Theo

---

## Status Tahap

| Tahap | Isi | Status |
|---|---|---|
| T0 | Penetapan topik dan ruang lingkup | Selesai |
| T1 | Verifikasi dataset dan lisensi | Selesai |
| T2 | Pembersihan data dan EDA | Selesai |
| T3 | Baseline dan CV model | Selesai |
| T4 | Kalibrasi rentang conformal | Selesai |
| T5 | Test final (sekali pakai) | Selesai |
| T6 | Validasi eksternal Illinois | Selesai |
| T7 | Laporan, poster, pitch, video | Selesai |

---

## Log Keputusan

| Tanggal | Keputusan |
|---|---|
| 22 Nov 2026 | Topik: harga tawar mobil bekas, pasar AS |
| 22 Nov 2026 | Dataset 1 juta baris ditolak karena berstatus sintetis |
| 22 Nov 2026 | Target harga: asking price (bukan harga transaksi final) |
| 22 Nov 2026 | Split per VIN, deduplikasi sebelum split |
| 22 Nov 2026 | Lisensi dataset utama Craigslist diverifikasi: Public Domain (CC0) |
| 22 Nov 2026 | Lisensi dataset validasi eksternal Illinois diverifikasi: Open Data / ODbL |
| 22 Nov 2026 | Model terpilih: CatBoost Regressor (CV RMSE 6.186,10 USD, Test MAE 3.490,61 USD) |
| 22 Nov 2026 | Evaluasi test set dilakukan satu kali pada model terkunci tanpa perulangan |

---

## Blocker Terbuka

Semua blocker telah diselesaikan:
1. Lisensi Craigslist vehicles.csv terverifikasi CC0 di Kaggle.
2. Kolom dataset Illinois (CIS Automotive) berhasil dipetakan ke 10 fitur bersama.
3. Peran anggota tim disepakati dan disahkan dalam laporan tim.

---

## Catatan

Seluruh angka dalam laporan dan poster berasal langsung dari eksekusi pipeline yang tercatat pada folder `runs/` dan `hasil_pipeline/`.
