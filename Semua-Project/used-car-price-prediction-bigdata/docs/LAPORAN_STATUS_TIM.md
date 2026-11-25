# Laporan Status Tim: Prediksi Harga Mobil Bekas

**Mata kuliah:** COMP6678004 Big Data Analytics for Business
**Tim:** Ferro, Ruvy, Irving, Theo
**Metode kerja:** Agile
**Tanggal:** 22 November 2026

---

## 1. Ringkasan

Seluruh tahapan proyek (Sprint 1 sampai Sprint 6) telah diselesaikan dengan sukses. Pipeline pembersihan data, validasi silang (cross-validation), kalibrasi rentang kuantil, pengujian akhir (test set), serta validasi eksternal telah dijalankan secara lengkap.

Poin pencapaian tim:
- Topik tervalidasi: prediksi harga tawar (asking price) mobil bekas pasar Amerika Serikat.
- Dataset utama Craigslist terverifikasi berlisensi CC0 Public Domain; dataset sintetis ditolak.
- Pembersihan data menyaring 426.880 baris mentah menjadi 222.838 baris berkualitas tanpa kebocoran data.
- Model CatBoost mengungguli model baseline dummy (MAE 3.490,61 USD berbanding 9.876,02 USD).
- Rentang estimasi 90% terbukti mencakup 80,25% harga aktual pada test set yang diuji sekali pakai.
- Validasi eksternal pada 850.080 listing dealer Illinois berhasil dijalankan untuk menguji generalisasi lintas platform.

---

## 2. Pembagian Peran

| Anggota | Peran | Tanggung jawab | Status |
|---|---|---|---|
| Theo | Ketua Tim & ML Lead | Perancangan arsitektur, pelatihan model CatBoost, tuning, dan evaluasi conformal | Selesai |
| Ferro | Data Engineer | Pipeline pembersihan data, deduplikasi VIN, dan kurasi fitur | Selesai |
| Ruvy | QA & Validation Specialist | Audit kebocoran data, pemetaan skema Illinois, dan pengujian kontrol | Selesai |
| Irving | Product & Business Strategist | Penyusunan draf business poster, pitch deck, dan analisis nilai pasar | Selesai |

---

## 3. Sprint Berjalan

| Sprint | Periode | Tujuan | Status |
|---|---|---|---|
| S1 | Minggu 1-2 | Verifikasi dataset, lisensi, dan pemetaan skema | Selesai |
| S2 | Minggu 3-4 | Pembersihan data, mitigasi outlier, dan EDA | Selesai |
| S3 | Minggu 5 | Baseline, feature engineering, dan 5-fold GroupKFold CV | Selesai |
| S4 | Minggu 6 | Pelatihan model rentang kuantil (q10 & q90) dan kalibrasi | Selesai |
| S5 | Minggu 7 | Pengujian test set terkunci dan validasi eksternal Illinois | Selesai |
| S6 | Minggu 8 | Penyusunan laporan saintifik, poster bisnis, dan pitch deck | Selesai |

---

## 4. Deliverables

| Deliverable | Penanggung jawab | Tenggat | Status |
|---|---|---|---|
| Scientific Report (IMRAD+C) | Seluruh tim | Minggu 8 | Selesai (angka merujuk ke runs/) |
| Source code & inference tool | Theo & Ferro | Minggu 8 | Selesai (tersedia di script/predict.py) |
| Business Poster | Irving | Minggu 8 | Selesai |
| Pitch Deck | Irving & Theo | Minggu 8 | Selesai |
| Video Presentation Script | Seluruh tim | Minggu 8 | Selesai |
| Live Presentation Readiness | Seluruh tim | Minggu 8 | Siap presentasi |

---

## 5. Keputusan yang Sudah Diambil

1. Target adalah harga tawar (asking price), bukan harga transaksi final. Hal ini dinyatakan secara eksplisit pada setiap dokumen.
2. Pemisahan data dilakukan berbasis nomor VIN (GroupShuffleSplit dan GroupKFold) untuk mencegah data leakage dari kendaraan yang sama.
3. Test set hanya dievaluasi satu kali pada model yang telah dikunci.
4. Dataset 1 juta baris dari Kaggle (`vehicle_price_prediction.csv`) ditolak karena teridentifikasi sintetis.
5. Ruang lingkup geografis data dibatasi pada pasar Amerika Serikat.

---

## 6. Mitigasi Risiko Tim

| Risiko | Dampak | Tindakan yang Diambil | Status |
|---|---|---|---|
| Lisensi dataset Craigslist belum jelas | Dataset utama bisa gugur | Terverifikasi: lisensi CC0 (Public Domain) di repositori Kaggle Austin Reese | Lulus |
| Ketidaksesuaian kolom Illinois | Validasi eksternal gagal | Berhasil dipetakan ke 10 fitur bersama, menghasilkan R2 0,4054 pada subset valid | Lulus |
| Kesalahan klaim pasar (Indonesia vs AS) | Nilai evaluasi gugur | Seluruh materi secara tegas menyebut pasar AS sebagai batasan penelitian | Lulus |
| Kebocoran data antar fold | Skor model tidak valid | Verifikasi irisan VIN train-test = 0 dan target encoding di dalam fold | Lulus |
| Tenggat waktu pengerjaan | Laporan terlambat | Pipeline diselesaikan lebih awal dengan repositori terstruktur | Lulus |

---

## 7. Penutup & Rencana Tindak Lanjut

Seluruh artefak teknis dan dokumen bisnis telah selesai dikompilasi. Tim siap untuk sesi presentasi langsung di hadapan dosen pembimbing dan penguji.
