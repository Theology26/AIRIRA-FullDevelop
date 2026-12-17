# Simulasi Sidang: Dosen vs Kamu

Persiapan viva berdasarkan file asli project: `Latih_Model_setara.ipynb` (28 sel), `Latih_Model_Setara.py`, aplikasi Flask, dan `LAPORAN_AKHIR.md`. Jawaban disusun singkat, bahasa normal.

---

## Topik A: Code di Notebook (pengalaman dosen sebelumnya memang nanya ini)

**Q: Jelaskan alur code di notebook ini dari atas ke bawah.**
A: Ada 5 blok besar: (1) load config + daftar fitur; (2) bersihkan 2 dataset pakai DuckDB; (3) split data berbasis VIN, bikin matriks fitur (encoding), lalu training + tuning 4 model; (4) evaluasi di uji, kalibrasi rentang harga, uji ke data dealer dan data Indonesia; (5) simpan semua hasil ke JSON + bikin diagnostik.

**Q: Fungsi `susun_fitur` itu ngapain?**
A: Dia ambil kolom-kolom mentah sesuai daftar fitur (13 kolom untuk training, 10 untuk data dealer), lalu ubah jadi format yang bisa dimakan model. Di mode `shared`, cuma 10 kolom yang dipakai bersama dua sumber — itu kunci ablation post-hoc.

**Q: Kenapa high-cardinality (manufacturer, model) pakai target encoding, bukan one-hot?**
A: One-hot untuk "model mobil" bisa bikin ratusan kolom kosong dan jarang muncul (sparse). Target encoding ringkas jadi 1 angka per kategori. Supaya aman dari bocor (leakage), encoding-nya dihitung pakai 5-fold out-of-fold, jadi baris tidak pernah "melihat" labelnya sendiri.

**Q: Kenapa CatBoost juga dipaksa pakai matriks yang sama, padahal dia bisa langsung makan kategori?**
A: Supaya adil. Kalau CatBoost pakai keunggulan native-nya dan yang lain tidak, perbandingannya tidak apples-to-apples. Satu matriks, satu perlakuan — itu inti protokol "equal treatment".

**Q: Tuning-nya gimana?**
A: Tiap model dapat budget 8 percobaan kombinasi hyperparameter (random state dikunci 42), skornya RMSE di validation, yang terbaik dipakai. Early stopping 50 round, maksimal 1.500 pohon.

**Q: Split-nya kenapa ribet pakai VIN, bukan acak aja?**
A: Karena listing yang sama bisa muncul berulang (repost). Kalau split acak, mobil yang sama bisa masuk training DAN test → skor jadi kebohongan. Dikelompokkan per VIN, satu mobil hanya boleh di satu sisi.

**Q: Fungsi kalibrasi rentang harga itu ngapain?**
A: Rentang q10–q90 dihitung, lalu dicek di irisan kalibrasi (31.192 baris yang tidak pernah dipakai training). Kalau cakupannya meleset >5 poin dari 80%, ekor rentangnya digeser sesuai selisih. Test dan data dealer tidak dipakai untuk keputusan ini — biar tidak curang.

**Q: Blok diagnostik yang terakhir (post-hoc) itu bagian dari model utama?**
A: Tidak. Itu analisis tambahan setelah angka protokol dikunci, statusnya post-hoc, tidak mengubah model atau hasil utama. Cuma buat menjawab "kok hasilnya bisa beda".

---

## Topik B: Dataset (wajib hafal, ini pasti ditanya)

**Q: Kenapa pakai 2 dataset? Jelaskan.**
A: `vehicles2.csv` (426.880 baris) = listing Craigslist (penjual pribadi) untuk **training**. Dataset dealer CIS dari Kaggle (5.695.015 baris) **hanya untuk validasi eksternal** — mengukur apakah model pindah domain dengan baik. Tidak pernah dipakai training, sesuai proposal.

**Q: Bedanya apa kedua data itu?**
A: Craigslist: penjual pribadi, ada condition/title_status/size. Dealer: inventaris dealer, kolom itu tidak ada, harganya rata-rata lebih tinggi, mobilnya lebih baru. Persis perbedaan yang nanti jadi penyebab penurunan akurasi.

**Q: Dataset dealer itu apa, dari mana?**
A: "Large Car Dataset" (cisautomotiveapi) dari Kaggle, listing mobil bekas dealer Amerika. 5,7 juta baris mentah.

**Q: Kenapa yakin data kamu bersih?**
A: Tiap tahap pembersihan dihitung dan dicatat (426.880 → 424.974 → 388.998 → 388.573 → 223.052 → 222.838), diverifikasi ulang pakai query SQL independen, dan ada file audit angka. Semua angka di laporan dicek otomatis terhadap JSON hasil run (315 pemeriksaan, 0 gagal).

---

## Topik C: Data Processing — "kok hapus banyak banget?"

Kunci jawabannya: **yang dihapus itu baris rusak/duplikat, bukan baris "nggak penting".**

**Q: Dari 5,7 juta cuma sisa 850 ribu. Ke mana aja 85% datanya?**
A: Terurai jelas:
- **1.956.813 baris mobil baru** → ini riset mobil **bekas**, mobil baru bukan populasi target;
- **157.632 baris VIN campuran** → satu VIN nunjuk ke banyak mobil, data tidak bisa dipercaya;
- **681.803 baris harga tidak wajar** (0 atau ekstrem) → label-nya sampah, kalau dilatih model jadi belajar nebak sampah;
- **2.048.687 baris duplikat** → listing dealer yang sama muncul berulang.

Sisa 850.080 = bersih.

**Q: Craigslist juga setengah hilang (426.880 → 222.838)?**
A: Iya, dan penyebab terbesarnya **duplikat: 165.521 baris** (388.573 → 223.052). Data scraping Craigslist itu penuh repost. Sisanya: 35.976 baris harga di bawah $100 dan ratusan harga ekstrem di atas p999. Yang tersisa 52% — dan itu yang benar-benar jadi 223.052 listing unik.

**Q: Kenapa nggak sekalian buang aja kolom yang nggak penting, daripada buang baris sebanyak itu?**
A: Karena ini dua hal beda. **Kolom** = fitur (yang tidak penting boleh dibuang, dan memang kami buang untuk data dealer: condition, title_status, size tidak ada di sana). **Baris** = contoh latihan. Baris yang dihapus itu duplikat dan label rusak — bukan "kolom nggak kepakai", tapi "contoh bohong". Menyimpannya justru bikin model hafal mobil yang sama dan skor uji jadi palsu.

**Q: Bukti kalau pembuangan itu nggak asal-asalan?**
A: Semua angka tiap tahap ada di JSON protokol, dicek gerbang G1 (0 selisih) dan diaudit SQL independen. Dan keputusan split-nya juga menjaga: satu VIN tidak pernah terbelah antara train dan test.

**Q: Kalau data dihapus gitu, nggak sayang?**
A: Lebih sayang kalau modelnya belajar dari data duplikat. 850 ribu baris dealer itu tetap data besar — cukup untuk evaluasi eksternal yang kuat.

---

## Topik D: Model & Evaluasi

**Q: Kenapa 3 boosting + 1 Random Forest?**
A: Tiga boosting (XGBoost, CatBoost, LightGBM) = model utama setara. RF = pembanding non-boosting dengan budget sama, biar kelihatan apakah boosting memang lebih baik (di uji: iya tipis; di dealer: RF justru paling tahan).

**Q: Model terbaik yang mana?**
A: Di data uji tidak ada pemenang mutlak: XGBoost MAE terbaik (3.485,90), CatBoost R²/RMSE terbaik (0,7739 / 6.163,81), selisihnya kecil dan tidak diuji signifikansinya. Jadi jangan klaim "yang terbaik" — pilihannya tergantung metrik.

**Q: Kenapa hasil di data dealer jelek?**
A: Karena beda domain: median harga dealer 17.788 vs 10.999 USD, mobilnya lebih baru, dan 3 kolom fitur tidak ada di sana. Post-hoc-nya membuktikan: buang 3 kolom itu dari training → R² dealer naik semua model (RF 0,54 → 0,61). Jadi kegagalannya bisa dijelaskan, bukan misteri.

**Q: Model ini udah layak dipakai dealer?**
A: Belum, dan itu disampaikan jujur di laporan. Yang sudah jadi: ukuran seberapa jauh transfernya + diagnosis apa yang harus diperbaiki (training ulang dengan data dealer + isi kolom yang hilang).

---

## Topik E: Dashboard Web

**Q: Dashboard-nya kerja apa?**
A: Flask: user isi spesifikasi mobil + harga beli → 3 model memprediksi → konsensus = median ketiganya, plus rentang q10–q90, plus estimasi untung/rugi terhadap harga beli.

**Q: Kenapa konversi Rp 16.000/USD?**
A: Kurs tetap yang didokumentasikan, supaya aplikasi tidak bergantung API luar. Ini keterbatasan yang ditulis di laporan, bukan disembunyikan.

**Q: Testing-nya udah?**
A: Smoke test endpoint health/home/prediksi → HTTP 200. Test-nya membuktikan aplikasi jalan, bukan akurasinya untuk Indonesia — itu juga ditulis di laporan.

**Q: Kenapa cc mesin dikonversi ke jumlah silinder?**
A: Karena model dilatih dengan fitur "cylinders", bukan cc. Pemetaan (≤1.000 cc → 3 silinder, dst) ada di code dan dijelaskan di laporan.

---

## Topik F: Pertanyaan "pembunuh" — siapkan ini

**Q: Ini big data? Spark-nya mana?**
A: Skalanya big data (6,1 juta baris mentah, tahap pembersihan bertahap, JSON hasil ratusan KB). DuckDB dipilih karena menangani skala ini cepat di satu mesin; distributed computing tidak menambah nilai untuk data seukuran ini. Keputusan teknis, bukan keterbatasan.

**Q: Kenapa cuma 8 trial tuning?**
A: Budget sengaja sama ke semua model (fairness), dan 8 sudah cukup dapat konfigurasi yang kompetitif (RMSE 5.960–6.481, berdekatan). Ini tercatat sebagai keterbatasan.

**Q: Kenapa nggak pakai deep learning?**
A: Data tabular dengan fitur kategori — gradient boosting adalah standar untuk tipe ini, dan pertanyaan risetnya memang perbandingan boosting + rentang kuantil, bukan arsitektur neural.

**Q: Angka mana yang kamu jamin benar?**
A: Semua angka di laporan dicek otomatis terhadap JSON hasil run (315 pemeriksaan, 0 gagal), determinisme dua run identik (865/865 daun), dan ada audit provenance. Angka post-hoc juga dicek terhadap JSON-nya sendiri.

**Q: Kalau saya tanya kamu ubah 1 hal di project ini, apa?**
A: Bagian business implications-nya. Secara teknis sudah kuat; yang perlu diperkuat adalah menerjemahkan error ke bahasa bisnis (meleset USD 7.000 berarti apa buat dealer).

---

## Peta code (buat dijelaskan kalau dosen nunjuk file)

| Blok | Isi | Penjelasan 1 kalimat |
| :---- | :---- | :---- |
| Config & fitur | daftar kolom, path, `FEATURE_SET` | nyetel pakai 77 kolom (full) atau 10 kolom bersama (shared) |
| Pembersihan | SQL DuckDB bertahap | buang mobil baru, harga rusak, duplikat; hitung tiap tahap |
| Split VIN | kelompokkan per VIN → train/val/test | cegah mobil sama bocor ke dua sisi |
| Encoding | OOF target encoding + one-hot | ubah teks jadi angka tanpa bocor label |
| Training & tuning | 8 trial, early stopping | cari konfigurasi terbaik secara adil |
| Kuantil & kalibrasi | q10/q90 + geser ekor di irisan 31.192 baris | bikin rentang 80% yang jujur |
| Evaluasi | MAE/RMSE/R²/MdAPE/Within±20% | ukur di uji, dealer, dan Carsome |
| Diagnostik post-hoc | sebaran harga, missing, MBE desil/tahun | jelasin kenapa hasil dealer beda |
| Simpan hasil | `hasil_final.json` + log | semua angka laporan bersumber dari sini |

---

## Appendix: Jawaban 5 Pertaski Riset (§1.3)

**RQ1 — Performa XGBoost, CatBoost, LightGBM (+ RF pembanding) di split VIN-grouped:**
Ketiga boosting praktis seri dan unggul: R² 0,7705–0,7739 di 44.565 listing uji. XGBoost MAE terendah (USD 3.485,90), CatBoost RMSE/R² terbaik (USD 6.163,81 / 0,7739), LightGBM di tengah (USD 3.551,85 / 0,7705). RF pembanding sedikit di belakang (MAE 3.834,49, R² 0,7383). Selisih antar boosting kecil (MAE spread USD 65,95) dan tidak diuji signifikansinya.

**RQ2 — Akurasi lintas metrik:**
MdAPE 16,62%–17,17%, Within ±20% 55,75%–57,15% (≈1 dari 2 listing meleset >20%), MedAE/P95/bias juga dilaporkan; XGBoost memangkas MAE baseline rata-rata USD 9.751,54 sebesar 64,25%. Konsisten: tak ada satu pemenang mutlak di semua metrik.

**RQ3 — Transfer ke data dealer CIS (850.080 baris, tak pernah dipakai training):**
Jatuh tajam. Boosting: R² −0,0045–0,1050, MAE 7.938,53–8.648,87, bias −7.425 sampai −8.268 USD (sistematis meremehkan), cakupan 55,83%–61,31%. RF paling tahan (R² 0,5410). Kesimpulan: model Craigslist tidak transfer baik ke inventaris dealer.

**RQ4 — Cakupan rentang 10–90 dan kalibrasi:**
Belum capai 80%: mentah 72,16%–76,87% di uji (kurang 3,13–7,84 poin). Kalibrasi pada irisan terpisah (31.192 baris, ambang 5 poin) hanya mengubah XGBoost → 79,82% (hampir tepat); CatBoost/LightGBM dibiarkan. Di dealer rentang jauh lebih buruk: kurang 18,69–24,17 poin.

**RQ5 — Transfer ke listing Indonesia (eksploratif, 60 listing Carsome):**
Berhasil untuk menunjukkan ketidakcocokan: semua model memprediksi di atas harga daftar (rasio median 1,24–1,42 di varian A; mendekati 1 di varian B dengan asumsi tahun 2023), cakupan rentang 28,33%–71,67%. Kesimpulan: perlu training ulang pada data lokal sebelum dipakai di Indonesia.

**Bonus (post-hoc, §4.7):** penurunan ke dealer sebagian besar bukan karena kosakata tak terlihat (hanya 1,90% baris), melainkan geseran harga + tahun + kolom hilang — dibuktikan ablation: buang 3 kolom itu menaikkan R² CIS semua model (mis. RF 0,5410 → 0,6066) dengan biaya uji kecil.

---

## Tips sidang

- Kalau belum yakin soal detail code, jangan ngarang — bilang "di blok X fungsinya begini" dan arahkan ke fungsi yang kamu paham. Dosen lebih suka jawaban jujur "ini yang saya tahu" daripada tebakan yang ketahuan.
- Klaim terkuat kamu: **model yang akurat di domainnya bisa gagal total di domain lain, dan kamu bisa membuktikan mengapa** (bukan cuma melaporkannya).
- Jangan sebut model sebagai "yang terbaik" tanpa konteks metrik.
- Kegagalan transfer + diagnosanya adalah bahan diskusi paling menarik — bawa ke sana kalau ada ruang.
