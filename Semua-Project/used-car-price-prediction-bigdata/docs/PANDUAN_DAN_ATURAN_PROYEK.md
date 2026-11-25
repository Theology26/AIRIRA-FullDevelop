# PANDUAN DAN ATURAN TERPADU PROYEK: CAR PRICE AI

Dokumen ini merupakan konsolidasi tunggal dari seluruh aturan kerja, standar mutu penulisan (Anti-AI-Slop), protokol integritas data machine learning, dan panduan operasional teknis dalam repositori Car Price.

---

## 1. Standar Mutu Penulisan (Protokol Anti-AI-Slop)

Seluruh luaran teks, laporan, slide, komentar kode, dan dokumentasi teknis wajib mematuhi ketentuan berikut:

### 1.1 Tanda Baca dan Simbol
- **Dilarang memakai em-dash.** Gunakan tanda koma, kurung, titik dua, atau pecah menjadi dua kalimat.
- **Dilarang memakai barisan emoji** untuk poin daftar (bullet point).
- **Normalkan tanda kutip:** Jangan gunakan tanda kutip lengkung pada berkas teks polos atau kode.

### 1.2 Kosakata dan Frasa Klise yang Dilarang
- **Kata kerja terlarang:** menyoroti, menggarisbawahi, memfasilitasi, mengoptimalkan, memanfaatkan, mengakselerasi.
- **Kata sifat pengembung:** komprehensif, holistik, transformatif, krusial, esensial, fundamental, inovatif, signifikan.
- **Klaster klise:** 'tidak dapat dipungkiri', 'tak terelakkan', 'transformasi digital', 'optimalisasi proses', 'ekosistem' (secara figuratif), 'pilar utama', 'fondasi penting'.
- **Penghubung birokratis:** Dilarang menggunakan 'yang mana' atau 'di mana' sebagai penghubung klausa relatif (ganti dengan 'yang'). Hindari tumpukan 'selain itu', 'oleh karena itu', 'sehubungan dengan itu'.

### 1.3 Struktur dan Ritme Kalimat
- **Larangan Contrast Framing:** Hindari pola 'bukan sekadar X melainkan Y', 'tidak hanya X tetapi juga Y'. Tuliskan substansi fakta Y secara langsung.
- **Variasi Ritme (Cadence):** Dilarang menulis tiga kalimat berurutan dengan panjang yang seragam. Padukan kalimat pendek dengan kalimat beranak cabang secara sengaja.
- **Hindari Rule of Three Refleksif:** Jangan membuat daftar tiga butir secara berulang-ulang tanpa alasan substantif.
- **Tanpa Basa-Basi:** Hilangkan pembuka klise ('Tentu!', 'Pertanyaan bagus!') dan penutup berlebihan ('Semoga membantu!'). Paparkan data dan hasil secara langsung.

---

## 2. Protokol Integritas Data & Anti-Kebocoran (Anti-Data Leakage)

1. **Keaslian Angka:** Seluruh angka metrik (MAE, RMSE, R², cakupan rentang, lebar rentang, pinball loss) wajib diambil langsung dari berkas eksekusi pada folder `runs/` atau `hasil_pipeline/`. Dilarang mengutip angka dari ingatan atau estimasi buatan.
2. **Pemisahan Berbasis Identitas Kendaraan (VIN):** Seluruh pemisahan data (GroupShuffleSplit dan 5-fold GroupKFold) wajib menggunakan nomor identifikasi kendaraan (VIN). Irisan VIN antara data latih dan data uji wajib tepat sama dengan nol.
3. **Isolasi Test Set:** Data uji (test set) hanya dievaluasi tepat satu kali setelah model dan hyperparameter dikunci secara permanen.
4. **Transformasi di Dalam Fold:** Perhitungan statistik ringkasan, imputasi nilai tengah, dan batas outlier harga persentil 99,9 hanya dihitung dari data latih, bukan dari seluruh data atau data uji.
5. **Independensi Fitur:** Tidak boleh ada variabel fitur yang diturunkan langsung dari harga target.

---

## 3. Tata Kelola Tim & Pelaksanaan Proyek (Agile)

| Anggota Tim | Peran Utama | Tanggung Jawab Operasional |
|---|---|---|
| Theo | Ketua Tim & ML Lead | Arsitektur model CatBoost, tuning hyperparameter, evaluasi kuantil |
| Ferro | Data Engineer | Pipeline pembersihan data mentah, deduplikasi VIN, kurasi fitur |
| Ruvy | QA & Validation Specialist | Audit kebocoran data, pemetaan skema Illinois, validasi eksternal |
| Irving | Product & Business Strategist | Penyusunan draf business poster, pitch deck, analisis nilai pasar |

---

## 4. Panduan Eksekusi Teknis & Modul Inferensi

Repositori menyediakan skrip inferensi terpadu yang dapat dijalankan langsung:

```bash
# Menjalankan 3 sampel kendaraan uji bawaan
python script/predict.py --contoh

# Menjalankan mode interaktif tanya-jawab di terminal
python script/predict.py --interaktif

# Menjalankan prediksi langsung dengan spesifikasi kustom
python script/predict.py --merek toyota --model camry --tahun 2018 --km 60000 --kondisi good --harga 18500

# Menjalankan evaluasi model pada data uji
python script/evaluasi.py
```

Luaran sistem menyajikan:
- Harga rekomendasi wajar (titik tengah CatBoost).
- Rentang estimasi wajar 90% (kuantil bawah q10 dan kuantil atas q90).
- Konversi nilai ganda dalam USD dan Rupiah (kurs Rp 16.000 / USD).
- Evaluasi posisi listing pengguna: `[WAJAR]`, `[DI_BAWAH_RENTANG]`, atau `[DI_ATAS_RENTANG]`.
- Penafian transparan bahwa model memprediksi harga tawar pasar Amerika Serikat.

---

## 5. Indeks Dokumen Terkait di Folder `docs/`

- [Blueprint_Perusahaan_CarPrice.md](file:///d:/car_price_ai/docs/Blueprint_Perusahaan_CarPrice.md): Dokumen strategi bisnis, unit economics, matriks MoSCoW, dan KPI divisi.
- [PANDUAN_TRAINING_ML_UsedCar.md](file:///d:/car_price_ai/docs/PANDUAN_TRAINING_ML_UsedCar.md): Rincian teknis langkah pelatihan dan kalibrasi rentang.
- [Laporan_Pengujian.md](file:///d:/car_price_ai/docs/Laporan_Pengujian.md): Rincian tabel evaluasi CV, test set 95% bootstrap CI, dan analisis segmen.
- [LAPORAN_AKHIR.md](file:///d:/car_price_ai/docs/LAPORAN_AKHIR.md): Laporan ilmiah akademik lengkap (IMRAD).
- [Poster_Bisnis_Draft.md](file:///d:/car_price_ai/docs/Poster_Bisnis_Draft.md): Desain poster bisnis dan naskah presentasi 3 menit.
- [LAPORAN_STATUS_TIM.md](file:///d:/car_price_ai/docs/LAPORAN_STATUS_TIM.md): Laporan kemajuan sprint tim.
- [PROGRESS.md](file:///d:/car_price_ai/docs/PROGRESS.md): Rekap status tahapan proyek T0 sampai T7.
