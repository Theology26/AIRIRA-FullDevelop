# PANDUAN DAN ATURAN TERPADU PROYEK: CAR PRICE AI / AIRIRA

Dokumen ini merupakan konsolidasi aturan kerja, standar mutu penulisan (Anti-AI-Slop), protokol integritas data machine learning, dan panduan operasional teknis dalam repositori CarPrice AI.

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

1. **Keaslian Angka:** Seluruh angka metrik (`MAE`, `RMSE`, `MedAE`, `R²`, `Adj. R²`, `MAPE`, `MdAPE`, `sMAPE`, `RMSLE`, `Within ±15%/±20%`, `P95 Error`, `MBE`, `Cakupan 80%`, `Pinball Loss`) wajib diambil langsung dari berkas eksekusi pada folder `runs/`, `model/`, atau `hasil/hasil_setara.json`. Dilarang mengutip angka dari ingatan atau estimasi buatan.
2. **Pemisahan Berbasis Identitas Kendaraan (VIN):** Seluruh pemisahan data (`bagi_data_grup()` di `script/tahap2_fitur.py`) wajib menggunakan nomor identifikasi kendaraan (VIN) ke dalam tiga partisi (`Train Fit`, `Validation`, `Sacred Test`). Irisan grup antar seluruh partisi wajib tepat sama dengan nol.
3. **Isolasi Test Set:** Data uji (`Sacred Test`) hanya dievaluasi tepat satu kali setelah model dan hyperparameter dikunci.
4. **Transformasi di Dalam Partisi Fit:** Perhitungan median numerik, 5-fold *GroupKFold Target Encoding*, *Frequency Encoding*, dan kosakata *One-Hot* hanya dihitung dari `Train Fit`, lalu diterapkan ke `Validation`, `Sacred Test`, dan inferensi melalui `preprocessor_artifacts.json`.
5. **Independensi Fitur:** Tidak boleh ada variabel fitur yang diturunkan langsung dari harga target pada saat inferensi.
6. **Isolasi CIS pada Pengujian Setara:** Dataset CIS hanya boleh dipakai sebagai validasi eksternal yang dievaluasi satu kali setelah model terkunci, tidak pernah untuk latih, tuning, atau pemilihan fitur.

---

## 3. Tata Kelola Tim & Pelaksanaan Proyek (Agile)

| Anggota Tim | Peran Utama | Tanggung Jawab Operasional |
|---|---|---|
| Theo | Ketua Tim & ML Lead | Arsitektur model CatBoost/XGBoost/LightGBM, tuning hyperparameter, evaluasi kuantil |
| Ferro | Data Engineer | Pipeline pembersihan data mentah v3, deduplikasi VIN, kurasi fitur, integrasi web AIRIRA |
| Ruvy | QA & Validation Specialist | Audit kebocoran data 3-partisi, pemetaan skema Illinois, verifikasi metrik multi-dimensi |
| Irving | Product & Business Strategist | Penyusunan draf business poster, pitch deck, analisis nilai pasar |

---

## 4. Panduan Eksekusi Teknis & Modul Inferensi

Skrip inferensi dan aplikasi web terpadu dapat dijalankan langsung:

```powershell
# Menjalankan komparasi Craigslist v3 vs Big Data v3
python script/tahap4_evaluasi.py

# Menjalankan sampel kendaraan uji CLI (varian Craigslist & Big Data)
python script/tahap5_prediksi.py --contoh
python script/tahap5_prediksi.py --model bigdata --contoh

# Menjalankan prediksi langsung dengan spesifikasi kustom
python script/tahap5_prediksi.py --tahun 2019 --pabrikan toyota --tipe_mobil camry --km 65000 --kondisi good --harga_listing 18500

# Menjalankan server web AIRIRA (dari folder AIRIRA-Web)
python server.py

# Menjalankan pengujian penyetaraan 3 model (lokal)
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute Latih_Model_setara.ipynb --output Latih_Model_setara_tereksekusi.ipynb

# Menjalankan pengujian setara di Google Colab
# 1. Unggah Latih_Model_setara.ipynb ke Google Drive
# 2. Mount Drive lalu set ROOT ke folder proyek
# 3. Jalankan sel Setup (fallback config.py -> SimpleNamespace) lalu Run All
```

Luaran sistem menyajikan:
- Estimasi konsensus tiga model (`CatBoost`, `XGBoost`, `LightGBM`) pada varian Craigslist, atau titik tengah plus interval nominal 80% (`q10` dan `q90`, sekitar 8 dari 10 mobil sejenis) pada varian Big Data.
- Konversi nilai dalam USD dan Rupiah (kurs Rp 16.000 / USD).
- Evaluasi posisi listing pengguna: `WAJAR`, `DI_BAWAH_RENTANG`, atau `DI_ATAS_RENTANG`.
- Penafian bahwa model dilatih pada harga tawar pasar Amerika Serikat.

---

## 5. Indeks Dokumen Terkait di Folder `docs/`

- [Blueprint_Perusahaan_CarPrice.md](./Blueprint_Perusahaan_CarPrice.md): Dokumen strategi bisnis, unit economics, matriks MoSCoW, dan KPI divisi.
- [PANDUAN_TRAINING_ML_UsedCar.md](./PANDUAN_TRAINING_ML_UsedCar.md): Rincian teknis langkah pelatihan v3, split 3-partisi, dan metrik lengkap.
- [PANDUAN_PRESENTASI_BIGDATA.md](./PANDUAN_PRESENTASI_BIGDATA.md): Panduan presentasi Big Data 4V dan tanya jawab penguji.
- [Laporan_Pengujian.md](./Laporan_Pengujian.md): Rincian tabel benchmark Craigslist v3 dan Big Data v3 beserta tautan grafik.
- [LAPORAN_TRAINING.md](./LAPORAN_TRAINING.md): Rincian parameter, hasil validasi vs test, dan metrik lengkap.
- [LAPORAN_AKHIR.md](./LAPORAN_AKHIR.md): Laporan ilmiah akademik lengkap (IMRAD).
- [Poster_Bisnis_Draft.md](./Poster_Bisnis_Draft.md): Desain poster bisnis dan naskah presentasi 3 menit.
- [PITCH_DECK.md](./PITCH_DECK.md): 10 slide pitch deck dengan poin slide dan naskah presentasi per halaman.
- [LAPORAN_STATUS_TIM.md](./LAPORAN_STATUS_TIM.md): Laporan kemajuan sprint tim.
- [PROGRESS.md](./PROGRESS.md): Rekap status tahapan proyek T0 sampai T11.

### Berkas Akar Proyek Terkait (di luar `docs/`)

- `config.py`: konstanta protokol setara (jalur dataset, lantai harga, `random_state`).
- `requirements.txt`: pin versi eksak pustaka (Python 3.12, CatBoost 1.2.10, XGBoost 3.4.1, LightGBM 4.7.0).
- `Latih_Model_setara.ipynb` dan `Latih_Model_Setara.py`: notebook dan skrip penyetaraan 3 model (lokal maupun Colab).
- `hasil/hasil_setara.json`: seluruh angka pengujian setara (tuning, test, validasi eksternal CIS).
- `audit_perbedaan.md`: 23 baris perbedaan perlakuan pipeline v3 terhadap aturan setara.
- `checklist_rubrik.md`: pemetaan syarat rubrik ke bukti di repositori.
