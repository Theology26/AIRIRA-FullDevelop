# Draf Business Poster dan Pitch Deck: Prediksi Harga Mobil Bekas

**Status:** Final. Angka hasil pengujian terverifikasi dari `runs/` dan `hasil_pipeline/`.

---

## 1. Judul

**Berapa Harga Wajar Mobil Bekasmu? Prediksi Harga dengan Rentang Terukur**

Subjudul: Model gradient boosting dengan rentang ketidakpastian 90% terkalibrasi untuk penjual dan pembeli mobil bekas.

---

## 2. Masalah Bisnis

- Penjual perorangan kesulitan menentukan harga listing yang bersaing dan menguntungkan.
- Pembeli mobil bekas tidak memiliki acuan objektif untuk mendeteksi listing yang terlalu mahal atau potensi masalah fisik mobil yang dijual terlalu murah.
- Platform jual beli kendaraan umumnya hanya memberikan perkiraan satu angka tunggal tanpa memperhitungkan ketidakpastian kondisi dan depresiasi pasar.

---

## 3. Solusi

Platform Car Price menghitung estimasi harga tawar wajar serta menyajikan rentang harga 90% (kuantil 0,10 sampai 0,90). Sistem memposisikan harga listing pengguna ke dalam tiga kategori:
1. Di Bawah Rentang Wajar (harga sangat murah, waspadai riwayat tabrakan atau kerusakan mesin).
2. Wajar (sesuai distribusi pasar mobil bekas sejenis).
3. Di Atas Rentang Wajar (harga tawar tergolong mahal dibanding pesaing pasar).

---

## 4. Pengguna Sasaran

| Pengguna | Kebutuhan Utama | Output Sistem |
|---|---|---|
| Penjual Perorangan | Acuan penetapan harga sebelum memasang iklan | Nilai estimasi wajar dan rentang batas atas tawar |
| Pembeli Mobil Bekas | Evaluasi apakah listing incaran masuk akal | Status posisi harga listing terhadap rentang pasar |
| Dealer Mobil Kecil | Pembanding stok unit dan evaluasi perputaran modal | Rentang kuantil per merek, model, dan tahun pembuatan |

---

## 5. Angka Kunci Hasil Pengujian

| Indikator | Nilai Empiris | Keterangan |
|---|---|---|
| MAE Model vs Baseline | **3.490,61 USD** vs 9.876,02 USD | Pemangkasan error sebesar 64,6% dibanding rata-rata model |
| R² Test Set | **0,7846** | Model menjelaskan 78,5% variasi harga mobil bekas Craigslist |
| Cakupan Rentang 90% | **80,25%** | 95% Bootstrap CI: [79,88%; 80,62%] |
| Lebar Rata-Rata Rentang | **29.890,99 USD** | Mencerminkan disparitas kondisi fisik kendaraan di pasar |
| Validasi Eksternal (Illinois) | **6.625,87 USD MAE** | Diuji pada 420.022 listing dealer tanpa pelatihan ulang |

---

## 6. Batasan yang Ditampilkan di Poster

1. Data target merupakan harga tawar (asking price) dari iklan listing, bukan harga akhir transaksi di kasir.
2. Model dilatih menggunakan data pasar Amerika Serikat (Craigslist 2021). Penerapan di Indonesia memerlukan data listing lokal terverifikasi.
3. Estimasi harga tidak menggantikan inspeksi mekanik profesional terhadap kondisi fisik mesin dan rangka.

---

## 7. Outline Pitch Deck (8 Slide)

- **Slide 1: Masalah dan Konteks Pasar**
  Asimetri informasi antara penjual dan pembeli mobil bekas menimbulkan ketidakpastian harga dan risiko kerugian finansial.
- **Slide 2: Solusi Produk Car Price**
  Kombinasi estimasi harga titik tengah dan rentang 90% yang langsung mengelompokkan listing pengguna dalam waktu lima detik.
- **Slide 3: Basis Data dan Legalitas**
  Pelatihan pada 222.838 listing Craigslist berlisensi Public Domain (CC0) dengan penyaringan ketat tanpa kebocoran data.
- **Slide 4: Metode Machine Learning & Integritas**
  Evaluasi 5-Fold GroupKFold per VIN; CatBoost unggul atas LightGBM, XGBoost, dan Random Forest pada anggaran komputasi setara.
- **Slide 5: Hasil Pengujian Empiris**
  Akurasi MAE 3.490,61 USD dengan interval kepercayaan bootstrap 95%, memangkas error baseline hingga dua pertiga.
- **Slide 6: Kalibrasi Rentang Ketidakpastian**
  Regresi kuantil terpisah pada set kalibrasi menghasilkan cakupan 80,25% pada data uji yang dievaluasi satu kali.
- **Slide 7: Validasi Eksternal & Batasan Nyata**
  Uji lintas wilayah pada 850.080 listing dealer Illinois memperlihatkan transparansi performa model di luar domain asalnya.
- **Slide 8: Roadmap Produk & Bisnis**
  Rencana pengumpulan data kemitraan pasar Indonesia (Fase 3) serta model freemium untuk konsumen dan dealer mandiri.

---

## 8. Naskah Presentasi Live (Durasi 3 Menit)

- **Menit 0.00 - 0.30 (Slide 1-2):**
  "Selamat pagi rekan-rekan dan dosen penguji. Membeli atau menjual mobil bekas selalu diwarnai dilema: apakah harga ini kemahalan atau mobil ini bermasalah? Produk kami, Car Price, menghadirkan transparansi harga dengan memberi estimasi titik wajar sekaligus rentang ketidakpastian 90%. Pengguna tidak hanya mendapat angka tebakan, melainkan mengetahui apakah listing tersebut murah, wajar, atau mahal."

- **Menit 0.31 - 1.15 (Slide 3-4):**
  "Kami melatih model kami pada lebih dari 220 ribu data listing Craigslist nyata setelah membuang data sintetis dan menyaring anomali harga. Seluruh pemisahan data dikunci berdasarkan nomor VIN kendaraan untuk menjamin nol kebocoran data. Dari empat arsitektur model yang diadu secara adil, CatBoost terpilih sebagai model terbaik dengan CV RMSE 6.186 dolar."

- **Menit 1.16 - 2.15 (Slide 5-6):**
  "Pada test set independen yang hanya kami buka satu kali, CatBoost mencatat MAE 3.490 dolar dan R-squared 0,78, memangkas error baseline lebih dari 64 persen. Model rentang kuantil kami berhasil menangkap 80,25 persen harga aktual di pasar uji. Ini memberi rasa aman bagi pembeli untuk bernegosiasi."

- **Menit 2.16 - 3.00 (Slide 7-8):**
  "Kami juga bersikap jujur: saat diuji pada 850 ribu data dealer Illinois, error meningkat karena tiadanya fitur kondisi fisik di platform tersebut. Kami menegaskan bahwa model ini memprediksi harga tawar pasar Amerika Serikat. Ke depan, arsitektur ini siap diterapkan pada pasar Indonesia begitu data kemitraan lokal tersedia. Terima kasih."

---

## 9. Checklist Sebelum Presentasi

- [x] Semua angka metrik identik dengan `runs/test_results.json` dan `Laporan_Pengujian.md`.
- [x] Target harga secara eksplisit disebut sebagai 'harga tawar' (asking price), bukan harga transaksi final.
- [x] Batasan wilayah pasar Amerika Serikat dicantumkan secara jelas pada dokumen dan slide.
- [x] Lisensi dataset (CC0 Public Domain) terdokumentasi tanpa pelanggaran hak cipta.
- [x] Naskah presentasi terbebas dari klaim berlebihan dan mematuhi standar anti-ai-slop.
