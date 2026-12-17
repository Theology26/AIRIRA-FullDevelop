# PITCH DECK: AIRIRA, Estimasi Harga Wajar Mobil Bekas

**Mata kuliah:** COMP6678004 Big Data Analytics for Business, BINUS, 2026/2027
**Tim:** Ferro, Ruvy, Irving, Theo
**Jumlah slide:** 10 (minimal 8 sudah terpenuhi)
**Durasi penuh:** sekitar 5 sampai 6 menit
**Pemangkasan ke 3 menit:** pakai slide 1, 3, 4, 6, 7, dan 10

Cara pakai: salin bagian "POIN SLIDE" ke PowerPoint, satu blok per halaman. Bagian "NASKAH" dibaca saat presentasi, tidak ditampilkan di layar. Seluruh angka berasal dari `hasil/hasil_final.json` dan `LAPORAN_AKHIR.md` (sudah dicek `g5_report.py`, 315 pemeriksaan, 0 gagal).

---

## Slide 1: Judul (15 detik)

**POIN SLIDE**
- AIRIRA: Estimasi Harga Wajar Mobil Bekas Berbasis Data Big Data
- Tim: Ferro, Ruvy, Irving, Theo
- COMP6678004 Big Data Analytics for Business
- Empat model AI, rentang harga terukur, aplikasi web aktif

**NASKAH**
"Kami dari tim Ferro, Ruvy, Irving, dan Theo. Hari ini kami memperkenalkan AIRIRA, sistem estimasi harga wajar mobil bekas yang membandingkan empat model machine learning sekaligus dan menampilkan rentang harga, bukan hanya satu angka. Aplikasi web-nya sudah berjalan dan akan kami tunjukkan."

---

## Slide 2: Masalah (35 detik)

**POIN SLIDE**
- Penjual dan pembeli mobil bekas menghadapi asimetri informasi
- Kalkulator harga konvensional memberi satu angka tunggal
- Pengguna tidak tahu seberapa sering perkiraan meleset
- Iklan kemahalan atau terlalu murah sulit terdeteksi

**NASKAH**
"Menentukan harga mobil bekas itu membingungkan kedua belah pihak. Penjual takut menjual terlalu murah, pembeli takut tertipu iklan kemahalan. Kalkulator yang ada hanya memberi satu angka tanpa tahu seberapa sering angka itu meleset. Yang pengguna butuhkan adalah acuan yang terukur, lengkap dengan sebaran error-nya."

---

## Slide 3: Solusi, Aplikasi Web AIRIRA (45 detik)

**POIN SLIDE**
- Konsensus tiga model: CatBoost, XGBoost, LightGBM (median)
- Rentang nominal 80%: q10 sampai q90, sekitar 8 dari 10 mobil sejenis
- Status listing: WAJAR, DI_BAWAH_RENTANG, atau DI_ATAS_RENTANG
- Kalkulator potensi untung/rugi terhadap harga beli
- Input disesuaikan pasar Indonesia: 19 merek, silinder 3 sampai 8, AWD/4WD
- Demo: Flask `POST /api/predict`, konversi Rp 16.000/USD

**NASKAH**
"Solusi kami adalah aplikasi web AIRIRA. Pengguna memasukkan spesifikasi kendaraan, lalu tiga model memberi prediksi yang dirangkum jadi konsensus median. Sistem juga memberi batas bawah dan batas atas, lalu menilai posisi harga listing pengguna: wajar, di bawah rentang, atau di atas rentang. Formulirnya sudah memakai standar Indonesia, mulai dari pilihan merek sampai jumlah silinder. Di balik layar, Flask memanggil prediksi dan mengubah dolar ke rupiah."

---

## Slide 4: Data dan Arsitektur Big Data 4V (50 detik)

**POIN SLIDE**
- Volume: 6.121.895 baris mentah -> 222.838 (Craigslist) + 850.080 (dealer) bersih
- Craigslist 426.880 baris + CIS Automotive 5.695.015 baris
- Diproses out-of-core dengan DuckDB (SQL total-order, deterministik)
- Variety: iklan perorangan 13 fitur vs inventori dealer 10 fitur bersama
- Veracity: filter harga $100–$95.000, buang kondisi new/salvage, dedup dua cabang
- Value: validasi eksternal 850.080 baris menguji generalisasi jujur

**NASKAH**
"Datanya berjumlah 6,1 juta baris mentah, jauh di luar kapasitas spreadsheet. Kami memprosesnya out-of-core memakai DuckDB: Craigslist 426.880 baris menjadi 222.838 listing unik, dan inventari dealer 5,7 juta baris menjadi 850.080. Tantangan variety-nya nyata: iklan perorangan dan inventori dealer punya skema berbeda, jadi 13 fitur dan 10 fitur bersama kami selaraskan. Yang menarik: data dealer TIDAK kami gabungkan ke training — dipakai murni sebagai uji generalisasi."

---

## Slide 5: Protokol Anti-Kebocoran dan Multi-Metrik (45 detik)

**POIN SLIDE**
- Split berbasis nomor VIN: latih 178.273 / test 44.565, irisan grup tepat 0
- Latih terpecah: fit 160.581 (129.389 latih + 31.192 kalibrasi) / val 17.692
- Median imputasi dan target encoding OOF hanya dihitung dari data fit
- Test disentuh satu kali setelah parameter dikunci
- 13 metrik regresi + 4 metrik kuantil di luar R² dan MAE

**NASKAH**
"Kebocoran data dicegah sejak awal. Pembagian memakai nomor VIN sebagai kunci grup, jadi satu mobil tidak pernah muncul di dua partisi sekaligus — irisannya tepat nol. Dari sisi latih kami potong irisan kalibrasi 31 ribu baris khusus untuk mengukur rentang harga, yang tidak pernah dipakai melatih model. Median imputasi dan target encoding hanya dihitung dari data latih. Dan karena R serta MAE tidak cukup, kami mengukur 13 metrik regresi plus 4 metrik kuantil, termasuk MdAPE, P95 Error, dan toleransi bisnis plus-minus 20 persen."

---

## Slide 6: Benchmark Empat Model di Craigslist (50 detik)

**POIN SLIDE**
| Model | MAE (USD) | R² | Catatan |
|---|---:|---:|---|
| Baseline rata-rata | 9.751,54 | -0,0000 | titik acuan |
| Random Forest | 3.834,49 | 0,7383 | pembanding non-boosting |
| XGBoost | 3.485,90 | 0,7737 | MAE dan MdAPE 16,62% terbaik |
| CatBoost | 3.513,63 | 0,7739 | R² dan RMSE 6.163,81 terbaik |
| LightGBM | 3.551,85 | 0,7705 | selisih rapat dengan dua lainnya |

- XGBoost memangkas MAE baseline 64,25%
- Selisih ketiga boosting: R² hanya 0,0034, MAE USD 65,95 (tidak diuji signifikansi)

**NASKAH**
"Di test set Craigslist berisi 44.565 unit, kami membandingkan empat model dengan perlakuan identik. Baseline rata-rata berada di R nol dengan MAE hampir 10 ribu dolar. Random Forest naik ke 0,74, dan tiga model utama berhimpit rapat di 0,770 sampai 0,774. XGBoost memimpin MAE dan MdAPE, CatBoost unggul di R dan RMSE, dan selisih antar boosting sangat kecil — karena itu kami nyatakan tidak diuji signifikansinya, tidak kami klaim ada yang terbaik mutlak."

---

## Slide 7: Skalabilitas dan Re produkibilitas (45 detik)

**POIN SLIDE**
- 6,1 juta baris mentah diproses satu mesin, out-of-core DuckDB
- Matriks fitur 77 kolom x 129.389 baris latih untuk keempat model
- Tuning 4 model x 8 trial, seed 42, early stopping 50, maks 1.500 pohon
- Dua run penuh identik: 865/865 daun (full), 863/863 (shared)
- Semua angka laporan dicek otomatis: 315 pemeriksaan, 0 gagal

**NASKAH**
"Pertanyaan besar: apakah ini benar-benar proyek big data? 6,1 juta baris mentah kami proses out-of-core di satu mesin — distribusi tidak menambah nilai untuk skala ini. Yang penting bukan cuma ukuran, tapi kejujuran angkanya: dua run penuh menghasilkan JSON identik sampai daun pohonnya, dan setiap angka di laporan diverifikasi otomatis terhadap file hasil, 315 pemeriksaan tanpa satu pun gagal."

---

## Slide 8: Interval Ketidakpastian Nominal 80% (40 detik)

**POIN SLIDE**
- Model kuantil q10 dan q90 di ketiga boosting
- Test mentah: cakupan 72,16%–76,87% terhadap target 80%
- Kalibrasi di irisan terpisah: XGBoost naik ke 79,82%
- Di data dealer jujur turun ke 55,83%–61,31% (tidak transfer)
- Kualitas interval diukur dengan pinball loss q10 dan q90

**NASKAH**
"Prediksi tunggal tidak cukup untuk keputusan jual beli. Karena itu kami melatih model kuantil q10 dan q90, sehingga pengguna mendapat rentang harga. Di data uji, rentang mentah menangkap 72 sampai 77 persen harga aktual — belum sempurna. Kami lalu kalibrasi di irisan terpisah yang tidak pernah dipakai latih, dan XGBoost mencapai 79,82 persen, nyaris tepat di target 80. Yang jujur kami tunjukkan: di data dealer rentang ini turun ke 55 sampai 61 persen — itu bukti model belum siap pindah domain, dan itu justru temuan kami."

---

## Slide 9: Kesetaraan Perlakuan dan Validasi Eksternal (50 detik)

**POIN SLIDE**
- Audit 23 perbedaan perlakuan pada pipeline awal
- Protokol final: satu matriks 77 kolom untuk keempat model (termasuk RF)
- Tuning 8 percobaan per model, seed 42, early stopping 50
- Test: R² 0,7705–0,7739, selisih MAE antar boosting USD 65,95
- CIS 850.080 baris hanya untuk validasi eksternal, tidak untuk latih
- Hasil CIS: boosting R² -0,0045–0,1050, RF 0,5410 => batas jujur generalisasi

**NASKAH**
"Kami juga menguji apakah perbandingan kami sudah adil. Audit menemukan 23 perbedaan perlakuan di pipeline awal, jadi protokol final menyamakan semuanya: satu matriks fitur, tuning 8 percobaan per model dengan seed sama, dan Random Forest dijalankan dengan perlakuan identik sebagai pembanding. Hasilnya ketiga boosting berhimpit rapat di 0,77. Terakhir, kami uji ke 850 ribu baris dealer yang tidak pernah dipakai latih: boosting jatuh ke sekitar nol, Random Forest bertahan di 0,54. Kami tampilkan itu apa adanya sebagai batas generalisasi yang jujur — dan analisis post-hoc kami teliti penyebabnya: geseran harga dan tahun antar dua sumber data."

---

## Slide 10: Batasan, Lintas Pasar, dan Penutup (45 detik)

**POIN SLIDE**
- Data latih: listing Amerika Serikat, target asking price
- Konversi Rp 16.000/USD masih demonstrasi konsep
- Uji lintas pasar Carsome: 609 iklan, 60 bisa diuji (9,85%)
- Di 60 iklan itu, model memprediksi terlalu tinggi (rasio 1,24–1,42)
- Roadmap: kemitraan data transaksi mobil bekas Indonesia
- Terima kasih, sesi demo dan tanya jawab

**NASKAH**
"Kami tutup dengan batasan yang kami sadari. Data latih berasal dari iklan Amerika, jadi konversi rupiah masih demonstrasi. Saat diuji ke 609 iklan Carsome Indonesia, hanya 60 yang modelnya tersedia di data latih, dan di situ semua model cenderung memperkirakan terlalu tinggi. Kesimpulannya jelas: model ini belum layak dipakai di Indonesia sebelum dilatih ulang pada data lokal. Roadmap kami: kemitraan pengumpulan data transaksi lokal. Terima kasih, kami buka sesi demo dan tanya jawab."

---

## Lampiran: Aturan Penulisan Slide

- Angka wajib disalin dari `hasil/hasil_final.json` atau `LAPORAN_AKHIR.md`, tidak boleh dari ingatan.
- Satu slide satu pesan; poin maksimal 6 baris per slide.
- Tabel metrik boleh dipotong, sisakan 4 sampai 5 baris terpenting.
- Angka protokol lama (v3: 202.493 baris, R² 0,9003; setara lama: 73 kolom, R² 0,747) jangan dicampur dengan angka protokol final — angka lama sudah diganti dan dicek G5 agar tidak muncul di laporan.
- Naskah dibaca sebagai bahasa lisan: kalimat pendek, tanpa istilah yang belum dijelaskan di slide.