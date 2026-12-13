# Evaluasi Lintas Pasar: Dataset Indonesia (Carsome)

| Segmen | Varian | Model | n | Median Ratio | Rata-rata Bias (Rp) | MdAPE (%) | Within +/-20% (%) | Cakupan [q10, q90] (%) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Semua Terpetakan | Varian A (apa adanya) | CatBoost | 68 | 2.3021 | Rp 258.047.606 | 130.21 | 1.47 | 10.29 |
| Semua Terpetakan | Varian A (apa adanya) | XGBoost | 68 | 1.3106 | Rp 63.982.236 | 31.21 | 36.76 | - |
| Semua Terpetakan | Varian A (apa adanya) | Konsensus | 68 | 1.3569 | Rp 74.358.208 | 35.69 | 33.82 | - |
| Semua Terpetakan | Varian B (disesuaikan snapshot) | CatBoost | 68 | 1.9018 | Rp 212.593.972 | 90.18 | 19.12 | 14.71 |
| Semua Terpetakan | Varian B (disesuaikan snapshot) | XGBoost | 68 | 1.2210 | Rp 30.607.169 | 41.83 | 25.00 | - |
| Semua Terpetakan | Varian B (disesuaikan snapshot) | Konsensus | 68 | 1.3664 | Rp 69.821.653 | 38.74 | 26.47 | - |
| Merek: honda | Varian A (apa adanya) | CatBoost | 35 | 2.4049 | Rp 314.006.089 | 140.49 | 0.00 | 8.57 |
| Merek: honda | Varian A (apa adanya) | XGBoost | 35 | 1.4301 | Rp 96.943.754 | 43.01 | 14.29 | - |
| Merek: honda | Varian A (apa adanya) | Konsensus | 35 | 1.4301 | Rp 99.857.861 | 43.01 | 11.43 | - |
| Merek: honda | Varian B (disesuaikan snapshot) | CatBoost | 35 | 2.3611 | Rp 300.269.297 | 136.11 | 0.00 | 0.00 |
| Merek: honda | Varian B (disesuaikan snapshot) | XGBoost | 35 | 1.3924 | Rp 85.485.893 | 39.24 | 28.57 | - |
| Merek: honda | Varian B (disesuaikan snapshot) | Konsensus | 35 | 1.4975 | Rp 115.124.976 | 49.75 | 11.43 | - |

Catatan metodologi:
1. Data lokal berasal dari Carsome (platform jual beli terkurasi, kemungkinan lebih dekat ke harga dealer), diambil sekitar 2023 (asumsi, belum diverifikasi).
2. Hanya model yang ada pada data latih AS dengan n >= 30 di Train Fit yang diuji, sehingga hasil tidak mewakili model khas Indonesia.
3. Fitur seperti silinder, penggerak, dan bahan bakar tidak tersedia di data lokal dan diisi sebagai nilai hilang standar.
4. Hasil ini bersifat eksploratif untuk dokumentasi batasan lintas pasar dan tidak dipakai untuk tuning model.
5. Struktur pajak, bea masuk, dan selera pasar berbeda antara AS dan Indonesia.
