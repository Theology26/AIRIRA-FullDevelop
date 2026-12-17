# Number Source Map: Scientific_Report_v2.md

Protocols: **v3** = main pipeline (floor USD 1,000, cap USD 95,000, 202,493 cleaned Craigslist rows, 77 features, XGBoost CUDA). **setara** = equal-treatment re-run (floor USD 100, fit-partition p99.9 cap USD 79,951, 101,215 cleaned rows, 73 features, XGBoost CPU, 8 trials per model).
Status: **OK** = taken from `docs/LAPORAN_AKHIR.md` at the cited line; **VERIFY** = every equal-treatment (5.3) number; **CONFIRM** = conflict, missing from the source, or unverified detail; **derived** = computed here, arithmetic shown in the last block; **cited** = external statistic from a published reference carried over from the original English report.

## Abstract

| Value | Protocol | Report location | Source | Status |
|---|---|---|---|---|
| 202,493 rows, 13 features | v3 | Abstract, 3.1 | LA line 57 | OK |
| 1,051,451 rows, 10 features + flag | v3 | Abstract, 3.1 | LA line 57 | OK |
| 40,308 test listings | v3 | Abstract, 4.1 | LA line 68 | OK |
| MAE 2,834.56, R² 0.8564, MdAPE 14.59% | v3 | Abstract, 4.1 | LA line 97 | OK |
| less than 0.3 percentage points of R² | v3 | Abstract, 4.1, 5.1 | LA line 126 | OK |
| 211,161 test listings | v3 | Abstract, 4.2 | LA line 68 | OK |
| MAE 2,480.62, R² 0.9003, MdAPE 10.56%, Within ±20% 76.42% | v3 | Abstract, 4.2 | LA line 108 | OK |
| coverage 77.85% and 79.87%, target 80% | v3 | Abstract, 4.3 | LA lines 101, 112 | OK |
| RMSE gap USD 28.82 | setara | Abstract, 4.4, 5.1, 6 | LA line 118 | VERIFY |
| 831,912 CIS rows, R² -0.5373 to -0.5697 | setara | Abstract, 4.5, 6 | LA line 120 | VERIFY |

## 1. Introduction

| Value | Protocol | Report location | Source | Status |
|---|---|---|---|---|
| 16,413,348 / 18,948,976 / 20,444,507 passenger cars | external | 1.1 | Badan Pusat Statistik (2025), via original report line 96 | cited |
| Rp 16,000 per USD | both | 1.4, 3.8, 5.3 | LA lines 31, 128, 141 | OK |

## 3. Methodology

| Value | Protocol | Report location | Source | Status |
|---|---|---|---|---|
| 426,880 raw Craigslist rows | v3 | 3.1, Table 1, 5.4 | LA line 55 | CONFIRM (local file has 295,451) |
| 295,451 local raw rows | setara | 3.1, 3.2, 5.4 | LA line 145 | CONFIRM (snapshot conflict) |
| 5,695,015 raw CIS rows | v3 | Table 1 | LA line 55 | OK |
| 6,121,895 raw combined rows | v3 | Table 1 | LA line 55 | OK (426,880 + 5,695,015) |
| 848,958 cleaned CIS rows | v3 | Table 1, 4.2 | LA line 57 | OK |
| price 1,000 to 95,000, year 1990 to 2026, odometer 100 to 500,000 | v3 | 3.2 | LA line 56 | OK |
| floor USD 100, cap USD 79,951 (p99.9) | setara | 3.2, 4.4 | LA lines 116, 118 | VERIFY |
| 101,215 cleaned rows | setara | 3.2, 3.3, 4.4 | LA line 118 | VERIFY |
| Rp 16,000 per USD | both | 3.2 (via 1.4) | LA line 31 | OK |
| 138,117 / 24,068 / 40,308 (68.21 / 11.89 / 19.91%) | v3 CL | Table 2 | LA lines 66-68 | OK |
| 88,526 / 15,623 / 26,038 groups | v3 CL | 3.3 | LA lines 66-68 | OK |
| 755,921 / 84,369 / 211,161 (71.89 / 8.02 / 20.08%) | v3 BD | Table 2 | LA lines 66-68 | OK |
| 704,984 / 78,332 / 195,829 groups | v3 BD | 3.3 | LA lines 66-68 | OK |
| random_state 42, zero group overlap | both | 3.3 | LA line 62 | OK |
| 72,908 / 8,067 / 20,141 (19.90% test share) | setara | Table 2, 4.4 | LA line 118 | VERIFY (share derived) |
| 80/20 split, 10% validation | setara | 3.3 | notebook cell 8, hasil_setara.json `test_size`/`val_size` | VERIFY |
| derived features: age 2026 - year, log1p, miles/year, brand-model | both | 3.4 | LA line 76 | OK |
| 5-fold OOF target encoding, smooth 20, frequency, one-hot | both | 3.4 | LA line 77 | OK |
| 77 feature columns | v3 | 3.4 | LA line 77 | OK |
| 73 feature columns | setara | 3.4, Appendix A | LA line 116 | VERIFY |
| CatBoost v3: 2000 iter, depth 10, lr 0.05, L2 1, stop 100, best 1997 | v3 | Table 3 | LA line 79 | OK |
| XGBoost v3: 2500, depth 10, lr 0.03, sub 0.85, col 0.75, mcw 5, lambda 3.0, stop 100, best 1232 | v3 | Table 3 | LA line 80 | OK |
| LightGBM v3: 2500, 255 leaves, depth 12, lr 0.03, sub 0.85, col 0.75, mcs 25, lambda 5.0, stop 100, best 1203 | v3 | Table 3 | LA line 81 | OK |
| Big Data configs (800/depth 8/0.08/L2 2/stop 60; 1500/depth 9/0.05/0.85/0.80/stop 80; 1500/127 leaves/depth 10/...) | v3 BD | Table 3 | original English report Table 3, absent from LA | CONFIRM |
| Random Forest: 150 trees, depth 18, min leaf 5, max features 0.5 | v3 | Table 3 | original English report Table 3, absent from LA | CONFIRM |
| 8 trials, seed 42, early stop 50, max 1,500 trees, 552 s | setara | 3.5, Appendix A | LA line 116, hasil_setara.json `meta` | VERIFY |
| alpha 0.10 and 0.90, nominal 80% | both | 3.6 | LA lines 84, 101 | OK |
| 13 regression + 4 interval metrics | both | 3.7 | LA line 84 | OK |
| cylinder map 1,000/3, 1,001-2,500/4, 2,501-3,500/6, >3,500/8 | both | 3.8 | LA line 128 | OK |
| models served, drivetrain normalization, brand list | both | 3.8 | LA line 128 (partial), unverified vs code | CONFIRM |

## 4. Results

| Value | Protocol | Report location | Source | Status |
|---|---|---|---|---|
| Baseline row: 9,287.39 / 13,460.42 / 6,600.00 / -0.0813 / 96.91% / 55.25% / 63.23% / 0.8513 / 16.16% / 28,600.00 / -3,690.62 | v3 CL | Table 4, B1 | LA line 95 | OK |
| Random Forest row: 3,655.54 / 6,524.03 / 1,986.00 / 0.7460 / 0.7455 / 41.37% / 17.38% / 26.95% / 0.4508 / 55.51% / 12,221.23 / -107.28 | v3 CL | Table 4, B1 | LA line 96 | CONFIRM (JSON has 3,200.69 / 0.8283) |
| XGBoost row: 2,834.56 / 4,905.43 / 1,657.08 / 0.8564 / 0.8561 / 31.02% / 14.59% / 21.67% / 0.3774 / 62.96% / 9,364.61 / +164.33 | v3 CL | Table 4, B1 | LA line 97 | OK |
| CatBoost row: 2,841.87 / 4,947.05 / 1,651.33 / 0.8539 / 0.8539 / 31.05% / 14.63% / 21.68% / 0.3805 / 62.71% / 9,282.98 / +35.85 | v3 CL | Table 4, B1 | LA line 98 | OK |
| LightGBM row: 2,854.46 / 4,936.41 / 1,672.58 / 0.8546 / 0.8543 / 31.12% / 14.74% / 21.75% / 0.3803 / 62.51% / 9,420.62 / +190.34 | v3 CL | Table 4, B1 | LA line 99 | OK |
| MAE gap 7.31 (0.26%) | v3 CL | 4.1, 5.1 | derived from LA lines 97-98 | derived |
| baseline cut 69.5% | v3 CL | 4.1 | derived from LA lines 95, 97 | derived |
| Random Forest about 29% above XGBoost | v3 CL | 4.1 | derived from LA lines 96-97 | CONFIRM (inherits RF conflict) |
| Within ±15% for v3 CL | v3 CL | Appendix B note | not in LA 5.1; exists in runs/benchmark_semua_model.json | CONFIRM |
| Big Data rows: XGBoost 2,480.62 / 3,806.91 / 1,664.62 / 0.9003 / 0.9002 / 17.49% / 10.56% / 14.86% / 0.2373 / 64.74% / 76.42% / 7,426.58 / +16.36 | v3 BD | Table 5, B2 | LA line 108 | OK |
| Big Data rows: LightGBM 2,492.20 / 3,808.88 / 1,681.38 / 0.9002 / 0.9001 / 17.60% / 10.65% / 14.97% / 0.2419 / 64.41% / 76.19% / 7,450.15 / +16.19 | v3 BD | Table 5, B2 | LA line 109 | OK |
| Big Data rows: CatBoost 2,600.30 / 3,983.87 / 1,748.19 / 0.8908 / 0.8908 / 18.26% / 11.10% / 15.50% / 0.2471 / 62.77% / 74.78% / 7,769.84 / -27.69 | v3 BD | Table 5, B2 | LA line 110 | OK |
| MAE change -12.5% (XGBoost), -8.5% (CatBoost) | v3 | 4.2 | derived from LA lines 97-98, 108, 110 | derived |
| Big Data baseline MAE 8,867.39, reduction 70.68% | v3 BD | 4.2, Appendix B | LA line 112 | OK |
| about 81% dealer share | v3 BD | 4.2 | derived from LA line 57 | derived |
| CL interval: 77.85%, 8,978.73, 638.85, 816.92 | v3 | Table 6, B1 | LA line 101 | OK |
| BD interval: 79.87%, 8,665.78, 560.96, 685.69 | v3 | Table 6, B2 | LA line 112 | OK |
| shortfalls 2.15 and 0.13 percentage points | v3 | 4.3 | derived from LA lines 101, 112 | derived |
| equal-treatment rows: CatBoost 2,384.06 / 3,891.66 / 0.7507 / 19.09% / 75.44% | setara | Table 7 | LA line 118, hasil_setara.json | VERIFY |
| equal-treatment rows: XGBoost 2,381.82 / 3,900.10 / 0.7496 / 18.85% / 72.43% | setara | Table 7 | LA line 118, hasil_setara.json | VERIFY |
| equal-treatment rows: LightGBM 2,415.95 / 3,920.48 / 0.7470 / 19.41% / 75.57% | setara | Table 7 | LA line 118, hasil_setara.json | VERIFY |
| RMSE gap 28.82 | setara | 4.4 | derived from LA line 118 | VERIFY (derived) |
| coverage range 72.43% to 75.57%, MdAPE 18.85% to 19.41% | setara | 4.4 | LA line 118, hasil_setara.json | VERIFY |
| CIS: 831,912 rows, R² -0.5373 to -0.5697 | setara | 4.5 | LA line 120 | VERIFY |
| CIS RMSE 14,063.09 to 14,210.31 | setara | 4.5 | hasil_setara.json `evaluasi_cis` | VERIFY |
| CIS coverage 13.64% to 15.86% | setara | 4.5 | hasil_setara.json `evaluasi_cis` | VERIFY |
| CIS MBE -10,840.80 to -10,982.02, about -10,800 | setara | 4.5 | LA line 120, hasil_setara.json | VERIFY |
| Carsome: 609 listings, about 2023, 68 usable, 11.17%, ratio 1.22 to 1.31 | external check | 4.6, 5.4 | LA line 142 | VERIFY |

## 5. Discussion and 6. Conclusion

| Value | Protocol | Report location | Source | Status |
|---|---|---|---|---|
| R² 0.8539 to 0.8564, MAE gap 7.31 (0.26%) | v3 | 5.1, 6 | LA lines 97-99, 126 | OK |
| R² 0.856 to 0.900 | v3 | 5.1 | LA line 135 | OK |
| 0.973 (Yilmaz & Selvi, 2023) | external | 5.1 | original report line 268 | cited |
| Within ±20% 76.42%, about one listing in four outside the band | v3 BD | 5.3 | LA line 108, derived (100 - 76.42) | OK / derived |
| Within ±20% 62.96%, about 37% outside the band | v3 CL | 5.3 | LA line 97, derived (100 - 62.96) | OK / derived |
| range width 8,665.78 to 8,978.73 | v3 | 5.3 | LA lines 101, 112 | OK |
| 426,880 vs 295,451 snapshot | both | 5.4 | LA lines 55, 145 | CONFIRM |
| 8 tuning trials, validation reused | setara | 5.4 | LA line 116 | VERIFY (first tagged in 3.5) |
| 68 Carsome listings | external check | 5.4 | LA line 142 | VERIFY |
| conclusion: 40,308, 0.8539 to 0.8564, 14.59% to 14.74%, 211,161, 0.9003, 10.56% | v3 | 6 | LA lines 135, 97-99, 108 | OK |
| conclusion: 28.82, 831,912, negative R² | setara | 6 | LA lines 118, 120 | VERIFY |

## Appendix A (search spaces)

| Value | Source | Status |
|---|---|---|
| CatBoost depth 4-10, lr 0.05-0.3 log, l2 1.0-10.0 log, random_strength 0.0-10.0 | notebook cell 13 `RUANG_PARAMETER`, matches task Appendix A | OK |
| XGBoost max_depth 4-10, lr 0.05-0.3 log, min_child_weight 1.0-10.0 log, reg_lambda 0.1-10.0 log, subsample 0.6-1.0, colsample 0.6-1.0 | notebook cell 13 | OK |
| LightGBM max_depth 3-12, num_leaves 15-127 log-int, lr 0.05-0.3 log, min_child_samples 5-100, reg_lambda 0.1-10.0 log, subsample 0.6-1.0, colsample 0.6-1.0 | notebook cell 13 | OK |
| 8 trials, seed 42, early stop 50, max 1,500 trees, CPU XGBoost | notebook cells 12-13, hasil_setara.json `meta` | OK (protocol description) |

## Derived-number arithmetic

| Claim | Computation | Result |
|---|---|---|
| MAE gap 7.31 (0.26%) | 2,841.87 - 2,834.56 = 7.31; 7.31 / 2,834.56 = 0.002579 | 7.31, 0.26% |
| baseline cut 69.5% | (9,287.39 - 2,834.56) / 9,287.39 = 6,452.83 / 9,287.39 | 69.48% -> 69.5% |
| Random Forest about 29% above XGBoost | (3,655.54 - 2,834.56) / 2,834.56 = 820.98 / 2,834.56 | 28.96% -> about 29% |
| XGBoost MAE -12.5% | (2,834.56 - 2,480.62) / 2,834.56 = 353.94 / 2,834.56 | 12.49% -> 12.5% |
| CatBoost MAE -8.5% | (2,841.87 - 2,600.30) / 2,841.87 = 241.57 / 2,841.87 | 8.50% -> 8.5% |
| CatBoost 70.68% below Big Data baseline | (8,867.39 - 2,600.30) / 8,867.39 = 6,267.09 / 8,867.39 | 70.68% |
| about 81% dealer share | 848,958 / 1,051,451 | 80.74% -> about 81% |
| RMSE gap 28.82 | 3,920.48 - 3,891.66 | 28.82 |
| coverage shortfall 2.15 pp | 80 - 77.85 | 2.15 |
| coverage shortfall 0.13 pp | 80 - 79.87 | 0.13 |
| Carsome 11.17% | 68 / 609 | 11.166% -> 11.17% |
| 0.3 pp R² spread (v3) | 0.8564 - 0.8539 = 0.0025 | 0.25 pp, below 0.3 |
| 37% outside ±20% (CL) | 100 - 62.96 | 37.04% -> about 37% |
| one listing in four outside ±20% (BD) | 100 - 76.42 | 23.58%, about 1 in 4 |
| raw combined rows | 426,880 + 5,695,015 | 6,121,895 |
| cleaned combined rows | 202,493 + 848,958 | 1,051,451 |
| v3 CL partitions | 138,117 + 24,068 + 40,308 | 202,493 |
| v3 BD partitions | 755,921 + 84,369 + 211,161 | 1,051,451 |
| equal-treatment test share | 20,141 / 101,215 | 19.90% |
| setara partition sum (NOTE) | 72,908 + 8,067 + 20,141 | 101,216, one above the stated 101,215 |
| CIS bias about -10,800 | -10,840.80, -10,890.36, -10,982.02 rounded to hundreds | about -10,800 (LA line 120 wording) |
