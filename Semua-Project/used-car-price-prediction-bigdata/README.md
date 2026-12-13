# Used-Car Price Prediction and 80% Nominal Price-Corridor Estimation (Big Data ML - v3)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![CatBoost](https://img.shields.io/badge/CatBoost-Ordered_Boosting-yellow.svg?logo=catboost&logoColor=white)](https://catboost.ai/)
[![XGBoost](https://img.shields.io/badge/XGBoost-GPU_CUDA-red.svg)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7.0-brightgreen.svg)](https://lightgbm.readthedocs.io/)
[![DuckDB](https://img.shields.io/badge/DuckDB-OLAP_Engine-yellowgreen.svg?logo=duckdb&logoColor=white)](https://duckdb.org/)
[![Apache Parquet](https://img.shields.io/badge/Parquet-Columnar_Storage-informational.svg)](https://parquet.apache.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](https://opensource.org/licenses/MIT)

This repository provides an end-to-end Big Data machine learning pipeline for predicting used-car asking prices and estimating a transparent **80% nominal prediction corridor (`[q10, q90]`, covering roughly 8 out of 10 comparable vehicles)**. Developed for the Big Data Analytics for Business project (Class LA20, BINUS University Malang), the pipeline processes **6,121,895 raw rows** into **202,493** clean Craigslist listings and **1,051,451** unified Big Data listings, comparing **CatBoost**, **XGBoost (CUDA)**, and **LightGBM** across **13 regression metrics** and **4 quantile interval metrics**.

---

## 1. Tech Stack and Architecture

```text
+---------------------------------------------------------------------------------------+
|                                    SYSTEM TECH STACK                                  |
+--------------------------+----------------------------+-------------------------------+
| Layer                    | Technology                 | Role in Project               |
+--------------------------+----------------------------+-------------------------------+
| Programming Language     | Python 3.12                | Core pipeline & Flask server  |
| Gradient Boosting        | XGBoost CUDA (v3.4)        | Fastest CUDA point & quantile |
| Gradient Boosting        | CatBoost (v1.2.10)         | Ordered boosting & SHAP       |
| Gradient Boosting        | LightGBM (v4.7)            | Leaf-wise histogram boosting  |
| Preprocessing & Split    | Scikit-learn + GroupKFold  | 3-way VIN split & OOF TE/OHE  |
| Big Data ETL & Aggs      | DuckDB + Apache Parquet    | Out-of-core SQL on 6.12M rows |
| Visualizations (300 DPI) | Matplotlib & Seaborn       | 11 publication-grade charts   |
| Web Dashboard            | Flask + Vanilla JS + Chart | AIRIRA #wawasan-pasar (3-chapter) |
+--------------------------+----------------------------+-------------------------------+
```

---

## 2. How Prices and Uncertainty Are Calculated

A single point estimate hides transaction uncertainty. A car listed at \$15,000 could be fairly priced, hiding collision/flood history, or overpriced. Our pipeline separates two distinct concepts:

1. **80% Nominal Price Corridor (`[q10, q90]` via CatBoost Quantile):**
   * **Floor (`q10`, 10th percentile):** Only ~10% of comparable cars are listed below this floor. Listings below `q10` trigger a warning to inspect physical condition and title status.
   * **Fair Estimate (RMSE Point Estimate):** Conditional mean market asking price.
   * **Ceiling (`q90`, 90th percentile):** Only ~10% of comparable cars are listed above this ceiling.
   * **Empirical Coverage:** Because `[q10, q90]` spans from the 10th to 90th percentile ($0.90 - 0.10 = 0.80$), its nominal target is **80%** (about **8 out of 10 comparable cars**). On the 211,161-car Big Data sacred test set, **79.87% of actual prices fall inside `[q10, q90]`** with an average interval width of **\$8,665.78**.
2. **Three-Model Consensus & Disagreement Signal:**
   * `CatBoost`, `XGBoost`, and `LightGBM` trained on the same split provide a multi-model consensus. The spread between the three models serves only as an **agreement/disagreement indicator** ("less certain when the three models diverge"), not as a statistical uncertainty interval.

---

## 3. Feature Architecture & Zero-Leakage Preprocessing (v3)

* **3-Way Group VIN Split (`bagi_data_grup`):** Splits data by normalized `VIN` (fallback `manufacturer_model_year`) into `Train Fit`, `Validation` (early stopping & tuning), and `Sacred Test` (evaluated once). Group intersections across all partition pairs are asserted to be `0`.
* **Leak-Free Numeric Imputation:** Medians (`year`, `odometer`) are fitted strictly on `Train Fit`. Missing Illinois mileages are preserved as `NaN` with an explicit `odometer_missing` flag rather than pre-imputed before splitting.
* **Derived Features & Encoding:** Adds non-target derived features (`vehicle_age`, `log_odometer`, `miles_per_year`, `brand_model`) plus 5-fold *GroupKFold Out-of-Fold Smoothed Target Encoding*, *Frequency Encoding*, and *One-Hot Encoding* for `XGBoost` and `LightGBM` (`preprocessor_artifacts.json`).

---

## 4. Empirical Model Comparison (v3 Sacred Test Results)

### A. Craigslist Specialist (202,493 clean rows, 13 features; 40,308 test rows)
Source: [runs/benchmark_semua_model.json](runs/benchmark_semua_model.json) & [runs/hasil_evaluasi_3model_lengkap.json](runs/hasil_evaluasi_3model_lengkap.json)

| Model | MAE (USD) | RMSE (USD) | MedAE (USD) | $R^2$ | Adj. $R^2$ | MdAPE | sMAPE | RMSLE | Within ±20% | P95 Error |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline Dummy (Median) | \$9,287.39 | \$13,460.42 | \$6,600.00 | -0.0813 | -0.0813 | 55.25% | 63.23% | 0.8513 | 16.16% | \$28,600.00 |
| Random Forest | \$3,655.54 | \$6,524.03 | \$1,986.00 | 0.7460 | 0.7455 | 17.38% | 26.95% | 0.4508 | 55.51% | \$12,221.23 |
| **XGBoost (CUDA)** | **\$2,834.56** | **\$4,905.43** | \$1,657.08 | **0.8564** | **0.8561** | **14.59%** | **21.67%** | **0.3774** | **62.96%** | \$9,364.61 |
| **CatBoost (`depth=10`)** | \$2,841.87 | \$4,947.05 | **\$1,651.33** | 0.8539 | 0.8539 | 14.63% | 21.68% | 0.3805 | 62.71% | **\$9,282.98** |
| **LightGBM** | \$2,854.46 | \$4,936.41 | \$1,672.58 | 0.8546 | 0.8543 | 14.74% | 21.75% | 0.3803 | 62.51% | \$9,420.62 |

### B. Unified Big Data Scale (1,051,451 clean rows from 6.12M raw rows; 211,161 test rows)
Source: [runs/hasil_evaluasi_bigdata_3model.json](runs/hasil_evaluasi_bigdata_3model.json) & [model/model_bigdata/metrik_model.json](model/model_bigdata/metrik_model.json)

| Model | MAE (USD) | RMSE (USD) | MedAE (USD) | $R^2$ | Adj. $R^2$ | MdAPE | RMSLE | Within ±15% | Within ±20% | 80% Coverage (`[q10,q90]`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **XGBoost (CUDA)** | **\$2,480.62** | **\$3,806.91** | **\$1,664.62** | **0.9003** | **0.9002** | **10.56%** | **0.2373** | **64.74%** | **76.42%** | N/A |
| **LightGBM** | \$2,492.20 | \$3,808.88 | \$1,681.38 | 0.9002 | 0.9001 | 10.65% | 0.2419 | 64.41% | 76.19% | N/A |
| **CatBoost** | \$2,600.30 | \$3,983.87 | \$1,748.19 | 0.8908 | 0.8908 | 11.10% | 0.2471 | 62.77% | 74.78% | **79.87%** (width \$8,665.78) |

Scaling from 202,493 to 1,051,451 listings pushes $R^2$ to **0.9003**, cuts MdAPE from ~14.6% to **10.56%**, and lifts within-±20% accuracy from 62.96% to **76.42%** (roughly 3 out of 4 estimates within ±20%).

---

## 5. Zero-Leakage Data Pipeline (ETL Architecture)

```text
[ Raw Craigslist: 426,880 rows ] -> Filter condition, price ($1k-$95k), year (>=1990), odo (100-500k), dedup VIN -> 202,493 rows
[ Raw Illinois: 5,695,015 rows ] -> DuckDB SQL: used cars only, price/year filter, keep missing odo as NaN    -> 848,958 rows
                                                                                                                    |
                                                  +-----------------------------------------------------------------+
                                                  v
                                    [ Unified Big Data Parquet (v3): 1,051,451 unique vehicles ]
```

---

## 6. Directory Layout

```text
used-car-price-prediction-bigdata/
├── dataset/                          <- Clean Apache Parquet datasets (v2 & v3)
├── model/                            <- Serialized models (.cbm, .json, .txt) + preprocessor_artifacts.json
├── figur/ & docs/figur/              <- 11 publication charts (300 DPI)
├── script/
│   ├── config.py                     <- Paths, USD/IDR rate (Rp 16,000), mile/km constants
│   ├── metrik_evaluasi.py            <- 13 regression metrics + 4 quantile interval metrics
│   ├── tahap1_pembersihan_craigslist.py
│   ├── tahap1_pembersihan_illinois.py
│   ├── tahap1_gabung_bigdata.py
│   ├── tahap2_fitur.py               <- 3-way VIN split & leak-free OOF TE/OHE preprocessor
│   ├── tahap3_training_3model.py     <- Trains Craigslist 3 models
│   ├── tahap3_training_bigdata.py    <- Trains & compares Big Data 1.05M 3 models
│   ├── tahap4_evaluasi.py            <- Compares Craigslist vs Big Data across all metrics
│   ├── tahap5_prediksi.py            <- Inference engine for CLI & AIRIRA-Web
│   ├── tahap6_agregat.py             <- DuckDB + PD offline aggregator for AIRIRA dashboard
│   └── benchmark_semua_model.py      <- 5-model benchmark + 11 XGBoost/multi-model charts
├── docs/                             <- Reports, guides, blueprint, pitch deck, progress
└── runs/                             <- Ground-truth JSON evaluation results
```

---

## 7. Quick Execution Guide

```powershell
# 1. Compare Craigslist v3 vs Big Data v3 across all metrics
python script/tahap4_evaluasi.py

# 2. Test CLI predictions (Craigslist 3-model consensus & Big Data 80% corridor)
python script/tahap5_prediksi.py --model craigslist --contoh
python script/tahap5_prediksi.py --model bigdata --contoh

# 3. Precompute static aggregates for AIRIRA-Web dashboard
python script/tahap6_agregat.py

# 4. Run full 5-model benchmark and regenerate all 11 charts (300 DPI)
python script/benchmark_semua_model.py
```

---

## 8. Visualizations Index (`figur/` & `docs/figur/`)

| File Path | Description |
|---|---|
| [figur/01_komparasi_model_rmse_mae.png](figur/01_komparasi_model_rmse_mae.png) | MAE, RMSE, and MedAE comparison across all 5 models (Craigslist v3). |
| [figur/02_scatter_aktual_vs_prediksi.png](figur/02_scatter_aktual_vs_prediksi.png) | XGBoost actual vs predicted scatter plots on Craigslist (`R² = 0.8564`) and Big Data (`R² = 0.9003`). |
| [figur/03_distribusi_residual_error.png](figur/03_distribusi_residual_error.png) | XGBoost residual error distributions centered near zero. |
| [figur/04_rentang_kuantil_uncertainty.png](figur/04_rentang_kuantil_uncertainty.png) | XGBoost `[q10, q90]` 80% nominal uncertainty ribbon across 100 test cars. |
| [figur/05_perbandingan_r2_model.png](figur/05_perbandingan_r2_model.png) | $R^2$ and Adjusted $R^2$ comparison across all 5 models. |
| [figur/05b_perbandingan_3_model_utama.png](figur/05b_perbandingan_3_model_utama.png) | XGBoost, LightGBM, and CatBoost on Craigslist vs Big Data 1.05M. |
| [figur/06_komparasi_bigdata_vs_craigslist.png](figur/06_komparasi_bigdata_vs_craigslist.png) | XGBoost scalability across 6 metrics (`MAE`, `RMSE`, `R²`, `MdAPE`, `RMSLE`, `Within ±20%`). |
| [figur/07_komparasi_metrik_tambahan.png](figur/07_komparasi_metrik_tambahan.png) | 8 additional metrics beyond $R^2$ and MAE (`MedAE`, `MAPE`, `MdAPE`, `sMAPE`, `RMSLE`, `P95`, `Within ±15%/±20%`). |
| [figur/08_feature_importance_xgboost.png](figur/08_feature_importance_xgboost.png) | Top 15 XGBoost feature importances on Craigslist and Big Data 1.05M. |
| [figur/09_learning_curve_xgboost.png](figur/09_learning_curve_xgboost.png) | XGBoost Train Fit vs Validation RMSE convergence curves. |
| [figur/10_distribusi_harga_dan_error_segmen.png](figur/10_distribusi_harga_dan_error_segmen.png) | Clean dataset price distributions and XGBoost segment error breakdown. |

---

## 9. Project Team

Developed for **COMP6678004 Big Data Analytics for Business** at **BINUS University Malang** (Class LA20, Group 14):
* **Ferro Aprianto** (2702377263)
* **Valentino Irving** (2702379376)
* **Ruvy Rizqullah Ammar Hidayat** (2702373706)
* **Yosia Gracetheo Boimau** (2702373725)
