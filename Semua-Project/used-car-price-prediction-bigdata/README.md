# Used-Car Price Prediction and Uncertainty Range Estimation (Big Data ML)

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg?logo=python&logoColor=white)](https://www.python.org/)
[![CatBoost GPU](https://img.shields.io/badge/CatBoost-GPU_Accelerated-yellow.svg?logo=catboost&logoColor=white)](https://catboost.ai/)
[![XGBoost](https://img.shields.io/badge/XGBoost-GPU_CUDA-red.svg)](https://xgboost.readthedocs.io/)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7.0-brightgreen.svg)](https://lightgbm.readthedocs.io/)
[![DuckDB](https://img.shields.io/badge/DuckDB-OLAP_Engine-yellowgreen.svg?logo=duckdb&logoColor=white)](https://duckdb.org/)
[![Apache Parquet](https://img.shields.io/badge/Parquet-Columnar_Storage-informational.svg)](https://parquet.apache.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-lightgrey.svg)](https://opensource.org/licenses/MIT)

This repository provides an end-to-end Big Data machine learning pipeline for predicting used-car asking prices and estimating a transparent 10% to 90% price-corridor. Developed for the Big Data Analytics for Business project (Class LA20, BINUS University Malang), the system compares three gradient boosting architectures (CatBoost, XGBoost, and LightGBM) on 222,838 Craigslist listings and scales across 1,072,918 listings from multiple platforms.

---

## 1. Tech Stack and Architecture

```
+---------------------------------------------------------------------------------------+
|                                    SYSTEM TECH STACK                                  |
+--------------------------+----------------------------+-------------------------------+
| Layer                    | Technology                 | Role in Project               |
+--------------------------+----------------------------+-------------------------------+
| Programming Language     | Python 3.12                | Core pipeline execution       |
| Gradient Boosting (Core) | CatBoost GPU (v1.2)        | Primary point & quantile reg. |
| Gradient Boosting (Comp) | XGBoost CUDA (v3.4)        | Benchmark comparison model    |
| Gradient Boosting (Comp) | LightGBM (v4.7)            | Benchmark comparison model    |
| Machine Learning Tools   | Scikit-learn (v1.9)        | GroupShuffleSplit             |
| Big Data ETL Engine      | DuckDB (v2.0)              | Out-of-core SQL on 5.7M rows  |
| Columnar Storage Format  | Apache Parquet (Snappy)    | High-throughput I/O storage   |
| DataFrame Manipulation   | Pandas (v3.1) & PyArrow    | Data wrangling & cleaning     |
| Numerical Computing      | NumPy (v2.5) & SciPy       | Bootstrap CI (1,000 resamples)|
| Visualizations (300 DPI) | Matplotlib & Seaborn       | High-resolution charts        |
| Hardware Acceleration    | NVIDIA GeForce RTX (CUDA)  | GPU model training & inference|
+--------------------------+----------------------------+-------------------------------+
```

---

## 2. How Prices Are Calculated: The Three-Price Corridor

A single point estimate hides transaction uncertainty. A vehicle priced at \$15,000 might be a fair deal, a damaged car disguised as clean, or an overpriced listing. To solve this, our pipeline calculates three price levels from tree-based quantile loss functions:

```
+-------------------------------------------------------------------------------+
|                       CARPRICE THREE-PRICE CORRIDOR                           |
|                                                                               |
|   [ Floor Price ] <--------- [ Fair Market Price ] ---------> [ Ceiling ]     |
|      (q10: 10%)                    (Mean RMSE)                   (q90: 90%)   |
|                                                                               |
|   <- Underpriced / Salvage?     Fair Market Value       Overpriced ->         |
|   <- High bargaining power      Standard transaction    Dealer premium ->     |
+-------------------------------------------------------------------------------+
```

### [1] Fair Market Price (Point Estimate / Mean RMSE)
* **Model**: CatBoost Regressor trained with Root Mean Squared Error (RMSE) loss.
* **Function**: Predicts the conditional mean expectation of the market asking price given all vehicle specifications. This serves as the primary reference point for balanced negotiations.

### [2] Floor Price (Lower Bound / 10th Percentile)
* **Model**: CatBoost Regressor trained with Quantile Loss ($\alpha = 0.10$).
* **Function**: Defines the 10th percentile price threshold. Only 10% of comparable vehicles are listed below this value.
* **Business Insight**: If an advertised listing falls below this floor, buyers should inspect the mechanical condition, title status, and vehicle history report for hidden collision or flood damage.

### [3] Ceiling Price (Upper Bound / 90th Percentile)
* **Model**: CatBoost Regressor trained with Quantile Loss ($\alpha = 0.90$).
* **Function**: Defines the 90th percentile price threshold. Only 10% of comparable vehicles are listed above this value.
* **Business Insight**: Represents the maximum reasonable price typically charged by licensed dealerships offering warranties and cosmetic reconditioning. Listings exceeding this mark are flagged as overpriced.

### [4] Empirical Coverage Guarantee
On the sacred test set of 45,353 unseen vehicles, **81.33% of actual asking prices fall directly within the [Floor, Ceiling] corridor**. The average interval width is \$29,987, providing reliable risk mitigation for financial planning.

The AIRIRA web application separately displays the CatBoost, XGBoost, and LightGBM estimates for each vehicle. Its displayed lower-to-upper range is the spread between those three model predictions, with their median as the consensus price; it is not the quantile-based 90% interval described above.

---

## 3. Feature Architecture

The pipeline processes two levels of feature sets: a 13-feature full configuration for peer-to-peer marketplace analysis, and a 10-feature harmonized configuration for multi-source Big Data analysis.

| # | Feature Name | Data Type | Description and Role in Valuation |
|---|---|---|---|
| 1 | `year` | Numeric | Production year of the vehicle. Drives annual depreciation rates. |
| 2 | `odometer` | Numeric | Cumulative mileage in miles. Direct indicator of mechanical wear and engine degradation. |
| 3 | `condition` | Categorical | Physical state reported by owner (`excellent`, `good`, `like new`, `fair`, `salvage`, `missing`). |
| 4 | `cylinders` | Categorical | Engine displacement layout (`4 cylinders`, `6 cylinders`, `8 cylinders`, `other`). |
| 5 | `fuel` | Categorical | Primary fuel type (`gas`, `diesel`, `hybrid`, `electric`, `other`). |
| 6 | `title_status` | Categorical | Legal ownership status (`clean`, `rebuilt`, `salvage`, `lien`, `missing`). |
| 7 | `transmission` | Categorical | Gearbox mechanism (`automatic`, `manual`, `other`). |
| 8 | `drive` | Categorical | Drivetrain configuration (`fwd`, `rwd`, `4wd`). Affects regional demand in cold climates. |
| 9 | `size` | Categorical | Body dimension classification (`compact`, `mid-size`, `full-size`). |
| 10 | `type` | Categorical | Body silhouette (`sedan`, `suv`, `pickup`, `truck`, `coupe`, `hatchback`, `van`, `wagon`). |
| 11 | `paint_color` | Categorical | Exterior finish (`white`, `black`, `silver`, `grey`, `blue`, `red`, `unknown`). |
| 12 | `manufacturer` | Categorical | High-cardinality vehicle brand (`toyota`, `honda`, `ford`, `chevrolet`, etc.). |
| 13 | `model` | Categorical | High-cardinality vehicle line (`camry`, `civic`, `f-150`, `silverado`, `accord`, etc.). |

*Note: For the Big Data Unified Model, `condition`, `title_status`, and `size` are omitted because commercial dealership databases do not record individual cosmetic descriptions or size categories.*

---

## 4. Empirical Model Comparison (Proposal Benchmark)

Following the Project-Based Learning proposal (BINUS Malang Class LA20), we compare three gradient boosting models on identical training and test splits:

| Model Architecture | Test MAE (USD) | Test RMSE (USD) | $R^2$ Score | 90% Coverage | Training Time | Primary Advantages |
|---|---|---|---|---|---|---|
| **CatBoost (GPU)** | **\$3,526.36** | **\$6,116.21** | **0.7821** | **81.33%** | 57.3 s | Ordered target statistics; native high-cardinality handling without target leakage. |
| **XGBoost (GPU)** | \$3,632.91 | \$6,241.04 | 0.7731 | N/A | 1.9 s | Fast histogram gradient building; strong continuous feature splits. |
| **LightGBM** | \$3,726.05 | \$6,346.67 | 0.7654 | N/A | 0.8 s | Leaf-wise tree growth with minimal memory usage on CPU. |

**Key Takeaways:**
1. CatBoost delivers the lowest error (MAE \$3,526.36) and highest explanatory power ($R^2 = 0.7821$) among the three compared models.
2. XGBoost and LightGBM perform closely ($R^2$ of 0.7731 and 0.7654), but lose roughly 1.5% accuracy compared to CatBoost due to integer label encoding on high-cardinality `manufacturer` and `model` columns.
3. CatBoost natively provides quantile loss functions ($\alpha = 0.10$ and $\alpha = 0.90$), enabling direct price-corridor generation without separate pipelines.

---

## 5. Scalability: Specialist Model vs Unified Big Data Model

To meet Big Data course objectives, we built and deployed two distinct model tiers:

| Dimension | Model 1: Craigslist Specialist | Model 2: Unified Big Data | Impact of Big Data Scaling |
|---|---|---|---|
| **Training Records** | 222,838 rows | **1,072,918 rows** | 4.8x data volume expansion |
| **Market Coverage** | Peer-to-Peer (C2C) | C2C + Dealer Inventory (B2C) | Spans individual sellers and nationwide dealerships |
| **Feature Set** | 13 Detailed Features | 10 Harmonized Features | Trade-off: feature depth vs sample volume |
| **GPU Processing Speed** | 3,200 rows/sec | **13,928 rows/sec** | High GPU parallelization throughput |
| **Sacred Test Records** | 45,353 rows | **215,512 rows** | Rigorous evaluation on massive test set |
| **Test MAE (USD)** | \$3,448.38 | **\$2,813.65** | Error drops by \$634.73 per vehicle |
| **Test MAE (IDR)** | Rp 55,174,118 | **Rp 45,018,373** | Predictions become Rp 10.1M more precise |
| **Test RMSE (USD)** | \$5,960.78 | **\$4,572.59** | 23.3% reduction in large squared errors |
| **Explaining Power ($R^2$)** | 0.7930 | **0.8589** | Market variance explained rises to 85.9% |
| **90% Price Interval** | 81.27% coverage | 80.23% coverage | Stable uncertainty calibration above 80% |

Scaling up to 1.07 million rows improves predictive accuracy significantly. The additional volume compensates for the omission of cosmetic features, proving the core value proposition of Big Data analytics.

---

## 6. Zero-Leakage Data Pipeline (ETL Architecture)

Raw data processing was handled using columnar engines (DuckDB and Apache Parquet Snappy compression) across 6.12 million raw rows:

```
[ Raw Craigslist: 426,880 rows ]  -->  Filter condition, price bounds ($100-$95k), dedup VIN  -->  222,838 rows
[ Raw Illinois: 5,695,015 rows ]  -->  DuckDB SQL: used cars only, price bounds, dedup VIN  -->  850,080 rows
                                                                                                    |
                                  +-----------------------------------------------------------------+
                                  v
                    [ Unified Big Data Parquet: 1,072,918 unique vehicles ]
```

### Anti-Leakage Protocol
1. **Group VIN Splitting**: Records are grouped strictly by vehicle identification number (VIN). All duplicates or relistings of the same vehicle remain locked inside the same partition.
2. **Mathematical Verification**: The intersection of VINs across train, validation, and sacred test partitions is **strictly zero** (`len(train_vins & test_vins) == 0`).
3. **One-Time Test Evaluation**: The test set was touched exactly once after freezing hyperparameters.

---

## 7. Directory Layout

```
CARPRICEPREDICTION/
├── .gitignore                        <- Git ignore configuration
├── .gitattributes                    <- Git LFS tracking rules for large binary files
├── dataset/                          <- Apache Parquet clean datasets
│   ├── craigslist_final_v2.parquet   <- 222,838 rows (13 features)
│   ├── cis_clean_v2.parquet          <- 850,080 rows (Dealer listings)
│   └── bigdata_1juta.parquet         <- 1,072,918 rows (Unified 10-feature Big Data)
│
├── model/                            <- Serialized model binaries (.cbm, .json, .txt, .joblib)
│   ├── model_craigslist/             <- Model 1: Specialist CatBoost + XGBoost + LightGBM
│   └── model_bigdata/                <- Model 2: Unified Big Data CatBoost (mean, q10, q90)
│
├── figur/                            <- High-resolution presentation charts (300 DPI)
│   ├── 01_komparasi_model_rmse_mae.png
│   ├── 02_scatter_aktual_vs_prediksi.png
│   ├── 03_distribusi_residual_error.png
│   ├── 04_rentang_kuantil_uncertainty.png
│   ├── 05_perbandingan_r2_model.png
│   ├── 05b_perbandingan_3_model_utama.png
│   └── 06_komparasi_bigdata_vs_craigslist.png
│
├── script/                           <- Self-contained executable pipeline stages
│   ├── config.py                     <- Shared constants, USD/IDR rate (Rp 16,000), paths
│   ├── tahap1_pembersihan_craigslist.py <- ETL stage 1A: Clean Craigslist
│   ├── tahap1_pembersihan_illinois.py   <- ETL stage 1B: DuckDB Clean Illinois Dealer
│   ├── tahap1_gabung_bigdata.py         <- ETL stage 1C: Schema alignment & merge
│   ├── tahap2_fitur.py                  <- Feature engineering & transformation rules
│   ├── tahap3_training_craigslist.py    <- Trains Model 1 on GPU
│   ├── tahap3_training_bigdata.py       <- Trains Model 2 on GPU (>1M records)
│   ├── tahap3_training_3model.py        <- Trains CatBoost, XGBoost, and LightGBM
│   ├── tahap4_evaluasi.py               <- Test set evaluation & comparison table
│   ├── tahap5_prediksi.py               <- CLI interactive prediction engine
│   └── benchmark_semua_model.py         <- Runs 5-model benchmark & regenerates figures
│
├── docs/                             <- Complete reports and pitch documentation
│   ├── PANDUAN_PRESENTASI_BIGDATA.md <- Presentation guide & oral defense Q&A
│   ├── Laporan_Pengujian.md          <- Comprehensive test evaluation report
│   ├── LAPORAN_TRAINING.md           <- Strict anti-overfitting training audit
│   ├── Blueprint_Perusahaan_CarPrice.md <- Business design blueprint
│   └── LAPORAN_AKHIR.md              <- Final academic manuscript (IMRAD format)
│
├── runs/                             <- JSON evaluation metrics and benchmark logs
│   ├── benchmark_semua_model.json
│   └── komparasi_dua_model.json
│
└── README.md                         <- Master system documentation (this file)
```

---

## 8. Step-by-Step Execution Guide (Live Demo)

Every command can be executed directly from the repository root using PowerShell or Command Prompt:

### Step 1: Compare the Three Models on the Test Set
To compare CatBoost, XGBoost, and LightGBM on the same test split:
```powershell
python script/tahap4_evaluasi.py
```

### Step 2: Run Real-Time Price Prediction Demo
To predict the three-price corridor (Floor, Fair Market Price, Ceiling) in USD and IDR for a sample vehicle:
```powershell
# Model 1 (Specialist Craigslist)
python script/tahap5_prediksi.py --model craigslist --contoh

# Model 2 (Unified Big Data)
python script/tahap5_prediksi.py --model bigdata --contoh
```

### Step 3: Predict a Custom Vehicle
To evaluate an arbitrary vehicle listing from the command line:
```powershell
python script/tahap5_prediksi.py --model bigdata --tahun 2019 --pabrikan honda --tipe_mobil civic --odometer 35000 --harga_listing 21000
```

### Step 4: Retrain All Three Models (CatBoost, XGBoost, LightGBM)
To execute the multi-model training pipeline on GPU:
```powershell
python script/tahap3_training_3model.py
```

### Step 5: Regenerate Benchmark Figures
To re-evaluate all models and generate the 300 DPI publication charts:
```powershell
python script/benchmark_semua_model.py
```

---

## 9. Visualizations Index

| File Path | Visualization Description | Key Finding |
|---|---|---|
| [figur/01_komparasi_model_rmse_mae.png](figur/01_komparasi_model_rmse_mae.png) | Bar chart comparing MAE and RMSE across the three models. | CatBoost achieves the lowest RMSE (\$5,960.78) and MAE (\$3,448.38). |
| [figur/02_scatter_aktual_vs_prediksi.png](figur/02_scatter_aktual_vs_prediksi.png) | Scatter plot of 5,000 actual vs predicted price points with diagonal $y=x$ line. | Predictions cluster tightly around the ideal identity line with linear slope. |
| [figur/03_distribusi_residual_error.png](figur/03_distribusi_residual_error.png) | Histogram and Kernel Density Estimate (KDE) of residuals ($y - \hat{y}$). | Residuals are symmetrical and centered around zero, verifying unbiased predictions. |
| [figur/04_rentang_kuantil_uncertainty.png](figur/04_rentang_kuantil_uncertainty.png) | Uncertainty ribbon $[q_{10}, q_{90}]$ plotted across 100 sorted test cars. | Demonstrates how the 10th-90th quantile band encloses real-world asking prices. |
| [figur/05_perbandingan_r2_model.png](figur/05_perbandingan_r2_model.png) | Bar chart comparing explanatory power ($R^2$) across the three models. | CatBoost leads with an $R^2$ score of 0.7821. |
| [figur/05b_perbandingan_3_model_utama.png](figur/05b_perbandingan_3_model_utama.png) | Dedicated comparison chart of the three core proposal models. | Directly displays CatBoost (78.2%), XGBoost (77.3%), and LightGBM (76.5%). |
| [figur/06_komparasi_bigdata_vs_craigslist.png](figur/06_komparasi_bigdata_vs_craigslist.png) | Comparison of Craigslist Model vs Big Data Unified Model. | Illustrates the jump from 222k to 1.07M rows and the rise in $R^2$ to 85.9%. |

---

## 10. Quickstart: Clone and Run Locally

To clone and run this project on your machine:

```bash
# 1. Clone repository
git clone https://github.com/Theology26/used-car-price-prediction-bigdata.git
cd used-car-price-prediction-bigdata

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Test interactive prediction demo
python script/tahap5_prediksi.py --model craigslist --contoh
```

*(Note: Model weights can also be regenerated locally in under 60 seconds on any CUDA-capable GPU by running `python script/tahap3_training_3model.py` using the included Parquet datasets).*

---

## 11. Project Team and Academic Context

Developed for the **Big Data Analytics for Business** Project-Based Learning course at **Bina Nusantara (BINUS) University Malang** (Class LA20, Group 14):

* **Ferro Aprianto** - NIM: 2702377263
* **Valentino Irving** - NIM: 2702379376
* **Ruvy Rizqullah Ammar Hidayat** - NIM: 2702373706
* **Yosia Gracetheo Boimau** - NIM: 2702373725
