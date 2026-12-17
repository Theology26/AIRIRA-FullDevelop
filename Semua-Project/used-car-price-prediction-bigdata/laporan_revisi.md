SCIENTIFIC REPORT PROJECT BASED LEARNING: 

BIG DATA ANALYTICS FOR BUSINESS

**![][image1]**

TITLE  
**Predicting Used-Car Asking Prices with Gradient Boosting Models and Price-Range Estimation** 

**ORGANIZED BY:**   
CLASS : LA20  
**Ferro Aprianto \- 2802456246**  
**Valentino Irving \- 2802429730**  
**Ruvy Rizqullah Ammar Hidayat \- 2802485832**   
**Yosia Gractheo Boimau \- 2802396354** 

**Big Data Analytics for Business**   
**Computer Science Study Program**   
**University of BINUS Malang**   
**2026/2027** 

# **Table of Contents**

[**Abstract	1**](#abstract)

[**Chapter 1\. Introduction	1**](#chapter-1.-introduction)

[1.1 Background	1](#1.1-background)

[1.2 Related Work and Research Gap	1](#1.2-related-work-and-research-gap)

[1.3 Research Questions and Scope	2](#1.3-research-questions-and-scope)

[**Chapter 2\. Methodology	2**](#chapter-2.-methodology)

[2.1 Datasets	2](#2.1-datasets)

[2.2 Data Cleaning	3](#2.2-data-cleaning)

[2.3 Data Splitting	3](#2.3-data-splitting)

[2.4 Feature Engineering	3](#2.4-feature-engineering)

[2.5 Models and Training	4](#2.5-models-and-training)

[2.6 Price-Range Estimation	4](#2.6-price-range-estimation)

[2.7 Evaluation Metrics	4](#2.7-evaluation-metrics)

[**Chapter 3\. Results	4**](#chapter-3.-results)

[3.1 Craigslist Test Set	4](#3.1-craigslist-test-set)

[3.2 External Validation on CIS	5](#3.2-external-validation-on-cis)

[3.3 Price-Range Estimation	5](#3.3-price-range-estimation)

[3.4 Prototype Web Application	6](#3.4-prototype-web-application)

[**Chapter 4\. Analysis	6**](#chapter-4.-analysis)

[4.1 Model Comparison	6](#4.1-model-comparison)

[4.2 External Validation on Dealer Data	6](#4.2-external-validation-on-dealer-data)

[4.3 Feature Importance	7](#4.3-feature-importance)

[4.4 Error by Segment	7](#4.4-error-by-segment)

[4.5 Interval Coverage	8](#4.5-interval-coverage)

[4.6 Exploratory Test on Indonesian Listings	8](#4.6-exploratory-test-on-indonesian-listings)

[**Chapter 5\. Discussion	8**](#chapter-5.-discussion)

[5.1 Interpretation and Business Use	8](#5.1-interpretation-and-business-use)

[5.2 Limitations	9](#5.2-limitations)

[5.3 Future Work	9](#5.3-future-work)

[**Chapter 6\. Conclusion	9**](#chapter-6.-conclusion)

[**References	9**](#references)

# **Abstract** {#abstract}

Used-car asking prices are hard to judge, and a single point estimate hides uncertainty. This study compares three gradient boosting regressors (XGBoost, CatBoost, and LightGBM) under one equal treatment protocol, with Random Forest and a mean-price baseline as references, and estimates an 80% price range (10th to 90th percentile) with quantile regression. Raw listings from Craigslist (295,451 rows) and a dealer dataset (5,695,015 rows) were cleaned with DuckDB into a Craigslist dataset (179,190 rows) and a dealer dataset (850,080 rows) that is used only for external validation. The Craigslist data were split by VIN into train (128,939), validation (14,176), and test (35,893) partitions with no overlapping groups. On the test set, XGBoost reached an MAE of USD 3,723.26, an R² of 0.7605, and a median absolute percentage error (MdAPE) of 18.27%; the three boosting models stayed within 0.0025 R² of each other and reduced the mean-baseline MAE of USD 9,934.84 to a range of USD 3,723.26 to 3,805.50. Quantile ranges covered 72.63% to 76.95% of actual prices against an 80% target. Evaluated on 850,080 external dealer rows that were never used in training, the same models gave R² of 0.2624 to 0.3892 and coverage of 47.90% to 54.83%, so accuracy drops sharply on dealer inventory. An exploratory test on 68 Indonesian Carsome listings showed systematically high predictions, so the models need retraining on local data before use in Indonesia.

**Keywords:** used-car price prediction; gradient boosting; quantile regression; big data; asking price

# **Chapter 1\. Introduction** {#chapter-1.-introduction}

## **1.1 Background** {#1.1-background}

Used cars are increasingly chosen over new ones as new-car prices rise (Bukvić et al., 2022). Passenger cars in Indonesia increased from 16,413,348 units in 2021 to 18,948,976 in 2022 and 20,444,507 in 2024 (Badan Pusat Statistik, 2025). Yet a used car's asking price is hard to judge: it depends on age, make, mileage, fuel, transmission, engine capacity, and previous owners (Kumar & Sinha, 2024). Without reliable reference, sellers may price too high and buyers may overpay (Anggara et al., 2025).

Machine learning can support this decision, but a single predicted number says nothing about how uncertain it is. This project therefore predicts the asking price and also estimates a 10%–90% price range. We also hypothesize, as a link to SDG 12 (Responsible Consumption and Production), that transparent price estimates help keep vehicles in use longer. This is a hypothesis to examine, not a proven result, and the experiments in this report do not test it.

## **1.2 Related Work and Research Gap** {#1.2-related-work-and-research-gap}

Non-linear models usually outperform simple regression on vehicle data. Kumar & Sinha (2024) reported R² \= 0.903 with Weighted Least Squares, and Khotimah et al. (2025) found MAE 0.035 for a neural network versus 0.047 for Random Forest. These results use different data and metrics, so they are not directly comparable. Bukvić et al. (2022) used linear regression on Croatian listings, and Zheng (2025) noted that ensembles are stable for standard vehicles but underfit luxury ones. Herlangga et al. (2025) reported a MAPE of 3.41% with Support Vector Regression.

Gradient boosting builds trees sequentially, and tree-based models do not require feature scaling (Géron, 2022, ch. 6). Anggara et al. (2025) showed XGBoost outperforming linear, Lasso, and Ridge models, and Yılmaz & Selvi (2023) found XGBoost best on web-scraped used-car data (R² \= 0.973). CatBoost handles categorical features directly (Huang et al., 2023), and Valarmathi et al. (2023) reported 86.28% for CatBoost against 87.16% for Random Forest (Breiman, 2001). LightGBM also supports categorical features (Huang et al., 2023\) and has been applied to used-car prices with tuning (Aulady et al., 2024).

A single price hides uncertainty. Quantile regression (Koenker & Bassett, 1978\) estimates the 10th and 90th percentiles of the price distribution. De Besi (2023) applied quantile and conformal quantile regression with LightGBM on United States listings and compared interval width and coverage, where coverage is the share of actual prices inside the interval. More broadly, big data analytics supports managerial decisions, but its use in small firms and nonprofits is under-studied (Didas et al., 2024; Di Berardino & Vona, 2023), and Ozay et al. (2026) observed that gradient boosting is common in retail dynamic-pricing research, though this does not show comparative effectiveness.

Most reviewed studies test one or two algorithms on one dataset. None of the reviewed studies compares XGBoost (Chen & Guestrin, 2016), CatBoost (Prokhorenkova et al., 2018), and LightGBM (Ke et al., 2017\) on used-car listings together with a quantile-based price range. This study addresses that gap.

## **1.3 Research Questions and Scope** {#1.3-research-questions-and-scope}

The study asks: (1) how do XGBoost, CatBoost, and LightGBM perform under a VIN-grouped split with leakage-free feature engineering; (2) how accurate are they under percentage, logarithmic, outlier-robust, and business-tolerance metrics; (3) how well do models trained on Craigslist listings transfer to an external dealer dataset that was never used for training; (4) does the 10%–90% range reach its nominal 80% coverage; and (5) how well do US-trained models transfer to Indonesian listings, as an exploratory check. The target is the asking price in a listing, not the final transaction price, and the training data come from the United States.

# **Chapter 2\. Methodology** {#chapter-2.-methodology}

## **2.1 Datasets** {#2.1-datasets}

The primary dataset is vehicles.csv from Kaggle, a collection of used-car listings from Craigslist in the United States. The second is the Large Car Dataset (cisautomotiveapi, Kaggle), which contains dealer listings. Both were processed with DuckDB. Two analysis datasets were built (Table 1): a Craigslist dataset with 13 features, used for training, tuning, and testing, and a dealer dataset with the 10 features shared by both sources, used only for external validation.

**Table 1.** Raw and cleaned datasets. Source: hasil/hasil_setara.json (protokol.jumlah_baris).

| Dataset | Raw rows | Cleaned rows | Features |
| :---- | ----- | ----- | ----- |
| Craigslist (vehicles.csv) | 295,451 | 179,190 | 13 |
| Dealer data (CIS) | 5,695,015 | 850,080 | 10 |

Features in the Craigslist dataset are year, odometer, manufacturer, model, condition, cylinders, fuel, title status, transmission, drive, size, type, and paint color; the target is price in USD. The dealer dataset provides year, odometer, manufacturer, model, transmission, fuel, type, cylinders, drive, and paint color; condition, title status, and size are absent and are filled as missing during external validation.

## **2.2 Data Cleaning** {#2.2-data-cleaning}

For Craigslist we removed new and salvage listings and kept prices of USD 100 and above; no model-year or odometer bounds are applied in the final protocol. Duplicates were removed in two branches: listings with a VIN by VIN, price, and odometer, and listings without a VIN by make, model, year, odometer, and price. The stage-1 documentation records 222,838 Craigslist listings for the USD 100 floor on its 426,880-row snapshot; on the local 295,451-row file the same cleaning steps yield 179,190 listings (Section 5.2). After splitting, a price cap at the 99.9th percentile of the training partition (USD 211,060.58) is applied to all three partitions. For the dealer data we removed VINs whose new/used status is inconsistent, then kept prices of USD 100 to 95,000, and finally kept the latest record per VIN, yielding 850,080 rows. Imputation uses the training-partition median only, and dealer odometer readings of 0 or less are treated as missing.

## **2.3 Data Splitting** {#2.3-data-splitting}

Listings were grouped by VIN (with manufacturer, model, and year as fallback) and split in two stages with GroupShuffleSplit (random state 42\) into train, validation, and test partitions (Table 2). Code assertions confirm that no group appears in more than one partition. The validation partition was used for early stopping, and the test partition was evaluated once after the configurations were fixed. The training-partition price cap of USD 211,060.58 is applied after the split; it removes 130 listings from train, 19 from validation, and 33 from test. The dealer dataset is not split; it is evaluated once as a whole after training.

**Table 2.** Partition sizes (listings). Source: hasil/hasil_setara.json (protokol.jumlah_baris) and hasil/log_setara.txt (test share).

| Dataset | Train | Validation | Test | Test share | Group overlap |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Craigslist | 128,939 | 14,176 | 35,893 | 20.0% | 0 |

## **2.4 Feature Engineering** {#2.4-feature-engineering}

Derived features are vehicle age (2026 minus year), log of odometer, miles per year, and a brand-model key. High-cardinality variables (manufacturer, model, brand-model) use 5-fold out-of-fold smoothed target encoding (smoothing 20\) and frequency encoding, and low-cardinality variables use one-hot encoding, giving 73 columns. All three boosting models, including CatBoost, receive this same matrix; CatBoost's native categorical handling is not used. All encoding statistics come from the training partition only.

## **2.5 Models and Training** {#2.5-models-and-training}

We trained XGBoost, CatBoost, and LightGBM under one equal treatment protocol: the same 73-column matrix, a tuning budget of 8 random trials per model (random state 42), early stopping of 50 rounds on the validation partition, a maximum of 1,500 trees, and CPU-only training. Table 3 lists the winning configuration of each model. Random Forest (Breiman, 2001) and a mean-price baseline are computed as references; the Random Forest figures come from an earlier run under a different protocol and test partition and are not re-run here.

**Table 3.** Winning configuration of each model after 8 tuning trials (validation RMSE in USD). Source: hasil/hasil_setara.json (tuning.\*.parameter_terbaik, tuning.\*.trials).

| Model | Validation RMSE | Winning parameters |
| :---- | ----- | ----- |
| CatBoost | 7,497.97 | depth 9; learning rate 0.07150664592404099; L2 3.2676417657817622; random strength 5.924145688620425 |
| XGBoost | 7,529.32 | max depth 10; learning rate 0.0554840098004973; min child weight 7.348118405270449; lambda 1.5930522616241019; subsample 0.8832290311184181; column sample 0.608233797718321 |
| LightGBM | 7,535.16 | max depth 10; leaves 31; learning rate 0.06458653672756898; min child samples 7; lambda 0.10994335574766201; subsample 0.9879639408647978; column sample 0.9329770563201687 |

## **2.6 Price-Range Estimation** {#2.6-price-range-estimation}

Two additional quantile models per algorithm were trained with quantile loss at α \= 0.10 and α \= 0.90, using the winning configuration of that algorithm. The interval \[q10, q90\] has a nominal coverage of 80%. We report empirical coverage (the share of prices inside the interval), mean interval width, and pinball loss.

## **2.7 Evaluation Metrics** {#2.7-evaluation-metrics}

The evaluation module computes 13 regression metrics and 4 interval metrics. This report focuses on MAE and RMSE (in USD), R², MdAPE (median absolute percentage error, robust to outliers), and Within ±20% (the share of predictions within 20% of the actual price). MedAE, P95 absolute error, and mean bias are used for secondary comparison.

# **Chapter 3\. Results** {#chapter-3.-results}

## **3.1 Craigslist Test Set** {#3.1-craigslist-test-set}

Table 4 reports results on the 35,893 test listings. XGBoost has the lowest MAE, RMSE, MedAE, and MdAPE and the highest R² among the three boosting models. CatBoost has the lowest P95 error (USD 12,636.15) and the smallest bias (+USD 83.67). The mean baseline predicts the training-partition mean of USD 15,511.62 for every listing and gives an MAE of USD 9,934.84 with an R² of −0.0003. Random Forest is shown for reference only: it comes from an earlier run under a different protocol and test partition, so its row is not directly comparable to the rows above it.

**Table 4.** Craigslist test results (35,893 listings; MAE and RMSE in USD as stored in the output file). Source: hasil/hasil_setara.json (evaluasi_test, evaluasi_baseline). \*Random Forest from docs/LAPORAN_AKHIR.md line 96, an earlier run under a different protocol, not re-run here.

| Model | MAE | RMSE | R² | MdAPE | Within ±20% |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Mean baseline | 9,934.84 | 14,759.38 | −0.0003 | 59.92% | 18.47% |
| Random Forest \* | 3,655.54 | 6,524.03 | 0.7460 | 17.38% | 55.51% |
| XGBoost | **3,723.26** | **7,222.28** | **0.7605** | **18.27%** | **53.67%** |
| CatBoost | 3,767.79 | 7,260.05 | 0.7580 | 18.64% | 52.72% |
| LightGBM | 3,805.50 | 7,227.08 | 0.7602 | 19.17% | 51.64% |

## **3.2 External Validation on CIS** {#3.2-external-validation-on-cis}

Table 5 reports results on the 850,080 dealer rows, which were never used for training, tuning, or early stopping. XGBoost again records the lowest MAE and RMSE (USD 6,149.21 and 9,102.97) and the highest R² (0.3892), but all three models degrade sharply relative to the Craigslist test set: R² falls to 0.2624–0.3892 and MdAPE rises to 25.71%–31.15%. The mean baseline gives an R² of −0.1557 on this set.

**Table 5.** External validation on dealer data (850,080 listings; MAE and RMSE in USD). Source: hasil/hasil_setara.json (evaluasi_cis, evaluasi_baseline.cis).

| Model | MAE | RMSE | R² | MdAPE | Within ±20% |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Mean baseline | 8,751.99 | 12,521.05 | −0.1557 | 37.43% | 28.96% |
| XGBoost | **6,149.21** | **9,102.97** | **0.3892** | **25.71%** | **39.57%** |
| CatBoost | 6,624.99 | 9,628.20 | 0.3167 | 28.54% | 34.94% |
| LightGBM | 7,040.48 | 10,003.26 | 0.2624 | 31.15% | 30.47% |

## **3.3 Price-Range Estimation** {#3.3-price-range-estimation}

Table 6 shows the \[q10, q90\] ranges for all three models on both evaluation sets. On the Craigslist test set, coverage ranges from 72.63% (XGBoost) to 76.95% (LightGBM) against the 80% target, with mean widths of USD 9,556.36 to 11,053.51. On the external dealer set, coverage falls to 47.90%–54.83%.

**Table 6.** Quantile range results (nominal coverage 80%). Source: hasil/hasil_setara.json (evaluasi_test.\*.kuantil, evaluasi_cis.\*.kuantil).

| Model | Dataset | Coverage | Mean width (USD) | Pinball q10 | Pinball q90 |
| :---- | :---- | ----- | ----- | ----- | ----- |
| XGBoost | Test | 72.63% | 9,556.36 | 788.21 | 1,081.00 |
| CatBoost | Test | 75.20% | 10,535.67 | 791.47 | 1,077.88 |
| LightGBM | Test | 76.95% | 11,053.51 | 803.66 | 1,077.55 |
| XGBoost | CIS | 47.90% | 9,551.51 | 1,071.81 | 3,252.34 |
| CatBoost | CIS | 51.79% | 10,368.76 | 1,060.70 | 2,930.01 |
| LightGBM | CIS | 54.83% | 11,875.80 | 1,176.39 | 2,925.97 |

## **3.4 Prototype Web Application** {#3.4-prototype-web-application}

A Flask web application serves the models. The user enters vehicle specifications and a purchase price; the application returns the three model predictions, a consensus price (the median of the three), a price range, and the estimated profit or loss against the purchase price. Engine capacity is mapped to a cylinder count (up to 1,000 cc to 3 cylinders, 1,001–2,500 cc to 4, 2,501–3,500 cc to 6, above 3,500 cc to 8), and Rupiah values use a fixed rate of Rp 16,000 per USD. Smoke tests of the health, home, and prediction endpoints returned HTTP 200\. These tests check that the service runs, not that its predictions are accurate for Indonesia.

# **Chapter 4\. Analysis** {#chapter-4.-analysis}

## **4.1 Model Comparison** {#4.1-model-comparison}

On the Craigslist test set the three boosting models are practically tied: R² ranges from 0.7580 to 0.7605, and the MAE gap between XGBoost and CatBoost is USD 44.53 (1.20%). XGBoost leads on most metrics and CatBoost on a few (lowest P95 error and smallest bias), so the choice among the three matters little for accuracy here. The experiments use one split and one random seed, so we did not test whether these small differences are statistically significant and do not rank the three models with confidence. XGBoost reduces the mean-baseline MAE by 62.53%. Random Forest (Table 4) comes from an earlier run under a different protocol and test partition, so it is not compared directly.

The protocol is the one described in Section 2.5, executed on 15 December 2026 (hasil/hasil_setara.json, meta.waktu_run). Two full executions of the pipeline produced identical metric values, so the reported numbers are reproducible from the saved configuration. Tuning found validation RMSE of 7,497.97 (CatBoost), 7,529.32 (XGBoost), and 7,535.16 (LightGBM), which are close to each other and confirm that the three models were given the same budget.

## **4.2 External Validation on Dealer Data** {#4.2-external-validation-on-dealer-data}

The same locked models were evaluated on 850,080 dealer rows (Table 5). Accuracy drops sharply: R² falls from 0.7580–0.7605 on the Craigslist test set to 0.2624–0.3892 on dealer data, MAE rises from USD 3,723.26–3,805.50 to USD 6,149.21–7,040.48, and the mean bias turns strongly negative (−USD 4,207.28 to −USD 5,892.37), meaning the models systematically underpredict dealer asking prices. Coverage of the 10th–90th percentile range falls from 72.63%–76.95% to 47.90%–54.83%. The dealer rows differ from Craigslist listings in several ways: they come from dealer inventory rather than private sellers, condition, title status, and size are absent and filled as missing, and dealer odometer readings of 0 or less are treated as missing. The models were not retrained or recalibrated on these data, so this measures transfer, not achievable accuracy on dealer data; a model trained on dealer data would be needed to judge the latter.

## **4.3 Feature Importance** {#4.3-feature-importance}

Table 7 ranks the five largest features of each final mean model. LightGBM concentrates importance on year (25.30%) and odometer (17.47%), followed by the model and brand-model target encodings (9.20% and 8.54%). CatBoost spreads importance more evenly: the largest share is vehicle age (9.58%), followed by year (9.56%) and log odometer (8.67%). XGBoost's largest share is the diesel fuel indicator (8.58%), followed by year (5.07%) and the 12-cylinder indicator (4.33%). Year, vehicle age, and odometer are correlated, so their shares overlap. The diesel indicator is probably a proxy for trucks and larger engines; we did not test this. CatBoost shares are prediction-values change, while XGBoost and LightGBM shares are total gain, so the columns are indicative rather than strictly comparable. Importance shares are descriptive, not causal.

**Table 7.** Top five features by importance share in the final mean models. Source: hasil/hasil_setara.json (analisis_fitur).

| Rank | CatBoost | XGBoost | LightGBM |
| :---- | :---- | :---- | :---- |
| 1 | vehicle_age 9.58% | fuel\_\_diesel 8.58% | year 25.30% |
| 2 | year 9.56% | year 5.07% | odometer 17.47% |
| 3 | log_odometer 8.67% | cylinders\_\_12 cylinders 4.33% | model_te 9.20% |
| 4 | manufacturer_te 7.50% | cylinders\_\_8 cylinders 3.98% | brand_model_te 8.54% |
| 5 | model_te 6.57% | condition\_\_fair 3.44% | manufacturer_te 5.85% |

## **4.4 Error by Segment** {#4.4-error-by-segment}

Table 8 breaks down the XGBoost test error by price band and model-year group. Relative error is highest at both ends of the price range (MdAPE 25.92% at USD 70,000 and above, 25.30% below USD 10,000) and lowest in the USD 20,000–40,000 band (13.25%), while absolute MAE rises with price from USD 2,479.84 to USD 31,349.89. By model year, error is lowest for 2010–2015 (MAE USD 2,473.49, MdAPE 18.57%) and higher for both older (≤2009: MAE USD 4,061.08, MdAPE 29.60%) and newer (2016–2026: MAE USD 4,336.76) vehicles, consistent with the higher price level of newer cars. The groups above 2026 (21 listings) and without a year (4 listings) are too small for stable estimates and are listed for completeness. CatBoost and LightGBM show the same pattern (analisis_segmen in the output file).

**Table 8.** XGBoost test error by price band and model-year group. Source: hasil/hasil_setara.json (analisis_segmen.XGBoost).

| Group | Segment | n | MAE (USD) | MdAPE |
| :---- | :---- | ----- | ----- | ----- |
| Price | 0–10,000 | 16,771 | 2,479.84 | 25.30% |
| Price | 10,000–20,000 | 10,758 | 2,926.72 | 14.84% |
| Price | 20,000–40,000 | 6,472 | 5,014.07 | 13.25% |
| Price | 40,000–70,000 | 1,505 | 10,618.37 | 15.92% |
| Price | ≥70,000 | 387 | 31,349.89 | 25.92% |
| Year | ≤2009 | 9,829 | 4,061.08 | 29.60% |
| Year | 2010–2015 | 10,472 | 2,473.49 | 18.57% |
| Year | 2016–2026 | 15,567 | 4,336.76 | 13.85% |
| Year | >2026 | 21 | 12,694.24 | 50.05% |
| Year | Without year | 4 | 10,889.18 | 312.90% |

## **4.5 Interval Coverage** {#4.5-interval-coverage}

On the Craigslist test set, the ranges fall short of the nominal 80% by 7.37 percentage points (XGBoost), 4.80 (CatBoost), and 3.05 (LightGBM). Widths average USD 9,556.36–11,053.51, reflecting spread in asking prices that the listing attributes do not explain. On the external dealer set the shortfall is much larger: coverage of 47.90%–54.83% means the ranges miss roughly half of dealer prices. The q90 pinball loss rises from USD 1,077.55–1,081.00 on the test set to USD 2,925.97–3,252.34 on dealer data, consistent with the underprediction bias in Section 4.2.

## **4.6 Exploratory Test on Indonesian Listings** {#4.6-exploratory-test-on-indonesian-listings}

We compared the US-trained models with 609 Carsome listings from about 2023 (the year is an assumption we have not verified). Only 68 listings (11.17%) have a model that appears in the US training data with at least 30 training rows, so only those could be tested. Variant A uses the data as they are, and Variant B adjusts for the 2023 snapshot year. Table 9 shows that every model predicts above the listed price: the median predicted-to-listed ratio is 1.22–1.31 for XGBoost, about 1.36 for the consensus, and 1.90–2.30 for CatBoost. The CatBoost ranges contain only 10.29% (Variant A) and 14.71% (Variant B) of listed prices, far below 80%. Price levels, taxes, import duties, and tastes differ between the two markets, and the local data lack cylinders, drive, and fuel, which were filled as missing. The test is based on 68 listings, 35 of them Honda, and is exploratory; it was not used for tuning.

**Table 9.** Carsome test (68 listings; ratio \= predicted ÷ listed price). Source: runs/uji_silang_indonesia.json (metrik_keseluruhan.varian_a, metrik_keseluruhan.varian_b).

| Variant | Model | Median ratio | MdAPE | Within ±20% | q10–q90 coverage |
| :---- | :---- | ----- | ----- | ----- | ----- |
| A (as is) | CatBoost | 2.30 | 130.21% | 1.47% | 10.29% |
| A (as is) | XGBoost | 1.31 | 31.21% | 36.76% | – |
| A (as is) | Consensus | 1.36 | 35.69% | 33.82% | – |
| B (adjusted) | CatBoost | 1.90 | 90.18% | 19.12% | 14.71% |
| B (adjusted) | XGBoost | 1.22 | 41.83% | 25.00% | – |
| B (adjusted) | Consensus | 1.37 | 38.74% | 26.47% | – |

# **Chapter 5\. Discussion** {#chapter-5.-discussion}

## **5.1 Interpretation and Business Use** {#5.1-interpretation-and-business-use}

The results support using the models as a price reference only for listings similar to their training data; the external dealer test shows a large accuracy drop (R² 0.2624–0.3892 against 0.7580–0.7605 on the test set) and systematic underprediction of dealer prices. On the test set, 51.64%–53.67% of predictions fall within 20% of the asking price, so roughly one listing in two is more than 20% off; on dealer data the share falls to 30.47%–39.57%. The mean range widths of USD 9,556.36–11,053.51 make clear that a point estimate is only a guide. The profit-or-loss output of the web application should therefore be read together with the range, not on its own.

Our test R² of 0.7580–0.7605 is lower than values reported in some earlier studies (for example, 0.973 in Yılmaz & Selvi, 2023), but those studies use different data and metrics. Our test partitions never share a VIN group with training data, which avoids the duplicate-listing leakage that can inflate scores; we have not measured how much the score would change without this protection.

## **5.2 Limitations** {#5.2-limitations}

First, the target is the asking price, not the transaction price, and the data are from the United States; the Rupiah values are a fixed-rate conversion. Second, the Carsome test (68 listings) shows the models over-predict Indonesian prices, so they are not ready for local use without retraining. Third, the main results come from one split and one seed, without significance tests, and the tuning budget is only 8 trials per model. Fourth, the Random Forest row in Table 4 comes from an earlier run under a different protocol and test partition, so it is not directly comparable, and it was not re-run under the final protocol. Fifth, condition, title status, and size are absent from the dealer data and are filled as missing, and dealer odometer readings of 0 or less are treated as missing, so the external evaluation uses weaker features than the test set. Sixth, the final design follows the proposal: dealer data are used only for external validation, never for training, and the only other external check is the small Carsome test. In addition, the local vehicles.csv file holds 295,451 rows, which differs from the 426,880-row snapshot used in the stage-1 documentation (recorded in audit_perbedaan.md, line 21); this is why the row counts differ from the stage-1 targets of 178,273 training, 44,565 test, and 222,838 total listings. Finally, the dealer data's geographic coverage and collection period are not fully verified.

## **5.3 Future Work** {#5.3-future-work}

The most valuable next step is collecting Indonesian listings and retraining, followed by a larger equal-budget hyperparameter search (beyond the 8 trials per model used here), repeated seeds, and calibration of the interval, for example with conformal prediction (De Besi, 2023). Training and calibrating on dealer data would show how much of the external accuracy drop is due to distribution shift rather than model capacity.

# **Chapter 6\. Conclusion** {#chapter-6.-conclusion}

Under a VIN-grouped split, XGBoost, CatBoost, and LightGBM reached R² of 0.7580–0.7605 on 35,893 Craigslist test listings (MdAPE 18.27%–19.17%), cutting the mean-baseline MAE of USD 9,934.84 to USD 3,723.26–3,805.50. The differences among the three boosting models are small (an MAE spread of USD 82.24 across the three) and were not tested for significance. Quantile ranges covered 72.63%–76.95% of test prices against an 80% target. On 850,080 external dealer rows the same models gave R² of 0.2624–0.3892, coverage of 47.90%–54.83%, and a systematic underprediction bias, so Craigslist-trained models do not transfer well to dealer inventory. The exploratory Indonesian test shows that the models over-predict local prices and their ranges do not transfer, so the practical next step is retraining on Indonesian data.

# **References** {#references}

**Anggara, J., Ramadhan, F. R., Syofian, A. F., Panjaitan, A. A., & Fithra, R. F. (2025).** Pengembangan sistem prediksi harga dan rekomendasi mobil bekas berbasis machine learning. Journal of Technology and Informatics (JoTI), 7(1), 11–23. [https\://doi.org/10.37802/joti.v7i1.987](https://doi.org/10.37802/joti.v7i1.987)   
**Aulady, M. A., Hudawi AS, A., & Arifin, Z. (2024).** Improve metode LightGBM untuk prediksi harga mobil bekas menggunakan hyper-parameter tuning. TRILOGI: Jurnal Ilmu Teknologi, Kesehatan, dan Humaniora, 5(3), 456–467. [https\://doi.org/10.33650/trilogi.v5i3.9000](https://doi.org/10.33650/trilogi.v5i3.9000)   
**Badan Pusat Statistik. (2025).** Number of motor vehicle by type (unit), 2021–2024 \[Statistical table\]. Source: Indonesian National Police. [https\://www\.bps.go.id/en/statistics-table/2/NTcjMg==/perkembangan-jumlah-kendaraan-bermotor-menurut-jenis--unit-.html](https://www.bps.go.id/en/statistics-table/2/NTcjMg==/perkembangan-jumlah-kendaraan-bermotor-menurut-jenis--unit-.html)   
**Breiman, L. (2001).** Random forests. Machine Learning, 45(1), 5–32. [https\://doi.org/10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)  
**Bukvić, L., Pašagić Škrinjar, J., Fratrović, T., & Abramović, B. (2022).** Price prediction and classification of used-vehicles using supervised machine learning. Sustainability, 14(24), 17034\. [https\://doi.org/10.3390/su142417034](https://doi.org/10.3390/su142417034)   
**Chen, T., & Guestrin, C. (2016).** XGBoost: A scalable tree boosting system. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (pp. 785–794). ACM. [https\://doi.org/10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)  
**De Besi, E. (2023).** Conformal prediction of used car prices \[Master's thesis\]. Universidade de Lisboa. [https\://repositorio.ulisboa.pt/jspui/handle/10400.5/31162](https://repositorio.ulisboa.pt/jspui/handle/10400.5/31162)  
**Di Berardino, D., & Vona, S. (2023).** Discovering the relationship between big data, big data analytics, and decision making: A structured literature review. European Scientific Journal, 19(19), 1\. [https\://doi.org/10.19044/esj.2023.v19n19p1](https://doi.org/10.19044/esj.2023.v19n19p1)   
**Didas, M., Chali, F., & Elisa, N. (2024).** The nexus of big data and big data analytics for managerial business-driven decision-making: A systematic review analysis. Journal of ICT Systems, 2(1), 36–58. [https\://doi.org/10.56279/jicts.v2i1.49](https://doi.org/10.56279/jicts.v2i1.49)   
**Géron, A. (2022).** Hands-on machine learning with Scikit-Learn, Keras, and TensorFlow (3rd ed.). O'Reilly Media. [https\://www\.oreilly.com/library/view/hands-on-machine-learning-with-scikit-learn-keras-and-tensorflow/9781098125967/](https://www.oreilly.com/library/view/hands-on-machine-learning-with-scikit-learn-keras-and-tensorflow/9781098125967/)   
**Herlangga, Pangestika, M. W., & Alkadri, S. P. A. (2025).** Prediksi harga mobil bekas menggunakan algoritma Support Vector Regression. CoSciTech, 6(3), 399–404. [https\://doi.org/10.37859/coscitech.v6i3.10545](https://doi.org/10.37859/coscitech.v6i3.10545)   
**Huang, J., Yu, Z., Ning, Z., & Hu, D. (2023).** Used car price prediction analysis based on machine learning. In N. Radojević et al. (Eds.), ICAID 2022 (AHIS, Vol. 7, pp. 356–364). Atlantis Press. [https\://doi.org/10.2991/978-94-6463-010-7\_37](https://doi.org/10.2991/978-94-6463-010-7_37)   
**Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017).** LightGBM: A highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems, 30, 3146–3154. [https\://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree](https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree)  
**Khotimah, E. K., Swasono, D. I., & Fajarianto, G. W. (2025).** Forecasting used car prices using machine learning. IT Journal Research and Development, 9(2), 123–139. [https\://doi.org/10.25299/itjrd.2025.18031](https://doi.org/10.25299/itjrd.2025.18031)   
**Koenker, R., & Bassett, G. (1978).** Regression quantiles. Econometrica, 46(1), 33–50. [https\://doi.org/10.2307/1913643](https://doi.org/10.2307/1913643)  
**Kumar, S., & Sinha, A. (2024).** Predicting used car prices with regression techniques. International Journal of Computer Trends and Technology, 72(6), 132–141. [https\://doi.org/10.14445/22312803/IJCTT-V72I6P118](https://doi.org/10.14445/22312803/IJCTT-V72I6P118)   
**Ozay, D., Jahanbakht, M., & Wang, S. (2026).** AI-based dynamic pricing: A cross industry bibliometric review of trends, challenges, and future directions. Journal of Theoretical and Applied Electronic Commerce Research, 21(8), 280\. [https\://doi.org/10.3390/jtaer21080280](https://doi.org/10.3390/jtaer21080280)   
**Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018).** CatBoost: Unbiased boosting with categorical features. Advances in Neural Information Processing Systems, 31, 6638–6648. [https\://arxiv.org/abs/1706.09516](https://arxiv.org/abs/1706.09516)  
**Valarmathi, B., Srinivasa Gupta, N., Santhi, K., Chellatamilan, T., Kavitha, A., Raahil, A., & Padmavathy, N. (2023).** Price estimation of used cars using machine learning algorithms. In Cognitive Computing and Cyber Physical Systems: IC4S 2022\. Springer. [https\://doi.org/10.1007/978-3-031-28975-0\_3](https://doi.org/10.1007/978-3-031-28975-0_3)   
**Yılmaz, S., & Selvi, İ. H. (2023).** Price prediction using web scraping and machine learning algorithms in the used car market. Sakarya University Journal of Computer and Information Sciences, 6(2), 140–148. [https\://doaj.org/article/90aad749a0ec4259ad9d8efafd554619](https://doaj.org/article/90aad749a0ec4259ad9d8efafd554619)   
**Zheng, Y. (2025).** Machine learning optimization and challenges in used car price prediction. ITM Web of Conferences, 70, 04032\. [https\://doi.org/10.1051/itmconf/20257004032](https://doi.org/10.1051/itmconf/20257004032) 

[image1]: <data:image/png;base64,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>
