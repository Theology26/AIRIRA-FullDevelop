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

[**Chapter 1. Introduction	1**](#chapter-1.-introduction)

[1.1 Background	1](#1.1-background)

[1.2 Related Work and Research Gap	1](#1.2-related-work-and-research-gap)

[1.3 Research Questions and Scope	2](#1.3-research-questions-and-scope)

[**Chapter 2. Methodology	2**](#chapter-2.-methodology)

[2.1 Datasets	2](#2.1-datasets)

[2.2 Data Cleaning	3](#2.2-data-cleaning)

[2.3 Data Splitting	3](#2.3-data-splitting)

[2.4 Feature Engineering	3](#2.4-feature-engineering)

[2.5 Models and Training	4](#2.5-models-and-training)

[2.6 Price-Range Estimation	4](#2.6-price-range-estimation)

[2.7 Evaluation Metrics	4](#2.7-evaluation-metrics)

[**Chapter 3. Results	4**](#chapter-3.-results)

[3.1 Craigslist Test Set	4](#3.1-craigslist-test-set)

[3.2 External Validation on CIS	5](#3.2-external-validation-on-cis)

[3.3 Price-Range Estimation	5](#3.3-price-range-estimation)

[3.4 Prototype Web Application	6](#3.4-prototype-web-application)

[**Chapter 4. Analysis	6**](#chapter-4.-analysis)

[4.1 Model Comparison	6](#4.1-model-comparison)

[4.2 External Validation on Dealer Data	7](#4.2-external-validation-on-dealer-data)

[4.3 Feature Importance	7](#4.3-feature-importance)

[4.4 Error by Segment	7](#4.4-error-by-segment)

[4.5 Interval Coverage	8](#4.5-interval-coverage)

[4.6 Exploratory Test on Indonesian Listings	8](#4.6-exploratory-test-on-indonesian-listings)

[4.7 Post-hoc CIS Analysis	9](#4.7-post-hoc-cis-analysis)

[**Chapter 5. Discussion	10**](#chapter-5.-discussion)

[5.1 Interpretation and Business Use	10](#5.1-interpretation-and-business-use)

[5.2 Limitations	10](#5.2-limitations)

[5.3 Future Work	11](#5.3-future-work)

[**Chapter 6. Conclusion	11**](#chapter-6.-conclusion)

[**References	11**](#references)

# **Abstract** {#abstract}

Used-car asking prices are hard to judge, and a single point estimate hides uncertainty. This study compares three gradient boosting regressors (XGBoost, CatBoost, and LightGBM) under one equal treatment protocol, with Random Forest as a same-protocol comparison model and a mean-price baseline as a floor reference, and estimates an 80% price range (10th to 90th percentile) with quantile regression. Raw listings from the Craigslist snapshot vehicles2.csv (426,880 rows) and a dealer dataset (5,695,015 rows) were cleaned with DuckDB into a Craigslist dataset (223,052 rows) and a dealer dataset (850,080 rows) that is used only for external validation. After a training-partition price cap, the Craigslist data were split by VIN group into training (178,273) and test (44,565) partitions with no overlapping groups; a 31,192-row calibration slice was carved from the training groups and never used for fitting. On the test set, XGBoost reached an MAE of USD 3,485.90 and a median absolute percentage error (MdAPE) of 16.62%, while CatBoost reached the highest R² (0.7739) and the lowest RMSE (USD 6,163.81); the three boosting models stayed within 0.0034 R² of each other and reduced the mean-baseline MAE of USD 9,751.54 to a range of USD 3,485.90 to 3,551.85. Quantile ranges covered 72.16% to 76.87% of actual prices against an 80% target, and calibration on the held-out slice raised XGBoost to 79.82%. Evaluated on 850,080 external dealer rows that were never used in training, the models diverge from their test-set behavior: Random Forest, a same-protocol comparison model, gives R² 0.5410 while the boosting models give R² of \-0.0045 to 0.1050 and coverage of 55.83% to 61.31%, so accuracy drops sharply on dealer inventory. A post-hoc analysis (Section 4.7) attributes the drop mainly to a price-level and model-year shift between the two sources; it does not change the main model or any number in the protocol results. An exploratory test on 60 Indonesian Carsome listings showed systematically high predictions, so the models need retraining on local data before use in Indonesia.

**Keywords:** used-car price prediction; gradient boosting; quantile regression; big data; asking price

# **Chapter 1. Introduction** {#chapter-1.-introduction}

## **1.1 Background** {#1.1-background}

Used cars are increasingly chosen over new ones as new-car prices rise (Bukvić et al., 2022). Passenger cars in Indonesia increased from 16,413,348 units in 2021 to 18,948,976 in 2022 and 20,444,507 in 2024 (Badan Pusat Statistik, 2025). Yet a used car's asking price is hard to judge: it depends on age, make, mileage, fuel, transmission, engine capacity, and previous owners (Kumar & Sinha, 2024). Without reliable reference, sellers may price too high and buyers may overpay (Anggara et al., 2025).

Machine learning can support this decision, but a single predicted number says nothing about how uncertain it is. This project therefore predicts the asking price and also estimates a 10%–90% price range. We also hypothesize, as a link to SDG 12 (Responsible Consumption and Production), that transparent price estimates help keep vehicles in use longer. This is a hypothesis to examine, not a proven result, and the experiments in this report do not test it.

## **1.2 Related Work and Research Gap** {#1.2-related-work-and-research-gap}

Non-linear models usually outperform simple regression on vehicle data. Kumar & Sinha (2024) reported R² \= 0.903 with Weighted Least Squares, and Khotimah et al. (2025) found MAE 0.035 for a neural network versus 0.047 for Random Forest. These results use different data and metrics, so they are not directly comparable. Bukvić et al. (2022) used linear regression on Croatian listings, and Zheng (2025) noted that ensembles are stable for standard vehicles but underfit luxury ones. Herlangga et al. (2025) reported a MAPE of 3.41% with Support Vector Regression.

Gradient boosting builds trees sequentially, and tree-based models do not require feature scaling (Géron, 2022, ch. 6). Anggara et al. (2025) showed XGBoost outperforming linear, Lasso, and Ridge models, and Yılmaz & Selvi (2023) found XGBoost best on web-scraped used-car data (R² \= 0.973). CatBoost handles categorical features directly (Huang et al., 2023), and Valarmathi et al. (2023) reported 86.28% for CatBoost against 87.16% for Random Forest (Breiman, 2001). LightGBM also supports categorical features (Huang et al., 2023\) and has been applied to used-car prices with tuning (Aulady et al., 2024).

A single price hides uncertainty. Quantile regression (Koenker & Bassett, 1978\) estimates the 10th and 90th percentiles of the price distribution. De Besi (2023) applied quantile and conformal quantile regression with LightGBM on United States listings and compared interval width and coverage, where coverage is the share of actual prices inside the interval. More broadly, big data analytics supports managerial decisions, but its use in small firms and nonprofits is under-studied (Didas et al., 2024; Di Berardino & Vona, 2023), and Ozay et al. (2026) observed that gradient boosting is common in retail dynamic-pricing research, though this does not show comparative effectiveness.

Most reviewed studies test one or two algorithms on one dataset. None of the reviewed studies compares XGBoost (Chen & Guestrin, 2016), CatBoost (Prokhorenkova et al., 2018), and LightGBM (Ke et al., 2017\) on used-car listings together with a quantile-based price range. This study addresses that gap.

## **1.3 Research Questions and Scope** {#1.3-research-questions-and-scope}

The study asks: (1) how do XGBoost, CatBoost, and LightGBM perform under a VIN-grouped split with leakage-free feature engineering, with Random Forest as a same-protocol reference; (2) how accurate are they under percentage, logarithmic, outlier-robust, and business-tolerance metrics; (3) how well do models trained on Craigslist listings transfer to an external dealer dataset that was never used for training; (4) does the 10%–90% range reach its nominal 80% coverage, and does calibration on a held-out slice close the gap; and (5) how well do US-trained models transfer to Indonesian listings, as an exploratory check. The target is the asking price in a listing, not the final transaction price, and the training data come from the United States.

# **Chapter 2. Methodology** {#chapter-2.-methodology}

## **2.1 Datasets** {#2.1-datasets}

The primary dataset is vehicles2.csv (426,880 rows), the Craigslist snapshot of used-car listings from the United States used in the stage-3 documentation; the local vehicles.csv file holds 295,451 rows, is a different snapshot (recorded in audit_perbedaan.md, line 21), and is not used by this protocol. The second dataset is the Large Car Dataset (cisautomotiveapi, Kaggle), which contains dealer listings (5,695,015 rows). Both were processed with DuckDB. Two analysis datasets were built (Table 1): a Craigslist dataset with 13 source features, used for training, tuning, calibration, and testing, and a dealer dataset with the 10 features shared by both sources, used only for external validation (their effect is examined post hoc in Section 4.7).

**Table 1.** Raw and cleaned datasets. Source: hasil/hasil_final.json (protokol.langkah_bersih, protokol.jumlah_baris).

| Dataset | Raw rows | Cleaned rows | Source features |
| :---- | ----- | ----- | ----- |
| Craigslist (vehicles2.csv) | 426,880 | 223,052 | 13 |
| Dealer data (CIS) | 5,695,015 | 850,080 | 10 |

Features in the Craigslist dataset are year, odometer, manufacturer, model, condition, cylinders, fuel, title status, transmission, drive, size, type, and paint color; the target is price in USD. The dealer dataset provides year, odometer, manufacturer, model, transmission, fuel, type, cylinders, drive, and paint color; condition, title status, and size are absent and are filled as missing during external validation. After feature engineering both sources are represented by the same 77-column matrix (Section 2.4).

## **2.2 Data Cleaning** {#2.2-data-cleaning}

For Craigslist we removed new and salvage listings (424,974 rows remain), kept prices of USD 100 and above (388,998), removed prices above the 99.9th percentile computed on the post-condition data (USD 119,991.11; 388,573), and removed duplicates in two branches: listings with a VIN by VIN, price, and odometer, and listings without a VIN by make, model, year, odometer, and price, yielding 223,052 listings. No model-year or odometer bounds are applied in the final protocol. After splitting, a price cap at the 99.9th percentile of the training partition (USD 95,000.00) is applied to all partitions and removes 214 listings, leaving 222,838 in total. For the dealer data the SQL pipeline first removes listings with a mixed new/used status per VIN (53,577 VINs; 157,632 rows with isNew false, reproduced by an independent DuckDB probe in hasil/verify_cis_sql.txt), which leaves 3,738,202 of the 5,695,015 raw rows, then removes those mixed VINs (3,580,570), keeps prices of USD 100 to 95,000 (2,898,767), and finally keeps the latest record per VIN under a total ordering of all output columns, yielding 850,080 rows. Imputation uses the training-partition median only, and dealer odometer readings of 0 or less are treated as missing.

## **2.3 Data Splitting** {#2.3-data-splitting}

Listings are grouped by VIN (with manufacturer, model, and year as fallback key when the VIN is missing). The cleaned data are split with GroupKFold (5 folds, no shuffling, random state 42\) into a locked test partition (fold 3\) and a training side; on the training side a GroupShuffleSplit (random state 42\) carves out a 10% validation partition for early stopping, and a second GroupShuffleSplit carves a 20% calibration slice out of the fit groups (Table 2). Code assertions confirm that no group appears in more than one partition and that the calibration slice shares no group with validation or test. The training-partition price cap of USD 95,000.00 is computed from the whole training side and applied before the calibration carve; it removes 214 listings across the partitions. The validation partition is used for early stopping, the calibration slice only for the coverage decision in Section 2.6, and the test partition is evaluated once after the configurations are fixed. The dealer dataset is not split; it is evaluated once as a whole after training.

**Table 2.** Partition sizes (listings). Source: hasil/hasil_final.json (protokol.jumlah_baris).

| Dataset | Fit model | Calibration | Validation | Test | Total | Test share | Group overlap |
| :---- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| Craigslist | 129,389 | 31,192 | 17,692 | 44,565 | 222,838 | 20.0% | 0 |

Fit model, calibration, and validation together form the training side of 178,273 listings (129,389 \+ 31,192 \+ 17,692); fit plus calibration is the fit block of 160,581 used to build the feature statistics.

## **2.4 Feature Engineering** {#2.4-feature-engineering}

Derived features are vehicle age (2026 minus year), log of odometer, miles per year, and a brand-model key. High-cardinality variables (manufacturer, model, brand-model) use 5-fold out-of-fold smoothed target encoding (smoothing 20\) and frequency encoding, and low-cardinality variables use one-hot encoding, giving 77 columns. All four models, including CatBoost, receive this same matrix; CatBoost's native categorical handling is not used. All encoding statistics come from the fit block (fit model plus calibration) only; validation, test, and the external datasets reuse the stored artifacts unchanged.

## **2.5 Models and Training** {#2.5-models-and-training}

We trained XGBoost, CatBoost, and LightGBM under one equal treatment protocol: the same 77-column matrix, a tuning budget of 8 random trials per model (random state 42\), early stopping of 50 rounds on the validation partition, a maximum of 1,500 trees, and CPU-only training. Random Forest (Breiman, 2001) is run under the identical budget and matrix as a same-protocol comparison model, not a second main model, and a mean-price baseline is computed as a floor reference. Table 3 lists the winning configuration of each model.

**Table 3.** Winning configuration of each model after 8 tuning trials (validation RMSE in USD). Source: hasil/hasil_final.json (tuning.\*.trials).

| Model | Validation RMSE | Winning parameters |
| :---- | ----- | ----- |
| CatBoost | 5,960.51 | depth 9; learning rate 0.07150664592404099; L2 3.2676417657817622; random strength 5.924145688620425 |
| XGBoost | 5,964.34 | max depth 10; learning rate 0.0554840098004973; min child weight 7.348118405270449; lambda 1.5930522616241019; subsample 0.8832290311184181; column sample 0.608233797718321 |
| LightGBM | 6,022.23 | max depth 10; leaves 31; learning rate 0.06458653672756898; min child samples 7; lambda 0.10994335574766201; subsample 0.9879639408647978; column sample 0.9329770563201687 |
| RandomForest | 6,481.84 | trees 569; max depth 17; min samples leaf 6; max features 0.30054513608871003 |

## **2.6 Price-Range Estimation** {#2.6-price-range-estimation}

Two additional quantile models per boosting algorithm were trained with quantile loss at α \= 0.10 and α \= 0.90, using the winning configuration of that algorithm; Random Forest serves only as a mean model and has no interval. The interval \[q10, q90\] has a nominal coverage of 80%. We report empirical coverage (the share of prices inside the interval), mean interval width, and pinball loss.

Coverage is then checked on the 31,192-row calibration slice that was never used for fitting. When a model's calibration coverage deviates from 80% by more than 5 percentage points, a per-tail quantile adjustment is estimated on that slice (the 10th percentile of actual minus q10 for the lower tail, the 90th percentile of actual minus q90 for the upper tail) and applied everywhere that model's ranges are reported; otherwise the raw ranges are kept unchanged. On this run CatBoost (75.58%, deviation \-4.42 points) and LightGBM (76.57%, deviation \-3.43 points) stayed within the threshold, while XGBoost (72.31%, deviation \-7.69 points) received adjustments of \-472.48 (q10) and \+606.58 (q90) dollars, which bring its calibration coverage to 80.00%. The test and dealer sets play no part in this decision.

## **2.7 Evaluation Metrics** {#2.7-evaluation-metrics}

The evaluation module computes 13 regression metrics and 4 interval metrics. This report focuses on MAE and RMSE (in USD), R², MdAPE (median absolute percentage error, robust to outliers), and Within ±20% (the share of predictions within 20% of the actual price). MedAE, P95 absolute error, and mean bias are used for secondary comparison. Interval results are reported both raw and, where calibration was applied, after calibration.

# **Chapter 3. Results** {#chapter-3.-results}

## **3.1 Craigslist Test Set** {#3.1-craigslist-test-set}

Table 4 reports results on the 44,565 test listings. XGBoost has the lowest MAE (USD 3,485.90), the lowest MdAPE (16.62%), and the lowest MedAE (USD 1,857.46) among all models. CatBoost has the lowest RMSE (USD 6,163.81), the highest R² (0.7739), the lowest P95 error (USD 12,240.30), and the smallest bias among the boosting models (+USD 185.57, close to XGBoost's +USD 184.85). The mean baseline predicts the training-partition mean of USD 15,209.94 for every listing and gives an MAE of USD 9,751.54 with an R² of \-0.0000. Random Forest, the same-protocol comparison model, gives an MAE of USD 3,834.49 and an R² of 0.7383, slightly behind the boosting models on this set; it is trained and evaluated under the same protocol and partition, so its row is directly comparable.

**Table 4.** Craigslist test results (44,565 listings; MAE and RMSE in USD as stored in the output file). Source: hasil/hasil_final.json (evaluasi_test, evaluasi_baseline.test).

| Model | MAE | RMSE | R² | MdAPE | Within ±20% |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Mean baseline | 9,751.54 | 12,962.51 | \-0.0000 | 59.87% | 18.36% |
| Random Forest (comparison model) | 3,834.49 | 6,630.79 | 0.7383 | 18.59% | 52.95% |
| XGBoost | **3,485.90** | 6,165.81 | 0.7737 | **16.62%** | **57.15%** |
| CatBoost | 3,513.63 | **6,163.81** | **0.7739** | 17.03% | 56.25% |
| LightGBM | 3,551.85 | 6,209.15 | 0.7705 | 17.17% | 55.75% |

## **3.2 External Validation on CIS** {#3.2-external-validation-on-cis}

Table 5 reports results on the 850,080 dealer rows, which were never used for training, tuning, or early stopping. Random Forest, the comparison model, records the lowest error on this set (MAE USD 5,150.64, RMSE USD 7,890.97, R² 0.5410). Among the boosting models XGBoost again records the lowest MAE and RMSE (USD 7,938.53 and 11,018.60) and the highest R² (0.1050), but all three degrade sharply relative to the Craigslist test set: R² falls to \-0.0045–0.1050 and MdAPE rises to 35.91%–39.87%. The mean baseline gives an R² of \-0.1768 on this set. Section 4.7 analyzes why these dealer results diverge from the test results.

**Table 5.** External validation on dealer data (850,080 listings; MAE and RMSE in USD). Source: hasil/hasil_final.json (evaluasi_cis, evaluasi_baseline.cis).

| Model | MAE | RMSE | R² | MdAPE | Within ±20% |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Mean baseline | 8,816.75 | 12,634.89 | \-0.1768 | 38.21% | 29.50% |
| Random Forest (comparison model) | **5,150.64** | **7,890.97** | **0.5410** | **20.95%** | **47.80%** |
| XGBoost | 7,938.53 | 11,018.60 | 0.1050 | 35.91% | 24.70% |
| CatBoost | 8,510.29 | 11,378.85 | 0.0456 | 39.84% | 19.47% |
| LightGBM | 8,648.87 | 11,673.22 | \-0.0045 | 39.87% | 20.50% |

## **3.3 Price-Range Estimation** {#3.3-price-range-estimation}

Table 6 shows the \[q10, q90\] ranges for all three boosting models on both evaluation sets, reported raw. On the Craigslist test set, coverage ranges from 72.16% (XGBoost) to 76.87% (LightGBM) against the 80% target, with mean widths of USD 9,162.79 to 10,588.30. After calibration XGBoost covers 79.82% of test prices with a mean width of USD 10,240.99, while CatBoost and LightGBM keep their raw ranges. On the external dealer set, raw coverage falls to 55.83%–61.31%; calibrated XGBoost reaches 62.16% there with a mean width of USD 13,843.15.

**Table 6.** Quantile range results, raw (nominal coverage 80%). Source: hasil/hasil_final.json (evaluasi_test.\*.kuantil, evaluasi_cis.\*.kuantil).

| Model | Dataset | Coverage | Mean width (USD) | Pinball q10 | Pinball q90 |
| :---- | :---- | ----- | ----- | ----- | ----- |
| XGBoost | Test | 72.16% | 9,162.79 | 814.33 | 911.66 |
| CatBoost | Test | 75.75% | 10,129.03 | 821.92 | 909.84 |
| LightGBM | Test | 76.87% | 10,588.30 | 827.58 | 923.98 |
| XGBoost | CIS | 55.99% | 12,764.44 | 1,252.12 | 1,896.51 |
| CatBoost | CIS | 55.83% | 12,972.92 | 1,303.06 | 1,976.16 |
| LightGBM | CIS | 61.31% | 15,378.71 | 1,434.97 | 1,709.63 |

## **3.4 Prototype Web Application** {#3.4-prototype-web-application}

A Flask web application serves the models. The user enters vehicle specifications and a purchase price; the application returns the three model predictions, a consensus price (the median of the three), a price range, and the estimated profit or loss against the purchase price. Engine capacity is mapped to a cylinder count (up to 1,000 cc to 3 cylinders, 1,001–2,500 cc to 4, 2,501–3,500 cc to 6, above 3,500 cc to 8), and Rupiah values use a fixed rate of Rp 16,000 per USD. Smoke tests of the health, home, and prediction endpoints returned HTTP 200\. These tests check that the service runs, not that its predictions are accurate for Indonesia.

# **Chapter 4. Analysis** {#chapter-4.-analysis}

## **4.1 Model Comparison** {#4.1-model-comparison}

On the Craigslist test set the three boosting models are practically tied: R² ranges from 0.7705 to 0.7739, and the MAE gap between XGBoost and CatBoost is USD 27.73 (0.80%); the full spread from XGBoost to LightGBM is USD 65.95. XGBoost leads on MAE, MdAPE, and MedAE, CatBoost on RMSE, R², and P95 error, so the choice among the three matters little for accuracy here. The experiments use one split and one random seed, so we did not test whether these small differences are statistically significant and do not rank the three models with confidence. XGBoost reduces the mean-baseline MAE by 64.25%. Random Forest sits USD 348.59 of MAE behind XGBoost on the test set but records the lowest error on the dealer set (Section 4.2), which is a reminder that one partition does not settle the ranking.

The protocol is the one described in Section 2.5, executed on 16 December 2026 (hasil/hasil_final.json, meta.waktu_run). Five full script executions (each with a saved log or JSON artifact) and one full notebook execution of the pipeline produced identical metric values (only timestamps differ); two additional shared-feature runs of the post-hoc ablation reproduced identical values of their own (Section 4.7), so the reported numbers are reproducible from the saved configuration. Tuning found validation RMSE of 5,960.51 (CatBoost), 5,964.34 (XGBoost), 6,022.23 (LightGBM), and 6,481.84 (Random Forest), which are close to each other and confirm that the models were given the same budget.

## **4.2 External Validation on Dealer Data** {#4.2-external-validation-on-dealer-data}

The same locked models were evaluated on 850,080 dealer rows (Table 5). Accuracy drops sharply for the boosting models: R² falls from 0.7705–0.7739 on the Craigslist test set to \-0.0045–0.1050 on dealer data, MAE rises from USD 3,485.90–3,551.85 to USD 7,938.53–8,648.87, and the mean bias turns strongly negative (\-USD 7,425.20 to \-USD 8,268.23), meaning the models systematically underpredict dealer asking prices. Random Forest, the comparison model, degrades far less (R² 0.5410, bias \-USD 3,959.08), plausibly because its averaged trees extrapolate less aggressively, though we did not test that explanation. Coverage of the 10th–90th percentile range falls from 72.16%–76.87% to 55.83%–61.31%. The dealer rows differ from Craigslist listings in several ways: they come from dealer inventory rather than private sellers, condition, title status, and size are absent and filled as missing, and dealer odometer readings of 0 or less are treated as missing. The models were not retrained or recalibrated on these data, so this measures transfer, not achievable accuracy on dealer data; a model trained on dealer data would be needed to judge the latter. Section 4.7 examines the causes of this drop post hoc and separates what the data support from what remains a hypothesis.

## **4.3 Feature Importance** {#4.3-feature-importance}

Table 7 ranks the five largest features of each final mean model. LightGBM concentrates importance on year (36.59%) and the brand-model target encoding (18.15%), followed by odometer (8.76%). CatBoost spreads importance more evenly: the largest share is vehicle age (11.48%), followed by year (9.80%) and the model target encoding (8.65%). XGBoost's largest share is the diesel fuel indicator (12.69%), followed by year (6.62%) and vehicle age (6.43%). Random Forest follows CatBoost's pattern with vehicle age (16.79%) and year (15.89%) on top. Year, vehicle age, and odometer are correlated, so their shares overlap. The diesel indicator is probably a proxy for trucks and larger engines; we did not test this. CatBoost shares are prediction-values change, XGBoost and LightGBM shares are total gain, and Random Forest shares are impurity decrease, so the columns are indicative rather than strictly comparable. Importance shares are descriptive, not causal.

**Table 7.** Top five features by importance share in the final mean models. Source: hasil/hasil_final.json (analisis_fitur).

| Rank | CatBoost | XGBoost | LightGBM | RandomForest |
| :---- | :---- | :---- | :---- | :---- |
| 1 | vehicle_age 11.48% | fuel\_\_diesel 12.69% | year 36.59% | vehicle_age 16.79% |
| 2 | year 9.80% | year 6.62% | brand_model_te 18.15% | year 15.89% |
| 3 | model_te 8.65% | vehicle_age 6.43% | odometer 8.76% | brand_model_te 12.64% |
| 4 | fuel\_\_diesel 6.59% | brand_model_te 4.50% | fuel\_\_diesel 5.47% | model_te 9.43% |
| 5 | brand_model_te 5.99% | cylinders\_\_4 cylinders 4.10% | model_te 3.32% | odometer 8.57% |

## **4.4 Error by Segment** {#4.4-error-by-segment}

Table 8 breaks down the XGBoost test error by price band and model-year group. Relative error is highest at both ends of the price range (MdAPE 26.81% at USD 70,000 and above, 22.96% below USD 10,000) and lowest in the USD 20,000–40,000 band (12.72%), while absolute MAE rises with price from USD 2,656.31 to USD 24,162.52. By model year, error is lowest for 2016–2026 (MAE USD 5,355.77, MdAPE 12.72%) in relative terms and for 2010–2015 (MAE USD 2,880.14) in absolute terms, while vehicles from 2009 and earlier show the largest relative error (MdAPE 23.73%). No test listing has a model year above 2026, so that band does not appear; the 122 listings without a year are listed for completeness. CatBoost, LightGBM, and Random Forest show the same pattern (analisis_segmen in the output file).

**Table 8.** XGBoost test error by price band and model-year group. Source: hasil/hasil_final.json (analisis_segmen.XGBoost).

| Group | Segment | n | MAE (USD) | MdAPE |
| :---- | :---- | ----- | ----- | ----- |
| Price | 0–10,000 | 20,496 | 2,656.31 | 22.96% |
| Price | 10,000–20,000 | 12,804 | 2,662.12 | 13.51% |
| Price | 20,000–40,000 | 9,055 | 4,708.46 | 12.72% |
| Price | 40,000–70,000 | 2,012 | 9,642.34 | 14.72% |
| Price | ≥70,000 | 198 | 24,162.52 | 26.81% |
| Year | ≤2009 | 17,814 | 2,808.99 | 23.73% |
| Year | 2010–2015 | 15,463 | 2,880.14 | 14.19% |
| Year | 2016–2026 | 11,166 | 5,355.77 | 12.72% |
| Year | Without year | 122 | 7,965.55 | 20.48% |

## **4.5 Interval Coverage** {#4.5-interval-coverage}

On the Craigslist test set the raw ranges fall short of the nominal 80% by 7.84 percentage points (XGBoost), 4.25 (CatBoost), and 3.13 (LightGBM); the calibration decision of Section 2.6 leaves CatBoost and LightGBM unchanged and raises XGBoost to 79.82%, a shortfall of 0.18 points, at the cost of a wider mean range (USD 9,162.79 to 10,240.99). Widths on the test set average USD 9,162.79–10,588.30 raw, reflecting spread in asking prices that the listing attributes do not explain. On the external dealer set the shortfall is much larger: raw coverage of 55.83%–61.31% means the ranges miss 18.69 to 24.17 percentage points of dealer prices (calibrated XGBoost still misses 37.84%). The q90 pinball loss rises from USD 909.84–923.98 on the test set to USD 1,709.63–1,976.16 on dealer data, consistent with the underprediction bias in Section 4.2.

## **4.6 Exploratory Test on Indonesian Listings** {#4.6-exploratory-test-on-indonesian-listings}

We compared the US-trained models with 609 Carsome listings from about 2023 (the year is an assumption we have not verified). Only 60 listings (9.85%) have a model that appears in the US training data with at least 30 training rows, so only those could be tested. Variant A uses the data as they are, and Variant B adjusts for the 2023 snapshot year. Table 9 shows that every model predicts above the listed price in Variant A: the median predicted-to-listed ratio is 1.24 for XGBoost, 1.33 for the consensus, 1.35 for CatBoost, and 1.42 for LightGBM. Variant B brings the ratios much closer to one (XGBoost 1.05, LightGBM 1.04, consensus 1.11, CatBoost 1.17), which supports the snapshot-year adjustment. The CatBoost ranges contain only 28.33% (Variant A) and 41.67% (Variant B) of listed prices, far below 80%; LightGBM's ranges do best at 68.33% and 71.67%, and calibrated XGBoost reaches 55.00% in both variants. Price levels, taxes, import duties, and tastes differ between the two markets, and the local data lack cylinders, drive, and fuel, which were filled as missing. The test is based on 60 listings and is exploratory; it was not used for tuning. This Carsome check is separate from the post-hoc CIS analysis in Section 4.7.

**Table 9.** Carsome test (60 listings; ratio \= predicted ÷ listed price). Source: hasil/hasil_final.json (evaluasi_carsome.varian_a, evaluasi_carsome.varian_b).

| Variant | Model | Median ratio | MdAPE | Within ±20% | Coverage (raw) | Coverage (calibrated) |
| :---- | :---- | ----- | ----- | ----- | ----- | ----- |
| A (as is) | CatBoost | 1.35 | 35.32% | 26.67% | 28.33% | 28.33% |
| A (as is) | XGBoost | 1.24 | 24.36% | 43.33% | 48.33% | 55.00% |
| A (as is) | LightGBM | 1.42 | 41.72% | 40.00% | 68.33% | 68.33% |
| A (as is) | Consensus | 1.33 | 33.11% | 30.00% | – | – |
| B (adjusted) | CatBoost | 1.17 | 23.90% | 43.33% | 41.67% | 41.67% |
| B (adjusted) | XGBoost | 1.05 | 25.55% | 48.33% | 51.67% | 55.00% |
| B (adjusted) | LightGBM | 1.04 | 37.58% | 26.67% | 71.67% | 71.67% |
| B (adjusted) | Consensus | 1.11 | 30.06% | 40.00% | – | – |

## **4.7 Post-hoc CIS Analysis** {#4.7-post-hoc-cis-analysis}

This section is a post-hoc analysis: it was designed after the protocol results of Sections 3.1 and 3.2 were fixed, it does not change the main model or any number in Tables 4 through 9, and none of its outcomes feed back into training, tuning, or calibration. It asks how much of the dealer-set drop comes from the source features that the dealer data lack, and what the error structure on dealer data looks like once the models are locked. The analysis reuses the identical protocol (8 tuning trials, random state 42) with one switch, FEATURE_SET, which selects the feature columns: full (the protocol's 77 columns) or shared (the 10 raw columns present in both sources). The shared mode is an ablation, not a second main result, and it was run twice with identical metric values.

**Feature-set ablation.** Table 10 reports the shared-feature run. The shared matrix keeps 61 columns instead of 77 columns, and test accuracy drops only slightly: XGBoost MAE rises from USD 3,485.90 to USD 3,684.58 and R² falls from 0.7737 to 0.7549, and Random Forest moves from an R² of 0.7383 to 0.7289. On the dealer set the direction reverses for every model: Random Forest improves from R² 0.5410 to 0.6066 and from MAE USD 5,150.64 to USD 4,664.46, and the boosting models improve from R² \-0.0045–0.1050 to 0.4837–0.5495 with MAE of USD 5,281.96–5,591.39 instead of USD 7,938.53–8,648.87. Mean bias on dealer data narrows: the most negative of the four models moves from \-USD 8,268.23 in the full run to \-USD 4,417.67 in the shared run, and the least negative from \-USD 3,959.08 to \-USD 3,040.59. The three columns that exist only in the source data (condition, title status, size) are filled as missing for every dealer row in the full run, so removing them from training recovers most of the transfer gap at a small in-domain cost. This supports the missing-column domain gap as one cause of the drop; it does not prove it is the only cause, because the shared runs also change the matrix width and every encoding fitted with it.

**Table 10.** Shared-feature ablation on the locked protocol (test and dealer metrics). Source: hasil/hasil_ablation_shared.json (evaluasi_test, evaluasi_cis).

| Model | Test MAE | Test R² | Dealer MAE | Dealer R² |
| :---- | ----- | ----- | ----- | ----- |
| Random Forest | 3,927.38 | 0.7289 | 4,664.46 | 0.6066 |
| XGBoost | 3,684.58 | 0.7549 | 5,439.05 | 0.5045 |
| CatBoost | 3,721.06 | 0.7548 | 5,281.96 | 0.5495 |
| LightGBM | 3,724.09 | 0.7525 | 5,591.39 | 0.4837 |

**Price level and data quality.** Two structural facts frame the remaining error. First, the dealer price distribution sits above the training distribution: median USD 17,788 against USD 10,999 in the fit partition, mean USD 20,106.97 against USD 15,209.94, and the interquartile range USD 11,999–25,967 against USD 5,990–20,500. Second, the shared columns are heavily degraded on dealer rows: transmission is missing or other for 75.1% of rows, paint color for 86.79%, drive for 42.67%, and at least one shared categorical for 98.55% of rows, while manufacturer and model are almost complete (0.02% and 0.08%); condition, title status, and size are absent from the source and fall back to missing for 100% of rows. Brand-model coverage is high: 833,909 of 850,080 dealer rows carry a brand-model seen in training, only 16,171 rows (1.90%) fall outside it, and 654 rows (0.08%) lack brand or model entirely.

**Table 11.** Mean bias error by price decile on dealer data, full feature set (USD; positive means overprediction). Source: hasil/diagnostik_cis.json (full.mbe_desil).

| Decile | Upper bound | n | Random Forest | XGBoost |
| :---- | ----- | ----- | ----- | ----- |
| 1 | 7,756 | 85,011 | 1,351.20 | \-431.22 |
| 2 | 10,893 | 85,012 | \-53.54 | \-2,081.03 |
| 3 | 13,444 | 85,017 | \-1,150.62 | \-3,450.91 |
| 4 | 15,500 | 85,341 | \-2,127.17 | \-4,804.73 |
| 5 | 17,788 | 84,727 | \-2,878.26 | \-5,752.16 |
| 6 | 20,200 | 84,941 | \-3,421.35 | \-6,564.02 |
| 7 | 23,981 | 85,008 | \-4,102.58 | \-7,809.89 |
| 8 | 27,995 | 86,055 | \-4,817.02 | \-9,329.84 |
| 9 | 34,857 | 83,961 | \-6,616.93 | \-12,221.34 |
| 10 | 95,000 | 85,007 | \-15,800.71 | \-21,847.61 |

**Error structure.** Mean bias worsens monotonically with price: Random Forest moves from 1,351.20 at the cheapest decile to \-USD 15,800.71 at the dearest, and XGBoost from \-USD 431.22 to \-USD 21,847.61; CatBoost and LightGBM show the same shape in the saved diagnostics. The shared-feature runs keep the gradient (Random Forest 1,273.59 to \-USD 13,550.95), so the shape is not an artifact of the missing columns. The gradient also appears by model year: on 2012 and earlier Random Forest mean bias is \-USD 372.61 across 212,446 rows, on 2013–2017 it is \-USD 4,600.52 across 522,995 rows, and on 2018 and newer \-USD 7,673.86 across 114,474 rows; XGBoost shows the same ordering (\-USD 2,605.07, \-USD 8,087.90, \-USD 13,337.31). A further 165 rows have no year and are excluded from these groups. Restricting the full run to the 833,909 dealer rows whose brand-model appears in training barely changes the picture: Random Forest still gives an R² of 0.5551 (MAE USD 5,030.49) and XGBoost 0.0995 (MAE USD 7,847.36), so unseen brand-model vocabulary is not the main driver of the drop. In shared mode the same subset gives 0.6204 and 0.5227.

**Causes.** Taken together, the post-hoc evidence supports three causes of the drop: the price-level shift (dealer prices sit higher and bias worsens with price), the model-year shift (bias worsens for newer vehicles), and the missing-column domain gap shown by the ablation. It rejects one suspicion as the main cause: unseen brand-model vocabulary, because the subset analysis barely moves. One further hypothesis remains untested: dealer rows may differ from private listings in measurement and negotiation conventions, and nothing in this analysis separates those effects.

# **Chapter 5. Discussion** {#chapter-5.-discussion}

## **5.1 Interpretation and Business Use** {#5.1-interpretation-and-business-use}

The results support using the models as a price reference only for listings similar to their training data; the external dealer test shows a large accuracy drop (R² \-0.0045–0.1050 for the boosting models, 0.5410 for Random Forest, against 0.7705–0.7739 on the test set) and systematic underprediction of dealer prices. On the test set, 55.75%–57.15% of boosting predictions fall within 20% of the asking price, so roughly one listing in two is more than 20% off; on dealer data the share falls to 19.47%–24.70% for the boosting models (47.80% for Random Forest). The mean range widths of USD 9,162.79–10,588.30 make clear that a point estimate is only a guide. The profit-or-loss output of the web application should therefore be read together with the range, not on its own.

Our test R² of 0.7705–0.7739 is lower than values reported in some earlier studies (for example, 0.973 in Yılmaz & Selvi, 2023), but those studies use different data and metrics. Our test partitions never share a VIN group with training data, which avoids the duplicate-listing leakage that can inflate scores; we have not measured how much the score would change without this protection.

## **5.2 Limitations** {#5.2-limitations}

First, the target is the asking price, not the transaction price, and the data are from the United States; the Rupiah values are a fixed-rate conversion. Second, the Carsome test (60 listings) shows the models over-predict Indonesian prices, so they are not ready for local use without retraining. Third, the main results come from one split and one seed, without significance tests, and the tuning budget is only 8 trials per model. The external evaluation also uses a single dealer source cleaned by one pipeline, and on that source the 10th–90th percentile ranges miss 18.69 to 24.17 percentage points of prices (Section 4.5), which makes the range the weakest output there. The post-hoc analysis of Section 4.7 tests one alternative feature set on one split, so it shows a direction of effect, not a robustness bound. Fourth, the calibration decision rests on a single 20% carve of the training groups with a fixed 5-point threshold; other splits could change which model is adjusted. Fifth, condition, title status, and size are absent from the dealer data and are filled as missing, and dealer odometer readings of 0 or less are treated as missing, so the external evaluation uses weaker features than the test set. Sixth, the final design follows the proposal: dealer data are used only for external validation, never for training, and the only other external check is the small Carsome test. In addition, the local vehicles.csv file holds 295,451 rows, which differs from the 426,880-row snapshot used in the stage-1 documentation (recorded in audit_perbedaan.md, line 21); this report runs on the 426,880-row snapshot, which reproduces the stage-1 row counts exactly. Finally, the dealer data's geographic coverage and collection period are not fully verified, and the Carsome snapshot year (2023) is an assumption.

## **5.3 Future Work** {#5.3-future-work}

The most valuable next step is collecting Indonesian listings and retraining, followed by a larger equal-budget hyperparameter search (beyond the 8 trials per model used here), repeated seeds, and calibration of the interval, for example with conformal prediction (De Besi, 2023). Training and calibrating on dealer data would show how much of the external accuracy drop is due to distribution shift rather than model capacity, and would also test why Random Forest holds up better there.

# **Chapter 6. Conclusion** {#chapter-6.-conclusion}

Under a VIN-grouped split, XGBoost, CatBoost, and LightGBM reached R² of 0.7705–0.7739 on 44,565 Craigslist test listings (MdAPE 16.62%–17.17%), cutting the mean-baseline MAE of USD 9,751.54 to USD 3,485.90–3,551.85. The differences among the three boosting models are small (an MAE spread of USD 65.95 across the three) and were not tested for significance. Quantile ranges covered 72.16%–76.87% of test prices against an 80% target, and calibration on a held-out 31,192-row slice raised XGBoost to 79.82%. On 850,080 external dealer rows the boosting models gave R² of \-0.0045–0.1050, coverage of 55.83%–61.31%, and a systematic underprediction bias, while Random Forest, a same-protocol comparison model, recorded R² 0.5410; Craigslist-trained models do not transfer well to dealer inventory, and a post-hoc analysis (Section 4.7) traces the drop mainly to a price-level and model-year shift between the two sources without changing the main result. The exploratory Indonesian test on 60 Carsome listings shows that the models over-predict local prices and their ranges do not transfer, so the practical next step is retraining on Indonesian data.

# **References** {#references}

**Anggara, J., Ramadhan, F. R., Syofian, A. F., Panjaitan, A. A., & Fithra, R. F. (2025).** Pengembangan sistem prediksi harga dan rekomendasi mobil bekas berbasis machine learning. Journal of Technology and Informatics (JoTI), 7(1), 11–23. [https://doi.org/10.37802/joti.v7i1.987](https://doi.org/10.37802/joti.v7i1.987)   
**Aulady, M. A., Hudawi AS, A., & Arifin, Z. (2024).** Improve metode LightGBM untuk prediksi harga mobil bekas menggunakan hyper-parameter tuning. TRILOGI: Jurnal Ilmu Teknologi, Kesehatan, dan Humaniora, 5(3), 456–467. [https://doi.org/10.33650/trilogi.v5i3.9000](https://doi.org/10.33650/trilogi.v5i3.9000)   
**Badan Pusat Statistik. (2025).** Number of motor vehicle by type (unit), 2021–2024 \[Statistical table\]. Source: Indonesian National Police. [https://www.bps.go.id/en/statistics-table/2/NTcjMg==/perkembangan-jumlah-kendaraan-bermotor-menurut-jenis--unit-.html](https://www.bps.go.id/en/statistics-table/2/NTcjMg==/perkembangan-jumlah-kendaraan-bermotor-menurut-jenis--unit-.html)   
**Breiman, L. (2001).** Random forests. Machine Learning, 45(1), 5–32. [https://doi.org/10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)  
**Bukvić, L., Pašagić Škrinjar, J., Fratrović, T., & Abramović, B. (2022).** Price prediction and classification of used-vehicles using supervised machine learning. Sustainability, 14(24), 17034. [https://doi.org/10.3390/su142417034](https://doi.org/10.3390/su142417034)   
**Chen, T., & Guestrin, C. (2016).** XGBoost: A scalable tree boosting system. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (pp. 785–794). ACM. [https://doi.org/10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)  
**De Besi, E. (2023).** Conformal prediction of used car prices \[Master's thesis\]. Universidade de Lisboa. [https://repositorio.ulisboa.pt/jspui/handle/10400.5/31162](https://repositorio.ulisboa.pt/jspui/handle/10400.5/31162)  
**Di Berardino, D., & Vona, S. (2023).** Discovering the relationship between big data, big data analytics, and decision making: A structured literature review. European Scientific Journal, 19(19), 1. [https://doi.org/10.19044/esj.2023.v19n19p1](https://doi.org/10.19044/esj.2023.v19n19p1)   
**Didas, M., Chali, F., & Elisa, N. (2024).** The nexus of big data and big data analytics for managerial business-driven decision-making: A systematic review analysis. Journal of ICT Systems, 2(1), 36–58. [https://doi.org/10.56279/jicts.v2i1.49](https://doi.org/10.56279/jicts.v2i1.49)   
**Géron, A. (2022).** Hands-on machine learning with Scikit-Learn, Keras, and TensorFlow (3rd ed.). O'Reilly Media. [https://www.oreilly.com/library/view/hands-on-machine-learning-with-scikit-learn-keras-and-tensorflow/9781098125967/](https://www.oreilly.com/library/view/hands-on-machine-learning-with-scikit-learn-keras-and-tensorflow/9781098125967/)   
**Herlangga, Pangestika, M. W., & Alkadri, S. P. A. (2025).** Prediksi harga mobil bekas menggunakan algoritma Support Vector Regression. CoSciTech, 6(3), 399–404. [https://doi.org/10.37859/coscitech.v6i3.10545](https://doi.org/10.37859/coscitech.v6i3.10545)   
**Huang, J., Yu, Z., Ning, Z., & Hu, Z. (2023).** Used car price prediction analysis based on machine learning. In N. Radojević et al. (Eds.), ICAID 2022 (AHIS, Vol. 7, pp. 356–364). Atlantis Press. [https://doi.org/10.2991/978-94-6463-010-7_37](https://doi.org/10.2991/978-94-6463-010-7_37)   
**Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017).** LightGBM: A highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems, 30, 3146–3154. [https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree](https://papers.nips.cc/paper/6907-lightgbm-a-highly-efficient-gradient-boosting-decision-tree)  
**Khotimah, E. K., Swasono, D. I., & Fajarianto, G. W. (2025).** Forecasting used car prices using machine learning. IT Journal Research and Development, 9(2), 123–139. [https://doi.org/10.25299/itjrd.2025.18031](https://doi.org/10.25299/itjrd.2025.18031)   
**Koenker, R., & Bassett, G. (1978).** Regression quantiles. Econometrica, 46(1), 33–50. [https://doi.org/10.2307/1913643](https://doi.org/10.2307/1913643)  
**Kumar, S., & Sinha, A. (2024).** Predicting used car prices with regression techniques. International Journal of Computer Trends and Technology, 72(6), 132–141. [https://doi.org/10.14445/22312803/IJCTT-V72I6P118](https://doi.org/10.14445/22312803/IJCTT-V72I6P118)   
**Ozay, D., Jahanbakht, M., & Wang, S. (2026).** AI-based dynamic pricing: A cross industry bibliometric review of trends, challenges, and future directions. Journal of Theoretical and Applied Electronic Commerce Research, 21(8), 280. [https://doi.org/10.3390/jtaer21080280](https://doi.org/10.3390/jtaer21080280)   
**Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018).** CatBoost: Unbiased boosting with categorical features. Advances in Neural Information Processing Systems, 31, 6638–6648. [https://arxiv.org/abs/1706.09516](https://arxiv.org/abs/1706.09516)  
**Valarmathi, B., Srinivasa Gupta, N., Santhi, K., Chellatamilan, T., Kavitha, A., Raahil, A., & Padmavathy, N. (2023).** Price estimation of used cars using machine learning algorithms. In Cognitive Computing and Cyber Physical Systems: IC4S 2022. Springer. [https://doi.org/10.1007/978-3-031-28975-0_3](https://doi.org/10.1007/978-3-031-28975-0_3)   
**Yılmaz, S., & Selvi, İ. H. (2023).** Price prediction using web scraping and machine learning algorithms in the used car market. Sakarya University Journal of Computer and Information Sciences, 6(2), 140–148. [https://doaj.org/article/90aad749a0ec4259ad9d8efafd554619](https://doaj.org/article/90aad749a0ec4259ad9d8efafd554619)   
**Zheng, Y. (2025).** Machine learning optimization and challenges in used car price prediction. ITM Web of Conferences, 70, 04032. [https://doi.org/10.1051/itmconf/20257004032](https://doi.org/10.1051/itmconf/20257004032) 
[image1]: <data:image/png;base64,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>
