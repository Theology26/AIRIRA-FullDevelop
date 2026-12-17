# Predicting Used-Car Asking Prices with Gradient Boosting Models and Price-Range Estimation

**SCIENTIFIC REPORT: PROJECT BASED LEARNING**
**BIG DATA ANALYTICS FOR BUSINESS**

CLASS: LA20

- Ferro Aprianto - 2802456246
- Valentino Irving - 2802429730
- Ruvy Rizqullah Ammar Hidayat - 2802485832
- Yosia Gractheo Boimau - 2802396354 [CONFIRM]

Big Data Analytics for Business
Computer Science Study Program
University of BINUS Malang
2026/2027

*Draft status: this report carries [VERIFY] and [CONFIRM] tags. Tag owners, reasons, and sources are listed in `verification_list.md`.*

## Abstract

Used-car asking prices are hard to judge, and a single point estimate hides uncertainty. This study compares three gradient boosting regressors (XGBoost, CatBoost, and LightGBM) with Random Forest and a median baseline for predicting used-car asking prices, and estimates an 80% price range (10th to 90th percentile) with quantile regression. Raw listings from Craigslist and a dealer source were cleaned with DuckDB and Apache Parquet into a Craigslist dataset (202,493 rows, 13 features) and a combined Big Data dataset (1,051,451 rows, 10 features plus an odometer-missing indicator). Both datasets were split into train, validation, and test partitions grouped by VIN, with zero group overlap. On the Craigslist test set (40,308 listings), XGBoost reached an MAE of USD 2,834.56, an R² of 0.8564, and an MdAPE of 14.59%, and the three boosting models differed by less than 0.3 percentage points of R². On the combined test set (211,161 listings), XGBoost reached an MAE of USD 2,480.62, an R² of 0.9003, and an MdAPE of 10.56%, with 76.42% of predictions within ±20% of the asking price. CatBoost quantile ranges covered 77.85% and 79.87% of actual prices against an 80% target. A separate equal-treatment re-run, which gave the three boosters one shared feature matrix and the same tuning budget, produced a test RMSE gap of USD 28.82 [VERIFY]. The same models evaluated on 831,912 CIS dealer listings reached R² between -0.5373 and -0.5697 [VERIFY], so they need retraining on local data before use in Indonesia.

**Keywords:** used-car price prediction; gradient boosting; quantile regression; big data; asking price

## 1. Introduction

### 1.1 Background

Used cars are increasingly chosen over new ones as new-car prices rise (Bukvic et al., 2022). Passenger cars in Indonesia increased from 16,413,348 units in 2021 to 18,948,976 in 2022 and 20,444,507 in 2024 (Badan Pusat Statistik, 2025). A used car's asking price is hard to judge: it depends on age, make, mileage, fuel, transmission, engine capacity, and previous owners (Kumar & Sinha, 2024). Without a reliable reference, sellers may price too high and buyers may overpay (Anggara et al., 2025). Sales platforms typically publish a single estimated figure and do not show an error distribution or a range that reflects uncertainty about the vehicle's condition [CONFIRM]. Evaluation that relies only on R² and MAE can also hide percentage-error imbalance on affordable cars and tail error on expensive ones, which motivates the wider metric set used in this study.

### 1.2 Research Questions

The study asks:

1. How do XGBoost, CatBoost, and LightGBM perform under a VIN-grouped split with leakage-free feature engineering, compared with Random Forest and a median baseline?
2. How accurate are they under percentage (MAPE, MdAPE, sMAPE), logarithmic (RMSLE), outlier-robust (MedAE), and business-tolerance (Within ±15% and ±20%) metrics, and do the [q10, q90] ranges reach their nominal 80% coverage?
3. Does the ranking among the three boosters change when all three receive identical treatment: one shared feature matrix, the same tuning budget, and the same early-stopping rules?
4. How well do models trained on United States listings transfer to CIS dealer inventory, as an external check?

The target is the asking price in a listing, not the final transaction price, and the training data come from the United States.

### 1.3 Relevance to Sustainable Development

Transparent price assessment supports Sustainable Development Goal 12 (Responsible Consumption and Production) by extending the service life of roadworthy used vehicles and helping buyers and sellers transact on empirical evidence. We treat this link as a hypothesis rather than a tested result: this study measures prediction accuracy on United States listings and does not measure vehicle lifetimes or transaction outcomes.

### 1.4 Scope

- The prediction target is the asking price of a listing, not the final transaction price after negotiation.
- The data are United States listings (Craigslist and the CIS dealer source). The Rupiah conversion in the web application (Rp 16,000 per USD) is a simulation aid and requires retraining on an Indonesian dataset before it can serve as a domestic transaction reference.
- Two experimental protocols are reported side by side and never mixed inside one table: the v3 protocol (main results, Sections 4.1 to 4.3) and the equal-treatment protocol (Sections 4.4 to 4.5). Absolute numbers from the two protocols are not compared across tables because they come from different cleaned populations.

## 2. Related Work

Gradient boosting on tree ensembles is the method family this study builds on. XGBoost (Chen & Guestrin, 2016) supplies the histogram boosting implementation that we run with CUDA acceleration, CatBoost (Prokhorenkova et al., 2018) supplies ordered target statistics for high-cardinality categorical features, and LightGBM (Ke et al., 2017) supplies leaf-wise boosting with measurable leaf complexity. Random Forest (Breiman, 2001) is included as a non-boosting comparator on the same feature matrix. Gradient boosting builds trees sequentially, and tree-based models do not require feature scaling (Géron, 2022, ch. 6).

Empirical used-car studies report a wide range of accuracy, on different data and with different metrics, so their scores are not directly comparable with ours. Kumar and Sinha (2024) reported R² = 0.903 with Weighted Least Squares, Khotimah et al. (2025) found a mean absolute error of 0.035 for a neural network against 0.047 for Random Forest on a normalized target, Bukvic et al. (2022) used linear regression on Croatian listings, Zheng (2025) noted that ensembles are stable for standard vehicles but underfit luxury ones, and Herlangga et al. (2025) reported a mean absolute percentage error of 3.41% with Support Vector Regression. Anggara et al. (2025) showed XGBoost outperforming linear, Lasso, and Ridge models, Yilmaz and Selvi (2023) found XGBoost strongest on web-scraped used-car data (R² = 0.973), Huang et al. (2023) documented CatBoost and LightGBM handling categorical features directly, Valarmathi et al. (2023) reported 86.28% for CatBoost against 87.16% for Random Forest, and Aulady et al. (2024) applied LightGBM with hyperparameter tuning to used-car prices.

A single price hides uncertainty. Quantile regression (Koenker & Bassett, 1978) estimates the 10th and 90th percentiles of the price distribution, which is the basis of our [q10, q90] range. De Besi (2023) applied quantile and conformal quantile regression with LightGBM on United States listings and compared interval width and coverage, where coverage is the share of actual prices inside the interval. Conformalized quantile regression (Romano et al., 2019) is the standard reference for calibrating interval coverage on a held-out set; we cite it as related work on interval calibration and do not apply it in this study. Partition isolation follows standard statistical learning practice (Hastie et al., 2009). More broadly, big data analytics supports managerial decisions, but its use in small firms and nonprofits is under-studied (Didas et al., 2024; Di Berardino & Vona, 2023), and Ozay et al. (2026) observed that gradient boosting is common in retail dynamic-pricing research, which does not by itself show comparative effectiveness.

Most reviewed studies test one or two algorithms on one dataset. None of the reviewed studies compares XGBoost (Chen & Guestrin, 2016), CatBoost (Prokhorenkova et al., 2018), and LightGBM (Ke et al., 2017) on used-car listings together with a quantile-based price range under a VIN-grouped split, and none re-runs the three under an identical feature matrix and tuning budget. This study addresses that gap.

## 3. Methodology

### 3.1 Data Sources

The primary dataset is `vehicles.csv` from Kaggle, a collection of used-car listings from Craigslist in the United States. The raw snapshot used in the first pipeline stage holds 426,880 rows [CONFIRM]; the local copy used for the equal-treatment re-run holds 295,451 rows [CONFIRM]. The second dataset is the Large Car Dataset (`cisautomotiveapi`, Kaggle), which contains dealer listings; the pipeline processes it as an Illinois dealer subset [CONFIRM], and elsewhere this report refers to it as CIS dealer listings. Both sources were processed with DuckDB and stored as Apache Parquet. Two analysis datasets were built (Table 1): a Craigslist dataset with 13 features, and a combined Big Data dataset with 10 harmonized features plus an odometer-missing indicator.

**Table 1.** Raw and cleaned datasets

| Dataset | Raw rows | Cleaned rows | Features |
| :---- | ----- | ----- | ----- |
| Craigslist (`vehicles.csv`) | 426,880 [CONFIRM] | 202,493 (v3) | 13 |
| CIS dealer source | 5,695,015 | 848,958 | 10 |
| Big Data (combined) | 6,121,895 | 1,051,451 | 10 + missing flag |

The features in the Craigslist dataset are year, odometer, manufacturer, model, condition, cylinders, fuel, title status, transmission, drive, size, type, and paint color; the target is price in USD. The combined dataset drops condition, title status, and size, which the dealer data do not provide.

### 3.2 Data Cleaning

Two cleaning protocols are used, one per experimental protocol.

**v3 protocol (main results).** For Craigslist we removed new and salvage listings and kept prices of USD 1,000 to 95,000, model years 1990 to 2026, and odometer readings of 100 to 500,000 miles. A missing condition value is recorded as `unknown`. Duplicates were removed in two branches: listings with a VIN by VIN, price, and odometer, and listings without a VIN by make, model, year, odometer, and price. For the dealer data we kept used vehicles, removed VINs with inconsistent new/used status, and kept the latest record per VIN. In the combined dataset, odometer values outside the valid range are marked missing and flagged by an indicator; imputation uses the training-partition median only. The stricter bounds give the final 202,493 Craigslist rows. Pemangkasan anomalous listings below USD 1,000 (such as USD 100 to 500 down-payment ads), mistyped years below 1990, and extreme odometer readings (0 or above 500,000 miles) prevents distortion of percentage metrics such as MAPE and RMSLE.

**Equal-treatment protocol.** The floor is lowered to USD 100 and the upper bound is set at the 99.9th percentile of the fit partition (USD 79,951), applied consistently to fit, validation, test, and the external CIS evaluation. Year and odometer bounds, the condition rules, and the two-branch dedup are identical to the v3 protocol. From the local 295,451-row snapshot this yields 101,215 cleaned rows [VERIFY].

Figure A03 shows the price distributions before and after the cap.

### 3.3 Data Splitting

All splits are two-stage `GroupShuffleSplit` partitions (`random_state=42`) over vehicle groups keyed by VIN, with a fallback key of manufacturer, model, and year when the VIN is absent, so no group can appear in two partitions (Hastie et al., 2009). Code assertions verify zero group overlap in every run.

**Table 2.** Partition sizes (listings)

| Dataset | Train | Validation | Test | Test share | Group overlap |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Craigslist (v3) | 138,117 (68.21%) | 24,068 (11.89%) | 40,308 (19.91%) | 19.91% | 0 |
| Big Data (v3) | 755,921 (71.89%) | 84,369 (8.02%) | 211,161 (20.08%) | 20.08% | 0 |
| Equal-treatment | 72,908 [VERIFY] | 8,067 [VERIFY] | 20,141 [VERIFY] | 19.90% | 0 |

The v3 Craigslist partitions hold 88,526, 15,623, and 26,038 groups; the Big Data partitions hold 704,984, 78,332, and 195,829 groups. The equal-treatment run splits 101,215 cleaned rows with an 80/20 group split and then takes 10% of the train side as validation [VERIFY]. The sacred test partition is touched once, after all parameters are locked.

### 3.4 Feature Engineering

Derived features are vehicle age (2026 minus year), log of odometer (`log1p`), miles per year (`odometer / max(vehicle_age, 1)`), and a brand-model key (`manufacturer_model`). For XGBoost, LightGBM, and Random Forest, high-cardinality variables (manufacturer, model, brand-model) use 5-fold out-of-fold smoothed target encoding (smoothing 20) and frequency encoding, and low-cardinality variables use one-hot encoding, giving 77 columns for Craigslist under the v3 protocol. CatBoost uses its own ordered target statistics on the categorical columns in the v3 pipeline (Prokhorenkova et al., 2018) [CONFIRM]. Under the equal-treatment protocol, one shared numeric matrix of 73 columns is built with the same recipe and fed to all three algorithms [VERIFY]. All encoding statistics come from the training partition only and are stored in `preprocessor_artifacts.json`.

### 3.5 Models and Tuning

**v3 protocol (main results).** We trained XGBoost, CatBoost, and LightGBM, with Random Forest (Breiman, 2001) on the Craigslist data and a median-price baseline as references. No automated hyperparameter search appears in this pipeline: configurations were fixed (Table 3) and the number of boosting rounds was chosen by early stopping on the validation partition. The Big Data models use smaller configurations than the Craigslist models [CONFIRM]. XGBoost ran on GPU (CUDA) and CatBoost on CPU, so training times are not hardware-comparable.

**Table 3.** Model configurations (v3 protocol)

| Model | Craigslist | Big Data |
| :---- | :---- | :---- |
| CatBoost | 2000 iterations, depth 10, learning rate 0.05, L2 1, early stop 100 (best iteration 1997) | 800 iterations, depth 8, learning rate 0.08, L2 2, early stop 60 [CONFIRM] |
| XGBoost | 2500 trees, depth 10, learning rate 0.03, subsample 0.85, colsample 0.75, min child weight 5, lambda 3.0, early stop 100 (best iteration 1232) | 1500 trees, depth 9, learning rate 0.05, subsample 0.85, colsample 0.80, early stop 80 [CONFIRM] |
| LightGBM | 2500 trees, 255 leaves, depth 12, learning rate 0.03, subsample 0.85, colsample 0.75, min child samples 25, lambda 5.0, early stop 100 (best iteration 1203) | 1500 trees, 127 leaves, depth 10, learning rate 0.05, subsample 0.85, colsample 0.80, early stop 80 [CONFIRM] |
| Random Forest | 150 trees, depth 18, min leaf 5, max features 0.5 [CONFIRM] | Not run |

**Equal-treatment protocol.** An audit of the v3 pipeline found unequal treatment across the three models in input features, tuning budget, early stopping, and validation size. The re-run removes those differences: one shared feature matrix, 8 randomized tuning trials per algorithm drawn from the search spaces in Appendix A, one seeded RandomState (42) per model, early stopping at 50 rounds, a maximum of 1,500 trees, selection of the trial with the lowest validation RMSE, XGBoost on CPU only, and quantile models for all three algorithms [VERIFY]. The run completes in 552 seconds [VERIFY].

### 3.6 Price-Range Estimation

Two additional models are trained with quantile loss at alpha = 0.10 and alpha = 0.90. The interval [q10, q90] has a nominal coverage of 80%. We report empirical coverage (the share of test prices inside the interval), mean interval width, and pinball loss at each quantile. Under the v3 protocol the quantile models are CatBoost; under the equal-treatment protocol all three algorithms receive quantile models [VERIFY].

### 3.7 Evaluation Metrics

The evaluation module computes 13 regression metrics (MAE, RMSE, MedAE, R², Adjusted R², MAPE, MdAPE, sMAPE, RMSLE, P95 absolute error, Within ±15%, Within ±20%, and MBE) and 4 interval metrics (80% coverage, mean range width, pinball loss q10, and pinball loss q90). This report focuses on MAE and RMSE (in USD), R², MdAPE (median absolute percentage error, robust to outliers), and Within ±20% (the share of predictions within 20% of the actual price). MedAE, P95 absolute error, and mean bias are used for secondary comparison. Full tables are in Appendix B.

### 3.8 Prototype Web Application

A Flask web application serves the models. The user enters vehicle specifications and a purchase price; the application returns the three model predictions, a consensus price (the median of the three), a price range, and the estimated profit or loss against the purchase price [CONFIRM]. Engine capacity is mapped to a cylinder count (up to 1,000 cc to 3 cylinders, 1,001 to 2,500 cc to 4, 2,501 to 3,500 cc to 6, above 3,500 cc to 8), drivetrain values are normalized (AWD and 4WD), local and global brand choices are offered, and Rupiah values use a fixed rate of Rp 16,000 per USD. Smoke tests of the health, home, and prediction endpoints returned HTTP 200. These tests check that the service runs, not that its predictions are accurate for Indonesia.

## 4. Results

Every section below states its protocol. Sections 4.1 to 4.3 report the v3 protocol; Sections 4.4 and 4.5 report the equal-treatment protocol; Section 4.6 reports the exploratory Carsome check. Numbers from the two protocols are never placed in the same table.

### 4.1 Craigslist Test Set (v3 Protocol)

Table 4 reports results on the 40,308 test listings of the v3 protocol. All three boosting models are far ahead of the median baseline and of Random Forest. XGBoost has the lowest MAE (USD 2,834.56), the lowest RMSE (USD 4,905.43), the lowest MdAPE (14.59%), and the highest R² (0.8564). CatBoost has the lowest MedAE (USD 1,651.33), the lowest P95 error (USD 9,282.98), and the smallest bias (+USD 35.85).

**Table 4.** Craigslist test results, v3 protocol (40,308 listings)

| Model | MAE (USD) | RMSE (USD) | R² | MdAPE | Within ±20% |
| :---- | ----- | ----- | ----- | ----- | ----- |
| Median baseline | 9,287.39 | 13,460.42 | -0.0813 | 55.25% | 16.16% |
| Random Forest [CONFIRM] | 3,655.54 | 6,524.03 | 0.7460 | 17.38% | 55.51% |
| XGBoost (CUDA) | 2,834.56 | 4,905.43 | 0.8564 | 14.59% | 62.96% |
| CatBoost | 2,841.87 | 4,947.05 | 0.8539 | 14.63% | 62.71% |
| LightGBM | 2,854.46 | 4,936.41 | 0.8546 | 14.74% | 62.51% |

The three boosting models differ by less than 0.3 percentage points of R², and the MAE gap between XGBoost and CatBoost is USD 7.31 (0.26%). The experiments use one split and one random seed, so we did not test whether these small differences are statistically significant and do not rank the three models with confidence. XGBoost cuts the baseline MAE by 69.5%, while Random Forest's MAE (USD 3,655.54) is about 29% above XGBoost's [CONFIRM]. Figure F01 plots actual against predicted prices for XGBoost on both test sets.

### 4.2 Big Data Test Set (v3 Protocol)

Table 5 reports the same v3 protocol on the combined Big Data test set of 211,161 listings. XGBoost's MAE falls from USD 2,834.56 to USD 2,480.62 (-12.5%), R² rises from 0.8564 to 0.9003, MdAPE falls from 14.59% to 10.56%, and Within ±20% rises from 62.96% to 76.42%. CatBoost moves in the same direction (MAE -8.5%, R² 0.8539 to 0.8908) and sits 70.68% below the Big Data median baseline of USD 8,867.39.

**Table 5.** Big Data test results, v3 protocol (211,161 listings)

| Model | MAE (USD) | RMSE (USD) | R² | MdAPE | Within ±20% |
| :---- | ----- | ----- | ----- | ----- | ----- |
| XGBoost (CUDA) | 2,480.62 | 3,806.91 | 0.9003 | 10.56% | 76.42% |
| LightGBM | 2,492.20 | 3,808.88 | 0.9002 | 10.65% | 76.19% |
| CatBoost | 2,600.30 | 3,983.87 | 0.8908 | 11.10% | 74.78% |

This comparison does not isolate data volume. The test sets differ (40,308 versus 211,161 listings), about 81% of the Big Data rows come from the dealer source, the feature sets differ (13 versus 10 columns), the Big Data models use different hyperparameters, and the Big Data price distribution sits at a higher level than the Craigslist one. A controlled experiment that varies only the training size would be needed to attribute the change to volume alone.

### 4.3 Price-Range Estimation (v3 Protocol)

Table 6 shows the CatBoost [q10, q90] ranges under the v3 protocol. Empirical coverage is 77.85% on Craigslist and 79.87% on Big Data, against the 80% target, short by 2.15 and 0.13 percentage points. Mean widths are USD 8,978.73 and USD 8,665.78.

**Table 6.** Quantile range results, v3 protocol (CatBoost, nominal coverage 80%)

| Dataset | Coverage | Mean width (USD) | Pinball q10 | Pinball q90 |
| :---- | ----- | ----- | ----- | ----- |
| Craigslist | 77.85% | 8,978.73 | 638.85 | 816.92 |
| Big Data | 79.87% | 8,665.78 | 560.96 | 685.69 |

Both ranges fall slightly short of the nominal 80%. The ranges are wide, which probably reflects spread in asking prices that the listing attributes do not explain (Figure F06).

### 4.4 Equal-Treatment Re-run

This section reports the equal-treatment protocol only. The numbers differ in population from Section 4.1 because the cleaning rules differ, so the two sections are not compared across tables. All numbers in this section are marked [VERIFY].

On the new Craigslist test set (20,141 listings from 101,215 cleaned rows, upper price cap USD 79,951 at the 99.9th percentile of the fit partition), the three boosters sit close together (Table 7). CatBoost records the lowest test RMSE (USD 3,891.66) and the highest R² (0.7507), XGBoost records the lowest MAE (USD 2,381.82) with R² 0.7496, and LightGBM records R² 0.7470. The RMSE spread between the highest and lowest test RMSE is USD 28.82 [VERIFY] (USD 3,920.48 minus USD 3,891.66). MdAPE lies between 18.85% and 19.41%. Interval [q10, q90] coverage lies between 72.43% and 75.57% against the 80% target.

**Table 7.** Equal-treatment test results (20,141 listings)

| Model | MAE (USD) | RMSE (USD) | R² | MdAPE | q10-q90 coverage |
| :---- | ----- | ----- | ----- | ----- | ----- |
| CatBoost | 2,384.06 | 3,891.66 | 0.7507 | 19.09% | 75.44% |
| XGBoost (CPU) | 2,381.82 | 3,900.10 | 0.7496 | 18.85% | 72.43% |
| LightGBM | 2,415.95 | 3,920.48 | 0.7470 | 19.41% | 75.57% |

Under identical features and an identical tuning budget the three algorithms are comparable, and the ordering shifts with the metric: CatBoost leads on RMSE and R², XGBoost on MAE. The tight ordering in Section 4.1 therefore does not read as a stable ranking of the algorithms, because it was produced under per-model feature treatment as well as under the algorithms themselves. Figure F05 compares the three models under this protocol, and Figure A01 shows the validation RMSE of the eight tuning trials per model.

### 4.5 External Evaluation on CIS Dealer Listings

The equal-treatment models were then evaluated on 831,912 CIS dealer listings that were never used for training or tuning [VERIFY]. R² is negative for all three models, between -0.5373 and -0.5697. RMSE lies between USD 14,063.09 and USD 14,210.31. [q10, q90] coverage falls between 13.64% and 15.86% against the 80% nominal target. Mean bias error ranges from -USD 10,840.80 to -USD 10,982.02, that is, about -USD 10,800 [VERIFY].

The negative R² and the negative bias indicate systematic under-prediction on dealer inventory whose price level sits above the Craigslist listings the models were trained on. Models trained on individual Craigslist listings therefore do not apply to this source without retraining. Figure F07 plots predicted against actual prices on this set.

### 4.6 Exploratory Test on Indonesian Listings

An exploratory check used 609 Carsome listings from about 2023, of which 68 (11.17%) have a model present in the United States training data [VERIFY]. On those 68 listings, XGBoost tends to predict above the listed price, with a median predicted-to-listed ratio between 1.22 and 1.31 [VERIFY]. Price levels, taxes, import duties, and tastes differ between the two markets, and the local data lack cylinders, drive, and fuel, which were filled as missing. The test is small and was not used for tuning. The models therefore need retraining on Indonesian listings before use in Indonesia (Figure F08).

## 5. Discussion

### 5.1 Interpretation

Under the v3 protocol the three boosting models are practically tied: R² ranges from 0.8539 to 0.8564, and the MAE gap between XGBoost and CatBoost is USD 7.31 (0.26%). XGBoost leads on MAE, RMSE, and MdAPE, CatBoost on MedAE, P95 error, and bias, so the choice among the three matters little for accuracy on this data. The equal-treatment re-run sharpens that reading: when every model receives the same 73-column matrix and the same 8-trial budget, the test RMSE spread shrinks to USD 28.82 [VERIFY], which suggests the tight v3 ordering was shaped by per-model feature treatment as much as by the algorithms. Our R² of 0.856 to 0.900 is lower than values reported in some earlier studies (for example, 0.973 in Yilmaz & Selvi, 2023), but those studies use different data and metrics. Our test partitions never share a VIN group with training data, which avoids the duplicate-listing leakage that can inflate scores; we have not measured how much the score would change without this protection. Figure F02 ranks features by share of total gain: year, the brand-model target encoding, and odometer carry the largest shares on Craigslist, while the brand-model encoding and year dominate on Big Data. Year, vehicle age, and odometer are correlated, so their shares overlap. Figure F03 shows that relative error concentrates in the lowest price band and absolute error rises with model-year recency, which is expected because a fixed dollar error is a larger share of a low price and newer cars cost more.

### 5.2 Generalization

The external CIS result (Section 4.5) is the central transfer finding, and several mechanisms could explain it. These are candidate explanations, not tested conclusions:

- **Distribution shift.** The dealer source carries a higher price level than the Craigslist listings, so models fit on the lower-priced population under-predict systematically.
- **Missing features.** Condition, title status, and size are absent from the dealer data and enter the matrix as `missing` or `unknown`, which removes signal that the Craigslist models rely on.
- **Different listing sources.** Individual sellers and dealer inventory differ in pricing behavior, so the mapping from attributes to asking price may differ between the two sources.

A controlled study would be needed to separate these candidates.

### 5.3 Business Use

The results support using the models as a price reference for the markets they were trained on. Under the v3 Big Data protocol about 76% of predictions fall within 20% of the asking price, so roughly one listing in four is more than 20% off; for the Craigslist protocol the corresponding share is 62.96%, so about 37% of listings fall outside the band. The mean range width between USD 8,665.78 and USD 8,978.73 makes clear that a point estimate is only a guide. The consensus output of the web application (the median of the three predictions) and its profit-or-loss figure should therefore be read together with the price range, not on its own. The Rupiah figures remain a fixed-rate demonstration (Rp 16,000 per USD) and are not a domestic price reference.

### 5.4 Limitations

1. The target is the asking price of United States listings, not the transaction price, and Rupiah values are a fixed-rate conversion.
2. The dealer source's geographic coverage and collection period are not fully verified [CONFIRM].
3. The dealer data lack condition, title status, and size, which are entered as `missing` or `unknown`; about half of the dealer rows carry no genuine odometer reading and are handled by the `odometer_missing` indicator with fit-partition median imputation.
4. Results come from one split and one random seed, without significance tests.
5. The equal-treatment run uses 8 tuning trials per model, and the same validation partition serves both early stopping and model selection.
6. The v3 Craigslist and Big Data comparisons differ in features, hyperparameters, test sets, and price distribution, so the change is not attributable to data volume alone.
7. The raw Craigslist snapshot differs between documents: 426,880 rows in the first-stage record and 295,451 rows in the local copy used for the equal-treatment run [CONFIRM].
8. The Carsome check covers 68 listings and is exploratory [VERIFY].
9. The equal-treatment and CIS numbers in Sections 4.4 and 4.5 are pending verification [VERIFY].
10. The web application has been smoke-tested for service health only; its predictions are not validated for Indonesian price levels.

### 5.5 Future Work

The most valuable next step is collecting Indonesian listings and retraining, followed by repeated seeds and repeated splits, a larger tuning budget than 8 trials, and calibration of the interval, for example with conformal prediction (Romano et al., 2019; De Besi, 2023). A controlled test of training size would clarify how much of the Big Data change comes from volume.

## 6. Conclusion

Under the v3 protocol with VIN-grouped splits, XGBoost, CatBoost, and LightGBM reached R² between 0.8539 and 0.8564 on 40,308 Craigslist test listings (MdAPE 14.59% to 14.74%) and up to R² 0.9003 on 211,161 combined test listings (MdAPE 10.56%), well ahead of Random Forest and the median baseline. The differences among the three boosting models are small and were not tested for significance, and the comparison across datasets also changed features, hyperparameters, and test data, so the gain is not attributable to volume alone. Under the equal-treatment protocol the same three algorithms produced test RMSE values within USD 28.82 of each other [VERIFY], which suggests their v3 ordering depends on per-model feature treatment as much as on the algorithms themselves. The external evaluation on 831,912 CIS dealer listings returned negative R² for all three models [VERIFY], so the practical next step is retraining on local data rather than deploying the current models in Indonesia.

## References

**Anggara, J., Ramadhan, F. R., Syofian, A. F., Panjaitan, A. A., & Fithra, R. F. (2025).** Pengembangan sistem prediksi harga dan rekomendasi mobil bekas berbasis machine learning. Journal of Technology and Informatics (JoTI), 7(1), 11-23. https://doi.org/10.37802/joti.v7i1.987

**Aulady, M. A., Hudawi AS, A., & Arifin, Z. (2024).** Improve metode LightGBM untuk prediksi harga mobil bekas menggunakan hyper-parameter tuning. TRILOGI: Jurnal Ilmu Teknologi, Kesehatan, dan Humaniora, 5(3), 456-467. https://doi.org/10.33650/trilogi.v5i3.9000

**Badan Pusat Statistik. (2025).** Number of motor vehicle by type (unit), 2021-2024 [Statistical table]. Source: Indonesian National Police. https://www.bps.go.id/en/statistics-table/2/NTcjMg==/perkembangan-jumlah-kendaraan-bermotor-menurut-jenis--unit-.html

**Breiman, L. (2001).** Random forests. Machine Learning, 45(1), 5-32. https://doi.org/10.1023/A:1010933404324

**Bukvic, L., Pasagic Skrinjar, J., Fratrovic, T., & Abramovic, B. (2022).** Price prediction and classification of used-vehicles using supervised machine learning. Sustainability, 14(24), 17034. https://doi.org/10.3390/su142417034

**Chen, T., & Guestrin, C. (2016).** XGBoost: A scalable tree boosting system. In Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining (pp. 785-794). ACM. https://doi.org/10.1145/2939672.2939785

**De Besi, E. (2023).** Conformal prediction of used car prices [Master's thesis]. Universidade de Lisboa. https://repositorio.ulisboa.pt/jspui/handle/10400.5/31162

**Di Berardino, D., & Vona, S. (2023).** Discovering the relationship between big data, big data analytics, and decision making: A structured literature review. European Scientific Journal, 19(19), 1. https://doi.org/10.19044/esj.2023.v19n19p1

**Didas, M., Chali, F., & Elisa, N. (2024).** The nexus of big data and big data analytics for managerial business-driven decision-making: A systematic review analysis. Journal of ICT Systems, 2(1), 36-58. https://doi.org/10.56279/jicts.v2i1.49

**Géron, A. (2022).** Hands-on machine learning with Scikit-Learn, Keras, and TensorFlow (3rd ed.). O'Reilly Media. https://www.oreilly.com/library/view/hands-on-machine-learning-with-scikit-learn-keras-and-tensorflow/9781098125967/

**Hastie, T., Tibshirani, R., & Friedman, J. (2009).** The elements of statistical learning: Data mining, inference, and prediction (2nd ed.). Springer. [CONFIRM]

**Herlangga, Pangestika, M. W., & Alkadri, S. P. A. (2025).** Prediksi harga mobil bekas menggunakan algoritma Support Vector Regression. CoSciTech, 6(3), 399-404. https://doi.org/10.37859/coscitech.v6i3.10545

**Huang, J., Yu, Z., Ning, Z., & Hu, D. (2023).** Used car price prediction analysis based on machine learning. In N. Radojevic et al. (Eds.), ICAID 2022 (AHIS, Vol. 7, pp. 356-364). Atlantis Press. https://doi.org/10.2991/978-94-6463-010-7_37

**Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017).** LightGBM: A highly efficient gradient boosting decision tree. Advances in Neural Information Processing Systems, 30. [CONFIRM]

**Khotimah, E. K., Swasono, D. I., & Fajarianto, G. W. (2025).** Forecasting used car prices using machine learning. IT Journal Research and Development, 9(2), 123-139. https://doi.org/10.25299/itjrd.2025.18031

**Koenker, R., & Bassett, G. (1978).** Regression quantiles. Econometrica, 46(1), 33-50. https://doi.org/10.2307/1913643

**Kumar, S., & Sinha, A. (2024).** Predicting used car prices with regression techniques. International Journal of Computer Trends and Technology, 72(6), 132-141. https://doi.org/10.14445/22312803/IJCTT-V72I6P118

**Ozay, D., Jahanbakht, M., & Wang, S. (2026).** AI-based dynamic pricing: A cross industry bibliometric review of trends, challenges, and future directions. Journal of Theoretical and Applied Electronic Commerce Research, 21(8), 280. https://doi.org/10.3390/jtaer21080280

**Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018).** CatBoost: Unbiased boosting with categorical features. Advances in Neural Information Processing Systems, 31, 6638-6648. https://arxiv.org/abs/1706.09516

**Romano, Y., Patterson, E., & Candès, E. (2019).** Conformalized quantile regression. Advances in Neural Information Processing Systems, 32. [CONFIRM]

**Valarmathi, B., Srinivasa Gupta, N., Santhi, K., Chellatamilan, T., Kavitha, A., Raahil, A., & Padmavathy, N. (2023).** Price estimation of used cars using machine learning algorithms. In Cognitive Computing and Cyber Physical Systems: IC4S 2022. Springer. https://doi.org/10.1007/978-3-031-28975-0_3

**Yilmaz, S., & Selvi, I. H. (2023).** Price prediction using web scraping and machine learning algorithms in the used car market. Sakarya University Journal of Computer and Information Sciences, 6(2), 140-148. https://doaj.org/article/90aad749a0ec4259ad9d8efafd554619

**Zheng, Y. (2025).** Machine learning optimization and challenges in used car price prediction. ITM Web of Conferences, 70, 04032. https://doi.org/10.1051/itmconf/20257004032

## Appendix A: Hyperparameter Search Spaces (Equal-Treatment Protocol)

Shared settings for every algorithm: 8 trials, `random_state=42`, early stopping 50 rounds, maximum 1,500 trees, selection by lowest validation RMSE, XGBoost on CPU, and one shared 73-column feature matrix. Quantile variants use the same spaces with quantile loss at alpha 0.10 and 0.90.

| Algorithm | Parameter | Type | Min | Max |
| :---- | :---- | :---- | ----- | ----- |
| CatBoost | depth | int | 4 | 10 |
| CatBoost | learning_rate | log | 0.05 | 0.3 |
| CatBoost | l2_leaf_reg | log | 1.0 | 10.0 |
| CatBoost | random_strength | uniform | 0.0 | 10.0 |
| XGBoost | max_depth | int | 4 | 10 |
| XGBoost | learning_rate | log | 0.05 | 0.3 |
| XGBoost | min_child_weight | log | 1.0 | 10.0 |
| XGBoost | reg_lambda | log | 0.1 | 10.0 |
| XGBoost | subsample | uniform | 0.6 | 1.0 |
| XGBoost | colsample_bytree | uniform | 0.6 | 1.0 |
| LightGBM | max_depth | int | 3 | 12 |
| LightGBM | num_leaves | log-int | 15 | 127 |
| LightGBM | learning_rate | log | 0.05 | 0.3 |
| LightGBM | min_child_samples | int | 5 | 100 |
| LightGBM | reg_lambda | log | 0.1 | 10.0 |
| LightGBM | subsample | uniform | 0.6 | 1.0 |
| LightGBM | colsample_bytree | uniform | 0.6 | 1.0 |

## Appendix B: Full Metric Tables (v3 Protocol)

**Table B1.** Full metric table, Craigslist test set, v3 protocol (40,308 listings)

| Model | MAE | RMSE | MedAE | R² | Adj. R² | MAPE | MdAPE | sMAPE | RMSLE | Within ±20% | P95 Error | MBE |
| :---- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| Median baseline | 9,287.39 | 13,460.42 | 6,600.00 | -0.0813 | -0.0813 | 96.91% | 55.25% | 63.23% | 0.8513 | 16.16% | 28,600.00 | -3,690.62 |
| Random Forest [CONFIRM] | 3,655.54 | 6,524.03 | 1,986.00 | 0.7460 | 0.7455 | 41.37% | 17.38% | 26.95% | 0.4508 | 55.51% | 12,221.23 | -107.28 |
| XGBoost (CUDA) | 2,834.56 | 4,905.43 | 1,657.08 | 0.8564 | 0.8561 | 31.02% | 14.59% | 21.67% | 0.3774 | 62.96% | 9,364.61 | +164.33 |
| CatBoost | 2,841.87 | 4,947.05 | 1,651.33 | 0.8539 | 0.8539 | 31.05% | 14.63% | 21.68% | 0.3805 | 62.71% | 9,282.98 | +35.85 |
| LightGBM | 2,854.46 | 4,936.41 | 1,672.58 | 0.8546 | 0.8543 | 31.12% | 14.74% | 21.75% | 0.3803 | 62.51% | 9,420.62 | +190.34 |

CatBoost interval metrics: coverage 77.85%, mean width 8,978.73 USD, pinball q10 638.85 USD, pinball q90 816.92 USD. Within ±15% belongs to the 13-metric module (Section 3.7) but is not reported for this test set in the source document; it is pending confirmation [CONFIRM].

**Table B2.** Full metric table, Big Data test set, v3 protocol (211,161 listings)

| Model | MAE | RMSE | MedAE | R² | Adj. R² | MAPE | MdAPE | sMAPE | RMSLE | Within ±15% | Within ±20% | P95 Error | MBE |
| :---- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- | ----- |
| XGBoost (CUDA) | 2,480.62 | 3,806.91 | 1,664.62 | 0.9003 | 0.9002 | 17.49% | 10.56% | 14.86% | 0.2373 | 64.74% | 76.42% | 7,426.58 | +16.36 |
| LightGBM | 2,492.20 | 3,808.88 | 1,681.38 | 0.9002 | 0.9001 | 17.60% | 10.65% | 14.97% | 0.2419 | 64.41% | 76.19% | 7,450.15 | +16.19 |
| CatBoost | 2,600.30 | 3,983.87 | 1,748.19 | 0.8908 | 0.8908 | 18.26% | 11.10% | 15.50% | 0.2471 | 62.77% | 74.78% | 7,769.84 | -27.69 |

The Big Data median baseline is reported in the source only as MAE (8,867.39 USD); its remaining metrics are not part of this report. CatBoost interval metrics: coverage 79.87%, mean width 8,665.78 USD, pinball q10 560.96 USD, pinball q90 685.69 USD. Full equal-treatment metrics (13 regression and 4 interval metrics per model) are stored in `hasil/hasil_setara.json` and are pending verification [VERIFY].

## Appendix C: Figure List

Figures are referenced by ID in the text and are not embedded in this draft.

| ID | Caption |
| :---- | :---- |
| F01 | Actual versus predicted price (USD) for XGBoost on the Craigslist (left) and Big Data (right) test sets; the dashed line marks perfect prediction. |
| F02 | Eight largest XGBoost features by share of total gain for the Craigslist (left) and Big Data (right) models; TE = target encoding. |
| F03 | MdAPE by price segment (left) and MAE by model-year group (right) for XGBoost on the Big Data test set. |
| F04 | [Figure F04: caption] |
| F05 | Test-set RMSE and R² of the three boosters under the equal-treatment protocol (20,141 listings). |
| F06 | Empirical coverage of the [q10, q90] ranges against the 80% nominal target, by dataset and protocol. |
| F07 | Predicted versus actual price on 831,912 CIS dealer listings for the equal-treatment models, showing systematic under-prediction. |
| F08 | Median predicted-to-listed price ratio on the 68 usable Carsome listings. |
| A01 | Validation RMSE across the eight tuning trials for each booster under the equal-treatment protocol. |
| A02 | Residual distribution of the equal-treatment models on the test partition. |
| A03 | Price distributions of the Craigslist source before and after the v3 and equal-treatment price rules. |
