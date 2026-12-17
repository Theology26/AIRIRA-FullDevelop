#!/usr/bin/env python
# coding: utf-8

# # Fair Comparison: CatBoost vs XGBoost vs LightGBM (+ Random Forest comparison model)
# 
# Trains the algorithms under one identical protocol: a single shared feature
# matrix, the same tuning budget (8 randomized trials, seed 42), the same
# early-stopping patience, quantile models (q10 and q90) for the three gradient
# boosting algorithms, a Random Forest comparison model with its own parameter
# space, a held-out calibration set for the interval decision (Bab 3 step 5),
# one locked external validation on the CIS dataset, and the Carsome
# cross-market probe.
# 
# FEATURE_SET picks the column set: `full` (protocol default, 77 columns) or
# `shared` (10 raw columns present in both Craigslist and CIS; a post-hoc
# ablation). Every run also merges its post-hoc CIS diagnostics into
# `hasil/diagnostik_cis.json`.
# 
# All paths and protocol constants come from `config.py`. Every number in the
# final table is produced by the code below.

# In[1]:


import platform
import sys

import numpy as np
import pandas as pd
import catboost
import duckdb
import lightgbm
import sklearn
import xgboost

print(f"Python      : {sys.version.split()[0]} ({platform.platform()})")
print(f"numpy       : {np.__version__}")
print(f"pandas      : {pd.__version__}")
print(f"scikit-learn: {sklearn.__version__}")
print(f"catboost    : {catboost.__version__}")
print(f"xgboost     : {xgboost.__version__}")
print(f"lightgbm    : {lightgbm.__version__}")
print(f"duckdb      : {duckdb.__version__}")


# ## 1. Setup
# 
# Purpose: load the single configuration file, fix every random seed, and import
# the metric formulas that the rest of the notebook reuses.

# In[2]:


import json
import re
import time
from datetime import datetime

import lightgbm as lgb
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

import config as cfg

SEED = cfg.RANDOM_STATE
np.random.seed(SEED)

TAHUN_REFERENSI = 2026.0
t_mulai = time.time()

# FITUR_BERSAMA = 10 kolom mentah yang benar-benar ada di Craigslist dan CIS.
# Mode `shared` menyaring daftar config di bawah; mode `full` memakai config apa adanya.
FITUR_BERSAMA = [
    "year",
    "odometer",
    "manufacturer",
    "model",
    "transmission",
    "fuel",
    "type",
    "cylinders",
    "drive",
    "paint_color",
]
_argumen = [a for a in sys.argv[1:] if not a.startswith("-")]
FEATURE_SET = _argumen[0] if _argumen else "full"
if FEATURE_SET not in ("full", "shared"):
    raise SystemExit(f"FEATURE_SET {FEATURE_SET!r} tidak dikenal; pilih 'full' atau 'shared'")

if FEATURE_SET == "shared":
    FITUR_NUMERIK_MODE = [k for k in cfg.FITUR_NUMERIK if k in FITUR_BERSAMA]
    FITUR_KATEGORI_LOW_MODE = [k for k in cfg.FITUR_KATEGORI_LOW if k in FITUR_BERSAMA]
    FITUR_KATEGORI_HIGH_MODE = [k for k in cfg.FITUR_KATEGORI_HIGH if k in FITUR_BERSAMA]
else:
    FITUR_NUMERIK_MODE = list(cfg.FITUR_NUMERIK)
    FITUR_KATEGORI_LOW_MODE = list(cfg.FITUR_KATEGORI_LOW)
    FITUR_KATEGORI_HIGH_MODE = list(cfg.FITUR_KATEGORI_HIGH)
FITUR_MODE = FITUR_NUMERIK_MODE + FITUR_KATEGORI_LOW_MODE + FITUR_KATEGORI_HIGH_MODE
if FEATURE_SET == "shared":
    assert set(FITUR_MODE) == set(FITUR_BERSAMA), (
        f"daftar shared ({FITUR_MODE}) tidak cocok dengan FITUR_BERSAMA"
    )

print(
    f"Protokol: N_ITER={cfg.N_ITER} | seed={SEED} | early stopping={cfg.EARLY_STOPPING_ROUNDS} "
    f"| maks pohon={cfg.N_ESTIMATORS_MAX} | harga >= ${cfg.HARGA_MIN:.0f} | p{cfg.HARGA_PERSENTIL}"
    f" | feature_set={FEATURE_SET}"
)


# ## 2. Load data
# 
# Purpose: read only the 15 Craigslist columns the protocol needs, so the
# snapshot stays cheap to load. The Bab 3 snapshot (426,880 rows) lives in
# `dataset/vehicles2.csv`; `dataset/vehicles.csv` is a different 295,451-row
# snapshot and is intentionally left unused.

# In[3]:


t0 = time.time()
df_mentah = pd.read_csv(cfg.DATA_CRAIGSLIST, usecols=cfg.KOL_CRAIGSLIST, low_memory=False)
print(f"{cfg.DATA_CRAIGSLIST.name}: {len(df_mentah):,} baris ({time.time() - t0:.1f} detik)")
df_mentah.head(3)


# ## 3. Clean (Bab 3 protocol)
# 
# Purpose: the fixed Bab 3 chain in order: (1) drop `new`/`salvage` condition
# and map empty condition to `unknown`, (2) drop prices below $100, (3) drop
# prices above the 99.9th percentile of the post-condition data (Bab 3
# reference: $119,991.11), (4) the two-branch dedup (VIN rows by
# VIN+price+odometer, non-VIN rows by manufacturer+model+year+odometer+price).
# No year or odometer row filters. The step counts are returned so gate G1 can
# be checked against the Bab 3 targets.

# In[4]:


def bersihkan_craigslist(data):
    d = data.copy()
    d["price"] = pd.to_numeric(d["price"], errors="coerce")
    d["year"] = pd.to_numeric(d["year"], errors="coerce")
    d["odometer"] = pd.to_numeric(d["odometer"], errors="coerce")

    kondisi = d["condition"].astype("string").str.strip().str.lower().fillna("")
    d = d[~kondisi.isin(["new", "salvage"])].copy()
    d["condition"] = kondisi.loc[d.index].replace("", "unknown")
    n_kondisi = len(d)

    p999_atas = float(np.percentile(d["price"].dropna(), cfg.HARGA_PERSENTIL))

    d = d[d["price"] >= cfg.HARGA_MIN]
    n_lantai = len(d)

    d = d[d["price"] <= p999_atas]
    n_p999 = len(d)

    vin = d["VIN"].astype("string").str.strip()
    kosong = vin.isna() | (vin == "")
    baris_vin = d[~kosong].drop_duplicates(subset=["VIN", "price", "odometer"])
    baris_tanpa = d[kosong].drop_duplicates(
        subset=["manufacturer", "model", "year", "odometer", "price"]
    )
    langkah = {
        "craigslist_mentah": int(len(data)),
        "pasca_kondisi": int(n_kondisi),
        "pasca_lantai_100": int(n_lantai),
        "pasca_p999_atas": int(n_p999),
        "pasca_dedup": int(len(baris_vin) + len(baris_tanpa)),
    }
    return pd.concat([baris_vin, baris_tanpa]), langkah, p999_atas


df, langkah_bersih, p999_pasca_kondisi = bersihkan_craigslist(df_mentah)
print(
    f"rantai pembersihan: mentah {langkah_bersih['craigslist_mentah']:,} -> "
    f"kondisi {langkah_bersih['pasca_kondisi']:,} -> "
    f"lantai $100 {langkah_bersih['pasca_lantai_100']:,} -> "
    f"p{cfg.HARGA_PERSENTIL:g} ${p999_pasca_kondisi:,.2f} {langkah_bersih['pasca_p999_atas']:,} -> "
    f"dedup {langkah_bersih['pasca_dedup']:,}"
)
print(df["condition"].value_counts().head(8).to_string())


# ## 4. Split, validation carve, calibration carve, and price cap
# 
# Purpose: the Bab 3 partitioning. A 5-fold group split by VIN keeps every
# group in exactly one fold; fold `cfg.UJI_FOLD` (3) is the locked test
# partition and the other four folds form the train side (this exact fold
# reproduces the Bab 3 counts 178,273 / 44,565 / 222,838; a seeded 80/20
# group shuffle does not). Validation is 10% of the train side (seed 42), the
# calibration set is 20% of the fit partition (seed 42, Bab 3 step 5), and the
# upper price cap is the 99.9th percentile of the train side (Bab 3 reference:
# $95,000), applied to fit, validation, and test. Group-leakage assertions run
# for every pair of partitions.

# In[5]:


def buat_grup_vin(data):
    vin = data["VIN"].fillna("").astype(str).str.strip().str.lower()
    kosong = vin.isin(["", "nan", "none", "unknown"])
    tahun = pd.to_numeric(data["year"], errors="coerce").fillna(2012).astype(int).astype(str)
    fallback = (
        data["manufacturer"].fillna("unknown").astype(str).str.strip().str.lower()
        + "_"
        + data["model"].fillna("unknown").astype(str).str.strip().str.lower()
        + "_"
        + tahun
    )
    return vin.where(~kosong, fallback).to_numpy()


grup = buat_grup_vin(df)
gkf = GroupKFold(n_splits=5)
seluruh_fold = list(gkf.split(df, groups=grup))
dev_idx, test_idx = seluruh_fold[cfg.UJI_FOLD]
gss_val = GroupShuffleSplit(n_splits=1, test_size=cfg.VAL_SIZE, random_state=SEED)
fit_sub, val_sub = next(gss_val.split(df.iloc[dev_idx], groups=grup[dev_idx]))
fit_idx, val_idx = dev_idx[fit_sub], dev_idx[val_sub]

for a, b, nama in [(fit_idx, val_idx, "fit-val"), (fit_idx, test_idx, "fit-test"), (val_idx, test_idx, "val-test")]:
    irisan = len(set(grup[a]) & set(grup[b]))
    assert irisan == 0, f"Kebocoran grup {nama}: {irisan}"

batas_atas = float(np.percentile(df.iloc[dev_idx]["price"], cfg.HARGA_PERSENTIL))
df_fit = df.iloc[fit_idx]
df_val = df.iloc[val_idx]
df_test = df.iloc[test_idx]
n_sebelum = (len(df_fit), len(df_val), len(df_test))
df_fit = df_fit[df_fit["price"] <= batas_atas]
df_val = df_val[df_val["price"] <= batas_atas]
df_test = df_test[df_test["price"] <= batas_atas]
n_latih_setelah_kap = len(df_fit) + len(df_val)

grup_fit = buat_grup_vin(df_fit)
gss_kal = GroupShuffleSplit(n_splits=1, test_size=cfg.KALIBRASI_RATIO, random_state=SEED)
sub_model, sub_kal = next(gss_kal.split(df_fit, groups=grup_fit))
df_kalibrasi = df_fit.iloc[sub_kal]
df_fit = df_fit.iloc[sub_model]
grup_fit = buat_grup_vin(df_fit)

grup_kal = buat_grup_vin(df_kalibrasi)
for a, b, nama in [
    (grup_kal, grup[val_idx], "kal-val"),
    (grup_kal, grup[test_idx], "kal-test"),
]:
    irisan = len(set(a) & set(b))
    assert irisan == 0, f"Kebocoran grup {nama}: {irisan}"

print(f"fold uji: {cfg.UJI_FOLD} dari 5 fold GroupKFold (grup = VIN/fallback merek-model-tahun)")
print(f"batas atas p{cfg.HARGA_PERSENTIL} (dari latih): ${batas_atas:,.2f}")
print(
    f"latih {n_latih_setelah_kap:,} = fit {len(df_fit) + len(df_kalibrasi):,} "
    f"(model {len(df_fit):,} + kalibrasi {len(df_kalibrasi):,}) + val {len(df_val):,} | test {len(df_test):,}"
)
print(
    f"sebelum kap: fit {n_sebelum[0]:,} | val {n_sebelum[1]:,} | test {n_sebelum[2]:,} | "
    f"total {sum(n_sebelum):,}"
)


# ## 5. Features: one shared matrix for every model
# 
# Purpose: fit-only median imputation, 5-fold group out-of-fold smoothed target
# encoding (smooth=20), frequency encoding, and one-hot vocabulary, exactly the
# leakage-safe recipe of `tahap2_fitur.py`. CatBoost receives this same numeric
# matrix instead of raw categoricals, which is the main fix versus the old
# pipeline.

# In[6]:


def normalisasi_teks(nilai):
    if pd.isna(nilai) or nilai is None:
        return "missing"
    s = str(nilai).strip().lower()
    return s if s and s not in {"nan", "none", "unknown"} else "missing"


def hitung_median_fit(data_fit, kolom):
    medians = {}
    for col in kolom:
        seri = pd.to_numeric(data_fit[col], errors="coerce")
        val = float(seri.median())
        medians[col] = val if not np.isnan(val) else 0.0
    return medians


def susun_fitur(data, median_train):
    d = data.copy()
    for kol in FITUR_KATEGORI_LOW_MODE + FITUR_KATEGORI_HIGH_MODE:
        if kol not in d.columns:
            d[kol] = "missing"
        else:
            d[kol] = d[kol].apply(normalisasi_teks).astype(object)
    if "condition" in FITUR_MODE:
        d["condition"] = d["condition"].replace({"missing": "unknown"})
    for kol in FITUR_NUMERIK_MODE:
        if kol not in d.columns:
            d[kol] = float(median_train.get(kol, 0.0))
        else:
            d[kol] = (
                pd.to_numeric(d[kol], errors="coerce")
                .fillna(float(median_train.get(kol, 0.0)))
                .astype(float)
            )
    return d[FITUR_MODE]


def tambah_fitur_turunan(X):
    d = X.copy()
    year = pd.to_numeric(d["year"], errors="coerce").astype(float)
    odo = pd.to_numeric(d["odometer"], errors="coerce").astype(float)
    umur = np.maximum(0.0, TAHUN_REFERENSI - year)
    d["vehicle_age"] = umur
    d["log_odometer"] = np.log1p(np.maximum(0.0, odo))
    d["miles_per_year"] = odo / np.maximum(umur, 1.0)
    d["brand_model"] = (
        d["manufacturer"].astype(str) + "_" + d["model"].astype(str)
    ).astype(object)
    return d


def fit_preprocessor(X_fit, y_fit, grup_data, smooth=20.0, n_splits=5):
    X_eng = tambah_fitur_turunan(X_fit)
    y_arr = np.asarray(y_fit, dtype=np.float64)
    global_mean = float(np.mean(y_arr))
    n_rows = len(X_eng)

    num_cols = ["year", "odometer", "vehicle_age", "log_odometer", "miles_per_year"]
    te_cols = ["manufacturer", "model", "brand_model"]

    blocks = [X_eng[num_cols].to_numpy(dtype=np.float32)]
    feature_names = list(num_cols)

    gkf = GroupKFold(n_splits=n_splits)
    te_maps, freq_maps = {}, {}

    for col in te_cols:
        vals = X_eng[col].astype(str).to_numpy()
        oof_te = np.empty(n_rows, dtype=np.float64)
        for tr_i, va_i in gkf.split(vals, y_arr, groups=grup_data):
            stats = (
                pd.DataFrame({"k": vals[tr_i], "y": y_arr[tr_i]})
                .groupby("k")["y"]
                .agg(["mean", "count"])
            )
            mp = (stats["mean"] * stats["count"] + global_mean * smooth) / (stats["count"] + smooth)
            oof_te[va_i] = pd.Series(vals[va_i]).map(mp).fillna(global_mean).to_numpy()

        stats_full = pd.DataFrame({"k": vals, "y": y_arr}).groupby("k")["y"].agg(["mean", "count"])
        mp_full = (stats_full["mean"] * stats_full["count"] + global_mean * smooth) / (
            stats_full["count"] + smooth
        )
        freq_full = stats_full["count"] / float(n_rows)

        te_maps[col] = {str(k): float(v) for k, v in mp_full.items()}
        freq_maps[col] = {str(k): float(v) for k, v in freq_full.items()}
        tr_freq = pd.Series(vals).map(freq_maps[col]).fillna(0.0).to_numpy()

        blocks.append(oof_te.reshape(-1, 1).astype(np.float32))
        blocks.append(tr_freq.reshape(-1, 1).astype(np.float32))
        feature_names.extend([f"{col}_te", f"{col}_freq"])

    ohe_vocab = {}
    for col in FITUR_KATEGORI_LOW_MODE:
        cats = sorted(X_eng[col].astype(str).unique().tolist())
        ohe_vocab[col] = cats
        seri = X_eng[col].astype(str)
        for cat in cats:
            blocks.append((seri == cat).to_numpy(dtype=np.float32).reshape(-1, 1))
            feature_names.append(f"{col}__{cat}")

    artifacts = {
        "global_mean": global_mean,
        "numeric_cols": num_cols,
        "te_cols": te_cols,
        "te_maps": te_maps,
        "freq_maps": freq_maps,
        "low_card_cols": list(FITUR_KATEGORI_LOW_MODE),
        "ohe_vocab": ohe_vocab,
        "feature_names": feature_names,
    }
    return np.hstack(blocks), artifacts


def transform_preprocessor(X, artifacts):
    X_eng = tambah_fitur_turunan(X)
    blocks = [X_eng[artifacts["numeric_cols"]].to_numpy(dtype=np.float32)]
    global_mean = float(artifacts["global_mean"])

    for col in artifacts["te_cols"]:
        seri = X_eng[col].astype(str)
        te_arr = seri.map(artifacts["te_maps"][col]).fillna(global_mean).to_numpy(dtype=np.float32)
        freq_arr = seri.map(artifacts["freq_maps"][col]).fillna(0.0).to_numpy(dtype=np.float32)
        blocks.append(te_arr.reshape(-1, 1))
        blocks.append(freq_arr.reshape(-1, 1))

    for col in artifacts["low_card_cols"]:
        seri = X_eng[col].astype(str)
        for cat in artifacts["ohe_vocab"][col]:
            blocks.append((seri == cat).to_numpy(dtype=np.float32).reshape(-1, 1))

    return np.hstack(blocks)


medians = hitung_median_fit(df_fit, cfg.FITUR_NUMERIK)
X_fit_df = susun_fitur(df_fit, medians)
X_val_df = susun_fitur(df_val, medians)
X_test_df = susun_fitur(df_test, medians)
X_kal_df = susun_fitur(df_kalibrasi, medians)

y_fit = df_fit["price"].to_numpy(dtype=float)
y_val = df_val["price"].to_numpy(dtype=float)
y_test = df_test["price"].to_numpy(dtype=float)
y_kal = df_kalibrasi["price"].to_numpy(dtype=float)

X_fit, artifacts = fit_preprocessor(X_fit_df, y_fit, grup_fit)
X_val = transform_preprocessor(X_val_df, artifacts)
X_test = transform_preprocessor(X_test_df, artifacts)
X_kal = transform_preprocessor(X_kal_df, artifacts)

print(f"fit {X_fit.shape} | kalibrasi {X_kal.shape} | val {X_val.shape} | test {X_test.shape}")
print(f"fitur: {len(artifacts['feature_names'])} kolom (identik untuk semua model)")

if FEATURE_SET == "shared":
    for nama_fitur in artifacts["feature_names"]:
        assert not nama_fitur.startswith(("condition", "title_status", "size")), (
            f"mode shared tidak boleh memuat fitur {nama_fitur}"
        )
    for kolom_tanpa_padanan in ("condition", "title_status", "size"):
        assert kolom_tanpa_padanan not in X_fit_df.columns, (
            f"kolom {kolom_tanpa_padanan} bocor di matriks shared"
        )
    assert X_fit.shape[1] < 77, "matriks shared harus lebih sempit dari 77 kolom protokol"
else:
    assert X_fit.shape[1] == 77, f"mode full berubah: {X_fit.shape[1]} kolom != 77 kanonik"


# ## 6. Tuning: 8 randomized trials per algorithm
# 
# Purpose: equal budget for all four algorithms. One seeded RandomState (42)
# per model draws 8 configurations from the documented spaces below, every
# trial trains on the fit partition with validation RMSE as the selection
# criterion (the gradient boosting models use the same early-stopping
# patience; Random Forest trains all trees). No hand-written hyperparameters.

# In[7]:


NAMA_TUNING = cfg.MODEL_NAMES + ["RandomForest"]

RUANG_PARAMETER = {
    "CatBoost": {
        "depth": ("int", 4, 10),
        "learning_rate": ("log", 0.05, 0.3),
        "l2_leaf_reg": ("log", 1.0, 10.0),
        "random_strength": ("unif", 0.0, 10.0),
    },
    "XGBoost": {
        "max_depth": ("int", 4, 10),
        "learning_rate": ("log", 0.05, 0.3),
        "min_child_weight": ("log", 1.0, 10.0),
        "reg_lambda": ("log", 0.1, 10.0),
        "subsample": ("unif", 0.6, 1.0),
        "colsample_bytree": ("unif", 0.6, 1.0),
    },
    "LightGBM": {
        "max_depth": ("int", 3, 12),
        "num_leaves": ("logint", 15, 127),
        "learning_rate": ("log", 0.05, 0.3),
        "min_child_samples": ("int", 5, 100),
        "reg_lambda": ("log", 0.1, 10.0),
        "subsample": ("unif", 0.6, 1.0),
        "colsample_bytree": ("unif", 0.6, 1.0),
    },
    "RandomForest": {
        "n_estimators": ("logint", 100, 600),
        "max_depth": ("int", 6, 24),
        "min_samples_leaf": ("int", 1, 20),
        "max_features": ("unif", 0.3, 1.0),
    },
}


def acak_parameter(ruang, rng):
    hasil = {}
    for nama, (tipe, a, b) in ruang.items():
        if tipe == "int":
            hasil[nama] = int(rng.randint(a, b + 1))
        elif tipe == "logint":
            hasil[nama] = int(round(float(np.exp(rng.uniform(np.log(a), np.log(b))))))
        elif tipe == "log":
            hasil[nama] = float(np.exp(rng.uniform(np.log(a), np.log(b))))
        else:
            hasil[nama] = float(rng.uniform(a, b))
    return hasil


def buat_model(nama, params, tujuan="mean", alpha=None):
    if nama == "RandomForest":
        return RandomForestRegressor(random_state=SEED, n_jobs=-1, **params)
    if nama == "CatBoost":
        loss = "RMSE" if tujuan == "mean" else f"Quantile:alpha={alpha}"
        return CatBoostRegressor(
            loss_function=loss,
            iterations=cfg.N_ESTIMATORS_MAX,
            early_stopping_rounds=cfg.EARLY_STOPPING_ROUNDS,
            random_seed=SEED,
            thread_count=-1,
            verbose=False,
            **params,
        )
    if nama == "XGBoost":
        kw = dict(
            n_estimators=cfg.N_ESTIMATORS_MAX,
            tree_method="hist",
            device="cpu",
            early_stopping_rounds=cfg.EARLY_STOPPING_ROUNDS,
            random_state=SEED,
            n_jobs=-1,
            verbosity=0,
        )
        if tujuan != "mean":
            kw.update(objective="reg:quantileerror", quantile_alpha=alpha)
        return XGBRegressor(**kw, **params)
    kw = dict(
        n_estimators=cfg.N_ESTIMATORS_MAX,
        random_state=SEED,
        n_jobs=-1,
        verbosity=-1,
        subsample_freq=1,
    )
    if tujuan != "mean":
        kw.update(objective="quantile", alpha=alpha)
    return LGBMRegressor(**kw, **params)


def latih_model(nama, model, X, y, Xv, yv):
    if nama == "RandomForest":
        model.fit(X, y)
    elif nama == "LightGBM":
        model.fit(
            X,
            y,
            eval_X=Xv,
            eval_y=yv,
            callbacks=[lgb.early_stopping(cfg.EARLY_STOPPING_ROUNDS, verbose=False)],
        )
    elif nama == "XGBoost":
        model.fit(X, y, eval_set=[(Xv, yv)], verbose=False)
    else:
        model.fit(X, y, eval_set=(Xv, yv), use_best_model=True)
    return model


hasil_tuning = {}
parameter_terbaik = {}
model_terbaik = {}

for nama in NAMA_TUNING:
    rng = np.random.RandomState(SEED)
    trial_list = []
    model_best, params_best, rmse_best = None, None, np.inf
    for i in range(cfg.N_ITER):
        params = acak_parameter(RUANG_PARAMETER[nama], rng)
        t0 = time.time()
        model = latih_model(nama, buat_model(nama, params), X_fit, y_fit, X_val, y_val)
        rmse = float(np.sqrt(mean_squared_error(y_val, model.predict(X_val))))
        trial_list.append(
            {
                "trial": i + 1,
                "params": params,
                "val_rmse": round(rmse, 2),
                "durasi_detik": round(time.time() - t0, 1),
            }
        )
        if rmse < rmse_best:
            rmse_best, model_best, params_best = rmse, model, params
    hasil_tuning[nama] = trial_list
    model_terbaik[nama] = model_best
    parameter_terbaik[nama] = params_best
    print(f"\n=== {nama}: {cfg.N_ITER} trials, terbaik val RMSE {rmse_best:,.2f} ===")
    print(pd.DataFrame(trial_list).to_string(index=False))


# ## 7. Final models: mean plus q10 and q90
# 
# Purpose: the winning mean model from tuning is reused as the final mean model
# (same seed, same split), and q10/q90 quantile models are trained for the
# three gradient boosting algorithms with that algorithm's best parameters,
# same patience, same seed. Random Forest is a mean-only baseline, so it keeps
# only its tuned mean model.

# In[8]:


model_final = {}


def jumlah_pohon(nama, model):
    if nama == "RandomForest":
        return int(model.n_estimators)
    if nama == "XGBoost":
        return int(model.best_iteration) + 1
    if nama == "CatBoost":
        return int(model.tree_count_)
    return int(model.best_iteration_)


for nama in NAMA_TUNING:
    model_final[nama] = {"mean": model_terbaik[nama]}
    print(f"{nama} mean: {jumlah_pohon(nama, model_terbaik[nama])} pohon (trial terbaik)")
    if nama not in cfg.MODEL_NAMES:
        continue
    for alpha in cfg.QUANTILE:
        t0 = time.time()
        model = latih_model(
            nama,
            buat_model(nama, parameter_terbaik[nama], tujuan="quantile", alpha=alpha),
            X_fit,
            y_fit,
            X_val,
            y_val,
        )
        model_final[nama][f"q{int(alpha * 100)}"] = model
        print(
            f"{nama} q{int(alpha * 100)}: {jumlah_pohon(nama, model)} pohon ({time.time() - t0:.0f} detik)"
        )


# ## 8. Calibration set: interval coverage and decision
# 
# Purpose: Bab 3 step 5. The q10/q90 intervals are judged on the calibration
# set that no model ever trained on. For each boosting model the coverage is
# compared against the 80% target with a 5-point decision band; outside the
# band a per-tail quantile adjustment (delta_q10 = 10th percentile of
# y - q10, delta_q90 = 90th percentile of y - q90, both on the calibration
# set) is recorded and applied to every reported interval. The same 80% with
# a 5-point band rule is applied to every model that has an interval (all
# three boosting models, same code path and same constant); Random Forest is
# mean-only and has no interval, so it gets no calibration entry. The test
# set is never used to make this decision. The regression and quantile metric
# formulas live in this cell because the decision needs them.

# In[9]:


def metrik_regresi(y_true, y_pred, n_features=None):
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()

    err = yp - yt
    abs_err = np.abs(err)

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    medae = float(median_absolute_error(yt, yp))
    r2 = float(r2_score(yt, yp))
    mbe = float(np.mean(err))
    p95_err = float(np.percentile(abs_err, 95))

    n = len(yt)
    if n_features is not None and n > n_features + 1:
        adj_r2 = float(1.0 - (1.0 - r2) * (n - 1) / (n - n_features - 1))
    else:
        adj_r2 = r2

    mask_pos = yt > 0
    if np.any(mask_pos):
        rel_err = abs_err[mask_pos] / yt[mask_pos]
        mape_pct = float(np.mean(rel_err) * 100.0)
        mdape_pct = float(np.median(rel_err) * 100.0)
        within_15_pct = float(np.mean(rel_err <= 0.15) * 100.0)
        within_20_pct = float(np.mean(rel_err <= 0.20) * 100.0)
    else:
        mape_pct = mdape_pct = within_15_pct = within_20_pct = 0.0

    denom = np.abs(yt) + np.abs(yp)
    mask_smape = denom > 0
    if np.any(mask_smape):
        smape_pct = float(np.mean(200.0 * abs_err[mask_smape] / denom[mask_smape]))
    else:
        smape_pct = 0.0

    rmsle = float(
        np.sqrt(np.mean((np.log1p(np.maximum(0.0, yp)) - np.log1p(np.maximum(0.0, yt))) ** 2))
    )

    return {
        "mae": round(mae, 2),
        "rmse": round(rmse, 2),
        "medae": round(medae, 2),
        "r2": round(r2, 4),
        "adj_r2": round(adj_r2, 4),
        "mape_pct": round(mape_pct, 2),
        "mdape_pct": round(mdape_pct, 2),
        "smape_pct": round(smape_pct, 2),
        "rmsle": round(rmsle, 4),
        "p95_error": round(p95_err, 2),
        "within_15_pct": round(within_15_pct, 2),
        "within_20_pct": round(within_20_pct, 2),
        "mbe": round(mbe, 2),
    }


def metrik_kuantil(y_true, pred_q10, pred_q90):
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    q10 = np.minimum(
        np.asarray(pred_q10, dtype=np.float64).ravel(),
        np.asarray(pred_q90, dtype=np.float64).ravel(),
    )
    q90 = np.maximum(
        np.asarray(pred_q10, dtype=np.float64).ravel(),
        np.asarray(pred_q90, dtype=np.float64).ravel(),
    )
    cakupan = float(np.mean((yt >= q10) & (yt <= q90)) * 100.0)
    lebar = float(np.mean(q90 - q10))
    pinball10 = float(np.mean(np.maximum(0.10 * (yt - q10), (0.10 - 1.0) * (yt - q10))))
    pinball90 = float(np.mean(np.maximum(0.90 * (yt - q90), (0.90 - 1.0) * (yt - q90))))
    return {
        "cakupan_90": round(cakupan, 2),
        "lebar_rentang_usd": round(lebar, 2),
        "pinball_q10": round(pinball10, 2),
        "pinball_q90": round(pinball90, 2),
    }


AMBANG_CAKUPAN = 5.0
hasil_kalibrasi = {}
print(f"{'model':<10} {'n':>8} {'cakupan%':>9} {'deviasi':>8} {'keputusan':<20}")
for nama in cfg.MODEL_NAMES:
    q10 = model_final[nama]["q10"].predict(X_kal)
    q90 = model_final[nama]["q90"].predict(X_kal)
    kui_raw = metrik_kuantil(y_kal, q10, q90)
    deviasi = round(kui_raw["cakupan_90"] - 80.0, 2)
    terapkan = abs(deviasi) > AMBANG_CAKUPAN
    entri = {
        "n": int(len(y_kal)),
        "cakupan_raw_pct": kui_raw["cakupan_90"],
        "deviasi_poin": deviasi,
        "ambang_poin": AMBANG_CAKUPAN,
        "keputusan": "terapkan" if terapkan else "tidak_diterapkan",
    }
    if terapkan:
        delta_lo = float(np.quantile(y_kal - q10, 0.10))
        delta_hi = float(np.quantile(y_kal - q90, 0.90))
        kui_set = metrik_kuantil(y_kal, q10 + delta_lo, q90 + delta_hi)
        entri.update(
            delta_q10=round(delta_lo, 2),
            delta_q90=round(delta_hi, 2),
            cakupan_setelah_pct=kui_set["cakupan_90"],
            lebar_sebelum_usd=kui_raw["lebar_rentang_usd"],
            lebar_sesudah_usd=kui_set["lebar_rentang_usd"],
            alasan=(
                f"cakupan kalibrasi menyimpang {deviasi:+.2f} poin dari 80%, "
                f"lewat ambang {AMBANG_CAKUPAN:g} poin"
            ),
        )
    else:
        entri.update(
            cakupan_setelah_pct=kui_raw["cakupan_90"],
            lebar_sebelum_usd=kui_raw["lebar_rentang_usd"],
            lebar_sesudah_usd=kui_raw["lebar_rentang_usd"],
            alasan=(
                f"cakupan kalibrasi menyimpang {deviasi:+.2f} poin dari 80%, "
                f"dalam ambang {AMBANG_CAKUPAN:g} poin"
            ),
        )
    hasil_kalibrasi[nama] = entri
    print(
        f"{nama:<10} {entri['n']:>8,} {kui_raw['cakupan_90']:>9.2f} "
        f"{deviasi:>+8.2f} {entri['keputusan']:<20}"
    )


def interval_terkalibrasi(nama, q10, q90):
    e = hasil_kalibrasi[nama]
    if e["keputusan"] == "terapkan":
        return q10 + e["delta_q10"], q90 + e["delta_q90"]
    return q10, q90


# ## 9. Test evaluation
# 
# Purpose: one pass over the locked test partition. Regression metrics follow
# `metrik_evaluasi.py` exactly; the gradient boosting models report quantile
# coverage before and after the calibration decision, average width, and
# pinball loss. Random Forest is mean-only and reports regression metrics.

# In[10]:


hasil_test = {}
print(f"{'model':<10} {'RMSE':>10} {'MAE':>10} {'R2':>8} {'cakupan%':>9} {'lebar USD':>12}")
for nama in NAMA_TUNING:
    pred = model_final[nama]["mean"].predict(X_test)
    reg = metrik_regresi(y_test, pred, n_features=X_test.shape[1])
    entri = {"regresi": reg}
    if nama in cfg.MODEL_NAMES:
        q10 = model_final[nama]["q10"].predict(X_test)
        q90 = model_final[nama]["q90"].predict(X_test)
        kui = metrik_kuantil(y_test, q10, q90)
        q10c, q90c = interval_terkalibrasi(nama, q10, q90)
        kui_c = metrik_kuantil(y_test, q10c, q90c)
        entri["kuantil"] = kui
        entri["kuantil_terkalibrasi"] = kui_c
        print(
            f"{nama:<10} {reg['rmse']:>10,.2f} {reg['mae']:>10,.2f} {reg['r2']:>8.4f} "
            f"{kui['cakupan_90']:>9.2f} {kui['lebar_rentang_usd']:>12,.2f}"
        )
    else:
        print(
            f"{nama:<10} {reg['rmse']:>10,.2f} {reg['mae']:>10,.2f} {reg['r2']:>8.4f} "
            f"{'-':>9} {'-':>12}"
        )
    hasil_test[nama] = entri


# ## 10. CIS external validation: one locked pass
# 
# Purpose: read the 5 GB CIS file out-of-core with DuckDB. A staged count
# query records every ETL step for gate G2 (raw, isNew false, mixed-VIN rows
# removed, price bounds, dedup), then the data query applies the same fixed
# pipeline as `dataset/cis_clean_v2.parquet` (850,080 rows), maps mileage <= 0
# to NaN, and runs the same preprocessor. All four models stay locked: no
# retraining, no parameter changes.

# In[11]:


jalur_cis = str(cfg.DATA_CIS).replace("\\", "/")

# Fixed CIS price bounds straight from the cis_clean_v2.parquet ETL (min $100,
# max $95,000 -> exactly 850,080 rows). The price filter runs before the
# latest-row-per-VIN dedup, the same order as the tahap1 pipeline.
CIS_HARGA_MIN = 100.0
CIS_HARGA_MAKS = 95_000.0

KEPALA = set(pd.read_csv(cfg.DATA_CIS, nrows=0).columns)
PETA_KOLOM = {
    "manufacturer": ("manufacturer", "brandName", "vf_Manufacturer"),
    "model": ("model", "modelName", "vf_Model"),
    "year": ("year", "vf_ModelYear"),
    "transmission": ("transmission", "vf_TransmissionStyle"),
    "fuel": ("fuel", "vf_FuelTypePrimary"),
    "body_class": ("body_class", "vf_BodyClass"),
    "cylinders": ("cylinders", "vf_EngineCylinders"),
    "drive": ("drive", "vf_DriveType"),
}
kolom = {}
for tujuan, kandidat in PETA_KOLOM.items():
    for k in kandidat:
        if k in KEPALA:
            kolom[tujuan] = k
            break
    else:
        raise FileNotFoundError(f"Kolom {tujuan} tidak ada di file CIS")
pilih = ", ".join(f'"{kolom[k]}" AS {k}' for k in PETA_KOLOM)

ORDER_DEDUP = (
    "lastSeen DESC, askPrice DESC, mileage DESC, color, manufacturer, model, year, "
    "transmission, fuel, body_class, cylinders, drive"
)

if "isNew" in KEPALA:
    sql_hitung = f'''
    WITH dasar AS (
      SELECT vin, CAST(askPrice AS DOUBLE) AS askPrice, CAST(mileage AS DOUBLE) AS mileage,
             lastSeen, color, {pilih}, LOWER(CAST(isNew AS VARCHAR)) AS is_new
      FROM read_csv_auto('{jalur_cis}')
    ),
    vin_campuran AS (
      SELECT vin FROM dasar GROUP BY vin HAVING COUNT(DISTINCT is_new) > 1
    ),
    f_isnew AS (
      SELECT * FROM dasar WHERE is_new = 'false'
    ),
    f_tanpa AS (
      SELECT * FROM f_isnew WHERE vin NOT IN (SELECT vin FROM vin_campuran)
    ),
    f_harga AS (
      SELECT * FROM f_tanpa
      WHERE askPrice >= {CIS_HARGA_MIN} AND askPrice <= {CIS_HARGA_MAKS}
    ),
    f_dedup AS (
      SELECT *, ROW_NUMBER() OVER (PARTITION BY vin ORDER BY {ORDER_DEDUP}) AS urut
      FROM f_harga
    )
    SELECT (SELECT COUNT(*) FROM dasar) AS mentah,
           (SELECT COUNT(*) FROM vin_campuran) AS vin_campuran,
           (SELECT COUNT(*) FROM f_isnew) AS isnew_false,
           (SELECT COUNT(*) FROM f_tanpa) AS tanpa_campuran,
           (SELECT COUNT(*) FROM f_harga) AS filter_harga,
           (SELECT COUNT(*) FROM f_dedup WHERE urut = 1) AS dedup
    '''
    r = duckdb.sql(sql_hitung).fetchall()[0]
    langkah_cis = {
        "cis_mentah": int(r[0]),
        "cis_vin_campuran": int(r[1]),
        "cis_isnew_false": int(r[2]),
        "cis_tanpa_vin_campuran": int(r[3]),
        "cis_filter_harga": int(r[4]),
        "cis_dedup": int(r[5]),
    }
else:
    sql_hitung = f'''
    WITH dasar AS (
      SELECT vin, CAST(askPrice AS DOUBLE) AS askPrice, CAST(mileage AS DOUBLE) AS mileage,
             lastSeen, color, {pilih}
      FROM read_csv_auto('{jalur_cis}')
    ),
    f_harga AS (
      SELECT * FROM dasar
      WHERE askPrice >= {CIS_HARGA_MIN} AND askPrice <= {CIS_HARGA_MAKS}
    ),
    f_dedup AS (
      SELECT *, ROW_NUMBER() OVER (PARTITION BY vin ORDER BY {ORDER_DEDUP}) AS urut
      FROM f_harga
    )
    SELECT (SELECT COUNT(*) FROM dasar) AS mentah,
           (SELECT COUNT(*) FROM f_harga) AS filter_harga,
           (SELECT COUNT(*) FROM f_dedup WHERE urut = 1) AS dedup
    '''
    r = duckdb.sql(sql_hitung).fetchall()[0]
    langkah_cis = {
        "cis_mentah": int(r[0]),
        "cis_vin_campuran": None,
        "cis_isnew_false": None,
        "cis_tanpa_vin_campuran": None,
        "cis_filter_harga": int(r[1]),
        "cis_dedup": int(r[2]),
    }

n_cis_mentah = langkah_cis["cis_mentah"]
print(
    f"CIS rantai: mentah {langkah_cis['cis_mentah']:,} -> "
    f"isNew false {langkah_cis['cis_isnew_false']} -> "
    f"tanpa VIN campuran {langkah_cis['cis_tanpa_vin_campuran']} -> "
    f"filter harga {langkah_cis['cis_filter_harga']:,} -> "
    f"dedup {langkah_cis['cis_dedup']:,}"
    + (f" | VIN campuran: {langkah_cis['cis_vin_campuran']:,}" if langkah_cis["cis_vin_campuran"] else "")
)

if "isNew" in KEPALA:
    sql_cis = f'''
    WITH dasar AS (
      SELECT vin, CAST(askPrice AS DOUBLE) AS askPrice, CAST(mileage AS DOUBLE) AS mileage,
             lastSeen, color, {pilih}, LOWER(CAST(isNew AS VARCHAR)) AS is_new
      FROM read_csv_auto('{jalur_cis}')
    ),
    vin_campuran AS (
      SELECT vin FROM dasar GROUP BY vin HAVING COUNT(DISTINCT is_new) > 1
    ),
    filter_harga AS (
      SELECT * FROM dasar
      WHERE is_new = 'false'
        AND vin NOT IN (SELECT vin FROM vin_campuran)
        AND askPrice >= {CIS_HARGA_MIN} AND askPrice <= {CIS_HARGA_MAKS}
    ),
    satu_vin AS (
      SELECT *, ROW_NUMBER() OVER (
        PARTITION BY vin
        ORDER BY lastSeen DESC, askPrice DESC, mileage DESC,
                 color, manufacturer, model, year,
                 transmission, fuel, body_class, cylinders, drive
      ) AS urut
      FROM filter_harga
    )
    SELECT vin, askPrice, mileage, manufacturer, model, year, color,
           transmission, fuel, body_class, cylinders, drive
    FROM satu_vin WHERE urut = 1
    '''
else:
    sql_cis = f'''
    WITH dasar AS (
      SELECT vin, CAST(askPrice AS DOUBLE) AS askPrice, CAST(mileage AS DOUBLE) AS mileage,
             lastSeen, color, {pilih}
      FROM read_csv_auto('{jalur_cis}')
    ),
    filter_harga AS (
      SELECT * FROM dasar
      WHERE askPrice >= {CIS_HARGA_MIN} AND askPrice <= {CIS_HARGA_MAKS}
    ),
    satu_vin AS (
      SELECT *, ROW_NUMBER() OVER (
        PARTITION BY vin
        ORDER BY lastSeen DESC, askPrice DESC, mileage DESC,
                 color, manufacturer, model, year,
                 transmission, fuel, body_class, cylinders, drive
      ) AS urut
      FROM filter_harga
    )
    SELECT vin, askPrice, mileage, manufacturer, model, year, color,
           transmission, fuel, body_class, cylinders, drive
    FROM satu_vin WHERE urut = 1
    '''

t0 = time.time()
cis_raw = duckdb.sql(sql_cis).df()
print(f"CIS terpilih: {len(cis_raw):,} baris ({time.time() - t0:.0f} detik)")


# In[12]:


def petakan_transmisi(val):
    s = str(val).lower()
    if "manual" in s:
        return "manual"
    if "auto" in s or "cvt" in s or "amt" in s or "dct" in s:
        return "automatic"
    return "other"


def petakan_fuel(val):
    s = str(val).lower()
    if "gas" in s or "ffv" in s or "ethanol" in s or "petrol" in s:
        return "gas"
    if "diesel" in s:
        return "diesel"
    if "elec" in s:
        return "electric"
    if "hyb" in s:
        return "hybrid"
    return "other"


def petakan_tipe(val):
    s = str(val).lower()
    if "suv" in s or "sport utility" in s:
        return "suv"
    if "sedan" in s:
        return "sedan"
    if "truck" in s or "pickup" in s:
        return "truck"
    if "coupe" in s:
        return "coupe"
    if "hatchback" in s or "liftback" in s:
        return "hatchback"
    if "van" in s or "minivan" in s:
        return "van"
    if "wagon" in s:
        return "wagon"
    if "convert" in s or "cabrio" in s:
        return "convertible"
    return "other"


def petakan_silinder(val):
    if pd.isna(val):
        return "other"
    try:
        n = int(float(val))
        if n in [3, 4, 5, 6, 8, 10, 12]:
            return f"{n} cylinders"
    except (ValueError, TypeError):
        pass
    return "other"


def petakan_drive(val):
    s = str(val).lower()
    if "4wd" in s or "4x4" in s or "awd" in s:
        return "4wd"
    if "fwd" in s or "front" in s:
        return "fwd"
    if "rwd" in s or "rear" in s:
        return "rwd"
    return "other"


def petakan_warna(val):
    s = str(val).lower().strip()
    warna_valid = {"white", "black", "silver", "grey", "gray", "blue", "red", "green", "brown", "yellow"}
    if s in warna_valid:
        return "grey" if s == "gray" else s
    return "unknown"


cis = pd.DataFrame(
    {
        "price": pd.to_numeric(cis_raw["askPrice"], errors="coerce").astype(float),
        "year": pd.to_numeric(cis_raw["year"], errors="coerce"),
        "odometer": pd.to_numeric(cis_raw["mileage"], errors="coerce").where(
            lambda s: s > 0, np.nan
        ),
        "manufacturer": cis_raw["manufacturer"].fillna("unknown").astype(str).str.lower().str.strip(),
        "model": cis_raw["model"].fillna("unknown").astype(str).str.lower().str.strip(),
        "transmission": cis_raw["transmission"].apply(petakan_transmisi),
        "fuel": cis_raw["fuel"].apply(petakan_fuel),
        "type": cis_raw["body_class"].apply(petakan_tipe),
        "cylinders": cis_raw["cylinders"].apply(petakan_silinder),
        "drive": cis_raw["drive"].apply(petakan_drive),
        "paint_color": cis_raw["color"].apply(petakan_warna),
        "VIN": cis_raw["vin"].fillna("").astype(str).str.lower().str.strip(),
    }
)
print(
    f"CIS bersih: {len(cis):,} baris (batas harga ${CIS_HARGA_MIN:.0f}-${CIS_HARGA_MAKS:,.0f} "
    "diterapkan di SQL sebelum dedup; tanpa filter tahun)"
)

X_cis_df = susun_fitur(cis, medians)
X_cis = transform_preprocessor(X_cis_df, artifacts)
y_cis = cis["price"].to_numpy(dtype=float)
print(f"matriks CIS: {X_cis.shape}")


# In[13]:


hasil_cis = {}
print(f"{'model':<10} {'RMSE':>10} {'MAE':>10} {'R2':>8} {'cakupan%':>9} {'lebar USD':>12}")
for nama in NAMA_TUNING:
    pred = model_final[nama]["mean"].predict(X_cis)
    reg = metrik_regresi(y_cis, pred, n_features=X_cis.shape[1])
    entri = {"regresi": reg}
    if nama in cfg.MODEL_NAMES:
        q10 = model_final[nama]["q10"].predict(X_cis)
        q90 = model_final[nama]["q90"].predict(X_cis)
        kui = metrik_kuantil(y_cis, q10, q90)
        q10c, q90c = interval_terkalibrasi(nama, q10, q90)
        kui_c = metrik_kuantil(y_cis, q10c, q90c)
        entri["kuantil"] = kui
        entri["kuantil_terkalibrasi"] = kui_c
        print(
            f"{nama:<10} {reg['rmse']:>10,.2f} {reg['mae']:>10,.2f} {reg['r2']:>8.4f} "
            f"{kui['cakupan_90']:>9.2f} {kui['lebar_rentang_usd']:>12,.2f}"
        )
    else:
        print(
            f"{nama:<10} {reg['rmse']:>10,.2f} {reg['mae']:>10,.2f} {reg['r2']:>8.4f} "
            f"{'-':>9} {'-':>12}"
        )
    hasil_cis[nama] = entri

# Diagnostik post-hoc CIS (LAPORAN_AKHIR.md section 4.7): analisis post-hoc
# di luar protokol utama, tidak mengubah angka main. Setiap run menulis/menggabung
# bloknya sendiri ke hasil/diagnostik_cis.json tanpa timestamp agar byte-identik
# antar run dengan mode yang sama.
bm_latih = set(
    X_fit_df["manufacturer"].astype(str) + "_" + X_fit_df["model"].astype(str)
)
bm_cis = X_cis_df["manufacturer"].astype(str) + "_" + X_cis_df["model"].astype(str)
mask_bm_latih = bm_cis.isin(bm_latih).to_numpy()
pred_cis = {nama: model_final[nama]["mean"].predict(X_cis) for nama in NAMA_TUNING}


def ringkas_harga(nilai):
    """Tujuan: merangkum distribusi harga satu partition dalam USD.
    Input: array harga (y_fit atau y_cis).
    Output: dict median, mean, p25, p75 (pembulatan 2 desimal).
    """
    return {
        "median_usd": round(float(np.median(nilai)), 2),
        "mean_usd": round(float(np.mean(nilai)), 2),
        "p25_usd": round(float(np.percentile(nilai, 25)), 2),
        "p75_usd": round(float(np.percentile(nilai, 75)), 2),
    }


batas_desil = np.quantile(y_cis, np.linspace(0.0, 1.0, 11))
idx_desil = np.digitize(y_cis, batas_desil[1:-1], right=True)
tahun_cis = pd.to_numeric(cis["year"], errors="coerce").to_numpy()
grup_tahun = {
    "<=2012": tahun_cis <= 2012,
    "2013-2017": (tahun_cis > 2012) & (tahun_cis <= 2017),
    ">=2018": tahun_cis >= 2018,
    "tanpa tahun": np.isnan(tahun_cis),
}

kolom_kategori_sumber = [
    "condition",
    "cylinders",
    "fuel",
    "title_status",
    "transmission",
    "drive",
    "size",
    "type",
    "paint_color",
    "manufacturer",
    "model",
]


def normalisasi_vektor(seri):
    """Tujuan: versi vektor dari normalisasi_teks untuk kolom CIS berukuran besar.
    Input: satu kolom DataFrame apa pun.
    Output: Series string ternormalisasi (missing untuk NA/kosong/tak baku).
    Catatan: hasil identik dengan normalisasi_teks per elemen; memakai operasi string pandas.
    """
    s = seri.astype("string").str.strip().str.lower()
    return s.where(
        s.notna() & (s != "") & (~s.isin(["nan", "none", "unknown"])), "missing"
    )


statistik_missing = {}
for kol in kolom_kategori_sumber:
    if kol not in cis.columns:
        statistik_missing[kol] = {
            "ada_di_cis": False,
            "jumlah_missing_atau_other": int(len(cis)),
            "persen": 100.0,
            "nilai_pengganti": "missing",
        }
    else:
        seri = normalisasi_vektor(cis[kol])
        n_missing = int(seri.isin(["missing", "other"]).sum())
        statistik_missing[kol] = {
            "ada_di_cis": True,
            "jumlah_missing_atau_other": n_missing,
            "persen": round(100.0 * n_missing / len(cis), 2),
        }

kolom_bersama = [k for k in FITUR_BERSAMA if k not in ("year", "odometer")]
mask_bersama_missing = np.zeros(len(cis), dtype=bool)
for kol in kolom_bersama:
    mask_bersama_missing |= np.asarray(
        normalisasi_vektor(cis[kol]).isin(["missing", "other"]), dtype=bool
    )

mask_merek_model_missing = (
    (X_cis_df["manufacturer"] == "missing") | (X_cis_df["model"] == "missing")
).to_numpy()

mbe_desil = {}
mbe_tahun = {}
subset_cis = {}
for nama in NAMA_TUNING:
    err = pred_cis[nama] - y_cis
    baris_desil = []
    for i in range(10):
        m = idx_desil == i
        baris_desil.append(
            {
                "desil": i + 1,
                "batas_atas_usd": round(float(batas_desil[i + 1]), 2),
                "jumlah": int(m.sum()),
                "mbe_usd": round(float(err[m].mean()), 2) if m.any() else None,
            }
        )
    mbe_desil[nama] = baris_desil
    mbe_tahun[nama] = [
        {
            "grup": lbl,
            "jumlah": int(m.sum()),
            "mbe_usd": round(float(err[m].mean()), 2),
        }
        for lbl, m in grup_tahun.items()
        if m.any()
    ]
    subset_cis[nama] = {
        "n": int(mask_bm_latih.sum()),
        "regresi": metrik_regresi(
            y_cis[mask_bm_latih],
            pred_cis[nama][mask_bm_latih],
            n_features=X_cis.shape[1],
        ),
    }

diagnostik = {}
jalur_diagnostik = cfg.HASIL_DIR / "diagnostik_cis.json"
if jalur_diagnostik.exists():
    diagnostik = json.loads(jalur_diagnostik.read_text(encoding="utf-8"))
diagnostik.update(
    {
        "definisi": (
            "diagnostik bias CIS: sebaran harga, cakupan merek/model, "
            "missing/kategori other, dan MBE per desil/tahun (analisis post-hoc)"
        ),
        "parameter": {
            "target_cakupan_persen": 80.0,
            "ambang_kalibrasi_poin": AMBANG_CAKUPAN,
            "random_state": SEED,
            "n_iter": cfg.N_ITER,
            "jumlah_desil": 10,
            "batas_tahun": [2012, 2017],
            "fitur_bersama": {"jumlah": len(FITUR_BERSAMA), "daftar": list(FITUR_BERSAMA)},
        },
        "data_cis": {
            "distribusi_harga": {"fit": ringkas_harga(y_fit), "cis": ringkas_harga(y_cis)},
            "cakupan_merek_model": {
                "baris_cis": int(len(cis)),
                "baris_brand_model_di_latih": int(mask_bm_latih.sum()),
                "baris_brand_model_di_luar_latih": int((~mask_bm_latih).sum()),
                "persen_di_luar_latih": round(100.0 * float((~mask_bm_latih).mean()), 2),
                "baris_merek_atau_model_missing": int(mask_merek_model_missing.sum()),
                "persen_merek_atau_model_missing": round(
                    100.0 * float(mask_merek_model_missing.mean()), 2
                ),
                "baris_kategori_bersama_missing_atau_other": int(mask_bersama_missing.sum()),
                "persen_kategori_bersama_missing_atau_other": round(
                    100.0 * float(mask_bersama_missing.mean()), 2
                ),
            },
            "kategori_missing_atau_other": statistik_missing,
        },
        FEATURE_SET: {
            "mbe_desil": mbe_desil,
            "mbe_tahun": mbe_tahun,
            "cis_subset_merek_model_di_latih": subset_cis,
        },
    }
)
jalur_diagnostik.write_text(
    json.dumps(diagnostik, indent=2, ensure_ascii=False), encoding="utf-8"
)
cakupan_diagnostik = diagnostik["data_cis"]["cakupan_merek_model"]
print(
    f"Post-hoc: brand_model CIS di luar latih "
    f"{cakupan_diagnostik['baris_brand_model_di_luar_latih']:,} "
    f"({cakupan_diagnostik['persen_di_luar_latih']:.2f}%)"
)
print(f"Diagnostik post-hoc tersimpan: {jalur_diagnostik} (blok: {FEATURE_SET})")


# ## 11. Carsome cross-market probe (Indonesian listings)
# 
# Purpose: apply the locked models to the 609 Carsome listings in
# `dataset/used_car.csv`, following `script/tahap7_uji_silang_indonesia.py`:
# km becomes miles, metrics are computed in Rupiah at the fixed 16,000 IDR/USD
# rate, car names are matched against the training vocabulary (frequency >= 30
# training rows), and Variant B adds the 2026 - 2023 = 3 year snapshot shift.
# Coverage is reported for all three boosting models, raw and calibrated, so
# the report can cite only keys that exist in this JSON (gate G5).

# In[14]:


MIN_COUNT_VOCAB = 30


def parse_km_indonesia(nilai):
    if pd.isna(nilai):
        return None
    teks = str(nilai).strip()
    if not teks or teks.lower() in {"nan", "none", ""}:
        return None
    if "." in teks:
        bagian = teks.split(".")
        if len(bagian) == 2 and bagian[0].isdigit() and bagian[1].isdigit():
            ribuan = bagian[0]
            pecahan = bagian[1].ljust(3, "0") if len(bagian[1]) < 3 else bagian[1]
            return float(ribuan + pecahan)
        bersih = teks.replace(".", "")
        return float(bersih) if bersih.isdigit() else None
    try:
        return float(teks)
    except ValueError:
        return None


def normalisasi_nama_merek(teks):
    return re.sub(r"\s+", " ", str(teks).strip().lower())


def ekstrak_model_dasar(brand, car_name, vocab_ge30):
    merek = normalisasi_nama_merek(brand)
    tokens = normalisasi_nama_merek(car_name).split()
    if not tokens:
        return None, f"{merek}_missing"
    kandidat = []
    if len(tokens) >= 2:
        kandidat.extend([f"{tokens[0]} {tokens[1]}", f"{tokens[0]}-{tokens[1]}"])
    kandidat.append(tokens[0])
    for mdl in kandidat:
        if f"{merek}_{mdl}" in vocab_ge30:
            return mdl, f"{merek}_{mdl}"
    token_bersih = [t for t in tokens if not re.fullmatch(r"\d+(\.\d+)?", t)]
    fallback = token_bersih[0] if token_bersih else tokens[0]
    return None, f"{merek}_{fallback}"


def paket_metrik_carsome(yt_rp, yp_rp, q10_rp=None, q90_rp=None, q10c_rp=None, q90c_rp=None):
    reg = metrik_regresi(yt_rp, yp_rp)
    paket = {
        "n": int(len(yt_rp)),
        "median_rasio": round(float(np.median(yp_rp / yt_rp)), 4),
        "bias_rata_rata_rp": round(reg["mbe"], 0),
        "mdape_pct": reg["mdape_pct"],
        "within_20_pct": reg["within_20_pct"],
    }
    if q10_rp is not None:
        paket["cakupan_q10_q90_pct"] = metrik_kuantil(yt_rp, q10_rp, q90_rp)["cakupan_90"]
        paket["cakupan_terkalibrasi_pct"] = metrik_kuantil(yt_rp, q10c_rp, q90c_rp)["cakupan_90"]
    return paket


df_car_raw = pd.read_csv(cfg.DATA_CARSOME, dtype={"mileage (km)": str})
total_car = int(len(df_car_raw))
df_car = df_car_raw.copy()
df_car["km_num"] = df_car["mileage (km)"].apply(parse_km_indonesia)
df_car["price_rp"] = pd.to_numeric(df_car["price (Rp)"], errors="coerce")
df_car["year_num"] = pd.to_numeric(df_car["year"], errors="coerce")

mask_valid = (
    df_car["km_num"].notna()
    & (df_car["km_num"] >= 0)
    & df_car["price_rp"].notna()
    & (df_car["price_rp"] > 0)
    & df_car["year_num"].notna()
    & df_car["brand"].notna()
    & df_car["car name"].notna()
)
n_gagal_parse = int((~mask_valid).sum())
df_valid = df_car.loc[mask_valid].copy()
df_valid["year_num"] = df_valid["year_num"].astype(int)

bm_freq = artifacts["freq_maps"]["brand_model"]
n_baris_fit = int(len(y_fit))
vocab_ge30 = {
    k for k, v in bm_freq.items() if round(float(v) * n_baris_fit) >= MIN_COUNT_VOCAB
}

model_cocok, mask_mapped = [], []
for _, row in df_valid.iterrows():
    mdl, _bm = ekstrak_model_dasar(row["brand"], row["car name"], vocab_ge30)
    if mdl is not None:
        model_cocok.append(mdl)
        mask_mapped.append(True)
    else:
        mask_mapped.append(False)

df_mapped = df_valid.loc[mask_mapped].copy().reset_index(drop=True)
df_mapped["manufacturer"] = df_mapped["brand"].apply(normalisasi_nama_merek)
df_mapped["model"] = model_cocok
df_mapped["transmission"] = df_mapped["transmission"].apply(
    lambda v: "manual"
    if "manual" in str(v).lower()
    else ("automatic" if "auto" in str(v).lower() else "missing")
)
df_mapped["odometer"] = df_mapped["km_num"] / cfg.MILE_TO_KM

n_mapped = int(len(df_mapped))
pct_mapped = round(n_mapped / total_car * 100.0, 2)
print(
    f"Carsome: total {total_car} | gagal parse {n_gagal_parse} | "
    f"valid {len(df_valid)} | terpetakan {n_mapped} ({pct_mapped}%)"
)
if n_mapped < 30:
    raise RuntimeError(
        f"Baris Carsome terpetakan {n_mapped} < 30; kosakata brand_model dari data latih "
        "tidak cocok dengan nama mobil Carsome, evaluasi lintas pasar tidak berarti."
    )

aktual_rp = df_mapped["price_rp"].to_numpy(dtype=np.float64)
geser_snapshot = int(TAHUN_REFERENSI) - int(cfg.SNAPSHOT_MOBIL_INDONESIA)
hasil_carsome = {}
for var_kode, geser in [("varian_a", 0), ("varian_b", geser_snapshot)]:
    df_in = pd.DataFrame(
        {
            "year": df_mapped["year_num"] + geser,
            "odometer": df_mapped["odometer"],
            "manufacturer": df_mapped["manufacturer"],
            "model": df_mapped["model"],
            "transmission": df_mapped["transmission"],
        }
    )
    X_car = transform_preprocessor(susun_fitur(df_in, medians), artifacts)
    paket = {}
    pred_gb = {}
    for nama in cfg.MODEL_NAMES:
        pred = model_final[nama]["mean"].predict(X_car)
        pred_gb[nama] = pred
        q10 = model_final[nama]["q10"].predict(X_car)
        q90 = model_final[nama]["q90"].predict(X_car)
        q10c, q90c = interval_terkalibrasi(nama, q10, q90)
        paket[nama] = paket_metrik_carsome(
            aktual_rp,
            pred * cfg.USD_TO_IDR,
            q10_rp=q10 * cfg.USD_TO_IDR,
            q90_rp=q90 * cfg.USD_TO_IDR,
            q10c_rp=q10c * cfg.USD_TO_IDR,
            q90c_rp=q90c * cfg.USD_TO_IDR,
        )
    konsensus = np.median(np.vstack([pred_gb[m] for m in cfg.MODEL_NAMES]), axis=0)
    paket["Konsensus"] = paket_metrik_carsome(aktual_rp, konsensus * cfg.USD_TO_IDR)
    hasil_carsome[var_kode] = {
        "label": "Varian A (apa adanya)" if geser == 0 else "Varian B (disesuaikan snapshot)",
        "pergeseran_tahun": int(geser),
        **paket,
    }

for var_kode in ["varian_a", "varian_b"]:
    print(f"--- {hasil_carsome[var_kode]['label']} ---")
    for nama in ["CatBoost", "XGBoost", "LightGBM", "Konsensus"]:
        m = hasil_carsome[var_kode][nama]
        cak = m.get("cakupan_q10_q90_pct", None)
        print(
            f"{nama:<10} n={m['n']:<3} rasio={m['median_rasio']:.4f} "
            f"MdAPE={m['mdape_pct']:.2f} within20={m['within_20_pct']:.2f} "
            f"cakupan={'-' if cak is None else f'{cak:.2f}'}"
        )


# ## 12. Final results
# 
# Purpose: one printed table (test metrics plus the CIS column) and the full
# machine-readable record in `hasil/hasil_final.json` (mode `full`) or
# `hasil/hasil_ablation_shared.json` (mode `shared`).

# In[15]:


rata_latih = float(np.mean(y_fit))
baseline_test = metrik_regresi(y_test, np.full(y_test.shape, rata_latih), n_features=1)
baseline_cis = metrik_regresi(y_cis, np.full(y_cis.shape, rata_latih), n_features=1)

analisis_fitur = {}
for nama in NAMA_TUNING:
    model = model_final[nama]["mean"]
    if nama == "XGBoost":
        peta_idx = {f"f{i}": n for i, n in enumerate(artifacts["feature_names"])}
        mentah = model.get_booster().get_score(importance_type="gain")
        skor = {peta_idx.get(k, k): float(v) for k, v in mentah.items()}
    elif nama == "LightGBM":
        skor = {
            n: float(v)
            for n, v in zip(
                artifacts["feature_names"],
                model.booster_.feature_importance(importance_type="gain"),
            )
        }
    elif nama == "RandomForest":
        skor = {
            n: float(v)
            for n, v in zip(artifacts["feature_names"], model.feature_importances_)
        }
    else:
        skor = {
            n: float(v)
            for n, v in zip(artifacts["feature_names"], model.get_feature_importance())
        }
    total = sum(skor.values()) or 1.0
    analisis_fitur[nama] = [
        {"fitur": n, "pangsa_gain_pct": round(100.0 * v / total, 2)}
        for n, v in sorted(skor.items(), key=lambda kv: -kv[1])[:10]
    ]

pita_harga = [
    (0, 10_000),
    (10_000, 20_000),
    (20_000, 40_000),
    (40_000, 70_000),
    (70_000, np.inf),
]
tahun_test = pd.to_numeric(df_test["year"], errors="coerce").to_numpy()


def label_tahun(y):
    if pd.isna(y):
        return "tanpa tahun"
    y = int(y)
    if y <= 2009:
        return "<=2009"
    if y <= 2015:
        return "2010-2015"
    if y <= 2026:
        return "2016-2026"
    return ">2026"


label_tahun_arr = np.array([label_tahun(y) for y in tahun_test], dtype=object)
analisis_segmen = {}
for nama in NAMA_TUNING:
    pred = model_final[nama]["mean"].predict(X_test)
    err = np.abs(pred - y_test)
    ape = err / y_test
    seg_harga = []
    for lo, hi in pita_harga:
        m = (y_test >= lo) & (y_test < hi)
        if not m.any():
            continue
        lbl = f"{lo:,}-{int(hi):,}" if np.isfinite(hi) else f">={lo:,}"
        seg_harga.append(
            {
                "pita": lbl,
                "jumlah": int(m.sum()),
                "mae": round(float(err[m].mean()), 2),
                "mdape_pct": round(float(np.median(ape[m]) * 100.0), 2),
            }
        )
    seg_tahun = []
    for lbl in ["<=2009", "2010-2015", "2016-2026", ">2026", "tanpa tahun"]:
        m = label_tahun_arr == lbl
        if not m.any():
            continue
        seg_tahun.append(
            {
                "pita": lbl,
                "jumlah": int(m.sum()),
                "mae": round(float(err[m].mean()), 2),
                "mdape_pct": round(float(np.median(ape[m]) * 100.0), 2),
            }
        )
    analisis_segmen[nama] = {"harga": seg_harga, "tahun": seg_tahun}

baris_tabel = []
for nama in NAMA_TUNING:
    t = hasil_test[nama]
    c = hasil_cis[nama]
    kui = t.get("kuantil")
    kui_c = t.get("kuantil_terkalibrasi")
    baris_tabel.append(
        {
            "model": nama,
            "rmse": t["regresi"]["rmse"],
            "mae": t["regresi"]["mae"],
            "r2": t["regresi"]["r2"],
            "cakupan_q10_q90": kui["cakupan_90"] if kui else None,
            "lebar_rentang": kui["lebar_rentang_usd"] if kui else None,
            "cakupan_terkalibrasi": kui_c["cakupan_90"] if kui_c else None,
            "cis_rmse": c["regresi"]["rmse"],
            "cis_cakupan": c["kuantil"]["cakupan_90"] if c.get("kuantil") else None,
            "cis_cakupan_terkalibrasi": (
                c["kuantil_terkalibrasi"]["cakupan_90"] if c.get("kuantil_terkalibrasi") else None
            ),
        }
    )

tabel_akhir = pd.DataFrame(baris_tabel)
print("=" * 78)
print("TABEL AKHIR: PERBANDINGAN SETARA (test Craigslist + validasi CIS)")
print("=" * 78)
print(tabel_akhir.to_string(index=False))
print(
    f"Baseline rata-rata latih ${rata_latih:,.2f}: "
    f"test MAE {baseline_test['mae']:,.2f} | CIS MAE {baseline_cis['mae']:,.2f}"
)

payload = {
    "meta": {
        "waktu_run": datetime.now().astimezone().isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "pustaka": {
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__,
            "catboost": catboost.__version__,
            "xgboost": xgboost.__version__,
            "lightgbm": lightgbm.__version__,
            "duckdb": duckdb.__version__,
        },
        "random_state": SEED,
        "n_iter": cfg.N_ITER,
        "early_stopping_rounds": cfg.EARLY_STOPPING_ROUNDS,
        "n_estimators_maks": cfg.N_ESTIMATORS_MAX,
        "durasi_total_detik": round(time.time() - t_mulai, 1),
    },
    "protokol": {
        "harga_min": cfg.HARGA_MIN,
        "batas_atas_p999": round(batas_atas, 2),
        "persentil_atas": cfg.HARGA_PERSENTIL,
        "p999_pasca_kondisi": round(p999_pasca_kondisi, 2),
        "batas_harga_cis": [CIS_HARGA_MIN, CIS_HARGA_MAKS],
        "imputasi_odometer": "median_fit; mileage <= 0 -> NaN",
        "uji_fold": cfg.UJI_FOLD,
        "val_size": cfg.VAL_SIZE,
        "kalibrasi_ratio": cfg.KALIBRASI_RATIO,
        "ambang_cakupan_poin": AMBANG_CAKUPAN,
        "fitur_numerik": FITUR_NUMERIK_MODE,
        "fitur_kategori_low": FITUR_KATEGORI_LOW_MODE,
        "fitur_kategori_high": FITUR_KATEGORI_HIGH_MODE,
        "langkah_bersih": langkah_bersih,
        "langkah_cis": langkah_cis,
        "jumlah_baris": {
            "craigslist_mentah": int(len(df_mentah)),
            "pasca_kondisi": langkah_bersih["pasca_kondisi"],
            "pasca_lantai_100": langkah_bersih["pasca_lantai_100"],
            "pasca_p999_atas": langkah_bersih["pasca_p999_atas"],
            "pasca_dedup": langkah_bersih["pasca_dedup"],
            "latih": n_latih_setelah_kap,
            "fit": int(len(df_fit) + len(df_kalibrasi)),
            "val": int(len(df_val)),
            "test": int(len(df_test)),
            "fit_model": int(len(df_fit)),
            "kalibrasi": int(len(df_kalibrasi)),
            "total_setelah_kap": int(len(df_fit) + len(df_kalibrasi) + len(df_val) + len(df_test)),
            "cis_mentah": n_cis_mentah,
            "cis": int(len(cis)),
        },
        "jumlah_fitur_matriks": int(X_fit.shape[1]),
    },
    "tuning": {
        nama: {
            "trials": hasil_tuning[nama],
            "parameter_terbaik": parameter_terbaik[nama],
        }
        for nama in NAMA_TUNING
    },
    "evaluasi_kalibrasi": hasil_kalibrasi,
    "evaluasi_test": {
        nama: {
            **hasil_test[nama],
            "pohon": {tujuan: jumlah_pohon(nama, model) for tujuan, model in model_final[nama].items()},
        }
        for nama in NAMA_TUNING
    },
    "evaluasi_cis": {nama: hasil_cis[nama] for nama in NAMA_TUNING},
    "evaluasi_carsome": {
        "parameter": {
            "sumber": cfg.DATA_CARSOME.name,
            "usd_to_idr": int(cfg.USD_TO_IDR),
            "mile_to_km": float(cfg.MILE_TO_KM),
            "snapshot_mobil_indonesia": int(cfg.SNAPSHOT_MOBIL_INDONESIA),
            "tahun_referensi": int(TAHUN_REFERENSI),
            "min_count_vocab": MIN_COUNT_VOCAB,
            "konsensus_definisi": "median(CatBoost, XGBoost, LightGBM)",
        },
        "cakupan_pemetaan": {
            "total_baris_csv": total_car,
            "baris_gagal_parse": n_gagal_parse,
            "baris_valid": int(len(df_valid)),
            "baris_terpetakan": n_mapped,
            "persentase_terpetakan": pct_mapped,
        },
        **hasil_carsome,
    },
    "evaluasi_baseline": {
        "rata_latih": round(rata_latih, 2),
        "test": baseline_test,
        "cis": baseline_cis,
    },
    "analisis_fitur": analisis_fitur,
    "analisis_segmen": analisis_segmen,
    "tabel_akhir": baris_tabel,
}

if FEATURE_SET == "shared":
    payload["meta"]["feature_set"] = "shared"
tujuan_json = (
    cfg.HASIL_JSON if FEATURE_SET == "full" else cfg.HASIL_DIR / "hasil_ablation_shared.json"
)
cfg.HASIL_DIR.mkdir(parents=True, exist_ok=True)
tujuan_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"\nTersimpan: {tujuan_json}")
print(f"Total durasi: {time.time() - t_mulai:.0f} detik")


# ## 13. Export model untuk aplikasi web (model/model_final)
#
# Purpose: persist the locked full-mode models in the exact format that
# `script/tahap5_prediksi.py` varian `final` loads, so the Flask app serves
# the same models the report numbers come from. Guarded to mode `full`: the
# shared ablation must never overwrite the web models. The band uses the
# XGBoost q10/q90 pair plus the calibration deltas decided on the calibration
# slice (the same decision recorded in `evaluasi_kalibrasi`).

if FEATURE_SET == "full":
    import pathlib

    folder_model = pathlib.Path(__file__).resolve().parent / "model" / "model_final"
    folder_model.mkdir(parents=True, exist_ok=True)

    model_final["CatBoost"]["mean"].save_model(str(folder_model / "catboost_mean.cbm"))
    model_final["CatBoost"]["q10"].save_model(str(folder_model / "catboost_q10.cbm"))
    model_final["CatBoost"]["q90"].save_model(str(folder_model / "catboost_q90.cbm"))
    model_final["XGBoost"]["mean"].save_model(str(folder_model / "xgboost_model.json"))
    model_final["XGBoost"]["q10"].save_model(str(folder_model / "xgboost_q10.json"))
    model_final["XGBoost"]["q90"].save_model(str(folder_model / "xgboost_q90.json"))
    model_final["LightGBM"]["mean"].booster_.save_model(
        str(folder_model / "lightgbm_model.txt")
    )

    artifak_web = {
        **artifacts,
        "smooth": 20.0,
        "medians": medians,
        "catboost_pakai_turunan": False,
        "calibrasi": hasil_kalibrasi,
    }
    (folder_model / "preprocessor_artifacts.json").write_text(
        json.dumps(artifak_web, ensure_ascii=False), encoding="utf-8"
    )

    metrik_web = {
        "sumber": cfg.HASIL_JSON.name,
        "waktu_run": payload["meta"]["waktu_run"],
        "feature_set": FEATURE_SET,
        "jumlah_fitur_matriks": int(X_fit.shape[1]),
        "fit_model": int(len(df_fit)),
        "medians": medians,
        "konsensus": "median(CatBoost, XGBoost, LightGBM)",
        "rentang": "XGBoost q10/q90 + delta kalibrasi irisan kalibrasi",
        "cakupan_test_xgboost_mentah": hasil_test["XGBoost"]["kuantil"]["cakupan_90"],
        "cakupan_test_xgboost_terkalibrasi": hasil_test["XGBoost"]["kuantil_terkalibrasi"][
            "cakupan_90"
        ],
        "calibrasi": hasil_kalibrasi,
    }
    (folder_model / "metrik_model.json").write_text(
        json.dumps(metrik_web, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Model web diekspor: {folder_model}")

