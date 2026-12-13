import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

# ==============================================================================
# DEFINISI FITUR DAN PREPROCESSING BEBAS KEBOCORAN: CARPRICE AI (REVISI v3)
# ==============================================================================

TAHUN_REFERENSI = 2026.0

FITUR_NUMERIK_CRAIGSLIST = ["year", "odometer"]
FITUR_KATEGORI_LOW_CRAIGSLIST = [
    "condition", "cylinders", "fuel", "title_status",
    "transmission", "drive", "size", "type", "paint_color",
]
FITUR_KATEGORI_HIGH_CRAIGSLIST = ["manufacturer", "model"]
FITUR_KATEGORI_CRAIGSLIST = FITUR_KATEGORI_LOW_CRAIGSLIST + FITUR_KATEGORI_HIGH_CRAIGSLIST
SEMUA_FITUR_CRAIGSLIST = FITUR_NUMERIK_CRAIGSLIST + FITUR_KATEGORI_CRAIGSLIST

FITUR_NUMERIK_BIGDATA = ["year", "odometer"]
FITUR_KATEGORI_LOW_BIGDATA = [
    "cylinders", "fuel", "transmission", "drive", "type", "paint_color",
]
FITUR_KATEGORI_HIGH_BIGDATA = ["manufacturer", "model"]
FITUR_KATEGORI_BIGDATA = FITUR_KATEGORI_LOW_BIGDATA + FITUR_KATEGORI_HIGH_BIGDATA
SEMUA_FITUR_BIGDATA = FITUR_NUMERIK_BIGDATA + FITUR_KATEGORI_BIGDATA


def normalisasi_teks(nilai):
    """Menyeragamkan format teks menjadi huruf kecil tanpa spasi berlebih."""
    if pd.isna(nilai) or nilai is None:
        return "missing"
    s = str(nilai).strip().lower()
    return s if s and s not in {"nan", "none", "unknown"} else "missing"


def buat_grup_vin(df):
    """Membuat ID grup kendaraan dari VIN dengan fallback manufacturer_model_year."""
    vin = df["VIN"].fillna("").astype(str).str.strip().str.lower()
    mask_kosong = (vin == "") | vin.isin(["nan", "none", "unknown"])
    tahun_str = pd.to_numeric(df["year"], errors="coerce").fillna(2012).astype(int).astype(str)
    fallback = (
        df["manufacturer"].fillna("unknown").astype(str).str.strip().str.lower()
        + "_"
        + df["model"].fillna("unknown").astype(str).str.strip().str.lower()
        + "_"
        + tahun_str
    )
    vin = vin.where(~mask_kosong, fallback)
    return vin.to_numpy()


def bagi_data_grup(df, target_col="price", test_size=0.20, val_size=0.15, random_state=42):
    """
    Membagi dataset menjadi 3 partisi terisolasi berbasis grup VIN:
    - Train Fit (untuk fitting model & preprocessor)
    - Validation / Calibration (untuk early stopping, tuning parameter, & kalibrasi)
    - Sacred Test (dikunci dan dievaluasi tepat satu kali pada akhir)
    """
    grup_id = buat_grup_vin(df)
    y = df[target_col].astype(float).to_numpy()

    gss_test = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    dev_idx, test_idx = next(gss_test.split(df, y, groups=grup_id))

    gss_val = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=random_state)
    fit_sub, val_sub = next(gss_val.split(df.iloc[dev_idx], y[dev_idx], groups=grup_id[dev_idx]))
    fit_idx = dev_idx[fit_sub]
    val_idx = dev_idx[val_sub]

    set_fit = set(grup_id[fit_idx])
    set_val = set(grup_id[val_idx])
    set_test = set(grup_id[test_idx])

    irisan_fit_val = len(set_fit & set_val)
    irisan_fit_test = len(set_fit & set_test)
    irisan_val_test = len(set_val & set_test)

    assert irisan_fit_val == 0, f"Kebocoran grup Train-Val: {irisan_fit_val}"
    assert irisan_fit_test == 0, f"Kebocoran grup Train-Test: {irisan_fit_test}"
    assert irisan_val_test == 0, f"Kebocoran grup Val-Test: {irisan_val_test}"

    ringkasan = {
        "total_baris": int(len(df)),
        "n_fit": int(len(fit_idx)),
        "n_val": int(len(val_idx)),
        "n_test": int(len(test_idx)),
        "proporsi_fit_pct": round(len(fit_idx) / len(df) * 100.0, 2),
        "proporsi_val_pct": round(len(val_idx) / len(df) * 100.0, 2),
        "proporsi_test_pct": round(len(test_idx) / len(df) * 100.0, 2),
        "grup_unik_fit": int(len(set_fit)),
        "grup_unik_val": int(len(set_val)),
        "grup_unik_test": int(len(set_test)),
        "irisan_fit_val": irisan_fit_val,
        "irisan_fit_test": irisan_fit_test,
        "irisan_val_test": irisan_val_test,
        "random_state": int(random_state),
    }
    return fit_idx, val_idx, test_idx, grup_id, ringkasan


def hitung_median_fit(df_fit, kolom_numerik):
    """Menghitung median fitur numerik secara eksklusif dari partisi Train Fit."""
    medians = {}
    for col in kolom_numerik:
        seri = pd.to_numeric(df_fit[col], errors="coerce")
        val = float(seri.median())
        medians[col] = val if not np.isnan(val) else 0.0
    return medians


def susun_fitur_craigslist(df, median_train=None):
    """Menata tabel data menjadi 13 kolom fitur standar model Craigslist."""
    d = df.copy()
    if median_train is None:
        median_train = {"year": 2013.0, "odometer": 99000.0}

    for kolom in FITUR_KATEGORI_CRAIGSLIST:
        if kolom not in d.columns:
            d[kolom] = "missing"
        else:
            d[kolom] = d[kolom].apply(normalisasi_teks).astype(object)

    for kolom in FITUR_NUMERIK_CRAIGSLIST:
        if kolom not in d.columns:
            d[kolom] = float(median_train.get(kolom, 0.0))
        else:
            d[kolom] = (
                pd.to_numeric(d[kolom], errors="coerce")
                .fillna(float(median_train.get(kolom, 0.0)))
                .astype(float)
            )

    return d[SEMUA_FITUR_CRAIGSLIST]


def susun_fitur_bigdata(df, median_train=None, sertakan_flag_hilang=False):
    """Menata tabel data menjadi fitur standar model Big Data (10 fitur + opsional flag)."""
    d = df.copy()
    if median_train is None:
        median_train = {"year": 2015.0, "odometer": 95000.0}

    odo_raw = pd.to_numeric(d["odometer"], errors="coerce") if "odometer" in d.columns else pd.Series(np.nan, index=d.index)
    odo_missing = odo_raw.isna().astype(float)

    for kolom in FITUR_KATEGORI_BIGDATA:
        if kolom not in d.columns:
            d[kolom] = "missing"
        else:
            d[kolom] = d[kolom].apply(normalisasi_teks).astype(object)

    for kolom in FITUR_NUMERIK_BIGDATA:
        if kolom not in d.columns:
            d[kolom] = float(median_train.get(kolom, 0.0))
        else:
            d[kolom] = (
                pd.to_numeric(d[kolom], errors="coerce")
                .fillna(float(median_train.get(kolom, 0.0)))
                .astype(float)
            )

    kolom_out = list(SEMUA_FITUR_BIGDATA)
    if sertakan_flag_hilang:
        d["odometer_missing"] = odo_missing
        kolom_out.append("odometer_missing")
    return d[kolom_out]


def _tambah_fitur_turunan_tabular(X):
    """Menambahkan fitur turunan non-target untuk model berbasis pohon (XGBoost/LightGBM)."""
    df_t = X.copy()
    year = pd.to_numeric(df_t["year"], errors="coerce").astype(float)
    odo = pd.to_numeric(df_t["odometer"], errors="coerce").astype(float)
    age = np.maximum(0.0, TAHUN_REFERENSI - year)
    df_t["vehicle_age"] = age
    df_t["log_odometer"] = np.log1p(np.maximum(0.0, odo))
    df_t["miles_per_year"] = odo / np.maximum(age, 1.0)
    df_t["brand_model"] = (
        df_t["manufacturer"].astype(str) + "_" + df_t["model"].astype(str)
    ).astype(object)
    return df_t


def tambah_fitur_catboost(X):
    """Menambahkan fitur turunan (vehicle_age, log_odometer, miles_per_year, brand_model) untuk CatBoost."""
    return _tambah_fitur_turunan_tabular(X)


def fit_tabular_preprocessor(
    X_fit,
    y_fit,
    grup_fit,
    low_card_cols=None,
    extra_num_cols=None,
    smooth=20.0,
    n_splits=5,
):
    """
    Melatih preprocessor tabular untuk XGBoost & LightGBM secara bebas kebocoran:
    1. Out-of-Fold GroupKFold Smoothed Target Encoding untuk manufacturer, model, brand_model.
    2. Frequency Encoding untuk manufacturer, model, brand_model.
    3. One-Hot Vocabulary dari X_fit untuk fitur kategori kardinalitas rendah.
    """
    if low_card_cols is None:
        low_card_cols = list(FITUR_KATEGORI_LOW_CRAIGSLIST)
    if extra_num_cols is None:
        extra_num_cols = []

    X_eng = _tambah_fitur_turunan_tabular(X_fit)
    y_arr = np.asarray(y_fit, dtype=np.float64)
    global_mean = float(np.mean(y_arr))
    n_rows = len(X_eng)

    num_cols = ["year", "odometer", "vehicle_age", "log_odometer", "miles_per_year"] + list(extra_num_cols)
    te_cols = ["manufacturer", "model", "brand_model"]

    blocks = [X_eng[num_cols].to_numpy(dtype=np.float32)]
    feature_names = list(num_cols)

    gkf = GroupKFold(n_splits=n_splits)
    te_maps = {}
    freq_maps = {}

    for col in te_cols:
        vals = X_eng[col].astype(str).to_numpy()
        oof_te = np.empty(n_rows, dtype=np.float64)
        for tr_i, va_i in gkf.split(vals, y_arr, groups=grup_fit):
            stats = pd.DataFrame({"k": vals[tr_i], "y": y_arr[tr_i]}).groupby("k")["y"].agg(["mean", "count"])
            mp = (stats["mean"] * stats["count"] + global_mean * smooth) / (stats["count"] + smooth)
            oof_te[va_i] = pd.Series(vals[va_i]).map(mp).fillna(global_mean).to_numpy()

        stats_full = pd.DataFrame({"k": vals, "y": y_arr}).groupby("k")["y"].agg(["mean", "count"])
        mp_full = (stats_full["mean"] * stats_full["count"] + global_mean * smooth) / (stats_full["count"] + smooth)
        freq_full = stats_full["count"] / float(n_rows)

        te_maps[col] = {str(k): float(v) for k, v in mp_full.items()}
        freq_maps[col] = {str(k): float(v) for k, v in freq_full.items()}
        tr_freq = pd.Series(vals).map(freq_maps[col]).fillna(0.0).to_numpy()

        blocks.append(oof_te.reshape(-1, 1).astype(np.float32))
        blocks.append(tr_freq.reshape(-1, 1).astype(np.float32))
        feature_names.extend([f"{col}_te", f"{col}_freq"])

    ohe_vocab = {}
    for col in low_card_cols:
        cats = sorted(X_eng[col].astype(str).unique().tolist())
        ohe_vocab[col] = cats
        seri = X_eng[col].astype(str)
        for cat in cats:
            blocks.append((seri == cat).to_numpy(dtype=np.float32).reshape(-1, 1))
            feature_names.append(f"{col}__{cat}")

    artifacts = {
        "global_mean": global_mean,
        "smooth": float(smooth),
        "numeric_cols": num_cols,
        "te_cols": te_cols,
        "te_maps": te_maps,
        "freq_maps": freq_maps,
        "low_card_cols": list(low_card_cols),
        "ohe_vocab": ohe_vocab,
        "feature_names": feature_names,
    }
    return np.hstack(blocks), artifacts


def transform_tabular_preprocessor(X, artifacts):
    """Mentransformasi data Val, Test, atau inferensi tunggal menggunakan artefak dari X_fit."""
    X_eng = _tambah_fitur_turunan_tabular(X)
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


def simpan_preprocessor_artifacts(artifacts, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(artifacts, f, ensure_ascii=False)


def muat_preprocessor_artifacts(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# Kompatibilitas dengan modul lama
susun_fitur = susun_fitur_craigslist
FITUR_KATEGORI = FITUR_KATEGORI_CRAIGSLIST
SEMUA_FITUR = SEMUA_FITUR_CRAIGSLIST
