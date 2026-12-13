from collections import Counter
from datetime import datetime
import json
import re
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
import lightgbm as lgb
import xgboost as xgb

import config
from metrik_evaluasi import hitung_metrik_kuantil, hitung_metrik_regresi
from tahap2_fitur import (
    muat_preprocessor_artifacts,
    susun_fitur_bigdata,
    tambah_fitur_catboost,
    transform_tabular_preprocessor,
)

# asumsi, belum diverifikasi
SNAPSHOT_LOKAL = 2023
TAHUN_REFERENSI_MODEL = 2026
MIN_COUNT_VOCAB = 30
MIN_COUNT_MEREK = 20


def _parse_km_indonesia(nilai):
    """Mengonversi kolom mileage (km) bertitik ribuan menjadi nilai kilometer numerik."""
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


def _normalisasi_teks_model(teks):
    """Menormalisasi teks nama mobil ke huruf kecil dengan spasi rapi."""
    s = str(teks).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def _ekstrak_model_dasar(brand, car_name, vocab_ge30):
    """
    Mengambil 1 atau 2 token pertama dari car name setelah normalisasi huruf kecil
    dan tanda hubung, lalu mencocokkan persis dengan kosakata Train Fit Big Data.
    """
    merek = _normalisasi_teks_model(brand)
    tokens = _normalisasi_teks_model(car_name).split()
    if not tokens:
        return None, f"{merek}_missing"

    kandidat = []
    if len(tokens) >= 2:
        t2_spasi = f"{tokens[0]} {tokens[1]}"
        t2_hubung = f"{tokens[0]}-{tokens[1]}"
        kandidat.extend([t2_spasi, t2_hubung])
    kandidat.append(tokens[0])

    for mdl in kandidat:
        bm = f"{merek}_{mdl}"
        if bm in vocab_ge30:
            return mdl, bm

    # Representasi brand_model untuk daftar baris terbuang (tanpa kapasitas mesin)
    token_bersih = [t for t in tokens if not re.fullmatch(r"\d+(\.\d+)?", t)]
    fallback_mdl = token_bersih[0] if token_bersih else tokens[0]
    return None, f"{merek}_{fallback_mdl}"


def _format_rp(nilai):
    """Memformat angka Rupiah bulat dengan pemisah ribuan titik."""
    tanda = "-" if nilai < 0 else ""
    return f"{tanda}Rp {round(abs(nilai)):,}".replace(",", ".")


def _hitung_paket_metrik(y_true_rp, y_pred_rp, q10_rp=None, q90_rp=None):
    """Menghitung metrik memakai fungsi metrik_evaluasi.py plus MedianRatio."""
    yt = np.asarray(y_true_rp, dtype=np.float64)
    yp = np.asarray(y_pred_rp, dtype=np.float64)
    reg = hitung_metrik_regresi(yt, yp)
    median_rasio = float(np.median(yp / yt))
    paket = {
        "n": int(len(yt)),
        "median_rasio": round(median_rasio, 4),
        "bias_rata_rata_rp": round(float(reg["mbe"]), 0),
        "mdape_pct": float(reg["mdape_pct"]),
        "within_20_pct": float(reg["within_20_pct"]),
    }
    if q10_rp is not None and q90_rp is not None:
        kq = hitung_metrik_kuantil(yt, q10_rp, q90_rp)
        paket["cakupan_q10_q90_pct"] = float(kq["cakupan_90"])
    return paket


def jalankan_uji_silang():
    jalur_csv = config.DATASET_DIR / "used_car.csv"
    if not jalur_csv.exists():
        raise FileNotFoundError(f"Berkas dataset lokal tidak ditemukan: {jalur_csv}")

    df_raw = pd.read_csv(jalur_csv, dtype={"mileage (km)": str})
    total_baris_csv = int(len(df_raw))

    df = df_raw.copy()
    df["id_baris"] = np.arange(1, total_baris_csv + 1)
    df["km_num"] = df["mileage (km)"].apply(_parse_km_indonesia)
    df["price_rp"] = pd.to_numeric(df["price (Rp)"], errors="coerce")
    df["year_num"] = pd.to_numeric(df["year"], errors="coerce")

    mask_valid = (
        df["km_num"].notna()
        & (df["km_num"] >= 0)
        & df["price_rp"].notna()
        & (df["price_rp"] > 0)
        & df["year_num"].notna()
        & df["brand"].notna()
        & df["car name"].notna()
    )
    jumlah_gagal_parse = int((~mask_valid).sum())
    df_valid = df.loc[mask_valid].copy()
    df_valid["year_num"] = df_valid["year_num"].astype(int)

    # Pastikan tidak ada km < 100 untuk mobil tahun lama
    anomali_km = df_valid[(df_valid["year_num"] <= 2021) & (df_valid["km_num"] < 100)]
    assert len(anomali_km) == 0, f"Ditemukan km < 100 pada mobil tahun lama: {len(anomali_km)} baris"

    # Muat artefak Big Data (tanpa melatih ulang)
    jalur_meta = config.MODEL_BD_DIR / "metrik_model.json"
    jalur_art = config.MODEL_BD_DIR / "preprocessor_artifacts.json"
    meta_bd = json.loads(jalur_meta.read_text(encoding="utf-8"))
    artifacts_bd = muat_preprocessor_artifacts(jalur_art)

    n_fit = int(meta_bd["split"]["n_fit"])
    bm_freq = artifacts_bd["freq_maps"]["brand_model"]
    vocab_ge30 = {k for k, v in bm_freq.items() if round(float(v) * n_fit) >= MIN_COUNT_VOCAB}

    # Pemetaan persis ke kosakata brand_model Big Data (n >= 30 pada Train Fit)
    model_cocok = []
    bm_cocok = []
    bm_terbuang = Counter()
    mask_mapped = []

    for _, row in df_valid.iterrows():
        mdl, bm = _ekstrak_model_dasar(row["brand"], row["car name"], vocab_ge30)
        if mdl is not None:
            model_cocok.append(mdl)
            bm_cocok.append(bm)
            mask_mapped.append(True)
        else:
            bm_terbuang[bm] += 1
            mask_mapped.append(False)

    df_mapped = df_valid.loc[mask_mapped].copy().reset_index(drop=True)
    df_mapped["manufacturer"] = df_mapped["brand"].apply(_normalisasi_teks_model)
    df_mapped["model"] = model_cocok
    df_mapped["brand_model"] = bm_cocok
    df_mapped["transmission"] = df_mapped["transmission"].apply(
        lambda v: "manual" if "manual" in str(v).lower() else ("automatic" if "auto" in str(v).lower() else "missing")
    )
    df_mapped["odometer"] = df_mapped["km_num"].apply(config.ke_mil)

    n_mapped = int(len(df_mapped))
    pct_mapped = round(n_mapped / total_baris_csv * 100.0, 2)
    if n_mapped < 30:
        print(f"BERHENTI: Baris terpetakan ({n_mapped}) kurang dari batas minimum 30 baris.")
        return

    # Muat seluruh model Big Data sekali saja
    cbm_mean = CatBoostRegressor()
    cbm_mean.load_model(str(config.MODEL_BD_DIR / "catboost_mean.cbm"))
    cbm_q10 = CatBoostRegressor()
    cbm_q10.load_model(str(config.MODEL_BD_DIR / "catboost_q10.cbm"))
    cbm_q90 = CatBoostRegressor()
    cbm_q90.load_model(str(config.MODEL_BD_DIR / "catboost_q90.cbm"))

    model_xgb = xgb.XGBRegressor()
    model_xgb.load_model(bytearray((config.MODEL_BD_DIR / "xgboost_model.json").read_bytes()))
    model_lgb = lgb.Booster(model_str=(config.MODEL_BD_DIR / "lightgbm_model.txt").read_text(encoding="utf-8"))

    medians = meta_bd.get("medians")
    pakai_flag = bool(meta_bd.get("pakai_flag_missing", True))
    pakai_turunan = bool(meta_bd.get("catboost_pakai_turunan", True))

    delta_snapshot = TAHUN_REFERENSI_MODEL - SNAPSHOT_LOKAL
    varian_defs = [
        ("varian_a", "Varian A (apa adanya)", 0),
        ("varian_b", "Varian B (disesuaikan snapshot)", delta_snapshot),
    ]

    hasil_keseluruhan = {}
    hasil_per_merek = {}
    baris_csv_out = []

    merek_counts = df_mapped["manufacturer"].value_counts()
    merek_uji = sorted([m for m, cnt in merek_counts.items() if cnt >= MIN_COUNT_MEREK])

    for var_kode, var_label, geser_tahun in varian_defs:
        df_in = pd.DataFrame({
            "year": df_mapped["year_num"] + geser_tahun,
            "odometer": df_mapped["odometer"],
            "manufacturer": df_mapped["manufacturer"],
            "model": df_mapped["model"],
            "transmission": df_mapped["transmission"],
        })

        X_base = susun_fitur_bigdata(df_in, median_train=medians, sertakan_flag_hilang=pakai_flag)
        X_cb = tambah_fitur_catboost(X_base) if pakai_turunan else X_base
        X_tab = transform_tabular_preprocessor(X_base, artifacts_bd)

        # Satu panggilan batch per model
        pred_cb_usd = cbm_mean.predict(X_cb)
        pred_q10_usd = cbm_q10.predict(X_cb)
        pred_q90_usd = cbm_q90.predict(X_cb)
        pred_xgb_usd = model_xgb.predict(X_tab)
        pred_lgb_usd = model_lgb.predict(X_tab)

        q10_usd = np.minimum(pred_q10_usd, pred_q90_usd)
        q90_usd = np.maximum(pred_q10_usd, pred_q90_usd)
        konsensus_usd = np.median(np.vstack([pred_cb_usd, pred_xgb_usd, pred_lgb_usd]), axis=0)

        aktual_rp = df_mapped["price_rp"].to_numpy(dtype=np.float64)
        cb_rp = pred_cb_usd * config.USD_TO_IDR
        xgb_rp = pred_xgb_usd * config.USD_TO_IDR
        kons_rp = konsensus_usd * config.USD_TO_IDR
        q10_rp = q10_usd * config.USD_TO_IDR
        q90_rp = q90_usd * config.USD_TO_IDR

        hasil_keseluruhan[var_kode] = {
            "label": var_label,
            "pergeseran_tahun": int(geser_tahun),
            "CatBoost": _hitung_paket_metrik(aktual_rp, cb_rp, q10_rp=q10_rp, q90_rp=q90_rp),
            "XGBoost": _hitung_paket_metrik(aktual_rp, xgb_rp),
            "Konsensus": _hitung_paket_metrik(aktual_rp, kons_rp),
        }

        hasil_per_merek[var_kode] = {}
        for m in merek_uji:
            idx_m = (df_mapped["manufacturer"] == m).to_numpy()
            hasil_per_merek[var_kode][m] = {
                "CatBoost": _hitung_paket_metrik(aktual_rp[idx_m], cb_rp[idx_m], q10_rp=q10_rp[idx_m], q90_rp=q90_rp[idx_m]),
                "XGBoost": _hitung_paket_metrik(aktual_rp[idx_m], xgb_rp[idx_m]),
                "Konsensus": _hitung_paket_metrik(aktual_rp[idx_m], kons_rp[idx_m]),
            }

        for i in range(n_mapped):
            in_range = bool(q10_rp[i] <= aktual_rp[i] <= q90_rp[i])
            baris_csv_out.append({
                "id_baris": int(df_mapped.loc[i, "id_baris"]),
                "varian": var_kode,
                "brand_model": df_mapped.loc[i, "brand_model"],
                "year": int(df_in.loc[i, "year"]),
                "year_asal": int(df_mapped.loc[i, "year_num"]),
                "km": int(round(df_mapped.loc[i, "km_num"])),
                "harga_aktual_rp": int(round(aktual_rp[i])),
                "pred_catboost_rp": int(round(cb_rp[i])),
                "pred_xgboost_rp": int(round(xgb_rp[i])),
                "pred_konsensus_rp": int(round(kons_rp[i])),
                "q10_rp": int(round(q10_rp[i])),
                "q90_rp": int(round(q90_rp[i])),
                "rasio_catboost": round(float(cb_rp[i] / aktual_rp[i]), 4),
                "rasio_xgboost": round(float(xgb_rp[i] / aktual_rp[i]), 4),
                "rasio_konsensus": round(float(kons_rp[i] / aktual_rp[i]), 4),
                "dalam_rentang_q10_q90": in_range,
            })

    daftar_terbuang = [
        {"brand_model": bm, "jumlah": int(jml)}
        for bm, jml in bm_terbuang.most_common()
    ]
    daftar_terpetakan = [
        {"brand_model": bm, "jumlah": int(jml)}
        for bm, jml in Counter(df_mapped["brand_model"]).most_common()
    ]

    # Simpan keluaran JSON
    config.RUNS_DIR.mkdir(parents=True, exist_ok=True)
    payload_json = {
        "parameter": {
            "usd_to_idr": int(config.USD_TO_IDR),
            "mile_to_km": float(config.MILE_TO_KM),
            "snapshot_lokal": int(SNAPSHOT_LOKAL),
            "snapshot_lokal_catatan": "asumsi, belum diverifikasi",
            "tahun_referensi_model": int(TAHUN_REFERENSI_MODEL),
            "tanggal_eksekusi": datetime.now().isoformat(timespec="seconds"),
            "min_count_vocab_fit": int(MIN_COUNT_VOCAB),
            "min_count_merek": int(MIN_COUNT_MEREK),
            "konsensus_definisi": "median(CatBoost, XGBoost, LightGBM) varian Big Data",
        },
        "cakupan_pemetaan": {
            "total_baris_csv": total_baris_csv,
            "baris_gagal_parse": jumlah_gagal_parse,
            "baris_valid": int(len(df_valid)),
            "baris_terpetakan": n_mapped,
            "persentase_terpetakan": pct_mapped,
            "brand_model_terpetakan": daftar_terpetakan,
        },
        "metrik_keseluruhan": hasil_keseluruhan,
        "metrik_per_merek": hasil_per_merek,
        "brand_model_terbuang": daftar_terbuang,
    }
    out_json = config.RUNS_DIR / "uji_silang_indonesia.json"
    out_json.write_text(json.dumps(payload_json, indent=2, ensure_ascii=False), encoding="utf-8")

    # Simpan keluaran CSV baris
    out_csv = config.RUNS_DIR / "uji_silang_indonesia_baris.csv"
    pd.DataFrame(baris_csv_out).to_csv(out_csv, index=False)

    # Simpan keluaran Markdown ringkas (1 tabel hasil dan 5 baris catatan metodologi)
    baris_md = [
        "# Evaluasi Lintas Pasar: Dataset Indonesia (Carsome)",
        "",
        "| Segmen | Varian | Model | n | Median Ratio | Rata-rata Bias (Rp) | MdAPE (%) | Within +/-20% (%) | Cakupan [q10, q90] (%) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for var_kode, var_label, _ in varian_defs:
        for mdl in ["CatBoost", "XGBoost", "Konsensus"]:
            m_all = hasil_keseluruhan[var_kode][mdl]
            cak = f"{m_all['cakupan_q10_q90_pct']:.2f}" if "cakupan_q10_q90_pct" in m_all else "-"
            baris_md.append(
                f"| Semua Terpetakan | {var_label} | {mdl} | {m_all['n']} | {m_all['median_rasio']:.4f} | "
                f"{_format_rp(m_all['bias_rata_rata_rp'])} | {m_all['mdape_pct']:.2f} | {m_all['within_20_pct']:.2f} | {cak} |"
            )
    for m_nama in merek_uji:
        for var_kode, var_label, _ in varian_defs:
            for mdl in ["CatBoost", "XGBoost", "Konsensus"]:
                mm = hasil_per_merek[var_kode][m_nama][mdl]
                cak = f"{mm['cakupan_q10_q90_pct']:.2f}" if "cakupan_q10_q90_pct" in mm else "-"
                baris_md.append(
                    f"| Merek: {m_nama} | {var_label} | {mdl} | {mm['n']} | {mm['median_rasio']:.4f} | "
                    f"{_format_rp(mm['bias_rata_rata_rp'])} | {mm['mdape_pct']:.2f} | {mm['within_20_pct']:.2f} | {cak} |"
                )

    baris_md.extend([
        "",
        "Catatan metodologi:",
        "1. Data lokal berasal dari Carsome (platform jual beli terkurasi, kemungkinan lebih dekat ke harga dealer), diambil sekitar 2023 (asumsi, belum diverifikasi).",
        "2. Hanya model yang ada pada data latih AS dengan n >= 30 di Train Fit yang diuji, sehingga hasil tidak mewakili model khas Indonesia.",
        "3. Fitur seperti silinder, penggerak, dan bahan bakar tidak tersedia di data lokal dan diisi sebagai nilai hilang standar.",
        "4. Hasil ini bersifat eksploratif untuk dokumentasi batasan lintas pasar dan tidak dipakai untuk tuning model.",
        "5. Struktur pajak, bea masuk, dan selera pasar berbeda antara AS dan Indonesia.",
    ])
    out_md = config.RUNS_DIR / "uji_silang_indonesia_ringkas.md"
    out_md.write_text("\n".join(baris_md) + "\n", encoding="utf-8")

    print(f"Baris CSV total: {total_baris_csv} | Gagal parse: {jumlah_gagal_parse} | Terpetakan: {n_mapped} ({pct_mapped}%)")
    print(f"Keluaran ditulis ke:\n  - {out_json}\n  - {out_csv}\n  - {out_md}")


if __name__ == "__main__":
    jalankan_uji_silang()
