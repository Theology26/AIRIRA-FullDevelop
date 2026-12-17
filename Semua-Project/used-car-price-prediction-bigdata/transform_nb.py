# -*- coding: utf-8 -*-
"""Regenerate Latih_Model_setara.ipynb from Latih_Model_Setara.py
with Bagian D annotations (markdown sections, docstrings, comments,
protocol markers, output markers)."""
import ast
import json
import re
import uuid
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
PY = str(_ROOT / "Latih_Model_Setara.py")
NB = str(_ROOT / "Latih_Model_setara.ipynb")

py_text = open(PY, encoding="utf-8").read()
old_nb = json.load(open(NB, encoding="utf-8"))

# --- 1. split .py on In[] markers ---
parts = re.split(r"(?m)^# In\[\d+\]:\s*$", py_text)
assert len(parts) == 16, "bagian In[] = %d (diharapkan 16 termasuk header)" % len(parts)

cells_code = []
cells_md = {}
for k in range(1, 16):
    part = parts[k].strip("\n")
    m = re.search(r"(?m)^# ## \d+\..*$", part)
    if m:
        code = part[: m.start()].rstrip("\n")
        md_raw = part[m.start():]
        sec = int(re.search(r"## (\d+)\.", md_raw).group(1))
        cells_md[sec] = md_raw
    else:
        code = part
    cells_code.append(code)

assert len(cells_code) == 15
assert sorted(cells_md) == list(range(1, 13)), sorted(cells_md)

# --- 2. anotasi per sel kode: daftar (cari, ganti) ---
def doc(name, tujuan, inp, out, catatan=None):
    s = '    """\n    Tujuan: %s\n    Input: %s\n    Output: %s\n' % (tujuan, inp, out)
    if catatan:
        s += "    Catatan: %s\n" % catatan
    s += '    """\n'
    return "def %s(" % name, s

ANN = {i: [] for i in range(1, 16)}

# In[1] impor + versi
ANN[1] = [
    ("import platform\nimport sys\n",
     "# Pustaka eksternal diimpor dulu; versinya dicetak sebagai catatan run (JSON meta.pustaka).\nimport platform\nimport sys\n"),
    ('print(f"Python      : {sys.version.split()[0]} ({platform.platform()})")',
     '# Output: versi Python dan pustaka di stdout; ikut tersimpan di JSON meta.pustaka.\nprint(f"Python      : {sys.version.split()[0]} ({platform.platform()})")'),
]

# In[2] setup
ANN[2] = [
    ("import json\nimport re\nimport time\nfrom datetime import datetime\n",
     "# Impor tambahan: json untuk menyimpan hasil, re untuk pemetaan nama mobil, time/datetime untuk durasi run.\nimport json\nimport re\nimport time\nfrom datetime import datetime\n"),
    ("import config as cfg\n\nSEED = cfg.RANDOM_STATE\nnp.random.seed(SEED)\n\nTAHUN_REFERENSI = 2026.0\nt_mulai = time.time()\n",
     "# Satu file config untuk semua path dan konstanta protokol.\nimport config as cfg\n\n"
     "# [PROTOKOL \u00a72.5] seed 42, 8 trial per model, early stopping 50, maks 1.500 pohon.\n"
     "SEED = cfg.RANDOM_STATE\nnp.random.seed(SEED)\n\n"
     "# Tahun acuan untuk fitur umur kendaraan; sama dengan tahun run final.\n"
     "TAHUN_REFERENSI = 2026.0\nt_mulai = time.time()\n"),
    ('print(\n    f"Protokol: N_ITER=',
     '# Output: ringkasan protokol di stdout; nilai yang sama tersimpan di JSON meta.\nprint(\n    f"Protokol: N_ITER='),
]

# In[3] load
ANN[3] = [
    ("t0 = time.time()\ndf_mentah = pd.read_csv(cfg.DATA_CRAIGSLIST, usecols=cfg.KOL_CRAIGSLIST, low_memory=False)\n",
     "# [PROTOKOL \u00a72.1] baca hanya kolom yang dipakai protokol agar snapshot besar hemat memori.\n"
     "t0 = time.time()\ndf_mentah = pd.read_csv(cfg.DATA_CRAIGSLIST, usecols=cfg.KOL_CRAIGSLIST, low_memory=False)\n"
     "# Output: nama file dan jumlah baris snapshot Bab 3 (426.880 pada vehicles2.csv) serta waktu baca.\n"),
]

# In[4] clean
ANN[4] = [
    ("def bersihkan_craigslist(data):\n    d = data.copy()\n",
     "def bersihkan_craigslist(data):\n"
     '    """\n'
     "    Tujuan: menjalankan rantai pembersihan Bab 3: kondisi, lantai $100, kap p99.9, dedup dua cabang.\n"
     "    Input: DataFrame mentah dengan price, year, odometer, condition, VIN, dan kolom kategori.\n"
     "    Output: tuple (DataFrame bersih, dict jumlah baris tiap langkah, nilai p99.9 pasca-kondisi).\n"
     "    Catatan: tanpa filter tahun/odometer; urutan langkah menentukan angka gate G1.\n"
     '    """\n'
     "    d = data.copy()\n"),
    ('    kondisi = d["condition"].astype("string").str.strip().str.lower().fillna("")\n',
     "    # Langkah 1: buang listing new/salvage; kondisi kosong dianggap unknown.\n"
     '    kondisi = d["condition"].astype("string").str.strip().str.lower().fillna("")\n'),
    ("    p999_atas = float(np.percentile(d['price'].dropna(), cfg.HARGA_PERSENTIL))\n".replace("'", '"'),
     "    # [PROTOKOL \u00a72.2] nilai p99.9 dihitung dari data pasca-kondisi ($119.991,11),\n"
     "    # lalu dipakai sebagai kap setelah lantai $100 (langkah 3).\n"
     '    p999_atas = float(np.percentile(d["price"].dropna(), cfg.HARGA_PERSENTIL))\n'),
    ('    d = d[d["price"] >= cfg.HARGA_MIN]\n',
     "    # Langkah 2: lantai harga $100; tidak ada filter tahun/odometer.\n"
     '    d = d[d["price"] >= cfg.HARGA_MIN]\n'),
    ('    d = d[d["price"] <= p999_atas]\n',
     "    # Langkah 3: buang harga di atas p99.9 pasca-kondisi.\n"
     '    d = d[d["price"] <= p999_atas]\n'),
    ('    vin = d["VIN"].astype("string").str.strip()\n',
     "    # Langkah 4: dua cabang dedup, ber-VIN per (VIN, price, odometer); tanpa VIN per (merek, model, tahun, odometer, price).\n"
     '    vin = d["VIN"].astype("string").str.strip()\n'),
    ("df, langkah_bersih, p999_pasca_kondisi = bersihkan_craigslist(df_mentah)\n",
     "# Output: rantai pembersihan tercetak per langkah (426.880 -> 424.974 -> 388.998 -> 388.573 -> 223.052)\n"
     "# dan tersimpan di JSON protokol.langkah_bersih.\n"
     "df, langkah_bersih, p999_pasca_kondisi = bersihkan_craigslist(df_mentah)\n"),
]

# In[5] split
ANN[5] = [
    ("def buat_grup_vin(data):\n",
     "def buat_grup_vin(data):\n"
     '    """\n'
     "    Tujuan: membentuk kunci grup per baris agar iklan ganda tidak bocor antar fold.\n"
     "    Input: DataFrame dengan VIN, manufacturer, model, year.\n"
     "    Output: array string kunci grup (VIN huruf kecil; cadangan merek_model_tahun bila VIN kosong).\n"
     "    Catatan: kunci ini dipakai GroupKFold dan GroupShuffleSplit; iris antar partition harus 0.\n"
     '    """\n'),
    ("grup = buat_grup_vin(df)\n",
     "# [PROTOKOL \u00a72.3] GroupKFold 5 fold per grup VIN tanpa acak; fold ke-" 
     "cfg.UJI_FOLD menjadi uji terkunci, empat fold lainnya sisi latih.\n"
     "grup = buat_grup_vin(df)\n"),
    ('for a, b, nama in [(fit_idx, val_idx, "fit-val")',
     "# Asersi: tidak ada grup VIN di dua partition; run berhenti bila ada kebocoran.\n"
     'for a, b, nama in [(fit_idx, val_idx, "fit-val")'),
    ('batas_atas = float(np.percentile(df.iloc[dev_idx]["price"], cfg.HARGA_PERSENTIL))\n',
     "# [PROTOKOL \u00a72.3] kap p999 dihitung dari seluruh sisi latih (bukan fit saja), lalu dipasang ke fit, val, dan test.\n"
     'batas_atas = float(np.percentile(df.iloc[dev_idx]["price"], cfg.HARGA_PERSENTIL))\n'),
    ("gss_kal = GroupShuffleSplit(n_splits=1, test_size=cfg.KALIBRASI_RATIO, random_state=SEED)\n",
     "# [PROTOKOL \u00a72.6] 20% grup fit disisihkan sebagai set kalibrasi; tidak pernah dipakai melatih model.\n"
     "gss_kal = GroupShuffleSplit(n_splits=1, test_size=cfg.KALIBRASI_RATIO, random_state=SEED)\n"),
    ('print(f"batas atas p{cfg.HARGA_PERSENTIL} (dari latih): ${batas_atas:,.2f}")',
     "# Output: kap atas $95.000,00, ukuran latih/fit/kalibrasi/val/test, dan total 222.838 (JSON protokol.jumlah_baris).\n"
     'print(f"batas atas p{cfg.HARGA_PERSENTIL} (dari latih): ${batas_atas:,.2f}")'),
]

# In[6] fitur
ANN[6] = [
    ("def normalisasi_teks(nilai):\n",
     "def normalisasi_teks(nilai):\n"
     '    """\n'
     "    Tujuan: menyeragamkan nilai kategori menjadi huruf kecil atau missing.\n"
     "    Input: satu nilai kategori apa pun.\n"
     '    Output: string kategori ("missing" bila NA/kosong/tak baku).\n'
     '    """\n'),
    ("def hitung_median_fit(data_fit, kolom):\n",
     "def hitung_median_fit(data_fit, kolom):\n"
     '    """\n'
     "    Tujuan: menghitung imputasi median hanya dari data fit.\n"
     "    Input: DataFrame fit dan daftar kolom numerik.\n"
     "    Output: dict median per kolom (0.0 bila semua NaN).\n"
     "    Catatan: median val/test/CIS/kalibrasi selalu memakai nilai ini.\n"
     '    """\n'),
    ("def susun_fitur(data, median_train):\n",
     "def susun_fitur(data, median_train):\n"
     '    """\n'
     "    Tujuan: menyusun kolom fitur Craigslist dari partition mana pun.\n"
     "    Input: DataFrame partition dan dict median dari fit.\n"
     "    Output: DataFrame kolom protokol, kategori ternormalisasi, numerik terimputasi.\n"
     "    Catatan: kolom yang hilang (kasus CIS dan Carsome) diisi missing/median.\n"
     '    """\n'),
    ("def tambah_fitur_turunan(X):\n",
     "def tambah_fitur_turunan(X):\n"
     '    """\n'
     "    Tujuan: menambah fitur umur kendaraan, log odometer, miles per year, dan kunci merek_model.\n"
     "    Input: DataFrame fitur.\n"
     "    Output: DataFrame dengan 4 kolom turunan tambahan.\n"
     '    """\n'),
    ("def fit_preprocessor(X_fit, y_fit, grup_data, smooth=20.0, n_splits=5):\n",
     "def fit_preprocessor(X_fit, y_fit, grup_data, smooth=20.0, n_splits=5):\n"
     '    """\n'
     "    Tujuan: melatih seluruh statistik encoding dari data fit menjadi matriks fitur bersama.\n"
     "    Input: fit, target fit, kunci grup fit, smoothing, jumlah fold.\n"
     "    Output: matriks numpy (n x jumlah fitur) dan dict artefak (peta encoding + daftar nama fitur).\n"
     "    Catatan: target encoding out-of-fold; tidak ada informasi validasi yang bocor (perbaikan B3).\n"
     '    """\n'),
    ("def transform_preprocessor(X, artifacts):\n",
     "def transform_preprocessor(X, artifacts):\n"
     '    """\n'
     "    Tujuan: menerapkan peta encoding dari fit ke partition lain dengan urutan kolom identik.\n"
     "    Input: DataFrame partition dan artefak dari fit_preprocessor.\n"
     "    Output: matriks numpy dengan kolom yang sama persis.\n"
     '    """\n'),
    ("    blocks = [X_eng[num_cols].to_numpy(dtype=np.float32)]\n    feature_names = list(num_cols)\n",
     "    # Blok pertama: kolom numerik dan fitur turunan.\n"
     "    blocks = [X_eng[num_cols].to_numpy(dtype=np.float32)]\n    feature_names = list(num_cols)\n"),
    ("    gkf = GroupKFold(n_splits=n_splits)\n",
     "    # Target encoding out-of-fold 5-fold: nilai baris validasi tidak dihitung dari baris itu sendiri.\n"
     "    gkf = GroupKFold(n_splits=n_splits)\n"),
    ("        stats_full = pd.DataFrame(",
     "        # Peta final untuk transform dihitung dari seluruh data fit; frekuensi = jumlah kategori / n.\n"
     "        stats_full = pd.DataFrame("),
    ("    ohe_vocab = {}\n",
     "    # One-hot kategori rendah; vocab diurutkan agar urutan kolom stabil antar run.\n"
     "    ohe_vocab = {}\n"),
    ("    artifacts = {\n",
     "    # Artefak disimpan supaya val/test/kalibrasi/CIS/Carsome memakai peta yang sama persis.\n"
     "    artifacts = {\n"),
    ("medians = hitung_median_fit(df_fit, cfg.FITUR_NUMERIK)\n",
     "# [PROTOKOL \u00a72.4] median dan seluruh statistik encoding hanya dari data fit model (anti kebocoran; perbaikan B3).\n"
     "medians = hitung_median_fit(df_fit, cfg.FITUR_NUMERIK)\n"),
    ("X_fit, artifacts = fit_preprocessor(X_fit_df, y_fit, grup_fit)\n",
     "# Satu artefak dipakai semua partition; seluruh model dan evaluasi eksternal menerima matriks fitur yang sama.\n"
     "X_fit, artifacts = fit_preprocessor(X_fit_df, y_fit, grup_fit)\n"),
    ('print(f"fit {X_fit.shape} | kalibrasi {X_kal.shape} | val {X_val.shape} | test {X_test.shape}")',
     "# Output: bentuk matriks per partition (77 kolom pada run ini) dan jumlah kolom identik untuk semua model.\n"
     'print(f"fit {X_fit.shape} | kalibrasi {X_kal.shape} | val {X_val.shape} | test {X_test.shape}")'),
]

# In[7] tuning
ANN[7] = [
    ('NAMA_TUNING = cfg.MODEL_NAMES + ["RandomForest"]\n',
     "# [PROTOKOL \u00a72.5] empat model dengan anggaran sama: tiga boosting + baseline Random Forest (mean-only).\n"
     'NAMA_TUNING = cfg.MODEL_NAMES + ["RandomForest"]\n'),
    ("RUANG_PARAMETER = {\n",
     "# Ruang acak per algoritma; tipe int/logint/log/unif menentukan cara mengambil nilai.\n"
     "RUANG_PARAMETER = {\n"),
    ("def acak_parameter(ruang, rng):\n",
     "def acak_parameter(ruang, rng):\n"
     '    """\n'
     "    Tujuan: mengambil satu konfigurasi hyperparameter acak dari ruang sebuah model.\n"
     "    Input: dict ruang parameter dan RandomState berseed.\n"
     "    Output: dict satu konfigurasi siap dipakai buat_model.\n"
     '    """\n'),
    ('def buat_model(nama, params, tujuan="mean", alpha=None):\n',
     'def buat_model(nama, params, tujuan="mean", alpha=None):\n'
     '    """\n'
     "    Tujuan: membuat estimator CatBoost/XGBoost/LightGBM/RandomForest sesuai ruang protokol.\n"
     '    Input: nama model, parameter, tujuan ("mean"/"quantile"), alpha kuantil.\n'
     "    Output: estimator siap dilatih.\n"
     "    Catatan: seed 42, maks 1.500 pohon, early stopping 50 untuk boosting; RF tanpa early stopping.\n"
     '    """\n'),
    ("def latih_model(nama, model, X, y, Xv, yv):\n",
     "def latih_model(nama, model, X, y, Xv, yv):\n"
     '    """\n'
     "    Tujuan: melatih model sesuai API tiap pustaka; boosting memakai early stopping di validation.\n"
     "    Input: nama model, estimator, data latih, data validasi.\n"
     "    Output: model terlatih (pohon terbaik menurut validation untuk boosting).\n"
     '    """\n'),
    ("hasil_tuning = {}\n",
     "# [PROTOKOL \u00a72.5] random search 8 trial per model, seed 42, tanpa parameter tulisan tangan (perbaikan B2).\n"
     "hasil_tuning = {}\n"),
    ("    rng = np.random.RandomState(SEED)\n",
     "    # RNG berseed di-reset per model sehingga urutan konfigurasi identik antar run.\n"
     "    rng = np.random.RandomState(SEED)\n"),
    ("        if rmse < rmse_best:\n",
     "            # Simpan trial dengan val RMSE terendah sebagai pemenang.\n"
     "        if rmse < rmse_best:\n"),
    ('    print(f"\\n=== {nama}: {cfg.N_ITER} trials',
     "    # Output: tabel 8 trial + val RMSE terbaik per model (JSON tuning).\n"
     '    print(f"\\n=== {nama}: {cfg.N_ITER} trials'),
]

# In[8] model final
ANN[8] = [
    ("model_final = {}\n",
     "# Model mean pemenang tuning dipakai ulang; q10/q90 dilatih terpisah dengan parameter yang sama.\n"
     "model_final = {}\n"),
    ("def jumlah_pohon(nama, model):\n",
     "def jumlah_pohon(nama, model):\n"
     '    """\n'
     "    Tujuan: mengambil jumlah pohon efektif setelah early stopping.\n"
     "    Input: nama model dan model terlatih.\n"
     "    Output: int jumlah pohon (atribut berbeda per pustaka; RF memakai n_estimators).\n"
     '    """\n'),
    ('for nama in NAMA_TUNING:\n    model_final[nama] = {"mean": model_terbaik[nama]}\n',
     "# [PROTOKOL \u00a72.6] q10 (alpha 0.10) dan q90 (alpha 0.90) untuk tiga algoritma boosting (perbaikan B4).\n"
     'for nama in NAMA_TUNING:\n    model_final[nama] = {"mean": model_terbaik[nama]}\n'),
    ("    if nama not in cfg.MODEL_NAMES:\n        continue\n",
     "    # RF baseline mean-only: tanpa model kuantil, jadi loop q10/q90 dilewati.\n"
     "    if nama not in cfg.MODEL_NAMES:\n        continue\n"),
    ('    print(f"{nama} mean: {jumlah_pohon(nama, model_terbaik[nama])} pohon (trial terbaik)")',
     "    # Output: jumlah pohon efektif mean/q10/q90 per model; ikut ke JSON evaluasi_test.pohon.\n"
     '    print(f"{nama} mean: {jumlah_pohon(nama, model_terbaik[nama])} pohon (trial terbaik)")'),
]

# In[9] kalibrasi
ANN[9] = [
    ("def metrik_regresi(y_true, y_pred, n_features=None):\n",
     "def metrik_regresi(y_true, y_pred, n_features=None):\n"
     '    """\n'
     "    Tujuan: menghitung 13 metrik regresi sesuai modul metrik_evaluasi.py.\n"
     "    Input: nilai asli, prediksi, jumlah fitur (untuk R-squared adj).\n"
     "    Output: dict 13 metrik yang sudah dibulatkan (mae, rmse, r2, mdape, within_20, dst.).\n"
     '    """\n'),
    ("def metrik_kuantil(y_true, pred_q10, pred_q90):\n",
     "def metrik_kuantil(y_true, pred_q10, pred_q90):\n"
     '    """\n'
     "    Tujuan: menghitung cakupan, lebar rentang, dan pinball loss untuk interval q10-q90.\n"
     "    Input: nilai asli, prediksi q10, prediksi q90.\n"
     '    Output: dict cakupan_90 (%), lebar_rentang_usd, pinball_q10, pinball_q90.\n'
     "    Catatan: bila q10 > q90 keduanya ditukar dulu agar lebar tidak negatif.\n"
     '    """\n'),
    ("AMBANG_CAKUPAN = 5.0\nhasil_kalibrasi = {}\n",
     "# [PROTOKOL \u00a72.6] keputusan kalibrasi (Bab 3 langkah 5) hanya dari set kalibrasi, ambang 5 poin dari 80%.\n"
     "# Di luar ambang: penyesuaian ekor kuantil per model (delta_q10 = kuantil 0.10 dari y-q10, delta_q90 sebaliknya).\n"
     "AMBANG_CAKUPAN = 5.0\nhasil_kalibrasi = {}\n"),
    ("def interval_terkalibrasi(nama, q10, q90):\n",
     "def interval_terkalibrasi(nama, q10, q90):\n"
     '    """\n'
     "    Tujuan: menerapkan delta kalibrasi ke prediksi q10/q90 bila keputusan model = terapkan.\n"
     "    Input: nama model, array q10, array q90.\n"
     "    Output: tuple (q10, q90) terkalibrasi atau mentah apa adanya.\n"
     '    """\n'),
]

# In[10] evaluasi uji
ANN[10] = [
    ("hasil_test = {}\n",
     "# [PROTOKOL \u00a72.7] satu pass evaluasi di test; regresi 13 metrik, kuantil mentah + terkalibrasi; RF mean-only.\n"
     "hasil_test = {}\n"),
    ('for nama in NAMA_TUNING:\n    pred = model_final[nama]["mean"].predict(X_test)\n',
     "    # Output: tabel RMSE/MAE/R2/cakupan/lebar per model (JSON evaluasi_test).\n"
     'for nama in NAMA_TUNING:\n    pred = model_final[nama]["mean"].predict(X_test)\n'),
]

# In[11] SQL CIS
ANN[11] = [
    (r'jalur_cis = str(cfg.DATA_CIS).replace("\\", "/")' + "\n",
     "# [PROTOKOL \u00a72.2] CIS hanya validasi eksternal; batas $100-$95.000 dari ETL cis_clean_v2 (perbaikan B6).\n"
     r'jalur_cis = str(cfg.DATA_CIS).replace("\\", "/")' + "\n"),
    ("ORDER_DEDUP = (\n",
     "# Urutan total-order untuk dedup; dipakai hitungan tahap dan data sehingga hasil selalu sama.\n"
     "ORDER_DEDUP = (\n"),
    ('if "isNew" in KEPALA:\n    sql_hitung = ',
     "# Query hitung bertahap (gate G2): mentah -> isNew false -> tanpa VIN campuran -> filter harga -> dedup.\n"
     'if "isNew" in KEPALA:\n    sql_hitung = '),
    ('print(\n    f"CIS rantai: mentah',
     "# Output: lima tahap hitungan CIS + jumlah VIN campuran (JSON protokol.langkah_cis);\n"
     "# target 5.695.015 -> 3.738.202 -> 3.580.570 -> 2.898.767 -> 850.080.\n"
     'print(\n    f"CIS rantai: mentah'),
    ('n_cis_mentah = langkah_cis["cis_mentah"]\n',
     "# Jumlah baris mentah diambil dari query tahap agar tidak membaca file dua kali.\n"
     'n_cis_mentah = langkah_cis["cis_mentah"]\n'),
    ("KEPALA = set(pd.read_csv(cfg.DATA_CIS, nrows=0).columns)\n",
     "# Baca kepala kolom dulu; PETA_KOLOM menyesuaikan nama kolom antar versi file CIS.\n"
     "KEPALA = set(pd.read_csv(cfg.DATA_CIS, nrows=0).columns)\n"),
    ('print(f"CIS terpilih: {len(cis_raw):,} baris ({time.time() - t0:.0f} detik)")',
     "# Output: baris CIS terpilih (850.080 tepat pada file referensi).\n"
     'print(f"CIS terpilih: {len(cis_raw):,} baris ({time.time() - t0:.0f} detik)")'),
]

# In[12] pemetaan CIS
ANN[12] = [
    ("def petakan_transmisi(val):\n",
     "def petakan_transmisi(val):\n"
     '    """\n'
     "    Tujuan: memetakan teks transmisi CIS ke kamus Craigslist.\n"
     "    Input: satu nilai transmisi mentah.\n"
     '    Output: "manual", "automatic", atau "other".\n'
     '    """\n'),
    ("def petakan_fuel(val):\n",
     "def petakan_fuel(val):\n"
     '    """\n'
     "    Tujuan: memetakan bahan bakar CIS ke kamus Craigslist.\n"
     "    Input: satu nilai bahan bakar mentah.\n"
     '    Output: "gas", "diesel", "electric", "hybrid", atau "other".\n'
     '    """\n'),
    ("def petakan_tipe(val):\n",
     "def petakan_tipe(val):\n"
     '    """\n'
     "    Tujuan: memetakan body_class CIS ke kategori type Craigslist.\n"
     "    Input: satu nilai body class mentah.\n"
     '    Output: "suv", "sedan", "truck", dst., atau "other".\n'
     '    """\n'),
    ("def petakan_silinder(val):\n",
     "def petakan_silinder(val):\n"
     '    """\n'
     "    Tujuan: memetakan jumlah silinder ke label kategori Craigslist.\n"
     "    Input: satu nilai silinder (angka atau teks).\n"
     '    Output: "4 cylinders" dst., atau "other".\n'
     '    """\n'),
    ("def petakan_drive(val):\n",
     "def petakan_drive(val):\n"
     '    """\n'
     "    Tujuan: memetakan penggerak CIS ke kamus Craigslist.\n"
     "    Input: satu nilai drive mentah.\n"
     '    Output: "4wd", "fwd", "rwd", atau "other".\n'
     '    """\n'),
    ("def petakan_warna(val):\n",
     "def petakan_warna(val):\n"
     '    """\n'
     "    Tujuan: memetakan warna CIS ke daftar pendek warna Craigslist.\n"
     "    Input: satu nilai warna mentah.\n"
     '    Output: warna daftar pendek, "grey" untuk gray, atau "unknown".\n'
     '    """\n'),
    ("cis = pd.DataFrame(\n",
     "# Susun frame CIS dengan nama kolom Craigslist; mileage <= 0 dianggap hilang lalu terimputasi median fit.\n"
     "cis = pd.DataFrame(\n"),
    ('print(\n    f"CIS bersih:',
     "# Output: CIS bersih 850.080 baris (batas $100-$95.000 diterapkan di SQL sebelum dedup).\n"
     'print(\n    f"CIS bersih:'),
    ("X_cis_df = susun_fitur(cis, medians)\n",
     "# [PROTOKOL \u00a72.4] CIS memakai artefak encoding yang sama; tidak ada statistik dihitung dari CIS.\n"
     "X_cis_df = susun_fitur(cis, medians)\n"),
    ('print(f"matriks CIS: {X_cis.shape}")',
     "# Output: matriks CIS (850.080 x 77 pada run ini).\n"
     'print(f"matriks CIS: {X_cis.shape}")'),
]

# In[13] evaluasi CIS
ANN[13] = [
    ("hasil_cis = {}\n",
     "# [PROTOKOL \u00a73.2] satu pass dengan model terkunci; tanpa latih ulang dan tanpa ubah parameter.\n"
     "hasil_cis = {}\n"),
    ('for nama in NAMA_TUNING:\n    pred = model_final[nama]["mean"].predict(X_cis)\n',
     "    # Output: metrik CIS per model, kuantil mentah + terkalibrasi (JSON evaluasi_cis).\n"
     'for nama in NAMA_TUNING:\n    pred = model_final[nama]["mean"].predict(X_cis)\n'),
]

# In[14] Carsome
ANN[14] = [
    ("MIN_COUNT_VOCAB = 30\n",
     "# [PROTOKOL \u00a74.6] kandidat model Carsome harus punya >= 30 baris di data latih (aturan tahap7).\n"
     "MIN_COUNT_VOCAB = 30\n"),
    ("def parse_km_indonesia(nilai):\n",
     "def parse_km_indonesia(nilai):\n"
     '    """\n'
     "    Tujuan: mengubah mileage (km) bertitik ribuan menjadi kilometer numerik.\n"
     "    Input: satu nilai kolom 'mileage (km)' sebagai string.\n"
     "    Output: float kilometer atau None bila tidak terbaca.\n"
     '    """\n'),
    ("def normalisasi_nama_merek(teks):\n",
     "def normalisasi_nama_merek(teks):\n"
     '    """\n'
     "    Tujuan: menyeragamkan teks merek/nama mobil (huruf kecil, spasi rapat).\n"
     "    Input: satu teks nama.\n"
     "    Output: string ternormalisasi.\n"
     '    """\n'),
    ("def ekstrak_model_dasar(brand, car_name, vocab_ge30):\n",
     "def ekstrak_model_dasar(brand, car_name, vocab_ge30):\n"
     '    """\n'
     "    Tujuan: mencocokkan nama mobil Carsome ke kosakata brand_model data latih.\n"
     "    Input: merek, nama mobil mentah, set kosakata brand_model dengan frekuensi >= 30.\n"
     "    Output: tuple (token model terpetakan atau None, kunci brand_model).\n"
     "    Catatan: kandidat 2 token (spasi/hubung) lalu 1 token, persis seperti tahap7.\n"
     '    """\n'),
    ("def paket_metrik_carsome(yt_rp, yp_rp, q10_rp=None, q90_rp=None, q10c_rp=None, q90c_rp=None):\n",
     "def paket_metrik_carsome(yt_rp, yp_rp, q10_rp=None, q90_rp=None, q10c_rp=None, q90c_rp=None):\n"
     '    """\n'
     "    Tujuan: menghitung paket metrik lintas pasar dalam Rupiah.\n"
     "    Input: harga aktual Rp, prediksi Rp, serta interval q10/q90 mentah dan terkalibrasi.\n"
     "    Output: dict n, median_rasio, bias_rata_rata_rp, mdape_pct, within_20_pct, dan cakupan bila interval ada.\n"
     '    """\n'),
    ("df_car_raw = pd.read_csv(cfg.DATA_CARSOME, dtype={\"mileage (km)\": str})\n",
     "# Muat 609 listing Carsome; mileage dibaca sebagai string agar titik ribuan tidak salah parse.\n"
     "df_car_raw = pd.read_csv(cfg.DATA_CARSOME, dtype={\"mileage (km)\": str})\n"),
    ("vocab_ge30 = {\n",
     "# Kosakata brand_model dari artefak fit run ini (frekuensi x n_fit >= 30), bukan dari pipeline lama.\n"
     "vocab_ge30 = {\n"),
    ("aktual_rp = df_mapped[\"price_rp\"].to_numpy(dtype=np.float64)\n",
     "# [PROTOKOL \u00a74.6] dua varian: A apa adanya, B tahun +3 (2026 - 2023); km -> mil, metrik Rp @ 16.000/USD.\n"
     "aktual_rp = df_mapped[\"price_rp\"].to_numpy(dtype=np.float64)\n"),
    ("if n_mapped < 30:\n    raise RuntimeError(",
     "# Baris terpetakan < 30 membuat uji lintas pasar tidak berarti; hentikan dengan pesan jelas.\n"
     "if n_mapped < 30:\n    raise RuntimeError("),
    ('print(\n    f"Carsome: total {total_car}',
     "# Output: cakupan pemetaan (609 -> 60 terpetakan, 9,85% pada run ini; JSON evaluasi_carsome).\n"
     'print(\n    f"Carsome: total {total_car}'),
]

# In[15] hasil akhir
ANN[15] = [
    ("rata_latih = float(np.mean(y_fit))\n",
     "# [PROTOKOL \u00a73.1] baseline rata-rata harga fit model, dievaluasi di test dan CIS.\n"
     "rata_latih = float(np.mean(y_fit))\n"),
    ("analisis_fitur = {}\n",
     "# Pangsa importance 10 fitur teratas per model (gain XGBoost/LightGBM, prediction-values change CatBoost,\n"
     "# impurity RandomForest).\n"
     "analisis_fitur = {}\n"),
    ("pita_harga = [\n",
     "# Segmen test: 5 pita harga dan 5 pita tahun, masing-masing dengan MAE dan MdAPE.\n"
     "pita_harga = [\n"),
    ("def label_tahun(y):\n",
     "def label_tahun(y):\n"
     '    """\n'
     "    Tujuan: mengelompokkan tahun model ke pita analisis segmen.\n"
     "    Input: satu tahun (bisa NaN).\n"
     '    Output: "<=2009", "2010-2015", "2016-2026", ">2026", atau "tanpa tahun".\n'
     '    """\n'),
    ("baris_tabel = []\n",
     "# Satu baris ringkasan per model untuk tabel akhir: test + cakupan mentah/terkalibrasi + kolom CIS.\n"
     "baris_tabel = []\n"),
    ("payload = {\n",
     "# [PROTOKOL \u00a73.1-\u00a74.6] seluruh angka laporan direkam di sini; meta + waktu run = perbaikan B8.\n"
     "payload = {\n"),
    ('print(f"\\nTersimpan: {tujuan_json}")',
     "# Output: hasil/hasil_final.json (mode full) atau hasil/hasil_ablation_shared.json (mode\n"
     "# shared): meta, protokol+langkah, tuning, kalibrasi, test, CIS, Carsome, baseline,\n"
     "# analisis, tabel akhir).\n"
     'print(f"\\nTersimpan: {tujuan_json}")'),
]

def apply_ann(idx, code):
    for old, new in ANN[idx]:
        n = code.count(old)
        assert n == 1, "sel %d: anchor %r ditemukan %d kali" % (idx, old[:70], n)
        code = code.replace(old, new, 1)
    return code

cells_code = [apply_ann(i + 1, c) for i, c in enumerate(cells_code)]

# --- 3. markdown bagian (template Bahasa Indonesia) ---
MD = {
1: """## 1. Persiapan (Setup)

**Tujuan:** memuat `config.py`, menyetel seed, dan mencatat waktu mulai agar seluruh run memakai protokol yang sama.
**Input:** file `config.py`.
**Output:** konstanta `SEED`, `TAHUN_REFERENSI`, `t_mulai`; cetakan ringkasan protokol.
**Protokol terkait:** LAPORAN_AKHIR.md \u00a72.5 (seed 42, 8 trial, early stopping 50, maks 1.500 pohon).""",
2: """## 2. Muat Data

**Tujuan:** membaca hanya kolom Craigslist yang dipakai protokol.
**Input:** `dataset/vehicles2.csv` (snapshot Bab 3, 426.880 baris; lokasi dari `config.py`).
**Output:** DataFrame mentah `df_mentah` (426.880 baris). `dataset/vehicles.csv` (295.451 baris) adalah snapshot berbeda dan sengaja tidak dipakai.
**Protokol terkait:** LAPORAN_AKHIR.md \u00a72.1.""",
3: """## 3. Pembersihan (protokol Bab 3)

**Tujuan:** menjalankan rantai tetap Bab 3: buang new/salvage (424.974), lantai $100 (388.998), kap p99.9 pasca-kondisi $119.991,11 (388.573), dedup dua cabang (223.052), tanpa filter tahun atau odometer.
**Input:** `df_mentah`.
**Output:** DataFrame bersih `df` (223.052 baris) plus dict `langkah_bersih` dan nilai p99.9 di JSON `protokol.langkah_bersih`.
**Protokol terkait:** LAPORAN_AKHIR.md \u00a72.2 (gate G1).""",
4: """## 4. Split, Validasi, Kalibrasi, dan Kap Harga

**Tujuan:** mempartisi per grup VIN tanpa kebocoran: GroupKFold 5 fold, fold ke-3 sebagai uji terkunci (latih 178.273 / uji 44.565 / total 222.838), 10% sisi latih sebagai validasi (17.692), 20% grup fit sebagai set kalibrasi (31.192), lalu kap p99.9 sisi latih $95.000 dipasang ke fit, val, dan test.
**Input:** `df`, `cfg.UJI_FOLD`, `cfg.VAL_SIZE`, `cfg.KALIBRASI_RATIO`, `cfg.HARGA_PERSENTIL`.
**Output:** `df_fit` (129.389 model + 31.192 kalibrasi), `df_val` (17.692), `df_test` (44.565), `batas_atas` ($95.000,00); angka di JSON `protokol.jumlah_baris`.
**Protokol terkait:** LAPORAN_AKHIR.md \u00a72.3 dan \u00a72.6 (gate G1).""",
5: """## 5. Fitur: satu matriks bersama

**Tujuan:** membangun 77 kolom fitur identik untuk semua model tanpa kebocoran (imputasi dan encoding hanya dari data fit model).
**Input:** `df_fit`/`df_val`/`df_test`/`df_kalibrasi`, median dari fit, `grup_fit`.
**Output:** matriks `X_fit`/`X_kal`/`X_val`/`X_test` (n x 77) dan dict `artifacts`.
**Protokol terkait:** LAPORAN_AKHIR.md \u00a72.4 (perbaikan B3).""",
6: """## 6. Tuning: 8 trial acak per algoritma

**Tujuan:** memberi anggaran hyperparameter yang sama persis untuk empat model (CatBoost, XGBoost, LightGBM, RandomForest); pemenang = val RMSE terendah.
**Input:** `RUANG_PARAMETER`, `X_fit`/`y_fit`, `X_val`/`y_val`, seed 42.
**Output:** `hasil_tuning`, `parameter_terbaik`, `model_terbaik` (tersimpan di JSON `tuning`).
**Protokol terkait:** LAPORAN_AKHIR.md \u00a72.5 (perbaikan B2; RF baseline baru).""",
7: """## 7. Model final: mean + q10 + q90

**Tujuan:** memakai ulang pemenang tuning sebagai model mean dan melatih model rentang q10/q90 untuk tiga boosting; RF hanya mean.
**Input:** `model_terbaik`, `parameter_terbaik`, `cfg.QUANTILE` (0.10 dan 0.90).
**Output:** dict `model_final` berisi `mean` (semua model) plus `q10`/`q90` (boosting).
**Protokol terkait:** LAPORAN_AKHIR.md \u00a72.6 (perbaikan B4).""",
8: """## 8. Set Kalibrasi: cakupan dan keputusan

**Tujuan:** menilai interval q10/q90 pada set kalibrasi yang tidak pernah dipakai melatih; di luar ambang 5 poin dari 80% dicatat penyesuaian ekor kuantil (delta_q10/delta_q90) yang dipakai di seluruh laporan. Aturan 80% dengan pita 5 poin yang sama dipakai untuk ketiga model boosting (satu kode, satu konstanta); RandomForest hanya mean sehingga tidak punya entri kalibrasi.
**Input:** `model_final`, `X_kal`, `y_kal`.
**Output:** `hasil_kalibrasi` di JSON `evaluasi_kalibrasi` (cakupan, deviasi, keputusan, delta, lebar sebelum/sesudah per model); fungsi `interval_terkalibrasi`.
**Protokol terkait:** LAPORAN_AKHIR.md \u00a72.6 (Bab 3 langkah 5; keputusan tidak memakai test).""",
9: """## 9. Evaluasi uji

**Tujuan:** mengevaluasi model terkunci sekali di partisi test: regresi, cakupan mentah, dan cakupan terkalibrasi.
**Input:** `model_final`, `X_test`, `y_test`.
**Output:** `hasil_test` (13 metrik regresi + metrik kuantil mentah/terkalibrasi) di JSON `evaluasi_test`.
**Protokol terkait:** LAPORAN_AKHIR.md \u00a72.7 dan \u00a73.1.""",
10: """## 10. Validasi eksternal CIS

**Tujuan:** mengevaluasi model terkunci pada 850.080 baris data dealer tanpa latih ulang, dengan hitungan tahap ETL (5.695.015 -> 3.738.202 -> 3.580.570 -> 2.898.767 -> 850.080) sebagai bukti silang gate G2.
**Input:** `dataset/CIS_Automotive_Kaggle_Sample.csv`, artefak encoding yang sama.
**Output:** `hasil_cis` di JSON `evaluasi_cis`, `langkah_cis` di JSON `protokol.langkah_cis`, matriks CIS (850.080 x 77).
**Protokol terkait:** LAPORAN_AKHIR.md \u00a72.1, \u00a72.2, dan \u00a73.2 (perbaikan B6; gate G2).""",
11: """## 11. Uji lintas pasar (Carsome)

**Tujuan:** menguji model terkunci pada 609 listing Indonesia (Carsome) dengan dua varian tahun (A apa adanya, B +3 tahun), km -> mil, dan metrik Rupiah kurs tetap 16.000/USD.
**Input:** `dataset/used_car.csv`, artefak fit run ini, `cfg.USD_TO_IDR`, `cfg.MILE_TO_KM`.
**Output:** `evaluasi_carsome` di JSON: cakupan pemetaan (60 terpetakan / 9,85%) dan metrik per model per varian, termasuk cakupan q10-q90 ketiga boosting.
**Protokol terkait:** LAPORAN_AKHIR.md \u00a74.6 (gate G5; aturan tahap7).""",
12: """## 12. Hasil akhir

**Tujuan:** menyimpan seluruh angka laporan dalam satu file JSON yang bisa direproduksi.
**Input:** `hasil_test`, `hasil_cis`, `hasil_kalibrasi`, `evaluasi_carsome`, baseline, analisis fitur dan segmen.
**Output:** `hasil/hasil_final.json` (mode `full`) atau `hasil/hasil_ablation_shared.json` (mode `shared`) dan tabel akhir di stdout.
**Protokol terkait:** LAPORAN_AKHIR.md \u00a73.1-\u00a74.6 (perbaikan B8).""",
}

def to_src(text):
    lines = text.split("\n")
    return [l + "\n" for l in lines[:-1]] + ([lines[-1]] if lines[-1] else [])

def mk(cell_type, text, cid):
    c = {"cell_type": cell_type, "metadata": {}, "source": to_src(text), "id": cid}
    if cell_type == "code":
        c["outputs"] = []
        c["execution_count"] = None
    return c

# --- 4. rakit notebook: sel judul + In[1] + pasangan (md_i, kode) ---
def nid():
    return uuid.uuid4().hex[:8]

# sel judul diregenerasi dari header skrip
header_lines = []
for line in py_text.splitlines()[:20]:
    if line.startswith("# In["):
        break
    if line.startswith("# "):
        header_lines.append(line[2:])
    elif line == "#":
        header_lines.append("")
judul = "\n".join(header_lines).strip()

new_cells = [mk("markdown", judul, nid())]
new_cells.append(mk("code", cells_code[0], nid()))          # In[1] impor
for i in range(1, 10):                                       # md_1..md_9 + kode In[2]..In[10]
    new_cells.append(mk("markdown", MD[i], nid()))
    new_cells.append(mk("code", cells_code[i], nid()))
new_cells.append(mk("code", cells_code[10], nid()))          # In[11] SQL CIS
new_cells.append(mk("code", cells_code[11], nid()))          # In[12] pemetaan CIS
new_cells.append(mk("markdown", MD[10], nid()))              # md_10 CIS
new_cells.append(mk("code", cells_code[12], nid()))          # In[13] evaluasi CIS
new_cells.append(mk("markdown", MD[11], nid()))              # md_11 Carsome
new_cells.append(mk("code", cells_code[13], nid()))          # In[14] Carsome
new_cells.append(mk("markdown", MD[12], nid()))              # md_12 hasil akhir
new_cells.append(mk("code", cells_code[14], nid()))          # In[15] hasil akhir
assert len(new_cells) == 28, len(new_cells)

old_nb["cells"] = new_cells
json.dump(old_nb, open(NB, "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# --- 5. verifikasi Bagian D ---
nb = json.load(open(NB, encoding="utf-8"))
code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
md_cells = [c for c in nb["cells"] if c["cell_type"] == "markdown"]
errs = []
for i, c in enumerate(code_cells):
    src = "".join(c["source"])
    try:
        tree = ast.parse(src)
    except SyntaxError as e:
        errs.append("sintaks sel kode #%d: %s" % (i, e))
        continue
    if not any(l.strip().startswith("#") for l in src.splitlines()):
        errs.append("sel kode #%d tanpa komentar" % i)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            ds = ast.get_docstring(node)
            if not ds or "Tujuan:" not in ds:
                errs.append("fungsi %s tanpa docstring Tujuan" % node.name)
n_prot = sum("[" in l and "PROTOKOL" in l for c in code_cells for l in "".join(c["source"]).splitlines())
n_out = sum(l.strip().startswith("# Output:") for c in code_cells for l in "".join(c["source"]).splitlines())
n_md_ok = sum("**Tujuan:**" in "".join(c["source"]) and "**Protokol terkait:**" in "".join(c["source"]) for c in md_cells if c["source"] and "".join(c["source"]).startswith("## "))
print("sel kode:", len(code_cells), "| sel markdown:", len(md_cells))
print("penanda PROTOKOL:", n_prot, "| penanda Output:", n_out)
print("markdown bagian lengkap:", n_md_ok, "/ 12")
print("masalah:", errs if errs else "tidak ada")
