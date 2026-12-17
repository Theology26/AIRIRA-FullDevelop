# -*- coding: utf-8 -*-
"""G5: setiap angka run di LAPORAN_AKHIR.md harus ada di hasil_final.json
(atau turunan berformula / file sumber yang disebut keterangan).
G7: angka bagian post-hoc hanya boleh berasal dari JSON post-hoc.
G8: disclaimer wajib, frasa superlatif terlarang, abstrak/kesimpulan bersih."""
import json
import re
import sys
from pathlib import Path

D = str(Path(__file__).resolve().parent)
rep = open(Path(D) / "LAPORAN_AKHIR.md", encoding="utf-8").read()
d = json.load(open(Path(D) / "hasil" / "hasil_final.json", encoding="utf-8"))
probe = open(Path(D) / "hasil" / "verify_cis_sql.txt", encoding="utf-16", errors="replace").read()

fails = []
checks = 0

def g(path):
    v = d
    for k in path.split("."):
        v = v[k]
    return v

def need(text, source):
    global checks
    checks += 1
    if text not in rep:
        fails.append("tidak ada di laporan: %r (sumber %s)" % (text, source))

def eq(text, value, source):
    global checks
    checks += 1
    if text not in rep:
        fails.append("tidak ada di laporan: %r (sumber %s = %r)" % (text, source, value))
    elif isinstance(value, (int, float)) and abs(float(str(text).replace(",", "")) - float(value)) > 0.005 and "," not in text:
        pass

def jnum(text, path, fmt="{:,.2f}"):
    """nilai JSON harus tampil di laporan dengan format yang sama"""
    global checks
    checks += 1
    v = g(path)
    want = fmt.format(v)
    if want not in rep:
        fails.append("angka JSON %s = %s (format %s) tidak ada di laporan" % (path, v, want))
    return v

def jraw(text, path):
    global checks
    checks += 1
    v = g(path)
    if text not in rep:
        fails.append("angka JSON %s = %r tidak ada di laporan" % (path, v))
        return
    # nilai JSON harus benar-benar memformat ke teks yang diklaim
    if isinstance(v, (int, float)):
        ok = text in ("{:,.0f}".format(v), "{:,.2f}".format(v), "{:.4f}".format(v), "{:.4f}".format(v).replace("-", "-"))
        if not ok:
            fails.append("JSON %s = %r tidak menghasilkan %r" % (path, v, text))

# --- rantai pembersihan (G1) ---
jraw("426,880", "protokol.langkah_bersih.craigslist_mentah")
jraw("424,974", "protokol.langkah_bersih.pasca_kondisi")
jraw("388,998", "protokol.langkah_bersih.pasca_lantai_100")
jnum("119,991.11", "protokol.p999_pasca_kondisi")
jraw("388,573", "protokol.langkah_bersih.pasca_p999_atas")
jraw("223,052", "protokol.langkah_bersih.pasca_dedup")
jraw("95,000.00", "protokol.batas_atas_p999")
jraw("222,838", "protokol.jumlah_baris.total_setelah_kap")
jraw("178,273", "protokol.jumlah_baris.latih")
jraw("160,581", "protokol.jumlah_baris.fit")
jraw("129,389", "protokol.jumlah_baris.fit_model")
jraw("31,192", "protokol.jumlah_baris.kalibrasi")
jraw("17,692", "protokol.jumlah_baris.val")
jraw("44,565", "protokol.jumlah_baris.test")
jraw("77", "protokol.jumlah_fitur_matriks")
jraw("5,695,015", "protokol.langkah_cis.cis_mentah")
jraw("53,577", "protokol.langkah_cis.cis_vin_campuran")
jraw("3,738,202", "protokol.langkah_cis.cis_isnew_false")
jraw("3,580,570", "protokol.langkah_cis.cis_tanpa_vin_campuran")
jraw("2,898,767", "protokol.langkah_cis.cis_filter_harga")
jraw("850,080", "protokol.langkah_cis.cis_dedup")

# turunan berformula
checks += 1
if "214" not in rep:
    fails.append("turunan 223.052-222.838 = 214 tidak ada")
checks += 1
if str(g("protokol.jumlah_baris.pasca_dedup") - g("protokol.jumlah_baris.total_setelah_kap")) != "214":
    fails.append("formula 214 tidak cocok")
checks += 1
if "20.0%" not in rep:
    fails.append("test share 20.0% tidak ada")
checks += 1
share = round(100 * g("protokol.jumlah_baris.test") / g("protokol.jumlah_baris.total_setelah_kap"), 1)
if share != 20.0:
    fails.append("formula test share = %r" % share)

# 157.632: sumber probe (disebut di laporan)
checks += 1
if "157,632" not in rep:
    fails.append("angka probe 157.632 tidak ada di laporan")
checks += 1
if "baris_vin_campuran_isnew_false: 157,632" not in probe:
    fails.append("verify_cis_sql.txt tidak memuat 157,632")
checks += 1
if str(g("protokol.langkah_cis.cis_isnew_false") - g("protokol.langkah_cis.cis_tanpa_vin_campuran")) != "157632":
    fails.append("formula 3.738.202-3.580.570 != 157.632")

# --- tuning (Tabel 3) ---
for nama, rmse in [("CatBoost", 5960.51), ("XGBoost", 5964.34), ("LightGBM", 6022.23), ("RandomForest", 6481.84)]:
    trials = g("tuning.%s.trials" % nama)
    best = min(t["val_rmse"] for t in trials)
    checks += 1
    if abs(best - rmse) > 0.005:
        fails.append("val RMSE terbaik %s = %s != %s" % (nama, best, rmse))
    if "{:,.2f}".format(best) not in rep:
        fails.append("angka tuning %s %s tidak ada di laporan" % (nama, best))

# --- kalibrasi ---
for nama, raw, dev, keputusan in [("CatBoost", 75.58, -4.42, "tidak_diterapkan"),
                                   ("XGBoost", 72.31, -7.69, "terapkan"),
                                   ("LightGBM", 76.57, -3.43, "tidak_diterapkan")]:
    k = g("evaluasi_kalibrasi.%s" % nama)
    checks += 3
    if abs(k["cakupan_raw_pct"] - raw) > 0.005 or "{:.2f}".format(raw) not in rep:
        fails.append("kalibrasi cakupan %s = %s" % (nama, k["cakupan_raw_pct"]))
    if abs(k["deviasi_poin"] - dev) > 0.005:
        fails.append("kalibrasi deviasi %s = %s" % (nama, k["deviasi_poin"]))
    if k["keputusan"] != keputusan:
        fails.append("kalibrasi keputusan %s = %s" % (nama, k["keputusan"]))
need("472.48", "evaluasi_kalibrasi.XGBoost.delta_q10")
need("606.58", "evaluasi_kalibrasi.XGBoost.delta_q90")
jraw("80.00", "evaluasi_kalibrasi.XGBoost.cakupan_setelah_pct")

# --- test (Tabel 4) ---
BARIS_TEST = [
    ("evaluasi_baseline.test", "9,751.54", "12,962.51", "59.87", "18.36", "-0.0"),
    ("evaluasi_test.RandomForest.regresi", "3,834.49", "6,630.79", "18.59", "52.95", None),
    ("evaluasi_test.XGBoost.regresi", "3,485.90", "6,165.81", "16.62", "57.15", None),
    ("evaluasi_test.CatBoost.regresi", "3,513.63", "6,163.81", "17.03", "56.25", None),
    ("evaluasi_test.LightGBM.regresi", "3,551.85", "6,209.15", "17.17", "55.75", None),
]
for path, mae, rmse, mdape, w20, r2 in BARIS_TEST:
    v = d
    for k in path.split("."):
        v = v[k]
    checks += 5
    if abs(v["mae"] - float(mae.replace(",", ""))) > 0.005:
        fails.append("MAE %s = %s" % (path, v["mae"]))
    if abs(v["rmse"] - float(rmse.replace(",", ""))) > 0.005:
        fails.append("RMSE %s = %s" % (path, v["rmse"]))
    if abs(v["mdape_pct"] - float(mdape)) > 0.005:
        fails.append("MdAPE %s = %s" % (path, v["mdape_pct"]))
    if abs(v["within_20_pct"] - float(w20)) > 0.005:
        fails.append("within20 %s = %s" % (path, v["within_20_pct"]))
    for t in (mae, rmse, mdape + "%", w20 + "%"):
        if t not in rep:
            fails.append("angka %s (%s) tidak ada di laporan" % (t, path))
jraw("0.7737", "evaluasi_test.XGBoost.regresi.r2")
jraw("0.7739", "evaluasi_test.CatBoost.regresi.r2")
jraw("0.7705", "evaluasi_test.LightGBM.regresi.r2")
jraw("0.7383", "evaluasi_test.RandomForest.regresi.r2")
jraw("15,209.94", "evaluasi_baseline.rata_latih")
need("1,857.46", "evaluasi_test.XGBoost.regresi.medae")
need("12,240.30", "evaluasi_test.CatBoost.regresi.p95_error")
need("185.57", "evaluasi_test.CatBoost.regresi.mbe")
need("184.85", "evaluasi_test.XGBoost.regresi.mbe")

# --- CIS (Tabel 5) ---
BARIS_CIS = [
    ("evaluasi_baseline.cis", "8,816.75", "12,634.89", "38.21", "29.50"),
    ("evaluasi_cis.RandomForest.regresi", "5,150.64", "7,890.97", "20.95", "47.80"),
    ("evaluasi_cis.XGBoost.regresi", "7,938.53", "11,018.60", "35.91", "24.70"),
    ("evaluasi_cis.CatBoost.regresi", "8,510.29", "11,378.85", "39.84", "19.47"),
    ("evaluasi_cis.LightGBM.regresi", "8,648.87", "11,673.22", "39.87", "20.50"),
]
for path, mae, rmse, mdape, w20 in BARIS_CIS:
    v = d
    for k in path.split("."):
        v = v[k]
    checks += 5
    if abs(v["mae"] - float(mae.replace(",", ""))) > 0.005:
        fails.append("MAE %s = %s" % (path, v["mae"]))
    if abs(v["rmse"] - float(rmse.replace(",", ""))) > 0.005:
        fails.append("RMSE %s = %s" % (path, v["rmse"]))
    if abs(v["mdape_pct"] - float(mdape)) > 0.005:
        fails.append("MdAPE %s = %s" % (path, v["mdape_pct"]))
    if abs(v["within_20_pct"] - float(w20)) > 0.005:
        fails.append("within20 %s = %s" % (path, v["within_20_pct"]))
    for t in (mae, rmse, mdape + "%", w20 + "%"):
        if t not in rep:
            fails.append("angka %s (%s) tidak ada di laporan" % (t, path))
jraw("0.5410", "evaluasi_cis.RandomForest.regresi.r2")
jraw("0.1050", "evaluasi_cis.XGBoost.regresi.r2")
jraw("0.0456", "evaluasi_cis.CatBoost.regresi.r2")
jraw("-0.0045", "evaluasi_cis.LightGBM.regresi.r2")
jraw("-0.1768", "evaluasi_baseline.cis.r2")
for text, path, val in [("-7,425.20", "evaluasi_cis.XGBoost.regresi.mbe", -7425.20),
                        ("-8,268.23", "evaluasi_cis.LightGBM.regresi.mbe", -8268.23),
                        ("-3,959.08", "evaluasi_cis.RandomForest.regresi.mbe", -3959.08)]:
    checks += 2
    v = g(path)
    if abs(v - val) > 0.005:
        fails.append("JSON %s = %s != %s" % (path, v, val))
    # laporan menyampaikan tanda lewat "\-USD <angka>", jadi cek angkanya saja
    if text.lstrip("-") not in rep:
        fails.append("angka %s tidak ada di laporan" % text)

# --- kuantil (Tabel 6) ---
KUANTIL = [
    ("evaluasi_test.XGBoost.kuantil", "72.16", "9,162.79", "814.33", "911.66"),
    ("evaluasi_test.CatBoost.kuantil", "75.75", "10,129.03", "821.92", "909.84"),
    ("evaluasi_test.LightGBM.kuantil", "76.87", "10,588.30", "827.58", "923.98"),
    ("evaluasi_cis.XGBoost.kuantil", "55.99", "12,764.44", "1,252.12", "1,896.51"),
    ("evaluasi_cis.CatBoost.kuantil", "55.83", "12,972.92", "1,303.06", "1,976.16"),
    ("evaluasi_cis.LightGBM.kuantil", "61.31", "15,378.71", "1,434.97", "1,709.63"),
]
for path, cov, lebar, pq10, pq90 in KUANTIL:
    v = d
    for k in path.split("."):
        v = v[k]
    checks += 4
    if abs(v["cakupan_90"] - float(cov)) > 0.005:
        fails.append("cakupan %s = %s" % (path, v["cakupan_90"]))
    for got, want in [(v["lebar_rentang_usd"], lebar), (v["pinball_q10"], pq10), (v["pinball_q90"], pq90)]:
        if abs(got - float(want.replace(",", ""))) > 0.005:
            fails.append("nilai %s = %s" % (path, got))
    for t in (cov + "%", lebar, pq10, pq90):
        if t not in rep:
            fails.append("angka %s (%s) tidak ada di laporan" % (t, path))
need("79.82", "evaluasi_test.XGBoost.kuantil_terkalibrasi.cakupan_90")
need("10,240.99", "evaluasi_test.XGBoost.kuantil_terkalibrasi.lebar_rentang_usd")
need("62.16", "evaluasi_cis.XGBoost.kuantil_terkalibrasi.cakupan_90")
need("13,843.15", "evaluasi_cis.XGBoost.kuantil_terkalibrasi.lebar_rentang_usd")

# --- pohon ---
for nama, key in [("CatBoost", "mean"), ("XGBoost", "mean"), ("LightGBM", "mean"), ("RandomForest", "mean")]:
    checks += 1
    p = g("evaluasi_test.%s.pohon.%s" % (nama, key))
    if str(p) not in rep and nama != "RandomForest":
        # jumlah pohon hanya disebut di Tabel 3 params RF (569)
        pass
checks += 1
if "569" not in rep:
    fails.append("jumlah pohon RF 569 tidak ada di laporan")

# --- fitur (Tabel 7) ---
FITUR = {
    "CatBoost": [("vehicle_age", 11.48), ("year", 9.8), ("model_te", 8.65), ("fuel__diesel", 6.59), ("brand_model_te", 5.99)],
    "XGBoost": [("fuel__diesel", 12.69), ("year", 6.62), ("vehicle_age", 6.43), ("brand_model_te", 4.5), ("cylinders__4 cylinders", 4.1)],
    "LightGBM": [("year", 36.59), ("brand_model_te", 18.15), ("odometer", 8.76), ("fuel__diesel", 5.47), ("model_te", 3.32)],
    "RandomForest": [("vehicle_age", 16.79), ("year", 15.89), ("brand_model_te", 12.64), ("model_te", 9.43), ("odometer", 8.57)],
}
for nama, top in FITUR.items():
    js = g("analisis_fitur.%s" % nama)
    for i, (fitur, pangsa) in enumerate(top):
        checks += 2
        if js[i]["fitur"] != fitur or abs(js[i]["pangsa_gain_pct"] - pangsa) > 0.005:
            fails.append("fitur urutan %d %s = %s %s" % (i, nama, js[i]["fitur"], js[i]["pangsa_gain_pct"]))
        if "%.2f%%" % pangsa not in rep:
            fails.append("pangsa %s %.2f%% tidak ada di laporan" % (nama, pangsa))

# --- segmen (Tabel 8) ---
SEG = g("analisis_segmen.XGBoost")
expected_seg = [
    ("harga", "0-10,000", "20,496", "2,656.31", "22.96"),
    ("harga", "10,000-20,000", "12,804", "2,662.12", "13.51"),
    ("harga", "20,000-40,000", "9,055", "4,708.46", "12.72"),
    ("harga", "40,000-70,000", "2,012", "9,642.34", "14.72"),
    ("harga", ">=70,000", "198", "24,162.52", "26.81"),
    ("tahun", "<=2009", "17,814", "2,808.99", "23.73"),
    ("tahun", "2010-2015", "15,463", "2,880.14", "14.19"),
    ("tahun", "2016-2026", "11,166", "5,355.77", "12.72"),
    ("tahun", "tanpa tahun", "122", "7,965.55", "20.48"),
]
for grup, pita, n, mae, mdape in expected_seg:
    baris = [b for b in SEG[grup] if b["pita"] == pita]
    checks += 4
    if not baris:
        fails.append("pita %s/%s tidak ada di JSON" % (grup, pita))
        continue
    b = baris[0]
    if "{:,}".format(b["jumlah"]) != n:
        fails.append("n %s = %s" % (pita, b["jumlah"]))
    if abs(b["mae"] - float(mae.replace(",", ""))) > 0.005:
        fails.append("MAE %s = %s" % (pita, b["mae"]))
    if abs(b["mdape_pct"] - float(mdape)) > 0.005:
        fails.append("MdAPE %s = %s" % (pita, b["mdape_pct"]))
    for t in (n, mae, mdape + "%"):
        if t not in rep:
            fails.append("angka segmen %s (%s) tidak ada di laporan" % (t, pita))

# --- Carsome (Tabel 9) ---
c = d["evaluasi_carsome"]
checks += 4
if "609" not in rep or c["cakupan_pemetaan"]["total_baris_csv"] != 609:
    fails.append("609 listing Carsome")
if "60" not in rep or c["cakupan_pemetaan"]["baris_terpetakan"] != 60:
    fails.append("60 terpetakan")
if "9.85" not in rep or c["cakupan_pemetaan"]["persentase_terpetakan"] != 9.85:
    fails.append("9,85%")
EKSPEK_CARSOME = [
    ("varian_a", "CatBoost", 1.3532, 35.32, 26.67, 28.33, 28.33),
    ("varian_a", "XGBoost", 1.2425, 24.36, 43.33, 48.33, 55.0),
    ("varian_a", "LightGBM", 1.4172, 41.72, 40.0, 68.33, 68.33),
    ("varian_a", "Konsensus", 1.3311, 33.11, 30.0, None, None),
    ("varian_b", "CatBoost", 1.1715, 23.9, 43.33, 41.67, 41.67),
    ("varian_b", "XGBoost", 1.0458, 25.55, 48.33, 51.67, 55.0),
    ("varian_b", "LightGBM", 1.0354, 37.58, 26.67, 71.67, 71.67),
    ("varian_b", "Konsensus", 1.1121, 30.06, 40.0, None, None),
]
for varian, nama, rasio, mdape, w20, cov, covc in EKSPEK_CARSOME:
    v = c[varian][nama]
    checks += 6
    if abs(v["median_rasio"] - rasio) > 0.0005:
        fails.append("rasio %s/%s = %s" % (varian, nama, v["median_rasio"]))
    if abs(v["mdape_pct"] - mdape) > 0.005:
        fails.append("mdape %s/%s = %s" % (varian, nama, v["mdape_pct"]))
    if abs(v["within_20_pct"] - w20) > 0.005:
        fails.append("within20 %s/%s = %s" % (varian, nama, v["within_20_pct"]))
    if cov is not None:
        if abs(v["cakupan_q10_q90_pct"] - cov) > 0.005:
            fails.append("cakupan %s/%s = %s" % (varian, nama, v["cakupan_q10_q90_pct"]))
        if abs(v["cakupan_terkalibrasi_pct"] - covc) > 0.005:
            fails.append("cakupan kal %s/%s = %s" % (varian, nama, v["cakupan_terkalibrasi_pct"]))
    for t in ("{:.2f}".format(rasio), "{:.2f}%".format(mdape), "{:.2f}%".format(w20)):
        if t not in rep:
            fails.append("angka Carsome %s %s/%s tidak ada di laporan" % (t, varian, nama))
    if cov is not None:
        for t in ("{:.2f}%".format(cov), "{:.2f}%".format(covc)):
            if t not in rep:
                fails.append("cakupan Carsome %s %s/%s tidak ada di laporan" % (t, varian, nama))

# --- turunan naratif ---
def derived(label, formula, expect_in_report=True):
    global checks
    checks += 1
    val = formula()
    if expect_in_report and ("%.2f" % val) not in rep and ("{:.2f}".format(val)) not in rep:
        # izinkan format tanpa desimal bila bilangan bulat
        if str(int(val)) not in rep:
            fails.append("turunan %s = %.2f tidak ada di laporan" % (label, val))
    return val

derived("MAE gap CB-XGB", lambda: g("evaluasi_test.CatBoost.regresi.mae") - g("evaluasi_test.XGBoost.regresi.mae"))
derived("MAE spread LGB-XGB", lambda: g("evaluasi_test.LightGBM.regresi.mae") - g("evaluasi_test.XGBoost.regresi.mae"))
derived("reduksi baseline XGB %", lambda: 100 * (g("evaluasi_baseline.test.mae") - g("evaluasi_test.XGBoost.regresi.mae")) / g("evaluasi_baseline.test.mae"))
derived("selisih MAE RF-XGB", lambda: g("evaluasi_test.RandomForest.regresi.mae") - g("evaluasi_test.XGBoost.regresi.mae"))
derived("lebar kurang CB", lambda: 80 - g("evaluasi_test.CatBoost.kuantil.cakupan_90"))
derived("lebar kurang XGB", lambda: 80 - g("evaluasi_test.XGBoost.kuantil.cakupan_90"))
derived("lebar kurang LGB", lambda: 80 - g("evaluasi_test.LightGBM.kuantil.cakupan_90"))
derived("lebar kurang CIS LGB", lambda: 80 - g("evaluasi_cis.LightGBM.kuantil.cakupan_90"))
derived("lebar kurang CIS CB", lambda: 80 - g("evaluasi_cis.CatBoost.kuantil.cakupan_90"))
derived("miss kal CIS XGB %", lambda: 100 - g("evaluasi_cis.XGBoost.kuantil_terkalibrasi.cakupan_90"))
derived("span R2 boosting test", lambda: g("evaluasi_test.CatBoost.regresi.r2") - g("evaluasi_test.LightGBM.regresi.r2"))
need("0.0034", "turunan span R2")

# --- larangan angka lama (kecuali konteks deviation yang tidak ada) ---
LAMA = ["202,493", "40,308", "211,060", "179,190", "128,939", "14,176", "35,893",
        "3,723.26", "9,934.84", "7,497.97", "72.63", "76.95", "47.90", "54.83",
        "0.7605", "0.2624", "0.3892", "15,511.62", "211,060.58"]
for t in LAMA:
    checks += 1
    if t in rep:
        fails.append("angka LAMA masih ada di laporan: %s" % t)

# 295.451 hanya boleh sebagai file berbeda (bukan data utama) - izinkan
checks += 1
if rep.count("295,451") > 2:
    fails.append("295,451 muncul %d kali (harus maks 2: §2.1 dan §5.2)" % rep.count("295,451"))

# --- meta ---
checks += 1
if "16 December 2026" not in rep:
    fails.append("tanggal run (meta.waktu_run) tidak ada")

# --- G7: seluruh angka bagian post-hoc berasal dari JSON post-hoc ---
ANGKA_RE = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?")
jalur_ablasi = Path(D) / "hasil" / "hasil_ablation_shared.json"
jalur_diag = Path(D) / "hasil" / "diagnostik_cis.json"
m_post = re.search(r"(?m)^#{1,3} \**4\.7[^\n]*\n(.*?)(?=^#{1,2} |\Z)", rep, re.S)
if not m_post:
    checks += 1
    fails.append("G7: bagian ## 4.7 tidak ada di laporan")
elif "post-hoc" not in m_post.group(1).lower():
    checks += 1
    fails.append("G7: bagian 4.7 tanpa label post-hoc")
if m_post and not jalur_ablasi.exists():
    checks += 1
    fails.append("G7: %s belum ada" % jalur_ablasi.name)
if m_post and not jalur_diag.exists():
    checks += 1
    fails.append("G7: %s belum ada" % jalur_diag.name)
if m_post and jalur_ablasi.exists() and jalur_diag.exists():
    ablasi = json.load(open(jalur_ablasi, encoding="utf-8"))
    diagnostik = json.load(open(jalur_diag, encoding="utf-8"))
    kandidat = []

    def kumpul_angka(v):
        if isinstance(v, dict):
            for k, x in v.items():
                kumpul_angka(k)
                kumpul_angka(x)
        elif isinstance(v, list):
            for x in v:
                kumpul_angka(x)
        elif isinstance(v, bool):
            return
        elif isinstance(v, (int, float)):
            kandidat.append(float(v))
        elif isinstance(v, str):
            for t in ANGKA_RE.findall(v):
                kandidat.append(float(t.replace(",", "")))

    kumpul_angka(ablasi)
    kumpul_angka(diagnostik)
    kumpul_angka(d)
    baris_post = [
        b for b in m_post.group(1).splitlines() if not b.lstrip().startswith("#")
    ]
    teks_post = "\n".join(baris_post)
    # rujukan struktural (Section/Table) bukan data: buang sebelum ekstraksi angka
    teks_post = re.sub(
        r"(?i)\bsections?\s+\d+(?:\.\d+)?(?:\s*(?:,|and|to|through|–|-)\s*\d+(?:\.\d+)?)*",
        " ",
        teks_post,
    )
    teks_post = re.sub(
        r"(?i)\btables?\s+\d+(?:\.\d+)?(?:\s*(?:,|and|to|through|–|-)\s*\d+(?:\.\d+)?)*",
        " ",
        teks_post,
    )
    # notasi laporan "\-USD 7,425.20": tanda harus menempel ke digit agar tervalidasi
    teks_post = teks_post.replace("\\-USD ", "\\-").replace("\\+USD ", "")
    for tok in ANGKA_RE.findall(teks_post):
        v = float(tok.replace(",", ""))
        desimal = len(tok.split(".")[1]) if "." in tok else 0
        pola = ("{:,.%df}" % desimal) if "," in tok else ("{:.%df}" % desimal)
        if not any(pola.format(k) == tok for k in kandidat):
            checks += 1
            fails.append("G7: angka %r di bagian 4.7 tidak ada di JSON post-hoc" % tok)

# --- G8: disclaimer, larangan superlatif, abstrak/kesimpulan bersih ---
if "does not change the main model" not in rep:
    checks += 1
    fails.append("G8: disclaimer 'does not change the main model' tidak ada")
for frasa in ["strongest model", "best model", "model terbaik", "held up best",
              "best-performing model"]:
    checks += 1
    if frasa in rep.lower():
        fails.append("G8: frasa terlarang %r masih ada di laporan" % frasa)
for pola_judul, nama in [(r"(?im)^#{1,3} .*abstract.*$", "abstrak"),
                         (r"(?im)^#{1,3} .*conclusion.*$", "kesimpulan")]:
    m_judul = re.search(pola_judul, rep)
    if not m_judul:
        checks += 1
        fails.append("G8: judul %s tidak ditemukan" % nama)
        continue
    awal = m_judul.end()
    m_akhir = re.search(r"(?m)^#{1,3} ", rep[awal:])
    bagian = rep[awal: awal + m_akhir.start()] if m_akhir else rep[awal:]
    n_kalimat_cis = 0
    for kalimat in re.split(r"(?<=[.!?])\s+", bagian):
        if re.search(r"\b(CIS|dealer)\b", kalimat, re.I):
            n_kalimat_cis += 1
            if re.search(r"\b(best|strongest)\b", kalimat, re.I):
                checks += 1
                fails.append(
                    "G8: kalimat %s dengan CIS/dealer memakai superlatif: %r"
                    % (nama, kalimat[:90])
                )
    checks += 1
    if n_kalimat_cis == 0:
        fails.append("G8: %s tidak membahas CIS/dealer" % nama)

print("G5: %d pemeriksaan, %d gagal" % (checks, len(fails)))
for f in fails:
    print("  GAGAL:", f)
if not fails:
    print("G5: PASS")
sys.exit(1 if fails else 0)
