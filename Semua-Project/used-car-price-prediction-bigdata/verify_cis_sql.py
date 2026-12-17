"""Probe independen untuk gate G2: menghitung VIN campuran isNew pada file CIS.

Mengulang hitungan tahap 1-2 pipeline CIS tanpa memakai kode
Latih_Model_Setara.py, sebagai bukti silang. Hasil disimpan ke
hasil/verify_cis_sql.txt.
"""

from datetime import datetime
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parent
CIS = ROOT / "dataset" / "CIS_Automotive_Kaggle_Sample.csv"
OUT = ROOT / "hasil" / "verify_cis_sql.txt"

jalur = str(CIS).replace("\\", "/")
sql = f"""
WITH dasar AS (
  SELECT vin, LOWER(CAST(isNew AS VARCHAR)) AS is_new
  FROM read_csv_auto('{jalur}')
),
vin_campuran AS (
  SELECT vin FROM dasar GROUP BY vin HAVING COUNT(DISTINCT is_new) > 1
)
SELECT (SELECT COUNT(*) FROM dasar) AS mentah,
       (SELECT COUNT(*) FROM vin_campuran) AS vin_campuran,
       (SELECT COUNT(*) FROM dasar WHERE vin IN (SELECT vin FROM vin_campuran)) AS baris_campuran,
       (SELECT COUNT(*) FROM dasar
         WHERE is_new = 'false' AND vin IN (SELECT vin FROM vin_campuran)) AS baris_campuran_isnew_false,
       (SELECT COUNT(*) FROM dasar WHERE is_new = 'false') AS isnew_false,
       (SELECT COUNT(*) FROM dasar WHERE is_new = 'true') AS isnew_true
"""

baris = duckdb.sql(sql).fetchall()[0]
teks = [
    f"waktu: {datetime.now().astimezone().isoformat(timespec='seconds')}",
    f"file: {CIS.name}",
    f"mentah: {int(baris[0]):,}",
    f"vin_campuran: {int(baris[1]):,}",
    f"baris_vin_campuran_semua_isnew: {int(baris[2]):,}",
    f"baris_vin_campuran_isnew_false: {int(baris[3]):,}",
    f"isnew_false: {int(baris[4]):,}",
    f"isnew_true: {int(baris[5]):,}",
    "catatan: isnew_false - baris_campuran_isnew_false = tahap tanpa VIN campuran",
]
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(teks) + "\n", encoding="utf-8")
print("\n".join(teks))
print(f"tersimpan: {OUT}")
