"""G3: membandingkan dua JSON hasil run, mengabaikan field waktu.

Pemakaian: python g3_diff.py [json_a] [json_b]
Tanpa argumen: runA vs script_run3 (bukti historis G3).
"""

import json
import sys
from pathlib import Path

ABAI = {"waktu_run", "durasi_total_detik", "durasi_detik"}
_default = Path(__file__).resolve().parent / "hasil"
A = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else _default / "hasil_final_runA.json"
B = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else _default / "hasil_final_script_run3.json"


def hitung_daun(v):
    if isinstance(v, dict):
        return sum(hitung_daun(x) for x in v.values())
    if isinstance(v, list):
        return sum(hitung_daun(x) for x in v)
    return 1


def bersih(v, jalur=""):
    if isinstance(v, dict):
        return {k: bersih(x, f"{jalur}.{k}") for k, x in v.items() if k not in ABAI}
    if isinstance(v, list):
        return [bersih(x, f"{jalur}[{i}]") for i, x in enumerate(v)]
    return v


def bandingkan(a, b, jalur="$"):
    selisih = []
    if type(a) is not type(b):
        return [f"{jalur}: tipe {type(a).__name__} != {type(b).__name__}"]
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a:
                selisih.append(f"{jalur}.{k}: hilang di A")
            elif k not in b:
                selisih.append(f"{jalur}.{k}: hilang di B")
            else:
                selisih.extend(bandingkan(a[k], b[k], f"{jalur}.{k}"))
    elif isinstance(a, list):
        if len(a) != len(b):
            selisih.append(f"{jalur}: panjang {len(a)} != {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                selisih.extend(bandingkan(x, y, f"{jalur}[{i}]"))
    elif a != b:
        selisih.append(f"{jalur}: {a!r} != {b!r}")
    return selisih


a = bersih(json.loads(A.read_text(encoding="utf-8")))
b = bersih(json.loads(B.read_text(encoding="utf-8")))
selisih = bandingkan(a, b)
print(f"A: {A.name} ({A.stat().st_size} bait)")
print(f"B: {B.name} ({B.stat().st_size} bait)")
print(f"bidang diabaikan: {sorted(ABAI)}")
print(f"daun dibandingkan: {hitung_daun(a)} (A) / {hitung_daun(b)} (B)")
if selisih:
    print(f"DIFFERENCES: {len(selisih)}")
    for s in selisih[:50]:
        print(" ", s)
    sys.exit(1)
print("IDENTIK: 0 selisih (perbandingan penuh seluruh daun JSON)")
