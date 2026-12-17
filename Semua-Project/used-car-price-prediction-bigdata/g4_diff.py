# -*- coding: utf-8 -*-
"""G4: bandingkan hasil_final.json produksi notebook vs produksi skrip,
mengabaikan field waktu yang boleh berbeda antar run."""
import json
import sys

ABAI = {"waktu_run", "durasi_total_detik", "durasi_detik"}

def bersih(v):
    if isinstance(v, dict):
        return {k: bersih(x) for k, x in v.items() if k not in ABAI}
    if isinstance(v, list):
        return [bersih(x) for x in v]
    return v

def hitung_daun(v):
    if isinstance(v, dict):
        return sum(hitung_daun(x) for x in v.values())
    if isinstance(v, list):
        return sum(hitung_daun(x) for x in v)
    return 1

a = json.load(open(sys.argv[1], encoding="utf-8"))
b = json.load(open(sys.argv[2], encoding="utf-8"))
print("A:", sys.argv[1])
print("B:", sys.argv[2])
print("bidang diabaikan:", sorted(ABAI))
a, b = bersih(a), bersih(b)
print("daun dibandingkan:", hitung_daun(a), "(A) /", hitung_daun(b), "(B)")
if a == b:
    print("G4: IDENTIK (0 selisih, perbandingan penuh seluruh daun JSON, field waktu diabaikan)")
else:
    def cari(x, y, path=""):
        if isinstance(x, dict) and isinstance(y, dict):
            for k in sorted(set(x) | set(y)):
                if k not in x:
                    print("HANYA di notebook:", path + "/" + k, "=", repr(y[k])[:120])
                elif k not in y:
                    print("HANYA di skrip:", path + "/" + k, "=", repr(x[k])[:120])
                else:
                    cari(x[k], y[k], path + "/" + k)
        elif isinstance(x, list) and isinstance(y, list):
            if len(x) != len(y):
                print("panjang beda:", path, len(x), len(y))
            for i, (u, v) in enumerate(zip(x, y)):
                cari(u, v, "%s[%d]" % (path, i))
        elif x != y:
            print("selisih:", path, repr(x)[:100], "!=", repr(y)[:100])
    cari(a, b)
    print("G4: BEDA")
