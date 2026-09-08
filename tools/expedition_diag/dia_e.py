#!/usr/bin/env python3
"""Part E: ORIGINAL-level cross matrix dry_i x hoa_j (8 kHz, any lag)."""
import json, os, sys, numpy as np, soundfile as sf
from scipy import signal
from diag import read_w, ROOT, SR
from dia import xcorr_full
OB = os.path.join(ROOT, "DIALOGUE/ORIGINAL")
def dec8(x): return signal.resample_poly(x, 1, 6).astype(np.float32)
ids = [int(x) for x in sys.argv[1].split(",")]
D, W = {}, {}
for i in ids:
    dp, hp = os.path.join(OB, "dry", f"{i}.wav"), os.path.join(OB, "hoa", f"{i}.wav")
    if os.path.exists(dp): D[i] = dec8(sf.read(dp, always_2d=True, dtype='float64')[0].mean(1))
    if os.path.exists(hp): W[i] = dec8(read_w(hp))
print("dry:", sorted(D), "hoa:", sorted(W), flush=True)
M = {}
for i in sorted(D):
    row = {}
    for j in sorted(W):
        pk, lag = xcorr_full(D[i], W[j]); row[j] = (round(pk, 3), int(lag * 6))
    M[i] = row
    best = max(row.items(), key=lambda kv: abs(kv[1][0]))
    print(f"dry {i:3d}: best hoa {best[0]:3d} corr {best[1][0]:+.3f} lag {best[1][1]:+d} | own {row.get(i)} | row " + " ".join(f"{j}:{v[0]:+.2f}" for j, v in row.items()), flush=True)
json.dump({str(i): {str(j): v for j, v in r.items()} for i, r in M.items()}, open(f"dia_E_{ids[0]}_{ids[-1]}.json", "w"))
