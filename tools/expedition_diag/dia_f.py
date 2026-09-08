#!/usr/bin/env python3
"""Part F: per-sync-log-segment lag/corr in PRE_PROCESSED for the moderate-corr rejects."""
import json, os, sys, csv, numpy as np, soundfile as sf
from diag import read_w, pair_lag, corr, ROOT, SR
BASE = os.path.join(ROOT, "DIALOGUE/PRE_PROCESSED")
out = {}
for sid in [int(x) for x in sys.argv[1].split(",")]:
    dry = sf.read(os.path.join(BASE, "dry", f"{sid}.wav"), always_2d=True, dtype='float64')[0]; L, R = dry[:, 0], dry[:, 1]
    w = read_w(os.path.join(BASE, "hoa", f"{sid}.wav"))
    segs = []; acc = 0.0
    for r in csv.DictReader(open(os.path.join(BASE, "sync logs", f"{sid}_log.csv"))):
        a0, a1 = float(r["Removed Audio Start (s)"]), float(r["Removed Audio End (s)"]); iv = float(r["Audio Interval (s)"])
        segs.append((acc, acc + iv, a0, a1)); acc += iv
    rows = []
    for (t0, t1, a0, a1) in segs:
        s0, s1 = int(t0 * SR), min(int(t1 * SR), len(w))
        if s1 - s0 < SR * 0.5: rows.append((round(t0, 2), round(t1, 2), round(a0, 2), None, None, None, None, "short")); continue
        ww = w[s0:s1]; e = 20*np.log10(np.sqrt((ww**2).mean()) + 1e-12)
        best = None
        for nm, ch in (("mean", dry.mean(1)), ("L", L), ("R", R)):
            lag, pk = pair_lag(ch[s0:s1], ww, span_s=(s1-s0)/SR, win_s=1.0)
            if best is None or abs(pk) > abs(best[2]): best = (nm, int(lag), round(float(pk), 3))
        rows.append((round(t0, 2), round(t1, 2), round(a0, 2), round(e, 1), *best, ""))
    out[sid] = rows
    print(f"== {sid}: {len(segs)} segments (pre-processed t0,t1 | orig start | W dB | best-ch lag corr)")
    for r in rows: print("  ", r)
json.dump(out, open("dia_F.json", "w"))
