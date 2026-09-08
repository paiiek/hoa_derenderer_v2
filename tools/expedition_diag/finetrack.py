#!/usr/bin/env python3
"""Fine lag track (1 s frames, 0.5 s hop) + sync-log boundaries + ORIGINAL check."""
import json, os, sys, csv
import numpy as np, soundfile as sf
from diag import read_w, pair_lag, corr, align, ROOT, SR

def track(dm, w, pre_lag=0, frame_s=1.0, hop_s=0.5, win_s=0.1):
    d, ww = align(dm, w, pre_lag)      # pre-shift so search window can be small
    n = int(SR * frame_s); h = int(SR * hop_s); out = []
    for s in range(0, len(d) - n + 1, h):
        e = float(np.sqrt((ww[s:s+n] ** 2).mean()) + 1e-12)
        lag, pk = pair_lag(d[s:s+n], ww[s:s+n], span_s=frame_s, win_s=win_s)
        out.append((s / SR, lag + pre_lag, round(pk, 3), round(20*np.log10(e), 1)))
    return out

def switches(tr, min_corr=0.8):
    good = [t for t in tr if t[2] >= min_corr]
    sw = []
    for a, b in zip(good, good[1:]):
        if a[1] != b[1]: sw.append((a[0], b[0], a[1], b[1]))
    return sw

def synclog(path):
    b = []; acc = 0.0
    with open(path) as fh:
        for r in csv.DictReader(fh):
            acc += float(r["Audio Interval (s)"]); b.append(round(acc, 3))
    return b

if __name__ == "__main__":
    mode = sys.argv[1]   # pre | orig
    ids = [int(x) for x in sys.argv[2].split(",")]
    rel = "EXPEDITION/PRE-PROCESSED" if mode == "pre" else "EXPEDITION/ORIGINAL"
    res = {}
    for sid in ids:
        base = os.path.join(ROOT, rel)
        dry = sf.read(os.path.join(base, "dry", f"{sid}.wav"), always_2d=True, dtype='float64')[0].mean(1)
        w = read_w(os.path.join(base, "hoa", f"{sid}.wav"))
        tr = track(dry, w, pre_lag=-1536)   # centre between -1024 and -2048; window +-4800
        sw = switches(tr)
        lags = [t[1] for t in tr if t[2] >= 0.8]
        vals, cnt = np.unique(lags, return_counts=True)
        info = {"mode": mode, "id": sid, "dry_frames": len(dry), "hoa_frames": len(w),
                "lag_hist": {int(v): int(c) for v, c in zip(vals, cnt)},
                "switches": sw, "n_frames": len(tr), "n_good": len(lags),
                "track": tr}
        if mode == "pre":
            info["synclog_boundaries_s"] = synclog(os.path.join(base, "sync logs", f"{sid}_log.csv"))
        res[sid] = info
        print(f"{mode} {sid:2d} dry {len(dry)} hoa {len(w)} lag_hist {info['lag_hist']} good {len(lags)}/{len(tr)}")
        print("   switches (t_prev,t_next,lag_prev,lag_next):", sw)
        if mode == "pre": print("   synclog boundaries:", info["synclog_boundaries_s"])
        # first/last few frames
        print("   head:", tr[:6]); print("   tail:", tr[-4:])
        with open(f"track_{mode}_{sid}.json", "w") as fh: json.dump(info, fh)
