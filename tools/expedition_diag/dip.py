#!/usr/bin/env python3
import json, os, sys, numpy as np, soundfile as sf
from diag import read_w, corr, ROOT, SR
base = os.path.join(ROOT, "EXPEDITION/PRE-PROCESSED")
seams = {int(k): v for k, v in json.load(open("seam.json")).items()}
out = {}
for sid in range(1, 11):
    w = read_w(os.path.join(base, "hoa", f"{sid}.wav")); s0 = seams[sid]["seam_sample"]
    lo = max(0, s0 - 16384); hi = min(len(w), s0 + 16384)
    ks = np.arange(lo // 1024, hi // 1024)
    rms = np.array([20*np.log10(np.sqrt((w[k*1024:(k+1)*1024]**2).mean()) + 1e-12) for k in ks])
    med = np.median(rms); k = ks[np.argmin(rms)]
    dip = rms.min() - med
    # 1024-aligned? check also mis-aligned dips: scan 1024-long windows hop 64 around the min
    cand = np.arange(k*1024 - 2048, k*1024 + 2048, 64)
    r2 = np.array([20*np.log10(np.sqrt((w[c:c+1024]**2).mean()) + 1e-12) for c in cand]); c = cand[np.argmin(r2)]
    out[sid] = {"dip_block_k": int(k), "dip_start": int(k*1024), "dip_s": round(k*1024/SR, 4), "dip_rms_dB": round(float(rms.min()), 1),
                "neighbour_median_dB": round(float(med), 1), "dip_depth_dB": round(float(dip), 1), "finest_dip_start": int(c), "aligned1024": int(c % 1024)}
    print(sid, out[sid])
json.dump(out, open("dip.json", "w"), indent=1)
