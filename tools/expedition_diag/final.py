#!/usr/bin/env python3
import json, os, numpy as np, soundfile as sf
from diag import read_w, corr, pair_lag, band_stats, ROOT, SR
base = os.path.join(ROOT, "EXPEDITION/PRE-PROCESSED")
dip = {int(k): v for k, v in json.load(open("dip.json")).items()}
seam = {int(k): v for k, v in json.load(open("seam.json")).items()}
res = {}
for sid in range(1, 11):
    S = dip[sid]["dip_start"] if sid != 6 else seam[6]["seam_sample"]   # scene 6: silent region, any point in it
    dry = sf.read(os.path.join(base, "dry", f"{sid}.wav"), always_2d=True, dtype='float64')[0].mean(1)
    w = read_w(os.path.join(base, "hoa", f"{sid}.wav"))
    n = np.arange(len(w)); src = np.where(n < S, n - 1024, n - 2048)
    d = np.zeros(len(w)); ok = (src >= 0) & (src < len(dry)); d[ok] = dry[src[ok]]
    mask = np.ones(len(w), bool); mask[S:S+1024] = False       # dropout block
    end = seam[sid]["w_last_nonzero"]; mask[end:] = False
    # v1-style gate on the aligned pair: first 30 s, +-1 s search (should find lag 0)
    lag30, c30 = pair_lag(d[:SR*30] * mask[:SR*30], w[:SR*30] * mask[:SR*30])
    full = corr(d[mask], w[mask])
    # per 10 s chunk lag on aligned pair
    ch = [pair_lag(d[s:s+SR*10], w[s:s+SR*10], span_s=10, win_s=0.25) for s in range(0, end - SR*10, SR*10)]
    lags = sorted(set(l for l, c in ch if c > 0.8))
    rows, lti = band_stats(d[:end], w[:end])
    g = float((d[mask] @ w[mask]) / (d[mask] @ d[mask]))
    res[sid] = {"seam_block_start": int(S), "seam_s": round(S/SR, 3), "v1_style_lag_after": lag30, "v1_style_corr_after": round(c30, 4),
                "full_corr_after": round(full, 4), "chunk_lags_after": lags, "resid_scalar_after": round(1-full**2, 4), "resid_lti_after": round(lti, 4),
                "coh_lo_0_4k": round(float(np.mean([b["coh"] for b in rows[:5]])), 3), "coh_4_8k": round(rows[5]["coh"], 3), "coh_8_16k": round(rows[6]["coh"], 3), "coh_16_24k": round(rows[7]["coh"], 3),
                "gain_dB": round(20*np.log10(abs(g)), 1)}
    print(sid, res[sid])
json.dump(res, open("final.json", "w"), indent=1)
