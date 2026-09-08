#!/usr/bin/env python3
import json, os, sys, csv
import numpy as np, soundfile as sf
from diag import read_w, corr, ROOT, SR, load_movement
from seam import two_segment
base = os.path.join(ROOT, "EXPEDITION/PRE-PROCESSED")
seams = {int(k): v["seam_sample"] for k, v in json.load(open("seam.json")).items()}
for sid in [int(x) for x in sys.argv[1].split(",")]:
    dry = sf.read(os.path.join(base, "dry", f"{sid}.wav"), always_2d=True, dtype='float64')[0].mean(1)
    w = read_w(os.path.join(base, "hoa", f"{sid}.wav")); s0 = seams[sid]
    # sample-level: gain from the -1024 region just before
    g = (w[s0-48000:s0-4096] @ dry[s0-48000-1024:s0-4096-1024]) / (dry[s0-48000-1024:s0-4096-1024] @ dry[s0-48000-1024:s0-4096-1024])
    n = np.arange(s0 - 4096, s0 + 4096)
    e1 = (w[n] - g * dry[n - 1024]) ** 2; e2 = (w[n] - g * dry[n - 2048]) ** 2
    blk = 64; m = len(n) // blk
    E1 = e1[:m*blk].reshape(m, blk).sum(1); E2 = e2[:m*blk].reshape(m, blk).sum(1); Ew = (w[n][:m*blk]**2).reshape(m, blk).sum(1)
    fit1 = E1 < 0.05 * Ew; fit2 = E2 < 0.05 * Ew
    last1 = n[0] + blk * (np.where(fit1)[0].max() + 1) if fit1.any() else None
    first2 = n[0] + blk * np.where(fit2)[0].min() if fit2.any() else None
    neither = (~fit1) & (~fit2) & (Ew > 1e-3 * Ew.max())
    print(f"scene {sid}: g={g:.5f} ({20*np.log10(abs(g)):.1f} dB) seam0={s0}  last -1024-fit ends @{last1}  first -2048-fit @{first2}  gap={None if last1 is None or first2 is None else first2-last1}  blocks fitting neither (active): {int(neither.sum())}/{m}")
    # what is in the gap? compare gap content with dry at various lags
    if last1 is not None and first2 is not None and first2 > last1:
        gap = w[last1:first2]
        best = max(((corr(gap, dry[last1+l:first2+l]), l) for l in range(-3000, 500, 1)), key=lambda x: abs(x[0]))
        print(f"   gap len {first2-last1}: rms {20*np.log10(np.sqrt((gap**2).mean())+1e-12):.1f} dB, best dry match corr {best[0]:.3f} at lag {best[1]}; zeros? {not np.any(gap)}")
    # movement log density around seam
    mp = os.path.join(base, "movements", f"{sid}.csv"); t, xyz = load_movement(mp)
    ts = s0 / SR; dt = np.diff(t)
    near = (t > ts - 2) & (t < ts + 2)
    print(f"   movement events in [seam-2, seam+2] = {near.sum()}, overall median dt {np.median(dt):.4f}s, max gap {dt.max():.3f}s at t={t[np.argmax(dt)]:.2f}s; first event t={t[0]:.3f}, first xyz change t={t[np.nonzero(np.any(np.diff(xyz,axis=0)!=0,axis=1))[0][0]+1] if np.any(np.diff(xyz,axis=0)!=0) else None}")
    if sid == 1:
        d2 = two_segment(dry, w, s0); fr = int(SR * 0.05); mm = len(w) // fr
        D = d2[:mm*fr].reshape(mm, fr); W = w[:mm*fr].reshape(mm, fr)
        ed = (D*D).sum(1); ew = (W*W).sum(1); dw = (D*W).sum(1); gl = dw / np.maximum(ed, 1e-20)
        resid_tv = float((ew - gl*dw).sum() / ew.sum())
        tg = np.arange(mm) * 0.05 + 0.025; r = np.linalg.norm(xyz, axis=1); ri = np.interp(tg, t, r)
        act = ed > np.percentile(ed, 70)
        slope, icpt = np.polyfit(np.log(ri[act]), np.log(np.abs(gl[act]) + 1e-9), 1)
        cc = np.corrcoef(np.log(ri[act]), np.log(np.abs(gl[act]) + 1e-9))[0, 1]
        print(f"   scene1 tv-gain(50ms) resid under recipe = {resid_tv:.4f}; local gain ~ r^{slope:.2f} (corr log-log {cc:.3f}); "
              f"gain at r~1m: {np.median(np.abs(gl[act & (ri<1.5)])) if (act&(ri<1.5)).any() else float('nan'):.4f}, at r>30m: {np.median(np.abs(gl[act & (ri>30)])) if (act&(ri>30)).any() else float('nan'):.5f}")
        # residual after tv gain in bands vs after scalar
        print(f"   scene1 recipe scalar resid {1-corr(d2, w)**2:.4f}")
