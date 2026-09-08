#!/usr/bin/env python3
"""Part G: ORIGINAL (uncut) pairs for the moderate-corr rejects: lag track + 2-ch fit."""
import json, os, sys, numpy as np, soundfile as sf
from diag import read_w, pair_lag, corr, align, band_stats, ROOT, SR
from dia import track, steps, dip_scan
from dia_d import shifted, fit2
OB = os.path.join(ROOT, "DIALOGUE/ORIGINAL")
out = {}
for sid in [int(x) for x in sys.argv[1].split(",")]:
    dry = sf.read(os.path.join(OB, "dry", f"{sid}.wav"), always_2d=True, dtype='float64')[0]; L, R = dry[:, 0], dry[:, 1]; dm = dry.mean(1)
    w = read_w(os.path.join(OB, "hoa", f"{sid}.wav"))
    r = {"id": sid, "dry_sec": round(len(dm)/SR, 2), "hoa_sec": round(len(w)/SR, 2)}
    lag, pk = pair_lag(dm, w, span_s=60, win_s=1.0); r["v1_60s_lag"] = int(lag); r["v1_60s_corr"] = round(pk, 4)
    for nm, ch in (("L", L), ("R", R)):
        lg, p = pair_lag(ch, w, span_s=60); r[f"{nm}_lag60"] = int(lg); r[f"{nm}_corr60"] = round(p, 4)
    n = min(len(w), len(dm)); nz = np.nonzero(w)[0]; end = int(nz[-1]) + 1 if len(nz) else n
    c2, coef = fit2(L, R, w, lag, lag, min(end, len(dm) + lag if lag < 0 else end)); r["fit2_full_corr"] = round(c2, 4); r["fit2_coef"] = coef
    tr = track(dm, w, pre_lag=lag); sw, good = steps(tr)
    vals, cnt = np.unique([t[1] for t in good], return_counts=True)
    r["lag_hist_top"] = sorted(({int(v): int(c) for v, c in zip(vals, cnt)}).items(), key=lambda kv: -kv[1])[:6]; r["steps"] = sw[:12]; r["n_steps"] = len(sw); r["n_good"] = f"{len(good)}/{len(tr)}"
    # per-frame corr distribution of active frames at the single lag (mean-channel)
    pks = np.array([t[2] for t in tr if t[3] > -80]); r["frame_corr_p10_p50_p90_active"] = [round(float(x), 3) for x in np.percentile(pks, [10, 50, 90])] if len(pks) else None
    # same but for the better channel
    d_al, w_al = align(dm, w, lag); rows, lti = band_stats(d_al[:end], w_al[:end]); r["coh_bands_mean"] = [round(b["coh"], 2) for b in rows]; r["resid_lti_mean"] = round(lti, 4)
    r["dips"] = dip_scan(w)[:10]; r["n_dips"] = len(dip_scan(w))
    r["track_sample"] = tr[::20][:40]
    out[sid] = r; print(sid, {k: v for k, v in r.items() if k != "track_sample"}, flush=True)
json.dump(out, open("dia_G.json", "w"))
