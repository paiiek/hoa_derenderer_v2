#!/usr/bin/env python3
"""(b) exact seam sample, (c) trailing silence, (d) two-segment recipe."""
import json, os, sys
import numpy as np, soundfile as sf
from scipy import signal
from diag import read_w, pair_lag, corr, align, band_stats, ROOT, SR, BANDS

def local_corr_two_lags(dm, w, lags=(-1024, -2048), frame=4096, hop=512, t0=0, t1=None):
    """local corr of w[n] vs dm[n+lag] for each candidate lag, on frames."""
    t1 = t1 or len(w)
    out = []
    for s in range(max(t0, 2048), min(t1, len(w) - frame), hop):
        ww = w[s:s+frame]
        cs = [corr(dm[s+l:s+l+frame], ww) for l in lags]
        out.append((s, *cs))
    return np.array(out)

def find_seam(dm, w, t_lo, t_hi):
    a = local_corr_two_lags(dm, w, t0=int(t_lo*SR), t1=int(t_hi*SR), frame=2048, hop=128)
    # first frame where corr(-2048) > corr(-1024) persistently
    better = a[:, 2] > a[:, 1]
    # find first index i such that better[i:i+20].all()
    for i in range(len(better) - 20):
        if better[i:i+20].all(): return int(a[i, 0]), a
    return None, a

def two_segment(dm, w, seam, l1=-1024, l2=-2048):
    """Build dry_aligned so that dry_al[n] ~ w[n]: before seam use l1, after use l2."""
    d = np.zeros(len(w)); n = np.arange(len(w))
    src = np.where(n < seam, n + l1, n + l2)          # w[n] ~ dm[n + lag], lag < 0
    ok = (src >= 0) & (src < len(dm)); d[ok] = dm[src[ok]]
    return d

def trailing_zero(w):
    nz = np.nonzero(w)[0]
    return int(nz[-1]) + 1 if len(nz) else 0

def leading_zero(w):
    nz = np.nonzero(w)[0]
    return int(nz[0]) if len(nz) else len(w)

if __name__ == "__main__":
    ids = [int(x) for x in sys.argv[1].split(",")]
    base = os.path.join(ROOT, "EXPEDITION/PRE-PROCESSED")
    res = {}
    for sid in ids:
        tr = json.load(open(f"track_pre_{sid}.json"))
        sw = [s for s in tr["switches"] if s[2] == -1024 and s[3] in (-2048, -2047, -1025)]
        # window from the fine track: last good -1024 frame to first good -2048 frame
        good = [t for t in tr["track"] if t[2] >= 0.8]
        t_last1024 = max(t[0] for t in good if t[1] in (-1024, -1025, -1026)) 
        t_first2048 = min(t[0] for t in good if t[1] in (-2048, -2047, -2046, -2045))
        dry = sf.read(os.path.join(base, "dry", f"{sid}.wav"), always_2d=True, dtype='float64')[0].mean(1)
        w = read_w(os.path.join(base, "hoa", f"{sid}.wav"))
        seam, a = find_seam(dry, w, t_last1024 - 0.5, t_first2048 + 1.5)
        r = {"id": sid, "t_last1024": t_last1024, "t_first2048": t_first2048, "seam_sample": seam,
             "seam_s": round(seam / SR, 4) if seam else None,
             "w_lead_zero": leading_zero(w), "w_last_nonzero": trailing_zero(w), "w_len": len(w),
             "dry_lead_zero": leading_zero(dry), "dry_last_nonzero": trailing_zero(dry), "dry_len": len(dry)}
        r["w_trailing_zero_s"] = round((len(w) - r["w_last_nonzero"]) / SR, 3)
        r["dry_trailing_zero_s"] = round((len(dry) - r["dry_last_nonzero"]) / SR, 3)
        if seam:
            # what does W contain in the 1024 samples right before the seam? (inserted block?)
            blk = w[seam - 1024: seam]; prev = w[seam - 2048: seam - 1024]; nxt = w[seam: seam + 1024]
            r["seam_blk_rms_dB"] = round(float(20*np.log10(np.sqrt((blk**2).mean()) + 1e-12)), 1)
            r["seam_prev_rms_dB"] = round(float(20*np.log10(np.sqrt((prev**2).mean()) + 1e-12)), 1)
            r["seam_next_rms_dB"] = round(float(20*np.log10(np.sqrt((nxt**2).mean()) + 1e-12)), 1)
            r["seam_blk_eq_prev"] = bool(np.allclose(blk, prev))
            r["seam_blk_corr_prev"] = round(corr(blk, prev), 3)
            r["seam_blk_corr_dry1024"] = round(corr(blk, dry[seam - 2048: seam - 1024]), 3)   # lag -1024: w[n]~dry[n-1024]
            r["seam_blk_corr_dry2048"] = round(corr(blk, dry[seam - 3072: seam - 2048]), 3)   # lag -2048: w[n]~dry[n-2048]
            r["seam_blk_maxabs"] = float(np.abs(blk).max())
            # scan 1024-blocks near seam for exact zero block
            zb = [int(s) for s in range(seam - 8192, seam + 8192, 1) if s >= 0 and s + 1024 <= len(w) and not np.any(w[s:s+1024])]
            r["zero_1024_blocks_near_seam"] = (zb[0], zb[-1], len(zb)) if zb else None
            # (d) two-segment recipe
            d2 = two_segment(dry, w, seam)
            n_end = r["w_last_nonzero"]
            r["recipe_full_corr"] = round(corr(d2[:n_end], w[:n_end]), 4)
            r["recipe_corr_30s"] = round(corr(d2[:SR*30], w[:SR*30]), 4)
            rows, lti = band_stats(d2[:n_end], w[:n_end])
            r["recipe_bands_coh"] = [round(b["coh"], 3) for b in rows]
            r["recipe_H_dB"] = [round(b["H_dB"], 1) for b in rows]
            r["recipe_resid_scalar"] = round(1 - r["recipe_full_corr"]**2, 4); r["recipe_resid_lti"] = round(lti, 4)
            # excluding the 1024-sample seam block
            m = np.ones(n_end, bool); m[seam-1024:seam] = False
            r["recipe_full_corr_noseam"] = round(corr(d2[:n_end][m], w[:n_end][m]), 4)
            # single-lag comparison
            for l in (-1024, -2048):
                da, wa = align(dry, w, l); r[f"single_{l}_corr"] = round(corr(da[:n_end], wa[:n_end]), 4)
            # local corr stats (4096 frames) at recipe alignment, active frames only
            fr = 4096; m2 = n_end // fr
            D = d2[:m2*fr].reshape(m2, fr); W = w[:m2*fr].reshape(m2, fr)
            ew = (W*W).sum(1); ed = (D*D).sum(1)
            rho = (D*W).sum(1) / np.sqrt(np.maximum(ed*ew, 1e-30))
            act = ew > np.percentile(ew, 50)
            r["recipe_local_rho_p10_p50"] = [round(float(x), 3) for x in np.percentile(rho[act], [10, 50])]
            # residual spectrum: is the unexplained part like reverb? energy of residual per band relative to W
        res[sid] = r
        print(json.dumps(r))
    json.dump(res, open("seam.json", "w"), indent=1)
