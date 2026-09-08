#!/usr/bin/env python3
"""Expedition low-corr diagnosis. Read-only on corpus. Mirrors pair_lag() from
hoa_derender/tools/b3_make_split.py:39-54 (30 s span, +-1 s window, dry.mean(1) vs W)."""
import json, os, sys, csv, ast
import numpy as np
import soundfile as sf
from scipy import signal

ROOT = os.path.expanduser("~/amb_dataset/dml_download/01.REFINED DATA")
OUT = os.path.dirname(os.path.abspath(__file__))
SR = 48000
BANDS = [(0, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000), (16000, 24000)]

def read_w(path):
    """W channel only, block-wise so peak RSS stays small."""
    info = sf.info(path)
    out = np.empty(info.frames, np.float32)
    blk = SR * 20
    with sf.SoundFile(path) as f:
        pos = 0
        while pos < info.frames:
            x = f.read(blk, dtype='float32', always_2d=True)
            if len(x) == 0: break
            out[pos:pos + len(x)] = x[:, 0]; pos += len(x)
    return out[:pos].astype(np.float64)

def pair_lag(dry, hoa_w, sr=SR, span_s=30.0, win_s=1.0):
    """Verbatim logic of b3_make_split.py:39-54. Negative lag = HOA lags dry."""
    n = int(min(len(dry), len(hoa_w), sr * span_s))
    a = dry[:n] - dry[:n].mean(); b = hoa_w[:n] - hoa_w[:n].mean()
    if not np.any(a) or not np.any(b): return 0, 0.0
    A = np.fft.rfft(a, 2 * n); B = np.fft.rfft(b, 2 * n)
    cc = np.fft.irfft(A * np.conj(B))
    win = int(sr * win_s)
    full = np.concatenate([cc[-win:], cc[:win]])
    i = int(np.argmax(np.abs(full)))
    peak = float(full[i] / (np.linalg.norm(a) * np.linalg.norm(b)))
    return i - win, peak

def align(dry, w, lag):
    """Return (dry_al, w_al) so that w_al[n] ~ dry_al[n]. lag<0 : w[n] ~ dry[n+lag]."""
    if lag < 0:
        d = dry[:len(dry) + lag]; ww = w[-lag:]
    else:
        d = dry[lag:]; ww = w[:len(w) - lag]
    n = min(len(d), len(ww)); return d[:n], ww[:n]

def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / den) if den > 0 else 0.0

def chunk_lags(dry, w, chunk_s=10.0, win_s=0.25):
    """Per-chunk best lag (integer) & corr at that lag & corr at global lag."""
    n = int(SR * chunk_s); res = []
    for s in range(0, min(len(dry), len(w)) - n + 1, n):
        lag, pk = pair_lag(dry[s:s + n], w[s:s + n], span_s=chunk_s, win_s=win_s)
        res.append((s / SR, lag, pk))
    return res

def band_stats(d, ww, nperseg=4096):
    f, Pdd = signal.welch(d, SR, nperseg=nperseg)
    _, Pww = signal.welch(ww, SR, nperseg=nperseg)
    _, Pdw = signal.csd(d, ww, SR, nperseg=nperseg)
    coh = np.abs(Pdw) ** 2 / (Pdd * Pww + 1e-30)
    rows = []
    for lo, hi in BANDS:
        m = (f >= lo) & (f < hi)
        wgt = Pww[m]
        rows.append({"band": f"{lo}-{hi}", "coh": float((coh[m] * wgt).sum() / wgt.sum()),
                     "coh_plain": float(coh[m].mean()),
                     "H_dB": float(10 * np.log10(Pww[m].sum() / Pdd[m].sum())),
                     "w_frac": float(Pww[m].sum() / Pww.sum())})
    lti_resid = float(1 - (coh * Pww).sum() / Pww.sum())   # W energy not linearly predictable from dry
    return rows, lti_resid

def tv_gain_fit(d, ww, frame_s=0.05):
    """Local scalar fit per frame: residual after time-varying gain; returns gains & local corr."""
    n = int(SR * frame_s); m = min(len(d), len(ww)) // n
    D = d[:m * n].reshape(m, n); W = ww[:m * n].reshape(m, n)
    ed = (D * D).sum(1); ew = (W * W).sum(1); dw = (D * W).sum(1)
    g = dw / np.maximum(ed, 1e-20)
    resid = ew - g * dw                      # per-frame residual energy after g*d
    rho = dw / np.sqrt(np.maximum(ed * ew, 1e-30))
    return float(resid.sum() / ew.sum()), g, rho, ew, np.arange(m) * frame_s + frame_s / 2

def load_movement(path):
    t, xyz = [], []
    with open(path) as fh:
        for r in csv.DictReader(fh):
            if r["Address"].endswith("/xyz"):
                xyz.append(ast.literal_eval(r["Arguments"])); t.append(float(r["Play Time"]))
    t = np.array(t); xyz = np.array(xyz)
    return t, xyz

def analyse(group, rel, sid, chunk_s=10.0):
    base = os.path.join(ROOT, rel)
    dp = os.path.join(base, "dry", f"{sid}.wav"); hp = os.path.join(base, "hoa", f"{sid}.wav")
    dry = sf.read(dp, always_2d=True, dtype='float64')[0]
    w = read_w(hp)
    rec = {"group": group, "id": sid, "dry_ch": dry.shape[1], "dry_frames": len(dry), "hoa_frames": len(w),
           "sec": round(len(w) / SR, 3), "len_diff_s": round((len(dry) - len(w)) / SR, 3)}
    L, R = dry[:, 0], dry[:, 1]
    rec["LR_corr"] = round(corr(L[:SR * 60], R[:SR * 60]), 4)
    rec["L_rms_dB"] = round(20 * np.log10(np.sqrt((L ** 2).mean()) + 1e-12), 1)
    rec["R_rms_dB"] = round(20 * np.log10(np.sqrt((R ** 2).mean()) + 1e-12), 1)
    rec["W_rms_dB"] = round(20 * np.log10(np.sqrt((w ** 2).mean()) + 1e-12), 1)
    dm = dry.mean(1)
    # (1) v1 gate, verbatim
    lag, pk = pair_lag(dm, w); rec["v1_lag"] = lag; rec["v1_corr"] = round(pk, 4)
    # per-channel, 30 s
    for nm, ch in (("L", L), ("R", R)):
        lg, p = pair_lag(ch, w); rec[f"v1_{nm}_lag"] = lg; rec[f"v1_{nm}_corr"] = round(p, 4)
    # (2) whole-scene corr at v1 lag, mean & per channel
    d_al, w_al = align(dm, w, lag)
    rec["full_corr_at_v1lag"] = round(corr(d_al, w_al), 4)
    rec["full_L_corr"] = round(corr(align(L, w, lag)[0], w_al), 4)
    rec["full_R_corr"] = round(corr(align(R, w, lag)[0], w_al), 4)
    # (3) per-chunk lag
    ch = chunk_lags(dm, w, chunk_s)
    lags = np.array([c[1] for c in ch]); pks = np.array([c[2] for c in ch])
    rec["chunk_lag_min"] = int(lags.min()); rec["chunk_lag_max"] = int(lags.max())
    rec["chunk_lag_median"] = int(np.median(lags))
    rec["chunk_corr_min"] = round(float(pks.min()), 3); rec["chunk_corr_max"] = round(float(pks.max()), 3)
    rec["chunk_corr_median"] = round(float(np.median(pks)), 3)
    rec["chunks"] = [(round(a, 1), int(b), round(c, 3)) for a, b, c in ch]
    # (4) band coherence + LTI residual at v1 lag
    rows, lti = band_stats(d_al, w_al)
    rec["bands"] = rows; rec["resid_scalar"] = round(1 - rec["full_corr_at_v1lag"] ** 2, 4)
    rec["resid_lti"] = round(lti, 4)
    # (5) time-varying gain fit
    r_tv, g, rho, ew, tg = tv_gain_fit(d_al, w_al)
    rec["resid_tvgain_50ms"] = round(r_tv, 4)
    rec["local_rho_median_active"] = round(float(np.median(rho[ew > np.percentile(ew, 50)])), 3)
    # band-limited corr (<4k) after aligning: scalar residual in LP domain
    sos = signal.butter(6, 4000, 'lp', fs=SR, output='sos')
    rec["corr_lp4k"] = round(corr(signal.sosfiltfilt(sos, d_al), signal.sosfiltfilt(sos, w_al)), 4)
    sos2 = signal.butter(6, [200, 4000], 'bp', fs=SR, output='sos')
    rec["corr_bp200_4k"] = round(corr(signal.sosfiltfilt(sos2, d_al), signal.sosfiltfilt(sos2, w_al)), 4)
    # (6) movement distance vs local gain / lag
    mp = os.path.join(base, "movements", f"{sid}.csv")
    if os.path.exists(mp):
        t, xyz = load_movement(mp); r = np.linalg.norm(xyz, axis=1)
        rec["dist_min"] = round(float(r.min()), 2); rec["dist_max"] = round(float(r.max()), 2)
        rec["dist_med"] = round(float(np.median(r)), 2)
        rec["mov_span_s"] = round(float(t.max()), 2)
        ri = np.interp(tg, t, r)
        act = ew > np.percentile(ew, 60)
        gp = g[act]; rp = ri[act]
        if gp.std() > 0 and rp.std() > 0:
            rec["corr_gain_vs_invdist"] = round(float(np.corrcoef(gp, 1 / rp)[0, 1]), 3)
            # log-log slope: gain ~ r^-alpha
            a = np.polyfit(np.log(rp), np.log(np.abs(gp) + 1e-9), 1)[0]
            rec["gain_dist_slope"] = round(float(a), 3)
        rec["gain_pctl_10_50_90"] = [round(float(x), 4) for x in np.percentile(np.abs(gp), [10, 50, 90])]
        # per-chunk lag vs distance-implied propagation delay
        rc = np.interp([c[0] + chunk_s / 2 for c in ch], t, r)
        rec["chunk_lag_vs_dist_corr"] = round(float(np.corrcoef(lags, rc)[0, 1]), 3) if lags.std() > 0 else None
        rec["prop_delay_samples_range"] = [int(r.min() / 343 * SR), int(r.max() / 343 * SR)]
    # (7) tail check (length mismatch): last 20 s of the HOA vs dry at v1 lag, and free lag search on tail
    n = SR * 20
    tl, tp = pair_lag(dm[len(w) - n + (lag if lag < 0 else 0):len(w) + (lag if lag < 0 else 0)][:n], w[len(w) - n:], span_s=20, win_s=1.0)
    rec["tail20s_lag"] = tl; rec["tail20s_corr"] = round(tp, 4)
    if len(dry) > len(w):
        ext = dm[len(w):]; rec["dry_extra_rms_dB"] = round(20 * np.log10(np.sqrt((ext ** 2).mean()) + 1e-12), 1)
    return rec

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    jobs = []
    if which in ("all", "exp"):
        jobs += [("expedition", "EXPEDITION/PRE-PROCESSED", i) for i in range(1, 11)]
    if which in ("all", "dia"):
        jobs += [("dialogue", "DIALOGUE/PRE_PROCESSED", i) for i in (1, 2, 3, 50, 76, 5)]
    if which.startswith("exp:"):
        jobs += [("expedition", "EXPEDITION/PRE-PROCESSED", int(x)) for x in which[4:].split(",")]
    if which.startswith("dia:"):
        jobs += [("dialogue", "DIALOGUE/PRE_PROCESSED", int(x)) for x in which[4:].split(",")]
    for g, rel, sid in jobs:
        rec = analyse(g, rel, sid)
        with open(os.path.join(OUT, f"{g}_{sid}.json"), "w") as fh: json.dump(rec, fh, indent=1)
        print(f"{g:10s} {sid:3d} dry{rec['dry_ch']} {rec['sec']:7.1f}s v1 lag {rec['v1_lag']:+6d} corr {rec['v1_corr']:.3f} "
              f"| full {rec['full_corr_at_v1lag']:.3f} L {rec['full_L_corr']:.3f} R {rec['full_R_corr']:.3f} LRc {rec['LR_corr']:.2f} "
              f"| chunk lag [{rec['chunk_lag_min']},{rec['chunk_lag_max']}] corr [{rec['chunk_corr_min']},{rec['chunk_corr_max']}] "
              f"| resid scalar {rec['resid_scalar']:.3f} lti {rec['resid_lti']:.3f} tv {rec['resid_tvgain_50ms']:.3f} "
              f"| lp4k {rec['corr_lp4k']:.3f} | dist {rec.get('dist_min')}-{rec.get('dist_max')} g~r^{rec.get('gain_dist_slope')} "
              f"| tail lag {rec['tail20s_lag']} corr {rec['tail20s_corr']:.3f}", flush=True)
        print("   bands:", " ".join(f"{b['band']}:coh{b['coh']:.2f}/H{b['H_dB']:+.1f}dB" for b in rec["bands"]), flush=True)
