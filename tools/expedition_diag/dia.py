#!/usr/bin/env python3
"""Dialogue follow-up: (A) dropout battery on 45/46/47/48/85, (B) mis-pairing search on corr~0 set,
(C) dropout scan on all accepted dialogue scenes. Read-only on corpus."""
import json, os, sys, csv
import numpy as np, soundfile as sf
from scipy import signal
from diag import read_w, pair_lag, corr, align, band_stats, ROOT, SR

BASE = os.path.join(ROOT, "DIALOGUE/PRE_PROCESSED")
PAIRS = json.load(open("/home/seung/mmhoa/hoa_derender/data/splits/dml_pairs.json"))
REJ = {r["id"]: r for r in PAIRS["rejected"] if r["group"] == "dialogue"}
KEPT = {r["id"]: r for r in PAIRS["kept"] if r["group"] == "dialogue"}
MOD = [45, 46, 47, 48, 85]
ZERO = [6, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 77, 78, 105]

def load_pair(sid):
    dry = sf.read(os.path.join(BASE, "dry", f"{sid}.wav"), always_2d=True, dtype='float64')[0]
    w = read_w(os.path.join(BASE, "hoa", f"{sid}.wav"))
    return dry, w

def track(dm, w, pre_lag, frame_s=1.0, hop_s=0.5, win_s=0.1):
    d, ww = align(dm, w, pre_lag); n = int(SR*frame_s); h = int(SR*hop_s); out = []
    for s in range(0, len(d) - n + 1, h):
        e = 20*np.log10(np.sqrt((ww[s:s+n]**2).mean()) + 1e-12)
        lag, pk = pair_lag(d[s:s+n], ww[s:s+n], span_s=frame_s, win_s=win_s)
        out.append((round(s/SR, 1), int(lag + pre_lag), round(float(pk), 3), round(float(e), 1)))
    return out

def steps(tr, min_corr=0.8):
    good = [t for t in tr if t[2] >= min_corr]; sw = []
    for a, b in zip(good, good[1:]):
        if abs(a[1] - b[1]) > 8: sw.append((a[0], b[0], a[1], b[1]))
    return sw, good

def dip_scan(w, thr_abs=-100.0, thr_nb=-85.0):
    """1024-aligned blocks that are near digital silence while neighbours (+-8 blocks) are live."""
    nb = len(w) // 1024
    rms = 20*np.log10(np.sqrt((w[:nb*1024].reshape(nb, 1024)**2).mean(1)) + 1e-12)
    out = []
    for k in range(8, nb - 8):
        if rms[k] < thr_abs:
            nbm = np.median(np.concatenate([rms[k-8:k], rms[k+1:k+9]]))
            if nbm > thr_nb: out.append((int(k*1024), round(k*1024/SR, 3), round(float(rms[k]), 1), round(float(nbm), 1)))
    return out

def piecewise_align(dm, w, segs):
    """segs: list of (start_sample, lag). w[n] ~ dm[n+lag]."""
    n = np.arange(len(w)); lag = np.full(len(w), segs[0][1])
    for s, l in segs[1:]: lag[n >= s] = l
    src = n + lag; d = np.zeros(len(w)); ok = (src >= 0) & (src < len(dm)); d[ok] = dm[src[ok]]
    return d

def part_a(sid):
    dry, w = load_pair(sid); dm = dry.mean(1); rec = {"id": sid, "sec": round(len(w)/SR, 3), "dry_frames": len(dry), "hoa_frames": len(w),
                                                     "dry_ch": dry.shape[1], "LR_corr": round(corr(dry[:SR*60, 0], dry[:SR*60, 1]), 3)}
    v1lag, v1c = pair_lag(dm, w); rec["v1_lag"] = v1lag; rec["v1_corr"] = round(v1c, 4)
    tr = track(dm, w, pre_lag=v1lag); sw, good = steps(tr)
    vals, cnt = np.unique([t[1] for t in good], return_counts=True)
    rec["lag_hist"] = {int(v): int(c) for v, c in zip(vals, cnt)}; rec["steps"] = sw; rec["n_good"] = f"{len(good)}/{len(tr)}"
    rec["dips"] = dip_scan(w)
    rec["w_lead_zero"] = int(np.nonzero(w)[0][0]); rec["dry_lead_zero"] = int(np.nonzero(dm)[0][0])
    rec["w_last_nonzero"] = int(np.nonzero(w)[0][-1]) + 1; rec["dry_last_nonzero"] = int(np.nonzero(dm)[0][-1]) + 1
    # segments from the track: lag = mode of good frames between steps; seam = dip block in between if one exists, else midpoint
    segs = []; cur = None
    lag0 = int(np.round(good[0][1] / 1024) * 1024) if good else v1lag
    segs.append((0, lag0))
    for (t0, t1, l0, l1) in sw:
        l1q = int(np.round(l1 / 1024) * 1024)
        cand = [d for d in rec["dips"] if t0 - 1.5 <= d[1] <= t1 + 1.5]
        seam = cand[0][0] + 1024 if cand else int((t0 + t1) / 2 * SR + SR/2)
        segs.append((seam, l1q))
    rec["segments"] = segs
    d2 = piecewise_align(dm, w, segs)
    mask = np.ones(len(w), bool)
    for dpt in rec["dips"]: mask[dpt[0]:dpt[0]+1024] = False
    end = rec["w_last_nonzero"]; mask[end:] = False
    l30, c30 = pair_lag(d2[:SR*30]*mask[:SR*30], w[:SR*30]*mask[:SR*30])
    rec["after_v1_lag"] = l30; rec["after_v1_corr"] = round(c30, 4); rec["after_full_corr"] = round(corr(d2[mask], w[mask]), 4)
    rows, lti = band_stats(d2[:end], w[:end]); rec["after_resid_lti"] = round(lti, 4)
    rec["after_coh"] = [round(b["coh"], 3) for b in rows]; rec["H_dB"] = [round(b["H_dB"], 1) for b in rows]
    ch = [pair_lag(d2[s:s+SR*10], w[s:s+SR*10], span_s=10, win_s=0.25) for s in range(0, end - SR*10, SR*10)]
    rec["after_chunk_lags"] = sorted(set(int(l) for l, c in ch if c > 0.8)); rec["after_chunk_corr_min"] = round(min(c for l, c in ch), 3) if ch else None
    # single-lag (v1) full corr for reference
    da, wa = align(dm, w, v1lag); rec["before_full_corr"] = round(corr(da[:end], wa[:end]), 4)
    rec["track"] = tr
    return rec

def dec16(x):
    return signal.resample_poly(x, 1, 3).astype(np.float32)

def xcorr_full(a, b):
    """normalised xcorr peak over ALL lags (a vs b, both zero-mean), lag in samples of a's rate; positive = b lags a."""
    a = a - a.mean(); b = b - b.mean(); n = len(a) + len(b) - 1; nf = 1 << (n - 1).bit_length()
    cc = np.fft.irfft(np.fft.rfft(a, nf) * np.conj(np.fft.rfft(b, nf)), nf)
    cc = np.concatenate([cc[-(len(b)-1):], cc[:len(a)]])   # lags from -(len(b)-1) .. len(a)-1
    i = int(np.argmax(np.abs(cc))); lag = i - (len(b) - 1)
    return float(cc[i] / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-20)), lag

def envelope(x16, hop=320):
    m = len(x16) // hop; return np.sqrt((x16[:m*hop].reshape(m, hop)**2).mean(1))

def part_b():
    ids = ZERO; res = {}
    # cache W@16k for: neighbours +-3 of each zero id, all 20 rejected
    need = set()
    for i in ids: need.update(range(i-3, i+4))
    need.update(REJ.keys()); need = sorted(j for j in need if os.path.exists(os.path.join(BASE, "hoa", f"{j}.wav")))
    W16 = {}
    for j in need:
        W16[j] = dec16(read_w(os.path.join(BASE, "hoa", f"{j}.wav")))
    print("cached W16 for", len(W16), "scenes", flush=True)
    for sid in ids:
        dry = sf.read(os.path.join(BASE, "dry", f"{sid}.wav"), always_2d=True, dtype='float64')[0]; dm = dry.mean(1)
        w = read_w(os.path.join(BASE, "hoa", f"{sid}.wav")); d16 = dec16(dm)
        r = {"id": sid, "dry_sec": round(len(dm)/SR, 3), "hoa_sec": round(len(w)/SR, 3), "dry_ch": dry.shape[1],
             "LR_corr": round(corr(dry[:SR*60, 0], dry[:SR*60, 1]), 3),
             "dry_rms_dB": round(20*np.log10(np.sqrt((dm**2).mean())+1e-12), 1), "w_rms_dB": round(20*np.log10(np.sqrt((w**2).mean())+1e-12), 1),
             "dry_lead_zero": int(np.nonzero(dm)[0][0]) if np.any(dm) else -1, "w_lead_zero": int(np.nonzero(w)[0][0]) if np.any(w) else -1,
             "dry_trail_zero_s": round((len(dm) - (np.nonzero(dm)[0][-1]+1))/SR, 2) if np.any(dm) else None,
             "w_trail_zero_s": round((len(w) - (np.nonzero(w)[0][-1]+1))/SR, 2) if np.any(w) else None}
        l5, c5 = pair_lag(dm, w, span_s=30, win_s=5.0); r["own_30s_pm5s"] = (int(l5), round(c5, 4))
        pk, lag = xcorr_full(d16, W16[sid]); r["own_full_anylag"] = (round(pk, 4), int(lag*3))
        # envelope similarity (same script, different take?)
        ed, ew = envelope(d16), envelope(W16[sid]); pe, le = xcorr_full(np.log(ed+1e-6), np.log(ew+1e-6)); r["own_envelope_corr"] = (round(pe, 3), round(le*320/16000, 2))
        # per-channel dry vs own W
        for nm, ch in (("L", dry[:, 0]), ("R", dry[:, 1])):
            pkc, lagc = xcorr_full(dec16(ch), W16[sid]); r[f"own_{nm}_anylag"] = (round(pkc, 4), int(lagc*3))
        # cross: this dry vs W of neighbours and of all rejected
        cands = sorted(set(list(range(sid-3, sid+4)) + list(REJ.keys())) & set(W16.keys()))
        hits = []
        for j in cands:
            if j == sid: continue
            pkj, lagj = xcorr_full(d16, W16[j]); hits.append((j, round(pkj, 4), int(lagj*3)))
        hits.sort(key=lambda x: -abs(x[1])); r["cross_top5"] = hits[:5]
        res[sid] = r; print(sid, {k: v for k, v in r.items()}, flush=True)
    return res

def part_c(ids):
    res = {}
    for sid in ids:
        dry, w = load_pair(sid); dm = dry.mean(1); lag0 = KEPT[sid]["lag"]
        tr = track(dm, w, pre_lag=lag0); sw, good = steps(tr)
        vals, cnt = np.unique([t[1] for t in good], return_counts=True)
        dips = dip_scan(w)
        res[sid] = {"id": sid, "sec": round(len(w)/SR, 2), "v1_lag": lag0, "v1_corr": KEPT[sid]["corr"],
                    "lag_hist": {int(v): int(c) for v, c in zip(vals, cnt)}, "steps": sw, "n_good": f"{len(good)}/{len(tr)}", "dips": dips}
        flag = "STEP" if sw else ("dip?" if dips else "clean")
        print(f"acc {sid:3d} {res[sid]['sec']:6.1f}s lag {lag0:+6d} hist {res[sid]['lag_hist']} good {res[sid]['n_good']} steps {sw} dips {dips[:3]} -> {flag}", flush=True)
    return res

if __name__ == "__main__":
    part = sys.argv[1]
    if part == "A":
        out = {}
        for sid in MOD:
            r = part_a(sid); out[sid] = r
            print(sid, {k: v for k, v in r.items() if k != "track"}, flush=True)
        json.dump(out, open("dia_A.json", "w"))
    elif part == "B":
        json.dump(part_b(), open("dia_B.json", "w"))
    elif part == "C":
        ids = sorted(KEPT.keys()) if len(sys.argv) < 3 else [int(x) for x in sys.argv[2].split(",")]
        json.dump(part_c(ids), open("dia_C.json", "w"))
