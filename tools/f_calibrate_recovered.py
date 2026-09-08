#!/usr/bin/env python3
"""F -- per-channel gain calibration of every RECOVERED record, replicating
hoa_derender/tools/b4_calibrate_hoa.py (same 20 s window, 20 ms hop, same LS fit
of |Y_c(az,el)| * W_rms against channel RMS) on the record's usable span.

The 20 s window starts at the beginning of the longest contiguous non-excluded run
of the record (b4 reads the first 20 s of the file; the recovered files are 314 s
containers or start with a seam, so the first usable run is the analogue).

Writes runs/f_calibration_recovered.json: {"seconds", "hop_ms", "rows": [{key,
group, id, g[36], r2[36], frames, window_s}]}. Expect NaN g on the 15 odd-in-z
channels for the elevation-0 expedition scenes (v1 gain_fallback handles them).
v1 uses a scene only if nanmedian(r2) >= 0.95.

    ~/bin/oomguard -m 6G -H 5G -n 15 -- env OMP_NUM_THREADS=4 python3 tools/f_calibrate_recovered.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

V1 = "/home/seung/mmhoa/hoa_derender"
sys.path.insert(0, V1)
sys.path.insert(0, os.path.join(V1, "tools"))
from b4_calibrate_hoa import frame_directions  # noqa: E402  (unchanged v1)
from spatial.conventions import sh_matrix       # noqa: E402  (unchanged v1)

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.dirname(HERE)


def usable_runs(rec):
    """Contiguous stretches of span_s minus exclude_s, longest first."""
    t0, t1 = rec["span_s"]; runs, cur = [], t0
    for a, b in rec["exclude_s"]:
        if b <= cur or a >= t1:
            continue
        if a > cur:
            runs.append((cur, min(a, t1)))
        cur = max(cur, b)
    if cur < t1:
        runs.append((cur, t1))
    return sorted(runs, key=lambda r: r[0] - r[1])


def calibrate(rec, seconds, hop_ms):
    """Verbatim b4_calibrate_hoa.main() body for one record, on its usable run."""
    runs = usable_runs(rec)
    if not runs:
        return None
    w0, w1 = runs[0]
    start = int(48000 * w0)
    h, sr = sf.read(rec["hoa"], start=start, frames=int(48000 * min(seconds, w1 - w0)), always_2d=True)
    hop = int(sr * hop_ms / 1000)
    az, el, amp = frame_directions(h, sr, hop)
    ok = np.isfinite(az) & (amp > np.nanmax(amp) * 0.05)
    if ok.sum() < 20:
        return None
    idx = np.where(ok)[0]
    n_ch = h.shape[1]
    rms = np.empty((len(idx), n_ch))
    for j, i in enumerate(idx):
        s = slice(i * hop, (i + 1) * hop)
        rms[j] = np.sqrt(np.mean(h[s] ** 2, axis=0))
    Y = np.stack([sh_matrix(az[i], el[i], 5) for i in idx])
    g = np.empty(n_ch); r2 = np.empty(n_ch)
    for c in range(n_ch):
        pred = np.abs(Y[:, c]) * rms[:, 0]
        den = float(pred @ pred)
        g[c] = float(pred @ rms[:, c]) / den if den > 0 else np.nan
        resid = rms[:, c] - g[c] * pred
        var = float(((rms[:, c] - rms[:, c].mean()) ** 2).sum())
        r2[c] = 1.0 - float((resid ** 2).sum()) / var if var > 0 else np.nan
    return {"key": rec["key"], "group": rec["group"], "id": rec["id"], "g": g.tolist(), "r2": r2.tolist(),
            "frames": int(len(idx)), "window_s": [round(w0, 3), round(w0 + len(h) / sr, 3)]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=os.path.join(V2, "data/splits/dml_pairs_recovered.json"))
    ap.add_argument("--out", default=os.path.join(V2, "runs/f_calibration_recovered.json"))
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--hop-ms", type=float, default=20.0)
    args = ap.parse_args()
    kept = json.load(open(args.split))["kept"]
    rows = []
    print("| key | window (s) | frames | median R^2 (all ch) | R^2 by degree 0..5 | g by degree 0..5 | pass >= 0.95 |")
    for rec in kept:
        row = calibrate(rec, args.seconds, args.hop_ms)
        if row is None:
            print(f"| {rec['key']} | -- | <20 usable frames | | | | NO |"); continue
        g = np.array(row["g"]); r2 = np.array(row["r2"])
        med = float(np.nanmedian(r2)); row["r2_median"] = round(med, 4); row["pass_r2"] = bool(med >= 0.95)
        rows.append(row)
        by = " ".join(f"{np.nanmedian(r2[n*n:(n+1)**2]):.2f}" for n in range(6))
        gb = " ".join(f"{np.nanmedian(g[n*n:(n+1)**2]):.2f}" for n in range(6))
        print(f"| {row['key']} | {row['window_s'][0]:.1f}-{row['window_s'][1]:.1f} | {row['frames']} | {med:.3f} | {by} | {gb} | "
              f"{'yes' if row['pass_r2'] else 'NO'} |", flush=True)
    with open(args.out, "w") as fh:
        json.dump({"seconds": args.seconds, "hop_ms": args.hop_ms, "rows": rows}, fh, indent=1)
    print(f"wrote {args.out}: {sum(r['pass_r2'] for r in rows)}/{len(rows)} pass nanmedian(r2) >= 0.95")


if __name__ == "__main__":
    sys.exit(main())
