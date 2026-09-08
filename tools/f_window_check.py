#!/usr/bin/env python3
"""F -- window-level proof that the recovered records work with the UNCHANGED v1
loader `hoa_derender/tools/b4_real_eval.py::load_scene`.

For every record of data/splits/dml_pairs_recovered.json: slide 4 s windows every
2 s over span_s, skip windows that overlap any exclude_s interval, call
load_scene(rec, gains, 4.0, offset) with this scene's gains from
runs/f_calibration_recovered.json, and record the fraction of windows returned
(not None) and the distribution of the returned `align` peak (the loader's own
local cross-correlation peak; it drops a window below 0.3).

Controls: v1-accepted dialogue 1, 2, 3 (PRE, gains from v1
runs/b4_calibration_all.json), with exclude_s derived by the SAME rules
(f_recovered_pairs.record) so the returned fractions are comparable.

Expedition seam test: windows that CONTAIN the dropout block (honouring every other
exclusion) are run separately to show what the loader's +-1.5 s local alignment
does across a 1024-sample lag step; a replica of its alignment code additionally
reports which lag it locked onto (-1024 = pre-seam, -2048 = post-seam).

Must run with cwd = /home/seung/mmhoa/hoa_derender (the loader's CALIB path is
relative); no GPU is touched (CUDA_VISIBLE_DEVICES is cleared before torch loads).

    cd /home/seung/mmhoa/hoa_derender && CUDA_VISIBLE_DEVICES= \
      ~/bin/oomguard -m 6G -H 5G -n 15 -- env OMP_NUM_THREADS=4 \
      python3 /home/seung/mmhoa-hoa-derender-v2/mmhoa/hoa_derender_v2/tools/f_window_check.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import numpy as np
import soundfile as sf

V1 = "/home/seung/mmhoa/hoa_derender"
HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.dirname(HERE)
sys.path.insert(0, V1)
sys.path.insert(0, os.path.join(V1, "tools"))
sys.path.insert(0, HERE)
from b4_real_eval import load_scene  # noqa: E402  (unchanged v1 loader)
from f_recovered_pairs import record, EXP_PRE, DIA_PRE  # noqa: E402

WIN, HOP = 4.0, 2.0


def overlaps(t0, t1, ex):
    return any(a < t1 and b > t0 for a, b in ex)


def loader_lag_replica(rec, offset_s, seconds=WIN):
    """Lines 136-150 of b4_real_eval.load_scene, returning the lag it locks onto in
    the v1 sign convention (-1024 pre-seam / -2048 post-seam for expedition)."""
    info = sf.info(rec["hoa"]); sr = info.samplerate
    start = int(offset_s * sr); n = int(seconds * sr)
    h, _ = sf.read(rec["hoa"], start=start, frames=n, always_2d=True)
    lag = int(rec["lag"]); guard = int(1.5 * sr)
    d_start = max(0, start - lag - guard)
    d_all, _ = sf.read(rec["dry"], start=d_start, frames=n + 2 * guard, always_2d=True)
    d_all = d_all.mean(axis=1)
    w = h[:, 0] - h[:, 0].mean(); ref = d_all - d_all.mean(); L = len(ref)
    A = np.fft.rfft(ref, 2 * L); B = np.fft.rfft(np.pad(w, (0, L - len(w))), 2 * L)
    cc = np.fft.irfft(A * np.conj(B))[:L]
    shift = int(np.argmax(cc))
    peak = float(cc[shift] / (np.linalg.norm(ref) * np.linalg.norm(w) + 1e-20))
    return (d_start + shift) - start, peak          # v1 sign: w[n] ~ dry[n + lag], lag < 0


def sweep(rec, gains, offsets, tag):
    rows = []
    for t in offsets:
        out = load_scene(rec, gains, WIN, t)
        rows.append({"offset_s": round(t, 3), "returned": out is not None,
                     "align": round(float(out["align"]), 4) if out is not None else None})
    al = np.array([r["align"] for r in rows if r["returned"]], float)
    summ = {"tag": tag, "n_windows": len(rows), "n_returned": int(sum(r["returned"] for r in rows)),
            "frac_returned": round(float(np.mean([r["returned"] for r in rows])), 3) if rows else None,
            "align_min": round(float(al.min()), 4) if len(al) else None,
            "align_p10": round(float(np.percentile(al, 10)), 4) if len(al) else None,
            "align_median": round(float(np.median(al)), 4) if len(al) else None}
    return summ, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default=os.path.join(V2, "data/splits/dml_pairs_recovered.json"))
    ap.add_argument("--calib", default=os.path.join(V2, "runs/f_calibration_recovered.json"))
    ap.add_argument("--out", default=os.path.join(V2, "runs/f_window_check.json"))
    args = ap.parse_args()
    kept = json.load(open(args.split))["kept"]
    gains = {r["key"]: r["g"] for r in json.load(open(args.calib))["rows"]}
    v1_pairs = json.load(open(os.path.join(V1, "data/splits/dml_pairs.json")))["kept"]
    v1_gains = {(r["group"], r["id"]): r["g"] for r in json.load(open(os.path.join(V1, "runs/b4_calibration_all.json")))["rows"]}

    results = []
    # ---- controls: v1-accepted dialogue 1, 2, 3 with identically derived exclusions
    for sid in (1, 2, 3):
        v1rec = next(r for r in v1_pairs if r["group"] == "dialogue" and r["id"] == sid)
        rec, _ = record("dialogue", sid, f"dialogue{sid}", v1rec["dry"], v1rec["hoa"], "PRE",
                        "v1 accepted control", lag_hint=v1rec["lag"])
        rec["lag"] = v1rec["lag"]                          # exactly the v1 record's lag
        g = v1_gains[("dialogue", sid)]
        offs = [t for t in np.arange(rec["span_s"][0], rec["span_s"][1] - WIN + 1e-9, HOP)
                if not overlaps(t, t + WIN, rec["exclude_s"])]
        summ, rows = sweep(rec, g, offs, "control")
        summ.update({"key": rec["key"], "group": "dialogue", "id": sid, "span_s": rec["span_s"], "n_exclude": len(rec["exclude_s"])})
        results.append({"summary": summ, "windows": rows})
        print(f"  {rec['key']:14s} control   windows {summ['n_windows']:4d} returned {summ['n_returned']:4d} "
              f"({summ['frac_returned']}) align min/p10/med {summ['align_min']}/{summ['align_p10']}/{summ['align_median']}", flush=True)

    # ---- recovered records
    for rec in kept:
        g = gains[rec["key"]]
        offs = [t for t in np.arange(rec["span_s"][0], rec["span_s"][1] - WIN + 1e-9, HOP)
                if not overlaps(t, t + WIN, rec["exclude_s"])]
        summ, rows = sweep(rec, g, offs, "recovered")
        summ.update({"key": rec["key"], "group": rec["group"], "id": rec["id"], "source": rec["source"],
                     "span_s": rec["span_s"], "n_exclude": len(rec["exclude_s"])})
        entry = {"summary": summ, "windows": rows}
        line = (f"  {rec['key']:14s} {rec['source'][:10]:10s} windows {summ['n_windows']:4d} returned {summ['n_returned']:4d} "
                f"({summ['frac_returned']}) align min/p10/med {summ['align_min']}/{summ['align_p10']}/{summ['align_median']}")
        if rec["group"] == "expedition":
            # windows containing the seam, honouring every OTHER exclusion
            S = rec["seam_s"]; ex_no_seam = [iv for iv in rec["exclude_s"] if not (iv[0] <= S <= iv[1])]
            offs_s = [t for t in np.arange(S - 3.5, S - 0.5 + 1e-9, 0.5)
                      if t >= rec["span_s"][0] and t + WIN <= rec["span_s"][1] and not overlaps(t, t + WIN, ex_no_seam)]
            ssumm, srows = sweep(rec, g, offs_s, "seam")
            for r in srows:
                lag, pk = loader_lag_replica(rec, r["offset_s"])
                r["replica_lag"] = int(lag); r["replica_peak"] = round(pk, 4)
                r["pre_seam_frac"] = round((S - r["offset_s"]) / WIN, 3)
            lags = [r["replica_lag"] for r in srows]
            ssumm.update({"locked_lags": sorted(set(lags)),
                          "n_locked_pre": int(sum(abs(l + 1024) <= 8 for l in lags)),
                          "n_locked_post": int(sum(abs(l + 2048) <= 8 for l in lags))})
            entry["seam"] = {"summary": ssumm, "windows": srows}
            line += (f" | SEAM windows {ssumm['n_windows']} returned {ssumm['n_returned']} align min/med "
                     f"{ssumm['align_min']}/{ssumm['align_median']} locked pre/post {ssumm['n_locked_pre']}/{ssumm['n_locked_post']}")
        results.append(entry)
        print(line, flush=True)

    with open(args.out, "w") as fh:
        json.dump({"window_s": WIN, "hop_s": HOP, "loader": "hoa_derender/tools/b4_real_eval.py::load_scene (unchanged)",
                   "results": results}, fh, indent=1)
    rec_s = [e["summary"] for e in results if e["summary"]["tag"] == "recovered"]
    ctl_s = [e["summary"] for e in results if e["summary"]["tag"] == "control"]
    print(f"\nrecovered: {sum(s['n_returned'] for s in rec_s)}/{sum(s['n_windows'] for s in rec_s)} windows returned; "
          f"controls: {sum(s['n_returned'] for s in ctl_s)}/{sum(s['n_windows'] for s in ctl_s)}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    sys.exit(main())
