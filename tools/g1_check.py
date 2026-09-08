#!/usr/bin/env python3
"""G1: is the speech renderer sane, and how fast is it?

Three numbers, all written to runs/g1_check.json:
  * render seconds per 4 s scene (decides whether on-the-fly training is viable),
  * oracle-trajectory matched-filter beam SI-SDR per k and reverb bucket -- the
    classical floor the model must beat, measured the same way v1 measured it
    (`tools/separation_floor.py`: per-frame SH steering, overlap-add, SI-SDR vs dry),
  * mixture-W SI-SDR (the do-nothing floor).
A sane renderer gives beam >> mix-W for k=1 anechoic (>= 20 dB) and a monotone
drop with k and with lower DRR.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from render.scenes import CTRL, SR, LibriStems, SpeechSceneDataset  # noqa: E402
from spatial.conventions import sh_matrix  # noqa: E402  (v1, via render.scenes sys.path)

WIN, HOP = 0.080, 0.040


def si_sdr(est, ref):
    est = est - est.mean()
    ref = ref - ref.mean()
    d = float(ref @ ref)
    if d <= 0:
        return np.nan
    proj = (float(est @ ref) / d) * ref
    noise = est - proj
    pn = float(noise @ noise)
    return np.inf if pn <= 0 else 10 * np.log10(float(proj @ proj) / pn)


def beam_readout(x, order, az_ctrl, el_ctrl, t_ctrl, sr):
    """Per-frame matched-filter SH beam at the control-rate direction, overlap-added."""
    n = x.shape[0]
    nw, nh = int(WIN * sr), int(HOP * sr)
    win = np.hanning(nw)
    out = np.zeros(n)
    norm = np.zeros(n)
    for s in range(0, n - nw + 1, nh):
        tc = (s + nw / 2) / sr
        i = int(np.clip(round(tc * CTRL), 0, len(t_ctrl) - 1))
        if not (np.isfinite(az_ctrl[i]) and np.isfinite(el_ctrl[i])):
            continue
        y = sh_matrix(np.radians([az_ctrl[i]]), np.radians([el_ctrl[i]]), order)[0]
        y = y / np.linalg.norm(y)
        out[s:s + nw] += win * (x[s:s + nw] @ y)
        norm[s:s + nw] += win
    norm[norm == 0] = 1.0
    return out / norm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=64)
    ap.add_argument("--split", default="validation_packed")
    ap.add_argument("--order", type=int, default=3)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "g1_check.json"))
    a = ap.parse_args()

    stems = LibriStems(a.split)
    ds = SpeechSceneDataset(a.n, stems, order=a.order, seed0=10_000)
    rows, times = [], []
    for i in range(a.n):
        t0 = time.time()
        scene, specs, drr = ds.scene(i)
        times.append(time.time() - t0)
        x = scene.mixture
        for j, s in enumerate(specs):
            est = beam_readout(x, a.order, s.az_deg, s.el_deg, s.t_ctrl, SR)
            rows.append({
                "i": i, "k": len(specs), "drr": -99.0 if drr is None else drr,
                "t60": scene.reverb.t60 if scene.reverb else 0.0,
                "beam": si_sdr(est, scene.dry[j]),
                "mixW": si_sdr(x[:, 0], scene.dry[j]),
            })
        print(f"{i:3d} k={len(specs)} drr={rows[-1]['drr']:6.1f} beam={rows[-1]['beam']:6.2f} "
              f"mixW={rows[-1]['mixW']:6.2f} render={times[-1]:.2f}s", flush=True)

    def med(v):
        v = np.asarray(v, dtype=float)
        v = v[np.isfinite(v)]
        return float(np.median(v)) if v.size else None

    summary = {"render_s_per_scene_median": float(np.median(times)),
               "render_s_per_scene_mean": float(np.mean(times)), "n_scenes": a.n,
               "by_k": {}, "by_bucket": {}}
    for k in sorted({r["k"] for r in rows}):
        rk = [r for r in rows if r["k"] == k]
        summary["by_k"][k] = {"beam": med([r["beam"] for r in rk]),
                              "mixW": med([r["mixW"] for r in rk]), "n": len(rk)}
    for name, cond in [("anechoic", lambda r: r["drr"] == -99.0),
                       ("drr>=5", lambda r: r["drr"] >= 5.0),
                       ("drr<5", lambda r: -99.0 < r["drr"] < 5.0)]:
        rb = [r for r in rows if cond(r)]
        summary["by_bucket"][name] = {"beam": med([r["beam"] for r in rb]),
                                      "mixW": med([r["mixW"] for r in rb]), "n": len(rb)}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump({"summary": summary, "rows": rows}, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
