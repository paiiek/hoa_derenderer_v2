#!/usr/bin/env python3
"""Re-spatialisation metric: de-render -> edit -> re-render, scored against the same
edit applied to the TRUE stems and trajectories (v1 `demo_respat.py` protocol; the
gap after 'identity' is what our errors cost a re-render, 'swap' charges cross-source
leakage where SI-SDR on stems cannot, 'orbit' stresses the moving-source encode).

The model's stems are used at their own scale (`snr`); `si_snr` additionally fits
one scalar per stem to its matched true stem before encoding and is labelled as such.
Arms: model (top-k queries), beam_oracle (true trajectory, matched-filter stems) so
the classical floor is on the same table.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from render.scenes import CTRL, SR, SpeechSceneDataset, stems_from_spec  # noqa: E402
from tools.g1_check import beam_readout, si_sdr  # noqa: E402
from tools.eval_synth import assoc_queries_to_tracks, dirs_to_ctrl, load_model  # noqa: E402
from spatial.render import render_moving  # noqa: E402  (v1)
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "hoa_derender", "tools"))
from demo_respat import edit_traj, encode_scene, snr_db  # noqa: E402
from b4_real_eval import classic_tracks  # noqa: E402  (v1 headline front end)

EDITS = ("identity", "swap", "orbit")


def match(est_stems, true_stems):
    c = np.array([[-si_sdr(e, t) for t in true_stems] for e in est_stems])
    r, cidx = linear_sum_assignment(np.nan_to_num(c, nan=1e3))
    order = np.empty(len(true_stems), int)
    order[cidx] = r
    return order                      # est index that serves true source j


def si_scale(ests, refs):
    """One least-squares scalar per stem against its matched true stem."""
    return [e * (float(e @ t) / (float(e @ e) + 1e-9)) for e, t in zip(ests, refs)]


def tracks_for(az_q, el_q, az_tr, el_tr):
    """Hand each query (aligned to true source j) the classical track nearest to it
    (one-to-one Hungarian on mean great-circle distance); a query left without a
    track keeps its own direction. Returns (az, el) of shape (k, n_ctrl)."""
    amap = assoc_queries_to_tracks(list(az_q), list(el_q), az_tr, el_tr)
    az = np.stack([az_tr[amap[j]] if j in amap else az_q[j] for j in range(len(az_q))])
    el = np.stack([el_tr[amap[j]] if j in amap else el_q[j] for j in range(len(el_q))])
    return az, el


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--split", default="validation_packed,dml_train")
    ap.add_argument("--seed0", type=int, default=30_000)
    ap.add_argument("--k", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
    ap.add_argument("--decompose", action="store_true",
                    help="D (docs/D_respat_prereg.md): add stem/trajectory-isolating arms and the "
                         "v1 classical-trajectory arms; the existing keys are computed unchanged")
    a = ap.parse_args()
    device = torch.device(a.device)
    model, step = load_model(a.ckpt, device)
    hop = model.stft.hop
    ds = SpeechSceneDataset(a.n, stems_from_spec(a.split), k=tuple(a.k), order=3, seed0=a.seed0)
    n_ctrl = int(round(ds.dur * CTRL)) + 1
    rows = []
    for i in range(a.n):
        scene, specs, drr = ds.scene(i)
        k = len(specs)
        x = scene.mixture
        t_ctrl = specs[0].t_ctrl[:n_ctrl]
        az_t = np.stack([s.az_deg[:n_ctrl] for s in specs]); el_t = np.stack([s.el_deg[:n_ctrl] for s in specs])
        true = [scene.dry[j] for j in range(k)]
        with torch.no_grad():
            out = model(torch.from_numpy(x.T.astype(np.float32)).unsqueeze(0).to(device))
        p = torch.sigmoid(out["exist"][0]).cpu().numpy()
        top = np.argsort(-p)[:k]
        stems = out["stems"][0].cpu().numpy()[top]
        az_m, el_m = dirs_to_ctrl(out["dirs"][0].cpu().numpy(), n_ctrl, hop)
        az_m, el_m = az_m[top], el_m[top]
        o = match(stems, true)
        stems, az_m, el_m = stems[o], az_m[o], el_m[o]       # now aligned to true source j
        beam = [beam_readout(x, 3, s.az_deg, s.el_deg, s.t_ctrl, SR) for s in specs]
        row = {"i": i, "k": k, "drr": -99.0 if drr is None else drr}
        cl = None
        if a.decompose:
            c = classic_tracks(x, k, 3, n_ctrl, tracker="soft", spec="nbmusic")   # v1 headline arm
            if c is not None:
                az_c, el_c, _ = c
                cl = (az_c, el_c)
                # beam read along the classical track; ordered by the track nearest each true source
                amap = assoc_queries_to_tracks(list(az_t), list(el_t), az_c, el_c)
                beam_c = [beam_readout(x, 3, az_c[amap[j]], el_c[amap[j]], t_ctrl, SR) for j in range(k)]
            row["classic_ok"] = c is not None
        for kind in EDITS:
            ea, ee = edit_traj(az_t, el_t, kind, t_ctrl)
            ref = encode_scene(true, ea, ee, t_ctrl, SR, 3)
            # model: its own trajectories, edited the same way
            ma, me = edit_traj(az_m, el_m, kind, t_ctrl)
            est = encode_scene(stems, ma, me, t_ctrl, SR, 3)
            row[f"model_{kind}"] = snr_db(ref, est)
            sc = [float(e @ t) / (float(e @ e) + 1e-9) for e, t in zip(stems, true)]
            est_si = encode_scene([e * s for e, s in zip(stems, sc)], ma, me, t_ctrl, SR, 3)
            row[f"model_si_{kind}"] = snr_db(ref, est_si)
            # beam floor: true trajectory (it is handed the path), matched-filter stems
            sc = [float(e @ t) / (float(e @ e) + 1e-9) for e, t in zip(beam, true)]
            est_b = encode_scene([e * s for e, s in zip(beam, sc)], ea, ee, t_ctrl, SR, 3)
            row[f"beam_si_{kind}"] = snr_db(ref, est_b)
            if a.decompose:
                stems_si = si_scale(stems, true)
                # stems wrong, trajectory right
                row[f"model_si_truetraj_{kind}"] = snr_db(ref, encode_scene(stems_si, ea, ee, t_ctrl, SR, 3))
                # stems right, trajectory wrong
                row[f"truestems_modeltraj_{kind}"] = snr_db(ref, encode_scene(true, ma, me, t_ctrl, SR, 3))
                if cl is not None:
                    az_c, el_c = cl
                    # hybrid system: model stems on the classical track nearest each query
                    ha, he = edit_traj(*tracks_for(az_m, el_m, az_c, el_c), kind, t_ctrl)
                    row[f"model_si_classictraj_{kind}"] = snr_db(ref, encode_scene(stems_si, ha, he, t_ctrl, SR, 3))
                    # classical trajectory error alone: true stems on the track nearest each true source
                    ca, ce = edit_traj(*tracks_for(az_t, el_t, az_c, el_c), kind, t_ctrl)
                    row[f"truestems_classictraj_{kind}"] = snr_db(ref, encode_scene(true, ca, ce, t_ctrl, SR, 3))
                    # post-hoc (not in the pre-stated table): hybrid with ORACLE query<->track pairing,
                    # to split the hybrid's shortfall into pairing error vs the two errors adding up
                    row[f"model_si_classictraj_oassoc_{kind}"] = snr_db(ref, encode_scene(stems_si, ca, ce, t_ctrl, SR, 3))
                    # pure v1 classical system: beam along the classical track, that track as trajectory
                    row[f"classic_si_{kind}"] = snr_db(ref, encode_scene(si_scale(beam_c, true), ca, ce, t_ctrl, SR, 3))
        rows.append(row)
        print(f"{i:3d} k={k} " + " ".join(f"{kk}={row[kk]:6.2f}" for kk in row if kk not in ("i", "k", "drr")), flush=True)

    def med(key):
        v = np.array([r[key] for r in rows], float); v = v[np.isfinite(v)]
        return float(np.median(v)) if v.size else None
    keys = [k for k in rows[0] if k not in ("i", "k", "drr")]
    summ = {"ckpt": a.ckpt, "step": step, "n": a.n, "median": {k: med(k) for k in keys}}
    out = a.out or os.path.join(ROOT, "runs", f"respat_{os.path.basename(os.path.dirname(a.ckpt))}_{step}.json")
    json.dump({"summary": summ, "rows": rows}, open(out, "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
