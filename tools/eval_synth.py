#!/usr/bin/env python3
"""G2a: the set model against the classical floors on synthetic val scenes.

Arms, all scored on the SAME scenes with the SAME PIT SI-SDR:
  mixW            the omni channel (do-nothing)
  beam_oracle     matched-filter SH beam steered by the TRUE trajectory (v1 floor)
  beam_classic    the same beam steered by v1's best front end
                  (narrowband MUSIC + soft linker), handed k
  model_k         set model, top-k queries by existence (handed k)
  model_blind     set model, queries with p(exist) > 0.5 (count predicted)
Angular error = per-frame Hungarian (v1 convention) against the true trajectory.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from itertools import permutations, product

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
from render.scenes import CTRL, SR, SpeechSceneDataset, stems_from_spec  # noqa: E402
from tools.g1_check import beam_readout, si_sdr  # noqa: E402
from v2model.setnet import SetDerenderer  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "hoa_derender", "tools"))
from b4_real_eval import angular_error_deg, classic_tracks, frame_hungarian_deg  # noqa: E402
from scipy.optimize import linear_sum_assignment  # noqa: E402


# ---------------------------------------------------------------- combined arm
# The system a paper would ship: stems from the set model, trajectories from v1's
# classical front end, CONSISTENTLY PAIRED. The pairing is the whole question --
# a track is only useful if it is attached to the stem of the same source -- so
# these helpers keep the assignment explicit and score it without a second,
# forgiving Hungarian pass.

def mean_gc_deg(az_a, el_a, az_b, el_b):
    """Mean over frames of the great-circle distance between two trajectories."""
    return float(np.nanmean([angular_error_deg(az_a[f], el_a[f], az_b[f], el_b[f])
                             for f in range(len(az_a))]))


def paired_deg(az_ref, el_ref, az_est, el_est):
    """`frame_hungarian_deg`'s statistic with the assignment FIXED (row j <-> row j).

    Same reduction (median over frames of the mean over sources) so the number is
    on the same scale as `classic_deg`, but the ordering is not free: a track
    handed to the wrong stem is charged.
    """
    n = az_ref.shape[1]
    errs = [float(np.mean([angular_error_deg(az_ref[j, f], el_ref[j, f],
                                             az_est[j, f], el_est[j, f])
                           for j in range(az_ref.shape[0])])) for f in range(n)]
    return float(np.nanmedian(errs))


def assoc_queries_to_tracks(az_q, el_q, az_tr, el_tr):
    """Hungarian, one-to-one, on mean great-circle distance. Returns {q: track}."""
    if len(az_q) == 0 or len(az_tr) == 0:
        return {}
    cost = np.array([[mean_gc_deg(az_q[i], el_q[i], az_tr[j], el_tr[j])
                      for j in range(len(az_tr))] for i in range(len(az_q))])
    r, c = linear_sum_assignment(np.nan_to_num(cost, nan=180.0))
    return {int(i): int(j) for i, j in zip(r, c)}


def nearest_track(az_ref_j, el_ref_j, az_tr, el_tr):
    """Index of the classical track closest to one reference trajectory."""
    d = [mean_gc_deg(az_ref_j, el_ref_j, az_tr[j], el_tr[j]) for j in range(len(az_tr))]
    return int(np.argmin(d))


def combined_arm(perm, az_m, el_m, sel, az_tr, el_tr, az_ref, el_ref):
    """Score one combined arm.

    `perm[j]` is the index INTO `sel` of the query the SI-SDR matching gave to
    reference j (the convention of `score_arm`/`pit_score`). Each selected query
    is assigned a classical track by direction; the stem's own reference then
    receives that track. Unassigned queries fall back to the model's direction.
    Returns (paired deg, free-ordering deg, association accuracy).
    """
    qs = list(sel)
    amap = assoc_queries_to_tracks([az_m[q] for q in qs], [el_m[q] for q in qs], az_tr, el_tr)
    az_c, el_c, hits = [], [], []
    for j, pj in enumerate(perm):
        q = int(pj)
        if q in amap:
            t = amap[q]
            az_c.append(az_tr[t]); el_c.append(el_tr[t])
            hits.append(t == nearest_track(az_ref[j], el_ref[j], az_tr, el_tr))
        else:                                    # no track left: keep the model's own
            az_c.append(az_m[qs[q]]); el_c.append(el_m[qs[q]])
    az_c = np.stack(az_c); el_c = np.stack(el_c)
    return (paired_deg(az_ref, el_ref, az_c, el_c),
            float(frame_hungarian_deg(az_ref, el_ref, az_c, el_c)),
            float(np.mean(hits)) if hits else float("nan"))


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = SetDerenderer(n_queries=ck["n_queries"], **ck["cfg"]).to(device)
    m.load_state_dict(ck["model"]); m.eval()
    return m, ck["step"]


def assignments(k_out, k_ref):
    if k_out >= k_ref:
        return [p[:k_ref] for p in permutations(range(k_out), k_ref)]
    return list(product(range(k_out), repeat=k_ref))


def pit_score(ests, refs):
    """Best assignment of estimates (k_out,T) to refs (k_ref,T); mean SI-SDR."""
    if len(ests) == 0:
        return -np.inf, None
    best = None
    for asg in assignments(len(ests), len(refs)):
        v = float(np.mean([si_sdr(ests[a], refs[j]) for j, a in enumerate(asg)]))
        if best is None or v > best[0]:
            best = (v, asg)
    return best


def dirs_to_ctrl(dirs, n_ctrl, hop):
    """(Nq,T',3) unit -> az/el (Nq,n_ctrl) degrees at the control grid."""
    t = np.arange(n_ctrl) / CTRL
    idx = np.clip(np.round(t * SR / hop).astype(int), 0, dirs.shape[1] - 1)
    d = dirs[:, idx]
    az = np.degrees(np.arctan2(d[..., 1], d[..., 0]))
    el = np.degrees(np.arcsin(np.clip(d[..., 2], -1, 1)))
    return az, el


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--split", default="validation_packed,dml_train")
    ap.add_argument("--seed0", type=int, default=20_000)
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=None)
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
        x = scene.mixture                              # (T,16)
        dry = [scene.dry[j] for j in range(k)]
        az_t = np.stack([s.az_deg[:n_ctrl] for s in specs]); el_t = np.stack([s.el_deg[:n_ctrl] for s in specs])
        row = {"i": i, "k": k, "drr": -99.0 if drr is None else drr, "t60": scene.reverb.t60 if scene.reverb else 0.0}
        row["mixW"] = float(np.mean([si_sdr(x[:, 0], d) for d in dry]))
        row["beam_oracle"] = float(np.mean([si_sdr(beam_readout(x, 3, s.az_deg, s.el_deg, s.t_ctrl, SR), d)
                                            for s, d in zip(specs, dry)]))
        cl = classic_tracks(x, k, 3, n_ctrl, tracker="soft", spec="nbmusic")
        if cl is not None:
            az_c, el_c, _ = cl
            t_ctrl = specs[0].t_ctrl[:n_ctrl]
            ests = [beam_readout(x, 3, az_c[j], el_c[j], t_ctrl, SR) for j in range(k)]
            row["beam_classic"] = pit_score(ests, dry)[0]
            row["classic_deg"] = float(frame_hungarian_deg(az_t, el_t, az_c, el_c))
        with torch.no_grad():
            out = model(torch.from_numpy(x.T.astype(np.float32)).unsqueeze(0).to(device))
        p = torch.sigmoid(out["exist"][0]).cpu().numpy()
        stems = out["stems"][0].cpu().numpy(); dirs = out["dirs"][0].cpu().numpy()
        az_m, el_m = dirs_to_ctrl(dirs, n_ctrl, hop)
        top = np.argsort(-p)[:k]
        sc, asg = pit_score([stems[q] for q in top], dry)
        row["model_k"] = sc
        row["model_k_deg"] = float(frame_hungarian_deg(az_t, el_t, az_m[top], el_m[top]))
        sel = np.where(p > 0.5)[0]
        row["k_hat"] = int(len(sel))
        row["model_blind"] = pit_score([stems[q] for q in sel], dry)[0] if len(sel) else -np.inf
        row["model_blind_deg"] = float(frame_hungarian_deg(az_t, el_t, az_m[sel], el_m[sel])) if len(sel) else 180.0
        # selection oracle: the best k-subset of ALL queries, chosen by SI-SDR against
        # the references (tools/eval_oracle_sel.py's arm on synthetic scenes). The gap to
        # model_k is what the existence RANKING costs, separately from the separation.
        sc_o, asg_o = pit_score(list(stems), dry)
        row["model_oracle_sel"] = sc_o
        row["model_oracle_sel_deg"] = float(frame_hungarian_deg(az_t, el_t, az_m[list(asg_o)], el_m[list(asg_o)]))
        row["sel_match"] = bool(set(asg_o) == set(int(q) for q in top))
        # combined arm: model stems + classical tracks, consistently paired
        if cl is not None:
            row["combined_k_deg"], row["combined_k_deg_free"], row["combined_k_assoc_acc"] = \
                combined_arm(asg, az_m, el_m, top, az_c, el_c, az_t, el_t)
            if len(sel):
                _, asg_b = pit_score([stems[q] for q in sel], dry)
                row["combined_deg"], row["combined_deg_free"], row["combined_assoc_acc"] = \
                    combined_arm(asg_b, az_m, el_m, sel, az_c, el_c, az_t, el_t)
        rows.append(row)
        print(f"{i:3d} k={k} khat={row['k_hat']} mixW={row['mixW']:6.2f} oracle={row['beam_oracle']:6.2f} "
              f"classic={row.get('beam_classic', float('nan')):6.2f} model_k={row['model_k']:6.2f} "
              f"blind={row['model_blind']:6.2f} deg cl/m={row.get('classic_deg', float('nan')):5.1f}/{row['model_k_deg']:5.1f}", flush=True)

    def med(key, cond=lambda r: True):
        v = np.array([r[key] for r in rows if key in r and cond(r)], float)
        v = v[np.isfinite(v)]
        return float(np.median(v)) if v.size else None

    keys = ["mixW", "beam_oracle", "beam_classic", "model_k", "model_blind", "classic_deg", "model_k_deg", "model_blind_deg",
            "combined_deg", "combined_deg_free", "combined_assoc_acc", "combined_k_deg", "combined_k_deg_free", "combined_k_assoc_acc",
            "model_oracle_sel", "model_oracle_sel_deg"]
    summ = {"ckpt": a.ckpt, "step": step, "n": a.n,
            "median": {k: med(k) for k in keys},
            "by_k": {k: {kk: med(kk, lambda r, k=k: r["k"] == k) for kk in keys} for k in a.k},
            "k_acc": float(np.mean([r["k_hat"] == r["k"] for r in rows])),
            "sel_match_rate": float(np.mean([r["sel_match"] for r in rows])),
            "paired_median_oracle_sel_minus_model_k_db": float(np.median(
                [r["model_oracle_sel"] - r["model_k"] for r in rows]))}
    # paired deltas vs the classical arm
    d = np.array([r["model_k"] - r["beam_classic"] for r in rows if "beam_classic" in r and np.isfinite(r["model_k"])])
    rng = np.random.default_rng(0)
    boots = [np.mean(rng.choice(d, len(d))) for _ in range(4000)]
    summ["paired_model_k_minus_classic_mean"] = [float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
    out = a.out or os.path.join(ROOT, "runs", f"eval_synth_{os.path.basename(os.path.dirname(a.ckpt))}_{step}.json")
    json.dump({"summary": summ, "rows": rows}, open(out, "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
