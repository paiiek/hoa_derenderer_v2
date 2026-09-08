#!/usr/bin/env python3
"""Is a low DML score a SEPARATION failure or a SELECTION failure?

`tools/eval_dml.py` scores the model's `model_k` arm by taking the top-k queries
by existence probability. If the stems are good but the existence head ranks the
wrong queries first, that arm is charged for a decision, not for the separation.

This tool reruns eval_dml's val loop on the SAME windows (same v1 arm JSON, same
scene ids, offsets, equal-RMS policy and loader) and adds one arm:

  model_oracle_sel   the best k-subset of the N_q query stems, chosen by SI-SDR
                     against the references (uPIT-style selection oracle).

`model_k` is recomputed here too and must reproduce the stored eval_dml number --
the two arms differ only in WHICH queries are handed to v1's `score_arm`.

The gap model_oracle_sel - model_k is the price of the existence ranking; the gap
model_oracle_sel - classic_cond says whether the stems themselves ever beat v1.

Read-only, val only: this tool has no test path at all.
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
V1 = os.path.join(os.path.dirname(ROOT), "hoa_derender")
V1_RUNS = "/home/seung/mmhoa/hoa_derender"
sys.path.insert(0, ROOT)
sys.path.insert(0, V1)
sys.path.insert(0, os.path.join(V1, "tools"))
from tools.eval_synth import dirs_to_ctrl, load_model  # noqa: E402
from tools.eval_dml import score_arm_perm  # noqa: E402
from b4_real_eval import (CTRL_FPS, DUR, SPLIT, calib_rows, frame_hungarian_deg,  # noqa: E402
                          load_scene, score_arm, to_ctrl)
from analyse_joint_traj import boot  # noqa: E402


def oracle_subset(stems, dry_t, k, device):
    """Best k-subset of the N_q stems under v1's own `score_arm`.

    Injective by construction (a subset of distinct queries, then score_arm's
    permutation search over equal counts), so no query answers two sources.
    """
    best = None
    for sub in itertools.combinations(range(stems.shape[0]), k):
        y = torch.from_numpy(stems[list(sub)]).float().unsqueeze(0).to(device)
        sd = score_arm(y, dry_t, k)["si_sdr"]
        if best is None or sd > best[0]:
            best = (float(sd), tuple(sub))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--side", default="val", choices=["val"])   # val only, by design
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--k", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--v1-json", default=os.path.join(ROOT, "runs", "v1arm_val_s0_n80.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    v1 = json.load(open(a.v1_json))
    device = torch.device(a.device)
    model, step = load_model(a.ckpt, device)
    hop = model.stft.hop
    cwd = os.getcwd(); os.chdir(V1_RUNS)
    kept = {r["id"]: r for r in json.load(open(SPLIT))["kept"] if r["group"] == "dialogue"}
    calib = {r["id"]: r for r in calib_rows()}
    n_ctrl = int(DUR * CTRL_FPS) + 1
    rows = []
    for r in v1["rows"]:
        ids, k = r["ids"], r["k"]
        offs = r.get("offsets", [r["offset_s"]] * k)
        parts = [load_scene(kept[i], calib[i]["g"], DUR, float(o)) for i, o in zip(ids, offs)]
        if any(p is None for p in parts):
            print("could not rebuild", ids, flush=True); continue
        rms = [float(np.sqrt(np.mean(p["hoa"][:, 0] ** 2))) for p in parts]
        scale = [1.0] * k if r.get("levels") == "authored" else [rms[0] / x for x in rms]
        mix = sum(p["hoa"] * s for p, s in zip(parts, scale))
        dry = np.stack([p["dry"][: len(mix)] * s for p, s in zip(parts, scale)])
        az_ref = np.stack([to_ctrl(p["az"], n_ctrl) for p in parts])
        el_ref = np.stack([to_ctrl(p["el"], n_ctrl) for p in parts])
        x = torch.from_numpy(mix[:, :16].T.astype(np.float32)).unsqueeze(0).to(device)
        with torch.no_grad():
            out = model(x)
        p = torch.sigmoid(out["exist"][0]).cpu().numpy()
        stems = out["stems"][0].cpu().numpy(); dirs = out["dirs"][0].cpu().numpy()
        az_m, el_m = dirs_to_ctrl(dirs, n_ctrl, hop)
        dry_t = torch.from_numpy(dry).float().unsqueeze(0).to(device)

        top = np.argsort(-p)[:k]
        y = torch.from_numpy(stems[top]).float().unsqueeze(0).to(device)
        model_k = score_arm(y, dry_t, k)["si_sdr"]
        sd_k, _ = score_arm_perm(y, dry_t, k)
        assert abs(sd_k - model_k) < 1e-6
        sd_o, sub = oracle_subset(stems, dry_t, k, device)
        sel_o = np.array(sub)
        row = {"ids": ids, "k": k, "offset_s": r["offset_s"],
               "classic_cond": r["classic_cond"]["si_sdr"], "classic_deg": r["classic_deg"],
               "oracle_ref": r["oracle_ref"]["si_sdr"],
               "p_exist": [float(v) for v in p],
               "top_k": [int(v) for v in top], "oracle_sel": [int(v) for v in sel_o],
               "model_k": float(model_k), "model_oracle_sel": float(sd_o),
               "model_k_deg": float(frame_hungarian_deg(az_ref, el_ref, az_m[top], el_m[top])),
               "model_oracle_sel_deg": float(frame_hungarian_deg(az_ref, el_ref, az_m[sel_o], el_m[sel_o])),
               "sel_match": bool(set(top.tolist()) == set(sel_o.tolist()))}
        rows.append(row)
        print(f"{len(rows):3d} k={k} classic={row['classic_cond']:6.2f} model_k={row['model_k']:6.2f} "
              f"oracle_sel={row['model_oracle_sel']:6.2f} top={row['top_k']} orc={row['oracle_sel']} "
              f"match={row['sel_match']}", flush=True)
    os.chdir(cwd)

    def med(key):
        v = np.array([r[key] for r in rows], float); v = v[np.isfinite(v)]
        return float(np.median(v)) if v.size else None

    summ = {
        "ckpt": a.ckpt, "step": step, "side": a.side, "n": len(rows), "v1_json": a.v1_json,
        "median": {k: med(k) for k in ["classic_cond", "oracle_ref", "model_k", "model_oracle_sel",
                                       "classic_deg", "model_k_deg", "model_oracle_sel_deg"]},
        "paired_median_oracle_sel_minus_classic_db":
            boot([r["model_oracle_sel"] - r["classic_cond"] for r in rows]),
        "paired_median_oracle_sel_minus_model_k_db":
            boot([r["model_oracle_sel"] - r["model_k"] for r in rows]),
        "paired_median_model_k_minus_classic_db":
            boot([r["model_k"] - r["classic_cond"] for r in rows]),
        "sel_match_rate": float(np.mean([r["sel_match"] for r in rows])) if rows else None,
    }
    json.dump({"summary": summ, "rows": rows}, open(a.out, "w"), indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
