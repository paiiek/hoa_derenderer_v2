#!/usr/bin/env python3
"""Order-3-matched classical baseline vs the order-5 arm and the model (val only).

Read-only. Joins three stored JSONs window by window:

  runs/v1arm_val_s0_n80.json         v1 classical arm, order 5 (as shipped)
  runs/v1arm_val_s0_n80_order3.json  same command + `--degrade order=3`
  runs/final_dml_A.json              setA model eval (NUMBERS row V2-G2)

The three files come from the same split/seed/n, so rows correspond by index;
the join is verified by re-deriving `classic_cond` of the order-5 file and
comparing it with the value the model eval stored per row (must be identical).

No test/held-out read: every input is the DML *val* split.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V1_RUNS = "/home/seung/mmhoa/hoa_derender"
sys.path.insert(0, os.path.join(V1_RUNS, "tools"))
from analyse_joint_traj import boot  # noqa: E402  (repo bootstrap helper)


def _sdr(row):
    """v1 rows store classic_cond as a dict; eval_dml stores the scalar."""
    v = row["classic_cond"]
    return float(v["si_sdr"] if isinstance(v, dict) else v)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--order5", default=os.path.join(ROOT, "runs/v1arm_val_s0_n80.json"))
    ap.add_argument("--order3", default=os.path.join(ROOT, "runs/v1arm_val_s0_n80_order3.json"))
    ap.add_argument("--model", default=os.path.join(ROOT, "runs/final_dml_A.json"))
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/compare_order3.json"))
    a = ap.parse_args()

    o5 = json.load(open(a.order5))["rows"]
    o3 = json.load(open(a.order3))["rows"]
    md = json.load(open(a.model))["rows"]

    # --- join check -------------------------------------------------------
    key = lambda r: (tuple(r["ids"]), int(r["k"]), round(float(r["offset_s"]), 6))
    if not (len(o5) == len(o3) == len(md)):
        sys.exit(f"row counts differ: {len(o5)} / {len(o3)} / {len(md)}")
    for i, (r5, r3, rm) in enumerate(zip(o5, o3, md)):
        if key(r5) != key(r3) or key(r5) != key(rm):
            sys.exit(f"window {i} does not line up: {key(r5)} {key(r3)} {key(rm)}")
    drift = max(abs(_sdr(r5) - _sdr(rm)) for r5, rm in zip(o5, md))
    if drift > 1e-6:
        sys.exit(f"stored classic_cond disagrees between the v1 arm and the model eval: {drift}")

    c5 = np.array([_sdr(r) for r in o5])
    c3 = np.array([_sdr(r) for r in o3])
    mb = np.array([float(r["model_blind"]) for r in md])
    mk = np.array([float(r["model_k"]) for r in md])
    d5 = np.array([float(r["classic_deg"]) for r in o5])
    d3 = np.array([float(r["classic_deg"]) for r in o3])
    dmb = np.array([float(r["model_blind_deg"]) for r in md])

    B = lambda d: dict(zip(("median", "lo", "hi"), boot(d, n_boot=a.n_boot)))
    med = lambda v: float(np.median(v[np.isfinite(v)]))

    out = {
        "inputs": {"order5": a.order5, "order3": a.order3, "model": a.model},
        "n": len(o5),
        "n_boot": a.n_boot,
        "join": {"max_classic_cond_drift_db": float(drift)},
        "median": {
            "classic_order5_db": med(c5), "classic_order3_db": med(c3),
            "model_blind_db": med(mb), "model_k_db": med(mk),
            "classic_order5_deg": med(d5), "classic_order3_deg": med(d3),
            "model_blind_deg": med(dmb),
        },
        "paired": {
            "classic_order3_minus_order5_db": B(c3 - c5),
            "model_blind_minus_classic_order3_db": B(mb - c3),
            "model_blind_minus_classic_order5_db": B(mb - c5),
            "model_k_minus_classic_order3_db": B(mk - c3),
            "classic_order3_minus_order5_deg": B(d3 - d5),
            "model_blind_minus_classic_order3_deg": B(dmb - d3),
        },
        "wins": {
            "model_blind_gt_classic_order3": int(np.sum(mb > c3)),
            "model_blind_gt_classic_order5": int(np.sum(mb > c5)),
            "classic_order3_gt_order5": int(np.sum(c3 > c5)),
        },
    }
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
