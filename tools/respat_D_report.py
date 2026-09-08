#!/usr/bin/env python3
"""D report (docs/D_respat_prereg.md): which error breaks a re-render, the stems or
the trajectory?  Reads `tools/respat.py --decompose` output; per-edit medians per
arm, paired scene-level median differences with the bootstrap CI `eval_dml` uses
(`analyse_joint_traj.boot`), split by k.  Prints markdown and writes a JSON."""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "hoa_derender", "tools"))
from analyse_joint_traj import boot  # noqa: E402

ARMS = ["model_si", "model_si_truetraj", "truestems_modeltraj", "model_si_classictraj",
        "model_si_classictraj_oassoc", "truestems_classictraj", "classic_si", "beam_si"]
DIFFS = [("model_si_truetraj", "model_si", "fix trajectory (stem error alone remains)"),
         ("truestems_modeltraj", "model_si", "fix stems (trajectory error alone remains)"),
         ("model_si_classictraj", "model_si", "hybrid: classical trajectory under model stems"),
         ("model_si_classictraj", "classic_si", "hybrid vs pure classical system"),
         ("model_si_classictraj_oassoc", "model_si_classictraj", "POST-HOC: oracle pairing minus direction pairing"),
         ("model_si_truetraj", "beam_si", "model stems vs beam stems, both on the true path")]
EDITS = ("identity", "swap", "orbit")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="runs/respat_D_setA_38000.json")
    ap.add_argument("--out", default="runs/respat_D_report.json")
    a = ap.parse_args()
    rows = json.load(open(a.json))["rows"]
    rows = [r for r in rows if r.get("classic_ok", True)]
    out = {"n": len(rows), "k_counts": {}, "median": {}, "paired": {}}
    for k in sorted(set(r["k"] for r in rows)):
        out["k_counts"][str(k)] = sum(r["k"] == k for r in rows)

    def med(key, sub):
        v = np.array([r[key] for r in sub if key in r], float); v = v[np.isfinite(v)]
        return float(np.median(v)) if v.size else float("nan")

    subsets = {"all": rows} | {f"k={k}": [r for r in rows if r["k"] == k] for k in sorted(set(r["k"] for r in rows))}
    print(f"# D — re-spatialisation decomposition, n={len(rows)} scenes, k counts {out['k_counts']}\n")
    for e in EDITS:
        print(f"## edit = {e}\n")
        print("| arm | " + " | ".join(subsets) + " |")
        print("|---|" + "---|" * len(subsets))
        for arm in ARMS:
            key = f"{arm}_{e}"
            vals = {s: med(key, sub) for s, sub in subsets.items()}
            out["median"][key] = vals
            print(f"| `{arm}` | " + " | ".join(f"{v:6.2f}" for v in vals.values()) + " |")
        print()
        print("| paired median diff [95% CI], scenes | " + " | ".join(subsets) + " |")
        print("|---|" + "---|" * len(subsets))
        for x, y, label in DIFFS:
            cells = []
            for s, sub in subsets.items():
                d = [r[f"{x}_{e}"] - r[f"{y}_{e}"] for r in sub if f"{x}_{e}" in r and f"{y}_{e}" in r]
                m, lo, hi = boot(d)
                out["paired"][f"{x}-{y}_{e}_{s}"] = [m, lo, hi]
                cells.append(f"{m:+6.2f} [{lo:+.2f}, {hi:+.2f}]")
            print(f"| {label} (`{x}` − `{y}`) | " + " | ".join(cells) + " |")
        print()
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
