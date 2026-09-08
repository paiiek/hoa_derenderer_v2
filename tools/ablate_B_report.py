#!/usr/bin/env python3
"""B ablation table (docs/B_ablation_prereg.md): each ablation vs the setA baseline on
the SAME DML-val windows and the same synthetic scenes.  Primary = paired scene-level
median of `model_blind` (ablation - setA) with the bootstrap CI `eval_dml` uses
(`analyse_joint_traj.boot`); CI excluding 0 -> "differs", else "indistinguishable".
Secondary = k_acc (k=3 over-count), strict when present, synth model_k, angle.
No adoption decision is made here."""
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

ABL = {"abl_noang": "w_ang 0 (no direction loss)", "abl_q4": "4 queries (= kmax)",
       "abl_l2": "2 GridNet blocks (cfg A2)", "abl_half": "18 000 scenes (half)"}


def load(p):
    return json.load(open(p)) if os.path.exists(p) else None


def paired(rows_a, rows_b, key):
    assert len(rows_a) == len(rows_b)
    for x, y in zip(rows_a, rows_b):
        assert x.get("ids") == y.get("ids") and x["k"] == y["k"], "windows differ"
    return boot([x[key] - y[key] for x, y in zip(rows_a, rows_b)])


def fmt(m):
    return "n/a" if m is None or not np.isfinite(m[0]) else f"{m[0]:+.2f} [{m[1]:+.2f}, {m[2]:+.2f}]"


def k_stats(rows):
    acc = float(np.mean([r["k_hat"] == r["k"] for r in rows]))
    k3 = [r for r in rows if r["k"] == 3]
    over3 = sum(r["k_hat"] > 3 for r in k3)
    acc3 = float(np.mean([r["k_hat"] == 3 for r in k3])) if k3 else float("nan")
    return acc, acc3, over3, len(k3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dml", default="runs/final_dml_A.json")
    ap.add_argument("--base-synth", default="runs/final_synth_A.json")
    ap.add_argument("--names", nargs="+", default=list(ABL))
    ap.add_argument("--dml-pattern", default="runs/eval_dml_val_{}_final.json")
    ap.add_argument("--synth-pattern", default="runs/eval_synth_{}_final.json")
    ap.add_argument("--base-strict", default="runs/eval_dml_val_combined_softbd_strict_setA_38000.json",
                    help="same 80 windows, carries model_blind_strict for setA (final_dml_A.json predates strict)")
    ap.add_argument("--out", default="runs/ablate_B_report.json")
    a = ap.parse_args()
    base_d, base_s = load(a.base_dml), load(a.base_synth)
    bd = base_d["rows"]
    bs = load(a.base_strict)
    if bs and not all("model_blind_strict" in r for r in bd):
        for x, y in zip(bd, bs["rows"]):
            assert x["ids"] == y["ids"] and abs(x["model_blind"] - y["model_blind"]) < 1e-6, "strict file is not the same windows"
            x["model_blind_strict"] = y["model_blind_strict"]
    out = {"base": {"dml": a.base_dml, "synth": a.base_synth, "step": base_d["summary"]["step"]}, "runs": {}}
    acc, acc3, over3, n3 = k_stats(bd)
    print(f"# B ablations vs setA@{base_d['summary']['step']} (DML val n={len(bd)}, synth n={base_s['summary']['n'] if base_s else '?'})\n")
    print("| run | change | step | DML val model_blind median | paired Δ vs setA (median [95% CI]) | verdict | k_acc (k=3 acc / over-count) | strict Δ | synth model_k (Δ) | angle model_blind° (Δ) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    print(f"| setA | baseline | {base_d['summary']['step']} | {base_d['summary']['median']['model_blind']:.2f} | — | — | "
          f"{acc:.2f} ({acc3:.2f} / {over3}/{n3}) | — | {base_s['summary']['median']['model_k']:.2f} | {base_d['summary']['median']['model_blind_deg']:.1f} |")
    for name in a.names:
        d, s = load(a.dml_pattern.format(name)), load(a.synth_pattern.format(name))
        if d is None:
            print(f"| {name} | {ABL.get(name, name)} | — | *pending* | | | | | | |")
            continue
        r = d["rows"]
        pm = paired(r, bd, "model_blind")
        verdict = "differs" if (pm[1] > 0 or pm[2] < 0) else "indistinguishable"
        acc, acc3, over3, n3 = k_stats(r)
        st = fmt(paired(r, bd, "model_blind_strict")) if all("model_blind_strict" in x for x in r + bd) else "n/a"
        sy = f"{s['summary']['median']['model_k']:.2f} ({s['summary']['median']['model_k'] - base_s['summary']['median']['model_k']:+.2f})" if s and base_s else "pending"
        ang = paired(r, bd, "model_blind_deg")
        out["runs"][name] = {"step": d["summary"]["step"], "median_model_blind": d["summary"]["median"]["model_blind"],
                             "paired_model_blind_minus_setA": pm, "verdict": verdict, "k_acc": acc, "k3_acc": acc3,
                             "k3_over": over3, "n_k3": n3, "synth_model_k": s and s["summary"]["median"]["model_k"],
                             "paired_deg_minus_setA": ang,
                             "paired_model_k_minus_setA": paired(r, bd, "model_k")}
        print(f"| {name} | {ABL.get(name, name)} | {d['summary']['step']} | {d['summary']['median']['model_blind']:.2f} | {fmt(pm)} | **{verdict}** | "
              f"{acc:.2f} ({acc3:.2f} / {over3}/{n3}) | {st} | {sy} | {d['summary']['median']['model_blind_deg']:.1f} ({fmt(ang)}) |")
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
