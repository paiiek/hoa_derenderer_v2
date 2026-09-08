#!/usr/bin/env python3
"""Step 4: paired scene-level report for the DeepASA transfer probe (docs/E_deepasa_prereg.md).

Exactly the four pre-registered comparisons on the report scenes (40..199), each as
the median of the per-scene paired difference with the block-bootstrap CI of
mmhoa/hoa_derender/tools/analyse_joint_traj.py::boot (median, 4000 resamples, seed 0):
  (1) deepasa_k     - model_k          (2) deepasa_blind - model_blind
  (3) k_acc for both (+ mean-bootstrap CI of the paired indicator difference)
  (4) deepasa_k     - beam_classic
plus the 24-ordering spread on the tuning scenes, DeepASA's own median SI-SDR by k,
and (reference only) the DoA medians. Writes runs/deepasa_probe_report.md.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(ROOT), "hoa_derender", "tools"))
from analyse_joint_traj import boot  # noqa: E402


def fin(v):
    v = np.asarray(v, float)
    return v[np.isfinite(v)]


def med(v):
    v = fin(v)
    return float(np.median(v)) if v.size else float("nan")


def boot_mean(d, n_boot=4000, seed=0):
    d = fin(d)
    rng = np.random.default_rng(seed)
    b = np.array([np.mean(rng.choice(d, size=len(d), replace=True)) for _ in range(n_boot)])
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def fmt(t, unit="dB"):
    return f"{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}] {unit}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ours", default=os.path.join(ROOT, "runs", "final_synth_A.json"))
    ap.add_argument("--report", default=os.path.join(ROOT, "runs", "deepasa_probe_report.json"))
    ap.add_argument("--tuning", default=os.path.join(ROOT, "runs", "deepasa_probe_tuning.json"))
    ap.add_argument("--micref", default=os.path.join(ROOT, "runs", "deepasa_probe_report_micref.json"))
    ap.add_argument("--out", default=os.path.join(ROOT, "runs", "deepasa_probe_report.md"))
    a = ap.parse_args()
    ours = {r["i"]: r for r in json.load(open(a.ours))["rows"]}
    rep = json.load(open(a.report)); tun = json.load(open(a.tuning))
    rows = rep["rows"]
    pairs = [(r, ours[r["i"]]) for r in rows if r["i"] in ours]
    assert all(r["k"] == o["k"] for r, o in pairs), "scene pairing broken (k differs)"
    n = len(pairs)
    L = []
    L.append(f"# DeepASA transfer probe — report scenes {rep['scenes'][0]}..{rep['scenes'][1]} (n={n}), paired with `final_synth_A.json`\n")
    L.append("Pre-registered rule: docs/E_deepasa_prereg.md. **Transfer probe only — no adoption decision, no "
             "'the public model lost' claim.** DeepASA (NeurIPS'25, ASA2+CoI public weights) run on the same 200 synthetic "
             "scenes after converting our HOA3 (ACN/SN3D) mixtures to its input contract: 4 open-sphere omni mics on a "
             "regular tetrahedron, r = 4.2 cm, by order-3 plane-wave expansion (exact to ~3.4 kHz at -20 dB, -10 dB at "
             "~4.9 kHz; wrong above), 16 kHz, 4 s. Mic ordering = best of the 24 label permutations on scenes 0..39 "
             "(oracle choice, favourable to DeepASA); ASA2's array orientation is unpublished. Scores use OUR conventions "
             "(PIT SI-SDR of the mic-0 stem vs our dry stem; k-oracle = top-k slots by activity; blind = slots with any "
             "active frame).\n")
    L.append(f"Chosen ordering: perm {rep['chosen_perm']} (LFU,RFD,LBD,RBU -> DeepASA mic 0..3).\n")

    # ---- the four pre-registered comparisons
    d1 = [r["deepasa_k"] - o["model_k"] for r, o in pairs]
    d2 = [r["deepasa_blind"] - o["model_blind"] for r, o in pairs]
    n2 = int(np.isfinite(d2).sum())
    k_d = [r["k_hat"] == r["k"] for r, o in pairs]; k_o = [o["k_hat"] == o["k"] for r, o in pairs]
    d3 = [float(x) - float(y) for x, y in zip(k_d, k_o)]
    d4 = [r["deepasa_k"] - o["beam_classic"] for r, o in pairs if "beam_classic" in o]
    L.append("## Pre-registered paired comparisons (scene-level median of the difference, block-bootstrap 95% CI, `boot`)\n")
    L.append("| # | comparison | n | median diff [CI] | DeepASA median | ours median |")
    L.append("|---|---|---|---|---|---|")
    L.append(f"| 1 | deepasa_k − model_k | {n} | {fmt(boot(d1))} | {med([r['deepasa_k'] for r, _ in pairs]):.2f} | {med([o['model_k'] for _, o in pairs]):.2f} |")
    L.append(f"| 2 | deepasa_blind − model_blind | {n2} (finite; {n - n2} with k̂=0 on either side excluded) | {fmt(boot(d2))} | {med([r['deepasa_blind'] for r, _ in pairs]):.2f} | {med([o['model_blind'] for _, o in pairs]):.2f} |")
    L.append(f"| 3 | k_acc (k̂ == k): DeepASA vs ours | {n} | mean diff {fmt(boot_mean(d3), '')} | {np.mean(k_d):.3f} | {np.mean(k_o):.3f} |")
    L.append(f"| 4 | deepasa_k − beam_classic | {len(d4)} | {fmt(boot(d4))} | {med([r['deepasa_k'] for r, o in pairs if 'beam_classic' in o]):.2f} | {med([o['beam_classic'] for _, o in pairs if 'beam_classic' in o]):.2f} |")
    L.append("")
    # ---- by k
    L.append("## DeepASA's own medians by k (report scenes; ours alongside for the same scenes)\n")
    L.append("| k | n | deepasa_k | deepasa_blind | k_acc | model_k | model_blind | beam_classic | beam_oracle | mixW |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for k in sorted({r["k"] for r, _ in pairs}):
        P = [(r, o) for r, o in pairs if r["k"] == k]
        L.append(f"| {k} | {len(P)} | {med([r['deepasa_k'] for r, _ in P]):.2f} | {med([r['deepasa_blind'] for r, _ in P]):.2f} | "
                 f"{np.mean([r['k_hat'] == r['k'] for r, _ in P]):.2f} | {med([o['model_k'] for _, o in P]):.2f} | "
                 f"{med([o['model_blind'] for _, o in P]):.2f} | {med([o.get('beam_classic', np.nan) for _, o in P]):.2f} | "
                 f"{med([o['beam_oracle'] for _, o in P]):.2f} | {med([o['mixW'] for _, o in P]):.2f} |")
    L.append("")
    kh = np.array([r["k_hat"] for r, _ in pairs]); kk = np.array([r["k"] for r, _ in pairs])
    L.append(f"DeepASA k̂ − k on report scenes: mean {np.mean(kh - kk):+.2f}, k̂ distribution {dict(zip([int(u) for u in np.unique(kh)], [int(c) for c in np.unique(kh, return_counts=True)[1]]))}; "
             f"over-count (k̂>k) {np.mean(kh > kk):.2f}, under-count {np.mean(kh < kk):.2f}.\n")
    # ---- ordering spread
    pp = sorted(tun["per_perm"], key=lambda p: -p["median_deepasa_k"])
    sp = tun["spread_median_deepasa_k"]
    L.append(f"## Mic-ordering sensitivity (tuning scenes 0..{tun['n_tune'] - 1}, {tun['n_perms']} label permutations)\n")
    L.append(f"Median deepasa_k across the {tun['n_perms']} orderings: min {sp['min']:.2f}, max {sp['max']:.2f} "
             f"(range {sp['range']:.2f} dB, std {sp['std']:.2f}). Chosen = idx {tun['chosen']['perm_idx']} {tun['chosen']['perm']}.\n")
    L.append("| rank | perm | median deepasa_k | median deepasa_blind | k_acc | median deg |")
    L.append("|---|---|---|---|---|---|")
    for j, p in enumerate(pp):
        L.append(f"| {j + 1} | {p['perm']} | {p['median_deepasa_k']:.2f} | {(p['median_deepasa_blind'] if p['median_deepasa_blind'] is not None else float('nan')):.2f} | {p['k_acc']:.2f} | {p['median_deepasa_k_deg']:.1f} |")
    L.append("")
    # ---- DoA (reference only)
    L.append("## DoA (reference only — DeepASA's DoA is in its own array frame; ASA2 orientation unpublished)\n")
    L.append(f"Median frame-Hungarian deg on report scenes: deepasa_k_deg {med([r['deepasa_k_deg'] for r, _ in pairs]):.1f}, "
             f"deepasa_blind_deg {med([r['deepasa_blind_deg'] for r, _ in pairs]):.1f} | ours model_k_deg "
             f"{med([o['model_k_deg'] for _, o in pairs]):.1f}, classic_deg {med([o.get('classic_deg', np.nan) for _, o in pairs]):.1f}.\n")
    # ---- post-hoc diagnostic: mic-rendered reference
    if os.path.exists(a.micref):
        mr = {r["i"]: r for r in json.load(open(a.micref))["rows"]}
        P = [(mr[r["i"]], o) for r, o in pairs if r["i"] in mr]
        assert all(m["perm"] == rep["chosen_perm"] for m, _ in P)
        assert all(abs(m["deepasa_k"] - r["deepasa_k"]) < 1e-6 for (m, _), (r, _) in zip(P, pairs)), "diagnostic pass not identical to primary"
        L.append("## POST-HOC DIAGNOSTIC (not pre-registered; primary numbers above are unchanged)\n")
        L.append("The prereg scores DeepASA's channel-0 stem against our ORIGIN-referenced dry stem, but that channel is a mic 4.2 cm "
                 "off-centre: every stem carries a direction-dependent delay of up to ~2 samples @16 kHz, which SI-SDR punishes even for "
                 "a perfect separator. Here the same stems (same run, identical primary scores) are also scored against the anechoic image "
                 "of each dry stem rendered at that physical mic (`v1 render_moving` -> `hoa2tetra`, mic perm[0]); the raw-mic floors "
                 "quantify the confound. Our model outputs origin-referenced stems, so its numbers are unaffected.\n")
        L.append("| quantity (report scenes, n=%d) | median [CI] |" % len(P))
        L.append("|---|---|")
        L.append(f"| raw mic vs origin dry (floor, geometry-penalised) | {fmt(boot([m['mixmic_dryref'] for m, _ in P]))} |")
        L.append(f"| raw mic vs mic-rendered dry (floor, delay-free) | {fmt(boot([m['mixmic_micref'] for m, _ in P]))} |")
        L.append(f"| ours mixW (origin W vs origin dry, from final_synth_A) | {fmt(boot([o['mixW'] for _, o in P]))} |")
        L.append(f"| deepasa_k vs origin dry (= pre-registered) | {fmt(boot([m['deepasa_k'] for m, _ in P]))} |")
        L.append(f"| **deepasa_k vs mic-rendered dry** | {fmt(boot([m['deepasa_k_micref'] for m, _ in P]))} |")
        L.append(f"| deepasa_blind vs mic-rendered dry | {fmt(boot([m['deepasa_blind_micref'] for m, _ in P]))} |")
        L.append(f"| geometry penalty on DeepASA stems: deepasa_k − deepasa_k_micref | {fmt(boot([m['deepasa_k'] - m['deepasa_k_micref'] for m, _ in P]))} |")
        L.append(f"| (1') deepasa_k_micref − model_k | {fmt(boot([m['deepasa_k_micref'] - o['model_k'] for m, o in P]))} |")
        L.append(f"| (2') deepasa_blind_micref − model_blind | {fmt(boot([m['deepasa_blind_micref'] - o['model_blind'] for m, o in P]))} |")
        L.append(f"| (4') deepasa_k_micref − beam_classic | {fmt(boot([m['deepasa_k_micref'] - o['beam_classic'] for m, o in P if 'beam_classic' in o]))} |")
        L.append(f"| deepasa_k_micref − beam_oracle | {fmt(boot([m['deepasa_k_micref'] - o['beam_oracle'] for m, o in P]))} |")
        L.append("")
        L.append("| k | n | deepasa_k_micref | deepasa_blind_micref | raw-mic floor (micref) | model_k | beam_classic | beam_oracle |")
        L.append("|---|---|---|---|---|---|---|---|")
        for k in sorted({m["k"] for m, _ in P}):
            Q = [(m, o) for m, o in P if m["k"] == k]
            L.append(f"| {k} | {len(Q)} | {med([m['deepasa_k_micref'] for m, _ in Q]):.2f} | {med([m['deepasa_blind_micref'] for m, _ in Q]):.2f} | "
                     f"{med([m['mixmic_micref'] for m, _ in Q]):.2f} | {med([o['model_k'] for _, o in Q]):.2f} | "
                     f"{med([o.get('beam_classic', np.nan) for _, o in Q]):.2f} | {med([o['beam_oracle'] for _, o in Q]):.2f} |")
        L.append("")
        L.append("Note: the mic ordering was still chosen with the pre-registered (geometry-penalised) score; the diagnostic does not re-tune it.\n")
    L.append("## Caveats (from the prereg)\n")
    L.append("- Array synthesis is exact only below ~3.4–3.9 kHz (order-3 truncation at r = 4.2 cm); 3.9–8 kHz content is wrong for the model.")
    L.append("- Mic ordering was chosen on tuning scenes by DeepASA's own score (oracle, favourable); the array's absolute orientation could not be searched (unpublished).")
    L.append("- DeepASA's 13-class/CoI prior and ASA2 room/noise distribution differ from our scenes; this is a transfer probe of the public weights, not a fair re-training.")
    L.append("- Scores are on 64000 of the 64001 scene samples; the reference is our dry anechoic stem, target = mic-0 stem (their evaluation uses the reverberant image on channel 0).")
    md = "\n".join(L) + "\n"
    open(a.out, "w").write(md)
    print(md)


if __name__ == "__main__":
    main()
