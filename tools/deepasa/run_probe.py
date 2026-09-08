#!/usr/bin/env python3
"""E: DeepASA transfer probe on the final_synth_A scenes (docs/E_deepasa_prereg.md).

Same 200 scenes as tools/eval_synth.py with seed0 20000 (== runs/final_synth_A.json,
rows pair by scene index `i`). Per scene: HOA3 mixture -> 4-mic open tetrahedron
(hoa2tetra) -> crop to 64000 -> DeepASA (ASA2+CoI) -> 5 slot stems (mic 0) + DoA +
on/off. Scored with OUR conventions, mirroring eval_synth.py:
  deepasa_k      top-k slots by activity fraction, pit_score vs dry   (model_k analogue)
  deepasa_blind  slots with any active frame (k_hat), pit_score       (model_blind analogue)
  *_deg          frame_hungarian_deg after interpolating the 10 Hz DoA to the 50 Hz grid
Phase A (tuning, scenes 0..n_tune-1): every mic-label permutation; pick the one with
the highest median deepasa_k (oracle choice, favourable to DeepASA -- stated).
Phase B (report, scenes n_tune..n-1): the chosen permutation only.
Outputs: runs/deepasa_probe_tuning.json, runs/deepasa_probe_report.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
from render.scenes import CTRL, SR, SpeechSceneDataset, stems_from_spec  # noqa: E402
from tools.eval_synth import pit_score, frame_hungarian_deg  # noqa: E402  (pit_score -> si_sdr from g1_check)
from hoa2tetra import EVEN_PERMS, MIC_PERMS, hoa_to_tetra  # noqa: E402
from deepasa_wrap import DeepASAWrapper, N_SAMPLES, activity_mask  # noqa: E402
from spatial.render import render_moving  # noqa: E402  (v1; path set by hoa2tetra)
from tools.g1_check import si_sdr  # noqa: E402

LABEL_HZ = 10.0     # DeepASA DoA / on-off frame rate (100 ms; AuditorySceneAnalysis.py:104)


def doa_to_ctrl(doa, n_ctrl):
    """(S, 40, 3) DeepASA DoA -> az/el (S, n_ctrl) degrees on the CTRL=50 Hz grid.

    Unit-normalise first (tanh outputs are not unit vectors), then nearest 100 ms
    frame: frame f covers [f/10, (f+1)/10) s. Same angle formulas as
    eval_synth.dirs_to_ctrl (x front, y left, z up).
    """
    d = np.asarray(doa, np.float64)
    d = d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-9)
    t = np.arange(n_ctrl) / CTRL
    idx = np.clip(np.floor(t * LABEL_HZ).astype(int), 0, d.shape[1] - 1)
    d = d[:, idx]
    az = np.degrees(np.arctan2(d[..., 1], d[..., 0]))
    el = np.degrees(np.arcsin(np.clip(d[..., 2], -1, 1)))
    return az, el


def score(out, k, dry, az_t, el_t, n_ctrl, ref_mic=None, mix_mic=None):
    """One DeepASA output dict -> row fields (our conventions, mirroring eval_synth).

    `ref_mic` (optional, POST-HOC DIAGNOSTIC, not in the prereg): the anechoic image of
    each dry stem rendered at the physical mic that DeepASA sees as channel 0, so the
    off-centre geometric delay (r = 4.2 cm, up to ~2 samples @16 kHz, which SI-SDR
    against the origin-referenced dry stem punishes by several dB) is not charged.
    `mix_mic`: the raw signal of that mic, for the do-nothing floors.
    """
    stems = out["stems"][0].numpy().astype(np.float64)               # mic 0, (5, 64000)
    act = activity_mask(out["doa"], out["onoff"]).numpy()             # (5, 40) bool
    frac = act.mean(-1)
    rms = np.sqrt((stems ** 2).mean(-1) + 1e-12)
    order = np.lexsort((-rms, -frac))                                 # by activity fraction, then stem RMS
    top = order[:k]
    sc, _ = pit_score([stems[q] for q in top], dry)
    az_m, el_m = doa_to_ctrl(out["doa"].numpy(), n_ctrl)
    row = {"deepasa_k": float(sc),
           "deepasa_k_deg": float(frame_hungarian_deg(az_t, el_t, az_m[top], el_m[top]))}
    sel = np.where(act.any(-1))[0]
    row["k_hat"] = int(len(sel))
    row["deepasa_blind"] = float(pit_score([stems[q] for q in sel], dry)[0]) if len(sel) else -np.inf
    row["deepasa_blind_deg"] = float(frame_hungarian_deg(az_t, el_t, az_m[sel], el_m[sel])) if len(sel) else 180.0
    row["active_frac"] = [round(float(f), 3) for f in frac]
    row["cls_argmax"] = out["cls"].argmax(-1).tolist()
    if ref_mic is not None:
        row["deepasa_k_micref"] = float(pit_score([stems[q] for q in top], ref_mic)[0])
        row["deepasa_blind_micref"] = float(pit_score([stems[q] for q in sel], ref_mic)[0]) if len(sel) else -np.inf
        row["mixmic_dryref"] = float(np.mean([si_sdr(mix_mic, d) for d in dry]))          # raw mic vs origin dry
        row["mixmic_micref"] = float(np.mean([si_sdr(mix_mic, d) for d in ref_mic]))      # raw mic vs mic-rendered dry
    return row


def render_scene(ds, i, n_ctrl, with_ref=False):
    scene, specs, drr = ds.scene(i)
    k = len(specs)
    x = scene.mixture[:N_SAMPLES]                                      # (64000, 16) ACN/SN3D
    dry = [scene.dry[j][:N_SAMPLES] for j in range(k)]
    az_t = np.stack([s.az_deg[:n_ctrl] for s in specs]); el_t = np.stack([s.el_deg[:n_ctrl] for s in specs])
    tetra = hoa_to_tetra(x, SR)                                        # (64000, 4), LFU RFD LBD RBU
    meta = {"i": i, "k": k, "drr": -99.0 if drr is None else float(drr),
            "t60": float(scene.reverb.t60) if scene.reverb else 0.0}
    if with_ref:                                                        # anechoic image of each dry stem at the 4 mics
        ref = [hoa_to_tetra(render_moving(s.dry, s.az_deg, s.el_deg, s.t_ctrl, SR, 3, dist=s.dist)[:N_SAMPLES], SR)
               for s in specs]                                          # each (64000, 4)
        return tetra, dry, az_t, el_t, meta, ref
    return tetra, dry, az_t, el_t, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--n_tune", type=int, default=40)
    ap.add_argument("--split", default="validation_packed,dml_train")
    ap.add_argument("--seed0", type=int, default=20_000)
    ap.add_argument("--k", type=int, nargs="+", default=[1, 2, 3, 4])
    ap.add_argument("--perms", choices=["all", "even"], default="all")
    ap.add_argument("--perm_fixed", type=int, nargs=4, default=None, help="skip tuning; use this ordering (post-hoc diagnostic runs)")
    ap.add_argument("--micref", action="store_true", help="also score against the mic-rendered anechoic reference (post-hoc diagnostic)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out_tuning", default=os.path.join(ROOT, "runs", "deepasa_probe_tuning.json"))
    ap.add_argument("--out_report", default=os.path.join(ROOT, "runs", "deepasa_probe_report.json"))
    a = ap.parse_args()
    perms = MIC_PERMS if a.perms == "all" else EVEN_PERMS
    t_start = time.time()
    model = DeepASAWrapper(a.device)
    ds = SpeechSceneDataset(a.n, stems_from_spec(a.split), k=tuple(a.k), order=3, seed0=a.seed0)
    n_ctrl = int(round(ds.dur * CTRL)) + 1
    print(f"model {model.n_params} params; {len(perms)} permutations; tune scenes 0..{a.n_tune - 1}, report {a.n_tune}..{a.n - 1}", flush=True)

    def run(tetra, perm):
        x = torch.from_numpy(tetra[:, list(perm)].T.astype(np.float32)).unsqueeze(0)
        return model.run(x)

    # ---------------------------------------------------------------- phase A
    tune_rows = []
    if a.perm_fixed is not None:
        chosen = {"perm": list(a.perm_fixed), "perm_idx": MIC_PERMS.index(tuple(a.perm_fixed)), "median_deepasa_k": None}
        print(f"tuning skipped; fixed ordering {chosen['perm']}", flush=True)
    for i in range(a.n_tune if a.perm_fixed is None else 0):
        t0 = time.time()
        tetra, dry, az_t, el_t, meta = render_scene(ds, i, n_ctrl)
        t_render = time.time() - t0
        for pi, perm in enumerate(perms):
            row = dict(meta, perm_idx=pi, perm=list(perm))
            row.update(score(run(tetra, perm), meta["k"], dry, az_t, el_t, n_ctrl))
            tune_rows.append(row)
        best = max(tune_rows[-len(perms):], key=lambda r: r["deepasa_k"])
        print(f"tune {i:3d} k={meta['k']} render {t_render:4.1f}s total {time.time() - t0:5.1f}s | "
              f"best perm {best['perm']} k={best['deepasa_k']:6.2f} blind={best['deepasa_blind']:6.2f} khat={best['k_hat']} "
              f"| perm0 k={tune_rows[-len(perms)]['deepasa_k']:6.2f}", flush=True)
    per_perm = []
    for pi, perm in (enumerate(perms) if a.perm_fixed is None else []):
        rs = [r for r in tune_rows if r["perm_idx"] == pi]
        v = np.array([r["deepasa_k"] for r in rs]); vb = np.array([r["deepasa_blind"] for r in rs])
        per_perm.append({"perm_idx": pi, "perm": list(perm),
                         "median_deepasa_k": float(np.median(v[np.isfinite(v)])),
                         "median_deepasa_blind": float(np.median(vb[np.isfinite(vb)])) if np.isfinite(vb).any() else None,
                         "k_acc": float(np.mean([r["k_hat"] == r["k"] for r in rs])),
                         "median_deepasa_k_deg": float(np.median([r["deepasa_k_deg"] for r in rs]))})
    if a.perm_fixed is None:
        chosen = max(per_perm, key=lambda p: (p["median_deepasa_k"], p["median_deepasa_blind"] or -np.inf))
    meds = [p["median_deepasa_k"] for p in per_perm] or [float("nan")]
    tuning = {"n_tune": a.n_tune, "perms": a.perms, "n_perms": len(perms), "seed0": a.seed0, "split": a.split,
              "criterion": "highest median deepasa_k over tuning scenes (oracle choice, favourable to DeepASA)",
              "chosen": chosen, "per_perm": per_perm,
              "spread_median_deepasa_k": {"min": float(min(meds)), "max": float(max(meds)),
                                          "range": float(max(meds) - min(meds)), "std": float(np.std(meds))},
              "rows": tune_rows}
    if a.perm_fixed is None:
        json.dump(tuning, open(a.out_tuning, "w"), indent=1)
    print(f"chosen perm {chosen['perm']} (idx {chosen['perm_idx']}): median deepasa_k {(chosen['median_deepasa_k'] or float('nan')):.2f}; "
          f"spread over {len(perms)} perms {min(meds):.2f}..{max(meds):.2f}; elapsed {time.time() - t_start:.0f}s", flush=True)

    # ---------------------------------------------------------------- phase B
    rep_rows = []
    for i in range(a.n_tune, a.n):
        t0 = time.time()
        if a.micref:
            tetra, dry, az_t, el_t, meta, ref4 = render_scene(ds, i, n_ctrl, with_ref=True)
            m0 = chosen["perm"][0]                                     # DeepASA channel 0 == our physical mic perm[0]
            extra = {"ref_mic": [r[:, m0] for r in ref4], "mix_mic": tetra[:, m0]}
        else:
            tetra, dry, az_t, el_t, meta = render_scene(ds, i, n_ctrl); extra = {}
        row = dict(meta, perm=list(chosen["perm"]))
        row.update(score(run(tetra, chosen["perm"]), meta["k"], dry, az_t, el_t, n_ctrl, **extra))
        rep_rows.append(row)
        print(f"rep {i:3d} k={meta['k']} khat={row['k_hat']} deepasa_k={row['deepasa_k']:6.2f} blind={row['deepasa_blind']:6.2f} "
              f"deg={row['deepasa_k_deg']:5.1f} ({time.time() - t0:4.1f}s)", flush=True)
    report = {"chosen_perm": list(chosen["perm"]), "chosen_perm_idx": chosen["perm_idx"], "scenes": [a.n_tune, a.n - 1],
              "n": len(rep_rows), "seed0": a.seed0, "split": a.split, "k": a.k,
              "notes": ["HOA3 -> open tetrahedron r=4.2 cm by plane-wave expansion, accurate to ~3.4-3.9 kHz (runs/deepasa_hoa2tetra_test.json)",
                        "mic ordering chosen on scenes 0..n_tune-1 by median deepasa_k (oracle choice)",
                        "scored on 64000 samples (scene sample 64001 dropped); dry reference = our anechoic stem, mic-0 stem",
                        "DeepASA DoA frame = its array frame; ASA2 array orientation unpublished, so *_deg is reference only"],
              "micref": bool(a.micref), "perm_fixed": a.perm_fixed, "rows": rep_rows, "elapsed_s": time.time() - t_start}
    json.dump(report, open(a.out_report, "w"), indent=1)
    v = np.array([r["deepasa_k"] for r in rep_rows]); vb = np.array([r["deepasa_blind"] for r in rep_rows])
    print(f"REPORT n={len(rep_rows)} median deepasa_k {np.median(v[np.isfinite(v)]):.2f} blind {np.median(vb[np.isfinite(vb)]):.2f} "
          f"k_acc {np.mean([r['k_hat'] == r['k'] for r in rep_rows]):.3f} elapsed {time.time() - t_start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
