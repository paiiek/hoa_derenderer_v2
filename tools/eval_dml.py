#!/usr/bin/env python3
"""G2: the set model on REAL AMBISONIC-DML mixtures, paired against v1's best arm.

Step 1 runs v1's own, unmodified evaluator (`tools/b4_real_eval.py`) restricted to
the requested scene side with v1's headline configuration (narrowband MUSIC +
soft linker + joint separator). Step 2 rebuilds every mixture it scored -- same
scene ids, same offsets, same equal-RMS policy, same loader -- and scores the set
model on it with v1's `score_arm` and `frame_hungarian_deg`. The comparison is
therefore paired per window and uses one scoring function.

⛔ `--side test` is v1's sealed test. This tool refuses it unless --i-mean-test is
passed AND the pre-registration block in PLAN.md §5 exists.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
V1 = os.path.join(os.path.dirname(ROOT), "hoa_derender")            # code (this worktree)
V1_RUNS = "/home/seung/mmhoa/hoa_derender"                          # v1 checkpoints/calibration live only in the main checkout (gitignored)
sys.path.insert(0, ROOT)
sys.path.insert(0, V1)
sys.path.insert(0, os.path.join(V1, "tools"))
from v2model.setnet import SetDerenderer  # noqa: E402
from tools.eval_synth import combined_arm, dirs_to_ctrl, load_model  # noqa: E402
from b4_real_eval import (CALIB, CLASSIC_GATE_DEG, CTRL_FPS, DUR, SPLIT, calib_rows,  # noqa: E402
                          _assignments, classic_tracks, classic_tracks_softbd,
                          frame_hungarian_deg, load_scene, score_arm, score_arm_strict,
                          si_metrics, to_ctrl)

V1_ORDER = 5                      # v1's joint separator / front end run at order 5
# v1's frozen existence-counter thresholds (paper values; b4_real_eval argparse
# defaults, NOT classic_tracks_softbd's signature defaults -- passed explicitly).
SOFTBD = dict(k_max=3, lam=0.3, birth_score=2.6, birth_frames=25, e_floor=0.25,
              death_frames=8, e_keep=0.5, birth_coh=0.0, birth_flat=1.0)


def score_arm_perm(y, dry_t, k):
    """`score_arm`'s assignment, exposed.

    `score_arm` returns only the scores, and the combined arm needs to know WHICH
    estimate answered which reference -- the point of the arm is that the stem and
    the trajectory are handed to the same source. This repeats score_arm's own
    search (same `_assignments`, same `si_metrics` convention) and returns the
    winning assignment alongside the SI-SDR; the SI-SDR is asserted against
    `score_arm` at run time so the two can never drift.
    """
    best = None
    for perm in _assignments(y.shape[1], k):
        vals = []
        for j in range(k):
            order = [j] + [c for c in range(k) if c != j]
            vals.append(si_metrics(y[0, perm[j]], dry_t[0][order])[0].item())
        sd = float(np.mean(vals))
        if best is None or sd > best[0]:
            best = (sd, perm)
    return best
from analyse_joint_traj import boot  # noqa: E402


def _strict(y, dry_t, k):
    r = score_arm_strict(y, dry_t, k)
    return float(r["si_sdr"]) if isinstance(r, dict) else float(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--side", default="val", choices=["train", "val", "test"])
    ap.add_argument("--n", type=int, default=80)
    ap.add_argument("--k", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--v1-json", default=None, help="reuse a finished v1 run instead of re-running it")
    ap.add_argument("--i-mean-test", action="store_true")
    ap.add_argument("--prereg", default=None, help="path of a NEW pre-registration document that licenses one further test read of a different checkpoint")
    ap.add_argument("--no-combined", action="store_true",
                    help="skip the combined (v2 stems + v1 tracks) arm; it re-runs the classical front end")
    ap.add_argument("--counter", default="model", choices=["model", "softbd", "both"],
                    help="who counts for the combined arm: the model's existence head (0.5), "
                         "v1's soft-existence linker (softbd, frozen paper thresholds), or both")
    ap.add_argument("--pairs", default=None, choices=["recovered"],
                    help="evaluate on the F recovered pool (data/splits/dml_pairs_recovered.json, "
                         "PLAN.md 5b) instead of the v1 dialogue split; --side is ignored")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.pairs == "recovered":
        plan = open(os.path.join(ROOT, "PLAN.md")).read()
        if not a.i_mean_test or "_센티널: 아직 확정 아님._" in plan.split("## 5b.")[-1]:
            sys.exit("refusing the recovered-pool read: needs --i-mean-test and a user-confirmed PLAN.md 5b")
        done = os.path.join(ROOT, "runs", "final_dml_A_RECOVERED.json")
        if os.path.exists(done):
            sys.exit(f"the recovered pool was read once ({done}); a further read needs a new "
                     "pre-registration and a new split")
    if a.side == "test":
        plan = open(os.path.join(ROOT, "PLAN.md")).read()
        if not a.i_mean_test or "_아직 없음._" in plan.split("## 5.")[-1]:
            sys.exit("refusing to read v1 test without --i-mean-test and a filled PLAN.md §5")
        done = os.path.join(ROOT, "runs", "final_dml_A_TEST.json")
        if os.path.exists(done) and not a.prereg:
            sys.exit(f"test was read ONCE on 2026-08-31 ({done}, NUMBERS V2-G2-TEST-1); "
                     "it is closed -- a second read needs a new pre-registration (--prereg <doc>)")
        if a.prereg:
            # a further pre-registered read of the SAME windows for a DIFFERENT
            # checkpoint (e.g. docs/PITQ4_TEST_prereg.md): the document must exist,
            # be committed, and the output must not be the original read file.
            if not os.path.exists(a.prereg) or "사전등록" not in open(a.prereg).read():
                sys.exit(f"--prereg {a.prereg}: not a pre-registration document")
            if not a.out or os.path.abspath(a.out) == os.path.abspath(done):
                sys.exit("--prereg reads must write to a new --out, never to final_dml_A_TEST.json")
            if os.path.exists(a.out):
                sys.exit(f"{a.out} exists: this pre-registered read was already made once")

    tag = f"{a.side}_s{a.seed}_n{a.n}" if not a.pairs else f"{a.pairs}_s{a.seed}_n{a.n}"
    v1_json = a.v1_json or os.path.join(ROOT, "runs", f"v1arm_{tag}.json")
    if not os.path.exists(v1_json):
        cmd = [sys.executable, "tools/b4_real_eval.py", "--joint", "runs/joint_allcond2/last.pt",
               "--side", "all" if a.pairs else a.side, "--n", str(a.n), "--k", *map(str, a.k), "--seed", str(a.seed),
               "--classic-spec", "nbmusic", "--classic-tracker", "soft", "--device", a.device,
               "--out", v1_json]
        if a.pairs:
            cmd += ["--pairs-file", os.path.join(ROOT, "data", "splits", "dml_pairs_recovered.json"),
                    "--calib-file", os.path.join(ROOT, "runs", "f_calibration_recovered.json")]
        print("running v1 arm:", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=V1_RUNS, check=True)
    v1 = json.load(open(v1_json))

    device = torch.device(a.device)
    model, step = load_model(a.ckpt, device)
    hop = model.stft.hop
    cwd = os.getcwd(); os.chdir(V1_RUNS)     # v1 paths are relative to its root
    if a.pairs:
        kept = {r["key"]: r for r in json.load(open(os.path.join(ROOT, "data", "splits", "dml_pairs_recovered.json")))["kept"]}
        calib = {r["key"]: r for r in json.load(open(os.path.join(ROOT, "runs", "f_calibration_recovered.json")))["rows"]}
    else:
        kept = {r["id"]: r for r in json.load(open(SPLIT))["kept"] if r["group"] == "dialogue"}
        calib = {r["id"]: r for r in calib_rows()      # dialogue rows only (ids repeat across groups)
                 }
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
        x = torch.from_numpy(mix[:, :model.n_ch].T.astype(np.float32)).unsqueeze(0).to(device)   # ACN 0..n_ch-1 (order 3 -> 16, order 5 -> 36)
        with torch.no_grad():
            out = model(x)
        p = torch.sigmoid(out["exist"][0]).cpu().numpy()
        stems = out["stems"][0].cpu().numpy(); dirs = out["dirs"][0].cpu().numpy()
        az_m, el_m = dirs_to_ctrl(dirs, n_ctrl, hop)
        dry_t = torch.from_numpy(dry).float().unsqueeze(0).to(device)
        row = {"ids": ids, "k": k, "offset_s": r["offset_s"],
               "classic_cond": r["classic_cond"]["si_sdr"], "classic_deg": r["classic_deg"],
               "oracle_ref": r["oracle_ref"]["si_sdr"]}
        top = np.argsort(-p)[:k]
        y = torch.from_numpy(stems[top]).float().unsqueeze(0).to(device)
        row["model_k"] = score_arm(y, dry_t, k)["si_sdr"]
        row["model_k_deg"] = float(frame_hungarian_deg(az_ref, el_ref, az_m[top], el_m[top]))
        sd_k, perm_k = score_arm_perm(y, dry_t, k)
        assert abs(sd_k - row["model_k"]) < 1e-6, "score_arm_perm drifted from score_arm"
        sel = np.where(p > 0.5)[0]
        row["k_hat"] = int(len(sel))
        perm_b = None
        if len(sel):
            y = torch.from_numpy(stems[sel]).float().unsqueeze(0).to(device)
            row["model_blind"] = score_arm(y, dry_t, k)["si_sdr"]
            # no free output: surplus stems are summed onto a reference (v1 convention)
            row["model_blind_strict"] = _strict(y, dry_t, k)
            row["model_blind_deg"] = float(frame_hungarian_deg(az_ref, el_ref, az_m[sel], el_m[sel]))
            sd_b, perm_b = score_arm_perm(y, dry_t, k)
            assert abs(sd_b - row["model_blind"]) < 1e-6, "score_arm_perm drifted from score_arm"
        else:
            row["model_blind"], row["model_blind_deg"] = -np.inf, 180.0

        # ---- combined arm: v2 stems + v1's classical trajectories, paired ----
        # The tracks are recomputed here with v1's frozen headline settings
        # (narrowband MUSIC + soft linker, order 5, k_sub 3, cone 30, gate 20)
        # because the v1 arm JSON stores only scores. `classic_deg_recomp` below
        # is the check that this reproduces the v1 run's own `classic_deg`.
        if not a.no_combined:
            cl = classic_tracks(mix, k, V1_ORDER, n_ctrl, tracker="soft", spec="nbmusic",
                                k_sub=3, cone_deg=30.0,
                                soft_gate_deg=CLASSIC_GATE_DEG, hard_gate_deg=CLASSIC_GATE_DEG,
                                deflate=False)
            if cl is not None:
                az_cl, el_cl, _ = cl
                row["classic_deg_recomp"] = float(frame_hungarian_deg(az_ref, el_ref, az_cl, el_cl))
                row["combined_k_deg"], row["combined_k_deg_free"], row["combined_k_assoc_acc"] = \
                    combined_arm(perm_k, az_m, el_m, top, az_cl, el_cl, az_ref, el_ref)
                if perm_b is not None:
                    row["combined_deg"], row["combined_deg_free"], row["combined_assoc_acc"] = \
                        combined_arm(perm_b, az_m, el_m, sel, az_cl, el_cl, az_ref, el_ref)

        # ---- softbd-counted arm: v1's existence linker decides k, the model's
        # existence probabilities only RANK the queries (top k_bd); tracks are the
        # counter's own. Scored against the true-k references like model_blind,
        # so an under-count costs a missing source.
        if a.counter in ("softbd", "both"):
            bd = classic_tracks_softbd(mix, V1_ORDER, n_ctrl, spec="nbmusic", k_sub=3,
                                       cone_deg=30.0, soft_gate_deg=CLASSIC_GATE_DEG, **SOFTBD)
            if bd is not None:
                (az_bd, el_bd, _), k_bd, _ = bd
                row["k_hat_bd"] = int(k_bd)
                sel_bd = np.argsort(-p)[:k_bd]
                y = torch.from_numpy(stems[sel_bd]).float().unsqueeze(0).to(device)
                row["model_bd"] = score_arm(y, dry_t, k)["si_sdr"]
                row["model_bd_strict"] = _strict(y, dry_t, k)
                row["model_bd_deg"] = float(frame_hungarian_deg(az_ref, el_ref, az_m[sel_bd], el_m[sel_bd]))
                row["classic_bd_deg"] = float(frame_hungarian_deg(az_ref, el_ref, az_bd, el_bd))
                _, perm_bd = score_arm_perm(y, dry_t, k)
                row["combined_bd_deg"], row["combined_bd_deg_free"], row["combined_bd_assoc_acc"] = \
                    combined_arm(perm_bd, az_m, el_m, sel_bd, az_bd, el_bd, az_ref, el_ref)
            else:
                row["k_hat_bd"], row["model_bd"], row["model_bd_deg"] = 0, -np.inf, 180.0
                row["classic_bd_deg"], row["combined_bd_deg"] = 180.0, 180.0
        rows.append(row)
        print(f"{len(rows):3d} k={k} khat={row['k_hat']} classic={row['classic_cond']:6.2f} model_k={row['model_k']:6.2f} "
              f"blind={row['model_blind']:6.2f} oracle={row['oracle_ref']:6.2f} deg cl/m={row['classic_deg']:5.1f}/{row['model_k_deg']:5.1f}"
              f" comb={row.get('combined_deg', float('nan')):5.1f} (recomp cl {row.get('classic_deg_recomp', float('nan')):5.1f},"
              f" assoc {row.get('combined_assoc_acc', float('nan')):.2f})"
              f" bd: khat={row.get('k_hat_bd', -1)} sdr={row.get('model_bd', float('nan')):6.2f}"
              f" comb={row.get('combined_bd_deg', float('nan')):5.1f}", flush=True)
    os.chdir(cwd)

    def med(key):
        v = np.array([r[key] for r in rows], float); v = v[np.isfinite(v)]
        return float(np.median(v)) if v.size else None
    d_sdr = np.array([r["model_k"] - r["classic_cond"] for r in rows])
    d_deg = np.array([r["model_k_deg"] - r["classic_deg"] for r in rows])
    d_blind = np.array([r["model_blind"] - r["classic_cond"] for r in rows if np.isfinite(r["model_blind"])])
    summ = {"ckpt": a.ckpt, "step": step, "side": a.side, "n": len(rows), "v1_json": v1_json,
            "median": {k: med(k) for k in ["classic_cond", "oracle_ref", "model_k", "model_blind", "classic_deg", "model_k_deg", "model_blind_deg"]},
            "paired_median_model_k_minus_classic_db": boot(d_sdr),
            "paired_median_model_k_minus_classic_deg": boot(d_deg),
            "paired_median_model_blind_minus_classic_db": boot(d_blind),
            "k_acc": float(np.mean([r["k_hat"] == r["k"] for r in rows]))}
    st = [r for r in rows if np.isfinite(r.get("model_blind_strict", -np.inf))]
    if st:
        summ["median"]["model_blind_strict"] = float(np.median([r["model_blind_strict"] for r in st]))
        summ["paired_median_model_blind_strict_minus_classic_db"] = boot([r["model_blind_strict"] - r["classic_cond"] for r in st])
        summ["paired_median_model_blind_strict_minus_model_blind_db"] = boot([r["model_blind_strict"] - r["model_blind"] for r in st])
        summ["over_count_share"] = float(np.mean([r["k_hat"] > r["k"] for r in rows]))
    comb_keys = ["combined_deg", "combined_deg_free", "combined_assoc_acc",
                 "combined_k_deg", "combined_k_deg_free", "combined_k_assoc_acc",
                 "classic_deg_recomp"]

    def med_opt(key):
        v = np.array([r[key] for r in rows if key in r], float); v = v[np.isfinite(v)]
        return float(np.median(v)) if v.size else None

    if any("combined_deg" in r for r in rows):
        summ["median"].update({k: med_opt(k) for k in comb_keys})
        pair = [r for r in rows if "combined_deg" in r]
        summ["combined_n"] = len(pair)
        summ["paired_median_combined_minus_classic_deg"] = boot(
            [r["combined_deg"] - r["classic_deg"] for r in pair])
        summ["paired_median_combined_minus_model_blind_deg"] = boot(
            [r["combined_deg"] - r["model_blind_deg"] for r in pair])
        summ["paired_median_combined_k_minus_classic_deg"] = boot(
            [r["combined_k_deg"] - r["classic_deg"] for r in rows if "combined_k_deg" in r])
        # the recomputation check: this must be ~0 or the front end is not v1's
        rec = [abs(r["classic_deg_recomp"] - r["classic_deg"]) for r in rows if "classic_deg_recomp" in r]
        summ["classic_recomp_max_abs_deg"] = float(np.max(rec)) if rec else None
    if any("k_hat_bd" in r for r in rows):
        bd_keys = ["model_bd", "model_bd_strict", "model_bd_deg", "classic_bd_deg", "combined_bd_deg",
                   "combined_bd_deg_free", "combined_bd_assoc_acc"]
        summ["median"].update({k: med_opt(k) for k in bd_keys})
        pair = [r for r in rows if "k_hat_bd" in r and np.isfinite(r["model_bd"]) and np.isfinite(r["model_blind"])]
        summ["softbd_n"] = len(pair)
        summ["k_acc_softbd"] = float(np.mean([r["k_hat_bd"] == r["k"] for r in rows if "k_hat_bd" in r]))
        summ["paired_median_model_bd_minus_model_blind_db"] = boot([r["model_bd"] - r["model_blind"] for r in pair])
        summ["paired_median_model_bd_minus_classic_db"] = boot([r["model_bd"] - r["classic_cond"] for r in pair])
        summ["paired_median_combined_bd_minus_combined_deg"] = boot(
            [r["combined_bd_deg"] - r["combined_deg"] for r in pair if "combined_deg" in r])
        summ["paired_median_combined_bd_minus_classic_deg"] = boot(
            [r["combined_bd_deg"] - r["classic_deg"] for r in pair])
    out = a.out or os.path.join(ROOT, "runs", f"eval_dml_{tag}_{os.path.basename(os.path.dirname(a.ckpt))}_{step}.json")
    json.dump({"summary": summ, "rows": rows}, open(out, "w"), indent=1, default=float)
    print(json.dumps(summ, indent=1, default=float))


if __name__ == "__main__":
    main()
