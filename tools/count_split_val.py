"""Envelope / spectrum / direction overlap of the EXTRA stem when the count head
over-counts (exploratory, val only, NOT pre-registered).

V2-COMB-4 showed strict scoring (extra outputs summed into a reference) RAISES
SI-SDR by ~1 dB on the 21/80 over-count val windows, and V2-COUNT-1 showed the
extra stem almost never lands within 10 deg of another stem. Together those say
"the over-count is a split of one true source, not a spatial duplicate and not a
hallucination" only indirectly. This script measures it directly:

  * lenient assignment exactly as `score_arm` (same `_assignments` search, same
    `si_metrics`), so the unassigned "extra" stems are the ones the headline
    metric throws away;
  * each extra stem's PARTNER = the assigned stem whose reference gains the most
    SI-SDR when the extra is added to it (the strict-scoring merge), with the
    gain reported;
  * temporal overlap (32 ms RMS envelopes: Pearson r, active-frame Jaccard,
    time-split index), spectral overlap (long-term |STFT| 512/256: cosine,
    frequency split index), spatial distance between the two trajectories over
    commonly-active frames, and the extra stem's SI-SDR against every true
    reference (attribution / hallucination check);
  * CONTROL: the same statistics for assigned stem pairs that serve DIFFERENT
    true sources in the same windows.

Test is never touched (`--v1-json` must be a val file).
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V1 = os.path.join(os.path.dirname(ROOT), "hoa_derender")
V1_RUNS = "/home/seung/mmhoa/hoa_derender"
sys.path.insert(0, ROOT)
sys.path.insert(0, V1)
sys.path.insert(0, os.path.join(V1, "tools"))

from render.scenes import CTRL, SR  # noqa: E402
from tools.eval_synth import dirs_to_ctrl, load_model  # noqa: E402
from b4_real_eval import (CTRL_FPS, DUR, SPLIT, _assignments,  # noqa: E402
                          calib_rows, load_scene, to_ctrl)
from model.separator import si_metrics  # noqa: E402
from spatial.conventions import angular_error_deg  # noqa: E402
from analyse_joint_traj import boot  # noqa: E402

TAU = 0.5
ENV_HOP_MS = 32.0
ACTIVE_DB = -30.0          # active frame/bin: envelope > max - 30 dB
DOMINANCE = 0.9            # "one stem holds >90% of the pair energy"
NFFT, NHOP = 512, 256


# ------------------------------------------------------------------ primitives
def si(est, refs, target):
    """SI-SDR of `est` against reference `target`, other refs as interference."""
    order = [target] + [c for c in range(refs.shape[0]) if c != target]
    return float(si_metrics(est, refs[order])[0].item())


def envelope(x, hop):
    """Frame RMS envelope, hop == frame length (non-overlapping)."""
    n = len(x) // hop
    return np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1) + 1e-20)


def spectrum(x):
    """Long-term magnitude spectrum, STFT 512/256 (the model's resolution)."""
    n = 1 + (len(x) - NFFT) // NHOP
    if n <= 0:
        return np.zeros(NFFT // 2 + 1)
    idx = np.arange(NFFT)[None, :] + NHOP * np.arange(n)[:, None]
    w = np.hanning(NFFT)[None, :]
    return np.abs(np.fft.rfft(x[idx] * w, axis=1)).mean(axis=0)


def overlap_stats(a, b):
    """Overlap of two non-negative profiles (envelopes or spectra).

    r/cos: Pearson correlation and cosine similarity of the normalised profiles.
    jaccard: |active(a) & active(b)| / |active(a) | active(b)| with active =
    within ACTIVE_DB of that profile's own max.
    split: fraction of the pair's total energy sitting in bins where one profile
    holds more than DOMINANCE of the pair energy (1.0 = perfectly disjoint).
    """
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    out = {}
    if n < 2 or a.max() <= 0 or b.max() <= 0:
        return dict(r=np.nan, cos=np.nan, jaccard=np.nan, split=np.nan, n=n)
    an, bn = a / a.max(), b / b.max()
    out["r"] = float(np.corrcoef(an, bn)[0, 1])
    out["cos"] = float(an @ bn / (np.linalg.norm(an) * np.linalg.norm(bn)))
    thr = 10 ** (ACTIVE_DB / 20.0)
    aa, ba = an > thr, bn > thr
    uni = int((aa | ba).sum())
    out["jaccard"] = float((aa & ba).sum() / uni) if uni else np.nan
    ea, eb = a ** 2, b ** 2
    tot = ea + eb
    dom = (ea > DOMINANCE * tot) | (eb > DOMINANCE * tot)
    out["split"] = float(tot[dom].sum() / tot.sum()) if tot.sum() > 0 else np.nan
    out["n"] = n
    return out


def traj_dist(env_a, env_b, az, el, i, j, n_ctrl):
    """Mean great-circle distance over control frames where BOTH stems active."""
    thr_a = env_a.max() * 10 ** (ACTIVE_DB / 20.0)
    thr_b = env_b.max() * 10 ** (ACTIVE_DB / 20.0)
    # map control frames onto envelope frames by time
    t_ctrl = np.arange(n_ctrl) / CTRL
    ei = np.clip((t_ctrl * 1000.0 / ENV_HOP_MS).astype(int), 0, len(env_a) - 1)
    both = (env_a[ei] > thr_a) & (env_b[ei] > thr_b)
    if both.sum() == 0:
        return np.nan, 0
    d = [angular_error_deg(az[i, f], el[i, f], az[j, f], el[j, f])
         for f in np.where(both)[0]]
    return float(np.nanmean(d)), int(both.sum())


def pair_row(y, env, spec, az, el, i, j, n_ctrl):
    t = overlap_stats(env[i], env[j])
    s = overlap_stats(spec[i], spec[j])
    d, nfr = traj_dist(env[i], env[j], az, el, i, j, n_ctrl)
    return {"env_r": t["r"], "env_jaccard": t["jaccard"], "time_split": t["split"],
            "spec_cos": s["cos"], "freq_split": s["split"],
            "traj_deg": d, "n_both_active": nfr}


# ----------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "runs/setA/best.pt"))
    ap.add_argument("--v1-json", default=os.path.join(ROOT, "runs/v1arm_val_s0_n80.json"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/count_split_val.json"))
    a = ap.parse_args()
    if "test" in os.path.basename(a.v1_json) or "RECOVERED" in a.v1_json:
        sys.exit("val only")

    v1 = json.load(open(a.v1_json))
    device = torch.device(a.device)
    model, step = load_model(a.ckpt, device)
    hop = model.stft.hop
    os.chdir(V1_RUNS)
    kept = {r["id"]: r for r in json.load(open(SPLIT))["kept"] if r["group"] == "dialogue"}
    calib = {r["id"]: r for r in calib_rows("dialogue")}
    n_ctrl = int(DUR * CTRL_FPS) + 1
    env_hop = int(round(SR * ENV_HOP_MS / 1000.0))

    rows, n_win, n_over = [], 0, 0
    for r in v1["rows"]:
        ids, k = r["ids"], r["k"]
        offs = r.get("offsets", [r["offset_s"]] * k)
        parts = [load_scene(kept[i], calib[i]["g"], DUR, float(o)) for i, o in zip(ids, offs)]
        if any(p is None for p in parts):
            continue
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
        stems_all = out["stems"][0].cpu().numpy()
        dirs = out["dirs"][0].cpu().numpy()
        az_all, el_all = dirs_to_ctrl(dirs, n_ctrl, hop)
        sel = np.where(p > TAU)[0]
        n_win += 1
        k_hat = len(sel)
        if k_hat <= k:
            continue
        n_over += 1
        y = stems_all[sel]
        az, el = az_all[sel], el_all[sel]
        T = min(y.shape[1], dry.shape[1])
        y, dryc = y[:, :T], dry[:, :T]
        yt = torch.from_numpy(y).float().to(device)
        dt = torch.from_numpy(dryc).float().to(device)

        # lenient assignment, exactly score_arm's search
        best = None
        for perm in _assignments(k_hat, k):
            v = float(np.mean([si(yt[perm[j]], dt, j) for j in range(k)]))
            if best is None or v > best[0]:
                best = (v, perm)
        si_lenient, perm = best
        assigned = list(perm)
        extras = [i for i in range(k_hat) if i not in set(assigned)]

        env = [envelope(s, env_hop) for s in y]
        spec = [spectrum(s) for s in y]

        # per-stem direction error against the reference it is (or would be)
        # attributed to -- reported for extras to test "the split stem's
        # direction head is unreliable"
        def dir_err(i, j):
            return float(np.nanmean([angular_error_deg(az[i, f], el[i, f],
                                                       az_ref[j, f], el_ref[j, f])
                                     for f in range(n_ctrl)]))

        pairs, controls = [], []
        for e in extras:
            gains = []
            for j in range(k):
                base = si(yt[assigned[j]], dt, j)
                merged = si(yt[assigned[j]] + yt[e], dt, j)
                gains.append(merged - base)
            jp = int(np.argmax(gains))
            ip = assigned[jp]
            # attribution: extra alone against every reference
            attr = [si(yt[e], dt, j) for j in range(k)]
            o = int(np.argmax(attr))
            srt = sorted(attr, reverse=True)
            d = pair_row(y, env, spec, az, el, e, ip, n_ctrl)
            d.update({"extra": int(sel[e]), "partner": int(sel[ip]),
                      "partner_ref": jp, "merge_gain_db": float(gains[jp]),
                      "merge_gain_all": [float(g) for g in gains],
                      "attr_si": [float(v) for v in attr],
                      "attr_best_ref": o, "attr_margin_db": float(srt[0] - srt[1]) if k > 1 else np.nan,
                      "attr_matches_partner": bool(o == jp),
                      "extra_dir_err_deg": dir_err(e, jp),
                      "partner_dir_err_deg": dir_err(ip, jp)})
            pairs.append(d)
        # control: assigned stems serving DIFFERENT references
        for u in range(k):
            for v in range(u + 1, k):
                c = pair_row(y, env, spec, az, el, assigned[u], assigned[v], n_ctrl)
                c.update({"a": int(sel[assigned[u]]), "b": int(sel[assigned[v]]),
                          "ref_a": u, "ref_b": v})
                controls.append(c)

        rows.append({"ids": ids, "k": k, "k_hat": k_hat,
                     "p": [float(t) for t in p], "si_lenient": si_lenient,
                     "pairs": pairs, "controls": controls})
        print(f"[{len(rows):2d}] k={k} k_hat={k_hat} extras={len(extras)} "
              + " ".join(f"gain{d['merge_gain_db']:+.2f} r{d['env_r']:.2f} "
                         f"cos{d['spec_cos']:.2f} tsplit{d['time_split']:.2f} "
                         f"fsplit{d['freq_split']:.2f} traj{d['traj_deg']:.0f}deg "
                         f"attr{max(d['attr_si']):+.1f}/{d['attr_margin_db']:+.1f}"
                         for d in pairs), flush=True)

    keys = ["env_r", "env_jaccard", "time_split", "spec_cos", "freq_split", "traj_deg"]
    P = [d for r in rows for d in r["pairs"]]
    C = [d for r in rows for d in r["controls"]]
    summ = {"ckpt": a.ckpt, "step": step, "tau": TAU, "n_windows": n_win,
            "n_overcount": n_over, "n_extra_pairs": len(P), "n_control_pairs": len(C),
            "env_hop_ms": ENV_HOP_MS, "active_db": ACTIVE_DB, "dominance": DOMINANCE,
            "extra_vs_partner": {}, "control_diff_source": {}, "delta": {}}
    for kk in keys:
        pv = [d[kk] for d in P]
        cv = [d[kk] for d in C]
        summ["extra_vs_partner"][kk] = boot(pv)
        summ["control_diff_source"][kk] = boot(cv)
    summ["merge_gain_db"] = boot([d["merge_gain_db"] for d in P])
    summ["attr_best_si_db"] = boot([max(d["attr_si"]) for d in P])
    summ["attr_worst_si_db"] = boot([min(d["attr_si"]) for d in P])
    summ["attr_margin_db"] = boot([d["attr_margin_db"] for d in P])
    summ["attr_matches_partner_frac"] = float(np.mean([d["attr_matches_partner"] for d in P]))
    summ["extra_dir_err_deg"] = boot([d["extra_dir_err_deg"] for d in P])
    summ["partner_dir_err_deg"] = boot([d["partner_dir_err_deg"] for d in P])
    summ["merge_gain_positive_frac"] = float(np.mean([d["merge_gain_db"] > 0 for d in P]))

    json.dump({"summary": summ, "rows": rows}, open(a.out, "w"), indent=1, default=float)

    print("\n%-14s %-24s %-24s" % ("stat", "extra-vs-partner", "control(diff source)"))
    for kk in keys:
        e, c = summ["extra_vs_partner"][kk], summ["control_diff_source"][kk]
        print("%-14s %6.3f [%6.3f,%6.3f]   %6.3f [%6.3f,%6.3f]"
              % (kk, e[0], e[1], e[2], c[0], c[1], c[2]))
    print("merge gain dB   %.2f [%.2f,%.2f]  (>0 in %.0f%%)"
          % (*summ["merge_gain_db"], 100 * summ["merge_gain_positive_frac"]))
    print("attr best %.2f [%.2f,%.2f] worst %.2f margin %.2f  matches partner %.0f%%"
          % (*summ["attr_best_si_db"], summ["attr_worst_si_db"][0],
             summ["attr_margin_db"][0], 100 * summ["attr_matches_partner_frac"]))
    print("dir err extra %.1f [%.1f,%.1f] vs partner %.1f [%.1f,%.1f] deg"
          % (*summ["extra_dir_err_deg"], *summ["partner_dir_err_deg"]))
    print(f"windows {n_win}, over-count {n_over}, extra pairs {len(P)}, control pairs {len(C)}")


if __name__ == "__main__":
    main()
