"""Val-only levers for the count head (exploratory, NOT pre-registered).

The test read (V2-G2-TEST-1) showed the weak point is counting on k=3
(k_hat accuracy 0.37, over-count 19/43) and the strict-scoring run showed the
over-count is a SPLIT of a real source, not a hallucination. Two levers need no
retraining and are measured here on the same 80 val windows:

  1. existence threshold tau (0.5 is the trained default)
  2. duplicate-query merge: queries whose trajectories stay within D degrees of
     each other are summed into one stem (direction = higher-probability query)

plus a cap k_hat <= K_CAP as a domain-prior reference (val/test scenes are
k in {2,3}; the cap uses that knowledge and is therefore NOT a shippable lever,
only an upper bound on what fixing 3->4 alone would buy).

Everything is scored exactly as eval_dml.py (score_arm lenient + strict,
frame_hungarian_deg) against the v1 val arm JSON. Test is never touched.
"""
import argparse, json, os, sys
import numpy as np, torch
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V1 = os.path.join(os.path.dirname(ROOT), "hoa_derender")
V1_RUNS = "/home/seung/mmhoa/hoa_derender"
sys.path.insert(0, ROOT); sys.path.insert(0, V1); sys.path.insert(0, os.path.join(V1, "tools"))
from tools.eval_synth import dirs_to_ctrl, load_model, mean_gc_deg  # noqa: E402
from b4_real_eval import (CALIB, CTRL_FPS, DUR, SPLIT, frame_hungarian_deg,  # noqa: E402
                          load_scene, score_arm, score_arm_strict, to_ctrl)
from analyse_joint_traj import boot  # noqa: E402

TAUS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
MERGE_DEG = [10.0, 20.0, 30.0]
K_CAP = 3


def merge_queries(sel, p, stems, az_m, el_m, d_deg):
    """Greedy: highest-p query first; a query within d_deg (mean great-circle)
    of an existing cluster's anchor joins it (stems summed). Returns
    (stems (C,T), az (C,n), el (C,n))."""
    order = sorted(sel, key=lambda q: -p[q])
    anchors, stem_sum = [], []
    for q in order:
        j = next((i for i, a in enumerate(anchors)
                  if mean_gc_deg(az_m[a], el_m[a], az_m[q], el_m[q]) < d_deg), None)
        if j is None:
            anchors.append(q); stem_sum.append(stems[q].copy())
        else:
            stem_sum[j] = stem_sum[j] + stems[q]
    return np.stack(stem_sum), az_m[anchors], el_m[anchors]


def score(y_np, dry_t, k, az_ref, el_ref, az, el, device):
    if len(y_np) == 0:
        return dict(k_hat=0, si=-np.inf, si_strict=-np.inf, deg=180.0)
    y = torch.from_numpy(np.asarray(y_np)).float().unsqueeze(0).to(device)
    st = score_arm_strict(y, dry_t, k)
    return dict(k_hat=int(len(y_np)), si=score_arm(y, dry_t, k)["si_sdr"],
                si_strict=float(st["si_sdr"] if isinstance(st, dict) else st),
                deg=float(frame_hungarian_deg(az_ref, el_ref, az, el)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "runs/setA/best.pt"))
    ap.add_argument("--v1-json", default=os.path.join(ROOT, "runs/v1arm_val_s0_n80.json"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=os.path.join(ROOT, "runs/count_levers_val.json"))
    a = ap.parse_args()
    if "test" in os.path.basename(a.v1_json):
        sys.exit("val only")
    v1 = json.load(open(a.v1_json))
    device = torch.device(a.device)
    model, step = load_model(a.ckpt, device); hop = model.stft.hop
    os.chdir(V1_RUNS)
    kept = {r["id"]: r for r in json.load(open(SPLIT))["kept"] if r["group"] == "dialogue"}
    calib = {r["id"]: r for r in json.load(open(CALIB))["rows"]}
    n_ctrl = int(DUR * CTRL_FPS) + 1
    rows = []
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
        stems = out["stems"][0].cpu().numpy(); dirs = out["dirs"][0].cpu().numpy()
        az_m, el_m = dirs_to_ctrl(dirs, n_ctrl, hop)
        dry_t = torch.from_numpy(dry).float().unsqueeze(0).to(device)
        row = {"ids": ids, "k": k, "classic_cond": r["classic_cond"]["si_sdr"],
               "classic_deg": r["classic_deg"], "p": [float(v) for v in p], "arms": {}}
        for tau in TAUS:
            sel = np.where(p > tau)[0]
            row["arms"][f"tau{tau}"] = score(stems[sel], dry_t, k, az_ref, el_ref, az_m[sel], el_m[sel], device)
        sel = np.where(p > 0.5)[0]
        for d in MERGE_DEG:
            if len(sel):
                y, az, el = merge_queries(sel, p, stems, az_m, el_m, d)
                row["arms"][f"merge{int(d)}"] = score(y, dry_t, k, az_ref, el_ref, az, el, device)
            else:
                row["arms"][f"merge{int(d)}"] = score([], dry_t, k, az_ref, el_ref, None, None, device)
        cap = np.argsort(-p)[:min(len(sel), K_CAP)]
        row["arms"][f"cap{K_CAP}"] = score(stems[cap], dry_t, k, az_ref, el_ref, az_m[cap], el_m[cap], device)
        rows.append(row)
        print(f"{len(rows):3d} k={k} " + " ".join(f"{n}:{v['k_hat']}/{v['si']:5.1f}" for n, v in row["arms"].items()), flush=True)

    base = "tau0.5"
    summ = {"ckpt": a.ckpt, "step": step, "n": len(rows), "arms": {}}
    for name in rows[0]["arms"]:
        si = np.array([r["arms"][name]["si"] for r in rows]); st = np.array([r["arms"][name]["si_strict"] for r in rows])
        kh = np.array([r["arms"][name]["k_hat"] for r in rows]); kk = np.array([r["k"] for r in rows])
        fin = np.isfinite(si)
        summ["arms"][name] = {
            "median_si": float(np.median(si[fin])) if fin.any() else None,
            "median_si_strict": float(np.median(st[fin])) if fin.any() else None,
            "median_deg": float(np.median([r["arms"][name]["deg"] for r in rows])),
            "k_acc": float(np.mean(kh == kk)), "over": int(np.sum(kh > kk)), "under": int(np.sum(kh < kk)),
            "k3_acc": float(np.mean(kh[kk == 3] == 3)),
            "paired_vs_tau0.5_si": boot([r["arms"][name]["si"] - r["arms"][base]["si"] for r in rows
                                         if np.isfinite(r["arms"][name]["si"]) and np.isfinite(r["arms"][base]["si"])]),
            "paired_vs_classic_si": boot([r["arms"][name]["si"] - r["classic_cond"] for r in rows if np.isfinite(r["arms"][name]["si"])]),
            "median_k3_si": float(np.median(si[(kk == 3) & fin])),
        }
    json.dump({"summary": summ, "rows": rows}, open(a.out, "w"), indent=1, default=float)
    print(f"{'arm':9s} {'si':>6s} {'strict':>6s} {'deg':>6s} {'k_acc':>5s} {'k3':>5s} over under  vs0.5 [lo,hi]      k3_si")
    for n, s in summ["arms"].items():
        b = s["paired_vs_tau0.5_si"]
        print(f"{n:9s} {s['median_si']:6.2f} {s['median_si_strict']:6.2f} {s['median_deg']:6.2f} {s['k_acc']:5.2f} {s['k3_acc']:5.2f} {s['over']:4d} {s['under']:5d}  {b[0]:+5.2f} [{b[1]:+5.2f},{b[2]:+5.2f}] {s['median_k3_si']:6.2f}")


if __name__ == "__main__":
    main()
