"""PIT-Q4 held-out read (docs/PITQ4_TEST_prereg.md): pair runs/eval_dml_test_pit_q4_final.json
with the stored read-A rows (runs/final_dml_A_TEST.json) window by window and apply the
pre-registered rules. Read-only; prints and writes runs/pitq4_test_report.json."""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))

def boot(d, n_boot=4000, seed=0, alpha=0.05):
    d = np.asarray(d, float); rng = np.random.default_rng(seed)
    b = np.array([np.median(rng.choice(d, size=len(d), replace=True)) for _ in range(n_boot)])
    return float(np.median(d)), float(np.percentile(b, 100*alpha/2)), float(np.percentile(b, 100*(1-alpha/2)))

def key(r): return (tuple(r["ids"]), round(float(r["offset_s"]), 6))

def main():
    A = json.load(open(os.path.join(ROOT, "runs", "final_dml_A_TEST.json")))["rows"]
    P = json.load(open(os.path.join(ROOT, "runs", "eval_dml_test_pit_q4_final.json")))["rows"]
    a = {key(r): r for r in A}; pairs = [(a[key(r)], r) for r in P if key(r) in a]
    assert len(pairs) == len(A) == len(P) == 80, (len(pairs), len(A), len(P))
    out = {"n": len(pairs)}
    d_blind = [x["model_blind"] - y["model_blind"] for x, y in pairs]
    out["P1_setA_minus_pitq4_blind"] = boot(d_blind)
    out["P1_setA_minus_pitq4_blind_bonf2"] = boot(d_blind, alpha=0.025)
    st = [(x, y) for x, y in pairs if "model_blind_strict" in x and "model_blind_strict" in y]
    out["P3_n_strict"] = len(st)
    out["P3_setA_minus_pitq4_strict"] = boot([x["model_blind_strict"] - y["model_blind_strict"] for x, y in st])
    out["pitq4_minus_classic_blind"] = boot([y["model_blind"] - y["classic_cond"] for x, y in pairs])
    out["pitq4_minus_classic_strict"] = boot([y["model_blind_strict"] - y["classic_cond"] for x, y in pairs if "model_blind_strict" in y])
    out["median_pitq4_blind"] = float(np.median([y["model_blind"] for x, y in pairs]))
    out["median_setA_blind"] = float(np.median([x["model_blind"] for x, y in pairs]))
    kA = np.array([x["k_hat"] == x["k"] for x, y in pairs]); kP = np.array([y["k_hat"] == y["k"] for x, y in pairs])
    out["k_acc_setA"], out["k_acc_pitq4"] = float(kA.mean()), float(kP.mean())
    out["P2_k_acc_gap"] = float(kA.mean() - kP.mean())
    k3 = [i for i, (x, y) in enumerate(pairs) if x["k"] == 3]
    out["k3_acc_setA"], out["k3_acc_pitq4"] = float(kA[k3].mean()), float(kP[k3].mean())
    out["over_share_setA"] = float(np.mean([x["k_hat"] > x["k"] for x, y in pairs]))
    out["over_share_pitq4"] = float(np.mean([y["k_hat"] > y["k"] for x, y in pairs]))
    out["k3_over_setA"] = int(sum(x["k_hat"] > 3 for x, y in pairs if x["k"] == 3))
    out["k3_over_pitq4"] = int(sum(y["k_hat"] > 3 for x, y in pairs if y["k"] == 3))
    out["deg_setA_minus_pitq4"] = boot([x["model_blind_deg"] - y["model_blind_deg"] for x, y in pairs
                                        if np.isfinite(x["model_blind_deg"]) and np.isfinite(y["model_blind_deg"])])
    out["wins_setA_over_pitq4"] = int(sum(v > 0 for v in d_blind))
    lo, hi = out["P1_setA_minus_pitq4_blind_bonf2"][1:]
    out["P1_verdict"] = "parity (within 2 dB)" if (lo >= -2 and hi <= 2) else ("setA better" if lo > 2 else ("pitq4 better" if hi < -2 else "inconclusive: interval crosses +-2"))
    out["P2_verdict"] = "pass (gap >= 0.15)" if out["P2_k_acc_gap"] >= 0.15 else "fail (gap < 0.15)"
    json.dump(out, open(os.path.join(ROOT, "runs", "pitq4_test_report.json"), "w"), indent=1)
    for k, v in out.items(): print(f"{k}: {v}")

if __name__ == "__main__":
    main()
