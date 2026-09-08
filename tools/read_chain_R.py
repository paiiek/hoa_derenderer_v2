#!/usr/bin/env python3
"""Read one chain_R run (pit_q4 / libri_only / slot_fixed) and print the numbers
that go into docs/NUMBERS.md (V2-R-<RUN>) and paper Table 2. Read-only, val/synth only."""
import json, sys, os
name = sys.argv[1]
def load(p):
    return json.load(open(p)) if os.path.exists(p) else None
dml = load(f"runs/eval_dml_val_{name}_final.json")
syn = load(f"runs/eval_synth_{name}_final.json")
osel = load(f"runs/oracle_sel_{name}.json")
def ci(x): return f"{x[0]:+.2f} [{x[1]:+.2f},{x[2]:+.2f}]" if x else "n/a"
print(f"== {name} ==")
if dml:
    s = dml["summary"]; m = s["median"]
    print(f"step {s['step']}  DML val n={s['n']}")
    for arm in ("model_blind", "model_k", "model_blind_strict"):
        if arm in m:
            print(f"  {arm:20s} SI-SDR {m[arm]:.2f}  ang {m.get(arm+'_deg', float('nan')):.1f}  "
                  f"d_vs_classic {ci(s.get('paired_median_'+arm+'_minus_classic_db'))}")
    print(f"  k_acc {s.get('k_acc')}")
if syn:
    s = syn["summary"] if "summary" in syn else syn; m = s["median"]
    print(f"synth val n={s['n']}: model_blind {m['model_blind']:.2f} model_k {m['model_k']:.2f} "
          f"beam_oracle {m['beam_oracle']:.2f} k_acc {s.get('k_acc')} "
          f"oracle_sel {m.get('model_oracle_sel', float('nan')):.2f}")
if osel:
    s = osel["summary"]; m = s["median"]
    print(f"oracle-sel: model_k {m['model_k']:.2f} -> oracle_sel {m['model_oracle_sel']:.2f}; "
          f"sel-classic {ci(s['paired_median_oracle_sel_minus_classic_db'])}; "
          f"sel-model_k {ci(s['paired_median_oracle_sel_minus_model_k_db'])}; match {100*s['sel_match_rate']:.1f} %")
missing = [n for n, o in (("dml", dml), ("synth", syn), ("oracle_sel", osel)) if o is None]
print("MISSING:", missing or "none")
