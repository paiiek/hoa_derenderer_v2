#!/usr/bin/env python3
"""Print the ICASSP Table 2 ablation rows + a NUMBERS.md ledger-row draft from the final
DML-val evals (runs/eval_dml_val_<run>_final.json). Read-only. Human pastes; nothing here
touches main.tex or NUMBERS.md. Check: abl_noang must reproduce V2-ABL-NOANG
(8.60 / 0.45 / +7.12 [+3.78, +8.68])."""
import json, os, sys
ROWS = [("abl_noang", "no angular term, \\texttt{blind}", "V2-ABL-NOANG"),
        ("abl_q4", "four queries ($=k_{\\max}$)", "V2-ABL-Q4"),
        ("abl_l2", "two GridNet blocks", "V2-ABL-L2"),
        ("abl_half", "half the training scenes", "V2-ABL-HALF"),
        ("setA_seed1", "second seed (full model)", "V2-SEED-1"),
        ("a_q8", "eight queries", "V2-A-Q8"),
        ("a_wexist3", "$w_e{=}3$", "V2-A-WEXIST3")]
names = sys.argv[1:] or [r[0] for r in ROWS]
for run, label, lid in ROWS:
    if run not in names: continue
    p = f"runs/eval_dml_val_{run}_final.json"
    if not os.path.exists(p): print(f"% {run}: pending"); continue
    s = json.load(open(p))["summary"]; m = s["median"]; d = s["paired_median_model_blind_minus_classic_db"]
    st = s.get("paired_median_model_blind_strict_minus_classic_db")
    ang = m.get("model_blind_deg")
    print(f"% NUMBERS: {lid}\n\\quad {label} & {m['model_blind']:.2f} & {s['k_acc']:.2f} & ${d[0]:+.2f}\\,[{d[1]:+.2f},{d[2]:+.2f}]$ \\\\")
    print(f"%   ledger draft | {lid} | {run} (ckpt {s['ckpt']} @{s['step']}, DML val n={s['n']}, v1 arm {s['v1_json']}) | "
          f"model_blind {m['model_blind']:.2f}, model_k {m.get('model_k', float('nan')):.2f}, classic {m.get('classic_cond', m.get('classic', float('nan'))):.2f}; "
          f"paired blind−classic {d[0]:+.2f} [{d[1]:+.2f}, {d[2]:+.2f}]; strict {('%+.2f [%+.2f, %+.2f]' % tuple(st)) if st else 'n/a'}; "
          f"k_acc {s['k_acc']:.2f}, over-count {s.get('over_count_share', float('nan')):.3f}; angle {ang:.1f}° | val only, {os.path.basename(p)} |")
