#!/usr/bin/env bash
# Session-independent driver: everything after `launch_train.sh` that a human (or a
# interactive session) would otherwise have to babysit. Idempotent -- every stage checks
# for its own output file, so re-running after a crash resumes where it left off.
#
#   nohup bash tools/autopilot.sh > runs/autopilot.log 2>&1 &
#
# Stages
#   1. wait for training to start (launch_train.sh must already be running)
#   2. smoke the three evaluators on the first checkpoint
#   3. at >= 5000 steps: compare A vs B on their own val; kill the loser; start the
#      uPIT-cost ablation (--cost pit) with the winner's cfg on the freed GPU
#   4. whenever a new best.pt appears (checked hourly): eval_synth (G2a) on it
#   5. when the winner finishes (or reaches 40k): eval_synth n=200, eval_dml val n=80,
#      respat n=40, on best.pt; then the same for the pit run; append to the report
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
log() { echo "$(date '+%F %T') $*"; }
val_sdr() { grep '"ev": "val"' "$1/log.jsonl" 2>/dev/null | tail -1 | python3 -c 'import sys,json; l=sys.stdin.read().strip(); print(json.loads(l)["si_sdr"] if l else "nan")'; }
step_of() { python3 -c "import torch,sys; print(torch.load(sys.argv[1],map_location='cpu',weights_only=False)['step'])" "$1" 2>/dev/null || echo 0; }
alive() { if [ "$1" = PIT ]; then pgrep -f "cost pit --out runs/setPIT " >/dev/null; else pgrep -f "train.py --cfg $1 --out runs/set$1 " >/dev/null; fi; }

# 1  (2026-08-26: A/B stage retired; setA = Hungarian, setPIT = uPIT, both launched by launch_train.sh)
until [ -f runs/setA/last.pt ] && [ -f runs/setPIT/last.pt ]; do sleep 120; done
log "stage1: both runs have a checkpoint"
[ -f runs/ab_decision.txt ] || echo "winner=A loser=B valA=n/a valB=n/a gpu_for_pit=1 (A/B stage retired after collapse fix)" > runs/ab_decision.txt

# 2
[ -f runs/smoke_synth.json ] || CUDA_VISIBLE_DEVICES=0 python3 tools/eval_synth.py --ckpt runs/setA/last.pt --n 12 --out runs/smoke_synth.json > runs/smoke_synth.log 2>&1
[ -f runs/smoke_dml.json ]   || CUDA_VISIBLE_DEVICES=1 python3 tools/eval_dml.py --ckpt runs/setA/last.pt --side val --n 6 --seed 7 --out runs/smoke_dml.json > runs/smoke_dml.log 2>&1
[ -f runs/smoke_respat.json ] || CUDA_VISIBLE_DEVICES=0 python3 tools/respat.py --ckpt runs/setA/last.pt --n 6 --out runs/smoke_respat.json > runs/smoke_respat.log 2>&1
log "stage2: smokes done (see runs/smoke_*.log)"

# 3 (retired)
if false; then
  until [ "$(step_of runs/setA/last.pt)" -ge 5000 ] && [ "$(step_of runs/setB/last.pt)" -ge 5000 ]; do sleep 600; done
  A=$(val_sdr runs/setA); B=$(val_sdr runs/setB)
  if python3 -c "import sys; sys.exit(0 if float('$A') >= float('$B') else 1)"; then WIN=A; LOSE=B; GPU=1; else WIN=B; LOSE=A; GPU=0; fi
  echo "winner=$WIN loser=$LOSE valA=$A valB=$B gpu_for_pit=$GPU" > runs/ab_decision.txt
  pkill -f "train.py --cfg $LOSE --out runs/set$LOSE " || true
  sleep 10
  CUDA_VISIBLE_DEVICES=$GPU nohup python3 v2model/train.py --cfg $WIN --cost pit --out runs/setPIT --workers 3 --steps 40000 >> runs/setPIT.log 2>&1 &
  log "stage3: $(cat runs/ab_decision.txt); started uPIT ablation on GPU $GPU"
fi
WIN=$(sed 's/.*winner=\([AB]\).*/\1/' runs/ab_decision.txt)
GPU_WIN=$([ "$WIN" = A ] && echo 0 || echo 1)

# 4 + 5
last_best=""
while :; do
  b=runs/set$WIN/best.pt
  if [ -f "$b" ]; then
    s=$(step_of "$b")
    if [ "$s" != "$last_best" ] && [ ! -f "runs/eval_synth_set${WIN}_${s}.json" ]; then
      CUDA_VISIBLE_DEVICES=$GPU_WIN python3 tools/eval_synth.py --ckpt "$b" --n 60 --out "runs/eval_synth_set${WIN}_${s}.json" > "runs/eval_synth_set${WIN}_${s}.log" 2>&1
      log "stage4: G2a on best step $s: $(python3 -c "import json; s=json.load(open('runs/eval_synth_set${WIN}_${s}.json'))['summary']; print(s['median'], s['paired_model_k_minus_classic_mean'])")"
      last_best=$s
    fi
  fi
  if ! alive $WIN || [ "$(step_of runs/set$WIN/last.pt)" -ge 40000 ]; then break; fi
  sleep 3600
done
log "stage5: winner finished; final evaluations"
s=$(step_of runs/set$WIN/best.pt)
[ -f runs/final_synth_$WIN.json ]  || CUDA_VISIBLE_DEVICES=$GPU_WIN python3 tools/eval_synth.py --ckpt runs/set$WIN/best.pt --n 200 --out runs/final_synth_$WIN.json > runs/final_synth_$WIN.log 2>&1
[ -f runs/final_dml_$WIN.json ]    || CUDA_VISIBLE_DEVICES=$GPU_WIN python3 tools/eval_dml.py --ckpt runs/set$WIN/best.pt --side val --n 80 --out runs/final_dml_$WIN.json > runs/final_dml_$WIN.log 2>&1
[ -f runs/final_respat_$WIN.json ] || CUDA_VISIBLE_DEVICES=$GPU_WIN python3 tools/respat.py --ckpt runs/set$WIN/best.pt --n 40 --out runs/final_respat_$WIN.json > runs/final_respat_$WIN.log 2>&1
until ! alive PIT 2>/dev/null && ! pgrep -f "train.py --cfg $WIN --cost pit" >/dev/null || [ "$(step_of runs/setPIT/last.pt)" -ge 40000 ]; do sleep 1800; done
[ -f runs/final_synth_PIT.json ] || CUDA_VISIBLE_DEVICES=$GPU_WIN python3 tools/eval_synth.py --ckpt runs/setPIT/best.pt --n 200 --out runs/final_synth_PIT.json > runs/final_synth_PIT.log 2>&1
[ -f runs/final_dml_PIT.json ]   || CUDA_VISIBLE_DEVICES=$GPU_WIN python3 tools/eval_dml.py --ckpt runs/setPIT/best.pt --side val --n 80 --v1-json runs/v1arm_val_s0_n80.json --out runs/final_dml_PIT.json > runs/final_dml_PIT.log 2>&1
python3 - <<'EOF' >> docs/REPORT_2026-08-25.md
import json, glob, os
print("\n## 7. 결과 (autopilot 자동 기록, %s)\n" % __import__('datetime').date.today())
print("A/B: " + open("runs/ab_decision.txt").read().strip() + "\n")
for f in sorted(glob.glob("runs/final_*.json")):
    s = json.load(open(f))["summary"]
    keep = {k: v for k, v in s.items() if k not in ("ckpt", "v1_json")}
    print(f"### `{os.path.basename(f)}`\n```\n{json.dumps(keep, indent=1, ensure_ascii=False, default=float)}\n```\n")
EOF
cd /home/seung/mmhoa-hoa-derender-v2 && git add mmhoa/hoa_derender_v2/docs mmhoa/hoa_derender_v2/runs/*.json mmhoa/hoa_derender_v2/runs/ab_decision.txt 2>/dev/null; git commit -qm "v2(autopilot): final evaluations appended to report" || true
log "ALL_DONE"
