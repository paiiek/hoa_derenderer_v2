#!/usr/bin/env bash
# Second training seed of the full model (docs/S_seed_prereg.md), derived from ablate_B.sh. Idempotent: re-running skips finished runs and
# resumes unfinished training from last.pt. Intended to run as a transient
# systemd --user service (see docs/B_ablation_prereg.md).
# 2026-08-31 20:17: first launch (workers 3, MemoryHigh 11G) was killed by systemd-oomd at
# 11.0 GB peak -- each worker holds one 1.3 GB shard and two coexist at a shard boundary.
# Now workers 2, hard cap only (MemoryMax 14G, no MemoryHigh so oomd does not pre-empt).
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=${ABL_GPU:-0}
STEPS=${STEPS:-40000}
LOG=runs/seed_check.log
say() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
V1JSON=runs/v1arm_val_s0_n80.json

run_one() {  # name  extra-args...
  local name=$1; shift
  local out=runs/$name
  mkdir -p "$out"
  local done_step=0
  # 2026-09-04: under pipefail a log with no val line yet made this "0\n0" (python 0 + fallback 0),
  # the integer test then failed and training was SKIPPED (seed-1 incident). Take the first line only.
  [ -f "$out/log.jsonl" ] && done_step=$( { grep '"ev": "val"' "$out/log.jsonl" | tail -1 | python3 -c 'import sys,json;print(json.loads(sys.stdin.read() or "{}").get("step",0))' 2>/dev/null || echo 0; } | head -1)
  done_step=${done_step:-0}
  if [ "${done_step:-0}" -lt "$STEPS" ]; then
    say "TRAIN $name start (resume from $done_step) args: $*"
    python3 v2model/train.py --cfg A --out "$out" --workers "${WORKERS:-2}" --steps "$STEPS" "$@" >> "$out.log" 2>&1
    local rc=$?
    say "TRAIN $name exit $rc"
    [ $rc -ne 0 ] && return $rc
  else
    say "TRAIN $name already at $done_step, skip"
  fi
  if [ ! -f "runs/eval_synth_${name}_final.json" ]; then
    say "EVAL synth $name"
    python3 tools/eval_synth.py --ckpt "$out/best.pt" --n 200 --device cuda:0 --out "runs/eval_synth_${name}_final.json" > "runs/eval_synth_${name}.log" 2>&1 || say "EVAL synth $name FAILED"
  fi
  if [ ! -f "runs/eval_dml_val_${name}_final.json" ]; then
    say "EVAL dml val $name"
    python3 tools/eval_dml.py --ckpt "$out/best.pt" --side val --v1-json "$V1JSON" --device cuda:0 --no-combined --out "runs/eval_dml_val_${name}_final.json" > "runs/eval_dml_val_${name}.log" 2>&1 || say "EVAL dml $name FAILED"
  fi
  say "DONE $name"
}

say "=== seed_check driver start (gpu $CUDA_VISIBLE_DEVICES, steps $STEPS) ==="
run_one setA_seed1 --seed 1
say "=== seed_check ALL_DONE ==="
