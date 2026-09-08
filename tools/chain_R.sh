#!/usr/bin/env bash
# Chain R: three rival-formulation runs, serial on one GPU, after the A levers.
# Same idempotent driver as tools/ablate_A.sh -- a finished run is skipped, an
# unfinished one resumes from last.pt -- plus one extra reader per run:
# tools/eval_oracle_sel.py, so every run says whether a low DML score is a
# separation failure or a selection failure (docs/PIT_SELECTION_DIAG.md).
#
#   pit_q4      uPIT with exactly k_max slots (the fixed-k learned baseline)
#   libri_only  no DML corpus stems in training (prices same-production exposure).
#               RENDERED ON THE FLY: a libri-only prerender would need ~92 GB and
#               the disk has ~70 GB free. On-the-fly draws a FRESH scene every step
#               instead of running epochs over the fixed 36 k-scene set, so this arm
#               is if anything favoured on scene diversity -- a loss here is
#               conservative. Noted in docs/NUMBERS.md with the row.
#   slot_fixed  DeepASA-style ordered slots, no Hungarian matching (--cost fixed)
#
# Launch:
#   systemctl --user reset-failed v2-chain-R
#   systemd-run --user --unit v2-chain-R --working-directory=$PWD \
#     -p MemoryMax=9G -p MemorySwapMax=0 -p Nice=15 \
#     --setenv=ABL_GPU=1 --setenv=WORKERS=2 /usr/bin/bash tools/chain_R.sh
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export CUDA_VISIBLE_DEVICES=${ABL_GPU:-1}
STEPS=${STEPS:-40000}
LOG=runs/chain_R.log
say() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
V1JSON=runs/v1arm_val_s0_n80.json

run_one() {  # name  extra-args...
  local name=$1; shift
  local out=runs/$name
  mkdir -p "$out"
  local done_step=0
  # first line only: under pipefail an empty grep otherwise made this "0\n0" and the
  # integer test below silently SKIPPED training (seed-1 incident, 2026-09-04).
  [ -f "$out/log.jsonl" ] && done_step=$( { grep '"ev": "val"' "$out/log.jsonl" | tail -1 | python3 -c 'import sys,json;print(json.loads(sys.stdin.read() or "{}").get("step",0))' 2>/dev/null || echo 0; } | head -1)
  done_step=${done_step:-0}
  if [ "${done_step:-0}" -lt "$STEPS" ]; then
    if [ "$(pgrep -fc '^python3 v2model/train.py')" != "0" ]; then
      say "REFUSING $name: another trainer is running"; return 1
    fi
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
  if [ ! -f "runs/oracle_sel_${name}.json" ]; then
    say "EVAL oracle-sel $name"
    python3 tools/eval_oracle_sel.py --ckpt "$out/best.pt" --v1-json "$V1JSON" --device cuda:0 --out "runs/oracle_sel_${name}.json" > "runs/oracle_sel_${name}.log" 2>&1 || say "EVAL oracle-sel $name FAILED"
  fi
  say "DONE $name"
}

say "=== chain_R driver start (gpu $CUDA_VISIBLE_DEVICES, steps $STEPS) ==="
run_one pit_q4     --cost pit --n-queries 4
run_one libri_only --train-split train100 --data-dir ''
run_one slot_fixed --cost fixed
say "=== chain_R ALL_DONE ==="
