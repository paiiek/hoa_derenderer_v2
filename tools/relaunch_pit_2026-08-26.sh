#!/usr/bin/env bash
# one-shot: wait for the collapsed setPIT run to exit, archive it, start the fixed uPIT arm on GPU1, start autopilot
set -uo pipefail; cd "$(dirname "$0")/.."
until ! pgrep -f "^python3 v2model/train.py --cfg A --cost pit" >/dev/null; do sleep 60; done
mv runs/setPIT runs/setPIT.log runs/collapsed_2026-08-26/ 2>/dev/null
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=2
CUDA_VISIBLE_DEVICES=1 nohup python3 v2model/train.py --cfg A --cost pit --out runs/setPIT --workers 3 --steps 40000 >> runs/setPIT.log 2>&1 &
sleep 5
nohup bash tools/autopilot.sh > runs/autopilot.log 2>&1 &
echo "$(date '+%F %T') relaunched setPIT (GPU1) + autopilot" >> runs/launch.log
