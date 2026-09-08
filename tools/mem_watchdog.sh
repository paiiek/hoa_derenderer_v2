#!/usr/bin/env bash
# Host memory floor watchdog (2026-09-02, user rule: the box must never OOM; spatial_engine
# builds/tests share it). Every 20 s: if MemAvailable < FLOOR_MB, SIGTERM every v2 training
# process (they hold ~5 GB and resume from last.pt via the idempotent drivers / chain retry).
# Never touches anything but v2model/train.py and the v2 eval scripts.
FLOOR_MB=${FLOOR_MB:-3000}
LOG=$(dirname "$0")/../runs/mem_watchdog.log
while true; do
  avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  if [ "$avail" -lt "$FLOOR_MB" ]; then
    pids=$(pgrep -f 'v2model/train.py|tools/eval_synth.py|tools/eval_dml.py')
    if [ -n "$pids" ]; then
      echo "$(date '+%m-%d %H:%M:%S') MemAvailable ${avail} MB < ${FLOOR_MB} -> TERM v2 jobs: $pids" >> "$LOG"
      kill -TERM $pids 2>/dev/null; sleep 60
    fi
  fi
  sleep 20
done
