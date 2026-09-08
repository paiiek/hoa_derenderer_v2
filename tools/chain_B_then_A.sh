#!/usr/bin/env bash
# Durable B -> report -> A chain (2026-09-01). Runs as transient unit v2-chain-BA so it
# survives interactive-session loss. Waits for tools/ablate_B.sh to log ALL_DONE; if the
# v2-ablate-B unit dies before that, relaunches it (idempotent driver, last.pt resume),
# at most MAX_RELAUNCH times. Then writes the B comparison table and execs the A driver
# (docs/A_count_prereg.md) on the same GPU -- so B and A never overlap.
# 2026-09-02 (user rule, absolute): ONE training at a time on the host, since spatial_engine
# builds/tests share the 31 GB box. Order is now B -> report -> seed-1 (docs/S_seed_prereg.md,
# needed for the ICASSP page) -> A (TASLP only). Caps lowered to 9G (measured need ~5 GB).
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=runs/chain_BA.log
say() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
MAX_RELAUNCH=${MAX_RELAUNCH:-3}
relaunched=0
say "=== chain B->A start (pid $$) ==="
while ! grep -q 'ablate_B ALL_DONE' runs/ablate_B.log 2>/dev/null; do
  if ! systemctl --user is-active --quiet v2-ablate-B; then
    if [ "$relaunched" -ge "$MAX_RELAUNCH" ]; then
      say "B unit inactive and relaunch budget ($MAX_RELAUNCH) exhausted -- giving up, A NOT started"
      exit 1
    fi
    relaunched=$((relaunched+1))
    say "B unit inactive without ALL_DONE -> relaunch #$relaunched"
    systemctl --user reset-failed v2-ablate-B 2>/dev/null
    systemd-run --user --unit v2-ablate-B --working-directory="$PWD" \
      -p MemoryMax=9G -p MemorySwapMax=0 -p Nice=15 \
      --setenv=ABL_GPU=1 --setenv=WORKERS=2 /usr/bin/bash tools/ablate_B.sh \
      >> "$LOG" 2>&1 || say "relaunch failed"
    sleep 120
  fi
  sleep 300
done
say "B ALL_DONE -> report"
python3 tools/ablate_B_report.py > runs/ablate_B_report.log 2>&1 && say "report ok (runs/ablate_B_report.json)" || say "report FAILED (see runs/ablate_B_report.log)"
export ABL_GPU=${ABL_GPU:-1} WORKERS=${WORKERS:-2}
# Drivers are idempotent (last.pt resume), so a training killed by the host watchdog
# (tools/mem_watchdog.sh, MemAvailable floor) or by systemd-oomd is simply re-run.
retry() {  # label script
  local i; for i in 1 2 3 4 5; do
    /usr/bin/bash "$2" >> "$LOG" 2>&1 && return 0
    say "$1 exited non-zero (attempt $i/5) -- waiting 10 min for memory to settle, then resume"; sleep 600
  done; say "$1 gave up after 5 attempts"; return 1
}
say "-> seed-1 driver (serial, same GPU; docs/S_seed_prereg.md)"
retry seed_check tools/seed_check.sh
say "-> A driver"
retry ablate_A tools/ablate_A.sh
say "=== chain ALL_DONE ==="
