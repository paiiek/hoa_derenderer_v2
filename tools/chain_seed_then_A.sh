#!/usr/bin/env bash
# 2026-09-04 replacement for the tail of chain_B_then_A.sh after the seed-1 skip incident:
# seed-1 (ICASSP-relevant) first, then the A levers (TASLP), serial on one GPU, each with resume-retry.
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=runs/chain_SA.log
say() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
export ABL_GPU=${ABL_GPU:-1} WORKERS=${WORKERS:-2}
retry() { local i; for i in 1 2 3 4 5; do /usr/bin/bash "$2" >> "$LOG" 2>&1 && return 0; say "$1 exited non-zero (attempt $i/5) -- 10 min, then resume"; sleep 600; done; say "$1 gave up"; return 1; }
say "=== chain seed-1 -> A start (pid $$) ==="
retry seed_check tools/seed_check.sh
retry ablate_A tools/ablate_A.sh
say "=== chain SA ALL_DONE ==="
