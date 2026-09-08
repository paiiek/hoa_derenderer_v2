#!/usr/bin/env bash
# Minimal progress heartbeat for chain R (unit v2-progress-R). Refreshes
# runs/progress.txt every 5 min: units, host memory, watchdog hits, per-run step
# and ETA. Writes NOTHING else -- no git, no docs (tools/scribe.sh, which also
# commits, has finished its own run list and is intentionally not restarted).
set -uo pipefail
cd "$(dirname "$0")/.."
RUNS=${RUNS:-"pit_q4 libri_only slot_fixed"}
STEPS=${STEPS:-40000}
while true; do
  {
    echo "updated: $(date '+%Y-%m-%d %H:%M:%S')  (chain R)"
    echo "units: $(systemctl --user list-units --all 'v2-*' --no-pager --plain 2>/dev/null | awk '/v2-/{printf "%s=%s ",$1,$4}')"
    echo "host: $(free -m | awk '/Mem:/{printf "used %d MB, avail %d MB",$3,$7}'); watchdog hits: $(wc -l < runs/mem_watchdog.log 2>/dev/null || echo 0)"
    for r in $RUNS; do
      f=runs/$r/log.jsonl
      [ -f "$f" ] || { echo "$r: not started"; continue; }
      [ -f "runs/oracle_sel_${r}.json" ] && { echo "$r: DONE (evaluated)"; continue; }
      last=$(grep '"ev": "train"' "$f" | tail -1)
      step=$(echo "$last" | python3 -c 'import sys,json;d=json.loads(sys.stdin.read() or "{}");print(d.get("step",0))' 2>/dev/null)
      sps=$(echo "$last" | python3 -c 'import sys,json;d=json.loads(sys.stdin.read() or "{}");print(d.get("s_per_step",2.35))' 2>/dev/null)
      eta=$(python3 -c "import datetime as d;print((d.datetime.now()+d.timedelta(seconds=($STEPS-int($step))*float($sps))).strftime('%m-%d %H:%M'))" 2>/dev/null)
      val=$(python3 - "$f" <<'PY'
import sys, json
last = None
for line in open(sys.argv[1]):
    if '"ev": "val"' in line:
        last = line
if last:
    d = json.loads(last)
    print(f"val@{d['step']}: si_sdr {d['si_sdr']:.2f} ang {d['ang_deg']:.1f} k_acc {d['k_acc']:.2f} qdiv {d['qdiv_db']:.1f}")
PY
)
      echo "$r: step $step/$STEPS (${sps}s/step, train ETA $eta) | $val"
    done
    echo "chain log: $(tail -1 runs/chain_R.log 2>/dev/null)"
  } > runs/progress.txt.tmp && mv runs/progress.txt.tmp runs/progress.txt
  command sleep 300
done
