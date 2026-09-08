#!/usr/bin/env bash
# Session-independent result scribe (2026-09-02). Runs as unit v2-scribe. Every 10 min:
#  * when a new final DML-val eval lands for any queued run, regenerate docs/RESULTS_AUTO.md
#    (tools/ablate_B_report.py table over every finished run, all vs setA@38k) and commit
#    the doc + that run's eval JSONs/logs (path-scoped git add, nothing else).
#  * always refresh runs/progress.txt (current run, step, ETA, host memory, watchdog hits)
#    -- the thing a human or a later session reads first.
# Idempotent; safe to restart. Exits when all runs are recorded.
set -uo pipefail
cd "$(dirname "$0")/.."
RUNS="abl_noang abl_q4 abl_l2 abl_half setA_seed1 a_q8 a_wexist3"
DOC=docs/RESULTS_AUTO.md
STATE=runs/scribe_recorded.txt; touch "$STATE"
LOG=runs/scribe.log
say() { echo "$(date '+%m-%d %H:%M:%S') $*" | tee -a "$LOG"; }
say "=== scribe start (pid $$) ==="
while true; do
  # ---- progress heartbeat
  {
    echo "updated: $(date '+%Y-%m-%d %H:%M:%S')"
    echo "units: $(systemctl --user list-units --all 'v2-*' --no-pager --plain 2>/dev/null | awk '/v2-/{printf "%s=%s ",$1,$4}')"
    echo "host: $(free -m | awk '/Mem:/{printf "used %d MB, avail %d MB",$3,$7}'); watchdog hits: $(wc -l < runs/mem_watchdog.log 2>/dev/null || echo 0)"
    for r in $RUNS; do
      f=runs/$r/log.jsonl; [ -f "$f" ] || { echo "$r: not started"; continue; }
      if [ -f "runs/eval_dml_val_${r}_final.json" ]; then echo "$r: DONE (evaluated)"; continue; fi
      last=$(grep '"ev": "train"' "$f" | tail -1)
      step=$(echo "$last" | python3 -c 'import sys,json;d=json.loads(sys.stdin.read() or "{}");print(d.get("step",0))' 2>/dev/null)
      sps=$(echo "$last" | python3 -c 'import sys,json;d=json.loads(sys.stdin.read() or "{}");print(d.get("s_per_step",2.25))' 2>/dev/null)
      eta=$(python3 -c "import datetime as d;print((d.datetime.now()+d.timedelta(seconds=(40000-int($step))*float($sps))).strftime('%m-%d %H:%M'))" 2>/dev/null)
      val=$(python3 - "$f" <<'PY'
import sys,json
last=None
for line in open(sys.argv[1]):
    if '"ev": "val"' in line: last=line
if last:
    d=json.loads(last); print(f"val@{d['step']}: si_sdr {d['si_sdr']:.2f} ang {d['ang_deg']:.1f} k_acc {d['k_acc']:.2f} qdiv {d['qdiv_db']:.1f}")
PY
)
      echo "$r: step $step/40000 (${sps}s/step, train ETA $eta) | $val"
    done
    echo "last chain: $(tail -1 runs/chain_BA.log 2>/dev/null)"
  } > runs/progress.txt.tmp && mv runs/progress.txt.tmp runs/progress.txt
  # ---- new results?
  new=""
  for r in $RUNS; do
    [ -f "runs/eval_dml_val_${r}_final.json" ] && ! grep -qx "$r" "$STATE" && new="$new $r"
  done
  if [ -n "$new" ]; then
    done_list=""; for r in $RUNS; do [ -f "runs/eval_dml_val_${r}_final.json" ] && done_list="$done_list $r"; done
    {
      echo "# RESULTS_AUTO — 자동 생성 결과표 (scribe, 마지막 갱신 $(date '+%Y-%m-%d %H:%M'))"
      echo
      echo "규칙: \`docs/B_ablation_prereg.md\` / \`A_count_prereg.md\` / \`S_seed_prereg.md\`. 전부 **val/합성**, 기준 setA@38k. 채택 결정 없음; 원장 등재는 사람이 \`NUMBERS.md\`에 한다(V2-ABL-*, V2-SEED-1, V2-A-*)."
      echo "산출물: \`runs/eval_dml_val_<run>_final.json\`, \`runs/eval_synth_<run>_final.json\`, \`runs/<run>/log.jsonl\`. 표 생성기: \`tools/ablate_B_report.py --names ...\`."
      echo
      python3 tools/ablate_B_report.py --names $done_list --out runs/auto_report.json 2>>"$LOG" || echo "(report generation failed — see runs/scribe.log)"
      echo
      echo "## 런별 학습 곡선 끝값 (val@마지막)"; echo
      for r in $done_list; do
        grep '"ev": "val"' runs/$r/log.jsonl | tail -1 | python3 -c "import sys,json;d=json.loads(sys.stdin.read());print(f'- \`$r\` val@{d[\"step\"]}: SI-SDR {d[\"si_sdr\"]:.2f}, ang {d[\"ang_deg\"]:.1f}°, k_acc {d[\"k_acc\"]:.2f}, qdiv {d[\"qdiv_db\"]:.1f} dB')"
      done
      echo; echo "## 기록 이력"; cat "$STATE" | sed 's/^/- recorded: /'
      for r in $new; do echo "- recorded: $r ($(date '+%m-%d %H:%M'))"; done
    } > "$DOC"
    for r in $new; do echo "$r" >> "$STATE"; done
    add="$DOC runs/auto_report.json"
    for r in $new; do add="$add runs/eval_dml_val_${r}_final.json runs/eval_synth_${r}_final.json runs/$r/log.jsonl runs/$r/config.json"; done
    git add $add 2>>"$LOG"
    git commit -q -m "auto(scribe): results landed for$new -- docs/RESULTS_AUTO.md regenerated (all finished runs vs setA@38k, val/synth only, no adoption decision)" 2>>"$LOG" && say "committed results for$new" || say "commit failed for$new (see $LOG)"
  fi
  all=1; for r in $RUNS; do grep -qx "$r" "$STATE" || all=0; done
  [ $all -eq 1 ] && { say "all runs recorded -> exit"; exit 0; }
  sleep 600
done
