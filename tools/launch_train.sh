#!/usr/bin/env bash
# Survives the session: wait for the dry download, pack it, launch both configs.
# Re-running is safe -- packing is skipped if done, training resumes from last.pt.
set -uo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
until grep -q ALL_DONE runs/fetch_dry.log; do sleep 30; done
[ -f data/dry/train100/offsets.npy ] || python3 render/pack_dry.py data/dry/train.100 data/dry/train100 > runs/pack_train100.log 2>&1
STEPS=${STEPS:-40000}
until [ "$(ls data/train_render/shard_*.npz 2>/dev/null | wc -l)" -ge "${MIN_SHARDS:-24}" ]; do sleep 60; done
export OMP_NUM_THREADS=2
# 2026-08-26: after the query-collapse fix the A/B (n_fft) stage is dropped -- A won 5k
# clearly and the fix does not touch the STFT.  GPU0 = Hungarian (full cost), GPU1 = uPIT.
CUDA_VISIBLE_DEVICES=0 nohup python3 v2model/train.py --cfg A --out runs/setA --workers 3 --steps $STEPS >> runs/setA.log 2>&1 &
CUDA_VISIBLE_DEVICES=1 nohup python3 v2model/train.py --cfg A --cost pit --out runs/setPIT --workers 3 --steps $STEPS >> runs/setPIT.log 2>&1 &
wait
