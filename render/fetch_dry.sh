#!/usr/bin/env bash
# LibriSpeech (clean) parquet shards from HuggingFace -- openslr.org was 35 kB/s from here (2026-08-25).
set -euo pipefail
cd "$(dirname "$0")/../data/dry"
BASE=https://huggingface.co/datasets/openslr/librispeech_asr/resolve/main/clean
mkdir -p validation train.100
curl -sL --retry 5 -C - -o validation/0000.parquet "$BASE/validation/0000.parquet"
for i in $(seq -f "%04g" 0 13); do
  curl -sL --retry 5 -C - -o train.100/$i.parquet "$BASE/train.100/$i.parquet"
  echo "done train.100/$i"
done
echo ALL_DONE
