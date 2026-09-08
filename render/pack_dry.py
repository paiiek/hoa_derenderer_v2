#!/usr/bin/env python3
"""Decode the LibriSpeech parquet shards once into a flat int16 memmap + offsets.

Random crops across 100 h are then O(1) reads; reading a 460 MB parquet shard per
crop (what a naive loader does) is not.
"""
import io
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf

root = sys.argv[1]            # data/dry/train.100
out = sys.argv[2]             # data/dry/train100
files = sorted(f for f in os.listdir(root) if f.endswith(".parquet"))
os.makedirs(out, exist_ok=True)
offsets, spk, total = [0], [], 0
with open(os.path.join(out, "audio.i16"), "wb") as fo:
    for f in files:
        t = pq.read_table(os.path.join(root, f), columns=["audio", "speaker_id"])
        for row, s in zip(t.column("audio").to_pylist(), t.column("speaker_id").to_pylist()):
            x, sr = sf.read(io.BytesIO(row["bytes"]), dtype="int16")
            assert sr == 16000
            fo.write(x.tobytes())
            total += len(x)
            offsets.append(total)
            spk.append(int(s))
        print(f, total / 16000 / 3600, "h", flush=True)
np.save(os.path.join(out, "offsets.npy"), np.asarray(offsets, dtype=np.int64))
json.dump({"speaker": spk, "sr": 16000, "n": len(spk)}, open(os.path.join(out, "meta.json"), "w"))
print("DONE", len(spk), "utterances", total / 16000 / 3600, "h")
