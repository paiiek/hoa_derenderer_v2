#!/usr/bin/env python3
"""Pack the DRY stems of v1's DML *train* scenes (mono, 16 kHz) as a second stimulus
stream. The real evaluation corpus is two multitrack MUSICAL pieces, not speech, so
speech-only training is a domain mismatch. Train-side only: v1 val/test ids never
enter here (v1 data/splits/dml_scene_split.json is the authority).
"""
import json
import os
import sys

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

V1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "hoa_derender")
side = sys.argv[1] if len(sys.argv) > 1 else "train"
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "dry", f"dml_{side}")
split = json.load(open(os.path.join(V1, "data/splits/dml_scene_split.json")))
kept = {r["id"]: r for r in json.load(open(os.path.join(V1, "data/splits/dml_pairs.json")))["kept"]
        if r["group"] == "dialogue"}
ids = [i for i in split[side] if i in kept]
os.makedirs(out, exist_ok=True)
offsets, spk, total = [0], [], 0
with open(os.path.join(out, "audio.i16"), "wb") as fo:
    for i in ids:
        x, sr = sf.read(kept[i]["dry"], always_2d=True)
        x = x.mean(1)
        x = resample_poly(x, 16000, sr)
        x = np.clip(x / (np.abs(x).max() + 1e-9) * 0.9, -1, 1)
        fo.write((x * 32767).astype(np.int16).tobytes())
        total += len(x); offsets.append(total); spk.append(int(i))
np.save(os.path.join(out, "offsets.npy"), np.asarray(offsets, dtype=np.int64))
json.dump({"speaker": spk, "sr": 16000, "n": len(spk), "side": side, "ids": ids},
          open(os.path.join(out, "meta.json"), "w"))
print("DONE", side, len(ids), "scenes", total / 16000 / 3600, "h")
