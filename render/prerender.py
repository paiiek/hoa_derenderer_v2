#!/usr/bin/env python3
"""Render a fixed training set to disk so training is GPU-bound.

On-the-fly rendering costs ~0.55 s per 4 s scene on one core; two trainers with six
workers each were data-bound at 5 s/step. Rendering once with every core and
reading float16 shards makes a step ~1 s. Scenes stay deterministic in their seed
(same SpeechSceneDataset), so the set is reproducible from (seed0, n).

Shard layout: data/train_render/shard_XXXXX.npz with
  mixture (S,16,T) f16, dry (S,4,T) f16, az/el (S,4,201) f32, valid (S,4) f32, k (S,), drr (S,)
"""
from __future__ import annotations

import argparse
import os
import sys
from multiprocessing import Pool

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from render.scenes import SpeechSceneDataset, stems_from_spec  # noqa: E402

_ds = None


def _init(split, seed0, kmax):
    global _ds
    _ds = SpeechSceneDataset(10 ** 9, stems_from_spec(split), k=tuple(range(1, kmax + 1)), order=3, seed0=seed0)


def _one(i):
    b = _ds[i]
    return (b["mixture"].numpy().astype(np.float16), b["dry"].numpy().astype(np.float16),
            b["az"].numpy(), b["el"].numpy(), b["valid"].numpy(), b["k"], b["drr"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=36_000)
    ap.add_argument("--shard", type=int, default=500)
    ap.add_argument("--split", default="train100,dml_train")
    ap.add_argument("--seed0", type=int, default=1_000_000)
    ap.add_argument("--kmax", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "train_render"))
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    with Pool(a.procs, initializer=_init, initargs=(a.split, a.seed0, a.kmax)) as pool:
        for s0 in range(0, a.n, a.shard):
            path = os.path.join(a.out, f"shard_{s0 // a.shard:05d}.npz")
            if os.path.exists(path):
                continue
            items = pool.map(_one, range(s0, min(s0 + a.shard, a.n)), chunksize=8)
            np.savez(path + ".tmp.npz", mixture=np.stack([x[0] for x in items]), dry=np.stack([x[1] for x in items]),
                     az=np.stack([x[2] for x in items]), el=np.stack([x[3] for x in items]),
                     valid=np.stack([x[4] for x in items]), k=np.array([x[5] for x in items]),
                     drr=np.array([x[6] for x in items]))
            os.replace(path + ".tmp.npz", path)
            print("wrote", path, flush=True)
    print("DONE")


if __name__ == "__main__":
    main()
