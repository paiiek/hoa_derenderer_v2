"""Speech scenes for the v2 de-renderer: real dry stems through the v1 renderer.

Everything spatial is IMPORTED from v1 (`mmhoa/hoa_derender`): the ACN/SN3D
convention, the moving-source encoder, the image-source early reflections and
the isotropic tail. v1 is read-only from here -- one convention, one source.
The only thing that changes is the stimulus: v1 trained on synthetic harmonic
stems; v2 draws LibriSpeech utterances, because the real evaluation corpus
(AMBISONIC-DML) is dialogue.

Scenes are deterministic in (seed0 + index), so a "10 h dataset" is a seed range,
not 10 h on disk. Source count is drawn uniformly from `k` and returned padded to
`k_max` with a `valid` mask: the model has to predict how many there are.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import Dataset

V1 = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                  "hoa_derender")
if V1 not in sys.path:
    sys.path.insert(0, V1)

from data.synth import ReverbSpec, SourceSpec, random_walk_trajectory, synthesise_scene  # noqa: E402

SR = 16000
CTRL = 50.0
HERE = os.path.dirname(os.path.abspath(__file__))
DRY_ROOT = os.path.join(os.path.dirname(HERE), "data", "dry")


class LibriStems:
    """Random fixed-length crops from a packed LibriSpeech split (see render/pack_dry.py).

    `audio.i16` is one flat int16 memmap, `offsets.npy` the utterance boundaries,
    so a crop is an O(1) slice and DataLoader workers share the page cache.
    """

    def __init__(self, split="train100", root=DRY_ROOT):
        d = os.path.join(root, split)
        if not os.path.exists(os.path.join(d, "offsets.npy")):
            raise FileNotFoundError(f"{d} not packed; run render/pack_dry.py")
        self.audio = np.memmap(os.path.join(d, "audio.i16"), dtype=np.int16, mode="r")
        self.offsets = np.load(os.path.join(d, "offsets.npy"))
        self.speaker = json.load(open(os.path.join(d, "meta.json")))["speaker"]

    def __len__(self):
        return len(self.offsets) - 1

    def utterance(self, idx):
        x = np.asarray(self.audio[self.offsets[idx]:self.offsets[idx + 1]], dtype=np.float64) / 32768.0
        return x, int(self.speaker[idx])

    def crop(self, n, rng, min_active=0.5):
        """A crop of `n` samples with at least `min_active` of its RMS frames above a floor."""
        for _ in range(50):
            x, spk = self.utterance(int(rng.integers(len(self))))
            if len(x) < n:
                x = np.pad(x, (0, n - len(x)))
            s = int(rng.integers(0, len(x) - n + 1))
            c = x[s:s + n]
            fr = c[: (n // 400) * 400].reshape(-1, 400)
            rms = np.sqrt((fr ** 2).mean(1) + 1e-12)
            if (rms > 0.02 * rms.max()).mean() >= min_active and rms.max() > 1e-4:
                c = c - c.mean()
                return c / np.sqrt((c ** 2).mean()), spk
        return c / np.sqrt((c ** 2).mean() + 1e-12), spk


class MixedStems:
    """Draw each crop from one of several packed splits (uniform over splits by default).

    Used to mix LibriSpeech with the DML train-side music stems: the real corpus is
    music, and a speech-only model would be evaluated out of domain.
    """

    def __init__(self, splits, root=DRY_ROOT, weights=None):
        self.parts = [LibriStems(sp, root) for sp in splits]
        w = np.ones(len(self.parts)) if weights is None else np.asarray(weights, float)
        self.w = w / w.sum()

    def __len__(self):
        return sum(len(p) for p in self.parts)

    def crop(self, n, rng, min_active=0.5):
        return self.parts[int(rng.choice(len(self.parts), p=self.w))].crop(n, rng, min_active)


def stems_from_spec(spec, root=DRY_ROOT):
    """'train100' -> LibriStems; 'train100,dml_train' -> MixedStems (uniform)."""
    names = [x for x in spec.split(",") if x]
    return LibriStems(names[0], root) if len(names) == 1 else MixedStems(names, root)


class SpeechSceneDataset(Dataset):
    """Deterministic speech scenes. Same batch contract as v1 SceneDataset.

    Conditions per scene (all drawn from the seed):
      k ~ U{k}, T60 ~ U[t60], DRR ~ U[drr_db] (or anechoic with p_anechoic),
      shoebox room ~ U[room_lo, room_hi], per-source gain ~ U[-gain_db, +gain_db],
      trajectories = v1 random walks (25 deg/s).
    """

    def __init__(self, n_items, stems: LibriStems, k=(1, 2, 3, 4), order=3, dur=4.0,
                 t60=(0.2, 1.0), drr_db=(-5.0, 15.0), p_anechoic=0.1,
                 room_lo=(4.0, 4.0, 2.5), room_hi=(10.0, 8.0, 4.0), gain_db=5.0,
                 seed0=0, sr=SR):
        self.n_items = int(n_items)
        self.stems = stems
        self.k = tuple(k)
        self.k_max = max(self.k)
        self.order = int(order)
        self.dur = float(dur)
        self.t60 = t60
        self.drr = drr_db
        self.p_anechoic = float(p_anechoic)
        self.room_lo, self.room_hi = np.asarray(room_lo), np.asarray(room_hi)
        self.gain_db = float(gain_db)
        self.seed0 = int(seed0)
        self.sr = int(sr)

    def __len__(self):
        return self.n_items

    def draw(self, seed):
        rng = np.random.default_rng(seed * 7919 + 13)
        k = int(rng.choice(self.k))
        t60 = float(rng.uniform(*self.t60))
        drr = None if rng.random() < self.p_anechoic else float(rng.uniform(*self.drr))
        room = tuple(float(v) for v in rng.uniform(self.room_lo, self.room_hi))
        rec = tuple(float(v) for v in rng.uniform(0.3 * np.asarray(room), 0.7 * np.asarray(room)))
        gains = rng.uniform(-self.gain_db, self.gain_db, size=k)
        return k, t60, drr, room, rec, gains

    def scene(self, i):
        seed = self.seed0 + int(i)
        k, t60, drr, room, rec, gains = self.draw(seed)
        n_ctrl = int(round(self.dur * CTRL)) + 1
        n = int(round((n_ctrl - 1) / CTRL * self.sr)) + 1
        specs = []
        for j in range(k):
            rng = np.random.default_rng(seed * 100 + j)
            dry, spk = self.stems.crop(n, rng)
            dry = dry * 10 ** (gains[j] / 20.0)
            t, az, el, dist = random_walk_trajectory(self.dur, CTRL, rng)
            specs.append(SourceSpec(dry=dry, az_deg=az, el_deg=el, dist=dist,
                                    t_ctrl=t, label=f"spk{spk}"))
        reverb = None if drr is None else ReverbSpec(
            t60=t60, drr_db=drr, seed=seed, room=room, receiver=rec,
            absorption=0.3, refl_order=2, early_frac=0.5)
        return synthesise_scene(specs, self.sr, order=self.order, reverb=reverb), specs, drr

    def __getitem__(self, i):
        scene, specs, drr = self.scene(i)
        k = len(specs)
        n_ctrl = int(round(self.dur * CTRL)) + 1
        T = scene.mixture.shape[0]
        dry = np.zeros((self.k_max, T), dtype=np.float32)
        az = np.full((self.k_max, n_ctrl), np.nan, dtype=np.float32)
        el = np.full((self.k_max, n_ctrl), np.nan, dtype=np.float32)
        valid = np.zeros(self.k_max, dtype=np.float32)
        for j in range(k):
            dry[j] = scene.dry[j][:T]
            az[j] = specs[j].az_deg[:n_ctrl]
            el[j] = specs[j].el_deg[:n_ctrl]
            valid[j] = 1.0
        return {
            "mixture": torch.from_numpy(scene.mixture.T.astype(np.float32)),  # (C,T)
            "dry": torch.from_numpy(dry),                                     # (K,T)
            "az": torch.from_numpy(az),                                       # (K,C_ctrl)
            "el": torch.from_numpy(el),
            "valid": torch.from_numpy(valid),
            "k": k,
            "drr": -99.0 if drr is None else float(drr),
        }


class PrerenderedDataset(Dataset):
    """Shards written by render/prerender.py. Same item contract as SpeechSceneDataset.

    Item i = shard i // S, row i % S. Shards are loaded lazily and one is kept per
    worker, so a DataLoader with a *sequential* index order streams the disk.
    """

    def __init__(self, root, n=None):
        self.files = sorted(os.path.join(root, f) for f in os.listdir(root) if f.endswith(".npz") and ".tmp" not in f)
        if not self.files:
            raise FileNotFoundError(root)
        self.S = int(np.load(self.files[0])["k"].shape[0])
        self.n = min(n or 10 ** 12, self.S * len(self.files))
        self._i, self._z = -1, None

    def __len__(self):
        return self.n

    def _shard(self, j):
        if j != self._i:
            self._z = None                     # release the old shard BEFORE loading the next:
            z = np.load(self.files[j])         # otherwise two 1.3 GB shards coexist per worker
            self._z = {k: z[k] for k in z.files}
            self._i = j
            # 2026-09-01: drop the shard's page cache right away. Under a cgroup
            # MemoryMax the 87 GB shard stream otherwise pins file cache at the cap and
            # the constant reclaim shows up as memory PSI on the whole user slice, which
            # systemd-oomd (Ubuntu default: kill at 50 % pressure) answers by killing the
            # highest-pgscan unit -- this one (v2-ablate-B, 2026-09-01 13:25, step 28500).
            # Pure cache hint: bytes read are unchanged.
            try:
                fd = os.open(self.files[j], os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            except OSError:
                pass
        return self._z

    def __getitem__(self, i):
        z = self._shard(i // self.S)
        r = i % self.S
        return {"mixture": torch.from_numpy(z["mixture"][r].astype(np.float32)),
                "dry": torch.from_numpy(z["dry"][r].astype(np.float32)),
                "az": torch.from_numpy(z["az"][r]), "el": torch.from_numpy(z["el"][r]),
                "valid": torch.from_numpy(z["valid"][r]), "k": int(z["k"][r]), "drr": float(z["drr"][r])}
