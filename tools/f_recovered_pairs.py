#!/usr/bin/env python3
"""F -- build the RECOVERED dry<->HOA pairs as a v1-compatible split.

Turns the recipes of docs/F_expedition_diag.md and docs/F_dialogue_rejects_diag.md
into records the UNCHANGED v1 loader (`hoa_derender/tools/b4_real_eval.py::load_scene`)
can consume, i.e. the same keys as v1 `data/splits/dml_pairs.json` "kept" entries
(group, id, dry, hoa, sr, hoa_ch, sec, lag, corr) plus:

  key        f"{group}{id}"   -- ids collide across groups (v1 NUMBERS X41)
  source     "PRE" | "ORIGINAL" | "PRE hoa + ORIGINAL dry"
  recipe     free text: what was done and why
  span_s     [t0, t1] usable span in the HOA file's own timeline (seconds)
  exclude_s  [[t0, t1], ...] intervals a window sampler must avoid (inside span_s
             and outside it: seams +-0.15 s, digital silence >= 1 s in W or dry,
             stretches where the 1 s lag track is not coherent for >= 2 s, and
             everything outside span_s)
  gain_lr    per-channel dry multipliers to apply before mean(L,R); [1, 1] for
             every record here (46/47 are served with the ORIGINAL dry instead)
  lag_post / seam_s   expedition only: lag after the one-block dropout, and the
             dropout block start; `lag` is the pre-seam lag (the loader's +-1.5 s
             local alignment absorbs the 1024-sample step, see f_window_check.py)
  notes

Scenes: expedition 1-10 (PRE), dialogue 45 (ORIGINAL both), 46/47 (PRE hoa +
ORIGINAL dry: both files are the whole 314 s session at the same cut, and it keeps
the loader's mean(L,R) valid because DML's per-channel normalisation only touched
the PRE dry), 48 (PRE, mute excluded), 65-78 (ORIGINAL dry i <-> ORIGINAL hoa
rot(i), rot = +2 cyclic inside the block). Left out: 6, 105 (blank HOA), 85 (broken
at source); 76->78 is kept only if it passes the gate.

Every record is re-gated with the UNCHANGED v1 `pair_lag` (b3_make_split.py:39) at
48 kHz on the first 30 s of its usable span -- the longest contiguous run of span_s
minus exclude_s (expedition: the pre-seam segment) -- and must reach corr >= 0.9.
`corr_first30_of_span` records the naive first-30-s value as well.

    cd /home/seung/mmhoa-hoa-derender-v2/mmhoa/hoa_derender_v2
    ~/bin/oomguard -m 6G -H 5G -n 15 -- env OMP_NUM_THREADS=4 python3 tools/f_recovered_pairs.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import soundfile as sf

V1 = "/home/seung/mmhoa/hoa_derender"
sys.path.insert(0, os.path.join(V1, "tools"))
from b3_make_split import pair_lag, LAG_FAMILY  # noqa: E402  (unchanged v1 gate)

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = os.path.dirname(HERE)
DIAG = os.path.join(HERE, "expedition_diag")
ROOT = os.path.expanduser("~/amb_dataset/dml_download/01.REFINED DATA")
EXP_PRE = os.path.join(ROOT, "EXPEDITION/PRE-PROCESSED")
DIA_PRE = os.path.join(ROOT, "DIALOGUE/PRE_PROCESSED")
DIA_ORIG = os.path.join(ROOT, "DIALOGUE/ORIGINAL")
SR = 48000
SILENT_DB = -120.0          # "digital silence" for a 1024-sample block
MIN_CORR = 0.9
ROT = {65: 67, 66: 68, 67: 69, 68: 70, 69: 71, 70: 72, 71: 73, 72: 74, 73: 75,
       74: 76, 75: 77, 76: 78, 77: 65, 78: 66}          # dry i -> hoa ROT[i]


# ----------------------------------------------------------------- io helpers
def read_w(path):
    """W channel only, block-wise (36 ch float32 files are up to 2 GB)."""
    info = sf.info(path)
    out = np.empty(info.frames, np.float64)
    pos = 0
    with sf.SoundFile(path) as f:
        while pos < info.frames:
            x = f.read(SR * 20, dtype="float32", always_2d=True)
            if len(x) == 0:
                break
            out[pos:pos + len(x)] = x[:, 0]
            pos += len(x)
    return out[:pos]


def read_dry_mean(path):
    return sf.read(path, always_2d=True, dtype="float64")[0].mean(1)


def block_db(x, blk=1024):
    n = len(x) // blk
    return 20 * np.log10(np.sqrt((x[:n * blk].reshape(n, blk) ** 2).mean(1)) + 1e-12)


def runs_of(mask, blk_s, min_s):
    """[(t0, t1)] runs of True in a block mask, at least min_s long."""
    out, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            if (i - start) * blk_s >= min_s:
                out.append((round(start * blk_s, 3), round(i * blk_s, 3)))
            start = None
    return out


def merge(intervals):
    iv = sorted((float(a), float(b)) for a, b in intervals if b > a)
    out = []
    for a, b in iv:
        if out and a <= out[-1][1] + 1e-9:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [[round(a, 3), round(b, 3)] for a, b in out]


def align(dm, w, lag):
    """dry_al[n] ~ w_al[n] for a negative lag (HOA lags dry)."""
    if lag < 0:
        d, ww = dm[:len(dm) + lag], w[-lag:]
    else:
        d, ww = dm[lag:], w[:len(w) - lag]
    n = min(len(d), len(ww))
    return d[:n], ww[:n]


def lag_track(dm, w, lag0, frame_s=1.0, win_s=0.1, min_corr=0.8):
    """Per-1 s-frame (lag, corr) around lag0; (t in HOA timeline, lag, corr, w_dB)."""
    d, ww = align(dm, w, lag0)
    off = (-lag0) / SR if lag0 < 0 else 0.0          # aligned index -> HOA timeline
    n = int(SR * frame_s)
    out = []
    for s in range(0, len(d) - n + 1, n):
        e = 20 * np.log10(np.sqrt((ww[s:s + n] ** 2).mean()) + 1e-12)
        lg, pk = _pair_lag_win(d[s:s + n], ww[s:s + n], frame_s, win_s)
        out.append((round(s / SR + off, 3), int(lg + lag0), float(pk), float(e)))
    return out


def _pair_lag_win(a, b, span_s, win_s):
    """v1 pair_lag with a narrower search window (the +-1 s default would let a
    1 s frame lock onto a spurious peak); identical arithmetic otherwise."""
    n = int(min(len(a), len(b), SR * span_s))
    a = a[:n] - a[:n].mean(); b = b[:n] - b[:n].mean()
    if not np.any(a) or not np.any(b):
        return 0, 0.0
    A = np.fft.rfft(a, 2 * n); B = np.fft.rfft(b, 2 * n)
    cc = np.fft.irfft(A * np.conj(B))
    win = int(SR * win_s)
    full = np.concatenate([cc[-win:], cc[:win]])
    i = int(np.argmax(np.abs(full)))
    return i - win, float(full[i] / (np.linalg.norm(a) * np.linalg.norm(b)))


# ----------------------------------------------------------------- span logic
def coherent_span(track, min_corr=0.8, gap_s=2.0):
    """[t0, t1] between first and last coherent frame, plus internal incoherent
    runs >= gap_s as exclusions (frame timeline = HOA timeline shifted by -lag,
    which is < 0.3 s here and is absorbed by the +-0.15 s margins)."""
    good = [t for t in track if t[2] >= min_corr]
    if not good:
        return None, []
    t0, t1 = good[0][0], good[-1][0] + 1.0
    excl, run = [], None
    for t in track:
        if t0 <= t[0] < t1:
            if t[2] < min_corr:
                run = t[0] if run is None else run
            else:
                if run is not None and t[0] - run >= gap_s:
                    excl.append((run, t[0]))
                run = None
    return [round(t0, 3), round(t1, 3)], excl


def silence_exclusions(w, dm, lag, min_s=1.0):
    """Digital-silence runs (>= min_s) in W, and in the lag-aligned dry."""
    blk_s = 1024 / SR
    ex = runs_of(block_db(w) < SILENT_DB, blk_s, min_s)
    d_al, _ = align(dm, w, lag)
    # dry timeline -> HOA timeline: aligned dry index n corresponds to w index n - lag... after align() both
    # start at the same content, and w_al = w[-lag:], so HOA time = aligned time + (-lag)/SR
    off = (-lag) / SR if lag < 0 else 0.0
    ex += [(a + off, b + off) for a, b in runs_of(block_db(d_al) < SILENT_DB, blk_s, min_s)]
    return ex


def gate(dm, w, t0, t1, lag_hint):
    """UNCHANGED v1 pair_lag on the first 30 s of [t0, t1] (HOA timeline)."""
    s0, s1 = int(t0 * SR), int(min(t1, t0 + 30.0) * SR)
    # give the dry the same window shifted by the expected lag so the +-1 s search
    # of pair_lag lands inside its window even for the -208860 pair
    d0 = max(0, s0 + lag_hint)
    d = dm[d0:d0 + (s1 - s0)]
    lag, corr = pair_lag(d, w[s0:s1], SR, span_s=30.0)
    return int(lag + (d0 - s0)), float(corr)


def record(group, sid, key, dry, hoa, source, recipe, lag_hint, seam_s=None, lag_post=None,
           gain_lr=(1.0, 1.0), notes="", track_lag=None):
    info = sf.info(hoa)
    w = read_w(hoa)
    dm = read_dry_mean(dry)
    tr = lag_track(dm, w, track_lag if track_lag is not None else lag_hint)
    span, incoh = coherent_span(tr)
    if span is None:
        return None, tr
    ex = list(incoh) + silence_exclusions(w, dm, lag_hint)
    if seam_s is not None:
        ex.append((seam_s - 0.15, seam_s + 1024 / SR + 0.15))
    ex.append((0.0, span[0]))
    ex.append((span[1], info.frames / SR))
    ex = merge(ex)
    # the gate: the first 30 s of the usable span, where "usable" = span_s minus
    # exclude_s, taken as the longest contiguous non-excluded run (48's span is
    # split by its mute; every other scene's longest run starts at span_s[0]).
    # Expedition: restricted to the pre-seam segment. `corr_first30` keeps the
    # naive first-30-s-of-span value for transparency.
    g_end = min(span[1], seam_s) if seam_s is not None else span[1]
    runs, cur = [], span[0]
    for a, b in ex:
        if b <= cur or a >= g_end:
            continue
        if a > cur:
            runs.append((cur, min(a, g_end)))
        cur = max(cur, b)
    if cur < g_end:
        runs.append((cur, g_end))
    g_t0, g_t1 = max(runs, key=lambda r: r[1] - r[0]) if runs else (span[0], g_end)
    lag, corr = gate(dm, w, g_t0, g_t1, lag_hint)
    _, corr_first30 = gate(dm, w, span[0], g_end, lag_hint)
    good = [t for t in tr if t[2] >= 0.8]
    lags = sorted({t[1] for t in good})
    rec = {"group": group, "id": sid, "dry": dry, "hoa": hoa, "sr": info.samplerate,
           "hoa_ch": info.channels, "sec": round(info.frames / info.samplerate, 3),
           "lag": lag, "corr": round(corr, 4),
           "key": key, "source": source, "recipe": recipe,
           "span_s": span, "exclude_s": ex, "gain_lr": list(gain_lr),
           "coherent_frames": f"{len(good)}/{len(tr)}", "track_lags": lags[:8],
           "gate_window_s": [round(g_t0, 3), round(min(g_t1, g_t0 + 30.0), 3)],
           "corr_first30_of_span": round(corr_first30, 4),
           "notes": notes}
    if seam_s is not None:
        rec["seam_s"] = round(seam_s, 4); rec["lag_post"] = lag_post
    return rec, tr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(V2, "data/splits/dml_pairs_recovered.json"))
    args = ap.parse_args()
    dip = {int(k): v for k, v in json.load(open(os.path.join(DIAG, "dip.json"))).items()}
    seam = {int(k): v for k, v in json.load(open(os.path.join(DIAG, "seam.json"))).items()}
    e1 = json.load(open(os.path.join(DIAG, "dia_E_63_80.json")))
    kept, rejected = [], []

    def push(rec, tr, why=""):
        if rec is None:
            rejected.append({"key": why, "reason": "no coherent frames"}); return
        if rec["corr"] < MIN_CORR or not np.isfinite(rec["corr"]):
            rec["reason"] = f"corr {rec['corr']:.3f} < {MIN_CORR}"; rejected.append(rec)
        else:
            kept.append(rec)
        print(f"  {rec['key']:14s} {rec['source']:26s} lag {rec['lag']:+7d} corr {rec['corr']:.4f} "
              f"span {rec['span_s']} coherent {rec['coherent_frames']} excl {len(rec['exclude_s'])} "
              f"{'OK' if 'reason' not in rec else rec['reason']}", flush=True)

    # ---- expedition 1-10: PRE, one-block dropout at S (dip.json), lag -1024 -> -2048
    for sid in range(1, 11):
        S = dip[sid]["dip_start"] if sid != 6 else seam[6]["seam_sample"]   # 6: inside digital silence
        rec, tr = record(
            "expedition", sid, f"expedition{sid}",
            os.path.join(EXP_PRE, "dry", f"{sid}.wav"), os.path.join(EXP_PRE, "hoa", f"{sid}.wav"),
            "PRE", "one 1024-sample renderer dropout at seam_s: lag -1024 before, -2048 after; "
                   "seam block +-0.15 s excluded; loader's +-1.5 s local alignment absorbs the step",
            lag_hint=-1024, seam_s=S / SR, lag_post=-2048, track_lag=-1536,
            notes="dry L==R (mono duplicated); source at elevation 0 -> 15 odd-in-z HOA channels are "
                  "identically zero (calibration g = NaN there, v1 gain_fallback applies)"
                  + ("; seam not locatable (digital silence 5.5-26.5 s), any S inside works" if sid == 6 else ""))
        push(rec, tr, f"expedition{sid}")

    # ---- dialogue 45: ORIGINAL both (PRE is a 279-snippet mosaic)
    rec, tr = record("dialogue", 45, "dialogue45",
                     os.path.join(DIA_ORIG, "dry", "45.wav"), os.path.join(DIA_ORIG, "hoa", "45.wav"),
                     "ORIGINAL", "PRE_PROCESSED 45 was cut into 279 snippets (270 < 0.5 s); ORIGINAL pair is "
                                 "intact (1.000 at -12288), so both files are taken from ORIGINAL",
                     lag_hint=-12288, notes="ORIGINAL is a 314 s container; content only inside span_s")
    push(rec, tr, "dialogue45")

    # ---- dialogue 46/47: PRE hoa + ORIGINAL dry (same cut: whole 314 s session), gain_lr stays [1,1]
    for sid in (46, 47):
        rec, tr = record("dialogue", sid, f"dialogue{sid}",
                         os.path.join(DIA_ORIG, "dry", f"{sid}.wav"), os.path.join(DIA_PRE, "hoa", f"{sid}.wav"),
                         "PRE hoa + ORIGINAL dry",
                         "DML per-channel normalisation of the PRE dry (46: L x2.607 / R x11.51; 47: L x18.52 / "
                         "R x2.308 vs ORIGINAL) broke mean(L,R); PRE hoa == ORIGINAL hoa (corr 1.000 at lag 0) "
                         "and the sync log keeps the whole 314 s, so the ORIGINAL dry is at the same cut. "
                         "Alternative with the PRE dry: gain_lr = [1/2.607, 1/11.51] (46) / [1/18.52, 1/2.308] (47)",
                         lag_hint=-12288, notes="314 s container; content only inside span_s")
        push(rec, tr, f"dialogue{sid}")

    # ---- dialogue 48: PRE, 6.26 s renderer mute (PRE 6.89-13.06 s) excluded
    rec, tr = record("dialogue", 48, "dialogue48",
                     os.path.join(DIA_PRE, "dry", "48.wav"), os.path.join(DIA_PRE, "hoa", "48.wav"),
                     "PRE", "HOA is digital silence for PRE 6.89-13.06 s (ORIGINAL 13.09-19.35 s, a renderer "
                            "mute) while the dry is active; excluded, the rest correlates 0.999-1.000 at -12288",
                     lag_hint=-12288, notes="only ~15 s usable")
    push(rec, tr, "dialogue48")

    # ---- dialogue 65-78: ORIGINAL dry i <-> ORIGINAL hoa ROT[i] (HOA ids rotated by +2 in the block)
    for i, j in ROT.items():
        prior = int(e1[str(i)][str(j)][1])
        prior = -10240 if abs(prior + 10240) < 64 else prior
        rec, tr = record("dialogue", i, f"dialogue{i}",
                         os.path.join(DIA_ORIG, "dry", f"{i}.wav"), os.path.join(DIA_ORIG, "hoa", f"{j}.wav"),
                         "ORIGINAL", f"HOA ids are rotated by +2 inside block 65-78: hoa {j} is the render of "
                                     f"dry {i} (ORIGINAL cross-matrix rho {e1[str(i)][str(j)][0]:+.3f} at "
                                     f"{e1[str(i)][str(j)][1]:+d}); paired from ORIGINAL because each PRE id was "
                                     "cut with its own sync log. Which label (dry or hoa) is wrong is unknown -> "
                                     "the movement CSV assignment is undefined for this record",
                         lag_hint=prior, track_lag=prior,
                         notes=("doubtful pair: lag far outside the family and hoa 78 sits at -102 dBFS"
                                if i == 76 else "id in the record is the DRY id; hoa file name differs"))
        if rec is not None:
            rec["hoa_id"] = j
        push(rec, tr, f"dialogue{i}")

    hrs = sum(r["span_s"][1] - r["span_s"][0] - sum(b - a for a, b in r["exclude_s"]
                                                     if r["span_s"][0] <= a and b <= r["span_s"][1])
              for r in kept) / 3600
    out = {"gate": {"min_corr": MIN_CORR, "pair_lag": "hoa_derender/tools/b3_make_split.py:39 (unchanged), "
                                                       "first 30 s of span_s (expedition: pre-seam)"},
           "lag_family_samples": list(LAG_FAMILY) + [-1024, -2048],
           "note": "keys are f'{group}{id}'; id = DRY id; for the 65-78 block the HOA file is hoa_id. "
                   "exclude_s must be honoured by any window sampler. See docs/F_*.md.",
           "kept": kept, "rejected": rejected}
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"\nkept {len(kept)}  rejected {len(rejected)}  usable {hrs * 60:.1f} min  -> {args.out}")
    for r in rejected:
        print(f"  REJECT {r.get('key')}: {r.get('reason')}")


if __name__ == "__main__":
    sys.exit(main())
