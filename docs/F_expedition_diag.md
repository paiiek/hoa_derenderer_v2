# F 실측 확장 — EXPEDITION 저상관 원인 규명 (2026-08-31, 서브에이전트 보고; 스크립트 `tools/expedition_diag/`, 코퍼스·v1 저장소 무수정)

**판정: 회수 가능.** 원인 = HOA 파일마다 1024샘플 렌더러 버퍼 드롭아웃 1블록(전 −1024 / 후 −2048 lag). 두 구간 정렬 + 21 ms 블록 마스크 후 **변경 없는 v1 게이트(30 s corr ≥ 0.9)를 10/10 통과**(최소 0.939; dialogue 채택 최소 0.943). v1 B3_SPLIT의 "원인 미규명" 항목 해소. 주의: 10씬 중 9씬 정적·전부 고도 0·단일 소스·무잔향 인코드; 씬 1만 이동. 기각 dialogue 20씬에도 같은 배터리 진행 중(`F_expedition_diag_dialogue.md`).

---

# EXPEDITION dry↔HOA low-correlation diagnosis (2026-08-31)

Corpus: `~/amb_dataset/dml_download/01.REFINED DATA/EXPEDITION/PRE-PROCESSED/{dry,hoa,movements,sync logs}` (read-only).
v1 gate reproduced verbatim from `hoa_derender/tools/b3_make_split.py:39-54` (`pair_lag`: first 30 s, `dry.mean(1)` vs HOA ch 0, FFT xcorr, ±1 s window, sign: **negative lag = HOA lags dry**) and `:87-95` (gate `|peak| ≥ 0.9`).
Scripts / raw JSON in this directory: `diag.py` (h1–h5 battery), `finetrack.py` (1 s / 0.5 s-hop lag track, sync-log boundaries, ORIGINAL check), `seam.py`, `seam2.py`, `dip.py` (dropout block), `final.py` (recipe re-gate). Everything ran under `oomguard -m 6G -H 5G -n 15`, peak RSS 0.41 GB.

## TL;DR

**Cause found, and it is none of h1–h5 as posed: every expedition HOA file contains exactly one 1024-sample block of digital silence (a buffer-underrun / xrun dropout in a 1024-block renderer), after which the HOA is delayed by one extra block.** The dry↔HOA lag is −1024 samples before the dropout and −2048 after it, in every one of the 10 scenes, in both PRE-PROCESSED and ORIGINAL. The v1 gate assumes one lag per scene, so its 30 s correlation is simply the energy fraction of the window that happens to sit on the chosen lag — which predicts the observed 0.57–0.87 exactly (scene 5 "passed" only because its dropout is at 3.2 s, so 27/30 s of the gate window share one lag).

With a two-segment alignment (lag −1024 for n < S, −2048 for n ≥ S+1024, S = dropout block start; drop the 21 ms block) **all 10 scenes pass the unchanged 0.9 gate: v1-style 30 s corr 0.939–1.000, full-scene corr 0.953–1.000, band coherence 0.99–1.00 below 8 kHz, LTI residual ≤0.6 % for the 9 static scenes.** The expedition pairs are valid, clean, anechoic-encoded dry↔HOA pairs (+17.6 min of held-out audio, ≈ +9 % on the 3.33 h split).

## Per-scene table (PRE-PROCESSED)

"before" = single lag as v1 computes; "after" = two-segment alignment (recipe below). coh = W-energy-weighted magnitude-squared coherence (Welch 4096) after alignment. resid = fraction of W energy unexplained: scalar = 1−ρ², LTI = coherence-weighted (long linear filter allowed). H = W/dry level.

| id | dry ch | sec | dry−hoa len (s) | v1 lag | v1 corr (30 s) | per-chunk lag (1 s frames) | full corr @v1 lag | coh lo(<4k)/hi(8–24k) before | resid scalar/LTI before | **corr after 30 s / full** | resid scalar/LTI after | coh after <4k / 8–16k / 16–24k | src dist (m) | H (dB) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 2 (L==R, ρ=1.00) | 87.8 | +0.000 | −1024 | **0.803** | −1024 → −2048 @ 24.427 s | 0.273 | 0.28 / 0.27 | 0.926 / 0.721 | **0.939 / 0.953** | 0.0911 / 0.0858 | 0.924 / 0.92 / 0.91 | 0.52–37.49 (moving) | −31.4 |
| 2 | 2 (L==R, ρ=1.00) | 174.9 | +0.995 | −1024 | **0.862** | −1024 → −2048 @ 26.667 s | 0.245 | 0.50 / 0.30 | 0.940 / 0.548 | **0.996 / 0.997** | 0.0066 / 0.0005 | 0.999 / 1.00 / 0.94 | 18.67 | −30.2 |
| 3 | 2 (L==R, ρ=1.00) | 174.9 | +0.995 | −1024 | **0.874** | −1024 → −2048 @ 26.667 s | 0.243 | 0.49 / 0.30 | 0.941 / 0.549 | **0.996 / 0.997** | 0.0063 / 0.0004 | 1.000 / 1.00 / 0.94 | 18.29 | −30.0 |
| 4 | 2 (L==R, ρ=1.00) | 93.9 | +0.000 | −2048 | **0.720** | −1024 → −2048 @ 12.736 s | 0.933 | 0.81 / 0.87 | 0.130 / 0.117 | **1.000 / 1.000** | 0.0003 / 0.0001 | 1.000 / 1.00 / 0.97 | 12.0 | −32.1 |
| 5 (v1 pass) | 2 (L==R, ρ=1.00) | 43.3 | +0.000 | −2048 | 0.928 | −1024 → −2048 @ 3.157 s | 0.960 | 0.93 / 0.82 | 0.078 / 0.071 | **1.000 / 1.000** | 0.0000 / 0.0000 | 1.000 / 1.00 / 0.81 | 12.99 | −15.2 |
| 6 | 2 (L==R, ρ=1.00) | 174.9 | +0.995 | −1024 | **0.593** | −1024 → −2048 somewhere in 5.5–26.5 s (region is digital silence in both files; seam unresolvable, irrelevant) | 0.154 | 0.45 / 0.31 | 0.976 / 0.573 | **0.978 / 0.978** | 0.0445 / 0.0000 | 1.000 / 1.00 / 0.86 | 26.2 | −49.5 |
| 7 | 2 (L==R, ρ=1.00) | 108.1 | +0.000 | −2048 | **0.702** | −1024 → −2048 @ 8.832 s | 0.914 | 0.85 / 0.43 | 0.165 / 0.157 | **0.997 / 0.997** | 0.0055 / 0.0003 | 1.000 / 0.89 / 0.00 | 29.95 | −40.8 |
| 8 | 2 (L==R, ρ=1.00) | 108.1 | +0.000 | −2048 | **0.705** | −1024 → −2048 @ 8.832 s | 0.914 | 0.85 / 0.44 | 0.164 / 0.155 | **0.997 / 0.997** | 0.0055 / 0.0002 | 1.000 / 0.90 / 0.00 | 29.95 | −39.6 |
| 9 | 2 (L==R, ρ=1.00) | 46.1 | +0.000 | −2049 | **0.576** | −1024 → −2048 @ 8.832 s | 0.719 | 0.62 / 0.19 | 0.483 / 0.406 | **1.000 / 1.000** | 0.0000 / 0.0046 | 0.987 / 0.78 / 0.09 | 8.67 | −35.4 |
| 10 | 2 (L==R, ρ=1.00) | 46.2 | +0.000 | −2049 | **0.567** | −1024 → −2048 @ 8.832 s | 0.710 | 0.61 / 0.19 | 0.495 / 0.423 | **1.000 / 1.000** | 0.0000 / 0.0036 | 0.988 / 0.77 / 0.07 | 8.67 | −35.0 |

Control (accepted DIALOGUE scenes, same code path):

| id | dry ch | sec | len diff | v1 lag | v1 corr | per-chunk lag | full corr | coh lo/hi | resid scalar/LTI | src dist (m) | H (dB) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dialogue 1 | 2 (L≠R, ρ=0.57) | 125.8 | 0 | −10240 | 1.000 | constant −10240 (all 12 chunks) | 1.000 | 1.00 / 0.00† | 0.000 / 0.000 | 6.93 | −11.1 |
| dialogue 2 | 2 (L≠R, ρ=0.18) | 63.0 | 0 | −10240 | 0.985 | constant −10240 | 0.996 | 1.00 / 1.00 | 0.008 / 0.002 | 4.94 | −23.6 |
| dialogue 3 | 2 (L≠R, ρ=−0.42) | 19.5 | 0 | −10240 | 0.998 | constant −10240 | 0.998 | 1.00 / 1.00 | 0.004 / 0.003 | 6.47 | −12.8 |
| dialogue 50 | 2 (L≠R, ρ=0.96) | 244.4 | 0 | −12288 | 0.998 | (my ±0.25 s chunk window was narrower than 12288 — chunk row invalid, not re-run) | 0.970 | 0.94 / 0.94 | 0.059 / 0.057 | 0.0–5.51 (moving) | −8.8 |

† dialogue 1 has no W energy above 8 kHz worth speaking of (H −2 dB at 16–24 k is noise on noise); its 0–8 k coherence is 1.00 and full corr 1.000.

## The dropout block (exact, sample-level)

Block-RMS scan of W in 1024-aligned blocks around the lag switch (`dip.py`). Every scene has one block at a multiple of 1024 that is 29–145 dB below its neighbours (scene 6 sits in a digitally silent stretch, so the block is undetectable there and unneeded).

| id | block start (sample) | block index (÷1024) | t (s) | block RMS (dBFS) | neighbour median (dBFS) | depth (dB) | offset mod 1024 |
|---|---|---|---|---|---|---|---|
| 1 | 1172480 | 1145 | 24.4267 | −129.1 | −87.6 | −41.5 | 0 |
| 2 | 1280000 | 1250 | 26.6667 | −121.2 | −63.3 | −57.8 | 0 |
| 3 | 1280000 | 1250 | 26.6667 | −111.9 | −63.7 | −48.2 | 0 |
| 4 | 611328 | 597 | 12.7360 | −160.1 | −103.8 | −56.4 | 0 |
| 5 | 151552 | 148 | 3.1573 | −240.0 (exact zeros) | −94.9 | −145.1 | 0 |
| 6 | (silent region) | — | 5.5–26.5 | −240 | −240 | — | — |
| 7 | 423936 | 414 | 8.8320 | −117.9 | −76.8 | −41.1 | 0 |
| 8 | 423936 | 414 | 8.8320 | −132.4 | −76.1 | −56.3 | 0 |
| 9 | 423936 | 414 | 8.8320 | −115.0 | −85.9 | −29.1 | 0 |
| 10 | 423936 | 414 | 8.8320 | −115.4 | −78.9 | −36.5 | 0 |

Sample-level fit (`seam2.py`, 64-sample blocks, W vs g·dry[n−1024] and g·dry[n−2048]): the −1024 fit holds up to the block start, the −2048 fit holds from block end onward, the 1024 samples in between fit neither lag (best xcorr against any dry shift ≤ 0.34) and are at −115…−160 dB — i.e. a muted output buffer, not a repeated or cross-faded block. Consistent extra evidence: the HOA starts with exactly 1024 more leading zero samples than the dry in every scene (W lead-zero 1025/1168 vs dry 1/144) — the renderer's base latency is one block, and the dropout adds a second.

Takes of the same scenario share the dropout position (7/8/9/10 all at block 414; 2/3 at block 1250), so it is deterministic per session (likely a load spike at a fixed point in the render, e.g. plugin/OSC startup), not random.

ORIGINAL check (`finetrack.py orig`): scene 9 ORIGINAL switches −1024→−2048 at 8–9 s (same as PRE-PROCESSED, whose sync log keeps 0–43.7 s untouched); scene 1 ORIGINAL switches at 25.5–26.5 s, which maps through its sync-log cut (0–15.797 kept, 15.797–18.037 removed) to 24.43 s in the PRE-PROCESSED file — exactly where it is found. So the dropout is in the raw capture; the DML post-processing neither caused nor fixed it.

## Hypotheses, one by one

| | verdict | numbers |
|---|---|---|
| h1 extra processing (EQ/compression/reverb) | **No** for the lag problem. Coherence *before* alignment is flat across bands (e.g. scene 1: 0.27–0.29 in every band from 0 to 24 kHz) — that is the signature of a misalignment, not of filtering. After the recipe, coherence is 0.99–1.00 up to 8 kHz. There *is* a gentle HF roll-off in W (H drops 1–13 dB at 16–24 kHz; coherence 0.0–0.94 in the top band), strongest for the far sources (7/8 at 30 m, 9/10 at 8.7 m: 16–24 k coherence ≈ 0) — consistent with a distance/air-absorption low-pass in the renderer. It costs <1 % of W energy and does not touch the gate. | resid LTI after: ≤0.006 static scenes |
| h2 multi-source / 2-ch mixture | **No.** dry is 2-ch but L==R bit-identical in all 10 expedition scenes (ρ=1.00; v1 corr identical for L, R, mean). Movement logs: exactly one `/source/<id>/xyz` address per scene, nothing else. (Dialogue dry is genuinely 2-ch with two different signals, ρ −0.42…0.96, and its W correlates 1.00 with the mean — the HOA there is an encode of L+R.) | — |
| h3 lower DRR / diffuse energy | **No.** After alignment the W energy not linearly predictable from dry is 0.00–0.06 % (LTI resid 0.0000–0.0006) for the 9 static scenes → the HOA is an anechoic encode with no reverb tail. The low W level (H −15…−50 dB vs dialogue −9…−24 dB) is a per-scene mix gain, not a physical 1/r law (12.0 m → −32 dB but 13.0 m → −15 dB; 8.7 m → −35 dB). | — |
| h4 clock drift / time-varying lag | **Not drift** — the lag is piecewise constant with one step of exactly 1024 samples; integer lags are exactly −1024 and −2048 (±0–3 samples in frames with low SNR), never anything in between, with no trend before or after the step. But "time-varying lag" is the right family: a **single block-quantised step**. | lag hist per scene: only {−1024, −2048} in good frames |
| h5 0.99 s length mismatch (ids 2/3/6) | **Harmless.** The extra 47 749 dry samples are trailing digital silence: dry trailing zeros 4.09 s vs W 3.01 s (ids 2/3), 46.3 s vs 45.2 s (id 6); both files' last non-zero samples agree within the −2048 lag. Nothing is offset at the head (lag −1024 from sample 0, W lead-zeros 1025 vs dry 1). | W last non-zero 8250429, dry 8246423 (id 2) |

Scene 1 residual (the only non-trivial one): the 9 % scalar residual after alignment is a slow **time-varying gain** (50 ms-frame gain fit brings the residual to 0.6 %; local ρ p10 = 0.995). It is *not* distance attenuation — local gain vs source distance from the movement CSV gives slope r^−0.07 (log–log ρ = −0.17; gain at r≈1 m 0.027 vs r>30 m 0.034). Scene 1 is the only moving source (0.5–37 m), so this looks like the renderer's per-source level automation, not physics. It passes the gate as-is (0.939 / 0.953); if a tighter pairing is wanted for it, a 50 ms gain track recovers 99.4 %.

## Recipe to recover the pairs (justified gate)

For each expedition scene with dropout block start S (table above; for id 6 any S in the silent stretch, e.g. 1 299 456):

```
w[n] ≈ g · dry[n − 1024]      for n <  S
w[n] ≈ 0 (muted block)        for S ≤ n < S + 1024   → mask / discard these 21 ms
w[n] ≈ g · dry[n − 2048]      for n ≥  S + 1024
```

i.e. build `dry_aligned[n] = dry[n − 1024]` (n < S) and `dry[n − 2048]` (n ≥ S), zero/mask the block, and then run the **unchanged** v1 gate (`pair_lag` on the first 30 s, `min_corr 0.9`). Results (`final.py`; lag found = 0, single chunk lag over the whole scene):

| id | v1-style corr after | full corr | verdict at 0.9 |
|---|---|---|---|
| 1 | 0.939 | 0.953 | pass (moving source; gain automation, see above) |
| 2 | 0.996 | 0.997 | pass |
| 3 | 0.996 | 0.997 | pass |
| 4 | 1.000 | 1.000 | pass |
| 5 | 1.000 | 1.000 | pass (was 0.928 with one lag) |
| 6 | 0.978 | 0.978 | pass (residual 4 % is the near-silent floor; LTI resid 0.000) |
| 7 | 0.997 | 0.997 | pass |
| 8 | 0.997 | 0.997 | pass |
| 9 | 1.000 | 1.000 | pass |
| 10 | 1.000 | 1.000 | pass |

Minimum 0.939 vs the dialogue accepted minimum 0.943 — same regime. No band-limiting, no gain law, no threshold change is needed; the only change is "two lags per scene with a masked 1024-sample seam". How the split tool should express it: record `lag_pre`, `lag_post`, `seam_sample` per scene (or, generically, run `pair_lag` on 5 s chunks, accept a scene when the lag set is ⊆ {−1024, −2048} with one monotone step and every chunk ≥ 0.9). Scene 5's current single-lag entry (−2048) should also be replaced — its first 3.16 s are at −1024, so the current pairing is 21 ms off for that stretch.

Two consumer-side caveats worth recording with the recipe: (i) the HOA rolls off above 16 kHz for far sources (air absorption in the renderer), so any full-band SI-SDR-type metric will see ≤1 % unexplained energy there — negligible but not zero; (ii) the expedition W level is 15–50 dB below the dry (per-scene mix gain), so metrics that are not scale-invariant need the fitted g.

## What remains unknown (blunt)

- *Why* the renderer dropped a buffer at that point in each session is not recoverable from the delivered files; the timing is deterministic per scenario (7–10 all at 8.832 s; 2/3 at 26.667 s) and is not a sync-log boundary, movement-CSV gap (median 20 ms, max 40 ms everywhere) or the first movement event. It is an upstream capture artefact and the DML authors should be told (their sync logs did not catch it because they align by CSV/audio intervals, not by content).
- Scene 6's exact seam cannot be located (both signals digitally silent from 5.5 s to 26.5 s); any S in that window gives the same alignment.
- (Closed) The other HOA channels carry the same dropout: `chk_xyz.py` read 17 blocks × 36 ch around S for scenes 1/2/4/7/9 — the dropout block is 26–60 dB below its neighbours in all 21 non-zero channels (W/X/Z: −36/−36/−26 dB scene 9, −58/−58/−59 scene 2, …); the remaining 15 channels are identically zero throughout, which is exactly the set of (n,m) with n−|m| odd for order 5 — the source sits at elevation 0 in every expedition scene, so those channels are empty by construction, not by dropout. One output callback was muted for all channels; the recipe applies to the whole 36-ch file.
