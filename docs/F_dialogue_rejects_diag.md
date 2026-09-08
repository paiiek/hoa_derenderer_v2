# F 실측 확장 — 기각 DIALOGUE 20씬 + 채택 90씬 전수 감사 (2026-09-01, 서브에이전트 보고; 스크립트 `tools/expedition_diag/dia*.py`)

**회수 풀(어떤 학습·판독에도 미사용)**: 45(ORIGINAL), 46·47(채널 gain 되돌리기), 48(15 s 조각), **65–78 블록 = id 2씩 회전 라벨 오류 → ORIGINAL에서 13쌍**(+의심 1). 불가: 6·105(빈 렌더), 85(원본부터 깨짐). v1 영향은 NUMBERS X42(76 거짓 채택·5/14 무음 컨테이너). v2 학습 오염 없음(`LibriStems.crop`이 무음 크롭 거부).

---

# DIALOGUE rejects: dropout / two-lag battery + mis-pairing search (2026-09-01)

Follow-up to `EXPEDITION_DIAG.md`. Corpus `~/amb_dataset/dml_download/01.REFINED DATA/DIALOGUE/{PRE_PROCESSED,ORIGINAL}` (read-only). v1 gate replicated from `hoa_derender/tools/b3_make_split.py:39-54` (30 s, `dry.mean(1)` vs W, ±1 s window, negative lag = HOA lags dry) and `:87-95`.
Scripts / JSON / logs in this directory: `dia.py` (A: lag track + 1024-block dip scan + piecewise recipe; B: any-lag / ±5 s / cross-id search at 16 kHz; C: lag track on all 90 accepted), `dia_d.py` (per-channel lags, two-gain LS fit), `dia_e.py` (ORIGINAL cross-matrix, 8 kHz), `dia_f.py` (per-sync-log-segment alignment), `dia_g.py` (ORIGINAL pairs), `dia_H/I/J/K.log` (PRE-vs-ORIGINAL identity, turn-taking test, lag-vs-distance, talker weights on all accepted). All under `oomguard -m 6G -H 5G -n 15`; nothing in the repo or corpus modified.

## TL;DR

1. **No 1024-block renderer dropout anywhere in DIALOGUE** — not in the 5 moderate-corr rejects, not in the 15 corr≈0 rejects, not in any of the 90 accepted scenes (strict criterion: two lags differing by a 1024-multiple, each held ≥5 coherent 1 s frames → zero hits). The expedition mechanism is expedition-only.
2. **The 5 moderate rejects have four different causes**, three of them recoverable at the unchanged 0.9 gate:
   * **45** — the DML pre-processing chopped it into 279 snippets (270 shorter than 0.5 s); the ORIGINAL pair is perfect (1.000 at −12288). Recover from ORIGINAL.
   * **46, 47** — the DML pre-processing rescaled the two dry channels by *different* gains (46: L ×2.61 / R ×11.5; 47: L ×18.5 / R ×2.31 relative to ORIGINAL), so `dry.mean(1)` is no longer the mix the HOA was rendered from (equal-weight L+R). ORIGINAL dry vs PRE W: 0.9997 / 0.9985; two-gain LS fit on PRE: 0.9998 / 1.000.
   * **48** — one 6.3 s stretch of the HOA is digital silence while the dry is active (present in ORIGINAL too: 13.09–19.35 s); outside it the pair correlates 0.999–1.000. Recover by masking that segment.
   * **85** — broken at the source (ORIGINAL also 0.80): lag wobbles by −13457…−12555 while the source is static, 55 % of W energy is a flat-spectrum residual co-timed with the dry talker. Not Doppler, not a second talker. Leave out.
3. **The 15 corr≈0 rejects are an id-labelling error, not bad audio**: within the id block **65–78 the HOA files are rotated by two** (hoa j = render of dry j−2 for j = 67…78; hoa 65 = dry 77; hoa 66 = dry 78), all at the standard family lag −10240 with ORIGINAL-level corr 0.92–0.99 (0.73 for the two sparse 314 s containers). Boundaries are sharp: 63/64 and 79/80 are correctly paired. Scenes **6** and **105** have blank HOA files (−148 / −240 dBFS) — unrecoverable.
4. **Accepted scene 76 is a false accept in the TRAIN split**: its PRE_PROCESSED dry is 100 % NaN (all 15 072 000 samples; ORIGINAL dry is fine), v1 recorded `corr: nan` and kept it because `abs(nan) < 0.9` is False (`b3_make_split.py:93`). Its HOA is in fact the render of dry 74. Remove it; add an `np.isfinite` check to the gate.
5. Two softer findings on accepted scenes: six 314 s containers are mostly digital silence (16: 4 % of frames active, 5: 18 %, 86: 19 %, 104: 21 %, 107: 23 %, 14: 46 %) — eval windows drawn inside the silence are degenerate; and the per-channel dry normalisation also touches four accepted scenes mildly (24, 36, 59, 108: mean-stem corr 0.90–0.98 → two-gain fit 0.92–1.00).

## (a) Moderate-corr rejects 45 / 46 / 47 / 48 / 85

PRE = PRE_PROCESSED as delivered; ORIG = ORIGINAL (uncut 314 s containers). "coherent frames" = 1 s frames with corr ≥ 0.8 at the scene lag (±0.1 s search) / all frames. Two-gain fit = LS of W on [L(n+lag), R(n+lag)].

| id | sec | v1 lag | v1 corr | coherent frames | 1024-steps | corr30 L / R alone | PRE two-gain corr30 | PRE gains L / R | W blank while dry active | ORIG mean corr60 | ORIG two-gain corr (full) | ORIG gains L / R | ORIG LTI resid | ORIG frame corr p10/p50/p90 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 45 | 61.9 | −12275 | **0.266** | 0/122 | 0 | 0.262 / 0.119 | 0.286 | 0.0174 / 0.0080 | 5 % | **1.0000** | 1.0000 | 0.106 / 0.106 | 0.000 | 1.0 / 1.0 / 1.0 |
| 46 | 314.0 | −12288 | **0.860** | 123/626 | 0 | 0.973 / 0.329 | **0.9998** | 0.0120 / 0.0027 | 1 % | 0.9933 | 0.9997 | 0.111 / 0.110 | 0.000 | 0.999 / 1.0 / 1.0 |
| 47 | 314.0 | −12288 | **0.771** | 94/626 | 0 | 0.183 / 0.992 | **1.0000** | 0.0016 / 0.0130 | 1 % | 1.0000 | 1.0000 | 0.106 / 0.106 | 0.000 | 1.0 / 1.0 / 1.0 |
| 48 | 21.1 | −12288 | **0.749** | 27/40 | 0 | 0.354 / 0.802 | 0.826 | 0.0068 / 0.0252 | **19 %** | 0.762 | 0.826 | 0.026 / 0.090 | 0.391 | 1.0 / 1.0 / 1.0 |
| 85 | 88.6 | −13312 | **0.798** | 91/175 | 0 | 0.805 / 0.785 | 0.807 | 0.033 / −0.006 | **27 %** | 0.803 | 0.557 | 0.062 / −0.016 | 0.547 | 0.50 / 0.91 / 0.98 |

Per-scene evidence:

* **45.** The sync log has 279 kept intervals; 270 are < 0.5 s (typical 0.11–0.44 s). PRE W is a mosaic (421 near-silent 1024-blocks, block-RMS p50 −76 dBFS vs dry −52) and a 30 s xcorr has nothing to lock on to; PRE W vs ORIG W any-lag corr is −0.03 for the same reason. ORIGINAL: mean-channel corr 1.000 over 60 s at −12288, 137/137 active frames at corr 1.0, LTI residual 0.000, equal talker gains. The two-talker dry is intact (L/R ≠, ρ −0.04).
* **46 / 47.** PRE hoa is sample-identical to ORIG hoa (any-lag corr 1.0000 at lag 0). PRE dry channels are each proportional to the ORIG channels (corr 1.0000 at lag 0) but with unequal scale factors (norm ratios PRE/ORIG: 46 L 2.607 / R 11.51; 47 L 18.52 / R 2.308; accepted control 44: L 0.521 / R 0.532). In ORIGINAL the HOA is the equal-weight sum in every 5 s window (46: wL 0.1104–0.1107, wR 0.1066–0.1118; 47: 0.1056–0.1062 / 0.106; mean-channel corr 1.000 in every window). v1 on PRE with the ORIGINAL mean: 46 → 0.9997, 47 → 0.9985 at −12288. So the reject is caused entirely by DML's per-channel normalisation of the delivered dry.
* **48.** Sync-log segments (PRE t0–t1 | best lag, corr): 0–6.79 s | −12288, 0.999; 6.89–13.06 s | W = −240 dBFS (digital zero, dry active); 13.09–21.07 s | −12288, 1.000. The blank stretch is blank in ORIGINAL too (13.09–19.35 s: zero-fraction 1.000, vs −54 dBFS just before) — a renderer mute of 6.26 s, i.e. 30 % of the scene, present in the raw capture. The "coherence 0.4–0.7 / LTI residual 0.39" numbers are entirely this gap (residual energy is +0.98 correlated with dry energy; W energy in dry-silent frames 0.000).
* **85.** ORIGINAL is no better than PRE (0.803 at 60 s; full two-gain fit 0.557). Lag per 1 s frame wanders −13457…−12555 (8 excursions, e.g. −13239 at 4.5 s, −12989 at 15.5 s) while the movement CSV has the source static at 9.7 m for every coherent frame (corr(lag, distance) −0.04); accepted moving scene 50 (0–5.5 m) holds −12288 exactly in 461/461 frames, so the dialogue render has no distance delay. The residual (55 % of W) is flat-spectrum, co-timed with the dry (+0.87 log-energy correlation; 0.1 % of it falls in dry-silent frames) — so it is *the same talker* at a slightly different delay, not an added talker. The dry is near-mono (L/R ρ 0.984, not identical), i.e. two mics on one talker; the HOA was most plausibly rendered from a third recording of that talker (different mic/take), which would give exactly flat partial coherence and lag wobble. Cannot be repaired from the delivered files.

Sync-log cutting also mis-offsets 85's segments (8.89–19.8 s at −13053/−12988 instead of −13312; 47.96–69.54 s corr 0.21), but that is secondary — ORIGINAL is already broken.

### Recovery recipe for (a)

| id | action | v1-style corr after | full corr after | gate 0.9 |
|---|---|---|---|---|
| 45 | use ORIGINAL dry+hoa (or re-cut PRE from ORIGINAL with a sane minimum segment); lag −12288, equal gains | 1.000 | 1.000 | pass |
| 46 | keep PRE hoa; replace PRE dry by ORIGINAL dry[0:314 s] (or undo the per-channel gains: multiply PRE L by 1/2.607, R by 1/11.51) | 0.9997 | 0.9997 | pass |
| 47 | same; PRE L ÷ 18.52, R ÷ 2.308 | 0.9985 | 1.000 | pass |
| 48 | mask PRE 6.89–13.06 s (ORIG 13.09–19.35 s); lag −12288 | 0.999 (seg 1) / 1.000 (seg 3) | ≈1.0 on the 14.9 s that remain | pass |
| 85 | none | — | — | leave out |

Net: +3 clean scenes (45, 46, 47; 45 only via ORIGINAL) and one 15 s fragment (48).

## (b) corr≈0 rejects 6, 65–75, 77, 78, 105

PRE-level: any-lag full-length xcorr against own W (16 kHz), ±5 s search on the first 30 s, log-envelope similarity, and cross-id search of each dry against the W of ids ±3 and all 20 rejected HOAs. ORIGINAL-level: full 18×18 cross-matrix dry 63–80 × hoa 63–80 at 8 kHz (`dia_E_63_80.json`).

| id | dry sec | W RMS (dBFS) | W trailing zeros (s) | own, 30 s ±5 s | own, full any-lag | envelope corr | best cross match (PRE) | best cross match (ORIGINAL) |
|---|---|---|---|---|---|---|---|---|
| 6 | 11.8 | **−147.6** | 3.86 | −0.062 | −0.062 | +0.07 | none (0.008) | no ORIGINAL hoa |
| 65 | 132.5 | −63.6 | 0 | +0.008 | +0.006 | −0.15 | hoa 67: 0.251 @ −11.4 s | **hoa 67: 0.967 @ −10242** |
| 66 | 129.0 | −65.5 | 0 | +0.005 | +0.005 | +0.13 | hoa 68: 0.189 | **hoa 68: 0.924 @ −10242** |
| 67 | 136.4 | −54.5 | 0 | +0.018 | −0.007 | +0.26 | hoa 69: 0.982 @ −10239 | **hoa 69: 0.937 @ −10242** |
| 68 | 66.8 | −49.0 | 0 | −0.029 | +0.025 | +0.21 | hoa 70: 0.404 | **hoa 70: 0.959 @ −10248** |
| 69 | 314.0 | −56.5 | 177.2 | +0.005 | +0.028 | +0.44 | hoa 71: 0.497 @ −10239 | **hoa 71: 0.727 @ −10242** |
| 70 | 191.6 | −83.1 | 124.7 | +0.022 | +0.011 | +0.07 | hoa 72: 0.294 | **hoa 72: 0.737 @ −10242** |
| 71 | 53.9 | −79.1 | 0 | −0.004 | −0.023 | −0.37 | hoa 73: 0.709 | **hoa 73: 0.980 @ −10242** |
| 72 | 52.7 | −63.2 | 0 | −0.015 | −0.011 | +0.21 | hoa 74: 0.898 | **hoa 74: 0.991 @ −10242** |
| 73 | 36.2 | −51.5 | 0 | −0.037 | +0.038 | +0.44 | hoa 75: 0.9998 @ −46080 | **hoa 75: 0.981 @ −10242** |
| 74 | 35.2 | −50.9 | 0 | +0.024 | +0.025 | +0.39 | hoa 76: 0.992 | **hoa 76: 0.976 @ −10242** |
| 75 | 99.4 | −55.3 | 61.8 | −0.013 | +0.008 | +0.01 | hoa 77: 0.996 @ −10239 | **hoa 77: 0.989 @ −10242** |
| 77 | 314.0 | −75.1 | 214.4 | +0.057 | +0.049 | +0.82† | hoa 65: 0.218 | **hoa 65: 0.994 @ −10242** |
| 78 | 314.0 | −101.6 | 166.9 | +0.045 | +0.047 | +0.79† | hoa 66: 0.152 | **hoa 66: 0.945 @ −10242** |
| 105 | 4.0 | **−240.0** | 0 | +0.090 | +0.093 | −0.03 | none | no ORIGINAL hoa |

† envelope similarity without waveform correlation = same script read in another scene; not a pairing.

ORIGINAL cross-matrix, best HOA per dry (own-pair value in the last column; off-diagonal noise floor |ρ| ≤ 0.06):

| dry | best hoa | ρ | lag (samples @48k) | own pair ρ |
|---|---|---|---|---|
| 63 | 63 | +0.987 | −10242 | +0.987 |
| 64 | 64 | +0.971 | −10242 | +0.971 |
| 65 | **67** | +0.967 | −10242 | −0.005 |
| 66 | **68** | +0.924 | −10242 | −0.005 |
| 67 | **69** | +0.937 | −10242 | +0.011 |
| 68 | **70** | +0.959 | −10248 | −0.020 |
| 69 | **71** | +0.727 | −10242 | +0.028 |
| 70 | **72** | +0.737 | −10242 | +0.011 |
| 71 | **73** | +0.980 | −10242 | −0.016 |
| 72 | **74** | +0.991 | −10242 | +0.008 |
| 73 | **75** | +0.981 | −10242 | −0.031 |
| 74 | **76** | +0.976 | −10242 | +0.024 |
| 75 | **77** | +0.989 | −10242 | +0.007 |
| 76 | **78** | +0.964 | −208860 | +0.015 |
| 77 | **65** | +0.994 | −10242 | +0.049 |
| 78 | **66** | +0.945 | −10242 | +0.062 |
| 79 | 79 | +0.704 | −10242 | +0.704 |
| 80 | 80 | +0.767 | −10242 | +0.767 |

Verdict: **mis-pairing by a cyclic shift of 2 inside the 14-id block 65–78** (`hoa[j] = render(dry[65 + (j − 65 + 12) mod 14])`, equivalently dry i → hoa 65 + (i − 65 + 2) mod 14). Every recovered pair sits at the family lag −10240 (−10242 at 8 kHz resolution; the accepted neighbours 63/64/79/80 read the same −10242). The 0.73/0.74 values for dry 69/70 are the two sparse 314 s containers (77 % / 65 % trailing zeros), still 25× the noise floor. It is not a different lag family (±5 s and full any-lag searches on the own pair are ≤ 0.09), not unrelated content, and not a partial overlap. What the audio cannot decide is *which side* carries the wrong label (dry or hoa) — so the movement CSV / sync-log assignment for these 14 ids is unknown, which only matters for angle claims (already not made, per B2). The pair (dry 76, hoa 78) is the one doubtful member: ρ 0.964 but at −208860 (−4.35 s) and hoa 78 sits at −102 dBFS.

Unrecoverable: **6** (hoa −148 dBFS, 2/3 digital zeros — an empty render) and **105** (hoa all zeros; 4 s scene; no ORIGINAL hoa exists).

### Recovery recipe for (b)

Pair ORIGINAL dry i with ORIGINAL hoa rot(i) at lag −10240 for the 14 ids 65–78 (13 confident + the doubtful 76→78), then trim each pair to its coherent span (the ORIGINAL containers are 314 s with the content in the first 35–150 s). Upper bound on recovered speech ≈ 23 min (sum of PRE content spans of hoa 65–78 after trailing-zero removal); realistically 15–20 min. Do not use the PRE files for these ids — each id was cut with its *own* sync log, so PRE dry i and PRE hoa rot(i) are cut differently (that is why the PRE-level cross values are 0.15–0.5 for 65/66/68/69/70/77/78 but 0.90–1.00 for the ids whose cut patterns happen to agree).

## (c) Accepted scenes: dropout scan on all 90

Lag track (1 s frames, 0.5 s hop, ±0.1 s around the recorded lag) + 1024-block dip scan on W for every accepted dialogue id (`dia_C.json`, full per-scene table in `tables_dialogue.md` section TABLE_C).

* **1024-multiple lag step held for ≥5 frames: none of 90.** Every scene's coherent-frame lag histogram is single-valued (±3 samples).
* "Dip" blocks (1024-aligned blocks < −100 dBFS with live neighbours) exist in 27 scenes (e.g. 4: 135, 63: 143, 111: 180 blocks) but never coincide with a lag change: they are gated pauses of the dry (the delivered dry stems are noise-gated to digital zero; W p10 = −240 dBFS in most scenes). Expedition's dropouts were single blocks *inside* continuous speech with a lag step — a different signature.
* Single-frame lag excursions (one 1 s frame, non-block value, immediately reverting) in 35 (15.5 s, −11227), 62 (82–84 s, −10144), 79 (43.5 s, −10160), 81 (61 s, −12826), 82 (60 s, −10117), 83 (56 s, −8753): spurious peaks on low-SNR / tonal frames, not dropouts.
* **76**: 0/625 coherent frames, `corr: nan` in `dml_pairs.json`, PRE dry entirely NaN, hoa 76 = dry 74. False accept, in TRAIN. (Gate fix: `if not np.isfinite(peak) or abs(peak) < min_corr: reject`.)
* Mostly-silent containers (fraction of 1 s frames coherent *and* active): **16: 4 %** (train), **5: 18 %** (test), **86: 19 %** (train), **104: 21 %** (val), **107: 23 %** (val), **14: 46 %** (test); their v1 corr is 0.99+ because the first 30 s carry content. For the v1 paper, any eval window that lands in the silent part of 5 or 14 is degenerate (0/0-type SI-SDR) — worth checking how windows were drawn.
* Talker-weight mismatch from DML's per-channel dry normalisation (60 s two-gain fit vs mean-stem, `dia_K.json`): p50 of |wL/wR| over the 89 finite scenes is 0.3 dB, p90 3.2 dB; scenes where the two-gain fit beats the mean stem by > 0.01: 24 (0.949 → 0.992), 36 (0.976 → 1.000), 59 (0.904 → 0.916), 108 (0.984 → 0.999). Large ratios in 63/64/82/92–94 are ill-conditioned (L≈R there) and harmless. For the mean-stem SI-SDR/SA-SDR numbers this is a sub-0.1 dB effect except on 59.

Requested spot-check ids: 5, 8, 12 (test) and 1, 2, 3 (train) — all clean (single lag, no step; 5 is the mostly-silent container above).

## What remains unknown (blunt)

* 85's root cause is inferred, not proven (a third recording of the same talker in the render). It does not change the verdict: unusable from the delivered files.
* Which label is wrong in the 65–78 rotation (dry names vs hoa names) — undecidable from audio; ask the DML authors, who should also be told about the NaN dry (76), the blank renders (6, 105), the 6.3 s mute (48), the 279-snippet cut (45), and the per-channel dry normalisation (all of PRE_PROCESSED).
* The 8 kHz cross-matrix gives lags at ±3-sample precision; the exact per-pair lag should be re-read at 48 kHz with `pair_lag` when the pairs are built (expected −10240, cf. the expedition/dialogue families).
