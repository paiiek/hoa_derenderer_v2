# F — 회수 dry↔HOA 쌍 산출물 (2026-09-01, 서브에이전트 보고; `tools/f_recovered_pairs.py`·`f_calibrate_recovered.py`·`f_window_check.py`)

**요약**: 28 레코드(expedition 10 + dialogue 18), 40.7분, 변경 없는 v1 게이트 28/28·보정 R² 28/28 통과, v1 `load_scene` 무수정으로 창 1116/1129 반환. 소비자 규칙 = `key`로 식별, `span_s`/`exclude_s` 준수(seam ±0.15 s), 보정은 `runs/f_calibration_recovered.json`, 65–78은 스템 감독만(각도 미정의). **누수 없음**: 어떤 레코드도 v1 학습·판독 또는 v2 학습에 쓰인 적 없음(v1 train 76의 HOA는 NaN dry 탓에 창이 한 번도 로드되지 않았고, v2는 dry만 학습).

---

# F — recovered dry↔HOA pairs as a reproducible artefact (2026-09-01)

Repo: `/home/seung/mmhoa-hoa-derender-v2/mmhoa/hoa_derender_v2` (new files only; nothing existing modified; no commits). Corpus read-only. Everything ran under `oomguard -m 6G -H 5G -n 15`, GPU untouched (`CUDA_VISIBLE_DEVICES=` for the torch-importing step); peak RSS 0.54 / 0.33 / 0.75 GB for steps 1 / 2 / 3.

| step | tool (new) | output (new) | runtime |
|---|---|---|---|
| 1 recovered split | `tools/f_recovered_pairs.py` | `data/splits/dml_pairs_recovered.json` (+ `runs/f_recovered_pairs.log`) | 106 s |
| 2 calibration | `tools/f_calibrate_recovered.py` | `runs/f_calibration_recovered.json` (+ `.log`) | 9 s |
| 3 window check | `tools/f_window_check.py` | `runs/f_window_check.json` (+ `.log`) | 211 s |

v1 code imported **unchanged**: `b3_make_split.pair_lag` (gate), `b4_calibrate_hoa.frame_directions` + `spatial.conventions.sh_matrix` (calibration), `b4_real_eval.load_scene` (window check, run with cwd = v1 repo so its relative `CALIB` resolves). Side effect: importing them refreshed v1 `__pycache__/*.pyc` (tracked in git) — no source changed.

## TL;DR

* **28 records, 28 pass the unchanged 0.9 gate** (min 0.940 = expedition 1; 24 of 28 ≥ 0.995); **40.7 min usable audio** (expedition 15.0 min, dialogue 25.6 min) after exclusions. Left out by design: dialogue 6, 105 (blank HOA), 85 (broken at source). The doubtful 76→78 pair passed (0.9968 at −208861, 143 coherent frames) and is kept with its note.
* **Calibration: 28/28 pass nanmedian(R²) ≥ 0.95** (25 of 28 at ≥ 0.998; expedition 1/2/3 at 0.958/0.981/0.965 — the moving/far sources). Expected NaN gains on the 15 odd-in-z channels appear in the 10 expedition scenes and in 7 dialogue scenes that also sit at elevation 0 (45, 47, 67, 71, 73, 75, 76) → v1 `gain_fallback` handles them.
* **Window-level, v1 loader unchanged: 1116/1129 windows returned (98.8 %) vs 99/99 for the three accepted controls**, with the same align-peak distribution (recovered p10/median/p90 0.623/0.757/0.863; controls 0.681/0.755/0.823). The 13 non-returned windows are one isolated interior window each in 13 scenes (the loader's own quiet-window / peak < 0.3 rejection), nothing structural.
* **Seam confirmation (expedition):** windows entirely on either side of the dropout are all returned at control-grade align (post-seam windows are the majority of every expedition scene; e.g. scene 4: 40/41 returned although `lag` = −1024 is the *pre*-seam value — the ±1.5 s guard absorbs the 1024-sample step). Windows that *straddle* the seam are also returned (68/69 across the 10 scenes) but with the peak sinking to 0.36–0.47 at the mid-seam position, and the loader locks onto whichever side holds more energy (pre-seam fraction ≥ 0.625 → −1024 in 27/28 cases; ≤ 0.375 → −2048 in 25/27): i.e. half of such a window is silently misaligned by 21 ms while still passing the 0.3 gate. That is why `exclude_s` carries the seam ±0.15 s; with it honoured the seam is invisible to the loader.
* **One thing the calibration exposes that a consumer must know:** ORIGINAL-sourced HOA (45, 65–78) is plain **N3D** (g by degree 1 / 1.73 / 2.24 / 2.65 / 3.00 / 3.32 = √(2n+1)), whereas every PRE_PROCESSED HOA — v1's 90 scenes, expedition, 46/47/48 — carries DML's (2n+1)·√2 weighting (1 / 4.24 / 7.07 / 9.9 / 12.7 / 15.5; v1's cross-scene fallback is 1 / 4.08 / 6.55 / 9.9 / 12.4 / 15.5). Per-scene `restore_gain` divides each record by its own fit, so both end up SN3D; the only place the two conventions meet is `gain_fallback` on NaN channels of ORIGINAL scenes, where the channel is identically zero anyway. Absolute W level also differs (PRE files are per-file normalised: PRE W is 0–11 dB below ORIGINAL for the same content), so nothing downstream may assume PRE level statistics for the ORIGINAL records.

## Record schema (`data/splits/dml_pairs_recovered.json`)

v1 keys unchanged — `group, id, dry, hoa, sr, hoa_ch, sec, lag, corr` — plus `key` (= f"{group}{id}", unique across groups), `source` (PRE / ORIGINAL / "PRE hoa + ORIGINAL dry"), `recipe`, `span_s` [t0, t1] (HOA timeline), `exclude_s` [[t0,t1],…] (seam ±0.15 s; digital silence ≥ 1 s in W or in the lag-aligned dry; runs ≥ 2 s where the 1 s lag track is incoherent; and everything outside `span_s` — a sampler must skip any window overlapping these), `gain_lr` ([1,1] for every record: 46/47 are served with the ORIGINAL dry instead of a gain vector, see below), `coherent_frames`, `track_lags`, `gate_window_s`, `corr_first30_of_span`, `notes`; expedition adds `seam_s`, `lag_post` (−2048); the 65–78 block adds `hoa_id` (the HOA file's id; `id` is the DRY id).

Gate: unchanged `pair_lag` (b3_make_split.py:39) at 48 kHz on the first 30 s of the record's usable span, where "usable" = the longest contiguous run of `span_s` minus `exclude_s` (expedition: restricted to the pre-seam segment). One deviation from the literal "first 30 s of the span": dialogue 48's span is split by its 6.3 s mute, so the naive first-30 s value is 0.749 (stored as `corr_first30_of_span`) while the gate on its 7 s usable run is 0.9995. For every other record the two agree to ±0.001.

Choices made:
* **46/47**: `dry` = ORIGINAL dry, `hoa` = PRE hoa. PRE hoa is sample-identical to ORIGINAL hoa (corr 1.000 at lag 0) and the PRE sync log keeps the whole 314 s session, so the two files are at the same cut and `load_scene`'s `mean(axis=1)` needs no change; `gain_lr` stays [1,1]. The alternative (PRE dry with `gain_lr` = [1/2.607, 1/11.51] for 46, [1/18.52, 1/2.308] for 47) is recorded in `recipe`. Keeping the PRE hoa also keeps these two at the same HOA convention/level as the rest of the PRE split.
* **45**: ORIGINAL both (PRE is a 279-snippet mosaic).
* **65–78**: ORIGINAL dry i + ORIGINAL hoa rot(i). Lag prior from the 8 kHz cross-matrix, refined at 48 kHz: −10240 for 12 pairs, −10245 for 68, −208861 for 76→78. `notes` states that which label (dry or hoa) is wrong is unknown, so the movement CSV assignment is undefined for these 14 records.
* **Expedition**: `lag` = −1024 (pre-seam), `lag_post` = −2048, `seam_s` from `tools/expedition_diag/dip.json` (scene 6: `seam.json`, inside its digital-silence stretch). Scene 6 keeps only 35 s usable (the rest is silence at −90…−125 dBFS, excluded by the incoherence rule).

## Per-record table

corr = gate value; "first30" = naive first 30 s of span; usable = span minus exclusions (s); calib window = 20 s (or the whole run if shorter) at the start of the longest usable run; g deg1/deg5 = median fitted gain of degree 1 / degree 5 channels; NaN = number of NaN-gain channels; windows = 4 s / hop 2 s inside span, skipping `exclude_s`; align = loader's local xcorr peak (it drops < 0.3); SEAM = windows containing the dropout block (seam exclusion lifted, all others kept): returned / align min & median / how many locked onto the pre-seam (−1024) vs post-seam (−2048) lag.

| key | source | lag | corr | first30 | span (s) | usable | #excl | calib window | frames | R² med | g deg1/deg5 | NaN | windows returned | align min / p10 / med | SEAM |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| expedition1 | PRE | −1024 → −2048 | **0.9400** | 0.940 | 0.0–87.0 | 87 | 3 | 24.6–44.6 | 611 | 0.958 | 4.14/14.28 | 0 | 40/40 (1.0) | 0.632 / 0.653 / 0.718 | 7/7, 0.42 / 0.55, pre/post 4/3 |
| expedition2 | PRE | −1024 → −2048 | **0.9957** | 0.996 | 0.0–172.0 | 172 | 3 | 26.8–46.8 | 984 | 0.981 | 4.15/14.75 | 15 | 81/82 (0.988) | 0.346 / 0.525 / 0.741 | 7/7, 0.62 / 0.73, 2/2 |
| expedition3 | PRE | −1024 → −2048 | **0.9962** | 0.996 | 0.0–172.0 | 172 | 3 | 26.8–46.8 | 987 | 0.965 | 4.17/14.82 | 15 | 81/82 (0.988) | 0.339 / 0.527 / 0.746 | 7/7, 0.62 / 0.74, 4/2 |
| expedition4 | PRE | −1024 → −2048 | **0.9999** | 1.000 | 0.0–93.0 | 91 | 4 | 12.9–32.9 | 422 | 1.000 | 4.24/15.55 | 15 | 40/41 (0.976) | 0.416 / 0.477 / 0.816 | 7/7, 0.37 / 0.69, 0/6 |
| expedition5 | PRE | −1024 → −2048 | **1.0000** | 1.000 | 0.0–43.0 | 43 | 3 | 3.3–23.3 | 97 | 1.000 | 4.24/15.48 | 15 | 17/18 (0.944) | 0.498 / 0.632 / 0.764 | 2/6, 0.36 / 0.57, 0/2 (seam at 3.16 s: straddling windows include the leading silence) |
| expedition6 | PRE | −1024 → −2048 | **0.9775** | 0.978 | 1.0–130.0 | 35 | 8 | 66.6–71.6 | 36 | 1.000 | 4.24/15.56 | 15 | 2/2 (1.0) | 0.798 / 0.798 / 0.798 | 7/7, 0.69 / 0.80, 0/7 (seam inside silence) |
| expedition7 | PRE | −1024 → −2048 | **0.9977** | 0.998 | 0.0–108.0 | 108 | 3 | 9.0–29.0 | 1000 | 1.000 | 4.24/15.54 | 15 | 51/51 (1.0) | 0.708 / 0.718 / 0.761 | 7/7, 0.39 / 0.56, 4/3 |
| expedition8 | PRE | −1024 → −2048 | **0.9978** | 0.998 | 0.0–108.0 | 108 | 3 | 9.0–29.0 | 1000 | 1.000 | 4.24/15.54 | 15 | 51/51 (1.0) | 0.708 / 0.722 / 0.759 | 7/7, 0.39 / 0.57, 3/4 |
| expedition9 | PRE | −1024 → −2048 | **1.0000** | 1.000 | 0.0–46.0 | 42 | 5 | 9.0–29.0 | 320 | 1.000 | 4.24/15.54 | 15 | 16/16 (1.0) | 0.587 / 0.614 / 0.805 | 7/7, 0.47 / 0.58, 6/1 |
| expedition10 | PRE | −1024 → −2048 | **1.0000** | 1.000 | 0.0–46.0 | 46 | 3 | 9.0–29.0 | 396 | 1.000 | 4.24/15.52 | 15 | 20/20 (1.0) | 0.611 / 0.623 / 0.797 | 7/7, 0.42 / 0.54, 6/1 |
| dialogue45 | ORIGINAL | −12288 | **1.0000** | 1.000 | 0.3–69.3 | 69 | 2 | 0.3–20.3 | 371 | 1.000 | 1.73/3.32 | 15 | 33/33 (1.0) | 0.654 / 0.692 / 0.763 | |
| dialogue46 | PRE hoa + ORIGINAL dry | −12288 | **0.9997** | 1.000 | 0.3–70.3 | 68 | 3 | 2.2–22.2 | 236 | 1.000 | 4.06/17.54 | 0 | 32/32 (1.0) | 0.384 / 0.573 / 0.747 | |
| dialogue47 | PRE hoa + ORIGINAL dry | −12288 | **1.0000** | 1.000 | 0.3–71.3 | 71 | 2 | 0.3–20.3 | 380 | 1.000 | 4.24/15.55 | 15 | 34/34 (1.0) | 0.419 / 0.499 / 0.783 | |
| dialogue48 | PRE | −12288 | **0.9995** | 0.749 | 0.3–20.3 | 13 | 3 | 13.3–20.3 | 242 | 1.000 | 3.75/11.85 | 0 | 3/4 (0.75) | 0.589 / 0.634 / 0.816 | |
| dialogue65 | ORIGINAL (hoa 67) | −10240 | **0.9994** | 0.999 | 0.2–145.2 | 145 | 2 | 1.2–21.2 | 544 | 1.000 | 1.73/3.31 | 0 | 69/70 (0.986) | 0.337 / 0.525 / 0.751 | |
| dialogue66 | ORIGINAL (hoa 68) | −10240 | **1.0000** | 1.000 | 4.2–137.2 | 133 | 2 | 4.9–24.9 | 672 | 1.000 | 1.73/3.31 | 0 | 63/64 (0.984) | 0.314 / 0.558 / 0.746 | |
| dialogue67 | ORIGINAL (hoa 69) | −10240 | **1.0000** | 1.000 | 0.2–137.2 | 137 | 2 | 0.2–20.2 | 1000 | 0.998 | 1.73/3.30 | 15 | 67/67 (1.0) | 0.523 / 0.705 / 0.762 | |
| dialogue68 | ORIGINAL (hoa 70) | −10245 | **0.9876** | 0.988 | 0.2–68.2 | 68 | 2 | 0.2–20.2 | 1000 | 1.000 | 1.73/3.31 | 0 | 32/32 (1.0) | 0.568 / 0.709 / 0.745 | |
| dialogue69 | ORIGINAL (hoa 71) | −10240 | **0.9998** | 1.000 | 0.2–115.2 | 41 | 7 | 107.8–114.7 | 176 | 1.000 | 1.73/3.32 | 0 | 9/10 (0.9) | 0.384 / 0.430 / 0.784 | |
| dialogue70 | ORIGINAL (hoa 72) | −10240 | **0.9998** | 1.000 | 0.2–115.2 | 115 | 2 | 0.2–20.2 | 977 | 1.000 | 1.73/3.32 | 0 | 56/56 (1.0) | 0.594 / 0.651 / 0.768 | |
| dialogue71 | ORIGINAL (hoa 73) | −10240 | **1.0000** | 1.000 | 0.2–55.2 | 55 | 2 | 0.2–20.2 | 901 | 1.000 | 1.73/3.32 | 15 | 25/26 (0.962) | 0.504 / 0.539 / 0.808 | |
| dialogue72 | ORIGINAL (hoa 74) | −10240 | **1.0000** | 1.000 | 0.2–55.2 | 55 | 2 | 0.2–20.2 | 770 | 0.999 | 1.73/3.31 | 0 | 26/26 (1.0) | 0.324 / 0.466 / 0.750 | |
| dialogue73 | ORIGINAL (hoa 75) | −10240 | **1.0000** | 1.000 | 0.2–38.2 | 38 | 2 | 0.2–20.2 | 890 | 1.000 | 1.73/3.31 | 15 | 17/17 (1.0) | 0.367 / 0.705 / 0.766 | |
| dialogue74 | ORIGINAL (hoa 76) | −10240 | **0.9999** | 1.000 | 0.2–38.2 | 38 | 2 | 0.2–20.2 | 890 | 1.000 | 1.73/3.31 | 0 | 16/17 (0.941) | 0.619 / 0.645 / 0.742 | |
| dialogue75 | ORIGINAL (hoa 77) | −10240 | **1.0000** | 1.000 | 0.2–100.2 | 100 | 2 | 0.2–20.2 | 486 | 1.000 | 1.73/3.31 | 15 | 47/48 (0.979) | 0.716 / 0.724 / 0.759 | |
| dialogue76 | ORIGINAL (hoa 78) | −208861 | **0.9968** | 0.997 | 4.4–147.4 | 143 | 2 | 4.4–24.4 | 974 | 1.000 | 1.73/3.31 | 15 | 69/70 (0.986) | 0.718 / 0.736 / 0.757 | |
| dialogue77 | ORIGINAL (hoa 65) | −10240 | **1.0000** | 1.000 | 0.2–133.2 | 133 | 2 | 0.2–20.2 | 402 | 1.000 | 1.73/3.29 | 0 | 65/65 (1.0) | 0.568 / 0.717 / 0.754 | |
| dialogue78 | ORIGINAL (hoa 66) | −10240 | **0.9999** | 1.000 | 0.2–133.2 | 116 | 3 | 49.9–69.9 | 349 | 1.000 | 1.73/3.29 | 0 | 54/55 (0.982) | 0.729 / 0.740 / 0.755 | |

Controls (v1-accepted PRE scenes, v1 gains, `exclude_s` derived by the same rules):

| key | span (s) | #excl | windows returned | align min / p10 / med |
|---|---|---|---|---|
| dialogue1 | 0.2–125.2 | 2 | 61/61 (1.0) | 0.477 / 0.682 / 0.758 |
| dialogue2 | 0.2–62.2 | 2 | 30/30 (1.0) | 0.504 / 0.683 / 0.748 |
| dialogue3 | 0.2–19.2 | 2 | 8/8 (1.0) | 0.532 / 0.638 / 0.729 |

Totals: recovered 1116/1129 windows, align p10/median/p90 0.623/0.757/0.863; controls 99/99, 0.681/0.755/0.823. (The align peak is bounded well below 1 by construction — the loader normalises the 4 s window against its 7 s dry search chunk — so ~0.75 is what a perfect pair reads.) Non-returned windows, one per scene: expedition 2/3 @136.0 s, 4 @54.0, 5 @8.0; dialogue 48 @2.3, 65 @14.2, 66 @8.2, 69 @102.2, 71 @20.2, 74 @0.2, 75 @64.2, 76 @142.4, 78 @0.2 — interior single windows (a quiet stretch or peak < 0.3), the same rejection the loader applies to v1 scenes.

Seam detail (pre-seam fraction of the 4 s window → align @ lag the loader locked onto, from a line-for-line replica of its alignment code):

| scene | 0.875 | 0.750 | 0.625 | 0.500 | 0.375 | 0.250 | 0.125 |
|---|---|---|---|---|---|---|---|
| expedition1 | 0.62 @−1024 | 0.56 @−1024 | 0.53 @−1024 | 0.42 @−1024 | 0.44 @−2048 | 0.55 @−2048 | 0.63 @−2048 |
| expedition4 | 0.37 @−1672 | 0.59 @−2048 | 0.59 @−2048 | 0.69 @−2048 | 0.86 @−2048 | 0.90 @−2048 | 0.96 @−2048 |
| expedition7 | 0.71 @−1024 | 0.60 @−1024 | 0.51 @−1024 | 0.39 @−1024 | 0.47 @−2048 | 0.56 @−2048 | 0.68 @−2048 |
| expedition9 | 0.75 @−1024 | 0.58 @−1024 | 0.52 @−1024 | 0.47 @−1024 | 0.60 @−1024 | 0.61 @−1024 | 0.50 @−2048 |

(scene 4's pre-seam side is quiet, so it locks post-seam early; scene 9's post-seam side is quiet, so it locks pre-seam late — the lock follows energy, not time.)

## Calibration notes

* Fit is the verbatim `b4_calibrate_hoa` loop on the first 20 s of the record's longest usable run (`window_s` in the JSON) — the v1 file reads the first 20 s of each file, which for 314 s containers / seam-headed files is not the analogue.
* R² by degree ≥ 0.99 for 25 records; expedition 1/2/3 read 0.93–0.97 at degrees 4–5 (moving or 18 m-distant sources, gain automation / HF roll-off noted in the diag) — still above v1's 0.95 scene threshold.
* Degree-1 gains: PRE-convention records 4.06–4.24 (46: 4.06; 48: 3.75 with degree 5 at 11.85 — 48's 7 s run is short and the source is at 8 m), ORIGINAL records 1.73 (N3D), as stated in the TL;DR.

## What a consumer of this file must do

1. Sample windows only inside `span_s` and never overlapping `exclude_s` (the seam is the one exclusion the loader cannot detect by itself — straddling windows pass its 0.3 gate half-misaligned).
2. Use `key`, not `id`, as the scene identity (`dialogue65`'s HOA file is `hoa/67.wav`; `hoa_id` says so).
3. Take gains from `runs/f_calibration_recovered.json` by `key`; keep v1 `gain_fallback` for NaN channels (they are identically zero in those scenes).
4. Treat the 65–78 records as stem-supervision only: their movement CSV / angle assignment is undefined (label side unknown), exactly the B2 policy.
5. Do not mix these with the v1 split's train scenes without re-checking scene disjointness by content: hoa 65/66 (now paired with dry 77/78) and the rest of the block were "rejected" in v1, but v1 train contains **76** (NaN dry, hoa 76 = dry 74) — that record must go before this file is used as held-out against a v1-trained model.
