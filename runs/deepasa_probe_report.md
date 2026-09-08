# DeepASA transfer probe — report scenes 40..199 (n=160), paired with `final_synth_A.json`

Pre-registered rule: docs/E_deepasa_prereg.md. **Transfer probe only — no adoption decision, no 'the public model lost' claim.** DeepASA (NeurIPS'25, ASA2+CoI public weights) run on the same 200 synthetic scenes after converting our HOA3 (ACN/SN3D) mixtures to its input contract: 4 open-sphere omni mics on a regular tetrahedron, r = 4.2 cm, by order-3 plane-wave expansion (exact to ~3.4 kHz at -20 dB, -10 dB at ~4.9 kHz; wrong above), 16 kHz, 4 s. Mic ordering = best of the 24 label permutations on scenes 0..39 (oracle choice, favourable to DeepASA); ASA2's array orientation is unpublished. Scores use OUR conventions (PIT SI-SDR of the mic-0 stem vs our dry stem; k-oracle = top-k slots by activity; blind = slots with any active frame).

Chosen ordering: perm [2, 1, 3, 0] (LFU,RFD,LBD,RBU -> DeepASA mic 0..3).

## Pre-registered paired comparisons (scene-level median of the difference, block-bootstrap 95% CI, `boot`)

| # | comparison | n | median diff [CI] | DeepASA median | ours median |
|---|---|---|---|---|---|
| 1 | deepasa_k − model_k | 160 | -8.35 [-9.47, -6.85] dB | -0.08 | 8.03 |
| 2 | deepasa_blind − model_blind | 160 (finite; 0 with k̂=0 on either side excluded) | -8.18 [-9.25, -6.67] dB | 0.12 | 8.24 |
| 3 | k_acc (k̂ == k): DeepASA vs ours | 160 | mean diff -0.09 [-0.17, +0.00]  | 0.681 | 0.769 |
| 4 | deepasa_k − beam_classic | 160 | -3.88 [-5.38, -2.69] dB | -0.08 | 3.83 |

## DeepASA's own medians by k (report scenes; ours alongside for the same scenes)

| k | n | deepasa_k | deepasa_blind | k_acc | model_k | model_blind | beam_classic | beam_oracle | mixW |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 48 | 2.47 | 2.47 | 0.81 | 13.82 | 13.82 | 13.61 | 13.73 | 7.97 |
| 2 | 35 | -0.32 | -0.32 | 0.69 | 9.14 | 9.14 | 1.71 | 4.32 | -1.43 |
| 3 | 35 | 0.34 | 0.52 | 0.54 | 9.95 | 10.07 | 3.82 | 5.97 | -4.43 |
| 4 | 42 | -1.99 | -1.19 | 0.64 | 3.77 | 3.63 | -0.23 | 2.58 | -6.42 |

DeepASA k̂ − k on report scenes: mean +0.17, k̂ distribution {1: 42, 2: 34, 3: 36, 4: 40, 5: 8}; over-count (k̂>k) 0.24, under-count 0.08.

## Mic-ordering sensitivity (tuning scenes 0..39, 24 label permutations)

Median deepasa_k across the 24 orderings: min -0.46, max 1.52 (range 1.98 dB, std 0.59). Chosen = idx 15 [2, 1, 3, 0].

| rank | perm | median deepasa_k | median deepasa_blind | k_acc | median deg |
|---|---|---|---|---|---|
| 1 | [2, 1, 3, 0] | 1.52 | 1.70 | 0.72 | 66.3 |
| 2 | [2, 1, 0, 3] | 1.50 | 1.50 | 0.70 | 60.7 |
| 3 | [2, 3, 1, 0] | 1.45 | 1.80 | 0.75 | 68.4 |
| 4 | [3, 1, 2, 0] | 1.40 | 1.97 | 0.80 | 70.6 |
| 5 | [0, 3, 2, 1] | 1.29 | 1.80 | 0.82 | 58.1 |
| 6 | [0, 1, 2, 3] | 1.19 | 1.89 | 0.72 | 36.0 |
| 7 | [0, 2, 1, 3] | 1.16 | 1.87 | 0.82 | 59.9 |
| 8 | [3, 2, 1, 0] | 1.00 | 2.07 | 0.72 | 88.1 |
| 9 | [2, 0, 3, 1] | 0.99 | 1.79 | 0.72 | 76.8 |
| 10 | [2, 3, 0, 1] | 0.94 | 1.35 | 0.78 | 55.4 |
| 11 | [0, 3, 1, 2] | 0.88 | 1.66 | 0.80 | 64.0 |
| 12 | [0, 2, 3, 1] | 0.86 | 1.81 | 0.70 | 74.4 |
| 13 | [3, 0, 2, 1] | 0.85 | 1.06 | 0.78 | 69.9 |
| 14 | [2, 0, 1, 3] | 0.81 | 1.81 | 0.75 | 68.4 |
| 15 | [1, 2, 3, 0] | 0.70 | 0.70 | 0.78 | 85.4 |
| 16 | [3, 1, 0, 2] | 0.61 | 1.48 | 0.75 | 65.0 |
| 17 | [1, 2, 0, 3] | 0.25 | 0.86 | 0.72 | 64.5 |
| 18 | [1, 3, 0, 2] | 0.22 | 1.07 | 0.75 | 69.9 |
| 19 | [1, 0, 3, 2] | 0.17 | 0.91 | 0.75 | 67.0 |
| 20 | [3, 0, 1, 2] | 0.09 | 0.84 | 0.62 | 86.8 |
| 21 | [0, 1, 3, 2] | 0.08 | 1.22 | 0.70 | 59.1 |
| 22 | [3, 2, 0, 1] | -0.10 | 0.68 | 0.68 | 78.2 |
| 23 | [1, 3, 2, 0] | -0.45 | 0.14 | 0.75 | 65.9 |
| 24 | [1, 0, 2, 3] | -0.46 | 0.01 | 0.78 | 58.9 |

## DoA (reference only — DeepASA's DoA is in its own array frame; ASA2 orientation unpublished)

Median frame-Hungarian deg on report scenes: deepasa_k_deg 70.3, deepasa_blind_deg 66.7 | ours model_k_deg 23.7, classic_deg 5.7.

## POST-HOC DIAGNOSTIC (not pre-registered; primary numbers above are unchanged)

The prereg scores DeepASA's channel-0 stem against our ORIGIN-referenced dry stem, but that channel is a mic 4.2 cm off-centre: every stem carries a direction-dependent delay of up to ~2 samples @16 kHz, which SI-SDR punishes even for a perfect separator. Here the same stems (same run, identical primary scores) are also scored against the anechoic image of each dry stem rendered at that physical mic (`v1 render_moving` -> `hoa2tetra`, mic perm[0]); the raw-mic floors quantify the confound. Our model outputs origin-referenced stems, so its numbers are unaffected.

| quantity (report scenes, n=160) | median [CI] |
|---|---|
| raw mic vs origin dry (floor, geometry-penalised) | -5.72 [-6.34, -4.89] dB |
| raw mic vs mic-rendered dry (floor, delay-free) | -3.60 [-4.86, -2.77] dB |
| ours mixW (origin W vs origin dry, from final_synth_A) | -3.56 [-4.72, -2.34] dB |
| deepasa_k vs origin dry (= pre-registered) | -0.08 [-1.12, +1.15] dB |
| **deepasa_k vs mic-rendered dry** | +3.50 [+1.36, +5.59] dB |
| deepasa_blind vs mic-rendered dry | +3.73 [+1.87, +5.59] dB |
| geometry penalty on DeepASA stems: deepasa_k − deepasa_k_micref | -2.43 [-2.99, -1.93] dB |
| (1') deepasa_k_micref − model_k | -5.01 [-5.77, -4.29] dB |
| (2') deepasa_blind_micref − model_blind | -4.79 [-5.56, -3.91] dB |
| (4') deepasa_k_micref − beam_classic | -1.24 [-2.68, -0.42] dB |
| deepasa_k_micref − beam_oracle | -4.11 [-4.71, -3.37] dB |

| k | n | deepasa_k_micref | deepasa_blind_micref | raw-mic floor (micref) | model_k | beam_classic | beam_oracle |
|---|---|---|---|---|---|---|---|
| 1 | 48 | 7.95 | 7.95 | 7.98 | 13.82 | 13.61 | 13.73 |
| 2 | 35 | 4.99 | 4.99 | -1.48 | 9.14 | 1.71 | 4.32 |
| 3 | 35 | 5.13 | 5.13 | -4.63 | 9.95 | 3.82 | 5.97 |
| 4 | 42 | 0.50 | 0.92 | -6.45 | 3.77 | -0.23 | 2.58 |

Note: the mic ordering was still chosen with the pre-registered (geometry-penalised) score; the diagnostic does not re-tune it.

## Caveats (from the prereg)

- Array synthesis is exact only below ~3.4–3.9 kHz (order-3 truncation at r = 4.2 cm); 3.9–8 kHz content is wrong for the model.
- Mic ordering was chosen on tuning scenes by DeepASA's own score (oracle, favourable); the array's absolute orientation could not be searched (unpublished).
- DeepASA's 13-class/CoI prior and ASA2 room/noise distribution differ from our scenes; this is a transfer probe of the public weights, not a fair re-training.
- Scores are on 64000 of the 64001 scene samples; the reference is our dry anechoic stem, target = mic-0 stem (their evaluation uses the reverberant image on channel 0).
