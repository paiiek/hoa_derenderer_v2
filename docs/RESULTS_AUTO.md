# RESULTS_AUTO — 자동 생성 결과표 (scribe, 마지막 갱신 2026-09-07 17:00)

규칙: `docs/B_ablation_prereg.md` / `A_count_prereg.md` / `S_seed_prereg.md`. 전부 **val/합성**, 기준 setA@38k. 채택 결정 없음; 원장 등재는 사람이 `NUMBERS.md`에 한다(V2-ABL-*, V2-SEED-1, V2-A-*).
산출물: `runs/eval_dml_val_<run>_final.json`, `runs/eval_synth_<run>_final.json`, `runs/<run>/log.jsonl`. 표 생성기: `tools/ablate_B_report.py --names ...`.

# B ablations vs setA@38000 (DML val n=80, synth n=200)

| run | change | step | DML val model_blind median | paired Δ vs setA (median [95% CI]) | verdict | k_acc (k=3 acc / over-count) | strict Δ | synth model_k (Δ) | angle model_blind° (Δ) |
|---|---|---|---|---|---|---|---|---|---|
| setA | baseline | 38000 | 13.04 | — | — | 0.66 (0.53 / 14/43) | — | 8.30 | 20.2 |
| abl_noang | w_ang 0 (no direction loss) | 40000 | 8.60 | -2.04 [-3.27, -1.21] | **differs** | 0.45 (0.26 / 28/43) | -2.42 [-3.25, -1.12] | 5.72 (-2.58) | 86.7 (+64.93 [+57.01, +72.18]) |
| abl_q4 | 4 queries (= kmax) | 39000 | 11.63 | -0.82 [-1.32, +0.02] | **indistinguishable** | 0.55 (0.37 / 19/43) | -0.82 [-1.39, -0.21] | 8.65 (+0.34) | 20.7 (+0.09 [-0.86, +0.72]) |
| abl_l2 | 2 GridNet blocks (cfg A2) | 37000 | 8.12 | -1.87 [-2.97, -0.93] | **differs** | 0.53 (0.40 / 16/43) | -2.22 [-3.41, -1.03] | 6.72 (-1.58) | 20.9 (+0.44 [+0.14, +1.19]) |
| abl_half | 18 000 scenes (half) | 40000 | 12.74 | -0.26 [-0.82, +0.00] | **indistinguishable** | 0.54 (0.44 / 19/43) | -0.38 [-0.88, +0.00] | 8.73 (+0.42) | 18.5 (-1.13 [-1.99, +0.21]) |
| setA_seed1 | setA_seed1 | 37000 | 9.46 | -2.06 [-3.53, -0.89] | **differs** | 0.41 (0.28 / 26/43) | -1.86 [-3.20, -0.63] | 6.41 (-1.89) | 22.6 (+1.79 [+1.15, +3.02]) |
| a_q8 | a_q8 | 37000 | 13.90 | -0.07 [-0.32, +0.32] | **indistinguishable** | 0.54 (0.33 / 19/43) | -0.14 [-0.61, +0.13] | 8.37 (+0.07) | 20.3 (+0.16 [-0.37, +0.56]) |
| a_wexist3 | a_wexist3 | 37000 | 11.78 | -0.87 [-1.27, -0.03] | **differs** | 0.68 (0.63 / 12/43) | -0.74 [-1.59, +0.03] | 8.36 (+0.06) | 21.4 (+0.80 [+0.20, +1.60]) |

## 런별 학습 곡선 끝값 (val@마지막)

- `abl_noang` val@40000: SI-SDR 8.31, ang 92.7°, k_acc 0.78, qdiv 0.5 dB
- `abl_q4` val@40000: SI-SDR 8.82, ang 26.6°, k_acc 0.84, qdiv -7.2 dB
- `abl_l2` val@40000: SI-SDR 8.33, ang 27.2°, k_acc 0.78, qdiv -3.4 dB
- `abl_half` val@40000: SI-SDR 9.04, ang 22.8°, k_acc 0.84, qdiv -1.9 dB
- `setA_seed1` val@40000: SI-SDR 8.35, ang 27.1°, k_acc 0.77, qdiv -0.7 dB
- `a_q8` val@40000: SI-SDR 8.94, ang 26.7°, k_acc 0.89, qdiv 2.1 dB
- `a_wexist3` val@40000: SI-SDR 8.53, ang 27.3°, k_acc 0.88, qdiv 1.0 dB

## 기록 이력
- recorded: abl_noang
- recorded: abl_q4
- recorded: abl_l2
- recorded: abl_half
- recorded: setA_seed1
- recorded: a_q8
- recorded: a_wexist3 (09-07 17:00)
