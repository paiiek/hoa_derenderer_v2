# S — 두 번째 학습 seed (사전 규칙, 2026-09-02 고정; val/합성만, test 불접촉)

**왜**: 4쪽 원고 §6(`paper/icassp/main.tex` L452–455)과 TASLP 초안이 "single training run, no seed sweep"을 한계로 자백한다. GPU0이 놀고 있고(B 절제는 GPU1) 09-08 PDF 전에 24.5 h 런 하나가 들어간다. 이 런은 그 자백을 **val에서 측정한 문장**으로 바꾸는 것 이상을 하지 않는다.

**런**: `runs/setA_seed1` = `runs/setA`와 모든 것이 동일(cfg A, 6 쿼리, w_ang 2.0, 40 k 스텝, batch 2×accum 2, lr 1e-3, 같은 36 000 프리렌더 장면)하고 **`--seed 1`만** 다르다(모델 초기화 + 학습 배치 순서; 프리렌더 장면 자체는 불변). GPU0, `systemd-run --user --unit v2-seed1`(MemoryMax 8 G, nice 15, workers 2, fadvise 로더). 드라이버 `tools/seed_check.sh`(멱등, last.pt 재개).

**판독(자동, 학습 끝나면)**: `tools/eval_synth.py --n 200` + `tools/eval_dml.py --side val --no-combined`(v1 팔 JSON `runs/v1arm_val_s0_n80.json` 재사용). 체크포인트 = `best.pt`(합성 val 기준, setA와 같은 선택 규칙).

**보고 규칙(고정)**:
1. 주 = DML val 80창 짝지은 `model_blind − classic_cond` median + 부트스트랩 95 % CI (V2-G2와 같은 통계량). seed 0 = +9.52 [8.49, 12.04]. **판정 없음** — 헤드라인은 test 판독(V2-G2-TEST-1/2)이고 이 런은 헤드라인을 바꾸지 않는다.
2. 보조 = 창별 짝지은 `seed1 − seed0` model_blind median + CI(같은 80창), k_acc, 합성 model_blind n=200 median, 각오차.
3. 원고 문장: "a second training seed gives +X.XX [..] dB on the tuning split (seed 0: +9.52), seed-to-seed paired difference Y.YY [..]" — **val로만 서술**; test에 seed 1을 대는 일은 없다(PAPER_TRACK §5 그대로).
4. seed 1이 val에서 seed 0보다 좋아도 체크포인트를 바꾸지 않는다(test 닫힘).

**원장**: 결과는 `NUMBERS.md` **V2-SEED-1** 한 행. 산출물 `runs/eval_dml_val_setA_seed1_final.json`, `runs/eval_synth_setA_seed1_final.json`.

**부하**: GPU0 ≈ 5.6 GB, 호스트 anon ≈ 3.5–4 GB(fadvise 패치 후 B 유닛 실측 3.8 GB). B(GPU1)와 동시 = 두 유닛 합 ≈ 8 GB / 캡 합 22 G < 호스트 31 G. ⚠ oomguard 헤더의 "한 번에 heavy 1개" 경고는 fadvise 전(페이지캐시 PSI) 사건에서 나왔다; 지금은 PSI 0. 사용자 빌드가 겹쳐 systemd-oomd가 죽이면 이 유닛이 먼저 죽고(nice 15, pgscan 최소) `last.pt`에서 재개한다.
