# STATUS — hoa_derender_v2 (세션마다 갱신)

## 2026-08-25 (착수)
- 워크트리 `/home/seung/mmhoa-hoa-derender-v2`, 브랜치 `research/hoa-derender-v2`, 코드 `mmhoa/hoa_derender_v2/`.
- v1 렌더러(`data/synth.py`, `spatial/*`) 재사용 확정 → P1은 stem 교체만. `render/scenes.py` 작성.
- dry 코퍼스: openslr 35 kB/s라 HF parquet(`render/fetch_dry.sh`, 6.4 GB train.100 + validation) 로 교체. 로그 `runs/fetch_dry.log`.
- 선행연구 조사 에이전트 → `docs/PRIOR_ART.md` (도착 대기).
- 다음: validation shard 도착 → `tools/g1_check.py --n 64` (렌더 속도 + 오라클 빔 floor) → G1 판정 → P2 백본 선정.

## 2026-08-25 (오후) — 학습 파이프라인 가동
- 모델 `v2model/setnet.py`: GridNetBlock(ESPnet vendored, Apache-2.0) ×4 → 6 쿼리 → (존재, 프레임별 방향, 복소 스펙트럼 stem), Hungarian set loss. cfg A(n_fft512/hop256) 4.7 GB@B=2.
- 스템: `render/pack_dry.py`로 parquet→int16 memmap (`data/dry/{validation_packed,train100}`).
- 스모크(validation 스템, 60스텝): val SI-SDR −4.4→−0.6, 2.2 s/step(유효 배치 4).
- **가동 중**: `tools/launch_train.sh`(nohup) = 다운로드 대기 → 팩 → GPU0 `runs/setA`, GPU1 `runs/setB`, 40k 스텝(~25 h). 로그 `runs/set{A,B}.log`, 커브 `runs/set*/log.jsonl`, ckpt `last.pt`(250스텝마다)/`best.pt`.
- **재개 방법**: 죽었으면 `nohup tools/launch_train.sh &` 다시 실행(자동 resume).
- 다음: `tools/eval_synth.py`(G2a: 모델 vs 오라클 빔 vs v1 고전 파이프라인, 합성 val) → `tools/eval_dml.py`(G2, v1 train 씬 sub-val, 사전등록 §5).
- 11:01 재시작: 첫 가동이 음성 전용 기본값으로 떠서 죽이고 `train100,dml_train` 혼합으로 재가동(두 GPU).
- 정독(`docs/PRIOR_ART.md` §8–9): 주장은 "조합 + 재공간화"로 축소. Wu 2409.04843 / Kienegger 2607.04471 / DeepASA 2509.17247 인용 필수.
- 평가기 작성: `tools/eval_synth.py`(G2a), `tools/eval_dml.py`(G2; v1 `b4_real_eval.py`를 val side로 subprocess 실행 → 같은 믹스 재구성 → 짝지음). test는 §5 없으면 거부.
- 11:05 첫 로그: 두 학습 모두 **5 s/step**(CPU 렌더 bound + 다른 세션 pytest 경합, load 48/28코어) → 40k=55 h. 중단.
- 전환: **사전 렌더** `render/prerender.py`(36k 씬 = 40 h, shard 500씬/1.3 GB, `data/train_render/`) + `PrerenderedDataset`. 경합 탓에 shard당 ~4분.
- 런처(`tools/launch_train.sh`)는 **24 shard(12k 씬)** 모이면 학습 시작(resume 시 늘어난 세트 자동 반영). 예상 시작 ~13:00.
- 추가: `--cost pit` 절제 플래그(uPIT 매칭 대조), `tools/respat.py`(재공간화 지표).
- **다음 결정(자동)**: ~5k 스텝에서 A vs B val 비교 → 열세 쪽 GPU에 `--cost pit` 절제 런.
- 11:35 **`tools/autopilot.sh`(nohup) 가동** — 세션 무관 드라이버: 스모크 → 5k스텝 A/B 판정(`runs/ab_decision.txt`) → 열세 GPU에 `--cost pit` 절제 → best.pt마다 G2a → 완료 시 final_synth/final_dml(val)/final_respat → 보고서 §7 자동 추가 + 커밋. 로그 `runs/autopilot.log`. 죽었으면 같은 명령으로 재실행(멱등).
- 13:30 버그 2건 수정: (1) v1·v2 모두 `model` 패키지 → import 충돌로 평가기 전부 실패 → v2 패키지 `v2model`로 개명. (2) v1 워크트리엔 ckpt 없음 → v1 arm은 `/home/seung/mmhoa/hoa_derender`(원본)에서 실행. 평가기 3종 스모크 통과. 실수로 커밋된 1.3 GB shard는 filter-branch로 히스토리에서 제거(브랜치 rewrite, 미푸시). autopilot 재시작.

## 2026-08-26 — 1차 학습 판독: **쿼리 붕괴**(결과 무효) → 디코더 수정 → 재가동
- 오토파일럿 경과: A/B 5k 판정 A 승(val 0.26 vs 0.10) → B 죽이고 GPU1에 `--cost pit` → setA 40k 완주(14:01) → final 평가(`runs/final_{synth,dml,respat}_A.json`, 14:34).
- 수치: 합성 val median model_k **−2.86 dB** vs beam_classic 3.94 / oracle 5.45; DML val model_k −3.06 vs classic 4.41(짝지은 중앙값 −6.2 dB [−7.0, −4.5]); 각오차 40–56° vs 5°; **k_acc = 0.0 (40k 스텝 내내 정확히 0)**, exist_bce 0.60 = 사전확률 상수 예측값.
- **진단**(`best.pt` 직접 검사): 6개 쿼리의 exist 로짓·stem(쌍별 SI-SDR 117 dB = 동일)·방향(cos 1.0)이 전부 동일. 쿼리 파라미터는 서로 다름(거리 0.56)인데 디코더 출력 차 1e-5(쿼리 ×50 해도 동일) → **디코더가 쿼리 불변 함수로 붕괴**. 원인 = `nn.TransformerDecoder`에 0.02 스케일 쿼리를 입력으로 한 번만 넣음(DETR처럼 매 레이어 positional 주입 없음, post-norm). 대칭해가 손실의 안정점이라 Hungarian 매칭이 매 스텝 임의로 뒤바뀌고 존재 타깃이 잡음 → 사전확률 수렴. setPIT도 동일하게 붕괴(출력 차 5e-6) → **A/B·PIT 절제·final 결과 전부 무효**(집합예측을 검증한 게 아니라 1-슬롯 모델을 검증한 것).
- 조치: `v2model/setnet.py` `QueryDecoderLayer` — pre-norm, 쿼리 임베딩(std 1)을 매 레이어 self-attn q/k·cross-attn q에 더함, 콘텐츠 0에서 시작(DETR), head 입력에 쿼리 정체성(+pos) 유지. 손실 stats에 `qdiv_db`(쿼리 stem 쌍별 SI-SDR; >60 dB면 붕괴) 추가 → log.jsonl에서 붕괴가 바로 보임.
- 오토파일럿·tail 중지(무효 §7 보고서 커밋 방지). setPIT 학습(38.4k)은 끝나게 둠(참고용, 무효).
- 진행: `runs/collapse_test`(GPU0, 600스텝) 로 qdiv/k_acc 유지 확인 → 통과 시 setA→`runs/setA_v1collapsed`로 보존, 새 A(Hungarian) + PIT 를 두 GPU에 재가동, autopilot 재시작.
- **붕괴 테스트 통과**(`runs/collapsed_2026-08-26/collapse_test`, 300스텝): qdiv 6.6→−1.0 dB(단조 하강), k_acc 0.2–0.25, **val SI-SDR 2.70 @300스텝**(옛 모델 40k 최고 val 1.33), exist_bce 0.42(옛 0.60). 각오차는 초기라 ~80°.
- 17:5x 재가동: 옛 runs 전부 `runs/collapsed_2026-08-26/`로 이동. **새 setA(Hungarian) GPU0 가동**. 옛 setPIT(38.8k) 종료 시 `tools/relaunch_pit_2026-08-26.sh`(nohup 대기 중)가 자동으로 보존→새 setPIT(uPIT) GPU1→`autopilot.sh` 시작. 40k ≈ 24 h → 완료 ~08-27 18:00.
- **재개 방법**: `pgrep -f "^python3 v2model/train.py"`로 두 run 확인; 죽었으면 `nohup tools/launch_train.sh &`(자동 resume) + `nohup bash tools/autopilot.sh > runs/autopilot.log 2>&1 &`. 5k쯤 val의 `qdiv_db`가 >60이면 다시 붕괴 → 즉시 중단.
- 18:11 옛 setPIT 40k 종료(val 1.59, k_acc 0) → 보존, 새 setPIT(uPIT, GPU1) + autopilot 자동 기동 확인. 새 setA val@1k: SI-SDR 3.69, k_acc 0.22, qdiv −2.2.

## 2026-08-27 08:50 — 재가동 2차 학습 중간 판독 (25.4k/40k, 2.13 s/step → 완주 ~17:30)
- 두 run 모두 붕괴 없음: setA(Hungarian, GPU0) val@25k SI-SDR **7.84**, ang 29.2°, k_acc 0.89, exist_bce 0.089, qdiv ≈ 0 dB(옛 붕괴 run은 >60). setPIT(uPIT, GPU1) val@23k SI-SDR 8.91, ang 18.1°, **k_acc 0.125**, exist_bce 0.50 → uPIT은 분리·방향은 더 좋으나 존재/개수 헤드가 사전확률로 되돌아감(qdiv −8 dB이라 붕괴는 아님). 절제 서사 = "Hungarian이 개수를 산다, uPIT은 못 산다".
- **G2a 사실상 통과**(autopilot stage4, `runs/eval_synth_setA_24000.json`, n=60): median model_k **8.16 dB** vs beam_oracle 5.45 / beam_classic 3.94 / mixW −3.47; 짝지은 model_k−classic 평균 **+2.26 dB [0.60, 3.79]**(CI가 0 제외; 15k에서 처음 양수, 이후 단조 상승). 단, 방향 오차 model_k_deg **23.9°** vs classic_deg 4.7° — 학습 모델은 SDR로는 이기지만 방향은 고전이 5배 정확. 논문에선 방향 = 고전(MUSIC), 분리 = 학습 헤드로 결합하는 옵션을 G2 뒤에 검토.
- 40k 완주 시 autopilot stage5가 final_synth(n=200)/final_dml(val n=80)/final_respat 자동 실행 + 보고서 §7 커밋. **G2(DML val vs v1 최고 파이프라인)는 final_dml_A.json에서 판독** — PLAN §5 사전등록은 v1 **test** 판독 전에만 필요(val 판독은 자유).
- 재개: `pgrep -f "^python3 v2model/train.py"` 2개 + `pgrep -f autopilot.sh` 확인. 죽었으면 STATUS 08-26 재개 방법 그대로.

## 2026-08-27 10:50 — 세션 재접속(SSH 끊김), 학습 무사
- 두 run·autopilot 모두 살아 있음. setA 29k(val@28k SI-SDR 8.23, ang 28.6°, k_acc 0.80, qdiv −0.03), setPIT 26.3k(val@26k 9.22, ang 17.5°, k_acc 0.30, exist_bce 0.47 = uPIT 개수 헤드 실패 패턴 유지).
- stage4 최신 G2a(best@28k, n=60): model_k **8.95 dB** vs oracle 5.45/classic 3.94, 짝지은 +2.46 [0.72, 4.05] → G2a 통과 유지, 방향은 여전히 classic 4.7° ≪ 24°.
- 대기: 40k 완주(~17:30) → stage5 `runs/final_dml_A.json` 으로 G2 판독. 세션은 Monitor로 val/stage5/에러 감시 중.

## 2026-08-27 14:45 — SSH 끊김 후 재개(새 세션). 학습 정상
- setA(Hungarian) 35.3k/40k, val@35k SI-SDR **8.84**(최고), ang 27.2°, k_acc 0.83, qdiv −0.8(붕괴 없음). setPIT 32.4k, val@32k 9.65, ang 15.1°, k_acc 0.25.
- G2a(best 32k, n=60): model_k 9.17 vs classic 3.94 / oracle 5.45 → paired model−classic **+2.74 dB [1.07, 4.30]**. G2a 통과.
- autopilot(PID 2013780) 생존, stage4 루프 중. setA 완주 ~17:20 → stage5 final_synth(n=200)→final_dml_A.json ~18:30 예상.
- 감시 재설정(이 세션 Monitor). 다음 = final_dml_A.json G2 판독.

## 2026-08-27 18:0x — G2 판독 (final_dml_A.json, val n=80, ckpt setA/best.pt@38k)
- **G2 PASS**: median model_k **13.33 dB** vs v1 classic_cond 4.41 / oracle_ref 5.30. 짝지은 model_k−classic median **+9.48 dB [8.43, 12.04]** (CI 0 제외). 승률 75/80 (k=2: +12.2 dB n=37, k=3: +8.7 dB n=43). model_blind 13.04 (k_acc 0.66)이라 count 헤드 없이도 +9.5.
- 방향은 여전히 고전 우위: model_k_deg 20.9° vs classic_deg 5.0°. → 논문 결합 옵션(방향=MUSIC, 분리=학습 헤드) 검토는 G2 뒤 과제로 유지.
- final_synth n=200: model_k 8.30 vs beam_oracle 5.45 / classic 3.65, paired +3.59 [2.81, 4.38], k_acc 0.78. final_respat_A.log 존재(autopilot 아직 stage5 진행 중).
- setA 40k 완주(val 8.88, DONE). setPIT 37k 진행 중(uPIT는 count 헤드 상실, k_acc 0.22).
- **다음**: (1) autopilot stage5 종료·§7 보고서 커밋 확인 (2) PLAN §5 사전등록 작성 → v1 **test** 1회 판독 (3) 방향-결합 실험 설계.

## 2026-08-31 — 결합 팔(v2 스템 + v1 고전 궤적) val 판독 + 원장 정리 (OOM 재부팅 후 복구 기록)
- **맥락**: 17:53/17:54에 두 런이 완료된 직후 17:55 머신 OOM(RAM 31 GB 소진; gh-runner·demo-server 킬) → 18:10 재부팅. 런 결과 JSON은 무사, 문서·커밋만 유실되어 이 절에서 복구. 이후 컴퓨트는 `systemd-run --user --scope -p MemoryMax=…` + `nice` 로만 실행.
- **결합 팔 정의** (`tools/eval_synth.py::combined_arm`, `tools/eval_dml.py`): 스템은 v2 모델(`model_blind`: 존재 헤드 임계 0.5), 궤적은 v1 헤드라인 프런트엔드(협대역 MUSIC + soft 링커, order 5, k_sub 3, cone 30°, gate 20°)를 **동일 창에서 재계산**. 쿼리↔궤적을 방향 평균 대원거리 Hungarian으로 1:1 짝지은 뒤, 각 스템의 SI-SDR 매칭 상대(`score_arm` 순열)에 그 궤적을 넘긴다. 채점은 **순서 고정**(`paired_deg`: 스템에 잘못 붙은 궤적은 벌점) — 자유 순서(`_free`)는 보조. `classic_deg_recomp` 최대 |차| = **0.0°** → 재계산 프런트엔드가 v1 런과 동일함을 확인.
- **DML val n=80** (`runs/eval_dml_val_combined_setA_38000.json`, setA/best.pt@38k): 각오차 중앙값 **combined 5.57°** vs model_blind 20.18° vs classic 5.04°. 창의 57%에서 combined == classic(비트 동일), 76%에서 combined < model_blind. 짝지음 정확도(`combined_assoc_acc`) 평균 0.92, 창 81%에서 1.0. **개수 맞은 창(53/80) 중앙값 4.92° = classic 그대로**; 개수 틀린 창(27/80)은 15.47° vs classic 7.78°(스템 개수 불일치가 짝지음을 깨뜨림). k별: k=2 5.04°(k̂ 정확 81%), k=3 10.52°(k̂ 정확 53%) vs classic 5.03/5.13. `combined_k`(개수 오라클) 5.18°.
- **합성 n=60** (`runs/eval_synth_combined_setA_38000.json`): combined 5.51° vs classic 4.74° vs model_blind 22.15°; 68% 비트 동일, 82% 창에서 model_blind 개선, assoc 0.94. k=4에서 짝지음 0.875로 떨어지며 21.9°(free 14.1°).
- **판정**: 결합은 v2의 SI-SDR(13.0 dB, +9.5 vs classic)을 유지한 채 **방향 오차 20.2° → 5.6°로 고전 수준 회복** — 병목은 짝지음이 아니라 **개수 헤드(k_acc 0.66)**. 논문 시스템 = "분리는 학습 세트 헤드, 방향은 고전 MUSIC + soft 링커, 짝지음은 방향 Hungarian". 단, `paired_median_combined_minus_classic_deg` 부트스트랩은 [0,0,0]으로 퇴화(과반 창이 정확히 0 차이)라 **중앙값 짝 차이는 지표로 쓰지 않는다**; 보고는 중앙값·비트동일 비율·k̂-조건부 분해로.
- **원장**: NUMBERS V2-G2a / V2-G2 / V2-PIT / V2-RESPAT / V2-COMB-1..2 추가. PLAN §4 P2 절제·P3 재공간화·P3 DML val 체크 완료.
- **다음(유일 블로커, 변동 없음)**: PLAN §5 사전등록 **사용자 확정** → 센티널 삭제·커밋 → `tools/eval_dml.py --ckpt runs/setA/best.pt --side test --i-mean-test` 정확히 1회 → NUMBERS V2-G2-TEST-1. ⛔ 확인 없이 test 판독 금지. §5 초안에 결합 팔을 **보조 지표(보고만)** 로 추가해 두었음(test 1회 판독 때 같이 나오게; 통과 판정에는 불사용).

## 2026-08-31 (저녁) — 개수 병목 후속: v1 existence 카운터로 세는 결합 팔 (val, `--counter softbd`)
- **설계**: k̂ = v1 soft-existence 링커(`classic_tracks_softbd`, 논문 동결값 birth 2.6/25 f, e_keep 0.5, k_max 3), 스템 = 모델 존재확률 상위 k̂개, 궤적 = 그 카운터의 궤적. v1 최신 코드를 쓰려고 `research/hoa-derender`를 v2 브랜치에 머지(130accb, 경로 서로소·충돌 0; `classic_recomp_max_abs_deg` 0.0으로 v1 팔 불변 확인). 가드: `~/bin/oomguard -m 10G`, 피크 호스트 메모리 ~5 GB.
- **결과** (`runs/eval_dml_val_combined_softbd_setA_38000.json`, n=80): k 정확도 **카운터 0.75 vs 모델 헤드 0.66**, 그러나 **오류 방향이 반대** — 모델은 과대계수(3→4 14창, 2→3 5창, 2→4 2창), 카운터는 과소계수(3→2 16창, 2→1 4창). SI-SDR `model_bd` 중앙값 **10.27 vs model_blind 13.04**(짝 중앙값 0.00, 71% 동일, 24% 악화, 5% 개선) — 과소계수는 스템을 잃어 즉시 손해. 각오차 `combined_bd` 5.60° vs combined 5.57°(전체 동일)이지만 **k=3에서 5.89° vs 10.52°**(과대계수로 깨지던 짝지음이 복구), k=2는 5.43 vs 5.04°. 짝 중앙값 combined_bd−combined +0.34° [+0.20, +0.94](카운터 궤적이 고정-k soft 궤적과 미세하게 다름, 6%만 비트동일).
- **판정: 헤드라인엔 부정(SI-SDR −2.8 dB), 메커니즘은 §6감.** 채점 관례(`score_arm`)가 **과대계수를 벌하지 않는다**(여분 스템은 배정에서 버려짐) → 모델 헤드의 과대 편향은 SI-SDR에 공짜, 카운터의 과소 편향은 유료. 따라서 사전등록 주지표 `model_blind − classic_cond`는 21/80 창(26%)에서 관대함 → v1 `score_arm_strict`(여분 출력을 참조에 합산, 공짜 출력 없음)로 `model_blind_strict`를 **보조가 아닌 필수 보고**로 §5 초안에 추가(아래 런).
- 개수 정책은 초안대로 모델 존재 헤드 0.5 유지(변경 근거 없음: 카운터 교체는 val에서 손해).
- **strict 채점 런** (`runs/eval_dml_val_combined_softbd_strict_setA_38000.json`, 같은 80창, model_blind 재현 오차 0.0): `model_blind_strict` 중앙값 **13.78 vs lenient 13.04**, 짝 strict−classic **+9.97 [8.62, 12.14]**(lenient +9.52 [8.49, 12.04]), 승 76/80. 과대계수 21창(26%)에서 strict가 **평균 +1.06 dB 더 높음**(12.59→14.18) — 여분 스템을 참조에 합산하면 SI-SDR이 오른다 = 모델의 과대계수는 환각이 아니라 **한 소스를 두 스템으로 쪼갠 것**. k̂==k 53창은 두 채점이 비트 동일. ⇒ 헤드라인은 채점 관례에 강건(관대함 우려 해소, 오히려 보수적이었음). §5 초안에 `model_blind_strict`를 필수 병기로 추가.
- **커밋**: 코드(`--counter`, strict)·런 4개·문서. **다음 = 변동 없음**: §5 사용자 확정 → test 1회.

## 2026-08-31 19:1x — **G2 test 판독 (1회, 사전등록 §5 확정 7c62a6d → 즉시 실행) = PASS**
- 사용자 "v2 진행" 확인 → §5 센티널 삭제·커밋 → `tools/eval_dml.py --ckpt runs/setA/best.pt --side test --i-mean-test`(oomguard 14 G, 호스트 피크 ~6 GB) 1회. v1 팔은 v1 스크립트가 test에서 새로 실행(`runs/v1arm_test_s0_n80.json`).
- **주지표 +7.23 dB [+4.22, +8.73] → PASS**; strict +7.24 [+4.42, +8.64]; 65/80 승. 자세한 분해는 NUMBERS **V2-G2-TEST-1**.
- 정직한 축소: val +9.5 → test +7.2. k=3에서 +3.51(개수 헤드 k̂ 정확 0.37, 과대계수 19/43) — 분리 자체보다 **개수**가 도메인 시프트에 약함. 결합 팔은 test에서도 각오차 23.1°→4.96°(k=2는 classic과 동일 4.30°, k=3 11.1°).
- ⛔ **test 닫힘.** 재판독·재선택 금지. `tools/eval_dml.py`는 이제 `runs/final_dml_A_TEST.json`이 존재하면 test를 거부한다.
- **다음**: G2 통과 = PLAN §1의 승격 조건 충족 → 논문 트랙(TASLP/ICASSP2028) 골격·학위논문 장 설계. 개수 헤드 개선은 **새 사전등록 + 새 test 분할** 없이는 test에 손대지 않는다.

## 2026-08-31 밤 — 승격 트랙 착수 (G2 test PASS 이후)
- **문서**: `docs/PAPER_TRACK.md`(TASLP 1순위·ICASSP2028 백업, 골격, 부채 A–F, 2차 test 조건) + `docs/THESIS_CHAPTER.md`(학위논문 새 장 설계).
- **개수 헤드 val 레버**(`tools/count_levers_val.py`, V2-COUNT-1): 임계·병합·상한 전부 null/부정. 발견: 과대계수 스템은 10° 안에 안 겹친다(공간 중복 아님) + 상한으로 버리면 strict가 13.78→13.04로 떨어진다(4번째 스템에 실제 에너지) ⇒ 분할은 **시간/스펙트럼** 분할. 후속(학습 쪽, PAPER_TRACK §3-A): 존재 감독에 시간 활동 마스크, 쿼리 간 중복 벌점, kmax 4→3 절제. 검증 부채: 여분 스템의 포락선 겹침 측정(스템 저장 필요).
- 부하: 런 3분, 호스트 피크 ~5 GB, 가드 10 G.

## 2026-08-31 19:17 — B 절제 4런 가동 (`v2-ablate-B.service`, GPU1 직렬)
- `systemd-run --user --unit v2-ablate-B -p MemoryMax=12G -p Nice=15` → `tools/ablate_B.sh`: abl_noang → abl_q4 → abl_l2 → abl_half, 각 40 k 스텝 + 자동 판독(synth 200 + DML val 80). 규칙 `docs/B_ablation_prereg.md`. 커밋 c94edf3.
- 첫 런 실측: **2.21 s/step → 런당 ≈ 24.5 h**(PAPER_TRACK의 "17 h"는 오산; setA도 2.13 s/step = 23.7 h였다) ⇒ **4런 + 판독 ≈ 4.2일**, 완료 예상 **09-04 저녁**. 서비스 메모리 5.4 GB / 캡 12 GB, GPU1 5.6 GB·94 %, 호스트 avail 22.9 GB.
- 재개: `systemctl --user status v2-ablate-B`; 죽었으면 같은 `systemd-run` 명령 재실행(멱등·last.pt 재개). 진행: `tail runs/ablate_B.log`, `tail -1 runs/abl_*/log.jsonl`.
- **20:17 1차 가동 OOM-kill(유닛 내부, 호스트 무사)**: systemd-oomd가 MemoryHigh 11 G 압박에서 유닛 종료, 피크 11.0 GB, step 1600. 원인 = `PrerenderedDataset`이 워커마다 셰드 1.3 GB를 통째로 보유 + 셰드 전환 시 이전·새 셰드 공존(워커당 2.6 GB × 3) + 메인 ~3 GB. **setA/setPIT 동시 학습이 이 패턴이었으니 08-31 낮 호스트 OOM의 유력한 기여자.** 조치: `render/scenes.py::_shard` 이전 셰드 먼저 해제(데이터 불변), 워커 3→2, MemoryHigh 제거·MemoryMax 14 G만. 20:2x 재가동, last.pt(1500)에서 재개.

## 2026-08-31 심야 — D 재공간화 원인 분해 (합성 n=40, GPU0, B 절제와 병행)
- **맥락**: B 절제(`v2-ablate-B.service`)는 step 5300/40k, 2.25 s/step, cgroup anon 3.8 GB(페이지캐시 10.5 GB가 캡 14 G에 닿아 회수만 일어남, `oom_kill 0`) — 정상, 09-04~05 완료 예상. 그 사이 GPU0으로 PAPER_TRACK §3-D를 닫음. 부하: `oomguard -m 8G -H 7G -n 15`, 런 ≈2 분.
- **설계**(`docs/D_respat_prereg.md`, 규칙 선고정): `tools/respat.py --decompose` — V2-RESPAT과 같은 40 장면(seed0 30 000)에 (스템, 궤적) ∈ {모델, 참, v1 고전}의 팔을 추가. 기존 키는 코드 불변으로 재계산되어 V2-RESPAT과 최대차 5e-15(재현 확인).
- **결과**(V2-RESPAT-D, identity): 궤적을 참으로 바꾸면 **+6.82 dB [+4.42, +8.35]**(40/40), 스템을 참으로 바꾸면 **+0.42 [+0.22, +0.74]** ⇒ 재공간화 열세는 **방향 헤드의 궤적 오차** 탓. 참 궤적 위에서 모델 스템(10.24)은 빔 스템(9.71)보다 **+1.43 [+0.53, +2.16]** 좋다. ⚠ **V2-RESPAT의 '스템 위상·잔향 재합성 한계' 해석 철회**(원장에 주석).
- 하이브리드(모델 스템 + 고전 궤적) 5.65: vs model_si +1.34 [−0.11, +3.84](유의 아님), vs 순수 고전 5.42 +0.01. 사후 오라클 짝지음 팔 = 차이 0.00(33/40 동일) → 짝지음 탓 아님; 고전 궤적 자체가 참 스템으로도 8.92(참 궤적 10.24 대비 −1.3 dB (정정 2026-09-01: 오라클 빔 9.71 대비 −0.79 dB; −1.3은 model_si_truetraj 10.24와의 비교였음)) — **재렌더는 5° 궤적 오차에도 민감**하고, 스템 오차와 독립적으로 합산(선형 파워 합 예측 ≈6.5, 실측 5.65).
- swap/orbit도 같은 부호(궤적 +6.47/+3.44, 스템 +0.64/+1.47); swap에서만 하이브리드>고전 +0.66 [+0.20, +1.16].
- **논문 반영**: PAPER_TRACK §2-6(c) 문장 교체, §3-D ✅, §3-C 재공간화 열 확보. **다음**: B 4런 완료 대기(자동 판독) → V2-ABL-* 원장 → 그다음 E(MFTS 외부 비교)·F(실측 확장 + 새 분할 사전등록).

## 2026-09-01 심야 — E 외부 전이 프로브 완료 + F 회수 풀 + v1 정오표 X41/X42 (B 절제 병행)
- **B**: `abl_noang` ~8000/40k, 2.26 s/step, `oom_kill 0` (내 CPU 작업이 겹칠 때 2.46 s/step까지 잠시 느려짐). 비교표 스크립트 `tools/ablate_B_report.py` 준비(PIT 대조 검증).
- **E**: MFTS 실행 불가(가중치 0·모듈 누락) → DeepASA. 가중치 익명 다운로드·엄격 로드, 2080 Ti(sm_75)에서 triton `TRITON_F32_DEFAULT=ieee`로 동작(0.31 s/창). HOA3→사면체 어레이 합성 단위검사 PASS. 규칙 `docs/E_deepasa_prereg.md` 선고정 → V2-EXT-1: model_k 대비 **−8.35 [−9.47, −6.85]**, 기하 벌점 사후 보정 −5.01, beam_classic 대비 −1.24, k_acc 0.68 vs 0.77. 전이 프로브로만 서술.
- **F**: EXPEDITION 저상관 = 1024샘플 드롭아웃 1블록(2-lag 정렬로 10/10 게이트 통과); 기각 dialogue = 45/46/47(+48) 회수 + 65–78 id 회전 라벨 오류 13쌍(ORIGINAL). **새 held-out 풀 ≈ 26–27씬, 전부 학습·판독 미접촉.** pairs 빌더·보정·창 단위 실증 진행 중(`runs/f_*.json`).
- **v1 정오표(본문 무변경)**: X41 보정 id 충돌(dialogue 5 ← expedition 5 gain; X1 불변), X42 train 76 거짓 채택(NaN, 미사용)·test 5/14 무음 컨테이너(제외 재집계 +1.13/+1.33). v1 코드 수정 후 v2에 머지. v2 test 80창엔 씬 5 없음, 학습 오염 없음.
- **다음**: F pairs 파일 → 새 분할 문서 → §5 새 사전등록 초안(사용자 확정 필수); B 완료(09-04~05) → V2-ABL-*.

## 2026-09-01 00:5x — V2-G2-TEST-2: 회수 분할 1회 판독 = PASS (사용자 "이어서 쭉 진행" → §5b 확정 f87c492)
- `eval_dml --pairs recovered --i-mean-test`(oomguard 10G, GPU0) 1회. v1 팔 = `--pairs-file` 경로(사전 검증: val 래퍼 비트 재현). ⛔ 이 풀 닫힘(`runs/final_dml_A_RECOVERED.json` 존재 시 도구 거부).
- **주지표 +6.22 dB [+4.32, +7.98] → PASS**; strict +7.82; 승 63/80; 그룹 분해 dialogue +9.04 / expedition +1.15(비유의, n=7) / 혼합 +5.95; k=3 +4.37(k̂ 0.25). 결합 팔 5.62°. 원장 **V2-G2-TEST-2**.
- 의미: 1차 test(+7.23)와 부호·구조(분리 우위, 개수 약점, 하이브리드 각 회복)가 **완전히 다른 회수 코퍼스**(ORIGINAL N3D 포함)에서 재현 — TASLP 원고의 "일반화" 절 근거.
- 남은 부채: B 절제(진행 중, ~09-02 GPU1 4런), A 레버 2런(B 후 자동 기동). 그다음 = 원고.

## 2026-09-01 12:05 — B→A 상주 체인 (세션 독립)
- 이전 세션의 "B 완료 → 비교표 → A 기동" 루프는 세션 종속이라 세션 종료와 함께 소멸. 대체: `tools/chain_B_then_A.sh` → `systemd-run --user --unit v2-chain-BA`(MemoryMax 14 G, nice 15, GPU1). 동작: `runs/ablate_B.log`에 `ALL_DONE`이 찍힐 때까지 5 분 폴링; 그 전에 `v2-ablate-B` 유닛이 죽으면 같은 명령으로 재기동(최대 3회, 멱등·last.pt 재개); ALL_DONE 후 `tools/ablate_B_report.py`(→ `runs/ablate_B_report.json`, 로그 `runs/ablate_B_report.log`) → `exec tools/ablate_A.sh`(a_q8 → a_wexist3). B와 A는 절대 겹치지 않음(동시 캡 ≤16 G 규칙).
- 시점: `abl_noang` 26 350/40 k(2.25 s/step) → 1런 완료 ≈ 09-01 20:30, abl_q4/abl_l2/abl_half 각 ≈ 25 h → B 완료 ≈ 09-04 저녁, A 2런 ≈ 09-06~07.
- 확인: `systemctl --user status v2-chain-BA v2-ablate-B`, `tail runs/chain_BA.log runs/ablate_B.log`. 죽었으면 `systemd-run --user --unit v2-chain-BA --working-directory=$PWD -p MemoryMax=14G -p MemorySwapMax=0 -p Nice=15 --setenv=ABL_GPU=1 --setenv=WORKERS=2 /usr/bin/bash tools/chain_B_then_A.sh`.
- v1: `~/hoa_derender_icassp2027.pdf` == `paper/main.pdf`(md5 동일, 08-31 18:56). 남은 것 = 사용자 제출(마감 09-16)뿐.

## 2026-09-01 오후 — V2-COUNT-2: 과대계수 여분 스템은 **시간 분할**(검증 부채 상환)
- **부채**: V2-COUNT-1/V2-COMB-4는 "과대계수 = 소스 분할"을 간접 증거(strict 채점이 +1.06 dB, 10° 병합 미발화)로만 지지했다. `tools/count_split_val.py`(탐색적·미사전등록, **val 전용**)로 같은 80창에서 여분 스템의 겹침을 직접 측정. 관대 배정은 `score_arm`과 동일 탐색, 여분의 **파트너** = 합산 시 자기 참조 SI-SDR이 가장 오르는 배정 스템. 대조군 = 서로 다른 참 소스에 배정된 스템쌍 49개.
- **결과**(과대계수 21창 / 여분 23쌍, 중앙값 [부트 CI]): 시간 split 지수 **0.853 [0.518, 0.941]** vs 대조 0.461 → 쌍 에너지의 85 %가 한 쪽이 압도하는 프레임에 있다 = **시간 분할**. 장기 스펙트럼 코사인 **0.955 [0.920, 0.986]** vs 대조 0.290, 주파수 split **0.033** vs 대조 0.913 → **주파수 분할은 반증**(여분은 파트너와 같은 대역). 포락선 Pearson r은 여분 −0.04 / 대조 −0.05로 둘 다 무상관이라 판별력이 없다(split 지수가 판별).
- **환각 아님**: 여분의 참조 귀속 최고 SI-SDR −1.45 dB vs 최저 −19.6, 마진 14.2 [6.6, 23.3] dB, 최고 참조가 파트너의 참조와 같은 비율 **87 %**(20/23). 음수 절대값은 소스의 시간 지지 일부만 담은 **부분 스템**이기 때문.
- **10° 병합이 왜 안 먹었나**(V2-COUNT-1 미해결 질문 해소): 여분–파트너 궤적 거리 66.9°이지만 **파트너 자신의 방향 오차가 이미 34.9°, 여분은 52.4°** — 부분 스템의 방향 헤드가 신뢰 불가라 거리가 벌어진 것이지 다른 소스라서가 아니다. ⇒ 방향 기반 중복 병합은 원리적으로 이 실패에 못 닿는다; 학습 쪽 레버(시간 활동 마스크 존재 감독, 쿼리 간 시간-중복 벌점)가 맞는 방향.
- **정직한 한계**: n = 21창/23쌍으로 작다. strict 합산 이득 +1.36 [−0.12, +2.62] dB는 중앙값 양수·70 % 창 양수이나 **CI가 0을 스친다**. 13 %(3/23)는 파트너가 아닌 다른 참조에 더 잘 붙었다. 지표(split 지수, −30 dB 활성, 90 % 지배)는 사전등록 아님.
- 산출물 `runs/count_split_val.json` + `runs/count_split_val_report.md`(창별 표), 원장 **V2-COUNT-2**, PAPER_TRACK §3-A 부채 문장 갱신. 부하: 런 ~5분, `oomguard -m 8G -H 7G`, GPU0(B 절제는 GPU1에서 무영향).

## 2026-09-01 오후 — TASLP 원고 초안 착수 + 독립 리뷰 1차 상환 (B 절제 병행)
- **맥락**: 끊긴 프로세스 없음(`v2-ablate-B` abl_noang ~27.5k/40k, `v2-chain-BA` 정상). v1은 제출만 남음. B/A 완료(~09-04/07)까지 기다리는 대신 원고를 먼저 쓴다 — B/A 표만 `\todo`.
- **원고**: `paper/main.tex`(IEEEtran journal, 8쪽, 미해결 참조 0, overfull 0), `paper/refs.bib`, `paper/CLAIMS.md`(본문 모든 수치 ↔ NUMBERS id 매핑), Fig 1(창별 Δ, 두 held-out 판독, CI는 런 summary에서) + Fig 2(k̂ 혼동행렬 3판) = `tools/paper_figs.py`(그리기 전 원장값 assert). 부록 A/B = PLAN §5/§5b 영역(원문은 한국어라 pdflatex 불가 → 번역본임을 명시).
- **독립 리뷰**(작성자와 분리된 critic 에이전트, `paper/REVIEW_2026-09-01.md`): 원장 수치 53건 전부 일치; 블로커 3(미사전등록 스윕을 '사전등록'으로 서술 / 초록의 val 재공간화 수치 무표기 / 관련연구 표 'non-synthetic·full corpus' 셀) + 주요 4(9.71−8.92=0.79 dB인데 1.3으로 — PAPER_TRACK/STATUS도 정정 / τ 스윕 끝점 0.68 / 읽기 B 결합 팔 blind·오라클 혼동 / DeepASA 마이크 순서 오라클 선택 미공개) + 경미 다수 → **전부 상환**(커밋 6481441, 해결 원장은 같은 파일 끝).
- **부수 발견(저장 행 재집계, 새 판독 아님)**: 읽기 B(회수 분할)의 **blind 결합 팔은 11.58°**(개수 오라클 5.62°만 원장에 있었음) — k̂ 오류가 짝지음을 깨뜨림. 나아가 **§5b 범위(각도 참조 정의 14레코드만)로 좁히면 n=13**, combined 33.7° [5.6, 65.4] ⇒ 읽기 B에서 하이브리드 각도 회복은 **범위 내 지지 안 됨**; 80창 수치는 §5b가 미정의로 둔 65–78 소스를 포함(그 창에서 고전 4.76°라 배정은 일관돼 보이나 보조 참고). NUMBERS V2-G2-TEST-2 주석. 원고 초록·표 3·§5.3을 이에 맞게 낮춤(2차 상환).
- **남은 원고 TODO**: 표 2 B/A 절제 블록(서비스 완료 후), §6.1 fold-in, 사사. 그다음 2차 독립 리뷰 → (사용자) 지도교수 확인 → TASLP 투고 준비.

## 2026-09-01 13:25 — `v2-ablate-B` systemd-oomd kill(step 28 500) → 로더 페이지캐시 반납 패치 후 재기동
- **증상**: 17 h 정상 후 13:25:59 `Result=oom-kill`, 유닛 피크 = 캡 14.0 G. 호스트는 무사(avail 27 G). 같은 시각 사용자 C++ 빌드(cc1plus) 실행 중.
- **원인**: Ubuntu 기본 `user@.service` drop-in이 `ManagedOOMMemoryPressure=kill`·limit 50 % → oomd는 **사용자 슬라이스 전체의 memory PSI**를 보고 pgscan 최다 하위 cgroup을 죽인다. 이 유닛은 87 GB 셰드 스트림의 페이지캐시가 캡에 붙어 상시 회수(anon 3.8 G + file ~10 G)라 PSI 기여·pgscan 1위 → 사용자 빌드 압력이 얹히자 피해자. 08-31 20:17 1차 kill도 같은 메커니즘(MemoryHigh가 압력을 키움). `ManagedOOMPreference=omit/avoid`는 대신 사용자 프로세스를 죽이므로 **불채택**.
- **조치**: `render/scenes.py::PrerenderedDataset._shard`가 셰드를 메모리로 읽은 직후 `posix_fadvise(DONTNEED)`로 캐시 반납(읽는 바이트 불변, 순수 캐시 힌트). 스모크: 아이템 로드 정상. 13:28 `v2-ablate-B` 재기동(last.pt 28 000 재개, 멱등) + `v2-chain-BA` 재시작(재기동 예산 초기화). 손실 ≈ 500 스텝(20 분).
- **검증(13:31, 재기동 3 분 뒤)**: 유닛 `memory.stat` **file 0.30 GB / anon 3.51 GB, current 3.83 GB, memory.pressure avg10/60/300 = 0** (패치 전 file ≈10 GB·캡 14 G 상시 접촉). 학습 28 550 스텝, 2.24 s/step 유지. ETA 변동 없음(B ≈09-04 저녁, A ≈09-06/07).

## 2026-09-02 오후 — v2도 ICASSP 2027 동시 투고 결정 → 4쪽 축약본 초안 + 독립 리뷰 2회 상환
- 결정(사용자): PAPER_TRACK §1의 "ICASSP2027 불가"는 D/E/F/COUNT-2가 닫히며 소멸 → v1·v2 09-16 동시 제출, TASLP는 확장판 유지.
- `paper/icassp/main.tex`(spconf, 4쪽+refs p5, overfull >5pt 0, 미해결 참조 0) + `CLAIMS.md` + Fig 1(창별 Δ 두 판독). 표 2 절제 블록의 q4/l2/half 행만 `\todo`(F1, B 완료 09-04 후 채움; `abl_noang` 행은 V2-ABL-NOANG으로 원장 등재).
- 리뷰 1차 `REVIEW_2026-09-02a.md`(F2 τ 스윕 행 짝, F3 읽기 B 80창 각도 주석, F4 v1 쪽 동시투고 미공개, F5 통계량/n 차이 미설명 + MINOR 6) → 전부 상환. 리뷰 2차 `REVIEW_2026-09-02b.md`: **v1 수치 불변 PASS**, N1 `\S5b` 참조·N2·N3·v1 G1–G3 상환. 남은 것 = F1뿐.
- v1 변경(F4): 기여 목록에 Disclosure 문장 + `@misc{paik2027v2}`; 지면은 문구 압축으로 지불, 수치·CI·가설 결과 전부 동일(2차 리뷰 검증). `~/hoa_derender_icassp2027.pdf` 갱신(md5 = paper/main.pdf). v2 초안 `~/hoa_derender_v2_icassp2027_DRAFT.pdf`.
- 일정: 09-04 B 완료 → 표 2 채움 → 3차 리뷰(수치만) → 09-08 PDF → 09-16 두 편 제출. A 레버는 4쪽에 불필요(TASLP용).
- 부하: pdflatex만. `v2-ablate-B`(abl_q4 ~30k/40k)·`v2-chain-BA` 무영향.

## 2026-09-02 저녁 — 냉정 감사: v1 추가 실험 없음, v2는 seed 1 재학습 1건 착수 + 문서·위키 정리
- **감사 결론**: v1은 test 3회 판독으로 닫혔고 4쪽이 꽉 차 val 결과를 실을 지면이 없다 → 추가 학습·실험 없음(175 tests pass 재확인). v2의 남은 블로커는 F1(표 2, B 완료 대기)뿐이나 4쪽 §6 L452–455와 TASLP 초안이 **"single training run, no seed sweep"** 을 한계로 자백한다. GPU0이 놀고 있어(B는 GPU1) 09-08 PDF 전에 24.5 h 런 하나가 들어간다.
- **착수**: `docs/S_seed_prereg.md`(규칙 선고정: 보고만, 판정 없음, test 불접촉, 체크포인트 불변) → `tools/seed_check.sh`(ablate_B.sh 파생, 멱등) → `systemd-run --user --unit v2-seed1 -p MemoryMax=8G -p MemorySwapMax=0 -p Nice=15 --setenv=ABL_GPU=0 --setenv=WORKERS=2` 18:18 가동. `runs/setA_seed1/config.json` = setA와 seed만 다름(1). GPU0 5.7 GB. 완료 ≈ **09-03 19:00** + 자동 판독(synth 200 + DML val 80, `--no-combined`) → 원장 **V2-SEED-1**.
- 동시 부하: B(GPU1, anon 3.8 GB) + seed1(GPU0) 두 유닛 ≈ 8 GB / 호스트 31 GB. 사용자 빌드가 겹쳐 oomd가 죽이면 nice 15인 이쪽이 먼저 죽고 `last.pt` 재개(`systemctl --user status v2-seed1`; 재기동은 같은 systemd-run 명령).
- **문서**: `docs/INDEX.md` 신설(단일 입구 + 현재 상태 표), v1 `docs/INDEX.md` 전면 갱신·`00_SCOPE.md`·`PLAN.md` 상태 블록, `PROJECT_INDEX/INDEX.md`에 v2 행, 전역 위키(`~/.omc/wiki`)에 v1/v2/프로그램 페이지 3건.
- **재개**: `systemctl --user status v2-ablate-B v2-chain-BA v2-seed1`; `tail runs/ablate_B.log runs/seed_check.log`. B 진행: abl_q4 ~34k/40k.

## 2026-09-02 18:30 — 철칙: 호스트 OOM 금지(spatial_engine 빌드·테스트와 공존) → 학습 1개 직렬 + 메모리 워치독
- 사용자 지시: spatial_engine이 돌고 있으니 **어떤 경우에도 OOM이 나면 안 된다.** 18:18에 띄운 `v2-seed1`(GPU0)은 B와 동시 2학습이라 **정지**(step 250 `last.pt` 보존, 손실 0).
- 새 순서(전부 `v2-chain-BA` 한 유닛이 직렬로): **B(abl_q4 → l2 → half) → `ablate_B_report.py` → seed-1(`tools/seed_check.sh`) → A(a_q8, a_wexist3)**. 한 시점에 학습 프로세스 1개(≈5 GB). 각 드라이버는 멱등이라 죽으면 chain의 `retry`(5회, 10분 간격)가 `last.pt`에서 재개.
- 캡: `v2-ablate-B`·`v2-chain-BA` MemoryMax **14 G → 9 G**(실측 5.0 GB; 런타임 set-property + 스크립트 반영). 호스트 31 GB 중 v2 몫 ≤9 GB.
- **`v2-memwd`**(`tools/mem_watchdog.sh`, 64 MB, nice −5): 20초마다 MemAvailable < **3000 MB**이면 v2 학습/평가 프로세스만 SIGTERM → 사용자 빌드가 폭주해도 v2가 먼저 물러난다(재개는 chain retry). 로그 `runs/mem_watchdog.log`.
- ETA: B ≈ 09-04 저녁 → seed-1 ≈ 09-05 저녁(판독 포함) → A ≈ 09-07~08. ICASSP 4쪽에 필요한 것은 B(표 2)와 seed-1(§6 문장)까지 → **09-06 표 채움·3차 리뷰, 09-08 PDF** 가능.
- 확인: `systemctl --user status v2-ablate-B v2-chain-BA v2-memwd`; `tail runs/chain_BA.log runs/mem_watchdog.log`. 재기동: STATUS 09-01 12:05의 systemd-run 명령에서 `MemoryMax=9G`.

## 2026-09-02 19:20 — 세션 독립 완주 + 결과 문서 자동화 + 정기 보고
- **`v2-scribe`**(`tools/scribe.sh`, 1 G, nice 10): 10분마다 `runs/progress.txt`(런/스텝/ETA/val/호스트 메모리/워치독) 갱신; 새 `eval_dml_val_<run>_final.json`이 생기면 **`docs/RESULTS_AUTO.md`** 재생성(`ablate_B_report.py --names <완료 런 전부>`, 기준 setA@38k) + 해당 런 JSON/log 경로 한정 `git commit`. 7런(B 4 + seed1 + A 2) 전부 기록되면 종료. 첫 커밋 cb89d0a(abl_noang).
- 사람 몫: `RESULTS_AUTO.md` 표 → `NUMBERS.md` 원장 등재(V2-ABL-Q4/L2/HALF, V2-SEED-1, V2-A-*) → 4쪽 표 2·§6 문장. scribe는 원장을 건드리지 않는다.
- 세션 쪽(세션 살아 있을 때만): 15분 cron 보고 + 로그 Monitor. 세션이 죽어도 유닛 4개(`v2-ablate-B`, `v2-chain-BA`, `v2-memwd`, `v2-scribe`)는 계속 간다.
- **재개(새 세션)**: `cat runs/progress.txt` → `docs/RESULTS_AUTO.md` → `systemctl --user list-units 'v2-*'`. 죽은 유닛 재기동 명령은 09-01 12:05·09-02 18:30 절(MemoryMax=9G).

## 2026-09-04 12:40–13:10 — B 절제 4런 완료 → 표 2 채움(F1 해소) + seed-1 스킵 사고 복구
- **B 완료 12:38**: `runs/ablate_B_report.json`, scribe 커밋 3건(q4 8b2e81b, l2 c2f4719, half). 원장 **V2-ABL-Q4 / L2 / HALF** 등재(`tools/table2_rows.py` 초안 → 문장 보강). 요지: l2만 유의한 손실(−1.87), q4·half는 setA와 구분 안 됨, 여유 슬롯 제거해도 과대계수 19/43로 안 줄어듦(시간 분할과 일치), 절제 4종 전부 k_acc 0.45–0.55 < full 0.66.
- **4쪽 원고**: 표 2 `\todo` → 3행 + 절제 문단 3줄; 넘친 5줄은 §6 seed 문장·§7 결론 압축으로 흡수. **4쪽 본문 + 참고문헌만 p5, 미해결 참조 0, overfull 2(2.4/1.5 pt, 기존)**. CLAIMS §A 4행 추가, §C "open todo 없음". `~/hoa_derender_v2_icassp2027_DRAFT.pdf` 갱신. **F1 닫힘.**
- **사고**: chain이 seed-1 단계에서 학습을 **건너뛰고** 평가 실패 → A(a_q8)로 넘어감. 원인 = 드라이버 `done_step` 파싱: `set -o pipefail` 아래서 val 줄이 없는 log.jsonl(seed-1은 09-02 step 250까지 train 줄만)에 대해 python `0` + `|| echo 0`이 겹쳐 `"0\n0"` → `[ -lt ]` 정수 비교 실패 → else 분기("already at") → 스킵. B 런들은 log.jsonl이 없는 상태에서 시작해 우연히 피해감. **수정**: 세 드라이버(`seed_check.sh`, `ablate_A.sh`, `ablate_B.sh`) 모두 `| head -1` + 기본값. `v2-chain-BA` 정지(a_q8 수 분 손실), 새 유닛 **`v2-chain-SA`**(`tools/chain_seed_then_A.sh`: seed-1 → A, retry 5회, 9G, GPU1) 12:40 가동, seed-1 학습 정상 시작(`resume from 0`). 학습 프로세스 1개 확인.
- ETA: seed-1 ≈ 09-05 13:30 + 판독 → V2-SEED-1 → §6 문장 갱신 → 3차 수치 리뷰 → PDF. A는 그 뒤(~09-07).

## 2026-09-07 14:50–15:10 — 재개 점검(끊긴 것 없음) + seed-1·a_q8 원장 등재 + §6 문장 교체
- **상태**: 유닛 3개(`v2-chain-SA`·`v2-memwd`·`v2-scribe`) 전부 running, 워치독 hits 0, 호스트 avail 25 GB. 학습 완료: B 4런, `setA_seed1`(09-05 13:59 판독), `a_q8`(09-06 15:40 판독). 진행: **`a_wexist3` 36700/40k, 2.23 s/step, 학습 종료 ≈ 09-07 16:52 + 자동 판독 → scribe 커밋(7런 완료 시 종료)**. 학습 프로세스 1개(메인+워커 2), GPU1 5.6 GB. v1: `paper/main.pdf` md5 == `~/hoa_derender_icassp2027.pdf`(4f6a7656), 제출만 남음; 미커밋이던 X41 재생성 보정 파일(`group` 키만 추가) 커밋 0c1cf5d.
- **V2-SEED-1**(규칙 `S_seed_prereg.md`, 보고만): seed 1 val +5.28 [+4.32, +8.72] vs classic(seed 0 +9.52); **창별 짝 seed1−seed0 −2.06 [−3.53, −0.89]**, k_acc 0.41(0.66), 합성 model_k 6.41(8.30). 두 seed 모두 고전 대비 유의 우세이나 seed 분산 ≈2 dB. 헤드라인·체크포인트 불변.
- **V2-A-Q8**: setA 대비 −0.07 [−0.32, +0.32] 구분 안 됨; 과대계수 19/43 → 슬롯 4/6/8 = 19/14/19 비단조 → 슬롯 수는 과대계수를 조절하지 않음. TASLP용(4쪽 미수록).
- **4쪽 원고(7f73382)**: §6 "single training run, no seed sweep" → 측정 문장(+5.28, −2.06, k_acc 0.41, "seed variance about 2 dB") + 표 2 "second seed, full model" 행. 넘친 4줄은 §6 문구 압축(수치 불변)으로 흡수 → 4쪽 본문 + refs p5, undefined 0, overfull 2(기존). CLAIMS §A 행 + §C.
- **진행 중**: 3차 독립 수치 리뷰(에이전트 review3 → `paper/icassp/REVIEW_2026-09-07.md`) → 상환 → `~/hoa_derender_v2_icassp2027_DRAFT.pdf` 갱신. a_wexist3 판독 후 V2-A-WEXIST3 원장 등재(TASLP). 세션: 15분 cron 보고 + 로그 Monitor 가동.

## 2026-09-07 16:58 — a_wexist3 판독 → 7런 전부 완료, chain SA ALL_DONE
- **V2-A-WEXIST3**: setA 대비 −0.87 [−1.27, −0.03](경계 유의) 대신 **k_acc 0.68 / k=3 정확도 0.63 / 과대계수 12/43**(full 0.66/0.53/14/43) — 7런 중 개수 헤드가 full을 넘는 유일한 런. 존재 감독 강화 = 개수↔분리 트레이드오프. TASLP §(A 레버)용, ICASSP 4쪽 미수록·헤드라인 불변.
- 유닛: `v2-chain-SA` 정상 종료(ALL_DONE), `v2-scribe`는 a_wexist3 기록 후 스스로 종료 예정, `v2-memwd`는 학습 프로세스가 없으므로 정지해도 무해(다음 학습 때 재기동). **재기동할 유닛 없음.** GPU1 해방.
- 남은 것: TASLP 원고에 V2-A-Q8/WEXIST3 반영(지도교수 확인 후), 09-16 v1·v2 ICASSP 제출(사용자).

## 2026-09-07 18:30–19:00 — uPIT 선택 진단(V2-PIT-SEL) + 체인 R 3런 착수
- **V2-PIT-SEL (진단, val 전용·미사전등록)**: uPIT 절제의 DML val 2.73 dB는 **분리 실패가 아니라 선택 실패**. 새 팔 `model_oracle_sel`(N_q 쿼리 중 참조 SI-SDR 최대인 k-부분집합, 단사, v1 `score_arm` 채점) = **15.12 dB**, 고전 대비 짝 median **+10.70 [+9.05, +11.88]**(79/80 승); 상위-k 선택으로 잃는 양 **+11.53 [+6.84, +13.06]**, 상위-k==오라클 일치율 **8.75 %**. full(setA)은 선택 손실 **0.00 [0.00, 0.00]**, 일치율 76.3 %. 합성 n=200도 같은 방향(setPIT 3.04→9.33 / setA 8.30→8.52). 두 `model_k`는 저장값(V2-PIT 2.73·3.04, V2-G2 13.33, V2-G2a 8.30) 재현. ⇒ 원고에서 V2-PIT는 "**개수/선택**을 잃는다"로 좁혀 인용(스템은 고전을 10 dB 이김). 상세 `docs/PIT_SELECTION_DIAG.md`, 도구 `tools/eval_oracle_sel.py`(test 경로 없음), 결과 `runs/oracle_sel_{setPIT,setA}.json`·`runs/oracle_sel_synth_{setPIT,setA}.json`. 모든 추론은 `oomguard -m 10G -H 9G -n 15` 아래에서 실행.
- **체인 R 착수(18:44, TASLP용)**: `tools/chain_R.sh` = `pit_q4`(`--cost pit --n-queries 4`) → `libri_only`(`--train-split train100 --data-dir ''`) → `slot_fixed`(`--cost fixed`, DeepASA식 순서 슬롯·Hungarian 없음). 런마다 synth·DML val·**oracle-sel** 자동 판독. 유닛 `v2-chain-R`(GPU1, MemoryMax 9G·swap 0·Nice 15·WORKERS=2) + `v2-progress-R`(5분 heartbeat, git 없음) + `v2-memwd`. ETA ≈ 26 h/런, 전체 ≈ 09-11.
- **OOM 게이트 확인(19:00)**: 학습 프로세스 **1개**(메인+워커 2 = pid 3개), `MemoryMax=9G`/`MemorySwapMax=0`, 현재 사용 3.6 GB, 호스트 available **21 GB**, 워치독 running·hits 0, workers 2. 
- **코드 변경(미커밋)**: `v2model/setnet.py` `set_loss`에 `cost_kind="fixed"` 분기(참 소스를 dry 에너지 내림차순 정렬 → 소스 i를 쿼리 i에, 나머지 존재 0), `v2model/train.py --cost` 선택지 추가, `tests/test_setnet.py` 테스트 2개(8/8 통과), `tools/eval_synth.py`에 `model_oracle_sel`·`sel_match` 키 추가(가산만). **full/pit 손실은 변경 전 코드와 비트 동일** 확인.
- **남은 것**: 09-11 체인 종료 후 `runs/eval_dml_val_{run}_final.json` + `runs/oracle_sel_{run}.json` 판독 → 원장 V2-R-PITQ4 / V2-R-LIBRI / V2-R-SLOTFIXED. `libri_only`는 디스크 여유 70 GB < 프리렌더 92 GB 때문에 **on-the-fly**(2.38 vs 2.25 s/step, 매 스텝 새 장면 = 장면 다양성 유리 → 손해 시 보수적) — 판독 때 교란으로 명시. ⛔ test 재판독 금지, `runs/setA/best.pt` 불변, 커밋은 사람이.

## 2026-09-08 — GPT 냉정 리뷰 상환 + order-matched 대조 + 문서 정리
- **GPT 리뷰(2/5, `paper/icassp/gpt_v2.md`) 상환**(9da7762, 1b17d99, 7ec88e3): 문구 8건(초록 각도 범위 한정, 표 2 배포/오라클 라벨, split 명명 통일, 백분율 분모, 0.54 s 의미, "lower bounds" 수사 삭제, uPIT 결론 "buys selection, not separation", 초록 "The gain survives oracle trajectories"). NOT-REDEEMABLE 3건은 이유와 함께 원장에 기록(제목 완화 = 저자 결정, 사전등록 산출물 공개 = 본문이 약속한 적 없음, seed 추가 = 학습 필요).
- **V2-ORDER3**(20844f4, GPT M2를 실험으로 상환): 같은 80 튜닝창에서 v1 체인을 `--degrade order=3`로 재실행. 고전 팔 4.41 → 2.59 dB, 모델 짝 마진 +9.52 → +10.84 [+9.54, +13.07](78/80), 각오차 5.04° → 4.64°. ⇒ 차수를 모델에 맞추면 고전 팔이 더 내려가므로 **order-5 베이스라인이 모델에 불리한 쪽의 비교**였다. 분리기 재학습 없음, val 전용·탐색적, **test 판독 0**. 도구 `tools/compare_order3.py`(창 결합 drift 0.0 dB), `tools/read_chain_R.py`.
- **문서**: `docs/REVIEW_STATUS.md` 신설 — 6라운드(09-01 TASLP / 09-02a / 09-02b / 09-07 수치 전수 / 09-07b 냉정 / 09-08 GPT) 전 지적의 상태 표 + 마감 전 하지 않는 것 + 다음 리뷰어에게 붙여 넣을 영어 문단. `docs/INDEX.md` §0·§5 갱신, `docs/RESUME.md` §7(오늘 상태 + 체인 R 등재 절차 + 재개 프롬프트).
- **화자 disjointness**: 검증 불가로 확정. 전달받은 코퍼스 문서 어디에도 화자 신원 라벨이 없다(`F_split_v2test.md`는 씬·콘텐츠 단위만 확인). 본문은 "미검증"이라고 그대로 적는다 — 지어내지 않는다.
- **돌아가는 것**: `v2-chain-R`(GPU1) `pit_q4` 35 350/40 000, ETA 19:44 → `libri_only` → `slot_fixed`, 전체 ≈09-11. TASLP용, ICASSP 4쪽 미수록. 학습 1개·9G 캡·워치독 유지.
- **원고 상태**: 완료. 남은 것 = 09-16 제출(사용자).
- **2026-09-08 저녁, V2-R-PIT_Q4 등재 + 본문 반영**: 체인 R 1/3 `pit_q4`(학습 fixed-slot uPIT, k_max=4 슬롯) 완료. 튜닝 n=80에서 model_blind 13.60 / classic 대비 +10.07 [+6.03, +11.48], setA 대비 blind −0.43 [−0.93, +0.57](구분 안 됨), k_acc 0.39(setA 0.66), 과대계수 52.5 %. ⇒ 리뷰 M4 "학습 베이스라인 부재" 상환: 세트 비용이 사는 것은 개수/선택이라는 읽기가 이제 **오라클이 아니라 배포 가능한 학습 팔**로 뒷받침된다. ICASSP 원고 §4·§5·표 2 반영(5쪽·overfull 0·5쪽=참고문헌만 유지, 다른 문장 압축으로 자리 확보, 수치 삭제 0). 남은 체인 R: `libri_only` 09-08 19:53부터 학습 중 → `slot_fixed`.

## 2026-09-09 (밤) — chain R `libri_only` 등재
- `V2-R-LIBRI_ONLY` 원장 등재(49c0a84) 후 원고 반영: §5 두 문장 + 표 2 행 "no corpus stems", §4 talker 절에 대조 포인터.
- DML val n=80: model_blind 9.53, classic 대비 +6.36 [+5.02,+8.28], setA 대비 −1.49 [−3.57,−0.44], k acc 0.55, 각오차 17.5°.
- 5쪽·overfull 0 유지(문구 무손실 압축으로 지불, 수치 MISSING none). 리뷰 M1 = **부분 상환**(화자 disjointness 검증 아님).
- 다음: `slot_fixed` 학습 중, ETA 09-10 22시.

## 2026-09-10 (밤) — chain R `slot_fixed` 등재, 체인 R 닫힘
- `V2-R-SLOT_FIXED` 원장 등재(f226c7f) 후 원고 반영: §5 두 문장 + 표 2 행 "ordered slots", §1 기여 문장·§7 결론을 양방향 분해로 조정.
- DML val n=80: model_blind 4.77, classic 대비 +1.80 [+0.20,+4.39], setA 대비 −6.87 [−8.82,−5.42], 각오차 52.7°(+32.4°), k acc 0.49.
- 읽기: 매칭이 분리·방향을, 존재 항이 개수를 산다(pit_q4와 짝). 리뷰 M4 **상환 완료**.
- 5쪽·overfull 0·초록 147단어 유지(§4 baseline 문장의 §1 중복 서술 제거 등 무손실 압축으로 지불, 수치 MISSING none).
- chain R 3/3 완료. 남은 것 = arXiv id 반영·저자 통독·09-16 제출.
