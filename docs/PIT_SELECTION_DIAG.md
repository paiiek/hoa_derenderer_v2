# uPIT 절제의 2.73 dB는 분리 실패인가, 선택 실패인가 (2026-09-07)

**판정: 선택 실패.** uPIT 런(`runs/setPIT`)의 스템은 좋다 — 참조로 고른 최적 k-부분집합은
DML val에서 **15.12 dB**(고전 4.41 대비 짝 median **+10.70 [+9.05, +11.88]**, 80창 중 79창 승).
존재 헤드가 그 스템을 고르지 못할 뿐이다: 상위-k 선택은 **2.73 dB**로 떨어지고,
선택으로 잃는 양이 **11.53 dB [+6.84, +13.06]**, 상위-k가 오라클 부분집합과 일치하는 창은 **8.75 %**.

full(Hungarian) 런에는 그런 손실이 없다. `runs/setA`에서 오라클 선택과 상위-k의
짝 median 차이는 **0.00 dB [0.00, 0.00]**, 일치율 **76.3 %** — 존재 랭킹이 사실상 최적이다.

## 무엇을 쟀나
`tools/eval_oracle_sel.py`. `tools/eval_dml.py`의 val 루프를 그대로 재현하고(같은 v1 팔 JSON
`runs/v1arm_val_s0_n80.json`, 같은 scene id·offset·equal-RMS 정책·loader, `--side val --n 80
--k 2 3 --seed 0`) 팔 하나만 더한다.

| 팔 | 정의 |
|---|---|
| `model_k` | 존재 확률 상위 k 쿼리 (eval_dml의 헤드라인 팔; 저장값과 일치해야 함) |
| `model_oracle_sel` | N_q 쿼리 중 **참조 SI-SDR이 최대인 k-부분집합**(uPIT식 선택 오라클). 부분집합이라 단사, v1 `score_arm`으로 채점 |

`model_k`는 두 체크포인트 모두 저장된 수치를 재현한다(setPIT 2.73 = V2-PIT, setA 13.33 = V2-G2).
`model_oracle_sel`은 참조를 보고 고르므로 **상한**이지 성능이 아니다 — 창마다
C(6,k) 후보 중 최대를 취하는 낙관 편향이 들어 있다. 두 런에 같은 편향이 걸리므로 비교는 유효하다.

## 수치 (DML val n=80, `--k 2 3 --seed 0`)

| | setPIT (uPIT, @36k) | setA (full, @38k) |
|---|---|---|
| classic_cond 중앙값 | 4.41 | 4.41 |
| model_k | **2.73** | **13.33** |
| model_oracle_sel | **15.12** | **13.47** |
| 짝 median oracle_sel − model_k | **+11.53 [+6.84, +13.06]** | **0.00 [0.00, 0.00]** |
| 짝 median oracle_sel − classic | +10.70 [+9.05, +11.88] | +9.60 [+8.69, +12.14] |
| 짝 median model_k − classic | −0.90 [−3.18, +1.89] | +9.48 [+8.43, +12.04] |
| 상위-k == 오라클 부분집합 | **8.75 %** | **76.25 %** |
| k=2 (n=37) model_k / oracle | 2.87 / 17.27 | 15.05 / 15.56 |
| k=3 (n=43) model_k / oracle | 1.95 / 13.78 | 12.59 / 12.70 |
| oracle_sel > classic 창 | 79/80 | 77/80 |
| 각오차 model_k_deg / oracle_sel_deg | 27.7° / 13.1° | 20.9° / 22.0° |

합성 val n=200(`tools/eval_synth.py`에 같은 팔을 추가, `model_oracle_sel`·`sel_match`):
setPIT model_k **3.04** → oracle_sel **9.33**(짝 median 차 **+4.93**, 일치율 25.5 %, k_acc 0.16);
setA model_k **8.30** → oracle_sel **8.52**(짝 median 차 **0.00**, 일치율 **79.5 %**, k_acc 0.78).
두 model_k 모두 저장값(V2-PIT 3.04, V2-G2a 8.30)을 그대로 재현 — DML과 같은 방향, 같은 크기 순서.

## 읽는 법
- V2-PIT 행의 결론("Hungarian 세트 손실이 개수 헤드를 살리고 uPIT는 잃는다")은 **유지되되
  더 좁게** 읽어야 한다. uPIT가 잃는 것은 **분리가 아니라 존재 헤드의 랭킹**이다. 학습 로그의
  matched-stem val SI-SDR 9.7 dB, qdiv_db −10(쿼리 붕괴 없음)과도 일관된다.
- uPIT 비용에는 존재 로그확률 항이 없어(`set_loss`의 `cost_kind="pit"`) 어떤 쿼리가 소스를
  받을지가 스텝마다 자유롭게 바뀐다. 존재 라벨이 그만큼 불안정해지고, 랭킹은 학습되지 않는다.
  full 비용은 `-logsigmoid(exist)`를 매칭에 넣어 같은 쿼리가 계속 같은 역할을 맡게 한다.
- 따라서 "세트 손실이 필요하다"는 주장의 근거는 **분리 품질이 아니라 개수/선택**이다.
  원고에서 V2-PIT를 인용할 때 이 구분을 지켜야 한다(스템 자체는 고전 팔을 10 dB 이긴다).
- 한계: val 전용, n=80, 사전등록 아님(진단). 오라클 팔은 참조를 쓰므로 배포 가능한 수치가 아니다.

## 산출물
- `tools/eval_oracle_sel.py` (val 전용, test 경로 없음)
- `runs/oracle_sel_setPIT.json`, `runs/oracle_sel_setA.json` (+ `.log`)
- `runs/oracle_sel_synth_setPIT.json`, `runs/oracle_sel_synth_setA.json`
- 원장 행: `docs/NUMBERS.md` **V2-PIT-SEL**
