# V2-ORDER5 결과 판독 (2026-09-13)

대상: `runs/order5/best.pt` @ step 40000 (학습 종료 09-13 05:50, `runs/order5_after.log`).
읽은 파일: `docs/ORDER5_launch_2026-09-11.md`, `runs/order5_after.log`, `runs/order5_summary.txt`,
`runs/order5_vs_setA.txt`, `runs/chain_R_order5_report.json`, `runs/eval_dml_val_order5_final.json`,
`runs/eval_synth_order5_final.json`, `runs/oracle_sel_order5.json`, `runs/order5/log.jsonl`,
`docs/NUMBERS.md`, `paper/icassp/main.tex`.

**실패·누락 없음.** `runs/order5_after.log` 마지막 줄 기준 `eval synth ok` / `eval dml ok` /
`eval oracle_sel ok` / `summaries written (fail=0)`, `runs/order5_summary.txt`의 `MISSING: none`.
세 리더 JSON 모두 존재하고 `step: 40000`으로 일치한다. **val 전용, test 판독 0.**

---

## 1. 요약

- **입력 차수를 5로 올려 재학습해도 고전 사슬 대비 이득은 실질적으로 그대로다**: DML val n=80에서
  `model_blind` 중앙값 **12.99 dB**, 짝 median `model_blind − classic` **+8.83 [+7.88, +10.54]**
  (order-3 setA는 13.04 / +9.52).
- setA 대비 짝 차이는 **−0.53 [−1.04, −0.04] dB**로 CI가 0을 살짝 벗어나 `differs` 판정이 붙지만,
  크기가 **seed 분산 2.06 dB보다 훨씬 작다** — 해석 규칙상 ~2 dB 미만은 방향을 읽지 않는다.
- 개수 헤드는 **k_acc 0.6625로 setA(0.66)와 같고**, k=3 정확도는 오히려 0.60(setA 0.53)으로 높다.
  각오차는 21.4°로 setA 대비 **+1.59° [+0.61, +2.29]** 악화(유의).
- 합성 val에서는 order-5가 약간 **우세**하다(`model_k` 8.89 vs 8.30, k_acc 0.825 vs 0.78).
- ⇒ 리뷰어의 "베이스라인은 order 5, 모델은 order 3" 지적에 대해, 이제 **재학습 팔로도 답할 수 있다**:
  차수 불일치는 결론을 만들어내지 않는다. 다만 온더플라이 렌더 교란이 섞여 있어 −0.53 dB를
  "order 5가 손해"로 읽어서는 안 된다.

---

## 2. 설정과 setA로부터의 편차

`docs/ORDER5_launch_2026-09-11.md` 기준.

| 항목 | V2-ORDER5 | setA |
|---|---|---|
| 입력 차수 | **order 5 = 36채널**(DML 렌더 36채널 전부) | order 3 = 16채널(ACN 0–15 절단) |
| cfg / 쿼리 / w_ang / seed / 스텝 | A / 6 / 2.0 / 0 / 40000 | 동일 |
| 스템 분할 | `train100,dml_train` (동일) | 동일 |
| 장면 소스 | **온더플라이 렌더**(`--data-dir ''`) | 고정 36k 프리렌더 세트 |
| DataLoader workers | **12** (2는 8.7 s/step로 데이터 기아) | 2 |
| best step | **40000** | 38000 |

강제된 편차는 둘뿐이다. (a) `data/train_render` 샤드가 order 3이라 order-5 학습은 프리렌더를 쓸 수
없어 매 스텝 새 장면을 렌더한다 — 이는 chain-R `libri_only` 팔과 **같은 교란**이며, 장면 다양성
면에서는 오히려 유리한 쪽이다. (b) 워커 수는 스루풋 조정이고 장면 분포·모델 플래그를 바꾸지 않는다.
런치 문서는 order-3 동일성 검사(`runs/setA/best.pt`로 eval_synth 전후 diff 공백)와
`test_order5_model_shapes` 유닛 통과도 기록한다.

학습 마지막 val 로그(`runs/order5/log.jsonl` 마지막 줄, step 40000):
`si_sdr 9.652`, `ang_deg 26.91`, `k_acc 0.844`, `exist_bce 0.0874`, `qdiv_db −1.271`.

---

## 3. 결과

### 3.1 DML val n=80 (v1 팔 `runs/v1arm_val_s0_n80.json`)

`runs/eval_dml_val_order5_final.json`, `runs/order5_summary.txt`, `runs/order5_vs_setA.txt`,
`runs/chain_R_order5_report.json`.

| 지표 | V2-ORDER5 @40000 | setA @38000 (참고) |
|---|---|---|
| `model_blind` 중앙값 | **12.99** | 13.04 |
| `model_k` 중앙값 | **12.99** | 13.33 |
| `model_blind_strict` 중앙값 | **12.99** | 13.78 |
| `classic_cond` / `oracle_ref` 중앙값 | 4.41 / 5.30 | 4.41 / 5.30 (같은 v1 팔) |
| 짝 median `model_blind − classic` | **+8.83 [+7.88, +10.54]** | +9.52 [+8.49, +12.04] |
| 짝 median `model_k − classic` | **+8.83 [+7.28, +10.54]** | +9.48 [+8.43, +12.04] |
| 짝 median `strict − classic` | **+8.91 [+7.96, +10.54]** | +9.97 [+8.62, +12.14] |
| 짝 median `strict − blind` | **0.00 [0.00, 0.00]** | — |
| 짝 median vs setA (`model_blind`) | **−0.53 [−1.04, −0.04]** → `differs` | — |
| 짝 median vs setA (`model_k`) | **−0.58 [−1.05, −0.17]** | — |
| 짝 median vs setA (strict) | **−0.58 [−1.04, +0.04]** (구분 안 됨) | — |
| k_acc | **0.6625** | 0.66 |
| k=3 (n=43) 정확도 / 과대계수 | **0.605 / 13창** | 0.53 / 14창 |
| k=2 (n=37) 정확도 / 과대계수 | **0.730 / 8창** | — |
| 과대계수 비율(80창) | **26.25 %** (21창) | 27.5 % |
| 각오차 `model_blind_deg` | **21.4°** | 20.2°(`order5_vs_setA.txt` 표기) |
| 각오차 `model_k_deg` | **23.2°** | — |
| 짝 median 각오차 vs setA | **+1.59° [+0.61, +2.29]** (악화, 유의) | — |
| 짝 median 각오차 `model_k − classic` | +14.82° [+13.30, +16.97] | — |

메모: strict가 blind와 짝 차이 0.00인 것은 이 런에서 과대계수 스템의 여분 에너지가 합산돼도
중앙값을 움직이지 않았다는 뜻이며, setA에서 strict가 +0.74 dB 더 높았던 것과 대비된다.
setA 각오차는 `order5_vs_setA.txt`가 20.2°로, NUMBERS V2-G2 행은 20.9°로 적는다(두 값의 출처가
다르므로 비교는 `order5_vs_setA.txt`가 계산한 **짝** 차이 +1.59°로만 인용할 것).

### 3.2 합성 val n=200 (`runs/eval_synth_order5_final.json`)

| 팔 | 중앙값 | setA (V2-G2a) |
|---|---|---|
| `model_blind` | **9.05** | 8.25 |
| `model_k` | **8.89** | 8.30 |
| `beam_oracle` (오라클 궤적 빔) | 8.46 | 5.45 |
| `beam_classic` | 5.30 | 3.65 |
| omni 채널 (`mixW`) | −3.53 | −3.56 |
| `model_oracle_sel` | 9.18 | 8.52 |
| k_acc | **0.825** | 0.78 |
| `model_k_deg` / `model_blind_deg` | 24.29° / 23.37° | 23.6° / — |
| `classic_deg` | 5.37° | 6.6° |
| `combined_deg` / `combined_k_deg` | 5.89° / 5.59° | — |
| 짝 평균 `model_k − classic` | +1.91 [+1.10, +2.71] | — |

k별 `model_k`: k=1 14.26 / k=2 8.42 / k=3 9.32 / k=4 4.47 (setA 14.1/9.2/9.3/3.9).
⚠ **합성 val의 고전·빔 팔도 order 5로 렌더·판독된다**(`tools/eval_synth.py`가 체크포인트 차수를
`beam_readout`·`classic_tracks`에도 적용). 즉 `beam_oracle` 5.45→8.46, `beam_classic` 3.65→5.30
상승은 모델 개선이 아니라 **베이스라인 팔의 입력 차수가 올라간 결과**다. 합성 val의 setA 대비
모델 우위는 이 이동과 함께만 인용해야 한다.

### 3.3 선택 오라클 (`runs/oracle_sel_order5.json`, DML val n=80)

| 지표 | 값 |
|---|---|
| `model_k` → `model_oracle_sel` 중앙값 | 12.99 → **13.16** |
| 짝 median `oracle_sel − model_k` | **0.00 [0.00, 0.00]** |
| 짝 median `oracle_sel − classic` | +8.99 [+8.24, +10.78] |
| 상위-k == 오라클 부분집합 일치율 | **72.5 %** |
| `model_k_deg` / `model_oracle_sel_deg` 중앙값 | 23.23° / 23.23° |

합성 val의 일치율은 0.695. setA(76.3 %, 짝 0.00)와 같은 그림이다 — **선택은 문제가 아니다.**

---

## 4. 해석

**(a) order-5 입력이 고전 대비 갭을 바꾸는가 — 아니다.**
짝 이득은 +9.52 → **+8.83 dB**로, CI가 크게 겹친다(order5 [+7.88, +10.54] vs setA [+8.49, +12.04]).
setA와의 직접 짝 비교 −0.53 [−1.04, −0.04]는 형식적으로 `differs`지만, 두 가지 이유로 **방향을
읽지 않는다**:

1. **seed 분산.** V2-SEED-1은 같은 설정에서 seed만 바꿨을 때 창별 짝 차이가 **−2.06 [−3.53, −0.89] dB**
   임을 보였다. 0.53 dB는 그 폭의 1/4이다. 이 문서의 규칙(그리고 V2-FINAL-NOTES (b)의 개수 0.15
   유보선과 같은 정신)에 따라 **~2 dB 미만의 단일-seed 차이는 실질 차이로 해석하지 않는다.**
   V2-ORDER5의 seed는 1개뿐이므로 −0.53 dB에 원인을 붙일 근거가 없다.
2. **온더플라이 렌더 교란.** order-5 학습은 프리렌더를 쓸 수 없어 매 스텝 새 장면을 렌더한다.
   이는 V2-R-LIBRI_ONLY와 **같은 종류의 교란**이며, 그 행이 기록한 대로 장면 다양성 면에서는
   팔에 **유리한** 쪽이다. 즉 관측된 −0.53 dB는 차수와 렌더 방식이 뒤섞인 값이고, 차수 효과만
   떼어낸 값이 아니다. 반대로 만약 이득이 나왔더라도 렌더 다양성 덕일 수 있어 똑같이 못 읽는다.

**(b) 다른 축은 어떤가.** 개수 헤드는 **나빠지지 않았고**(k_acc 0.66 → 0.6625, k=3 0.53 → 0.60,
과대계수 27.5 % → 26.25 %), 합성 val 개수는 0.78 → 0.825로 올랐다. 유일하게 방향이 분명한 손실은
**각오차 +1.59° [+0.61, +2.29]** 다(21.4° vs 20.2°). 이것도 절대량이 작고 모델 각오차는 어차피 고전
팔(5.0°)의 4배라 결론(방향은 고전이 이기고 하이브리드로 회복한다)을 바꾸지 않는다.
선택 오라클은 setA와 동일하게 **짝 0.00** — 상위-k 랭킹이 최적 부분집합과 실질 동치.

**(c) 리뷰어 지적 "베이스라인은 order 5, 모델은 order 3"에 대해.**
이제 양방향 대조가 다 있다.
- **V2-ORDER3**(베이스라인을 모델에 맞춰 내림): 고전 4.41 → 2.59 dB, 짝 이득 +9.52 → **+10.84**.
  즉 order-5 베이스라인은 모델에 **불리한** 쪽의 비교였다.
- **V2-ORDER5**(모델을 베이스라인에 맞춰 올림): 짝 이득 +9.52 → **+8.83**, setA와의 차이는
  seed 폭 미만.

두 팔이 갭을 반대 방향으로 흔들지만 **둘 다 결론을 뒤집지 못한다**. 차수 불일치는 헤드라인의
원인이 아니다. 가장 정직한 서술은 "모델에 36채널을 다 줘도 고전 대비 이득은 같은 크기로 남는다"
이고, "order 5가 order 3보다 좋다/나쁘다"는 이 데이터로 **주장할 수 없다**(단일 seed + 렌더 교란).

---

## 5. 원고 반영 제안

> 아래는 초안일 뿐이며, 이 세션에서 `paper/`·`docs/NUMBERS.md`는 **수정하지 않았다.**

### 5.1 `docs/NUMBERS.md` 새 행 초안 (V2-R-LIBRI_ONLY와 같은 문체)

```markdown
| **V2-ORDER5** | **입력 차수 정합 재학습**(`order5`, `--order 5 --data-dir ''` = 36채널 입력,
**온더플라이 렌더**(order-5 프리렌더 샤드 없음 → 매 스텝 새 장면; libri_only와 같은 교란, 장면
다양성 면에서는 유리), workers 12(스루풋만, 분포 불변); 그 외 cfg A·6쿼리·w_ang 2.0·seed 0·40k
스텝 동일, best.pt@40000; 리뷰 M2 "베이스라인 order 5, 모델 order 3" 상환의 재학습 축,
탐색적·미사전등록·**val 전용**, test 판독 0). **DML val n=80**(v1 팔 `runs/v1arm_val_s0_n80.json`):
model_blind **12.99** / strict 12.99 / model_k 12.99 vs classic 4.41; 짝 median blind−classic
**+8.83 [+7.88, +10.54]**, strict−classic +8.91 [+7.96, +10.54], model_k−classic +8.83 [+7.28, +10.54];
strict−blind 0.00 [0.00, 0.00]. **setA@38k 대비**(`tools/ablate_B_report.py --names order5`, 같은
80창): blind **−0.53 [−1.04, −0.04]**, model_k −0.58 [−1.05, −0.17], strict −0.58 [−1.04, +0.04]
(구분 안 됨) — 형식적으로는 `differs`이나 **seed 분산 2.06 dB(V2-SEED-1)의 1/4이라 방향을 읽지
않는다**. 각오차 **21.4°**(짝 +1.59° [+0.61, +2.29] 악화). **개수**: k_acc **0.6625**(setA 0.66),
과대계수 21/80 = 26.25 %; k=3 정확도 **0.60**·과대계수 13/43(setA 0.53·14/43), k=2 0.73·8/37.
선택 오라클: model_k 12.99 → 13.16, 일치 **72.5 %**, sel−model_k 0.00 [0.00, 0.00],
sel−classic +8.99 [+8.24, +10.78]. **합성 val n=200**: model_blind 9.05 / model_k 8.89
(setA 8.25/8.30), k_acc 0.825(0.78), oracle_sel 9.18, model_k_deg 24.29° — ⚠ 같은 판독에서
beam_oracle 5.45→8.46·beam_classic 3.65→5.30으로 **베이스라인 팔도 order 5로 올라갔으므로**
합성 수치의 setA 대비 우위는 이 이동과 함께만 인용. ⇒ **모델에 36채널을 전부 줘도 고전 대비
이득은 같은 크기로 남는다(+8.83 vs +9.52, CI 크게 겹침)**; V2-ORDER3(베이스라인을 내리면 +10.84)과
짝을 이뤄 **차수 불일치가 헤드라인의 원인이 아님**을 양방향으로 보인다. 차수 자체의 우열은 단일
seed + 렌더 방식 교란이 섞여 **주장하지 않는다**. 본문 §4 한 문장 교체 + 표2 행 |
`runs/eval_dml_val_order5_final.json`, `runs/eval_synth_order5_final.json`,
`runs/oracle_sel_order5.json`, `runs/chain_R_order5_report.json`, `runs/order5_summary.txt`,
`runs/order5_vs_setA.txt`, `runs/order5_after.log` | 2026-09-13 |
```

### 5.2 표 2 (Ablations, tuning split) 행 초안

현행 행들과 같은 4열(`arm`, SI-SDR, k_acc, paired Δ vs classic) 형식:

```latex
% NUMBERS: V2-ORDER5
\quad order-5 input & 12.99 & 0.66 & $+8.83\,[+7.88,+10.54]$ \\
```

배치는 `\quad four queries` 계열의 설계 절제와 성격이 다르므로 `\quad half the scenes` 뒤,
즉 학습 조건 절제 묶음의 끝을 제안한다.

### 5.3 §4 문장 교체 초안

현행 (`paper/icassp/main.tex:241–245`):

> Matching the order does not close the gap: truncating the render to order 3 for the chain
> (tuning split, exploratory) drops \texttt{classic} from \SI{4.41}{\dB} to \SI{2.59}{\dB} and
> widens the paired margin to \SI{+10.84}{\dB} $[+9.54,+13.07]$;
> **retraining the model at order 5 was not run.**

교체안 (마지막 절만 바꾸고 앞 문장은 그대로 둔다):

> \ldots and widens the paired margin to \SI{+10.84}{\dB} $[+9.54,+13.07]$;
> retraining the model on all 36 channels moves it the other way, to \SI{+8.83}{\dB}
> $[+7.88,+10.54]$ (Table~\ref{tab:abl}), a shift smaller than the seed spread of
> Sec.~\ref{sec:results}. That arm renders scenes on the fly, so its order and its scene
> sampling differ together; we read neither direction as an effect of order.
> % NUMBERS: V2-ORDER3, V2-ORDER5, V2-SEED-1

과장하지 않기 위해 의도적으로 **쓰지 않은** 표현: "order 5가 손해다", "36채널을 줘도 개선이 없다",
"차수는 무관하다". 주장은 "두 방향 모두 결론을 뒤집지 못한다"까지만이다.

### 5.4 Limitations 문장 (`main.tex:467–469`)

현행 "The comparison is also asymmetric: input order runs against the model, and the training data
runs in its favour."에서 **앞 절은 이제 완화할 수 있다**. 제안:

> The comparison is also asymmetric: the training data runs in the model's favour, while the input
> order runs against it --- an order-matched retrain closes none of the gap either way
> (Sec.~\ref{sec:protocol}). % NUMBERS: V2-ORDER5

---

## 6. 한계와 미확인 사항

1. **단일 seed.** V2-ORDER5는 seed 0 한 번뿐이다. V2-SEED-1이 잰 seed 폭 2.06 dB보다 관측 효과
   (−0.53 dB)가 작으므로, **이 런만으로 차수의 부호를 결정할 수 없다.** order-5 seed 1은 돌리지 않았다.
2. **렌더 방식 교란이 제거되지 않았다.** order-3 프리렌더 샤드밖에 없어 order-5는 온더플라이로만
   학습 가능하다. 차수와 장면 샘플링이 함께 바뀌므로 **순수한 차수 효과는 미측정**이다.
   제거하려면 order-5 프리렌더 36k 세트를 만들거나, setA를 온더플라이로 재학습해 짝을 맞춰야 한다
   (둘 다 09-16 마감 내 비현실적).
3. **best step 불일치.** order5는 @40000, setA는 @38000이다. 체크포인트는 합성 val로 골랐고 두 런
   모두 같은 규칙을 따르지만, 스텝 2000 차이가 −0.53 dB에 얼마나 기여하는지는 분해되지 않았다.
4. **합성 val 비교는 절반만 유효하다.** eval_synth가 고전·빔 팔도 체크포인트 차수로 돌리므로
   V2-G2a와 합성 수치를 나란히 놓으면 베이스라인이 서로 다르다. 모델 팔끼리의 비교(8.25→9.05)도
   입력이 다른 두 모델을 서로 다른 난이도 아래에서 읽는 것이라 **보조 참고**로만 쓸 것.
5. **각오차 setA 기준값의 소소한 드리프트.** `runs/order5_vs_setA.txt`는 setA 각오차를 20.2°,
   NUMBERS V2-G2 행은 20.9°로 적는다. 짝 차이(+1.59°)는 같은 코드가 같은 창에서 계산했으므로
   유효하지만, 절대값 두 개를 교차 인용하지 말 것.
6. **held-out 판독 없음, 계획도 없음.** V2-ORDER5는 val 전용이다. test는 V2-G2-TEST-1/2와
   V2-PITQ4-TEST로 닫혀 있고 재판독 금지 원칙이 유효하다. 표 2의 다른 절제와 마찬가지로
   **메커니즘 연구**로만 인용해야 한다.
7. **strict == blind인 이유는 미조사.** setA에서는 strict가 +0.74 dB 높았는데(과대계수 스템의 여분
   에너지 합산 이득, V2-COMB-4/V2-COUNT-2) 이 런에서는 짝 차이가 정확히 0.00이다. 과대계수 창 수는
   비슷한데(21 vs 22) 이득이 사라진 것은 설명되지 않았다.
