# hoa_derender_v2 — 학습형 HOA de-renderer (방법 논문 트랙)

**착수 2026-08-25. 브랜치 `research/hoa-derender-v2`, 워크트리 `/home/seung/mmhoa-hoa-derender-v2`.**
v1(`mmhoa/hoa_derender`, 브랜치 `research/hoa-derender`)은 ICASSP 2027 감사 논문이며 **집필만 남았다.
v1 폴더·브랜치·test 분할은 이 프로젝트에서 절대 건드리지 않는다.**

## 0. 왜 v2인가 (v1이 남긴 결론)

v1의 결론: 이 과제의 병목은 연속 추정이 아니라 **이산 결정 두 개 — 소스 개수와 프레임 간 연관**이다.
v1 파이프라인(협대역 MUSIC → 링커 → 방향조건 마스크)은 그 둘을 학습 밖 휴리스틱으로 둔다.
v1의 "학습 레버 전부 null"은 **MaskNet 389줄·합성 harmonic stem·2000 스텝** 예산에서의 결과이며,
규모 있는 학습 디렌더러의 부정 증거가 아니다.

⇒ v2 가설: **개수·연관을 모델 안으로 넣은 집합 예측 디렌더러**는, 같은 실측 분할에서
v1 최고 파이프라인(고전 MUSIC + 소프트 링커, test +1.21 dB 위 = 절대 ~+5.5 dB)을 이긴다.

## 1. 3주 범위 (2026-08-25 → 09-15) — 논문 완성이 아니라 게이트 2개

| 주 | 단계 | 게이트 |
|---|---|---|
| 1 | **P0 선행연구 + P1 렌더 파이프라인** | G1: 합성 HOA(≥3차) 렌더 10h, 실 dry stem, 움직이는 소스, 왕복 검증(렌더→오라클 빔→SI-SDR이 v1 floor와 일치) |
| 2 | **P2 모델 v0** (기성 분리기 백본 + 집합 예측 head) | G2a: 합성 val에서 오라클-궤적 빔포밍 floor를 넘는다 |
| 3 | **P3 실측 val 판독** | **G2: DML val(v1의 train-side 씬에서 만든 val, test 씬 0개)에서 v1 최고 파이프라인을 짝지은 SI-SDR로 이긴다** |

G2 통과 → 본 프로젝트(3~6개월, TASLP 또는 ICASSP 2028, 학위논문 한 장).
G2 실패 → "학습이 더 큰 예산에서도 값을 못 한다"는 v1의 후속 증거로 기록. 어느 쪽이든 결과는 쓸모가 있다.

## 2. 설계

### P1 데이터 (`render/`)
- **dry**: 실 스템. 1차 = 음성(LibriSpeech/VCTK 급, DML이 dialogue이므로 도메인 일치), 2차 = DnR/FSD50K.
  다운로드 필요(보유 없음 — `find` 확인 2026-08-25).
- **RIR**: 보유 = `mmhoa/data/{but_reverbdb, dechorate_rirs, raf, starss23, zind}` — 전부 마이크어레이/FOA,
  HOA SRIR 아님. ⇒ **이미지소스 + SH 인코딩**으로 직접 렌더(pyroomacoustics로 이미지소스 위치·강도 →
  `spatial.conventions.sh_matrix`로 ACN/SN3D 인코딩). 움직이는 소스 = 프레임 단위 이미지소스 재계산 + 크로스페이드.
  측정 SRIR 데이터셋(예: 6DoF/HOA SRIR 공개셋)은 P0에서 확인 후 있으면 검증용으로 추가.
- **규약**: v1 `spatial/conventions.py`(ACN/SN3D, 좌표 규약)을 **import해서** 쓴다. 재정의 금지. 한 규약, 한 소스.
- **왕복 검증**: 렌더 → 오라클 궤적 빔포밍 → SI-SDR이 v1 `separation_floor` 급과 같은 크기인지. 안 맞으면 렌더 버그.
- **DML**: v1 `data/splits/dml_scene_split.json`의 **train 씬만** v2에서 사용(fine-tune/val). test 씬은 v2에서도 봉인.
  G2 판독용 val은 train 씬을 다시 쪼개서 만든다.

### P2 모델 (`v2model/`)
- 입력 HOA(3차, 16ch, 16 kHz 다운샘플 가능) → 백본(TF-GridNet 또는 BSRNN 급, 2080 Ti 11GB에 맞춰 축소)
  → **N_q개 쿼리** 각각 (존재 p, 프레임별 방향 (az,el), dry stem).
- 손실: Hungarian 매칭(존재 BCE + 방향 각거리 + stem SI-SDR), 미매칭 쿼리는 존재=0. 개수·연관이 손실 안에 들어간다.
- 베이스라인 arm(반드시 같은 평가기로): (a) v1 고전+소프트 링커 (b) 오라클 궤적 빔포밍 (c) 오라클 궤적 + 학습 마스크.
- 첫 백본은 **기성 구현을 가져온다**(직접 구현 금지 — 3주). 후보는 P0에서 확정.

### P0 결과 — 주장 범위 (2026-08-25 정독, `docs/PRIOR_ART.md` §8–9)
- **선점됨**: HOA≥3 학습 모델(Kienegger IWAENC'26, guided 1-타겟), 명시적 궤적 head(Wu MFTS TASLP'25, FOA·known-k·uPIT),
  개수 예측(DeepASA NeurIPS'25, slot 하드바인딩), 실측 이동화자 평가(Kienegger, 6클립).
- **남는 주장**: (i) HOA≥3 + 미지 개수 + **Hungarian 집합예측**(존재·궤적·stem 동시)을 한 모델로 — 조합적 신규성,
  (ii) **de-render→re-render 재공간화 지표** — A/B/C 전부 없음(확실한 공백), (iii) 실측 규모(DML 전체 vs 6클립).
- **필수 절제**: Hungarian vs uPIT(고정 k_max) vs slot-activation — "왜 이분매칭인가"를 실증하지 않으면 리뷰어가 반문.
- 훈련 스템: DML "DIALOGUE"는 대화가 아니라 **멀티트랙 음악**이므로 LibriSpeech + DML train-측 dry(1.47 h) 혼합.

### P3 평가 (`tools/`)
- v1 `tools/b4_real_eval.py`의 로더·정렬·equal-RMS 정책을 **import**해서 씬 구성이 v1과 동일하도록.
- 지표: 짝지은 SI-SDR / SA-SDR / 각오차 / 개수 정확도 / 20° 이내율. 부트스트랩 CI, 블록 부트스트랩(v1 X8 규약).
- 왕복(re-spatialization) 지표는 G2 뒤에 (v1 `tools/demo_respat.py` 재사용).

## 3. 규칙
1. v1 test 분할(`dml_pairs.json` test측, `runs/b4_test_*.json`) **읽기 금지**. v2 G2는 v1 train 씬의 서브 val.
2. 사전등록: G2 판독 전에 모델·정책·지표를 이 문서 §5에 고정하고 커밋한 뒤 1회 판독.
3. v1 코드는 import만, 수정 금지(v1 브랜치 무결성). 규약 = `spatial/conventions.py` 단일.
4. 수치는 `docs/NUMBERS.md` ID로만 인용(v1 규약 승계).
5. 진척은 이 문서 체크박스 + `docs/STATUS.md`에 세션마다 갱신(끊겨도 재개 가능).

## 4. 체크리스트
- [x] 워크트리·브랜치·폴더 생성 (2026-08-25)
- [x] P0 선행연구 차별점 → `docs/PRIOR_ART.md` §8–9 (주장 축소: 조합 + 재공간화)
- [x] P1 렌더러 = v1 import (`render/scenes.py`) + G1 sanity (`tools/g1_check.py`, V2-G1-1/2)
- [x] P1 dry 코퍼스 `render/fetch_dry.sh` (HF parquet; train.100 수신 중)
- [x] P1 on-the-fly(시드 범위) + 스템 = LibriSpeech 100 h + DML train dry 1.47 h → G1 통과
- [x] P2 `v2model/setnet.py` + `v2model/train.py`; 학습 가동 2026-08-25 11:01 (`runs/setA` n_fft512/hop256, `runs/setB` n_fft256/hop128, 40k 스텝)
- [x] P2 합성 val → G2a (`tools/eval_synth.py`; 체크포인트마다) — 2026-08-27 24k: model_k 8.16 > oracle 5.45 > classic 3.94 (짝 +2.26 dB [0.60,3.79]); 방향은 23.9° vs 4.7°로 고전 우위
- [x] P2 절제: Hungarian vs uPIT — setPIT 36k final: DML val 2.73 dB / k_acc 0.11 vs setA 13.33 / 0.66 → uPIT는 개수 헤드 상실 (V2-PIT, 2026-08-27)
- [x] P3 재공간화 지표 (`tools/respat.py`) — n=40, 모델 3.6 vs 빔 9.7 dB, 보고만 (V2-RESPAT, 2026-08-27)
- [x] P3 DML **val** → `tools/eval_dml.py` n=80: +9.48 dB [8.43, 12.04] **G2 PASS** (V2-G2, 2026-08-27); 결합 팔(v2 스템 + v1 궤적) 각오차 20.2°→5.6° (V2-COMB-1/2, 2026-08-31)
- [x] P3 사전등록(§5 확정 2026-08-31) → v1 **test** 1회 판독 **PASS** +7.23 dB [+4.22, +8.73] (V2-G2-TEST-1, 2026-08-31). ⛔ test 닫힘

## 5. 사전등록 (G2 판독 전 고정) — **확정 2026-08-31 (사용자 "v2 진행" 확인; 초안 2026-08-27)**
확정 커밋 직후 `tools/eval_dml.py --ckpt runs/setA/best.pt --side test --i-mean-test` 를 **정확히 1회** 실행한다. 판독 전 test 파일 없음(`runs/v1arm_test*` 부재 확인).

- **모델(고정)**: `runs/setA/best.pt` (step 38000, sha256 앞 16 = `e33bea5844f915d8`), 코드 = 이 커밋. 재학습·체크포인트 선택 변경 금지.
- **정책(고정)**: `model_blind`가 주 판독(개수 = 모델 존재 헤드, 임계 0.5, 학습 그대로). `model_k`(개수 오라클)는 보조. 후처리·앙상블·TTA 없음.
- **v1 arm(고정)**: `tools/b4_real_eval.py` 헤드라인 설정(협대역 MUSIC + 소프트 링커 + joint separator), v1 스크립트 무수정, `--side test --n 80 --k 2 3 --seed 0`. 씬 구성·오프셋·equal-RMS 정책은 v1 로더 그대로.
- **주 지표(고정, 1개)**: 창별 짝지은 SI-SDR 차이 `model_blind − classic_cond`의 **median**, 블록 부트스트랩 95% CI(`analyse_joint_traj.boot`, v1 X8 규약).
- **통과 기준(고정)**: CI 하한 > 0 이고 median ≥ **+3 dB**. (val +9.5 [8.4, 12.0]; 도메인 시프트 여유를 두고 val의 1/3 수준으로 보수적 설정.)
- **필수 병기(판정 아님, 같은 1회 판독)**: `model_blind_strict − classic_cond`(v1 `score_arm_strict`, 여분 출력 합산 — 과대계수 무벌점 봉쇄; val V2-COMB-4 +9.97 [8.62, 12.14], lenient보다 높음). 주지표와 부호가 다르면 본문에 둘 다 기재.
- **보조 지표(보고만, 통과 판정 아님)**: `model_k − classic_cond`, 승률, 각오차(`*_deg`, 고전 우위 예상 — 열등해도 실패 아님), k_acc, k별 분해, **결합 팔** `combined_deg`/`combined_assoc_acc`(v2 스템 + v1 궤적, 순서 고정; val V2-COMB-1 5.57° — 같은 1회 판독에서 함께 산출, 판정 불사용).
- **금지**: test 판독 후 어떤 형태의 재판독·재선택도 없음. 실패해도 그대로 보고(PLAN §1 "G2 실패 → v1 후속 증거").
- **판독 결과**: `runs/final_dml_A_test.json` → `docs/NUMBERS.md` V2-G2-TEST-1 로 등재.

## 5b. 2차 test 사전등록 — 회수 분할 (확정 2026-09-01, 사용자 "이어서 쭉 진행" 지시로 확정; 1회 판독은 이 커밋 직후)

- 분할: `docs/F_split_v2test.md`(28 레코드, 현 test 0 재사용, 전 레코드 미접촉).
- 모델: **동결 그대로** `runs/setA/best.pt@38k` sha `e33bea5844f915d8`(재학습·재선택 없음; A/B 절제는 서술용일 뿐 이 판독의 모델을 바꾸지 않는다).
- 창: n=80, k∈{2,3}, seed 0, 4 s, equal-RMS, offset은 span/exclude 준수. v1 팔 = 협대역 MUSIC + soft 링커(§5와 동일 동결 설정).
- 주지표: 짝 median `model_blind − classic_cond` + 블록 부트스트랩 95% CI. **통과 = CI 하한 > 0**(§5의 "median ≥ +3"은 도메인이 다르므로 요구하지 않음 — 부호와 유의성만 주장). strict 필수 병기.
- 필수 분해: 그룹별(expedition/dialogue), k별. 각도·결합 팔은 각도 참조가 정의된 14 레코드에서만(보조).
- 판독 1회. 결과가 무엇이든 NUMBERS **V2-G2-TEST-2**로 원장에 남긴다.
