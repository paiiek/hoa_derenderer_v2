# D — 재공간화 열세의 원인 분해 (사전 규칙, 2026-08-31 고정; 합성만, test 불접촉, 재학습 없음)

**묻는 것**: V2-RESPAT에서 모델 재공간화(identity 3.58 dB)가 오라클 빔(9.71 dB)에 6 dB 뒤지는 원인이 **스템(위상·잔향 재합성)** 인가 **궤적(방향 오차 20°)** 인가. 논문 §6(c)에 "무엇이 재렌더를 망치는가"를 숫자로 적기 위한 서술용 실험. **채택 결정 없음.**

**설정**: `tools/respat.py --decompose`, setA/best.pt@38k(test와 같은 sha), 합성 n=40, seed0 30 000, k∈{2,3} — V2-RESPAT과 **같은 40 장면**이라 행이 짝지어진다. 기존 팔(`model_*`, `model_si_*`, `beam_si_*`)은 코드 불변으로 재계산되며 V2-RESPAT과 일치해야 한다(재현 검사).

**팔(재공간화 SNR, 편집 identity/swap/orbit 각각)** — 참조 = 참 스템 + 편집한 참 궤적:

| 팔 | 스템 | 궤적 | 격리하는 것 |
|---|---|---|---|
| `model_si_*` (기존) | 모델(스칼라 정합) | 모델 | 둘 다 |
| `model_si_truetraj_*` | 모델(스칼라 정합) | **참** | 스템 오차만 |
| `truestems_modeltraj_*` | **참** | 모델 | 궤적 오차만 |
| `model_si_classictraj_*` | 모델(스칼라 정합) | v1 고전(nbMUSIC + soft 링커), 쿼리↔트랙 방향 Hungarian | 하이브리드 시스템(부채 C) |
| `truestems_classictraj_*` | **참** | v1 고전(참↔트랙 방향 Hungarian) | 고전 궤적 오차만 |
| `classic_si_*` | 빔(고전 트랙 따라 읽음, 스칼라 정합) | v1 고전 | v1 순수 고전 시스템 |
| `beam_si_*` (기존) | 빔(참 궤적 따라 읽음, 스칼라 정합) | 참 | 고전 분리 상한 |

(참 스템 + 참 궤적 = 참조 자체, ∞ — 표에 없음.)

**판독 규칙(고정)**: 장면별 짝 차이의 median + 블록 부트스트랩 95 % CI(`boot`, X8 규약, 장면 단위).
- 주: `model_si_truetraj − model_si` (궤적을 고쳐 주면 얼마나 회복되는가) vs `truestems_modeltraj − model_si` (스템을 고쳐 주면). **더 큰 쪽이 병목.** 둘 다 CI가 0을 제외하고 크기가 3 dB 이상 차이 나면 "지배 원인 하나", 아니면 "둘 다".
- 보조: `model_si_classictraj − model_si`(하이브리드가 재공간화에서도 회복되는가 — 부채 C 표의 마지막 열), `model_si_classictraj` vs `classic_si`(하이브리드 vs 순수 고전).
- swap/orbit은 identity와 같은 규칙으로 병기(부호만 본다).

**부하**: GPU0(학습은 GPU1), `~/bin/oomguard -m 8G -H 7G -n 15`, OMP 4. 이전 respat 런 호스트 피크 ~5 GB + 고전 팔 MUSIC 창당 수 초 → n=40 ≈ 15 분.

**사후 추가(2026-08-31, 판독 후 — 표에 없던 팔, 탐색용으로 명시)**: `model_si_classictraj_oassoc_*` = 하이브리드에 쿼리↔트랙 **오라클** 짝지음(참 방향 기준)을 준 것. 하이브리드의 부족분이 짝지음 오류인지 두 오차의 합인지 가르기 위함. 결과: 방향 짝지음과 차이 0.00(33/40 장면 비트 동일) → 짝지음은 원인이 아님.

**결과**: `runs/respat_D_report.md`, 원장 NUMBERS **V2-RESPAT-D**. 판정 = 지배 원인 하나, **궤적**.
