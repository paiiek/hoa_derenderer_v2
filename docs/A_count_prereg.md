# A — 개수 헤드 학습 레버 2런 (사전 규칙, 2026-09-01 고정; val/합성만, test 불접촉)

**동기**: 재학습 없는 레버는 전부 null(V2-COUNT-1: 임계·병합·상한). 과대계수 = 시간/스펙트럼 **분할**(strict가 오름). 학습 쪽에서 물을 수 있는 두 가지만, B와 같은 규칙으로.

기준 = `runs/setA`(cfg A, 6 쿼리, w_ang 2.0, w_exist 1.0, 36 000 프리렌더 장면, 40 k 스텝, seed 0). 한 번에 한 가지만 변경.

| 런 | 바꾸는 것 | 묻는 것 |
|---|---|---|
| `a_q8` | `--n-queries 8` (여유 슬롯 2→4) | 슬롯이 늘면 분할이 늘어나는가(B `abl_q4`의 반대 방향 — 둘이 같이 단조면 "슬롯 수가 과대계수를 조절") |
| `a_wexist3` | `--w-exist 3.0` (존재 BCE 가중 3×) | 존재 감독을 세게 하면 k=3 정확도가 오르는가, SI-SDR 대가는 |

제외: `--kmax 3`은 프리렌더 데이터(k≤4 고정)에서는 val 분포만 바꾸므로 깨끗한 절제가 아님 — 안 함. k=3 장면 비율 상향은 재렌더 필요 — 안 함.

**판독·비교 규칙**: `docs/B_ablation_prereg.md`와 동일(자동 판독 synth n=200 + DML val n=80 `--no-combined`; 주 = 짝 median model_blind(런 − setA) + 부트스트랩 CI; 보조 = k_acc·k=3 과대계수 수·strict·합성 model_k·각오차; `tools/ablate_B_report.py --names a_q8 a_wexist3`). **채택 결정 없음** — 어느 결과도 test에 못 간다(§5 새 분할 + 새 사전등록 필요; F 트랙).

**부하**: B(`v2-ablate-B.service`) 완료 후 같은 GPU1에서 직렬(`tools/ablate_A.sh`, 같은 systemd 방식, MemoryMax 14 G) — 동시 캡 합계 ≤16 G 규칙 준수. 2런 ≈ 2.1일.
