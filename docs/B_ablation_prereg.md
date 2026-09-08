# B — 절제 4런 (사전 규칙, 2026-08-31 고정; val/합성만, test 불접촉)

기준 = `runs/setA`(cfg A, 6 쿼리, w_ang 2.0, 36 000 프리렌더 장면, 40 k 스텝, seed 0). 절제는 **한 번에 한 가지**만 바꾸고 나머지는 setA와 동일(스텝·배치·lr·seed·데이터 순서). GPU1 직렬, `systemd-run --user`(MemoryMax 12 G, nice 15).

| 런 | 바꾸는 것 | 묻는 것 |
|---|---|---|
| `abl_noang` | `--w-ang 0` (방향 손실 제거) | 방향 헤드가 분리를 돕는가 / 해치는가 (방향은 어차피 고전 우위) |
| `abl_q4` | `--n-queries 4` (= kmax, 여유 슬롯 0) | 여유 슬롯이 과대계수(소스 분할)의 원인인가 |
| `abl_l2` | `--cfg A2` (GridNet 블록 4→2) | 용량 절반의 대가 (2080 Ti 하한 서술의 근거) |
| `abl_half` | `--n-train 18000` (장면 절반, 같은 스텝 = 2배 epoch) | 데이터 양 vs 스텝 |

**판독(런당, 학습 끝나면 자동)**: `tools/eval_synth.py --n 200` + `tools/eval_dml.py --side val`(v1 팔 JSON 재사용, `--no-combined`). 체크포인트 = `best.pt`(합성 val 기준, setA와 같은 선택 규칙).

**비교 규칙(고정)**: 주 = DML val 창별 짝지은 `model_blind` 차이(절제 − setA)의 median + 블록 부트스트랩 95% CI(`boot`, X8 규약). CI가 0을 제외하면 "차이 있음", 아니면 "구분 안 됨". 보조 = k_acc(특히 k=3 과대계수 수), strict, 합성 model_k, 각오차. **채택 결정 없음** — 절제는 서술용이며 어떤 결과도 setA/test 헤드라인을 바꾸지 않는다. 새 구성이 val에서 이겨도 test에 가려면 PAPER_TRACK §5(새 분할 + 새 §5 + 1회).

**부하**: 한 번에 학습 1개(GPU1) + 판독 시 GPU1 재사용. 호스트 메모리 캡 12 G(학습) / 10 G(판독). 사용자 spatial_engine 빌드와 동시에 돌아도 OOM은 이 잡만 죽인다(exit 137 → 드라이버가 재개 가능: `last.pt` 자동 resume).
