# F — 새 held-out test 분할 (v2 2차 판독용; 2026-09-01 정의)

**풀** = `data/splits/dml_pairs_recovered.json`의 28 레코드 전부(`docs/F_recovered_pairs.md`), 40.7분.
- 현 test 31씬 재사용 **0**(PAPER_TRACK §5 조건 1). 씬 단위 분리: 어떤 레코드도 v1 학습·v1 3회 판독·v2 학습·v2 1회 판독·어떤 val 튜닝에도 쓰인 적 없음(콘텐츠 기준 교차 확인 포함: ORIGINAL hoa 76 = v1 train 76의 HOA와 동일 콘텐츠지만 그 씬의 창은 NaN dry 탓에 **한 번도 로드된 적 없음**; v2는 dry만 학습했고 dry 76은 무음이라 crop이 거부).
- 구성: expedition 10(정적 9 + 이동 1, 전부 고도 0, 무잔향 인코드) + dialogue 18(45/46/47/48 + 65–78 회전 13 + 의심 1). **도메인 주의**: 현 test(dialogue 31)와 달리 expedition이 36%를 차지 — 판독은 그룹별 분해를 필수 병기.
- 65–78 레코드는 **각도 참조 미정의**(라벨 측 불명) — 각오차·결합 팔 지표에서 제외하고 SI-SDR에만 사용. 각도 지표는 expedition 10 + dialogue 45/46/47/48에서만.
- 전부 test: val 몫은 두지 않는다(튜닝은 기존 v1 val 11씬 유지). 창 샘플링은 `span_s`/`exclude_s` 준수(`--pairs-file` 경로), k∈{2,3}, seed 0, n=80, equal-RMS(§5와 동일).

**평가 경로**: v1 `tools/b4_real_eval.py --pairs-file/--calib-file`(기존 경로·rng 불변, val 래퍼 재현 검증) + v2 `tools/eval_dml.py --pairs recovered`(같은 창 재생). 잠금: `runs/final_dml_A_RECOVERED.json` 존재 시 거부.
