# hoa_derender_v2 — 문서 인덱스

이 폴더가 **v2 문서의 유일한 입구**다(2026-09-02 신설). 새 문서는 여기 등재하지 않으면 없는 것으로 친다.

> 위치: 워크트리 `/home/seung/mmhoa-hoa-derender-v2`, 브랜치 **`research/hoa-derender-v2`**, 코드 `mmhoa/hoa_derender_v2/`.
> **v1**(감사·측정 논문, 같은 코퍼스·같은 분할)은 `/home/seung/mmhoa/hoa_derender/` + `research/hoa-derender`,
> 입구 [`hoa_derender/docs/INDEX.md`](/home/seung/mmhoa/hoa_derender/docs/INDEX.md). v1 폴더·브랜치·test 분할은 여기서 건드리지 않는다.
> 상위 라우터: [`mmhoa/PROJECT_INDEX/INDEX.md`](/home/seung/mmhoa/PROJECT_INDEX/INDEX.md).

## 0. 지금 상태 (2026-09-08)

| | |
|---|---|
| 무엇 | HOA3 입력 → ≤4 이동 소스의 **존재·프레임별 방향·복소 마스크 스템**을 6 쿼리 집합 예측(Hungarian 세트 손실)으로 뽑는 학습 디렌더러. `v2model/setnet.py`(GridNet ×4, 5.3 M 파라미터, 2080 Ti 1장 24.5 h) |
| 증명된 것(test) | v1 최고 고전 파이프라인 대비 짝지은 SI-SDR **+7.23 dB [+4.22, +8.73]**, 65/80 (V2-G2-TEST-1, v1 test 분할 1회) · **재현 +6.22 [+4.32, +7.98]**, 63/80 (V2-G2-TEST-2, 회수 28레코드 새 분할 1회). 약점 = **개수**(k=3 k̂ 0.37/0.25) · **방향**(23° vs 고전 4.3°; 하이브리드 4.96°로 회복하나 읽기 B §5b 범위 n=13에서는 미지지) |
| 투고 | **ICASSP 2027 4쪽** `paper/icassp/main.tex`(v1과 09-16 동시 제출, 초안 `~/hoa_derender_v2_icassp2027_DRAFT.pdf`) + **TASLP 8쪽 확장판** `paper/main.tex`(초안, 지도교수 확인 후) |
| 리뷰 | **6라운드 전부 상환** — 09-01 TASLP / 09-02a / 09-02b / 09-07 수치 전수(불일치 0) / 09-07b 냉정 / **09-08 GPT**. 통합 표 = [`REVIEW_STATUS.md`](REVIEW_STATUS.md) |
| 돌아가는 것 (2026-09-08) | GPU1 **`v2-chain-R`**: `pit_q4`(학습 중, ETA 09-08 19:44) → `libri_only` → `slot_fixed`, 전체 ≈09-11. **TASLP용이며 09-16 ICASSP 제출과 무관.** `v2-memwd` 워치독 + `v2-progress-R` heartbeat. 등재 절차 = [`RESUME.md`](RESUME.md) §7 |
| (이력) 돌아갔던 것 | GPU1 `v2-chain-SA.service`(seed-1 학습 → 판독 → A 레버 a_q8·a_wexist3, 직렬 1개씩, ~09-05 13:30 seed-1 완료). B 절제 4런은 **09-04 완료**(V2-ABL-NOANG/Q4/L2/HALF). `v2-memwd` 워치독(MemAvailable<3 GB → v2만 TERM), `v2-scribe`(결과 자동 문서화·커밋) |
| 남은 일 | (1) ~~B 완료 → 표 2 채움(F1)~~ ✅ 09-04 ~~(2) seed 1 val 판독 → V2-SEED-1 → §6 문장 갱신~~ ✅ 09-07(7f73382) (3) 3차 수치 리뷰(09-07 진행) → 상환 → PDF (4) a_wexist3 판독(09-07 저녁) → V2-A-WEXIST3(TASLP) (5) 09-16 제출. TASLP는 A 레버까지 넣어 확장 |
| ⛔ | 두 test 풀 다 닫혔다(`final_dml_A_TEST.json`·`final_dml_A_RECOVERED.json` 존재 시 도구 거부). 새 판독 = 새 분할 + 새 §5 + 1회(`PAPER_TRACK.md` §5). 절제·seed·레버 결과가 val에서 좋아도 체크포인트·헤드라인을 바꾸지 않는다 |

## 1. 권위 문서 (헷갈리면 이 순서)

| | 문서 | 권위 |
|---|---|---|
| **⚠ 인용 게이트** | [`NUMBERS.md`](NUMBERS.md) | **원고에 쓸 수치의 단일 관문**(V2-G1-1, G2a, G2, PIT, RESPAT, RESPAT-D, COMB-1..4, COUNT-1..2, EXT-1, G2-TEST-1/2, ABL-NOANG, …). 철회·주석 포함 |
| **⚠ 골격·부채** | [`PAPER_TRACK.md`](PAPER_TRACK.md) | §0 test가 지지하는 문장 / §2 TASLP 골격 / **§3 부채 A–F(전부 닫힘)** / §4 일정 / **§5 test 재판독 3조건**. ⚠ §1의 "ICASSP 불가" 권고는 09-02 결정으로 소멸(동시 투고) |
| **⚠ 리뷰 상환** | [`REVIEW_STATUS.md`](REVIEW_STATUS.md) | **리뷰 6라운드 전 지적의 상태 단일 표** + 마감 전 하지 않는 것(화자 disjointness는 메타데이터 부재) + 다음 리뷰어용 영어 문단 |
| **⚠ 재개** | [`RESUME.md`](RESUME.md) | **세션이 끊겼을 때** 상태 확인·유닛 재기동 명령·새 세션 프롬프트·남은 일. 여기부터 |
| **⚠ 세션 원장** | [`STATUS.md`](STATUS.md) | 세션마다 추가 기록(붕괴 진단, OOM 사건 2회와 fadvise 패치, 재개 커맨드). **재개는 마지막 절부터** |
| **⚠ 사전등록** | [`../PLAN.md`](../PLAN.md) §5 (읽기 A) · §5b (읽기 B, f87c492) | test 판독 규칙 원문. 수정 금지 |
| 주장 게이트 | [`../paper/CLAIMS.md`](../paper/CLAIMS.md) (TASLP) · [`../paper/icassp/CLAIMS.md`](../paper/icassp/CLAIMS.md) (ICASSP) | 본문 모든 수치 ↔ NUMBERS id 매핑 + 문구 잠금(rendered not recorded, expedition n=7 미주장, COUNT-1/2 exploratory, 읽기 B 하이브리드 각도 범위 밖) |
| 선행연구 | [`PRIOR_ART.md`](PRIOR_ART.md) | §8 비교표(MFTS/Kienegger/DeepASA/Wu) · §9 **이미 선점된 것** — 주장은 "조합 + 재공간화"로 축소 |
| 설계 이력 | [`../PLAN.md`](../PLAN.md) §0–4 · [`REPORT_2026-08-25.md`](REPORT_2026-08-25.md) | 왜 v2인가(v1 결론 = 병목은 개수·연관), 3주 게이트 G1/G2a/G2, 착수 보고 |
| 학위논문 | [`THESIS_CHAPTER.md`](THESIS_CHAPTER.md) | 새 장 설계(v1 + v2). TASLP 원고를 흡수 |

## 2. 사전 규칙 문서 (결과 전에 규칙 고정; 전부 val/합성)

| 문서 | 묻는 것 | 결과(원장 id) |
|---|---|---|
| [`B_ablation_prereg.md`](B_ablation_prereg.md) | 방향 손실 / 쿼리 4 / 블록 2 / 데이터 절반 | `abl_noang` → **V2-ABL-NOANG**(val +7.12, 각도 86.7°); 나머지 3런 ~09-04 → `runs/ablate_B_report.json` |
| [`A_count_prereg.md`](A_count_prereg.md) | 개수 헤드 학습 레버(쿼리 8, 존재 가중 3) | B 후 자동(~09-07), TASLP용 |
| [`S_seed_prereg.md`](S_seed_prereg.md) | **두 번째 학습 seed** — "single run" 자백을 val 측정 문장으로 | `runs/setA_seed1` 진행 중 → **V2-SEED-1** |
| [`D_respat_prereg.md`](D_respat_prereg.md) | 재공간화 열세는 스템 탓인가 궤적 탓인가 | **V2-RESPAT-D**: 궤적 +6.82 vs 스템 +0.42 → 궤적 탓 |
| [`E_deepasa_prereg.md`](E_deepasa_prereg.md) (+ [`E_deepasa_scout.md`](E_deepasa_scout.md), [`E_external_MFTS_scout.md`](E_external_MFTS_scout.md)) | 외부 공개 모델 전이 프로브 | **V2-EXT-1**: DeepASA −8.35 vs model_k(전이 프로브로만 서술). MFTS 실행 불가 |
| [`F_expedition_diag.md`](F_expedition_diag.md) · [`F_dialogue_rejects_diag.md`](F_dialogue_rejects_diag.md) → [`F_recovered_pairs.md`](F_recovered_pairs.md) → [`F_split_v2test.md`](F_split_v2test.md) | 학습·판독 미접촉 씬 회수 → 두 번째 held-out 분할 | **V2-G2-TEST-2** (+6.22). 부수: v1 정오표 X41/X42 |

| (사전등록 아님) [`PIT_SELECTION_DIAG.md`](PIT_SELECTION_DIAG.md) | uPIT 절제가 잃는 것은 분리인가 선택인가 | **V2-PIT-SEL**: 오라클 선택 15.12 dB vs 상위-k 2.73 → **선택 실패**. 09-07b 리뷰의 uPIT 읽기를 철회·재작성한 근거 |
| (사전등록 아님, 09-08) 원장 `NUMBERS.md` **V2-ORDER3** | 입력 차수 정합 대조(GPT M2) | 체인 전체를 order 3로 낮추면 고전 팔 4.41→2.59, 모델 짝 마진 +9.52→+10.84 ⇒ order-5 비교가 모델에 **불리한** 쪽. `tools/compare_order3.py`, val 전용 |

탐색적(미사전등록, val) 결과는 `NUMBERS.md`의 V2-COUNT-1/2·V2-COMB-3/4에 "exploratory"로 표기돼 있다 — 원고에서도 그렇게만 쓴다.

## 3. 논문 폴더 (`../paper/`)

| | 역할 |
|---|---|
| `main.tex` / `refs.bib` / `main.pdf` | TASLP 8쪽 초안. 독립 리뷰 [`REVIEW_2026-09-01.md`](../paper/REVIEW_2026-09-01.md)(블로커 3 + 주요 4 전부 상환) |
| `icassp/main.tex` / `icassp/refs.bib` | **ICASSP 2027 4쪽본**(spconf, 4쪽 + 참고문헌 p5). 리뷰 [`icassp/REVIEW_2026-09-02a.md`](../paper/icassp/REVIEW_2026-09-02a.md) · [`icassp/REVIEW_2026-09-02b.md`](../paper/icassp/REVIEW_2026-09-02b.md)(v1 수치 불변 PASS 포함). 남은 것 F1 = 표 2 `\todo` |
| `icassp/REVIEW_2026-09-07b_cold.md` | **냉정 리뷰 + GPT 리뷰 상환 원장**(§「상환 2026-09-07」·「2차」·「GPT 상환 2026-09-08」·「후속 V2-ORDER3」) |
| `icassp/gpt_v2.md` · `icassp/GPT_REVIEW_PROMPT_v2.txt` | GPT(gpt-5.4-mini) 리뷰 원문(2/5)과 프롬프트. ⚠ 프롬프트의 본문은 스냅샷 — **재실행 시 `main.tex`를 다시 붙여넣을 것** |
| `fig_window_delta.pdf` · `fig_khat_confusion.pdf` | `tools/paper_figs.py`(그리기 전 원장값 assert) |

## 4. 코드·런 지도

| 경로 | 무엇 |
|---|---|
| `v2model/setnet.py`, `v2model/train.py` | 모델·학습(`--seed`, `--w-ang`, `--n-queries`, `--cfg A/A2`, `--cost full/pit`, `--n-train`). `qdiv_db`가 >60이면 쿼리 붕괴(08-26 사건) |
| `render/scenes.py`, `render/prerender.py` | v1 렌더러 재사용 장면 생성, 36 000 프리렌더 셰드(`data/train_render/`, 87 GB), `PrerenderedDataset`(fadvise 캐시 반납) |
| `tools/eval_synth.py`, `tools/eval_dml.py`, `tools/respat.py` | G2a / G2(v1 팔을 subprocess로 재계산, test 이중 잠금) / 재공간화 |
| `tools/ablate_B.sh`, `tools/chain_B_then_A.sh`, `tools/ablate_A.sh`, `tools/seed_check.sh` | systemd 유닛 드라이버(멱등, `last.pt` 재개) |
| `tools/count_levers_val.py`, `tools/count_split_val.py`, `tools/deepasa/` | 개수 레버·시간분할 진단·DeepASA 프로브 |
| `runs/final_dml_A_TEST.json` · `runs/final_dml_A_RECOVERED.json` | ⛔ 닫힌 test 판독 2건 |
| `runs/setA/best.pt`(@38k) | 두 판독에 쓰인 유일한 체크포인트. 바꾸지 않는다 |
| `runs/collapsed_2026-08-26/` | 무효 1차 학습(쿼리 붕괴) 보존 |

## 5. 리뷰 이력 및 상환 상태

**전 라운드 단일 표 = [`REVIEW_STATUS.md`](REVIEW_STATUS.md)** (다음 리뷰어용 영어 문단은 그 §4). 아래는 색인뿐.

| 라운드 | 날짜 | 원장 | 규모 | 결과 |
|---|---|---|---|---|
| TASLP 초고 | 2026-09-01 | [`../paper/REVIEW_2026-09-01.md`](../paper/REVIEW_2026-09-01.md) | 블로커 3 + 주요 4 + 경미 8 | 전부 상환. ICASSP 4쪽본이 이 위에서 파생 |
| 독립 적대 | 2026-09-02a | [`../paper/icassp/REVIEW_2026-09-02a.md`](../paper/icassp/REVIEW_2026-09-02a.md) | F1–F11 | F1만 09-04까지 열림(표 2 `\todo`), 나머지 전부 |
| 2차 독립 (v1 불변 포함) | 2026-09-02b | [`../paper/icassp/REVIEW_2026-09-02b.md`](../paper/icassp/REVIEW_2026-09-02b.md) | G1–G3 + N1–N3 | **v1 수치 불변 PASS** |
| 3차 수치 전수 | 2026-09-07 | [`../paper/icassp/REVIEW_2026-09-07.md`](../paper/icassp/REVIEW_2026-09-07.md) | 블로커 1 + 주요 2 + 경미 6 | **수치 불일치 0**, 06ca60a로 상환 |
| 냉정 리뷰 3/5 | 2026-09-07b | [`../paper/icassp/REVIEW_2026-09-07b_cold.md`](../paper/icassp/REVIEW_2026-09-07b_cold.md) | 주요 8 + 경미 8 | 전부 + uPIT 읽기 철회(V2-PIT-SEL) + 문체 패스 |
| GPT 냉정 리뷰 2/5 | 2026-09-08 | 같은 파일 §「GPT 상환 2026-09-08」 | 주요 4 + 경미 6 + 요구 7 | 문구 8건 + **실험 1건 V2-ORDER3** |

**NOT-REDEEMABLE로 확정된 것**(다시 올라와도 답은 같다): **화자 disjointness 검증**(코퍼스에 화자 신원
라벨이 없다 — 본문이 미검증임을 명시하는 것이 최대치, 지어내지 말 것), 추가 seed·외부 학습 베이스라인
(체인 R로 학습 중, **TASLP용**·4쪽 미수록), 제목 완화(저자 결정), 사전등록 산출물 공개 약속(본문이
공개를 약속하지 않음), 3번째 test 판독(⛔ 두 풀 닫힘).

## 규칙

1. 수치는 `NUMBERS.md` id로만 인용. 문서 간 복사 금지.
2. 규칙(사전등록·비교 규칙·통계량)은 **결과 전에** 문서로 고정하고 커밋한다.
3. 컴퓨트는 `systemd-run --user`(MemoryMax, nice 15) 또는 `~/bin/oomguard` 아래서만. GPU1 = B/A 체인, GPU0 = 단발 작업.
4. v1 코드 수정은 v1 브랜치에서 하고 v2로 머지한다(반대 방향 없음).
