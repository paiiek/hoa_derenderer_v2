# THESIS_CHAPTER — 학위논문 새 장 설계: HOA De-rendering (v1 + v2)

대상: `/home/seung/mmhoa/snu_thesis_template/main.tex` (snuee.cls, 2026-04-28 판).
현재 장 구성: 1 Introduction · 2 Background · 3 Field Deployments · 4 AMBISONIC-DML · 5 Language-Driven Authoring · 6 Video-Driven Authoring · 7 Conclusions (+ 부록 2).

⚠ 메모리의 심사 일정(2026-08-21 잠정)은 오늘(08-31) 기준 지났거나 갱신됐을 수 있다 — 장 추가 여부·분량은 **지도교수 확인 후** 확정. 아래는 확인 즉시 착수 가능한 설계.

## 1. 논지 속 자리 — "프레임워크의 역방향"

논문 제목은 *parametric framework for controlling creative intent* 이다. 4장(데이터셋)·5장(언어→파라미터)·6장(영상→파라미터)은 모두 **파라미터 → 렌더**의 순방향이다. 디렌더링은 **렌더 → 파라미터(궤적) + 객체(드라이 스템)** 의 역방향이며, 4장의 AMBISONIC-DML이 stem+trajectory 정답을 갖고 있기에 **정확히 이 논문 안에서만 정량 평가가 가능**하다. 새 장은 프레임워크를 닫는다: *authoring → rendering → de-rendering → re-authoring*.

권고 위치: **새 7장 "Inverse Spatial Authoring: De-rendering Higher-Order Ambisonic Scenes"**, 결론을 8장으로. 6장 뒤에 오는 이유: 5·6장이 만든 파라미터 표현(궤적)을 역으로 복원하는 과제로 서술이 자연스럽고, 4장의 데이터셋 사용례로 4장을 소급 강화한다.

## 2. 장 구성 (≈25–30쪽; TASLP 원고를 흡수)

7.1 **Problem** — de-rendering 정의(ICASSP2027 §1 재사용), 인접 과제(TSE·scene decomposition·inverse rendering)와의 구분, AMBISONIC-DML 위 평가 프로토콜(창 4 s, k∈{2,3}, 분할, 사전등록 규약).
7.2 **Classical pipeline and where it fails** (= v1 논문): 협대역 MUSIC → 연관 → 방향조건 마스킹. 학습 head −5.16 dB(X20) 결과를 먼저. 병목은 이산 결정 둘(개수·연관). soft 링커 +1.14/+1.21 dB(X1), existence 카운터 78.8%(X30), 오프라인 평활 +0.43(X32), 실패한 가설 둘. 배열 비이상성(X35)·STARSS23 실녹음 부호(X36)·k=4,5 확장(X40).
7.3 **Learned set-prediction de-renderer** (= v2): 모델·손실·렌더 학습 파이프라인. G1/G2a/G2 게이트 서사. **test +7.23 dB [+4.22, +8.73]**(V2-G2-TEST-1), strict 병기, uPIT 절제(V2-PIT).
7.4 **What the learned model does not fix** — 개수(k=3 0.37, 과대계수 = 분할, val 레버 전부 null V2-COUNT-1), 방향(고전 5× 우위), 재공간화(V2-RESPAT). 하이브리드 시스템(v2 스템 + v1 궤적, 4.96°) 제안.
7.5 **Re-authoring demonstration** — 디렌더된 스템·궤적을 5장(언어)·6장(영상) 컨트롤로 재공간화하는 질적 예시 1–2개(그림 + 오디오 링크). 정량은 V2-RESPAT까지만, 과장 금지.
7.6 **Summary** — 프레임워크 관점의 결론: 역방향은 "학습이 분리를, 고전이 방향을" 맡는 것이 현 증거의 최선.

## 3. 재사용 자산

| 자산 | 위치 | 용도 |
|---|---|---|
| v1 본문 tex/그림 | `mmhoa/hoa_derender/paper/main.tex`, `fig_window_delta.pdf` | 7.2 |
| v1 수치 원장 | `hoa_derender/docs/30_results/NUMBERS.md` X1–X40 | 7.2 표 |
| v2 수치 원장 | `docs/NUMBERS.md` V2-* | 7.3–7.4 표 |
| 사전등록 원문 | v1 `paper/SKELETON_v2.md` 끝, v2 `PLAN.md` §5 | 7.1 프로토콜·부록 |
| 선행연구 표 | `docs/PRIOR_ART.md` §8 | 7.1 관련연구 |
| 모델 코드 | `v2model/setnet.py`, `render/scenes.py` | 7.3 그림(아키텍처) |

## 4. 1·2·8장 손볼 곳(장 추가 시)

- 1장 기여 목록에 항목 추가: "the inverse problem — recovering objects and trajectories from HOA renders — is posed and solved on the same benchmark, with a pre-registered real-data evaluation".
- 2장 Background에 소절 추가: HOA de-rendering / TSE / set prediction(DETR, uPIT, OOP) 1–2쪽.
- 4장 AMBISONIC-DML "uses" 절에 디렌더링 벤치마크 사용을 언급(교차참조).
- 8장 결론: 순방향·역방향을 함께 묶는 한 단락, 한계(합성 학습, 1 GPU, 개수).

## 5. 순서

TASLP 원고(`PAPER_TRACK.md` §4 일정) → 장으로 이식. 원고 전에 장부터 쓰면 이중 작업이므로 **장은 원고 초고 이후**. 단, 7.1·7.2는 v1 논문이 확정돼 있으니 지도교수 확인 즉시 착수 가능.
