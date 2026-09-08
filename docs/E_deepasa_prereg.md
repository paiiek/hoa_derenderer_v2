# E — 외부 비교: DeepASA 전이 프로브 (사전 규칙, 2026-09-01 고정; 합성만, test 불접촉)

**전제**(`docs/E_external_MFTS_scout.md`, scout 보고 `docs/E_deepasa_scout.md`): MFTS는 실행 불가. DeepASA(NeurIPS'25, GPL-2.0 코드, ASA2+CoI 가중치 공개·엄격 로드 확인)는 실행 가능하나 **입력 계약이 다르다** — 16 kHz·정확히 4 s·**개방 사면체 4-mic 어레이(r 4.2 cm) 원신호**(FOA 아님), 마이크 순서/방향 비공개, 최대 5 소스, 13 클래스 prior.

**무엇을 주장할 수 있는가**: ⛔ "공표 모델도 우리에게 졌다"는 **금지**(v1 PSELDNets 규칙 동일). 이 실험은 **전이 프로브**다: "같은 합성 장면을 그쪽 입력 계약으로 옮겼을 때 공개 가중치가 얼마나 동작하는가"를 한 줄로 보고하고, 격차의 원인(어레이 합성 대역 한계 3.9 kHz, 방향 미공개, 클래스 prior)을 병기한다.

**설정**
- 장면: `tools/eval_synth.py`와 같은 합성 분포, **seed0 20 000, n=200, k∈{1,2,3,4}** = `runs/final_synth_A.json`의 200 장면과 동일 → 행이 짝지어진다.
- 입력 변환: HOA3(SN3D, 우리 렌더) → 개방구 평면파 전개로 4-mic 사면체 원신호 합성(r 4.2 cm; N=3이라 f ≲ 3.9 kHz 정확, 그 위는 절단 오차 — 명시), 48 kHz → 16 kHz 리샘플, 4 s 창 그대로.
- 마이크 순서/방향: 정사면체 꼭짓점의 **24개 회전 순서** 후보. **튜닝 부분집합 = 장면 0–39(40개)**에서 SI-SDR 중앙값이 가장 높은 순서를 고른다(오라클 선택 = DeepASA에 유리, 명시). **보고 부분집합 = 장면 40–199(160개)**.
- 채점: 5 슬롯 스템의 mic-0 채널 vs 우리 dry 참조, **우리 관례**(`pit_score`, SI-SDR, k 오라클 = 상위 활성 슬롯 k개 `model_k` 방식) + **blind**(활성 마스크 `sigmoid(onoff)>0.5 & ||doa||>0.5`로 슬롯 수 = k̂, `score_arm` 관례) 둘 다. 개수 정확도 k̂==k. DoA는 100 ms 격자를 우리 CTRL 격자로 보간해 `frame_hungarian_deg`(참고용 — 방향 순서 불확실로 해석 제한).
- 비교 대상(같은 160 장면): `final_synth_A.json`의 model_k / model_blind / beam_classic / beam_oracle.

**판독 규칙(고정)**: 장면별 짝 차이 median + 블록 부트스트랩 CI(`boot`). 보고는 (1) DeepASA_k vs model_k, (2) DeepASA_blind vs model_blind, (3) k_acc 둘, (4) DeepASA vs beam_classic. **어느 결과도 채택 결정 없음**; 문장은 "전이 프로브"로만. 24 순서 간 SI-SDR 스프레드(튜닝 집합)를 같이 보고해 방향 민감도를 드러낸다.

**부하**: GPU0(학습은 GPU1), `~/bin/oomguard -m 10G -H 9G -n 15`, venv `scratchpad/external/venv_deepasa`(시스템 파이썬 무설치), batch 1. 코드는 `tools/deepasa/`(드라이버·어레이 합성·단위 검사), 패치된 DeepASA 사본은 저장소 밖(GPL, 재배포 안 함).

**결과(2026-09-01)**: NUMBERS **V2-EXT-1**, `runs/deepasa_probe_report.md`. 정정: 합성 장면은 이미 16 kHz(리샘플 없음). 예산: 24 순서 전부 탐색(553 s). **사후 추가(비사전등록, 판독 후)**: mic-0 오프셋 지연 벌점을 분리하는 `--micref` 진단(같은 스템을 그 마이크에 렌더한 dry 이미지로 채점) — 주 수치는 불변, 별도 절에 라벨 명시.
