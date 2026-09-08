# Prior Art Survey — Learned HOA De-rendering (multi-source, moving, joint count+separation+localization)

조사일: 2026-08-25. 대상 계획: HOA(order ≥3) 입력 → 1–4개 이동 가능한 소스의 dry stem + per-frame 방향 궤적 + 소스 수를 DETR/slot-style set prediction (N query, Hungarian matching over existence/trajectory/stem)으로 end-to-end 학습.

각 항목에 대해 (a) HOA 입력 여부, (b) 이동 소스 + 궤적 출력, (c) count+separation+localization 단일모델 통합, (d) 실측 녹음 평가, (e) de-render→re-render(재공간화) 평가 커버 여부를 판정.

## 1. Wu et al., IEEE/ACM TASLP 2025 (ambisonics de-rendering / object extraction)

**결과: 정확히 일치하는 논문을 특정하지 못함.** "Wu … TASLP 2025 … ambisonics de-rendering/object extraction" 조합으로 다각도 검색했으나 arXiv/IEEE Xplore/ResearchGate 어디에도 해당 저자·연도·저널 조합의 논문이 나오지 않았다. 근접한 후보들:

- Guzik & Kowalczyk, *"On Ambisonic Source Separation with Spatially Informed Non-negative Tensor Factorization"* (TASLP 2024/2025 근접, arXiv:2501.10305) — 이건 저자가 Wu가 아니라 Guzik/Kowalczyk이고, NTF 기반 고전 신호처리이지 학습형 DETR/slot 모델이 아님.
- 팀 리드가 언급한 논문 제목/저자가 오기(misremembered)이거나 매우 최근(비인덱스) 프리프린트일 가능성. **재확인 필요**: 정확한 제목이나 arXiv ID를 다시 확인해 달라고 요청 권고.

이 항목은 (a)-(e) 판정 불가 — 논문을 찾을 수 없음.

## 2. Kienegger et al., IWAENC 2026 (ambisonic separation/scene decomposition)

**결과: 특정 논문을 찾지 못함.** IWAENC 2026 관련 검색에서 keynote 목록만 나왔고 "Kienegger"라는 저자명은 어떤 결과에도 등장하지 않았다. IWAENC 2026 프로그램이 아직 공개되지 않았을 가능성이 높다(학회는 2026년 하반기 개최로 보이며 논문 접수 전/직후 상태로 추정). **직접 IWAENC 2026 웹사이트(iwaenc2026.org)에서 저자 검색을 재확인 권고.**

판정 불가.

## 3. DCASE 2026 Challenge Task (S5, Spatial Semantic Segmentation of Sound Scenes)

주의: 팀 리드가 "Task 5"라 했지만 실제로는 **DCASE 2026 Challenge Task 4** (arXiv:2604.00776, dcase.community/challenge2026/task-spatial-semantic-segmentation-of-sound-scenes)이다. DCASE 2025에도 동일 계열 Task 4가 있었다(arXiv:2506.10676).

- **(a) HOA 입력**: **아니오.** 입력은 4채널 ambisonic **FOA (B-format, WYZX)**, 10초, 32kHz/16bit. HOA(order≥3)가 아니라 order-1 FOA로 고정.
- **(b) 이동 소스+궤적**: **아니오.** 이 태스크는 각 soundscape에서 소스를 분리해 클래스 라벨을 붙이는 것이 목표이며(단일채널 stem + 이벤트 클래스), per-frame 방향/궤적 출력을 요구하지 않는다. 소스가 움직이는지도 태스크 설계상 명시 안 됨(정적 mixture 가정에 가까움).
- **(c) count+separation+localization 통합**: **부분적.** 2026판은 "같은 클래스 다중 소스 허용 + 무-타겟 mixture 허용"으로 개수 불확정성을 도입했지만, 이는 count-and-separate이지 explicit direction/trajectory 예측을 포함하지 않음. Localization은 태스크에 없음.
- **(d) 실측 녹음 평가**: 평가셋은 합성 soundscape(시뮬레이션 mixture)로 보임 — 실제 녹음이 아님 (Zenodo 평가셋도 synthesized).
- **(e) de-render→re-render**: 없음. 순수 separation+classification 메트릭(SI-SDR/클래스 정확도류).

결론: DCASE Task 4/S5는 우리 계획과 **입력 order와 궤적 예측 두 축 모두에서 겹치지 않는다.** 개수 불확정 separation이라는 점에서만 인접.

## 4. Lluís et al. 2023, "Direction Specific Ambisonics Source Separation with End-to-End Deep Learning" (Acta Acustica, arXiv:2305.11727)

- **(a) HOA 입력**: 부분적. Ambisonics 입력이지만 논문 자체는 특정 order를 고정하지 않고 SH 빔포밍과 결합하는 방식이며, 실험은 낮은 order(주로 FOA~저차) 중심으로 보임. Order≥3 HOA를 명시적으로 다루지는 않음.
- **(b) 이동 소스+궤적**: **아니오.** "static Ambisonics mixtures"라고 명시 — 정적 소스만 다룬다. 궤적 출력 없음. 대신 conditioning direction(고정 각도)을 입력으로 주고 그 방향의 소스를 추출하는 **query-direction-conditioned extraction**(refinement/implicit/mixed mode) 방식.
- **(c) 통합**: **아니오.** 소스 개수나 방향 자체를 예측하지 않는다 — 방향은 외부에서 주어지는 조건(query)이고, 모델은 그 방향 소스만 추출. 즉 우리 계획과 정반대 방향의 접근(방향 given → separation) 이며, count/localization을 output으로 내지 않음.
- **(d) 실측**: 시뮬레이션 데이터 중심으로 보임.
- **(e) re-render**: 없음.

결론: 이 논문은 "direction-conditioned extraction"의 기틀을 놓았지만, **정적 소스 + 방향이 입력으로 주어짐**이라는 점에서 우리가 노리는 "미지의 이동 소스 개수/궤적을 함께 예측"과는 본질적으로 다른 문제 설정이다.

## 5. 근접 연구: 위치 쿼리 기반 타겟 추출/로컬라이제이션

| 논문 | 핵심 | 우리와의 관계 |
|---|---|---|
| **ReZero** (Gu & Luo, arXiv:2308.16892) | Region-customizable sound extraction — 사용자가 지정한 공간 영역(각도창/구/원뿔)의 소스를 모두 추출. Multichannel BSRNN 확장. | 영역이 **입력**(query)으로 주어짐. count/direction을 모델이 예측하지 않음. |
| **LocSelect** (arXiv:2310.10497) | Reference speech 기반 target speaker localization (스펙트럼 마스크 + LSTM으로 위치 추정). | 화자 등록 음성이 필요(우리는 unlabelled unknown-count). 궤적/이동 다룸 여부 불명확, 단일 화자 국한. |
| **SoundLoc3D** | 검색 결과 없음 — 확인 불가. | — |
| **SSDQ** (IEEE SPL 2025, IEEE Xplore 11087624) | Semantic(텍스트) + spatial dual query로 TSE. DETR 자체는 아니지만 FiLM 기반 dual-query fusion. | 여전히 **query-driven** 단일화자 추출(사전 텍스트/영역 쿼리 필요), count/traj를 output으로 예측하지 않음. |
| **Adaptive Rotary Steering / Steering Deep Non-Linear Spatially Selective Filters** (arXiv:2603.23723, 2505.14517) | **이동 화자**를 위한 spatially-selective filter 유도(Bayesian tracking으로 steering 갱신). | (b) 이동 소스를 다루는 몇 안 되는 사례. 그러나 known/guided target 하나씩 추출하는 구조(steering 정보가 외부에서 옴), count 예측·joint set-prediction 아님. |
| **DeepASA** (NeurIPS 2025, arXiv:2509.17247) | **가장 근접.** MIMO source separation + dereverberation + SED + classification + DoA estimation을 단일 모델로 수행. "여러 유사 소스가 시간·공간에서 동적으로 겹치는" 장면을 명시적으로 타겟. Object-oriented processing(OOP)으로 object-centric 표현 생성 후 chain-of-inference로 태스크별 디코더에 분기. | **(a)** 입력 포맷 불명확(코드/데모 확인 필요, FOA 가능성 높고 HOA order≥3 명시는 검색상 확인 안 됨). **(b)** 이동 소스 dynamics 다룸 — DoA estimation 포함이나 "per-frame trajectory"로 명시적 궤적 출력을 만드는지, 혹은 프레임별 DoA 추정을 이어붙이는 것인지는 원문 재확인 필요. **(c)** separation+SED+classification+DoAE를 통합 — 가장 유사한 구조. 그러나 set-prediction/Hungarian matching/N-query DETR 스타일인지는 확인 못함(코드: huggingface.co/spaces/donghoney22/DeepASA). **(d)(e)** 불명. **→ 이 논문은 반드시 전문을 읽고 직접 비교해야 함(가장 강력한 겹침 후보).** |

## 6. 공개 HOA(order≥3) SRIR 데이터셋

| 데이터셋 | Order | 규모 | 이동소스 | 라이선스 | 링크 |
|---|---|---|---|---|---|
| **HARP** | 7th-order (64ch SH mic 시뮬레이션) | 100,000 SRIR (Image Source Method 생성, 실측 아님) | 정적 소스만(시뮬레이션 위치) | 논문 확인 필요(arXiv:2411.14207) | https://arxiv.org/abs/2411.14207 |
| **PAN-AR** | HOA order 확인 필요 (멀티모달: SRIR+ambient noise+spherical photo) | 4개 환경(프린터룸/회의실/교실/지하주차장) | 정적 | 확인 필요 | ResearchGate 384109542 |
| **6DoF Variable Acoustics Room dataset** (Bassuoni/McKenzie 계열, arXiv:2111.11882, Zenodo 6382405) | Eigenmike em32 → 4th order, Zylia ZM-1 → 3rd order | 3 source × 7 receiver × 5 reverberation configs | **소스 자체는 정적**이나 receiver를 이동시켜 6DoF interpolation 평가 가능(SRIR grid) | CC 계열로 추정, Zenodo에서 확인 | https://zenodo.org/records/6382405 |
| **Motus** | Higher-order (order 확인 필요), 3D 모델 포함, 가구 배치 변화 | 확인 필요 | 정적 SRIR grid | 확인 필요 | DAFx2020 논문 |
| **ARNI / MIRACLE** | 검색에서 직접 노출 안 됨 | — | — | — | 재검색 필요 |

**중요한 공백**: 위 데이터셋은 전부 **정적 위치에서 측정된 SRIR(그리드/포인트) 모음**이며, "이동 소스를 실제로 녹음/캡처한(moving-source capture)" HOA 데이터셋은 검색에서 발견되지 않았다. 6DoF 데이터셋들은 사후에 receiver 위치를 보간해 가상 이동을 합성하는 방식이지, 소스가 실제로 궤적을 그리며 녹음된 것이 아니다. → **이동 소스 HOA 데이터는 대부분 시뮬레이션(SRIR 컨볼루션 + 궤적 합성)으로 만들어야 하는 상황으로 보이며, 이는 우리 계획의 훈련 데이터 전략과 직결된다.**

## 7. TF-GridNet / BSRNN 오픈소스 PyTorch 구현

- **TF-GridNet**: 공식 저자 배포 repo는 검색상 명확히 확인 안 됨(원 저자 Wang et al., Microsoft/컬럼비아 그룹). 가장 신뢰할 만한 실사용 구현은 **ESPnet** (`espnet/espnet`, Apache-2.0) 내부의 `espnet2.enh` 모듈 — multi-channel complex spectral mapping + beamformer 결합 버전까지 포함(PR #5395 언급). 멀티채널 지원 확인됨(SMS-WSJ, WHAMR! 벤치마크). 그 외 `X-TF-GridNet`(HaoFengyuan, target speaker extraction 변형, 라이선스 확인 필요)도 존재하나 이는 TSE 특화 파생.
- **BSRNN**: 공식 오픈소스는 없고(원 논문은 비공개), 커뮤니티 비공식 구현 **`sungwon23/BSRNN`**(GitHub, 라이선스 리포에서 확인 필요) 정도가 눈에 띔. Multichannel 확장은 ReZero 논문(arXiv:2308.16892)이 자체적으로 "multi-channel extension of BSRNN"을 구현했다고 명시하지만 그 코드가 공개됐는지는 확인 못함(ReZero 프로젝트 페이지 innerselfm.github.io/rezero/ 확인 권장).

**권고**: TF-GridNet은 ESPnet 안의 구현을 베이스로 가져가는 것이 가장 실전적(유지보수·라이선스 Apache-2.0 안전). BSRNN 멀티채널은 공식 구현이 사실상 없어 ReZero 코드 공개 여부를 먼저 확인하거나 직접 포팅이 필요.

## 우리 자리 (Positioning)

1. **HOA order≥3 입력**을 실제로 다루는 학습형 separation+localization 논문은 조사 범위 내에서 **하나도 확인되지 않았다** — 모두 FOA(DCASE) 또는 order 불명(DeepASA) 또는 order 언급 없는 저차 ambisonics(Lluís)에 머문다.
2. **이동 소스 + per-frame 궤적을 explicit output으로 내는 모델**은 발견되지 않았다. 가장 가까운 것(steering filter 계열, DeepASA의 DoAE)도 방향을 프레임별 궤적으로 명시 예측하기보다 guided-steering이거나 확인이 필요한 상태.
3. **개수 불확정(count) + separation + localization을 하나의 set-prediction(DETR/Hungarian) 프레임워크로 묶는 사례**는 없다. DCASE Task4/S5는 개수 불확정 separation+classification까지만, DeepASA는 멀티태스크 통합이지만 set-prediction 구조인지 미확인 — **이 항목이 가장 강한 차별점 후보**이나 DeepASA 원문 정독 전까지 단정 금지.
4. **de-render→re-render(respatialization) 평가**를 수행한 논문은 조사에서 전혀 발견되지 않음 — 이는 확실한 공백.
5. **실측 이동-소스 HOA 캡처 데이터셋**도 존재하지 않는다(전부 정적 SRIR + 사후 합성). 우리는 시뮬레이션 훈련 데이터에 의존할 수밖에 없고, 그 자체가 논문에서 명시해야 할 한계.
6. 결론: "HOA(≥3차) + 미지 개수 + 이동 + 궤적 + count/separation/localization 단일 set-prediction 모델 + de-render/re-render 평가"의 **전체 조합**을 커버하는 선행연구는 확인되지 않았다. 다만 **DeepASA(NeurIPS 2025)는 태스크 통합 범위에서 가장 근접하므로 반드시 원문/코드를 직접 확인해 정확한 차별점을 재서술**해야 하며, 항목 1·2(Wu TASLP, Kienegger IWAENC2026)는 출처를 특정하지 못했으므로 팀 리드에게 정확한 서지정보 재확인을 요청한다.

---
**미확인/재확인 필요 항목 (팀 리드 확인 요청)**:
- Wu et al. TASLP 2025 논문의 정확한 제목/arXiv ID
- Kienegger et al. IWAENC 2026 논문 존재 여부(학회 프로그램 미공개 가능성)
- DeepASA의 정확한 입력 ambisonics order 및 set-prediction 구조 여부 (원문/코드 직접 확인 필요)
- SoundLoc3D 논문 특정 실패 — 검색 결과 없음
- HARP/PAN-AR/Motus 데이터셋의 정확한 라이선스 조항

---

## 8. 정독 비교 (2026-08-25)

이전 조사(§1)에서 "정확히 일치하는 논문을 특정하지 못함"이라 판정했던 Wu et al.과 Kienegger et al.의 정확한 서지정보를 재확인하고, 세 논문(A/B/C) 전문을 arXiv HTML로 직접 읽었다. **§1의 "논문 없음" 판정은 오판이었다** — 두 논문 모두 실재하며 arXiv ID가 확인됐다.

- **(A)** Wu, Wu & Qu, *"Leveraging Sound Source Trajectories for Universal Sound Separation"* (MFTS), IEEE/ACM TASLP, Vol. 33, pp. 2337–2348, 2025. arXiv:2409.04843.
- **(B)** Kienegger, Peer, Khanagha, Gerkmann, *"Weakly Guided and Autoregressive Beamformer Parameterization for Generalizable Moving Speaker Extraction in Higher-Order Ambisonics"*, IWAENC 2026. arXiv:2607.04471.
- **(C)** DeepASA, NeurIPS 2025. arXiv:2509.17247. 코드: https://huggingface.co/spaces/donghoney22/DeepASA

### 비교표

| 항목 | (A) MFTS (Wu et al. 2025) | (B) Kienegger et al. IWAENC2026 | (C) DeepASA (NeurIPS 2025) |
|---|---|---|---|
| **입력 포맷 / 마이크 배열** | **FOA (order-1), 4채널.** 학습 시뮬레이션은 32채널 Eigenmike → FOA로 변환("The microphone array is configured as an Eigenmike microphone array with 32 channels...converted into FOA format"). Order≥3 아님. | **HOA order 3을 주 실험으로, order 1–4까지 스윕.** N=3에서 M=(N+1)²=16채널. "we generate third-order ambisonics coefficients", "varying ambisonics order N with SpatialNet as mask estimator." **order≥3을 실제로 다룬 유일한 논문.** | 입력을 "M microphone channels"로만 일반화(§2.1, x∈ℝ^(M×N)). 실험은 ASA2/MC-FUSS/STARSS23 데이터셋 포맷을 따름(대체로 FOA급). **HOA order≥3을 명시하지 않음.** |
| **소스 개수: known/predicted** | **Known(사전 지정 필요).** "The envelope estimation network needs to predefine the number of sound sources to determine its number of output channels." 주 실험 2소스; 확장 실험은 C_max를 알고 있다는 전제 하에 envelope threshold(0.25)로 활성 소스만 검출 — 진짜 unknown-count가 아니라 "최대값 알고 그 중 몇 개가 활성인지"를 추정. | **2명 화자 고정.** "two-speaker mixtures", "closely spaced and crossing speakers." 개수 예측 없음 — 타겟 화자 1명을 초기 방향으로 지정해서 추출하는 구조라 "몇 명인지" 자체가 태스크 아님. | **Predicted, 최대 5(+1 noise).** "J+1 object features"(J=foreground 소스 수, 최대 5), Object-Oriented Processing으로 개수를 모델이 스스로 결정. 셋 중 유일하게 진짜 count-prediction. |
| **이동 소스 + 모션 생성** | **Yes.** "sinusoidal trajectories with random frequencies ω and amplitudes A along each axis" + gpuRIR(Image Source Method)로 time-varying RIR 생성. 정현파 궤적이라 부자연스러움(사람 걸음과 무관). | **Yes, social-force motion model**(보행 시뮬레이션 [26] 인용) + 실제 사람이 걸어 지나가는 실측 녹화도 있음("walk past the seated speaker...directional speaker crossing"). | **Yes**이지만 궤적 생성 방식이 원문에 구체적으로 서술되지 않음(ASA2/MC-FUSS 데이터셋의 기존 궤적 설계에 의존하는 것으로 보임). |
| **per-frame trajectory 출력 & 매칭** | **명시적 출력 있음.** traj_est_c ∈ ℝ^(N×3), 프레임마다 XYZ 단위벡터. 매칭은 **utterance-level PIT (uPIT)** — Hungarian 아님, 매 발화 단위 순열 전체 탐색. | **명시적 궤적 출력 없음.** "weakly guided" = 타겟의 **초기 방향(θ₀,φ₀)만 외부에서 주어짐**, 이후 빔포머가 그 방향을 프레임마다 추적/조향하되 그 조향각 자체를 예측 결과로 출력·평가하지 않음. 매칭 문제 자체가 없음(1개 타겟, 초기 DoA로 이미 식별됨). | **명시적 출력 있음.** "a stream of DoA vectors in Cartesian coordinates" per frame per object. 매칭은 **Object-Oriented Processing(OOP)** — 모든 서브디코더(오디오/SED/DoA)가 동일한 object index j를 공유하도록 아키텍처 차원에서 강제(permutation을 아키텍처로 소거). Hungarian도 PIT도 아닌 제3의 방식(object-slot이 디코더 간 하드 바인딩됨). |
| **아키텍처 백본** | Tracking: DCSAnet(1D conv+dilated conv+MHSA+1D deconv). Separation: SpatialNet 변형(+Mamba, cross-band/narrow-band block). Beamforming 단계도 SpatialNet 기반. | Beamformer: **MVDR**, 신경망은 마스크(IRM) 추정만 담당(CRUSE 또는 SpatialNet 두 옵션 비교). Autoregression: 이전 프레임 출력 Ŝ_{t-1,k}를 다음 프레임 입력으로 피드백. | Feature extractor: dynamic STFT(학습형 window). Aggregator: Modified DeFT-Mamba(Mamba+transformer). Object separator: 2D conv → J+1 object features. Task decoders: MIMO audio / SED(ATST+CRNN) / DoA(CRNN) / noise, cross-attention 기반 Temporal Coherence Matching + FiLM fusion. |
| **손실 함수** | Tracking: 0.5·traj MSE + 0.5·diff(다중 시간축 smoothness). Envelope: NMSE(dB). Separation/beamforming: negative SNR. | ℓ1 loss on IRM(식 8, 무음 구간 공분산 오염 방지용 power-threshold 포함). | Direct/reverb: SA-SDR+PIT. Noise: SI-SDR. SED: CE+BCE+MSE. DoA: MSE. 가중치 1:1:0.01(direct:reverb:noise). |
| **훈련 데이터** | FSD18k 기반 시뮬레이션, gpuRIR(ISM), 방 크기 3×3×3~10×10×6m, T60 0.2–1.0s, 42h train/4h val/4h test. | Libri2Mix를 image-method + Eigenmike64 이상화 spherical array response(Tikhonov 정규화)로 spatial rendering, sensor noise −30dB SNR. | ASA2(자체 확장, 최대 5소스, T60 0.2–0.6s), MC-FUSS(1–4소스), STARSS23(3.8h 실측+80h spatial-scaper 증강). |
| **평가 데이터** | 동일 시뮬레이션 test split(실측 없음). | **시뮬레이션(Libri2Mix+social-force) + 실측 녹음 6개(~30s, Eigenmike64, RT60≈500ms, Rainbow Passage 낭독, 2화자, 실제로 걸어다님).** 셋 중 유일하게 **실측 이동-소스 캡처**로 평가. | ASA2/MC-FUSS(시뮬레이션) + STARSS23(실측, 그러나 88% 이상이 spatial-scaper 증강본이고 원본 실측은 3.8h뿐). |
| **평가 지표** | SNR/SI-SNR/SDR(분리), EWRMSAE(°, 에너지가중 각도오차)(추적). | PESQ/ESTOI(음질), WER(QuartzNet ASR), 각도 오차, 방향성 시각화. | SI-SDRi/SDRi(USS), ER/F1(SED), Localization Error(°)/Recall(DoA), composite SELD score. |
| **de-render→re-render(respatialization) 평가** | **없음.** 최종 출력이 "single-channel sound separation signal"(0차 FOA 채널)뿐. | **없음.** 최종 출력이 단일채널 향상 음성(Ŝ_tk). | **없음.** 멀티채널 파형은 출력하나 ambisonics로 재부호화·평가하는 절차는 없음. |
| **코드 공개** | https://github.com/WuDH2000/MFTS (공개) | 미공개(프로젝트 페이지에 데모/영상만, repo 링크 없음) | https://huggingface.co/spaces/donghoney22/DeepASA (CC BY 4.0) |

### 정독에서 새로 드러난 사실

1. **(B)는 HOA order≥3을 명시적으로 스윕한 유일한 논문**이지만, 태스크가 "미지 개수·궤적 예측"이 아니라 **"초기 DoA가 주어진 1명 타겟을 계속 조향해서 뽑아내기"**다. 개수 예측도, per-frame 궤적을 명시적 예측 대상으로 삼는 것도 아니다. 또한 (B)는 셋 중 유일하게 **실측 이동-화자 HOA(Eigenmike64) 녹음 평가**를 갖고 있다 — 이는 §6에서 "실측 이동 소스 HOA 캡처 데이터가 없다"고 한 우리 조사의 반례이며, 최소한 자체 비공개 실측 6개 클립은 존재한다는 뜻. de-render/re-render 관점에서도 respatialization 자체는 안 하지만, "실측 HOA에서 실측 이동 화자를 뽑아내는" 검증 선례가 있다는 점은 우리 평가 설계(실측 AMBISONIC-DML 평가)의 타당성을 뒷받침하는 근거로 인용할 수 있다.
2. **(A)는 매칭이 Hungarian이 아니라 utterance-level PIT**이고, 개수는 사전 지정(known 또는 known-max) — DETR류 set prediction과는 구조적으로 다르다. 다만 "궤적을 explicit target으로 학습"이라는 아이디어 자체는 이미 존재("traj_est_c ∈ ℝ^(N×3)", 정현파 시뮬레이션 궤적)이므로, "per-frame trajectory를 예측 헤드로 명시 학습한다"는 주장은 우리가 처음이 아니다. 다만 order-1 FOA에 국한되고 count는 unknown이 아니다.
3. **(C) DeepASA는 count-prediction(최대 5, +1 noise)까지 하는 유일한 논문**이며 개수 불확정성을 아키텍처(J+1 slot)로 흡수한다. 그러나 매칭 메커니즘이 Hungarian이 아니라 **object-slot을 디코더 간 하드 바인딩하는 OOP** — 이는 사실상 "고정 슬롯 + 슬롯별 activation 예측"에 가까워 DETR의 이분 매칭(bipartite Hungarian matching)과는 다르다. HOA order도 명시 안 됨(실질적으로 FOA/저차로 추정).

## 9. 우리 자리 (수정판)

우리 계획: **HOA order 3 입력, 1–4개 이동 소스(개수 미지), DETR 스타일 N-query set prediction(existence + per-frame trajectory + dry stem에 대한 Hungarian matching), 시뮬레이션 스피치 장면으로 학습, 실측 AMBISONIC-DML 녹음으로 평가, + respatialization(재공간화) 메트릭.**

**이미 선점된 것 (블런트하게):**

- "**HOA(order≥3) 입력을 다루는 학습형 모델**"은 이미 존재한다 — (B)가 order 1–4를 스윕하며 order 3을 주력으로 쓴다. 이 사실 자체는 더 이상 우리 차별점으로 주장할 수 없다. (§8 표 참조)
- "**이동 소스를 명시적 per-frame trajectory로 예측하는 헤드**"도 이미 존재한다 — (A)가 traj_est_c ∈ ℝ^(N×3)를 정확히 이 형태로 학습·평가한다(EWRMSAE 메트릭까지). "궤적을 explicit output으로 낸다"는 프레이밍만으로는 참신성을 주장할 수 없다.
- "**실측 이동-화자 HOA/ambisonic 녹음으로 평가**"도 이미 (B)가 (규모는 작지만: 6×30s) 선점했다. "우리가 처음으로 실측에서 검증했다"는 강한 주장은 못 쓰고, 최소 "(B)는 6개 짧은 클립·단일 화자쌍인데 우리는 AMBISONIC-DML 전체를 쓴다"는 **정도(scale/coverage) 차별화**로 좁혀야 한다.
- "**개수 불확정(count-prediction)**"은 (C)가 이미 선점했다(J+1 슬롯, 최대 5소스). 다만 (C)의 개수 예측이 slot activation이지 Hungarian matching이 아니라는 점은 남는 차별점이다(아래).

**아직 비어 있는 것 (우리가 주장 가능한 부분, 단 조건부):**

1. **HOA order≥3 + 미지 개수 + 이동 궤적 + 진짜 Hungarian 매칭을 동시에 갖춘 논문은 여전히 없다.** (A)는 order-1·known-count·PIT, (B)는 HOA order≥3이지만 1-타겟·guided(초기 DoA 주어짐)·매칭 문제 자체가 없음, (C)는 count-prediction이지만 order 불명·OOP(hard-bound slot)이지 Hungarian이 아님. **"세 축(HOA≥3 order + unknown count + 진짜 bipartite/Hungarian set prediction)을 동시에 만족하는 조합"은 A/B/C 어느 것도 하지 않는다** — 이게 지금 남은 가장 방어 가능한 조합적(combinatorial) 차별점.
2. **DETR류 이분 매칭(Hungarian) 자체가 이 서브필드에서 아직 안 쓰였다.** PIT((A))와 OOP hard-slot-binding((C))은 있지만 cost-matrix 기반 Hungarian assignment는 확인되지 않음. 다만 이는 "방법론적으로 새로운 조합"이라는 방어이지 "왜 Hungarian이 PIT/OOP보다 나은가"에 대한 실증적 우위를 아직 보이지 않으면 리뷰어에게 "그래서 뭐가 다른가"라는 반문을 받기 쉽다 — ablation 필요.
3. **de-render→re-render(respatialization) 평가는 A/B/C 전부 없음** — 이건 여전히 확실한 공백. 우리가 dry stem+trajectory로부터 HOA를 재합성해 원본과 비교하는 메트릭을 낸다면 이 축은 아직 아무도 안 건드렸다.
4. **AMBISONIC-DML 전체 규모의 실측 평가**는 (B)의 6클립 대비 확실한 스케일 우위지만, "실측 평가를 처음 한다"는 주장은 이제 못 쓴다 — "더 크고 다양한 실측 세트+respatialization까지 함께 낸 첫 사례"로 좁혀야 한다.

**결론: 논문의 핵심 기여 서사를 재조정해야 한다.** 이전 초안(§7의 "1–6")이 주장한 개별 요소(HOA order 입력, 이동 궤적 출력, 실측 평가)는 하나씩 뜯어보면 A/B/C 중 최소 하나가 이미 갖고 있다. **살아남는 주장은 "개별 요소가 아니라 조합"** — (i) order≥3 HOA + (ii) 미지 개수 + (iii) 진짜 Hungarian set-prediction(existence/traj/stem 동시)을 **한 모델**로 묶은 것, 그리고 (iv) respatialization 메트릭이다. (B)와의 관계는 특히 조심해야 한다: 리뷰어가 "이미 IWAENC2026에 order≥3 HOA 이동화자 논문이 있는데?"라고 물으면, "그 논문은 guided 단일 타겟 추출이고 우리는 unguided count-and-track 전체"라고 정확히 답해야지, order≥3이 우리 것이라고 잘못 주장하면 안 된다. 인용은 필수(A/B/C 전부 related work에 포함).


