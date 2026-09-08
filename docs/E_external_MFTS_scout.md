# E 외부 비교 — MFTS 실행 가능성 조사 (2026-08-31, 서브에이전트 보고, 읽기 전용·설치 없음)

**판정: 실행 불가.** 공개 가중치 0, 저장소가 import하는 소스 모듈 4개 누락(Waveformer/NBSS에서 vendoring 필요), 데이터 파이프라인은 비공개 경로의 gpuRIR 코퍼스, 추론은 3 s·16 kHz·FOA(ACN/N3D, Eigenmike 정규화 인코딩)·C_max=2 고정. 재현 = 5단계 재학습(각 100 epoch) + 42 h 코퍼스 재생성 → 마감 전 불가. **E는 MFTS 대신 DeepASA(가중치 공개 주장, CC BY 4.0, 개수 예측)로 후보 교체**; 조사 진행 중. MFTS는 인용 비교(다른 코퍼스 명시)로만.

---

# MFTS scout report (Wu, Wu & Qu, TASLP 2025, arXiv 2409.04843)

Clone: `<SCRATCH>/external/MFTS`
(HEAD `59a6e27`, 2025-04-13, branch `main` only, 2 stars, 0 releases, 0 issues, 7.7 MB of which 7.4 MB is `demo/*.wav`). Read-only; nothing installed.

**Bottom line: MFTS cannot be run as an external baseline on our FOA mixtures without retraining
five networks from scratch on a dataset we would also have to regenerate.** No pretrained weights
exist anywhere (repo, GitHub releases, issues, arXiv v1-v3, paper text), the repo is missing four
source modules it imports, and the data pipeline is a private-path `.pt` corpus built with gpuRIR
from a local FSD18k copy. Details and the (hypothetical) inference recipe follow.

---

## 1. Checkpoints

- **None provided.** `find` over the tree finds no `*.pt/*.pth/*.ckpt`; GitHub API: `releases = []`, no
  issues, no LFS blobs > 1 MB except the three demo wavs. The arXiv abstract page links only to
  GitHub; the paper HTML mentions only "The code of proposed and baseline methods is available
  online" (footnote 1 = the repo). No Google Drive / HF / Zenodo link anywhere.
- The inference script hard-codes five checkpoint paths that are absent from the repo
  (`src/training/infer/infer_trans_mfts_bf.py:70,79,88,97,106`):

  | role | module | path in script |
  |---|---|---|
  | envelope estimation + source counting (`model_rs`) | `src.models.spatialnet.mamba_noinfor_env_getpoints` | `experiments/trans_env/mamba_32_bgnoise_fix2src/45.pt` |
  | initial tracking (`model_ml`) | `src.models.dcsa` | `experiments/trans_initloc/dcsa_2src/86.pt` |
  | trajectory-conditioned separation (`model_sts`) | `src.models.spatialnet.mamba_spatinfor` | `experiments/trans_STIV/mamba_32_bgnoise_fix2src/56.pt` |
  | neural beamformer (`model_bf`) | `src.models.spatialnet.mamba_spatinfor_bf` | `experiments/trans_bf/bf_bgnoise_maxsrc2/37.pt` |
  | precise tracking on separated signal (`model_wl`) | `src.models.dcsa` (`loc_onsing=False`) | `experiments/trans_precloc/dcsa_precloc_nsrc2/32.pt` |

  (3-source variants are commented out at lines 71/80/89/98/107.) Also referenced but absent:
  `experiments/invest/config.json` (line 51).
- The `demo/` folder holds one real 38.6 s Eigenmike-derived FOA recording
  (`Trunmbo(Move)_Violin(Move)_Trial(1)_FOA.wav`, 16 kHz, 4 ch, PCM16) plus a reference stem and an
  MFTS output stem — outputs only, no model; and no script in the repo handles a 38 s input.

## 2. Input contract (what the trained models expect)

- **Sample rate 16 kHz** (`experiments/*/config.json` `"sr": 16000`; simulation `fs = 16000`,
  `simulation/simulate_rir_rb_angle_diff_cross_fixbug.py:96`).
- **Duration: fixed 3.0 s = 48 000 samples.** Baked in via
  `src/training/env_utils.py:10` (`get_env_by_inpterp(points, length=48000)`), the `[B,4,48000]`
  shape assumptions throughout the inference script, and the trajectory downsampling
  (256-sample mean, hop 128, plus edge frames -> 376 "frames", `infer_trans_mfts_bf.py:220-225`).
  STFT is `n_fft=256, hop=128, hann` (`src/training/stft.py`, `paras_16k`) -> 129 bins × 376 frames;
  the envelope "points" grid is `MaxPool1d(kernel=256, stride=128, padding=128)` on `|W|`
  (`env_utils.py:3-8`) -> same 376-point grid. Longer inputs would need chunking into 3 s pieces
  (nothing in the repo does this).
- **Channels: exactly 4 = FOA order 1** (`order:1`, `hoa:true`; dataset slices `[:(order+1)**2]`,
  `src/training/stinfor_dataset.py:320`). `dim_input = 8` = Re/Im of 4 channels
  (`mamba_spatinfor.py:166`). DCSA takes 5 ch (4 FOA + 1 envelope) or 9 ch
  (4 separated + 4 mix + 1 envelope) (`src/models/dcsa.py:218-228`).
- **FOA convention: ACN channel order [W, Y, Z, X] with orthonormal (N3D-like) real SH, no
  Condon-Shortley phase.** Derived from `simulation/encode.py:82-107,113-183` (`getSH(...,'real')`:
  index `n²+n+m`, `sqrt(2)cos(mφ)` for m>0, `sqrt(2)sin(|m|φ)` for m<0, norm
  `sqrt((2n+1)(n-m)!/(4π(n+m)!))`; the `(-1)^m` factor cancels scipy `lpmn`'s CS phase) and
  confirmed numerically from the shipped `simulation/eigenmike-Y.mat` (25×32, `Y[0,:] = 0.28209 =
  1/sqrt(4π)`, `max|Y[1:4]| = 0.456 ≈ sqrt(3/4π)·cos(...)`). So **XYZ are sqrt(3)× larger relative to
  W than SN3D**. Channel 0 (W) is used for envelopes and as the single-channel reference stem.
- **Encoding is a regularised Eigenmike (32-mic, r = 42 mm) radial-EQ encoding**
  (`encode.py:16-66,185-212`, `coef=3e-2`), i.e. band-limited, non-ideal FOA — not an ideal
  plane-wave encoder. Our ideal SN3D synthetic FOA will be out-of-distribution in both gain
  (fixable: ×sqrt(3) on XYZ, reorder to ACN) and low/high-frequency directivity (not fixable).
- **Level/mixing convention:** each source's FOA is peak-normalised to max|·| = 1 over all channels
  (`simulate_...py:175-177`), mixture = **mean** of the sources (`stinfor_dataset.py:325`), plus
  iid white Gaussian noise on all 4 channels at 20-30 dB SNR (`stinfor_dataset.py:326-332`). Sources
  stored as float16 `.pt` of shape `[48000, 4]` (transposed on load).
- **Coordinates:** trajectories are `source_pos - array_pos` in room Cartesian metres, z up,
  `[48000, 3]` per source (`simulate_...py:138,380-383`), unit-normalised in the loaders
  (`stinfor_dataset.py:133-134`). Azimuth `atan2(y,x)`, inclination from +z (`dcsa.py:311-317`).
- **Number of sources:** the shipped inference uses the `nsrc2` checkpoints, i.e. **C_max = 2**
  (dataset draws `n_src ∈ [2, max_src]`, `stinfor_dataset.py:317`); the 3-source models are
  commented out. Source count is **not** given as input: the envelope network outputs
  `max_src` envelopes and a source "exists" iff `max(env) > 0.25` (`infer_trans_mfts_bf.py:170-172`,
  `mamba_noinfor_env_getpoints.py:289-290`). No initial DoA is needed — the DCSA init-tracker
  consumes `[mix(4), interpolated estimated envelope(1)]` (`infer_trans_mfts_bf.py:209-211`).
- Note the evaluation only scores **one randomly chosen** existing source per mixture
  (`infer_trans_mfts_bf.py:182-187`, `np.random.randint`), and only sources whose estimated *and*
  true envelope peaks exceed 0.25.

## 3. Output contract

- `model_rs(mix)` -> `[env_points [B, max_src, 376], mix_env [B,1,376]]`
  (`mamba_noinfor_env_getpoints.py:209-232`); PIT-permuted to targets via
  `network_rs.loss(..., return_est=True)` (line 264-273) — so at eval the permutation is
  **oracle-matched to ground truth**.
- `model_ml(cat[mix, env])` -> trajectory `[B, 48000, 3]` per-sample Cartesian, `tanh`-bounded, not
  unit-normalised (`dcsa.py:238-244,252-283`); it is downsampled to `[B, 3, 376]` and multiplied
  by the estimated envelope before conditioning the separator (`infer_trans_mfts_bf.py:220-227`).
- `model_sts([mix, traj_tf])` -> **4-channel FOA stem** of the target `[B, 4, 48000]`
  (`mamba_spatinfor.py:209-244`, `dim_output = 2*4`), trained with negative SNR on all 4 channels
  (`mamba_spatinfor.py:252-254`).
- Mutual-facilitation loop `max_iter = 3` (`infer_trans_mfts_bf.py:31,219`): separate -> retrack with
  `model_wl(cat[peak-normalised stem(4), mix(4), env(1)])` -> repeat. At `iter_ == 1` the
  beamformer runs: `model_bf([cat[stem(4), mix(4)], traj_tf])` -> `[B, 1, 48000]` **single-channel
  W-reference stem** (`mamba_spatinfor_bf.py:167-168` `dim_input=16, dim_output=2`;
  `infer_trans_mfts_bf.py:261-273`).
- Envelope/activity: the 376-point `env_points` (max-abs of W per 16 ms hop) interpolated linearly
  to 48 000 samples (`env_utils.py:10-11`).

## 4. Metrics (for convention matching)

- Separation: `torchmetrics.functional` `signal_noise_ratio`, `signal_distortion_ratio`,
  `scale_invariant_signal_noise_ratio` (`infer_trans_mfts_bf.py:19-21`). Reported three ways:
  mean over the 4 FOA channels of the `model_sts` stem (`snr/sdr/sisnr`, lines 230-238), channel 0
  only (`snr0/...`, lines 240-248), and the beamformer's single channel vs. the clean W channel
  (`sch_snr/...`, lines 275-283). Reference = the reverberant per-source FOA image (the `pts*` files),
  not the dry source.
- Localisation: **EWRMSAE** = `dcsa.metrics` -> `angle_diff` (`dcsa.py:326-346`): per-sample
  great-circle error via `angular_error` (`dcsa.py:319-324`, `acos` clamped to ±0.99999), squared,
  weighted by envelope² (`adp` = estimated envelope, `adt` = target envelope), sqrt of the weighted
  mean, in degrees. Averaged over the batch (or kept per item with `keepbatch=True`).
- Envelope: NMSE in dB (`infer_trans_mfts_bf.py:113-116`); source-count accuracy via the 0.25
  peak threshold (`mamba_noinfor_env_getpoints.py:275-304`).

## 5. Deps & gaps

**Code missing from the repo (import errors before any weight is loaded):**

| import | where | source to vendor from |
|---|---|---|
| `src.helpers.utils` (`Params`) | all `infer_*`/`train_*` (`infer_trans_mfts_bf.py:13`) | `vb000/Waveformer` `src/helpers/utils.py` (exists upstream) |
| `src.models.dcc_tf_stinfor.mod_pad` | `dcsa.py:16`, `dcsa_pit.py:16` | `vb000/Waveformer` `src/training/dcc_tf.py` (`mod_pad`) |
| `.spat_utils.norm`, `.spat_utils.linear_group` | all 6 `src/models/spatialnet/mamba_*.py:18-19` | `Audio-WestlakeU/NBSS` `models/arch/base/{norm,linear_group}.py` |
| `src.training.traj_utils.sph` | baseline `infer_trans_env.py`, `infer_trans_noinfor_*` only | not needed for the MFTS path |
| `src.training.espnet2...fasnet_separator`, `bss.mnmf` | FaSNet / NMF baselines only | not needed |

**Third-party deps (no requirements file; inferred from imports):** `torch`, `torchmetrics`,
`asteroid` (`PITLossWrapper`, `pairwise_neg_sisdr` — needed at inference because
`network_rs.loss(..., return_est=True)` does the PIT matching), `speechbrain`
(`PositionalEncoding` only), `mamba_ssm` (custom CUDA selective-scan kernels, `Mamba(d_model=32)`
in every spatialnet model), `soundfile`, `numpy`, `scipy`, `matplotlib`, `tqdm`. `gpuRIR` and
`webrtcvad` are data-generation only.

**Local env** (`/usr/bin/python3` 3.12.3, this is the interpreter that answers `python3` in the
hoa_derender_v2 workdir; no venv there):
- present: torch 2.5.1+cu121, torchaudio 2.5.1+cu121, CUDA available (2× RTX 2080 Ti, 11 GB,
  driver 535), torchmetrics 1.8.2, einops 0.8.1, librosa 0.11.0, soundfile 0.13.1, scipy 1.17.0,
  numpy 2.4.4, lightning 2.6.5, omegaconf 2.3.0, triton 3.1.0, pyroomacoustics 0.10.1.
- **missing:** `mamba_ssm`, `asteroid`, `speechbrain`, `hydra` (not needed). No `nvcc` on PATH, so
  `mamba_ssm` cannot be built from source; a matching prebuilt wheel does exist
  (`state-spaces/mamba` release v2.2.6.post3:
  `mamba_ssm-2.2.6.post3+cu12torch2.5cxx11abiFALSE-cp312-cp312-linux_x86_64.whl`, 533 MB; the
  newest 2.3.x requires triton>=3.5 and would not fit torch 2.5.1). `asteroid` pulls a heavy
  dependency tree (pytorch-lightning, pb_bss, etc.); for inference only, `PITLossWrapper` could be
  replaced by a 2-permutation argmin. Everything should go in a dedicated venv, not system python.
- numpy 2.4 vs. asteroid/speechbrain pins is a likely friction point.

## 6. Minimal inference recipe (hypothetical — blocked on weights)

There is no CLI; the entry point is a module-level script with hard-coded paths. If the five
checkpoints existed, the minimal run would be, from the repo root:

```bash
python -W ignore -m src.training.infer.infer_trans_mfts_bf   # no args; argparse is empty (line 50-52)
```

which needs `experiments/invest/config.json` shaped like `experiments/trans_bf/config.json` with
`test_data.input_dir` pointing at a directory laid out as the simulator writes it
(`simulate_...py:311-318`): `pts1/`, `pts2/` (float16 `[48000,4]` FOA `.pt` per source),
`pttraj1/`, `pttraj2/` (float16 `[48000,3]` metres), `t60/` (scalar `.pt`), file names
`<int>_<label>_<label>.pt` with `<int> >= 55000` for the test split (`stinfor_dataset.py:303`).

Doing it properly on our data means bypassing `MFTSDataset` and calling the stages directly
(all shapes at 16 kHz / 48 000 samples):

```python
mix = foa_acn_n3d[None]                                   # [1, 4, 48000]; W,Y,Z,X; XYZ = sqrt(3) x SN3D
env_pts, _ = model_rs(mix)                                # [1, 2, 376]  (lines 153)
exists = env_pts.max(-1).values > 0.25                    # source count (line 171)
env = get_env_by_inpterp(env_pts[:, k:k+1])               # [1, 1, 48000]
traj0 = model_ml(torch.cat([mix, env], 1))                # [1, 48000, 3]   (line 211)
for it in range(3):                                       # lines 219-259
    traj_tf = downsample_376(traj0).permute(0,2,1) * env_pts[:, k:k+1]     # [1, 3, 376]
    stem4 = model_sts([mix, traj_tf])                     # [1, 4, 48000]
    traj0 = model_wl(torch.cat([stem4 / stem4.abs().amax((1,2),keepdim=True), mix, env], 1))
    if it == 1:
        mono = model_bf([torch.cat([stem4, mix], 1), traj_tf])   # [1, 1, 48000] W-ref stem
```

Model constructors: `network_rs.Net(dim_output=2*2)`, `network_wl.Net()`,
`network_wl.Net(loc_onsing=False)`, `network_sts.Net()`, `network_bf.Net()`
(`infer_trans_mfts_bf.py:69,78,87,96,105`); weights via
`torch.load(p, map_location)["model_state_dict"]`.

**Retraining cost if we wanted to make this real:** 5 sequential stages × 100 epochs (README;
`epochs: 100`, batch 8) on 50 000 × 3 s = ~42 h of mixtures, which first requires regenerating that
corpus with gpuRIR (CUDA build) from a local FSD18k copy the repo assumes at
`/data/wdh/ssdata/fsd18_data`. Not feasible on the shared 2080 Ti under the oomguard budget before
2026-09-16.

## 7. Risks (if someone still tries)

1. **No weights, no fallback.** Author contact is the only route; the repo has had no activity since
   2025-04-13 and no issue tracker traffic, so a reply before the deadline is unlikely.
2. **Domain gap even with weights:** Eigenmike regularised-EQ FOA vs. our ideal SN3D FOA; N3D gain;
   FSD18k sound events vs. our sources; fixed 3 s windows; C_max = 2 (the count head is the paper's
   own weak point, 84 % accuracy at 3 sources, Table VI). Any negative MFTS number would be
   contestable as a mismatch artefact, and any positive one as tuned-to-their-data.
3. **Evaluation protocol is not comparable to ours as-is:** one random source per mixture, oracle
   PIT permutation of envelopes against ground truth, existence-gated on both est and true envelope,
   reference = reverberant per-source image on channel W.
4. **Reproducibility hazards in the code:** empty `argparse` with the config path hard-coded;
   `np.random` sampling inside the eval loop without seeding; `os.environ['CUDA_VISIBLE_DEVICES']='0'`
   at import (`infer_trans_mfts_bf.py:25`); `MaxPool1d` global at import; dataset draws `n_src`
   randomly at every `__getitem__`.
5. **Env risk:** `mamba_ssm` custom kernels on Turing (sm_75) are reported to work in fp32 but the
   prebuilt wheel is 533 MB and pins torch 2.5/cu12/py3.12 exactly; `asteroid` + `speechbrain` +
   numpy 2.4 dependency resolution is unlikely to be clean in the system interpreter.

**Recommendation:** treat MFTS as a citation-only comparison (report their published numbers with
the caveat of a different corpus), or, if an external trajectory-conditioned separator is required,
pick one with released weights and a documented FOA/ACN-SN3D contract. Re-implementing MFTS from
this repo is a multi-week project, not a baseline drop-in.
