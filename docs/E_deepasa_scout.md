# DeepASA scout report (Lee, Kwon & Choi, NeurIPS 2025, arXiv 2509.17247)

Clone: `<SCRATCH>/external/DeepASA`
(GitHub `donghoney0416/DeepASA`, HEAD `8aceca7` 2026-04-15, 30 stars, 0 releases, 4 issues; code licence **GPL-2.0**
per `LICENSE` and issue #4 — the "CC BY 4.0" is the arXiv paper licence, the ASA2 dataset card says MIT).
The HF "space" `donghoney22/DeepASA` is a **static project page** (Bulma site, demo wavs, no code, no weights).
Patched scratch copy for the compatibility check: `.../scratchpad/external/DeepASA_patched`.
Dedicated venv: `.../scratchpad/external/venv_deepasa` (system torch 2.5.1+cu121 via `--system-site-packages`;
only prebuilt `mamba_ssm`/`causal_conv1d` wheels + pure-python `loralib`, `jsonargparse`, `natsort` added). Nothing installed into system python; no GPU inference run.

**Bottom line: DeepASA is a real candidate, unlike MFTS — the ASA2+CoI weights downloaded anonymously (1.67 GB,
8 min), load with `weights_only=True`, and match the patched code strictly (0 missing / 0 unexpected / 0 shape
mismatches, 204.47 M params of which 195.6 M are the embedded ATST; verified on CPU, §7) — but it is NOT a drop-in. (a) The repo at HEAD does not import
(`Subdecoders.py:66` IndentationError) and `test_step`/`predict_step` are broken; (b) the trained model consumes a
4-channel open **tetrahedral mic array (r = 4.2 cm), raw mic signals — not FOA**; (c) it needs `flash_attn` +
`mamba_ssm` (FlashAttention-2 does not run on this machine's Turing 2080 Ti — must be swapped for SDPA);
(d) 16 kHz / fixed 4 s / max 5 sources. Running it on our data means writing our own ~150-line driver, patching
four files, and rendering our HOA scenes to a virtual tetrahedral array (order-3 HOA is only accurate to ~4 kHz
at r = 4.2 cm). Estimated effort: 1–2 days if the ckpt loads cleanly, plus the domain-gap caveat in §6.**

---

## 1. Checkpoints

Listed only in `DeepASA/logs/checkpoints.pdf` (not in README); all Google Drive, all anonymously reachable today
(standard "can't scan for viruses → download anyway" interstitial, no quota error; sizes from the interstitial):

| file | Drive id | size | notes |
|---|---|---|---|
| Pre-trained ATST `atst_as_strong.ckpt` | `1X7sKLZo_RnoLHIK8vDlCpKOLXc7bjaRD` | 1.3 GB | frame-ATST audio encoder used inside `ClassNet`; see §4 on whether it is needed |
| DeepASA (ASA2) `last.ckpt` | `1t-HSpcXRdesqXha-p70WoL076Z3Amchy` | 436 MB | config `logs/version_ASA/config.yaml` (no CoI loss weights?) |
| **DeepASA + CoI (ASA2) `last.ckpt`** | `1i4dA0ThA20XP1N0_JgpbwtN00_DnaaeO` | 1.6 GB | config `logs/version_ASA_CoI/config.yaml`; **the one issue #3 reproduced with** (SI-SDRi 12.5 vs paper 11.2) |
| DeepASA (MC-FUSS) `last.ckpt` | `1kTGHEMzhP-3TZkSdX9dsvNuOQE6N-HLZ` | 27 MB | fine-tune, different data module |
| DeepASA (STARSS23) `last.ckpt` | `1i6r-MarqgCQHraswBbC8ytXaVKQQncnx` | 400 MB | SELD fine-tune (`FineTuning_SELD.py` trains only cls/sed/doa/onoff losses, no stems) |
| DeepASA + CoI (STARSS23) `last.ckpt` | `1-FD5uKvsB27lrkZPrXQ4QFHDGPRWc4C8` | 794 MB | same |

Downloaded for verification (1.6 GB, under the 5 GB cap): `.../scratchpad/external/ckpt/ASA2_CoI_last.ckpt` via the
interstitial's `drive.usercontent.google.com/download?...&confirm=t&uuid=...` form (see `ckpt/dl_url.txt`).
The 1.6 GB (vs 436 MB) is presumably optimizer state (`save_weights_only: false`, `config.yaml:111`).
Compatibility check result: **see §7**.

Repo checkpoints of the model architecture inside the tree: none (`find` for `*.ckpt/*.pt` empty).

## 2. Input contract (ASA2-trained checkpoints)

- **Array: 4-channel open tetrahedral microphone array, radius 4.2 cm, raw omni mic signals** — ASA2 dataset card
  (`huggingface.co/datasets/donghoney22/ASA2_dataset`, "4-channel tetrahedral microphone array with a radius of
  4.2 cm", simulated with gpuRIR). Not FOA. The exact mic orientation/ordering is not in the repo
  (`data_loaders/utils/array_geometry.py` has only circular/linear/CHiME3/LibriCSS helpers; the ASA2 generator is
  not published), so channel ordering can only be inferred by downloading ASA2 (17 × 10 GB parts + 2.6 GB — out of
  budget) or by asking the authors. `n_mics: 4`, `channels: [0,1,2,3]`, `ref_channel: 0`
  (`logs/version_ASA_CoI/config.yaml:51,64-69`).
- **Sample rate 16 kHz** (`config.yaml:124`; paper §3.1 "All datasets were set to a 16 kHz sampling rate and a
  4-second duration").
- **Duration: fixed 4.0 s = 64 000 samples.** `audio_time_len: [4.0, 4.0, 4.0]` (`config.yaml:126-129`);
  `GaborSTFT(n_fft=640, n_hop=320, num_frames=201)` (`config.yaml:70-76`) → 321 bins × 201 frames; the DoA/SED heads
  time-pool 201 → 40 frames (`Subdecoders.py:23` `pool_size=[[8,5],[8,1]]`; `ClassNet` `pool_size_t` product 64 in
  time... see §3) and `ChainOfInference.interp_T` is a hard-wired `ConvTranspose1d(k=6, s=5)` 40 → 201
  (`DeepASA.py:121`), so **other lengths will not shape-match**. Chunk our 4 s windows exactly, or resample 48 kHz → 16 kHz.
- **STFT front-end:** learnable Gabor window (`models/io/stft.py:84-160`): per-frame `mu, sigma` from a Conv1d on
  the waveform, Gaussian window of `n_fft=640`, zero-pad 320 each side, `unfold` hop 320, rFFT; iSTFT is a plain
  Hann `torch.istft` (`stft.py:150-160`). Parameters are frozen and live in the ckpt under `stft.*`.
- **Normalisation:** `Norm(mode='frequency')` — every channel divided by the per-frequency mean magnitude of the
  reference channel 0 (`models/io/norm.py:32-44`); inverse applied to outputs. Input scale is therefore
  irrelevant, but the **relative inter-channel gains must be physically consistent with a 4.2 cm open array**.
- **Number of sources:** `n_srcs: 5` output slots (`config.yaml:50`); ASA2 has 2–5 foreground sources + one diffuse
  TAU-SNoise background at 6–30 dB SNR (dataset card); 13 classes (Pixabay/FSD50K/Librispeech/MUSDB18/Vocalsound).
  No conditioning of any kind — pure MIMO blind separation. Source count is inferred from the on/off + DoA-norm
  activity mask (§3).
- Labels (only needed for their metric path): `info/<id>.csv` rows `frame(100 ms), src_idx, class, azi_deg, ele_deg`
  converted to Cartesian with `ele_rad = (ele-90)°` and `azi_rad = azi°` (`data_loaders/AuditorySceneAnalysis.py:149-162`),
  i.e. x = cos(az)cos(el), y = sin(az)cos(el), z = sin(el), 40 frames per 4 s, right-handed, z up.

## 3. Output contract

`TrainModule.forward(x)` (`SharedTrainer.py:122-151`) with `x: [B, 4, 64000]` returns
`yr_hat, yr_ane_hat, yr_rev_hat, yn_hat, cls_out, sed_out, doa_out, onoff_out`:

- `yr_hat` **`[B, 4, 5, 64000]` = `[B, M, Spk, N]`**: MIMO reverberant stems for all 4 mics
  (`process_output`, `SharedTrainer.py:112-120`; `sep_out = ane_out + rev_out`, `DeepASA.py:107`). Their metrics
  use channel `ref_channel = 0` (`yr = y[:, :, 0, :]`); the direct-path stem `yr_ane_hat` and reverberant part
  `yr_rev_hat` are also returned (`audio_mode: ane_rev`), plus a noise estimate `yn_hat [B, 4, 64000]`.
- `doa_out` **`[B, 5, 40, 3]`**: per-slot, per-100 ms Cartesian DoA, `tanh`-bounded (`Subdecoders.py:51-55`),
  **not unit-normalised**; the norm doubles as activity (`||doa|| > 0.5`).
- `onoff_out` `[B, 5, 40]` logits; **activity/existence = `(sigmoid(onoff) > 0.5) & (||doa|| > 0.5)`**
  (`SharedTrainer.py:268` and `DeepASA.py:136`). A slot with no active frame = "no source". The paper reports the
  source-count from this mask.
- `cls_out` `[B, 5, 13]` class logits; `sed_out` `[B, 5, 40, 13]` (softmax).
- Order of the 5 slots is arbitrary; their evaluation PIT-matches slots to references using SA-SDR on channel 0
  (`sep_loss(... reorder=True)`, `SharedTrainer.py:366-367`) and then applies the same permutation to DoA/class
  outputs (`pit_permutate`, lines 385-396). Scale is recovered against the mixture for SI losses
  (`recover_scale`, `metrics.py:217`; here `neg_sa_sdr` is scale-dependent so the flag is off), and
  `predict_step` peak-normalises to ≤ 1 (`SharedTrainer.py:524-528`).

## 4. Deps & gaps

**Code defects at HEAD (must patch; all four already applied in `DeepASA_patched/`):**

| defect | where | fix |
|---|---|---|
| `IndentationError` — `class AttentiveStatsPool` header indented inside `DoANet`, body at same indent | `models/arch/Subdecoders.py:66` (issue #2 flagged it; unfixed) | dedent header to column 0 |
| `from models.arch.mamba_ssm.modules.block import Block` — vendored dir absent | `DeepASA.py:19`, `Subdecoders.py:14` | shim re-exporting `mamba_ssm.modules.block.Block` |
| `flash_attn_func` in bf16 (Turing unsupported; bf16 unsupported); also `dropout_p=0.1` passed even in eval | `DeepASA.py:23,217-218,254-255`, `Subdecoders.py:12`, `ATST.py:11` (import only) | SDPA shim `models/arch/flash_shim.py` (fp32, dropout 0) |
| `mamba_ssm 2.2.x` imports `transformers.generation.GreedySearchDecoderOnlyOutput` (gone in transformers 5.x) | `mamba_ssm/utils/generation.py:14` | venv-local `transformers==4.46.3` |
| ATST loader asserts hard-coded `/project/DeepASA/models/arch/atst_as_strong.ckpt` when `atst_path=None` | `models/arch/ATST.py:378-382`, called from `ClassNet.__init__` (`Subdecoders.py:115`) | `return` when path is None — ATST weights are inside the DeepASA state_dict (verified in §7) |
| `test_step` uses `y` with `y = y_ane + y_rev` commented out → `NameError` | `SharedTrainer.py:349-350` | not needed if we write our own driver |
| `predict_step` unpacks 2 of 8 forward outputs | `SharedTrainer.py:513` | same |

**Third-party (from `requirements_.txt`, a 300-line conda dump pinned to torch 2.3.1/cu12.1/py3.8):**
actually imported by the ASA2 inference path: `torch`, `einops`, `mamba_ssm` (Mamba2Simple + triton RMSNorm +
Block), `causal_conv1d` (optional fast path), `flash_attn` (patched out), `loralib`, `transformers` (`ASTModel`
import only), `pytorch_lightning`/`lightning`, `jsonargparse` (CLI only), `torchmetrics`, `natsort`, `soundfile`,
`librosa`, `scipy`, `sklearn`, `pesq` (their CPU metrics only).

**Local env** (`/usr/bin/python3` 3.12.3, torch 2.5.1+cu121, 2× RTX 2080 Ti 11 GB, driver 535, no `nvcc`):
- already present: torch/torchaudio 2.5.1, torchmetrics 1.8.2, einops 0.8.1, transformers 5.9.0 (repo pins 4.42.3 —
  only `ASTModel` is imported, unused at runtime), pytorch_lightning 2.5.5, lightning 2.6.5, sklearn, soundfile,
  librosa, scipy, numpy 2.4.
- missing → installed into `venv_deepasa` (see §7 for import verification): `mamba_ssm 2.2.6.post3`
  (prebuilt `cu12torch2.5cxx11abiFALSE-cp312`, 533 MB), `causal_conv1d 1.6.0` (287 MB), `loralib`, `jsonargparse`, `natsort`.
- **not installable/usable:** `flash_attn` — wheels exist for torch2.5/cp312 (v2.8.x) but FlashAttention-2 supports
  only Ampere/Ada/Hopper and bf16 needs Ampere+ (upstream README lines 145-146); on the 2080 Ti it must be replaced
  by `F.scaled_dot_product_attention` (done in the shim). `pesq` needs a C build — skip (we use our own metrics).
- **Open risk:** `Mamba2Simple` (`DeepASA.py:269`, `headdim=16, expand=4, d_state=16`) runs on triton SSD kernels;
  Turing (sm_75) lacks bf16, fp32 should work but is unverified here (no GPU run was allowed). If it fails, the
  fallback is the pure-PyTorch `ssd_minimal` reference path — slower but exact.

## 5. Minimal inference recipe (for our data)

The repo's own entry point is `python SharedTrainer.py test --config=logs/version_ASA_CoI/config.yaml
--ckpt_path=<last.ckpt> --data.batch_size=[1,1] --trainer.devices=[0]` (README §Inference; issue #3), which needs an
ASA2-layout directory (`<asa_dir>/test/{mixed,reverb,anechoic,info}`, `AuditorySceneAnalysis.py:47-100`) and the
broken `test_step`. For our mixtures, bypass Lightning and drive the module directly (all shapes at 16 kHz, 64 000 samples):

```python
import sys, torch; sys.path.insert(0, 'DeepASA_patched')
from models.arch.DeepASA import DeepASA
from models.io.stft import GaborSTFT
from models.io.norm import Norm
arch = DeepASA(audio_mode='ane_rev', class_mode='cls-sed', onoff_mode='onoff', n_srcs=5, n_mics=4, n_cls=13,
               n_layers=6, att_dim=64, hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1, dropout=0.1,
               eps=1e-5, use_lora=False, freezed_modelues=[])            # config.yaml:44-63
stft, norm = GaborSTFT(640, 320, 201, 640), Norm('frequency')             # config.yaml:70-80
sd = torch.load('ckpt/ASA2_CoI_last.ckpt', map_location='cpu', weights_only=True)['state_dict']
arch.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith('arch.')}, strict=True)
stft.load_state_dict({k[5:]: v for k, v in sd.items() if k.startswith('stft.')})
arch.eval().cuda(); stft.cuda()

x = tetra_mic_16k[None].cuda()                       # [1, 4, 64000] open tetrahedral array, r = 4.2 cm
with torch.no_grad():
    X, L = stft.stft(x)                              # [1, 4, 321, 201] complex   (SharedTrainer.py:131)
    X, npar = norm.norm(X, ref_channel=0)            # (SharedTrainer.py:133)
    X = torch.view_as_real(X.permute(0, 2, 3, 1)).reshape(1, 321, 201, 8)   # [B, F, T, 2M]
    sep, ane, rev, noise, cls_out, sed_out, doa_out, onoff = arch(X)          # DeepASA.py:79-109
    # sep: [B, F, T, 2*M*S] -> [B, M, S, F, T] complex -> iSTFT       (SharedTrainer.py:112-120)
    S = sep.reshape(1, 321, 201, 4, 5, 2)... # follow process_output() exactly; y_hat: [1, 4, 5, 64000]
    active = (torch.sigmoid(onoff) > 0.5) & (doa_out.norm(dim=-1) > 0.5)   # [1, 5, 40]
    n_src_hat = (active.any(-1)).sum()
    doa_unit = torch.nn.functional.normalize(doa_out, dim=-1)               # [1, 5, 40, 3] @ 10 Hz
```

Then PIT-match the 5 stems' channel-0 to our references (their convention: SA-SDR PIT, `models/io/loss.py:489-492`)
and carry the permutation to `doa_out`. Batch 1 per 4 s window is the safe setting (issue #3 reply asks for
`batch_size=[1,1]` because their DDP aggregation changed numbers). Wrap in `~/bin/oomguard`.

## 6. Risks / domain gaps vs our data (HOA-3 SN3D, 4 s, 48 kHz?, speech+music stems)

1. **Array format is the big one.** ASA2-trained weights expect raw signals of a 4-mic open tetrahedron at
   r = 4.2 cm (ITD/ILD-free, pure delays + reverberant mixing), not any SH representation. Two routes:
   (a) render our scenes directly to a tetrahedral array in our own synthesis pipeline (cleanest, but the mic
   orientation/ordering used by ASA2 is unpublished — a permutation/rotation mismatch would silently degrade DoA and
   possibly separation); (b) synthesise the array from our order-3 SN3D HOA via plane-wave expansion
   `P(k, r_q) = Σ_nm 4π iⁿ jₙ(kr) Y_nm(Ω_q) B_nm(k)` (open sphere). With N = 3 and r = 4.2 cm the truncation is
   accurate only up to f ≈ N·c/(2πr) ≈ 3.9 kHz; above that (up to the 8 kHz Nyquist) the array signals are wrong
   in a way the model has never seen. Either route needs a validation on ASA2 itself, which is 160 GB.
2. **Temporal contract:** 16 kHz and exactly 4.0 s; our 48 kHz (if so) must be resampled and windowed to 4 s.
   The 100 ms DoA frame rate is coarse next to our per-frame trajectories.
3. **Source cap J = 5 and 13-class prior**: the class head and CoI FiLM (`DeepASA.py:136-150`) gate the separation
   on *estimated* class/SED/DoA — a speech+music source outside their 13-class taxonomy (e.g. music genres,
   instruments) is scored through the wrong class embedding. Speech and singing/instrument classes do exist in ASA2
   (Librispeech, MUSDB18, Vocalsound), so this is a mild gap, not a blocker.
4. **Room/noise prior:** rooms 5–8 × 5–8 × 3–4 m, T60 0.2–0.6 s, diffuse TAU-SNoise 6–30 dB, 75 % moving
   sources at 0–3 m/s. Our T60/SNR ranges must be reported next to theirs.
5. **Numerical fidelity of the patches:** SDPA-fp32 vs flash-bf16 (tiny), and dropout: their attention applied
   `dropout_p=0.1` at test time (bug) — our patch removes it, which if anything helps them.
6. **Turing/Mamba2 uncertainty** (§4) and an 11 GB VRAM budget: 204.5 M params (fp32 ≈ 0.8 GB), of which two
   768-d 12-layer ATST copies (195.6 M) inside the two `ClassNet`s; batch 1 × 4 s should fit, unverified.
7. **Evaluation-protocol mismatch:** their SI-SDRi is on channel 0 vs the reverberant image, after SA-SDR PIT; DoA
   LE/LR use the DCASE SELD metrics with the on/off mask. We must state which of these we adopt.
8. **Reproducibility of the published number itself** (issue #3: 12.5 vs 11.2 dB, unresolved) — cite with care.
9. **Licence:** GPL-2.0 code — fine for research use; note it if any code is redistributed.

## 7. Checkpoint compatibility check (CPU, no inference)

**Download:** anonymous `curl` through the Drive interstitial succeeded — HTTP 200, `application/octet-stream`,
**1 666 175 274 bytes in 483 s** (~3.4 MB/s), PyTorch zip magic. No quota error today.

**Contents** (`torch.load(..., weights_only=True, mmap=True)` works — no pickled custom classes):
- top-level keys `epoch=27, global_step=46892, pytorch-lightning_version=2.3.3, state_dict, loops, callbacks,
  optimizer_states (637 tensors), lr_schedulers`; `hyper_parameters` is empty (config lives in `config.yaml`).
- `state_dict`: 894 fp32 tensors, **204.47 M params**: `stft.*` 6 tensors (Gabor window nets) + `arch.*` 888
  (`up_conv 4, blocks 336, object_conv 4, down_conv 2, reverb_conv 2, noise_conv 2, DOA_decoder 28,
  SED_decoder 230, CoI 280`).
- **ATST is embedded**: 276 tensors / **195.61 M params** under `*.atst.*` (two copies: `SED_decoder.atst` and
  `CoI.0.SED_decoder_CoI.atst`), leaving **8.82 M** non-ATST parameters. So the 1.3 GB `atst_as_strong.ckpt` is
  NOT needed for inference; the `ATST.load_atst` patch (§4) is safe. The 1.6 GB vs 436 MB gap is optimizer state.
- Key naming matches the current code layout (`arch.CoI.0.triple_att.sed_q_att.to_q.weight`,
  `arch.DOA_decoder.cnn.0.0.weight`, `stft.window_conv.weight`, ...); no `_orig_mod.` (compiled) prefixes.

**Strict key/shape match against the patched model** (venv, CPU, oomguard; `external/check_ckpt.py`):
instantiating `DeepASA(...)` with the `config.yaml:44-63` arguments plus `GaborSTFT(640,320,201,640)` gives
**204 427 300 + 41 154 = 204 468 454 parameters — exactly the checkpoint's count — and `load_state_dict` reports
0 missing, 0 unexpected, 0 shape mismatches** for both `arch.*` and `stft.*`. So the public weights correspond to
the current code (v1.1) once the four patches are applied, and the model builds without the ATST file.

**Venv verification:** `mamba_ssm 2.2.6.post3` + `causal_conv1d 1.6.0` prebuilt wheels install cleanly against the
system torch 2.5.1+cu121 / py3.12 (venv 1.2 GB). One extra conflict surfaced: `mamba_ssm` imports
`transformers.generation.GreedySearchDecoderOnlyOutput`, removed in transformers 5.x (system 5.9.0) → the venv
carries `transformers==4.46.3` + `tokenizers 0.20.3` (pure-python/prebuilt, ~15 MB). All patched modules import and
instantiate on CPU. **Not verified (forbidden here): a GPU forward pass** — i.e. whether Mamba2's triton SSD kernels
and the RMSNorm triton kernel run on sm_75, and peak VRAM at batch 1.
