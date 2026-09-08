# tools/deepasa — DeepASA transfer probe (E, docs/E_deepasa_prereg.md)

Runs the public DeepASA (Lee, Kwon & Choi, NeurIPS 2025; GitHub `donghoney0416/DeepASA`,
GPL-2.0; ASA2+CoI checkpoint from the authors' Google Drive) on the 200 synthetic
scenes of `runs/final_synth_A.json`, after converting our HOA3 mixtures to its input
contract. Nothing GPL is vendored into this repo: the patched model copy, the venv and
the checkpoint live in the session scratchpad (paths below).

## Files

| file | role |
|---|---|
| `hoa2tetra.py` | HOA3 (ACN/SN3D, v1 convention) -> 4 open-sphere omni mics on a regular tetrahedron, r = 4.2 cm, plane-wave expansion in the frequency domain; 24 mic-label permutations |
| `test_hoa2tetra.py` | unit checks: SN3D addition theorem, inter-mic delays vs geometry (<3 kHz, 16x upsampled x-corr), truncation band -> `runs/deepasa_hoa2tetra_test.json` |
| `deepasa_wrap.py` | loads the patched DeepASA + Gabor STFT + Norm from the checkpoint (strict) and reproduces `SharedTrainer.forward`/`process_output` without Lightning |
| `smoke.py` | step 1: one forward on random input on GPU0 -> `runs/deepasa_smoke.json` |
| `run_probe.py` | step 3: tuning (scenes 0-39 x 24 orderings) + report (scenes 40-199, chosen ordering) -> `runs/deepasa_probe_tuning.json`, `runs/deepasa_probe_report.json`; `--perm_fixed a b c d --micref` = post-hoc diagnostic pass (no re-tuning) that also scores the same stems against the anechoic image of each dry stem rendered at the physical mic DeepASA sees as channel 0 -> `runs/deepasa_probe_report_micref.json` |
| `report.py` | step 4: the four pre-registered paired comparisons (`boot` CIs) -> `runs/deepasa_probe_report.md` |
| `run.sh` | env wrapper: venv python on GPU0 under `~/bin/oomguard -m 10G -H 9G -n 15`, with the environment fixes below |
| `PROGRESS.md` | step log |

Reproduce: `tools/deepasa/run.sh tools/deepasa/smoke.py`; `python3 tools/deepasa/test_hoa2tetra.py`;
`tools/deepasa/run.sh tools/deepasa/run_probe.py --n 200 --n_tune 40 --perms all`; `tools/deepasa/run.sh tools/deepasa/run_probe.py --n 200 --n_tune 40 --perm_fixed 2 1 3 0 --micref --out_tuning /dev/null --out_report runs/deepasa_probe_report_micref.json`; `python3 tools/deepasa/report.py`.

Deviation from the prereg, flagged in the report: the pre-registered score (DeepASA channel-0 stem vs our origin-referenced dry stem) charges a geometric delay of up to ~2 samples @16 kHz because that channel is a mic 4.2 cm off-centre; the primary numbers are reported as pre-registered and a labelled post-hoc section adds the mic-referenced scoring.

## Out-of-repo artefacts (session scratchpad `S = <SCRATCH>/external`)

- `S/DeepASA` — clean clone, HEAD `8aceca7` (2026-04-15).
- `S/DeepASA_patched` — the copy actually imported (`DEEPASA_PATCHED` env var overrides). Patches:
  1. `models/arch/Subdecoders.py:66` — `class AttentiveStatsPool` header was indented inside `DoANet` (IndentationError at HEAD); dedented.
  2. `models/arch/mamba_ssm/modules/block.py` — the repo omits its vendored Mamba `Block`; shim subclasses `mamba_ssm.modules.block.Block` and overrides `forward` to `residual add -> RMSNorm -> mixer` without the `inference_params=` kwarg that `Mamba2Simple.forward` rejects.
  3. `models/arch/flash_shim.py` + import edits in `DeepASA.py`, `Subdecoders.py`, `ATST.py` — `flash_attn_func` (bf16, Ampere+ only) replaced by `F.scaled_dot_product_attention` in fp32 with dropout 0 (the original passed `dropout_p=0.1` even in eval).
  4. `models/arch/ATST.py:378` — `load_atst()` returns instead of asserting a hard-coded absolute checkpoint path when `atst_path is None`; the ATST weights (195.6 M of the 204.5 M params) are inside the DeepASA state_dict.
- `S/ckpt/ASA2_CoI_last.ckpt` — 1 666 175 274 bytes, Drive id `1i4dA0ThA20XP1N0_JgpbwtN00_DnaaeO`; `arch.*`/`stft.*` load with 0 missing / 0 unexpected / 0 shape mismatches (`S/check_ckpt.py`).
- `S/venv_deepasa` — `python3 -m venv --without-pip --system-site-packages` on the system torch 2.5.1+cu121 / py3.12; added prebuilt `mamba_ssm 2.2.6.post3` (cu12/torch2.5/cp312 wheel), `causal_conv1d 1.6.0`, `transformers 4.46.3` (mamba_ssm imports a symbol removed in transformers 5), `loralib`, `jsonargparse`, `natsort`.
- Environment fixes carried by `run.sh` (all outside the repo): `S/pyhdr/` (headers from `libpython3.12-dev` .deb, via `CPATH`, so triton can compile its runtime C helper), `S/cudalib/libcuda.so` (symlink, via `LIBRARY_PATH`), `TRITON_F32_DEFAULT=ieee` (the Mamba2 SSD kernels only compile for sm_75 with FMA lowering of fp32 dots).

## Conventions

- Input to DeepASA: `[1, 4, 64000]` raw mic pressure at 16 kHz (our scenes are already 16 kHz; sample 64001 dropped). Mic geometry LFU/RFD/LBD/RBU on cube vertices in the v1 frame; the ordering fed to the model is the tuning-selected permutation.
- Outputs used: mic-0 channel of the 5 slot stems (`sep = ane + rev`), `doa [5,40,3]` (tanh, unit-normalised here), `onoff [5,40]`; activity = `sigmoid(onoff)>0.5 & ||doa||>0.5` (their rule).
- Scoring mirrors `tools/eval_synth.py`: `pit_score` (SI-SDR from `tools/g1_check.py`) vs our dry stems; `deepasa_k` = top-k slots by activity fraction (ties by stem RMS); `deepasa_blind` = slots with any active frame; `frame_hungarian_deg` on the 50 Hz grid after nearest-frame interpolation of the 100 ms DoA.
