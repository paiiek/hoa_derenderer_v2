"""Thin wrapper around the patched DeepASA (ASA2+CoI) checkpoint.

Mirrors `SharedTrainer.TrainModule.forward` + `process_output` (DeepASA repo,
`SharedTrainer.py:112-151`) without Lightning, so a [1, 4, 64000] tensor of
raw tetrahedral-array mic signals at 16 kHz goes in and the five slots' stems,
DoA and on/off logits come out. The patched copy and the venv live OUTSIDE the
repo (GPL-2.0, not redistributed); see README.md for the paths and the patches.
"""
from __future__ import annotations

import os
import sys
import time

import torch

SCRATCH = "<SCRATCH>/external"
DEEPASA_PATCHED = os.environ.get("DEEPASA_PATCHED", os.path.join(SCRATCH, "DeepASA_patched"))
DEEPASA_CKPT = os.environ.get("DEEPASA_CKPT", os.path.join(SCRATCH, "ckpt", "ASA2_CoI_last.ckpt"))

SR = 16000
N_SAMPLES = 64000          # exactly 4.0 s: the heads are hard-wired to 201 STFT frames / 40 label frames
N_MICS, N_SRCS, N_CLS = 4, 5, 13
N_FFT, N_HOP, N_FRAMES = 640, 320, 201


def _import_deepasa():
    if DEEPASA_PATCHED not in sys.path:
        sys.path.insert(0, DEEPASA_PATCHED)
    from models.arch.DeepASA import DeepASA  # noqa: E402  (patched copy)
    from models.io.norm import Norm  # noqa: E402
    from models.io.stft import GaborSTFT  # noqa: E402
    return DeepASA, GaborSTFT, Norm


class DeepASAWrapper:
    """Load once, call `.run(x)` per 4 s window."""

    def __init__(self, device="cuda:0", ckpt=DEEPASA_CKPT):
        DeepASA, GaborSTFT, Norm = _import_deepasa()
        self.device = torch.device(device)
        # logs/version_ASA_CoI/config.yaml:44-80
        self.arch = DeepASA(audio_mode="ane_rev", class_mode="cls-sed", onoff_mode="onoff",
                            n_srcs=N_SRCS, n_mics=N_MICS, n_cls=N_CLS, n_layers=6, att_dim=64,
                            hidden_dim=256, n_head=4, emb_dim=64, emb_ks=4, emb_hs=1, dropout=0.1,
                            eps=1e-5, use_lora=False, freezed_modelues=[])
        self.stft = GaborSTFT(n_fft=N_FFT, n_hop=N_HOP, num_frames=N_FRAMES, win_len=N_FFT)
        self.norm = Norm(mode="frequency")
        sd = torch.load(ckpt, map_location="cpu", weights_only=True)["state_dict"]
        self.arch.load_state_dict({k[len("arch."):]: v for k, v in sd.items() if k.startswith("arch.")}, strict=True)
        self.stft.load_state_dict({k[len("stft."):]: v for k, v in sd.items() if k.startswith("stft.")}, strict=True)
        self.arch.to(self.device).eval()
        self.stft.to(self.device).eval()
        self.n_params = sum(p.numel() for p in self.arch.parameters())

    @torch.no_grad()
    def run(self, x: torch.Tensor):
        """x: [1, 4, 64000] float32 raw mic signals.

        Returns dict with
          stems:   [4, 5, 64000]  MIMO reverberant stems (sep = ane + rev), all mics
          doa:     [5, 40, 3]     tanh-bounded Cartesian DoA per 100 ms frame
          onoff:   [5, 40]        logits
          cls:     [5, 13]        class logits
          sed:     [5, 40, 13]    softmax
        """
        assert x.shape == (1, N_MICS, N_SAMPLES), x.shape
        x = x.to(self.device, torch.float32)
        X, stft_paras = self.stft.stft(x)                                   # [B, M, F, T] complex
        B, C, F, T = X.shape
        X, norm_paras = self.norm.norm(X, ref_channel=0)                   # SharedTrainer.py:133
        X = X.permute(0, 2, 3, 1)                                           # B, F, T, M
        X = torch.view_as_real(X).reshape(B, F, T, -1)                      # B, F, T, 2M
        sep_out, ane_out, rev_out, noise_out, cls_out, sed_out, doa_out, onoff_out = self.arch(X)
        stems = self._process_output(sep_out, B, C, F, T, norm_paras, stft_paras)   # [B, M, S, N]
        return {"stems": stems[0].float().cpu(), "doa": doa_out[0].float().cpu(),
                "onoff": onoff_out[0].float().cpu(), "cls": cls_out[0].float().cpu(),
                "sed": sed_out[0].float().cpu()}

    def _process_output(self, output, B, C, F, T, norm_paras, stft_paras):
        # SharedTrainer.py:112-120, verbatim semantics
        output = output.reshape(B, F, T, C, -1).permute(0, 3, 1, 2, 4).contiguous().reshape(B * C, F, T, -1)
        if not torch.is_complex(output):
            output = torch.view_as_complex(output.float().reshape(B * C, F, T, -1, 2))   # [BC, F, T, Spk]
        output = output.permute(0, 3, 1, 2).reshape(B, C, -1, F, T)                       # [B, M, Spk, F, T]
        outs = []
        for i in range(C):
            outs.append(self.stft.istft(self.norm.inorm(output[:, i], norm_paras), stft_paras))
        return torch.stack(outs, dim=1)                                                    # [B, M, Spk, N]


def activity_mask(doa: torch.Tensor, onoff: torch.Tensor) -> torch.Tensor:
    """DeepASA's own existence rule (SharedTrainer.py:268 / DeepASA.py:136): [5, 40] bool."""
    return (torch.sigmoid(onoff) > 0.5) & (torch.norm(doa, dim=-1) > 0.5)


if __name__ == "__main__":
    t0 = time.time()
    w = DeepASAWrapper()
    print("loaded", w.n_params, "params in", round(time.time() - t0, 1), "s")
