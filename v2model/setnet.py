"""Set-prediction HOA de-renderer.

    HOA (B, C, T) --STFT--> (B, 2C, T', F) --GridNet x L--> z (B, D, T', F)
        --> N_q learned queries cross-attend the frame summary of z
        --> per query: existence logit, per-frame unit direction, complex stem spectrum

The two discrete decisions v1 found to be the bottleneck -- how many sources, and
which frame belongs to which source -- are not made by a rule here. They are the
Hungarian matching inside the loss (`set_loss`): a query is trained to exist only
when it wins a target, and its trajectory and stem are trained against that
target's whole trajectory and stem, so continuity across frames is what the query
represents rather than something a linker has to recover afterwards.

Stems are produced by complex spectral mapping from a query-FiLMed copy of z
(the TF-GridNet output style), not by a mask on W: with 16 input channels the
network can steer, and a mask on the omni channel could not.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from scipy.optimize import linear_sum_assignment

from .gridnet_block import GridNetBlock

EPS = 1e-8


class STFT(nn.Module):
    def __init__(self, n_fft=512, hop=128):
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        self.register_buffer("win", torch.hann_window(n_fft))

    def forward(self, x):                      # (B, C, T) -> (B, C, T', F) complex
        B, C, T = x.shape
        X = torch.stft(x.reshape(B * C, T), self.n_fft, self.hop, window=self.win,
                       return_complex=True, center=True)
        return X.reshape(B, C, X.shape[-2], X.shape[-1]).transpose(-1, -2)

    def inverse(self, X, length):              # (B, N, T', F) complex -> (B, N, T)
        B, N = X.shape[:2]
        x = torch.istft(X.reshape(B * N, X.shape[2], X.shape[3]).transpose(-1, -2),
                        self.n_fft, self.hop, window=self.win, length=length, center=True)
        return x.reshape(B, N, -1)


class QueryDecoderLayer(nn.Module):
    """DETR-style pre-norm decoder layer. The learned query embedding `pos` is added to
    q/k of self-attention and to q of cross-attention at EVERY layer, so the layer can
    never become a query-invariant function (the collapse seen in runs/setA, 2026-08-26:
    the plain nn.TransformerDecoder, fed the 0.02-scale queries once at its input, mapped
    all six queries to the same output and the set loss degenerated to a 1-slot model)."""

    def __init__(self, d, n_head=4, ff=256):
        super().__init__()
        self.sa = nn.MultiheadAttention(d, n_head, batch_first=True)
        self.ca = nn.MultiheadAttention(d, n_head, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, ff), nn.GELU(), nn.Linear(ff, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)

    def forward(self, x, pos, mem):
        h = self.n1(x); qk = h + pos
        x = x + self.sa(qk, qk, h, need_weights=False)[0]
        h = self.n2(x)
        x = x + self.ca(h + pos, mem, mem, need_weights=False)[0]
        return x + self.ff(self.n3(x))


class SetDerenderer(nn.Module):
    def __init__(self, n_ch=16, n_queries=6, n_fft=512, hop=128, emb_dim=48,
                 n_layers=4, lstm_hidden=128, attn_heads=4, attn_qk=256,
                 emb_ks=4, emb_hs=1, q_dim=128, dec_layers=2, ckpt=True):
        super().__init__()
        self.ckpt = ckpt
        self.n_ch, self.n_queries, self.q_dim = n_ch, n_queries, q_dim
        self.stft = STFT(n_fft, hop)
        n_freqs = n_fft // 2 + 1
        self.conv = nn.Sequential(nn.Conv2d(2 * n_ch, emb_dim, (3, 3), padding=(1, 1)),
                                  nn.GroupNorm(1, emb_dim, eps=1e-5))
        self.blocks = nn.ModuleList([
            GridNetBlock(emb_dim, emb_ks, emb_hs, n_freqs, lstm_hidden, n_head=attn_heads,
                         approx_qk_dim=attn_qk, activation="prelu", eps=1e-5)
            for _ in range(n_layers)])
        # frame summary for the query decoder
        self.frame_proj = nn.Linear(emb_dim * n_freqs, q_dim)
        self.queries = nn.Parameter(torch.randn(n_queries, q_dim))       # query pos, std 1
        self.dec_layers = nn.ModuleList([QueryDecoderLayer(q_dim, 4, q_dim * 2) for _ in range(dec_layers)])
        self.dec_norm = nn.LayerNorm(q_dim)
        self.exist = nn.Linear(q_dim, 1)
        self.dir_mlp = nn.Sequential(nn.Linear(2 * q_dim, q_dim), nn.PReLU(), nn.Linear(q_dim, 3))
        self.film = nn.Linear(q_dim, 2 * emb_dim)
        self.out = nn.Sequential(nn.Conv2d(emb_dim, emb_dim, 1), nn.PReLU(),
                                 nn.Conv2d(emb_dim, 2, (3, 3), padding=(1, 1)))

    def forward(self, x):
        """x: (B, C, T) float. Returns dict with
        exist (B,Nq) logits, dirs (B,Nq,T',3) unit, stems (B,Nq,T) time-domain."""
        B, C, T = x.shape
        std = x.std(dim=(1, 2), keepdim=True).clamp_min(EPS)
        x = x / std
        X = self.stft(x)                                           # (B,C,T',F)
        z = torch.cat([X.real, X.imag], 1)                         # (B,2C,T',F)
        z = self.conv(z)
        for b in self.blocks:                                      # (B,D,T',F)
            z = checkpoint(b, z, use_reentrant=False) if (self.training and self.ckpt) else b(z)
        Bz, D, Tf, Fr = z.shape
        u = self.frame_proj(z.permute(0, 2, 1, 3).reshape(Bz, Tf, D * Fr))   # (B,T',q)
        pos = self.queries.unsqueeze(0).expand(Bz, -1, -1)
        q = torch.zeros_like(pos)                                             # DETR: content starts at 0
        for lyr in self.dec_layers:
            q = lyr(q, pos, u)
        q = self.dec_norm(q) + pos                                            # (B,Nq,q); identity kept for the heads
        exist = self.exist(q).squeeze(-1)
        # per-frame direction
        h = torch.cat([q.unsqueeze(2).expand(-1, -1, Tf, -1),
                       u.unsqueeze(1).expand(-1, self.n_queries, -1, -1)], -1)
        d = self.dir_mlp(h)
        dirs = d / d.norm(dim=-1, keepdim=True).clamp_min(EPS)               # (B,Nq,T',3)
        # stems: FiLM z per query, map to complex spectrum
        g, bta = self.film(q).chunk(2, dim=-1)                                # (B,Nq,D)
        zq = z.unsqueeze(1) * (1 + g[..., None, None]) + bta[..., None, None]  # (B,Nq,D,T',F)
        S = self.out(zq.reshape(Bz * self.n_queries, D, Tf, Fr))              # (BNq,2,T',F)
        S = torch.complex(S[:, 0], S[:, 1]).reshape(Bz, self.n_queries, Tf, Fr)
        stems = self.stft.inverse(S, T) * std                                  # (B,Nq,T)
        return {"exist": exist, "dirs": dirs, "stems": stems, "n_frames": Tf, "hop": self.stft.hop}


# ----------------------------------------------------------------------------- loss

def si_sdr(est, ref, eps=EPS):
    """(..., T) -> (...) in dB. Zero-mean, scale-invariant."""
    est = est - est.mean(-1, keepdim=True)
    ref = ref - ref.mean(-1, keepdim=True)
    a = (est * ref).sum(-1, keepdim=True) / ((ref ** 2).sum(-1, keepdim=True) + eps)
    proj = a * ref
    return 10 * torch.log10(((proj ** 2).sum(-1) + eps) / (((est - proj) ** 2).sum(-1) + eps))


def unit_from_deg(az, el):
    a, e = torch.deg2rad(az), torch.deg2rad(el)
    return torch.stack([torch.cos(e) * torch.cos(a), torch.cos(e) * torch.sin(a), torch.sin(e)], -1)


def ctrl_to_frames(az, el, n_frames, sr=16000, hop=128, ctrl_fps=50.0):
    """(K, C_ctrl) control-rate angles -> (K, T', 3) unit vectors at STFT frame centres, NaN-> mask."""
    t = torch.arange(n_frames, device=az.device) * hop / sr
    idx = torch.clamp(torch.round(t * ctrl_fps).long(), 0, az.shape[-1] - 1)
    a, e = az[..., idx], el[..., idx]
    ok = torch.isfinite(a) & torch.isfinite(e)
    u = unit_from_deg(torch.nan_to_num(a), torch.nan_to_num(e))
    return u, ok


def pair_costs(out, dry, az, el, valid, w_ang=1.0, w_sdr=1.0):
    """Per item: cost (Nq, K) plus the per-pair losses used after matching."""
    B, Nq, T = out["stems"].shape
    K = dry.shape[1]
    Tf = out["n_frames"]
    sdr = si_sdr(out["stems"].unsqueeze(2), dry.unsqueeze(1))              # (B,Nq,K)
    u_true, ok = ctrl_to_frames(az, el, Tf, hop=out["hop"])                               # (B,K,Tf,3)
    cos = (out["dirs"].unsqueeze(2) * u_true.unsqueeze(1)).sum(-1)          # (B,Nq,K,Tf)
    okf = ok.unsqueeze(1).float()
    ang = ((1 - cos) * okf).sum(-1) / okf.sum(-1).clamp_min(1.0)            # (B,Nq,K) in [0,2]
    logp = F.logsigmoid(out["exist"]).unsqueeze(2)                          # (B,Nq,1)
    cost = w_sdr * (-sdr / 10.0) + w_ang * ang - logp                       # (B,Nq,K)
    return cost, sdr, ang


def set_loss(out, dry, az, el, valid, w_ang=2.0, w_exist=1.0, cost_kind="full"):
    """Hungarian-matched loss. Returns (loss, stats).

    cost_kind: 'full' = DETR-style cost (stem SI-SDR + angle + existence log-prob);
               'pit'  = stem-only cost, i.e. uPIT over the queries -- the ablation that
                        asks whether the existence/trajectory terms in the MATCHING
                        (not just in the loss) buy anything.
               'fixed'= NO matching at all (DeepASA-style ordered slots): the true
                        sources are sorted by descending dry-stem energy and source i
                        is handed to query i; queries beyond k get existence target 0.
                        The cost matrix is still the 'full' one, but only its matched
                        entries are read, so the stats stay comparable.
    """
    if cost_kind == "pit":
        cost, sdr, ang = pair_costs(out, dry, az, el, valid, w_ang=0.0)
        cost = -sdr / 10.0
    else:
        cost, sdr, ang = pair_costs(out, dry, az, el, valid)
    B, Nq, K = cost.shape
    tgt_exist = torch.zeros_like(out["exist"])
    l_sdr, l_ang, n = 0.0, 0.0, 0
    m_sdr, m_ang = [], []
    cost_np = cost.detach().cpu().numpy()
    for b in range(B):
        k = int(valid[b].sum().item())
        if k == 0:
            continue
        if cost_kind == "fixed":
            # deterministic slot order: loudest dry source first. Ties broken by index
            # (np.argsort is stable with kind='stable'), so the assignment is a pure
            # function of the batch and never depends on the model.
            e = (dry[b, :k].detach().float() ** 2).sum(-1).cpu().numpy()
            order = np.argsort(-e, kind="stable")
            m = min(Nq, k)
            r, c = np.arange(m), order[:m]
        else:
            r, c = linear_sum_assignment(cost_np[b, :, :k])
        r_t, c_t = torch.as_tensor(r, device=cost.device), torch.as_tensor(c, device=cost.device)
        tgt_exist[b, r_t] = 1.0
        l_sdr = l_sdr - sdr[b, r_t, c_t].sum()
        l_ang = l_ang + ang[b, r_t, c_t].sum()
        n += k
        m_sdr.append(sdr[b, r_t, c_t].detach())
        m_ang.append(ang[b, r_t, c_t].detach())
    n = max(n, 1)
    l_exist = F.binary_cross_entropy_with_logits(out["exist"], tgt_exist)
    loss = l_sdr / n + w_ang * l_ang / n + w_exist * l_exist
    with torch.no_grad():
        msd = torch.cat(m_sdr).mean().item() if m_sdr else float("nan")
        mang = torch.cat(m_ang).mean().item() if m_ang else float("nan")
        ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, 1.0 - mang)))) if m_ang else float("nan")
        k_hat = (out["exist"] > 0).sum(1).float()
        k_acc = (k_hat == valid.sum(1)).float().mean().item()
        # query diversity: mean pairwise SI-SDR between the queries' own stems (dB).
        # ~identical stems -> >60 dB -> the set head has collapsed to one slot.
        st = out["stems"].detach()
        pp = si_sdr(st.unsqueeze(2), st.unsqueeze(1))
        off = ~torch.eye(Nq, dtype=torch.bool, device=pp.device)
        qdiv = pp[:, off].mean().item()
    return loss, {"si_sdr": msd, "ang_deg": ang_deg, "exist_bce": l_exist.item(), "k_acc": k_acc,
                  "qdiv_db": qdiv}
