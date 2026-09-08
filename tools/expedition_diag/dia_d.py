#!/usr/bin/env python3
"""Part D: per-channel lag search + two-channel/two-lag LS fit; W content profile for 45."""
import json, os, sys, numpy as np, soundfile as sf
from scipy import signal
from diag import read_w, pair_lag, corr, align, ROOT, SR
BASE = os.path.join(ROOT, "DIALOGUE/PRE_PROCESSED")

def shifted(x, lag, n):
    """y[k] = x[k+lag] for k in [0,n), zero outside."""
    y = np.zeros(n); k = np.arange(n); s = k + lag; ok = (s >= 0) & (s < len(x)); y[ok] = x[s[ok]]; return y

def fit2(L, R, w, lagL, lagR, n):
    A = np.stack([shifted(L, lagL, n), shifted(R, lagR, n)], 1); y = w[:n]
    coef, *_ = np.linalg.lstsq(A, y, rcond=None); yh = A @ coef
    return float(corr(yh, y)), [round(float(c), 4) for c in coef]

def _main():
  out = {}
  for sid in [int(x) for x in sys.argv[1].split(",")]:
      dry = sf.read(os.path.join(BASE, "dry", f"{sid}.wav"), always_2d=True, dtype='float64')[0]; L, R = dry[:, 0], dry[:, 1]; dm = dry.mean(1)
      w = read_w(os.path.join(BASE, "hoa", f"{sid}.wav")); n30 = min(SR*30, len(w))
      r = {"id": sid, "LR_corr30": round(corr(L[:n30], R[:n30]), 3),
           "L_rms_dB": round(20*np.log10(np.sqrt((L**2).mean())+1e-12), 1), "R_rms_dB": round(20*np.log10(np.sqrt((R**2).mean())+1e-12), 1),
           "W_rms_dB": round(20*np.log10(np.sqrt((w**2).mean())+1e-12), 1)}
      for nm, ch in (("mean", dm), ("L", L), ("R", R)):
          lg, pk = pair_lag(ch, w); r[f"{nm}_lag"] = int(lg); r[f"{nm}_corr30"] = round(pk, 4)
      # 2-ch fit at each channel's own lag, and at the common (mean) lag
      c_own, coef_own = fit2(L, R, w, r["L_lag"], r["R_lag"], n30); r["fit2_ownlags_corr30"] = round(c_own, 4); r["fit2_ownlags_coef"] = coef_own
      c_com, coef_com = fit2(L, R, w, r["mean_lag"], r["mean_lag"], n30); r["fit2_commonlag_corr30"] = round(c_com, 4); r["fit2_commonlag_coef"] = coef_com
      # full-scene version of the best fit
      nfull = int(np.nonzero(w)[0][-1]) + 1
      c_full, coef_full = fit2(L, R, w, r["L_lag"], r["R_lag"], nfull); r["fit2_ownlags_corr_full"] = round(c_full, 4); r["fit2_ownlags_coef_full"] = coef_full
      # residual of the 2-ch fit: is what's left dry-like (LTI) or additive? coherence of residual with L and R
      A = np.stack([shifted(L, r["L_lag"], nfull), shifted(R, r["R_lag"], nfull)], 1); coef, *_ = np.linalg.lstsq(A, w[:nfull], rcond=None)
      res = w[:nfull] - A @ coef; r["resid_energy_frac"] = round(float((res**2).sum() / (w[:nfull]**2).sum()), 4)
      f, Pr = signal.welch(res, SR, nperseg=4096); _, Pw = signal.welch(w[:nfull], SR, nperseg=4096)
      r["resid_vs_W_dB_bands"] = [round(float(10*np.log10(Pr[(f>=lo)&(f<hi)].sum()/Pw[(f>=lo)&(f<hi)].sum())), 1) for lo, hi in [(0,500),(500,2000),(2000,8000),(8000,24000)]]
      # W block-RMS profile (1024 blocks) summary: fraction of blocks < -100 dBFS while dry block > -60
      nb = nfull // 1024; wb = 20*np.log10(np.sqrt((w[:nb*1024].reshape(nb,1024)**2).mean(1))+1e-12)
      db = 20*np.log10(np.sqrt((shifted(dm, r["mean_lag"], nb*1024).reshape(nb,1024)**2).mean(1))+1e-12)
      r["frac_W_silent_while_dry_active"] = round(float(((wb < -100) & (db > -60)).mean()), 3)
      r["frac_W_active_while_dry_silent"] = round(float(((wb > -80) & (db < -90)).mean()), 3)
      r["W_block_p10_p50_p90"] = [round(float(x), 1) for x in np.percentile(wb, [10, 50, 90])]
      r["dry_block_p10_p50_p90"] = [round(float(x), 1) for x in np.percentile(db, [10, 50, 90])]
      out[sid] = r; print(sid, r, flush=True)
  json.dump(out, open(f"dia_D_{sys.argv[1].replace(',', '_')[:40]}.json", "w"))
if __name__ == '__main__': _main()
