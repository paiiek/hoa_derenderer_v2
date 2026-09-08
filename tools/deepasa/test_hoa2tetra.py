"""Unit checks for hoa2tetra (step 2 of docs/E_deepasa_prereg.md).

1. Delay geometry: encode a band-limited (< 3 kHz) noise plane wave with the v1
   encoder from several directions, synthesise the 4 mics, and check that the
   cross-correlation lag of mic q against mic 0 equals r (cosγ_q − cosγ_0) / c
   (sub-sample, on 16x upsampled signals) to within 0.25 samples at 16 kHz.
   Also checks the sign directly (mic facing the source leads the origin).
2. Truncation band: exact e^{ikr cosγ} vs the order-3 expansion; reports the
   lowest frequency where the mean / max relative error crosses −10 dB.
3. Addition-theorem identity for the v1 SN3D SH (guards the (2n+1) factor).
Run:  python tools/deepasa/test_hoa2tetra.py   (system python is enough)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from scipy.signal import resample_poly, butter, sosfiltfilt
from scipy.special import eval_legendre

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from hoa2tetra import (C_SOUND, ORDER, R_MIC, TETRA, EVEN_PERMS, MIC_PERMS, hoa_to_tetra,  # noqa: E402
                       plane_wave_exact, transfer_matrix, mic_angles)
from spatial.conventions import encode, sh_matrix  # noqa: E402  (v1, path set by hoa2tetra)

SR = 16000
UP = 16


def unit(az_deg, el_deg):
    a, e = np.radians(az_deg), np.radians(el_deg)
    return np.array([np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)])


def xcorr_lag(a, b, max_lag):
    """lag l (in samples of a/b) maximising Σ a[t+l] b[t]; parabolic refinement."""
    lags = np.arange(-max_lag, max_lag + 1)
    c = np.array([np.dot(a[max(0, l):len(a) + min(0, l)], b[max(0, -l):len(b) + min(0, -l)]) for l in lags])
    i = int(np.argmax(c))
    if 0 < i < len(c) - 1:
        y0, y1, y2 = c[i - 1], c[i], c[i + 1]
        d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2) if (y0 - 2 * y1 + y2) != 0 else 0.0
        return lags[i] + d
    return float(lags[i])


def test_delays(rng):
    sos = butter(8, 3000 / (SR / 2), output="sos")
    n = SR * 2
    src = sosfiltfilt(sos, rng.standard_normal(n))
    dirs_deg = [(0, 0), (90, 0), (-45, 30), (180, -20), (37, 61), (-120, -50)]
    worst = 0.0
    rows = []
    for az, el in dirs_deg:
        hoa = encode(src, np.radians(az), np.radians(el), ORDER)                # (T, 16) v1 encoder
        p = hoa_to_tetra(hoa, SR)                                                 # (T, 4)
        pu = resample_poly(p, UP, 1, axis=0)
        s_u = resample_poly(src, UP, 1)
        cosg = TETRA @ unit(az, el)
        exp_adv = R_MIC * cosg / C_SOUND * SR * UP                                # samples (upsampled), advance
        for q in range(4):
            # mic q vs the origin (the dry source): p_q(t) = s(t + τ_q) -> lag maximising Σ p_q[t+l] s[t] is -τ_q
            lag_origin = xcorr_lag(pu[:, q], s_u, 6 * UP)
            got_adv = -lag_origin
            err = abs(got_adv - exp_adv[q]) / UP                                  # samples @ 16 kHz
            worst = max(worst, err)
            # mic q vs mic 0 (relative, what the model can see)
            lag_rel = xcorr_lag(pu[:, q], pu[:, 0], 6 * UP)
            exp_rel = -(exp_adv[q] - exp_adv[0])
            err_rel = abs(lag_rel - exp_rel) / UP
            worst = max(worst, err_rel)
            rows.append({"az": az, "el": el, "q": q, "advance_expected_samp": float(exp_adv[q] / UP),
                         "advance_got_samp": float(got_adv / UP), "rel_lag_expected": float(exp_rel / UP),
                         "rel_lag_got": float(lag_rel / UP)})
    ok = worst < 0.25
    print(f"[delays] worst abs error {worst:.3f} samples @16k ({worst / SR * 1e6:.1f} us) -> {'PASS' if ok else 'FAIL'}")
    for r in rows[:8]:
        print("   ", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
    return ok, worst, rows


def test_truncation(rng, n_dirs=200):
    freqs = np.linspace(50, SR / 2, 1600)
    M = transfer_matrix(freqs)                                                      # (F, Q, 16)
    az = rng.uniform(-np.pi, np.pi, n_dirs)
    el = np.arcsin(rng.uniform(-1, 1, n_dirs))
    errs = []
    for a, e in zip(az, el):
        y = sh_matrix(a, e, ORDER)                                                  # (16,)
        h = M @ y                                                                   # (F, Q)
        h_ex = plane_wave_exact(freqs, unit(np.degrees(a), np.degrees(e)))
        errs.append(np.abs(h - h_ex))                                               # |exact| = 1
    errs = np.stack(errs)                                                           # (dirs, F, Q)
    mean_db = 20 * np.log10(errs.mean(axis=(0, 2)) + 1e-12)
    max_db = 20 * np.log10(errs.max(axis=(0, 2)) + 1e-12)
    f_mean = float(freqs[np.argmax(mean_db > -10)]) if (mean_db > -10).any() else None
    f_max = float(freqs[np.argmax(max_db > -10)]) if (max_db > -10).any() else None
    f_mean20 = float(freqs[np.argmax(mean_db > -20)]) if (mean_db > -20).any() else None
    kr_N = ORDER * C_SOUND / (2 * np.pi * R_MIC)
    print(f"[truncation] N={ORDER}, r={R_MIC} m: kr=N at {kr_N:.0f} Hz; mean err crosses -20 dB at {f_mean20:.0f} Hz, "
          f"-10 dB at {f_mean:.0f} Hz; max-over-dirs/mics err crosses -10 dB at {f_max:.0f} Hz; "
          f"mean err at 3 kHz {np.interp(3000, freqs, mean_db):.1f} dB, at 8 kHz {np.interp(8000, freqs, mean_db):.1f} dB")
    return {"f_kr_eq_N": kr_N, "f_mean_err_-20dB": f_mean20, "f_mean_err_-10dB": f_mean, "f_max_err_-10dB": f_max,
            "mean_err_db_at": {str(f): float(np.interp(f, freqs, mean_db)) for f in (1000, 2000, 3000, 4000, 6000, 8000)}}


def test_addition_theorem(rng):
    """Σ_m Y^{SN3D}_nm(Ω1) Y^{SN3D}_nm(Ω2) == P_n(cos γ) for the v1 SH -> the (2n+1) factor is right."""
    worst = 0.0
    for _ in range(50):
        a1, a2 = rng.uniform(-np.pi, np.pi, 2)
        e1, e2 = np.arcsin(rng.uniform(-1, 1, 2))
        y1, y2 = sh_matrix(a1, e1, ORDER), sh_matrix(a2, e2, ORDER)
        cosg = unit(np.degrees(a1), np.degrees(e1)) @ unit(np.degrees(a2), np.degrees(e2))
        for n in range(ORDER + 1):
            s = sum(y1[n * n + n + m] * y2[n * n + n + m] for m in range(-n, n + 1))
            worst = max(worst, abs(s - eval_legendre(n, cosg)))
    ok = worst < 1e-9
    print(f"[addition theorem] worst |Σ_m Y Y - P_n| = {worst:.2e} -> {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    rng = np.random.default_rng(0)
    az, el = mic_angles()
    print("[geometry] mics (az, el) deg:", np.degrees(np.stack([az, el], 1)).round(2).tolist(),
          "| pairwise |d| =", np.round(np.linalg.norm(TETRA[0] - TETRA[1]) * R_MIC * 100, 3), "cm;",
          len(MIC_PERMS), "perms,", len(EVEN_PERMS), "even")
    ok1 = test_addition_theorem(rng)
    ok2, worst, rows = test_delays(rng)
    trunc = test_truncation(rng)
    res = {"addition_theorem_pass": bool(ok1), "delay_pass": bool(ok2), "delay_worst_err_samples": float(worst), "truncation": trunc}
    os.makedirs(os.path.join(ROOT, "runs"), exist_ok=True)
    json.dump(res, open(os.path.join(ROOT, "runs", "deepasa_hoa2tetra_test.json"), "w"), indent=1)
    print("ALL PASS" if (ok1 and ok2) else "FAILURES")
    sys.exit(0 if (ok1 and ok2) else 1)


if __name__ == "__main__":
    main()
