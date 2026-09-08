"""HOA (order 3, ACN/SN3D, v1 convention) -> 4 open-sphere omni mics on a regular tetrahedron.

Plane-wave expansion, open sphere of radius r, evaluated in the frequency domain.
With the v1 real SH Y^{SN3D}_nm (no Condon-Shortley; `spatial/conventions.py`) a
sound field whose ambisonic channels are B_nm(k) = ∫ a(Ω) Y^{SN3D}_nm(Ω) dΩ has
pressure at position r Ω_q

    P(k, r Ω_q) = Σ_n  i^n (2n+1) j_n(kr) Σ_m Y^{SN3D}_nm(Ω_q) B_nm(k).

This is the textbook form P = Σ_nm 4π i^n j_n(kr) Y^{ON}_nm(Ω_q) A_nm(k) written in
SN3D: Y^{ON} = Y^{N3D}/√(4π) = √(2n+1)·Y^{SN3D}/√(4π), and A_nm (orthonormal
coefficients) = √(2n+1)/√(4π) · B_nm (SN3D channel), so the two √(4π) cancel and
the SN3D→N3D factor appears as the (2n+1). Sanity check with the addition theorem
Σ_m Y^{SN3D}_nm(Ω_q) Y^{SN3D}_nm(Ω_s) = P_n(cos γ): a single plane wave from Ω_s
gives Σ_n i^n (2n+1) j_n(kr) P_n(cos γ) = e^{i k r cos γ}, i.e. the wave reaches
the mic facing the source r cos γ / c EARLIER than the origin (rfft convention:
X(f) e^{+i2πfτ} = advance by τ). `test_hoa2tetra.py` verifies the sign and the
delay geometry numerically.

Truncation: order N = 3 represents the field exactly only up to kr ≈ N, i.e.
f ≈ N c / (2π r) ≈ 3.9 kHz at r = 4.2 cm; above that the mic signals are wrong
(the test reports where the error crosses −10 dB). ASA2 was simulated with real
point sources in a room (gpuRIR), so this is an approximation of its input
contract that is faithful below ~3–4 kHz and increasingly wrong up to 8 kHz.

Geometry: regular tetrahedron on cube vertices in the v1 frame (x front, y left,
z up), r = 4.2 cm: LFU, RFD, LBD, RBU (the usual A-format arrangement). ASA2's
mic ordering/orientation is unpublished; `MIC_PERMS` enumerates the 24 label
permutations (12 even = proper rotations of this tetrahedron, 12 odd = mirror
images), which the driver searches on the tuning scenes.
"""
from __future__ import annotations

import itertools
import os
import sys

import numpy as np
from scipy.special import spherical_jn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
V1 = os.path.join(os.path.dirname(ROOT), "hoa_derender")
if V1 not in sys.path:
    sys.path.insert(0, V1)
from spatial.conventions import sh_matrix, n_channels  # noqa: E402

R_MIC = 0.042          # m, ASA2 dataset card
C_SOUND = 343.0        # m/s
ORDER = 3
TETRA = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], float) / np.sqrt(3.0)   # LFU RFD LBD RBU
MIC_PERMS = [tuple(p) for p in itertools.permutations(range(4))]                                  # 24


def perm_parity(p):
    """+1 for even (proper rotation of the tetrahedron), -1 for odd (mirror)."""
    p = list(p)
    s = 1
    for i in range(4):
        for j in range(i + 1, 4):
            if p[i] > p[j]:
                s = -s
    return s


EVEN_PERMS = [p for p in MIC_PERMS if perm_parity(p) > 0]                                        # 12


def mic_angles(dirs=TETRA):
    az = np.arctan2(dirs[:, 1], dirs[:, 0])
    el = np.arcsin(np.clip(dirs[:, 2], -1, 1))
    return az, el


def transfer_matrix(freqs, order=ORDER, r=R_MIC, c=C_SOUND, dirs=TETRA):
    """M[f, q, ch] such that P_q(f) = Σ_ch M[f, q, ch] B_ch(f). Complex (F, Q, (N+1)^2)."""
    az, el = mic_angles(dirs)
    Y = sh_matrix(az, el, order)                                          # (Q, n_ch), SN3D, v1
    n_of_ch = np.array([int(np.floor(np.sqrt(ch))) for ch in range(n_channels(order))])
    kr = 2 * np.pi * np.asarray(freqs, float) * r / c                     # (F,)
    radial = np.stack([(1j ** n) * (2 * n + 1) * spherical_jn(n, kr) for n in range(order + 1)], axis=1)  # (F, N+1)
    return radial[:, None, n_of_ch] * Y[None, :, :]                       # (F, Q, n_ch)


def plane_wave_exact(freqs, src_dir, r=R_MIC, c=C_SOUND, dirs=TETRA):
    """Exact open-field pressure at the mics for a unit plane wave from `src_dir`: e^{ikr cosγ}."""
    cosg = dirs @ np.asarray(src_dir, float)
    k = 2 * np.pi * np.asarray(freqs, float) / c
    return np.exp(1j * k[:, None] * r * cosg[None, :])                    # (F, Q)


def hoa_to_tetra(hoa, sr, order=ORDER, perm=None, r=R_MIC, c=C_SOUND, dirs=TETRA):
    """(T, (N+1)^2) ACN/SN3D HOA -> (T, 4) raw mic pressure signals (same sr).

    One full-length FFT (the transfer is LTI; the kernel's support is ~2r/c,
    a few samples, so 4096 samples of zero padding make the circular
    convolution exact to float precision).
    """
    hoa = np.asarray(hoa, dtype=np.float64)
    T, n_ch = hoa.shape
    assert n_ch == n_channels(order), (n_ch, order)
    nfft = int(2 ** np.ceil(np.log2(T + 4096)))
    freqs = np.fft.rfftfreq(nfft, 1.0 / sr)
    M = transfer_matrix(freqs, order, r, c, dirs)                          # (F, Q, n_ch)
    X = np.fft.rfft(hoa, nfft, axis=0)                                     # (F, n_ch)
    P = np.einsum("fqc,fc->fq", M, X)                                      # (F, Q)
    p = np.fft.irfft(P, nfft, axis=0)[:T]
    if perm is not None:
        p = p[:, list(perm)]
    return p


if __name__ == "__main__":
    print("mic directions (az, el deg):", np.degrees(np.stack(mic_angles(), 1)).round(2).tolist())
    print("24 perms, 12 even:", len(MIC_PERMS), len(EVEN_PERMS))
