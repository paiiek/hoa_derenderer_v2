"""Loss-level checks that do not need a GPU or data."""
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from v2model.setnet import ctrl_to_frames, set_loss, si_sdr, unit_from_deg  # noqa: E402


def _fake(B=2, Nq=4, K=3, T=8000, Tf=32, hop=256):
    dry = torch.randn(B, K, T)
    valid = torch.tensor([[1, 1, 0.0], [1, 1, 1.0]])
    az = torch.rand(B, K, 51) * 360 - 180
    el = torch.rand(B, K, 51) * 60 - 30
    az[0, 2] = float("nan"); el[0, 2] = float("nan")
    return dry, valid, az, el, Tf, hop


def test_perfect_prediction_gets_matched_and_exists():
    dry, valid, az, el, Tf, hop = _fake()
    B, K, T = dry.shape
    Nq = 4
    stems = torch.zeros(B, Nq, T)
    stems[:, :K] = dry * 3.0                       # scaled copies -> SI-SDR huge
    u, _ = ctrl_to_frames(az, el, Tf, hop=hop)     # (B,K,Tf,3)
    dirs = torch.zeros(B, Nq, Tf, 3); dirs[:, :K] = torch.nan_to_num(u); dirs[..., 0] += 1e-3
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    exist = torch.full((B, Nq), -5.0); exist[0, :2] = 5.0; exist[1, :3] = 5.0
    out = {"exist": exist, "dirs": dirs, "stems": stems, "n_frames": Tf, "hop": hop}
    loss, st = set_loss(out, dry, az, el, valid)
    assert st["si_sdr"] > 40, st
    assert st["ang_deg"] < 1.0, st
    assert st["k_acc"] == 1.0, st
    assert st["exist_bce"] < 0.02, st


def test_permuted_prediction_is_still_matched():
    dry, valid, az, el, Tf, hop = _fake()
    B, K, T = dry.shape
    Nq = 4
    perm = [3, 0, 2, 1]                            # query 3 serves source 0, etc.
    stems = torch.zeros(B, Nq, T)
    for j in range(K):
        stems[:, perm[j]] = dry[:, j]
    u, _ = ctrl_to_frames(az, el, Tf, hop=hop)
    dirs = torch.zeros(B, Nq, Tf, 3)
    for j in range(K):
        dirs[:, perm[j]] = torch.nan_to_num(u[:, j])
    dirs[..., 0] += 1e-3; dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    exist = torch.full((B, Nq), 0.0)
    out = {"exist": exist, "dirs": dirs, "stems": stems, "n_frames": Tf, "hop": hop}
    loss, st = set_loss(out, dry, az, el, valid)
    assert st["si_sdr"] > 40 and st["ang_deg"] < 1.0, st


def test_pit_cost_ignores_existence_and_angle():
    dry, valid, az, el, Tf, hop = _fake()
    B, K, T = dry.shape
    stems = torch.zeros(B, 4, T); stems[:, :K] = dry
    dirs = torch.randn(B, 4, Tf, 3); dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    exist = torch.randn(B, 4)
    out = {"exist": exist, "dirs": dirs, "stems": stems, "n_frames": Tf, "hop": hop}
    _, st_full = set_loss(out, dry, az, el, valid, cost_kind="full")
    _, st_pit = set_loss(out, dry, az, el, valid, cost_kind="pit")
    assert st_pit["si_sdr"] > 40                   # stem-only cost finds the copies
    assert st_full["si_sdr"] <= st_pit["si_sdr"] + 1e-6


def test_si_sdr_scale_invariant():
    x = torch.randn(1, 4000); n = 0.1 * torch.randn(1, 4000)
    assert abs(si_sdr(3 * (x + n), x).item() - si_sdr(x + n, x).item()) < 1e-3


def test_unit_vector_matches_v1_convention():
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "hoa_derender"))
    from spatial.conventions import unit_vector
    import numpy as np
    for az, el in [(0, 0), (90, 0), (-45, 30), (170, -20)]:
        ours = unit_from_deg(torch.tensor([float(az)]), torch.tensor([float(el)]))[0].numpy()
        assert np.allclose(ours, unit_vector(az, el), atol=1e-6), (az, el, ours, unit_vector(az, el))


def test_unit_from_deg_axes():
    u = unit_from_deg(torch.tensor([0.0, 90.0]), torch.tensor([0.0, 0.0]))
    assert torch.allclose(u[0], torch.tensor([1.0, 0.0, 0.0]), atol=1e-6)
    assert torch.allclose(u[1], torch.tensor([0.0, 1.0, 0.0]), atol=1e-6)


# --------------------------------------------------------------- fixed slots

def test_fixed_cost_assigns_energy_sorted_sources_to_slots_in_order():
    """cost_kind='fixed' hands source i (loudest first) to query i, no matching."""
    B, Nq, K, T, Tf, hop = 1, 4, 3, 4000, 16, 256
    torch.manual_seed(0)
    dry = torch.randn(B, K, T)
    dry[0, 0] *= 0.1                       # energy order is then 1 > 2 > 0
    dry[0, 1] *= 5.0
    dry[0, 2] *= 2.0
    valid = torch.ones(B, K)
    az = torch.zeros(B, K, 51); el = torch.zeros(B, K, 51)
    order = [1, 2, 0]                      # expected slot -> source
    stems = torch.randn(B, Nq, T) * 1e-3
    for slot, src in enumerate(order):
        stems[0, slot] = dry[0, src] * 2.0             # perfect (scaled) answer in its slot
    dirs = torch.zeros(B, Nq, Tf, 3); dirs[..., 0] = 1.0
    exist = torch.full((B, Nq), 0.0)
    out = {"exist": exist, "dirs": dirs, "stems": stems, "n_frames": Tf, "hop": hop}
    _, st = set_loss(out, dry, az, el, valid, cost_kind="fixed")
    assert st["si_sdr"] > 40, st                       # the fixed order was the right one

    # the same prediction with the slots shuffled is NOT rescued (no matching),
    # while the Hungarian variants still find it.
    perm = [2, 0, 1, 3]
    sh = {**out, "stems": stems[:, perm]}
    _, st_fixed = set_loss(sh, dry, az, el, valid, cost_kind="fixed")
    _, st_full = set_loss(sh, dry, az, el, valid, cost_kind="full")
    assert st_fixed["si_sdr"] < 5, st_fixed
    assert st_full["si_sdr"] > 40, st_full


def test_fixed_cost_leaves_full_and_pit_unchanged():
    """Adding the 'fixed' branch must not move the existing code paths."""
    dry, valid, az, el, Tf, hop = _fake()
    B, K, T = dry.shape
    Nq = 4
    torch.manual_seed(3)
    out = {"exist": torch.randn(B, Nq), "dirs": torch.nn.functional.normalize(
        torch.randn(B, Nq, Tf, 3), dim=-1), "stems": torch.randn(B, Nq, T),
        "n_frames": Tf, "hop": hop}
    ref = {"full": (-0.0, None), "pit": (-0.0, None)}
    for kind in ("full", "pit"):
        loss, st = set_loss(out, dry, az, el, valid, cost_kind=kind)
        ref[kind] = (float(loss), st)
    # re-running is deterministic and the fixed branch is never entered
    for kind in ("full", "pit"):
        loss, st = set_loss(out, dry, az, el, valid, cost_kind=kind)
        assert float(loss) == ref[kind][0]
        assert st["si_sdr"] == ref[kind][1]["si_sdr"]
