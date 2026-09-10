#!/usr/bin/env python3
"""TASLP figures 1 and 2.

Fig. 1  per-window paired Delta SI-SDR (model_blind - classic_cond), sorted,
        one panel per held-out read.  Style follows v1's tools/fig_window_delta.py:
        sorted bars, improvements first, zero rule, dashed median line, bars
        coloured by sign; k=2 / k=3 distinguished by shade.
Fig. 2  k-hat confusion matrices (true k in {2,3} x k-hat in {1..4}) for the
        tuning split and both held-out reads, counts in cells, per-row accuracy.

The medians / wins / CIs are NOT recomputed with a different estimator: the CI
comes from each JSON's own `summary` (paired_median_model_blind_minus_classic_db
= [median, lo, hi]); the median computed from the rows is asserted equal to it,
so a data/ledger drift fails loudly instead of being plotted.

    python3 tools/paper_figs.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda p: json.load(open(os.path.join(ROOT, p)))  # noqa: E731

VAL = R("runs/final_dml_A.json")
TEST = R("runs/final_dml_A_TEST.json")
REC = R("runs/final_dml_A_RECOVERED.json")

# ledger docs/NUMBERS.md rows V2-G2-TEST-1 / V2-G2-TEST-2 and V2-G2
LEDGER = {
    "test": dict(median=7.23, lo=4.22, hi=8.73, wins=65, k3acc=0.37, k32=8, k34=19),
    "rec": dict(median=6.22, lo=4.32, hi=7.98, wins=63, k3acc=0.25),
    "val": dict(k_acc=0.66),
}

C_UP, C_DN = "#2b6cb0", "#c53030"   # v1 colours: gain / loss
C_UP3, C_DN3 = "#7ba7d4", "#e08a8a"  # lighter shade = k=3


def deltas(d):
    rows = d["rows"]
    x = np.array([r["model_blind"] - r["classic_cond"] for r in rows])
    xs = np.array([r["model_blind_strict"] - r["classic_cond"] for r in rows])
    k = np.array([r["k"] for r in rows])
    return x, xs, k


def check(name, x, key):
    """Assert the rows reproduce the stored summary and the ledger."""
    med, lo, hi = None, None, None
    summ = key["summary"]["paired_median_model_blind_minus_classic_db"]
    med, lo, hi = summ
    assert abs(np.median(x) - med) < 1e-9, (name, np.median(x), med)
    L = LEDGER[name]
    for got, want in ((med, L["median"]), (lo, L["lo"]), (hi, L["hi"])):
        assert abs(round(got, 2) - want) < 5e-3, (name, got, want)
    wins = int((x > 0).sum())
    assert wins == L["wins"], (name, wins, L["wins"])
    print(f"  {name}: median {med:+.4f} [{lo:+.4f},{hi:+.4f}] wins {wins}/{len(x)}"
          f"  == ledger {L['median']:+.2f} [{L['lo']:+.2f},{L['hi']:+.2f}] {L['wins']}/80")
    return med, lo, hi, wins


# ICASSP 2027 profile: the paper kit sets a 9 pt floor for ALL text, figure text
# included, and the figure is included at width=\columnwidth (244.69 pt = 3.386 in),
# so the on-page size equals the size set here. PAPER_FIG_PROFILE=icassp switches
# every fontsize to >= 9 pt, squats the panels to keep the four-page budget, and
# writes into paper/icassp/. Unset, the function is byte-for-byte the old figure
# used by the eight-page draft.
ICASSP = os.environ.get("PAPER_FIG_PROFILE") == "icassp"
FS = 9.0 if ICASSP else 8.0
FS_TICK = 9.0 if ICASSP else 7.0
FS_NOTE = 9.0 if ICASSP else 7.5
FS_LEG = 9.0 if ICASSP else 6.5
# height overridable so the four-page budget can be tuned without editing code
FIG1_H = float(os.environ.get("PAPER_FIG1_HEIGHT", "1.85"))
FIG1_OVERLAY_H = float(os.environ.get("PAPER_FIG1_OVERLAY_HEIGHT", "1.10"))
FIG1_SIZE = (3.386, FIG1_H) if ICASSP else (3.45, 3.15)
OUTDIR = "paper/icassp" if ICASSP else "paper"


def fig1():
    print("Fig. 1 checks:")
    fig, ax = plt.subplots(2, 1, figsize=FIG1_SIZE, sharex=True)
    for a, d, name, title in ((ax[0], TEST, "test", "held-out read A (v1 test split)"),
                              (ax[1], REC, "rec", "held-out read B (recovered split)")):
        x, xs, k = deltas(d)
        med, lo, hi, wins = check(name, x, d)
        o = np.argsort(-x)                      # improvements first
        s, sk = x[o], k[o]
        col = np.where(s > 0,
                       np.where(sk == 3, C_UP3, C_UP),
                       np.where(sk == 3, C_DN3, C_DN))
        idx = np.arange(len(s))
        a.bar(idx, s, width=1.0, color=col, linewidth=0)
        # strict overlay: thin step so the reader sees the two scorings agree
        a.step(idx, xs[o], where="mid", lw=0.5, color="0.25", alpha=0.85)
        a.axhline(0, lw=0.6, color="k")
        a.axhspan(lo, hi, color="k", alpha=0.10, lw=0, zorder=0)
        a.axhline(med, lw=0.9, ls="--", color="k")
        a.set_title(title, fontsize=FS, pad=3)
        a.set_ylabel(r"$\Delta$ SI-SDR (dB)", fontsize=FS)
        a.tick_params(labelsize=FS_TICK, length=2, pad=1)
        a.set_xlim(-0.5, len(s) - 0.5)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.annotate(f"median {med:+.2f} [{lo:+.2f}, {hi:+.2f}] dB\n{wins}/80 windows improve",
                   xy=(0.98, 0.94), xycoords="axes fraction", ha="right", va="top",
                   fontsize=FS_NOTE)
    ax[1].set_xlabel("window, sorted (improvements first)", fontsize=FS)
    h = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in (C_UP, C_UP3, C_DN, C_DN3)]
    ax[0].legend(h, ["$k{=}2$ gain", "$k{=}3$ gain", "$k{=}2$ loss", "$k{=}3$ loss"],
                 fontsize=FS_LEG, ncol=2, loc="lower left", frameon=False,
                 handlelength=1.1, columnspacing=1.0, borderpad=0.1)
    fig.tight_layout(pad=0.35)
    out = os.path.join(ROOT, OUTDIR, "fig_window_delta.pdf")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


def fig1_overlay():
    """ICASSP single-panel Fig. 1: both held-out reads overlaid in one axes.

    Same JSONs, same `check()` assertions, same sorted per-window Delta as the
    two-panel figure; only the layout changes, so the 9 pt floor of the paper
    kit is met inside a panel short enough for the four-page budget.
    """
    print("Fig. 1 (overlay) checks:")
    fig, a = plt.subplots(1, 1, figsize=(3.386, FIG1_OVERLAY_H))
    for d, name, lab, col in ((TEST, "test", "read A", C_UP),
                              (REC, "rec", "read B", C_DN)):
        x, xs, k = deltas(d)
        med, lo, hi, wins = check(name, x, d)
        s = np.sort(x)[::-1]                      # improvements first
        idx = np.arange(len(s))
        a.step(idx, s, where="mid", lw=1.1, color=col, label=lab)
        a.axhline(med, lw=0.8, ls="--", color=col)
    a.axhline(0, lw=0.6, color="k")
    a.set_ylabel(r"$\Delta$ (dB)", fontsize=FS, labelpad=1)
    a.set_xlabel("window, sorted (improvements first)", fontsize=FS, labelpad=1)
    a.tick_params(labelsize=FS_TICK, length=2, pad=1)
    a.set_xlim(-0.5, 79.5)
    for sp in ("top", "right"):
        a.spines[sp].set_visible(False)
    a.legend(fontsize=FS_LEG, ncol=2, loc="upper right", frameon=False,
             handlelength=1.2, columnspacing=1.0, borderpad=0.0,
             handletextpad=0.4)
    fig.tight_layout(pad=0.25)
    out = os.path.join(ROOT, OUTDIR, "fig_window_delta_overlay.pdf")
    fig.savefig(out, bbox_inches="tight", pad_inches=0.01)
    plt.close(fig)
    print("wrote", out)


def conf(d):
    rows = d["rows"]
    M = np.zeros((2, 4), int)
    for r in rows:
        if r["k"] in (2, 3) and 1 <= r["k_hat"] <= 4:
            M[r["k"] - 2, r["k_hat"] - 1] += 1
    return M


def fig2():
    print("Fig. 2 checks:")
    sets = [("tuning split (val)", VAL, "val"),
            ("held-out read A", TEST, "test"),
            ("held-out read B", REC, "rec")]
    fig, ax = plt.subplots(1, 3, figsize=(7.0, 1.95))
    for a, (title, d, name) in zip(ax, sets):
        M = conf(d)
        rowacc = np.array([M[0, 1] / M[0].sum(), M[1, 2] / M[1].sum()])
        overall = sum(1 for r in d["rows"] if r["k"] == r["k_hat"]) / len(d["rows"])
        if name == "val":
            assert abs(round(overall, 2) - LEDGER["val"]["k_acc"]) < 5e-3, (overall,)
            print(f"  val overall k_acc {overall:.4f} == ledger 0.66")
        else:
            assert abs(round(rowacc[1], 2) - LEDGER[name]["k3acc"]) < 5e-3, (name, rowacc[1])
            print(f"  {name}: k=3 acc {rowacc[1]:.4f} == ledger {LEDGER[name]['k3acc']:.2f}"
                  f"  (row k=3 -> {list(M[1])}); k=2 acc {rowacc[0]:.4f}; overall {overall:.4f}")
        if name == "test":
            assert M[1, 3] == LEDGER["test"]["k34"] and M[1, 1] == LEDGER["test"]["k32"], M[1]
        frac = M / M.sum(1, keepdims=True)
        a.imshow(frac, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for i in range(2):
            for j in range(4):
                a.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=8,
                       color="white" if frac[i, j] > 0.55 else "black")
        a.set_xticks(range(4), [str(v) for v in (1, 2, 3, 4)], fontsize=8)
        a.set_yticks(range(2), [f"$k{{=}}{v}$\n(n={M[v - 2].sum()})" for v in (2, 3)],
                     fontsize=8)
        a.set_xlabel(r"predicted $\hat{k}$", fontsize=8)
        a.set_title(f"{title}\noverall acc. {overall:.2f}", fontsize=8, pad=3)
        for i in range(2):
            a.text(4.0, i, f" acc. {rowacc[i]:.2f}", ha="left", va="center", fontsize=7.5)
        a.set_xlim(-0.5, 4.85)
        a.tick_params(length=2, pad=1)
    ax[0].set_ylabel("true $k$", fontsize=8)
    fig.tight_layout(pad=0.35)
    out = os.path.join(ROOT, "paper/fig_khat_confusion.pdf")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    plt.rcParams.update({"font.size": FS, "pdf.fonttype": 42, "axes.linewidth": 0.6,
                         "font.family": "serif", "mathtext.fontset": "dejavuserif"})
    fig1()
    if ICASSP:
        fig1_overlay()
    if not ICASSP:
        # fig. 2 belongs to the eight-page draft only; do not rewrite it with the
        # ICASSP font profile.
        fig2()
