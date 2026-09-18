# What One Assignment Buys: Separating Moving Sources from Higher-Order Ambisonics without a Count or Link Stage

Companion code for a paper submitted to ICASSP 2027.

> Manuscript: [`paper/pdf/main.pdf`](paper/pdf/main.pdf) (five pages).
> Every number: [`docs/NUMBERS.md`](docs/NUMBERS.md).
> Companion submission: [hoa_derenderer_v1](https://github.com/paiiek/hoa_derenderer_v1), whose
> classical chain is the baseline every paired comparison here runs against.

De-rendering an ambisonic mixture means recovering, per source, a dry stem and a direction over
time. The classical route — direction estimation, track association, beamforming, masking — must
decide two discrete things: **how many** sources there are, and **which** peak belongs to which
track. This model folds both into one training-time assignment and asks what that buys.

A TF-GridNet backbone reads third-order ambisonics (16 channels, ACN/SN3D, 16 kHz); six queries
cross-attend its time-frequency embedding through DETR-style decoder layers and each emits an
existence probability, a per-frame unit direction and a complex dry stem. A Hungarian assignment
over a cost combining stem SI-SDR, angular distance and the existence logit matches queries to
sources **inside the loss**. 5.307 M parameters.

---

## What the assignment buys, and what it does not

Held out, read once under a rule committed beforehand. Both pools are now closed; the tooling
refuses a third read.

| | result |
|---|---|
| **Separation** | **+7.23 dB** paired median SI-SDR against the known-count classical chain; **+6.22 dB** on a disjoint second read |
| **Counting** | correct in **37 %** of three-source windows (86 % at two); accuracy 0.60 over read A |
| **Direction** | **23.1°** vs the classical front end's **4.25°** — about 5× worse |
| **Deliverable** | the hybrid arm, taking trajectories from the classical front end, recovers direction to **4.96°** |

<p align="center">
  <img src="paper/figures/fig_window_delta_overlay.png" width="560"
       alt="Per-window SI-SDR difference against the classical chain, reads A and B"><br>
  <sub>Per-window &Delta; SI-SDR against <code>classic</code>, reads A and B, held out.</sub>
</p>

So the count and link stages leave the **training objective**, not the shipped pipeline — which
still pairs stems with classical tracks. The paper says so in its own abstract.

### Where the margin actually comes from

- **Not from removing the discrete decisions.** The model beats the classical chain even when that
  chain is handed oracle trajectories, so the multichannel separator carries the margin. Supplying
  the true count moves the headline by 0.21 dB.
- **The set cost buys selection, not separation.** A uPIT-trained backbone separates at least as
  well under oracle selection — 15.12 dB against the full model's 13.47 dB under the same oracle —
  but cannot rank its own queries: its own top-k by existence scores 2.73 dB, and its deployable arm
  falls below the classical chain at −0.90 dB. The oracle is an upper bound, never a deployable
  number.
- **Input order is not the reason.** Degrading the whole classical chain to order 3 lowers it and
  widens our paired margin, so the order-5 comparison reported in the paper is the one unfavourable
  to us.

<p align="center">
  <img src="paper/figures/fig_khat_confusion.png" width="420"
       alt="Count confusion matrix"><br>
  <sub>Counting is the acknowledged weakness, not a footnote: the count head over-counts
  three-source windows to four in 19 of 43.</sub>
</p>

<details>
<summary><b>Stated limitations</b> — as they appear in the paper</summary>

The corpus is rendered rather than recorded; results come from one model, one GPU and two seeds,
with about 2 dB of seed spread used as the floor below which no ablation difference is interpreted;
the tuning-split gain of +9.5 dB exceeds both held-out gains; and talker disjointness across splits
has not been verified, because the delivered corpus carries no talker identity labels.

</details>

---

## Repository layout

```
v2model/            model and training
  setnet.py           queries, heads, Hungarian set loss
  gridnet_block.py    TF-GridNet backbone block
  train.py            training entry point (configs, resume, validation)
render/             scene rendering and dry-stem packing
tools/              evaluation, ablation drivers, diagnostics
  eval_dml.py         paired evaluation against the v1 classical arm
  eval_synth.py       synthetic validation
  eval_oracle_sel.py  separation-vs-selection diagnostic
  compare_order3.py   order-matched control
  chain_R.sh, ablate_*.sh    serial run drivers (idempotent, resume from last.pt)
tests/              unit tests
docs/               pre-registrations, numeric ledger, review status
paper/icassp/       LaTeX sources, figures, review ledgers
paper/pdf/          the compiled five-page submission
runs/               result JSONs and logs backing docs/NUMBERS.md (no checkpoints)
```

## Running it

The corpus is licensed and **not** included. LibriSpeech `train-clean-100` dry stems are downloaded
by the user. Rendered scenes, dry audio and checkpoints are all excluded; `runs/` carries only the
result JSONs and logs that back the ledger.

```bash
python3 v2model/train.py --cfg A --out runs/setA --workers 3 --steps 40000   # reported config
python3 v2model/train.py --cfg A --cost pit --out runs/pit_q4 ...            # uPIT ablation

python3 tools/eval_synth.py        # synthetic validation
python3 tools/eval_dml.py          # paired against the v1 classical arm
python3 tools/eval_oracle_sel.py   # separation-vs-selection diagnostic
```

The reported checkpoint is the best-validation one at step 38000, about 24.5 h on one GTX 2080 Ti.

<details>
<summary><b>The v1 companion is required for the classical arm</b></summary>

Every paired comparison runs the classical chain from
<https://github.com/paiiek/hoa_derenderer_v1>. `tools/eval_dml.py` locates it through two
module-level path constants you must point at your own checkout:

- `V1` — defaults to a sibling directory named `hoa_derender`; supplies the v1 source.
- `V1_RUNS` — an absolute path to the v1 working checkout holding its checkpoints and calibration
  files, which are not distributed.

`tools/eval_dml.py --side test` refuses to run without an explicit override, because that split is
sealed.

</details>

<details>
<summary><b>Pre-registration and review trail</b></summary>

Each held-out read was performed exactly once under a rule committed beforehand. The
pre-registrations are `docs/A_count_prereg.md`, `docs/B_ablation_prereg.md`,
`docs/D_respat_prereg.md`, `docs/E_deepasa_prereg.md`, `docs/S_seed_prereg.md`. `docs/NUMBERS.md` is
the numeric ledger: every paper number carries an identifier that also appears as a `% NUMBERS:`
comment in `main.tex` and a row in `paper/icassp/CLAIMS.md`. `docs/REVIEW_STATUS.md` tracks six
review rounds; the round ledgers are `paper/icassp/REVIEW_*.md` and `paper/icassp/gpt_v2.md`.

One correction of record, kept visible: the set-cost reading is "permutation invariance carries
separation and direction, the content of the cost sets the ranking and with it the count; counting
falls in every ablation, so it is not attributed to the existence term alone". The earlier
"assignment buys separation, existence term buys the count" was **not** supported by the ablation
table — `pit_q4`, with no existence term in its cost, separates indistinguishably from the full
model, and `slot_fixed`, with the existence term kept, still counts worse.

</details>

## Citation

```bibtex
@inproceedings{paik2027setderender,
  author    = {Seungryeol Paik},
  title     = {What One Assignment Buys: Separating Moving Sources from Higher-Order Ambisonics without a Count or Link Stage},
  year      = {2026},
  note      = {Submitted to ICASSP 2027}
}
```

## Acknowledgement

This work was supported by the InnoCORE program of the Ministry of Science and ICT
(AI Meta-Scientist, N10260110). Seungryeol Paik — KAIST InnoCORE AI Meta-Scientist, Korea Advanced
Institute of Science and Technology (KAIST); Department of Intelligence and Information, Seoul
National University (SNU).

## License

To be decided by the author; all rights reserved until then.
