# What One Assignment Buys: Separating Moving Sources from Higher-Order Ambisonics without a Count or Link Stage

Companion code for the ICASSP 2027 submission
**"What One Assignment Buys: Separating Moving Sources from Higher-Order Ambisonics without a Count or Link Stage."**

Seungryeol Paik<sup>1,2</sup>
<sup>1</sup> KAIST InnoCORE AI Meta-Scientist, Korea Advanced Institute of Science and Technology (KAIST)
<sup>2</sup> Department of Intelligence and Information, Seoul National University (SNU)

This work was supported by the InnoCORE program of the Ministry of Science and ICT (AI Meta-Scientist, N10260110).

**Status (2026-09-11):** final review round applied (`paper/icassp/REVIEW_2026-09-11_final.md`). Two corrections of record: the held-out intervals are i.i.d. percentile bootstraps of the paired median (4000 resamples), not moving-block; and the set-cost reading is now "permutation invariance carries separation and direction, the content of the cost sets the ranking and with it the count; counting falls in every ablation, so it is not attributed to the existence term alone" (the earlier "assignment buys separation, existence term buys the count" was not supported by Table 2: `pit_q4`, with no existence term in its cost, separates indistinguishably from the full model, and `slot_fixed`, with the existence term kept, still counts worse). chain R (`pit_q4`, `libri_only`, `slot_fixed`) is fully registered (Table 2, Sec. 5).

## What it is

De-rendering an ambisonic mixture means recovering, for each source, its dry stem and its
direction over time. The classical route is a chain of direction estimation, track association,
beamforming and masking, and that chain must decide two discrete things: how many sources there
are, and which direction peak belongs to which track.

This model removes both decisions. A TF-GridNet backbone reads a third-order ambisonic mixture
(16 channels, ACN/SN3D, 16 kHz) and six learned queries cross-attend its time-frequency embedding
through DETR-style decoder layers. Each query emits an existence probability, a per-frame unit
direction and a complex dry stem. A Hungarian assignment over a cost combining stem SI-SDR, angular
distance and the existence logit matches queries to true sources inside the loss. The existence
head performs the counting and the matching performs the linking, so the network emits stems,
trajectories and a count at once. The model has 5.307 M parameters.

## Headline results

All numbers below are quoted from `paper/icassp/main.tex` and are backed row by row in
`docs/NUMBERS.md`.

- On a rendered held-out split, read once under a pre-registered rule, the model beats `classic`,
  the known-count classical chain of the companion submission, by **+7.23 dB paired median SI-SDR**.
- A disjoint second read gives **+6.22 dB**, so the headline is not an artefact of split selection.
- The gain survives oracle trajectories: the model beats the classical chain even when that chain is
  given oracle trajectories, so the multichannel separator carries the margin rather than the removal
  of discrete decisions. Supplying the true count moves the headline by only 0.21 dB.
- What the set cost itself buys is **selection and counting, not separation**. A uPIT-trained
  backbone separates at least as well under oracle selection but cannot rank its own queries. Under a
  selection oracle it reaches 15.12 dB, against 13.47 dB for the full model under the same oracle, yet
  its own top-k by existence scores 2.73 dB. Its deployable arm falls below the classical chain, at
  -0.90 dB. The oracle is an upper bound and never a deployable number.
- Counting is the acknowledged weakness. The count head is correct in 37 % of three-source windows,
  over-counting to four in 19 of the 43 and to two in eight. At two sources it is correct 86 % of the
  time. Accuracy over the 80 windows of read A is 0.60.
- Direction remains several times worse than the classical front end on read A, 23.1° against 4.25°.
  A hybrid arm that takes trajectories from the classical front end recovers it to 4.96°, and that
  hybrid is the deliverable.
- An **order-matched control** answers input-order fairness: degrading the whole classical chain to
  order 3 lowers the classical arm and widens the model's paired margin, so the order-5 comparison
  reported in the paper is the one unfavourable to us.

Both held-out pools are closed. The tooling refuses a third read.

## Repository layout

```
v2model/          model and training
  setnet.py       queries, heads, Hungarian set loss
  gridnet_block.py TF-GridNet backbone block
  train.py        training entry point (configs, resume, validation)
render/           scene rendering and dry-stem packing
tools/            evaluation, ablation drivers, diagnostics
  eval_dml.py     paired evaluation against the v1 classical arm
  eval_synth.py   synthetic validation evaluation
  eval_oracle_sel.py  oracle-selection diagnostic (separation vs ranking)
  compare_order3.py   order-matched control
  chain_R.sh, ablate_A.sh, ablate_B.sh, chain_B_then_A.sh  serial run drivers
  mem_watchdog.sh, progress_R.sh, scribe.sh  long-run supervision
tests/            unit tests
docs/             pre-registrations, numeric ledger, review status
paper/icassp/     LaTeX sources, figures, review ledgers
paper/pdf/        the compiled 5-page submission PDF
runs/             result JSONs and logs backing docs/NUMBERS.md (no checkpoints)
```

## Training and evaluation

The corpus is licensed and is **not** included here. LibriSpeech `train-clean-100` dry stems are
downloaded by the user. Rendered scenes, dry audio and checkpoints are all excluded from this
repository; `runs/` carries only the result JSONs and logs that back the ledger.

Train the reported configuration:

```bash
python3 v2model/train.py --cfg A --out runs/setA --workers 3 --steps 40000
```

The reported checkpoint is the best-validation one at step 38000, about 24.5 hours on one GTX 2080 Ti.
The uPIT ablation is the same command with `--cost pit`. `tools/launch_train.sh` runs both.
Serial multi-run drivers live in `tools/chain_R.sh` and `tools/ablate_*.sh`; they are idempotent,
skipping a finished run and resuming an unfinished one from `last.pt`, and are launched under
`systemd-run --user` with a memory cap as documented in the header of each script.

Evaluate:

```bash
python3 tools/eval_synth.py       # synthetic validation
python3 tools/eval_dml.py         # paired against the v1 classical arm
python3 tools/eval_oracle_sel.py  # separation-vs-selection diagnostic
```

### The v1 companion is required for the classical arm

Every paired comparison runs the classical chain from the companion submission's code:
<https://github.com/paiiek/hoa_derenderer_v1>. `tools/eval_dml.py` locates it through two module-level
path constants, which you must point at your own checkout:

- `V1` defaults to a sibling directory named `hoa_derender` next to this repository root, and supplies
  the v1 source code.
- `V1_RUNS` is an absolute path to the v1 working checkout that holds its checkpoints and calibration
  files, which are not distributed.

Set both before running any paired evaluation. `tools/eval_dml.py --side test` refuses to run without
an explicit override, because that split is sealed.

## Pre-registration and review trail

Each held-out read was performed exactly once under a rule committed beforehand. The pre-registrations
are in `docs/A_count_prereg.md`, `docs/B_ablation_prereg.md`, `docs/D_respat_prereg.md`,
`docs/E_deepasa_prereg.md` and `docs/S_seed_prereg.md`. `docs/NUMBERS.md` is the numeric ledger, with
every paper number carrying an identifier that also appears as a `% NUMBERS:` comment in `main.tex`
and a row in `paper/icassp/CLAIMS.md`. `docs/REVIEW_STATUS.md` tracks six review rounds, and the
round ledgers themselves are in `paper/icassp/REVIEW_*.md` and `paper/icassp/gpt_v2.md`.

Known limitations are stated in the paper rather than left to the reader: the corpus is rendered
rather than recorded; results come from one model, one GPU and two seeds, with about 2 dB of seed
variance used as the floor below which no ablation difference is interpreted; the tuning-split gain
of +9.5 dB exceeds both held-out gains; and talker disjointness across splits has not been verified,
because the delivered corpus carries no talker identity labels.

## Citation

```bibtex
@inproceedings{paik2027setderender,
  author    = {Seungryeol Paik},
  title     = {What One Assignment Buys: Separating Moving Sources from Higher-Order Ambisonics without a Count or Link Stage},
  year      = {2026},
  note      = {Submitted to ICASSP 2027}
}
```

## License

To be decided by the author; all rights reserved until then.
