# CLAIMS — every number in `paper/icassp/main.tex` and where it comes from

**Title (2026-09-10, author decision):** *Separating an Unknown Number of Moving
Sources from Higher-Order Ambisonics by Set Prediction.* Previously *What the Set
Cost Buys: Set-Prediction De-rendering of Higher-Order Ambisonic Scenes*
(2026-09-09) and, before that, *Counting, Linking and Separating at Once*. The
09-09 change dropped verbs the paper's own numbers qualify; the 09-10 change names
the task rather than the analysis. No number changed with either.

Same rule as `paper/CLAIMS.md`: a number may enter `main.tex` only with a
`% NUMBERS: <id>` comment and a row here. Ids resolve in `docs/NUMBERS.md`
unless the source column says otherwise. Exception (made explicit 2026-09-07,
review 3 M3): the abstract and §1 repeat numbers that are tagged where they
first appear in §5–§6; there CLAIMS §A/§B is the record. This is the 4-page ICASSP 2027
condensation of the 8-page TASLP draft; it is a strict subset of the draft's
numbers plus one new ledger row (`V2-ABL-NOANG`). Started 2026-09-02.

## A. Ledger-backed numbers (`docs/NUMBERS.md`)

| § | Claim as written | Value | ID |
|---|---|---|---|
| Abstract, §1, §5, §7 | headline paired median `model_blind − classic_cond`, read A | +7.23 dB [+4.22, +8.73], 65/80 | V2-G2-TEST-1 |
| Abstract, §5, Table 1 | strict scoring, read A | +7.24 [+4.42, +8.64] | V2-G2-TEST-1 |
| §1, §5, Table 1 | count oracle, read A; §1 also quotes the derived gap 7.44 − 7.23 = **0.21 dB** | +7.44 [+4.94, +8.86]; 0.21 | V2-G2-TEST-1 |
| Table 1, **§5 framing** | medians classic / oracle_ref / model_blind / model_k, read A. §5 now states in prose that model_blind 11.34 > oracle_ref 5.94, i.e. the model beats the classical chain given the TRUE trajectories, so most of the margin is the separator, not the removal of the discrete decisions. **2026-09-08**: the abstract's "Most of the gain comes from the separator" is now "The gain survives oracle trajectories, so the separator carries it", binding the abstract sentence to this comparison | 5.37 / 5.94 / 11.34 / 12.41 | V2-G2-TEST-1 |
| Table 1, §6 | k=2 (n=37) / k=3 (n=43) gain, read A | +8.65 / +3.51 | V2-G2-TEST-1 |
| Abstract, §6 | k̂ accuracy at k=3, read A | 0.37 (3→4 in 19 windows, 3→2 in 8) | V2-G2-TEST-1 |
| §6 | k=2 accuracy, overall k_acc, over-count rate, read A | 0.86 / 0.60 / 27.5 % | V2-G2-TEST-1 |
| Abstract, §5 | angular error, read A. **2026-09-08**: the abstract now scopes the 5x claim to read A ("on read A direction stays 5x worse"), since read B supports no angular conclusion | 23.1° vs classic 4.25° | V2-G2-TEST-1 |
| Abstract, §5, §7 | combined arm (blind), read A. **2026-09-08**: abstract says "recovers it to 4.96° there", i.e. on read A only | 4.96° | V2-G2-TEST-1 |
| Abstract, §1, §5, §7 | reproduction, read B. The compressed abstract (2026-09-07, ≤170 words) quotes +6.22 dB without its interval; the interval and 63/80 remain in Table 1 and §5 | +6.22 [+4.32, +7.98], 63/80 | V2-G2-TEST-2 |
| Table 1 | strict, read B | +7.82 [+4.90, +9.48] | V2-G2-TEST-2 |
| Table 1 | medians classic / oracle_ref / model_blind, read B | 3.76 / 5.69 / 9.01 | V2-G2-TEST-2 |
| §5, Table 1 | group split, read B | dialogue +9.04 [+3.33,+12.40] (n=26); mixed +5.95 [+4.32,+7.24] (n=47); expedition +1.15 [−6.97,+11.56] (n=7, n.s., not claimed) | V2-G2-TEST-2 |
| Table 1, §6 | k split, read B | k=2 (n=44) +7.51 [+5.00,+10.46]; k=3 (n=36) +4.37 [+0.58,+7.32] | V2-G2-TEST-2 (subset sizes 44/36 added to the ledger row 2026-09-02 from `runs/final_dml_A_RECOVERED.json`, read-only) |
| §6 | k̂ accuracy at k=3, read B. Dropped from the abstract 2026-09-07 in the ≤170-word compression; §6 keeps it | 0.25 | V2-G2-TEST-2 |
| ~~§5~~ | read B 80-window auxiliary angular pair — **REMOVED from main.tex 2026-09-07** (review E/minor: the annotation cost more space than the figure was worth; the in-scope n=13 row below is the only angular statement kept for read B) | (was model 20.8° vs classic 4.83°) | V2-G2-TEST-2 |
| §5 | **read B, PLAN §5b scope — the only licensed angular row** | n=13: classic 5.47° [3.78,26.35] / model 19.58° / combined 33.7° [5.59,65.38] → **hybrid angular recovery unsupported in scope** | V2-G2-TEST-2 (§5b-scope re-aggregation, no new read) |
| §5, Table 2 | synthetic val n=200 | model_blind 8.25 / beam_oracle 5.45 / beam_classic 3.65 / omni −3.56; k_acc 0.78 | V2-G2a |
| §3 | render cost | 0.54 s/scene | V2-G1-1 |
| §4 | **order-matched control (new sentence, 2026-09-08, GPT review M2)**: the whole classical chain re-run with the render truncated to order 3 (`--degrade order=3`, ACN 16-35 zeroed, all arms alike, references unchanged; tuning split, exploratory, not pre-registered, **val only, no test read**). Separator not retrained at order 3. Artifacts `runs/compare_order3.json`, `runs/v1arm_val_s0_n80_order3.json`, `tools/compare_order3.py`. `classic` falls 4.41 -> 2.59 dB and the model's paired margin widens 9.52 -> 10.84, so the order-5 baseline is the comparison **less favourable to the model**. Four new distinct numbers (2.59, 10.84, 9.54, 13.07); 4.41 already in Table 2 | classic 2.59; paired +10.84 [+9.54, +13.07], 78/80 | **V2-ORDER3** (2026-09-08) |
| §5, Table 2, §6 | corpus tuning split (val) | model_k 13.33 / blind 13.04 / classic 4.41; primary (blind) +9.52 [8.49,12.04], count-oracle +9.48 [8.43,12.04]; k_acc 0.66 | V2-G2 |
| §6 | val-vs-held-out domain shift | +9.5 → +7.2 / +6.2 | V2-G2 + V2-G2-TEST-1/2 |
| §5, Table 2, §7 | uPIT-cost ablation, as shipped | val model_blind 1.71, model_k 2.73, paired −0.90 [−3.18,+1.89], k_acc 0.11 | V2-PIT |
| §4, §5, §7 | **uPIT selection diagnostic — paragraph rewritten 2026-09-07.** The earlier reading ("a stem-only cost collapses separation") is **retracted**: the uPIT run's stems are not worse. Under a selection oracle (best k-subset of the 6 queries chosen against the references — an **upper bound**, not deployable; tuning split, exploratory, not pre-registered) it reaches **15.12 dB**, paired **+10.70 [+9.05,+11.88]** over `classic`, against **13.47 dB** for the full model under the same oracle. What uPIT loses is the existence head's **ranking**: top-k by existence scores **2.73 dB**, a loss of **11.53 [+6.84,+13.06]**, matching the oracle subset in **8.75 %** of windows against **76.3 %** for the full model, which loses **0.00 dB**. Synthetic val n=200 same direction (3.04→9.33 vs 8.30→8.52; the text quotes only "synthetic val agrees"). Consequences: (a) §5 now says the set cost **buys selection, not separation** (the oracle-subset 15.12 and the deployable 1.71 / -0.90 / k acc 0.11 are never conflated; **2026-09-08 rewording**, replacing the earlier "buys a usable count", which read the oracle upper bound as a statement about the deployable arm); (b) §4 names this uPIT arm as **the learned fixed-k baseline** instead of saying one is owed; (c) §7 reworded to match: "a stem-only cost separates as well under oracle selection but cannot rank or count, so its deployable arm falls below the classical chain" (**2026-09-08**) | 15.12 / +10.70 [+9.05,+11.88] / 13.47 / 2.73 / 11.53 [+6.84,+13.06] / 8.75 % / 0.00 / 76.3 % | **V2-PIT-SEL** (2026-09-07) |
| §5, Table 2 | **no-angular-term ablation (new row)** | val model_blind 8.60, paired +7.12 [+3.78,+8.68], k_acc 0.45, angular 86.7° (full model 20.9°) | **V2-ABL-NOANG** |
| §5, Table 2 | four-query ablation. Wording fixed 2026-09-07 to "19 of 43 k=3 **tuning** windows against the full model's 14" so it cannot be confused with read A's 19-of-43 over-count (V2-G2-TEST-1) | val model_blind 11.63, paired +8.26 [+6.80,+9.81] vs classic; −0.82 [−1.32,+0.02] vs full (indistinguishable); k_acc 0.55; k=3 over-count 19/43 (full 14/43) | **V2-ABL-Q4** (2026-09-04) |
| §5, Table 2 | two-block ablation. The text now writes the paired delta with its sign, **−1.87 dB**, and says "paired against the full model" | val model_blind 8.12, +5.15 [+4.18,+8.17] vs classic; −1.87 [−2.97,−0.93] vs full (differs); k_acc 0.53 | **V2-ABL-L2** (2026-09-04) |
| §5, Table 2 | half-data ablation | val model_blind 12.74, +8.59 [+5.94,+10.56] vs classic; −0.26 [−0.82,+0.00] vs full (indistinguishable); k_acc 0.54 | **V2-ABL-HALF** (2026-09-04) |
| §1, §5, §6, Table 2 | second training seed (seed 1, otherwise identical). **2026-09-07**: the paired spread −2.06 [−3.53,−0.89] moved to the head of §5's ablation paragraph as an interpretation floor ("we do not interpret differences below about 2 dB"), and the four-query row is accordingly read as *failing to reduce* over-counting rather than increasing it. **2026-09-09** (R-7 minor 6): §1's design-limit sentence now reads "one model and two seeds differing by 2.06 dB", reusing the same value with its own `% NUMBERS: V2-SEED-1` tag (tag count 49 -> 50). §6 keeps only the prose "about 2 dB lower (Table 2)"; the full row (9.46, +5.28 [+4.32,+8.72], k_acc 0.41) stays in Table 2 | **V2-SEED-1** (2026-09-07) |
| §5 | ablation k_acc range | 0.45–0.55 vs full 0.66 | V2-ABL-NOANG/Q4/L2/HALF, V2-G2 |
| Table 2 | strict val | 13.78, +9.97 [8.62,12.14] | V2-COMB-4 |
| §6 | strict helps over-counting windows | +1.06 dB over 21 windows; correct-count windows bit-identical | V2-COMB-4 |
| §5 | combined arm, corpus val | 5.57° vs classic 5.04°; assoc 0.92 mean over **source assignments** (not frames). The "81 % of windows perfect" clause was dropped 2026-09-07 for space | V2-COMB-1 |
| §5 | classical arm recomputed inside combined arm | 0.0° max difference | V2-COMB-1 (and V2-G2-TEST-1) |
| §5 | combined arm, synthetic val **n=60** (the n is now stated in the text) | 5.51° vs classic 4.74° | V2-COMB-2 |
| §6 | v1 existence-counter transplant (NEGATIVE) | k_acc 0.75 vs 0.66 but SI-SDR 13.04 → 10.27 | V2-COMB-3 |
| §6 | existence-threshold sweep (**exploratory**, not pre-registered) | k_acc 0.56 at τ=0.3 → 0.75 at τ=0.7, SI-SDR 13.38 → **12.65 at the same two points**. The τ=0.8 point (10.39, k_acc back to 0.68) was dropped from the text 2026-09-07 for space; it remains in the ledger | V2-COUNT-1 |
| §6 | over-count = **temporal** split (labelled exploratory/val, 21 windows / 23 pairs) | time split index 0.853 [0.518,0.941] vs control 0.461; spectral cosine 0.955 vs 0.290; frequency split 0.033 vs 0.913 | V2-COUNT-2 |
| §6 | not hallucination | reference margin 14.2 dB; best reference == partner's in 87 % of pairs | V2-COUNT-2 |
| §6 | why angular merging cannot work | surplus direction error 52.4°, partner 34.9° | V2-COUNT-2 |
| Abstract (implicit), §5 | trajectory vs stem decomposition, synthetic val n=40 | +6.82 [+4.42,+8.35] (40/40) vs +0.42 [+0.22,+0.74]; model stems beat beam stems on true trajectories +1.43 | V2-RESPAT-D |
| Fig. 1 | per-window Δ SI-SDR bars, both reads | A: +7.23 [+4.22,+8.73], 65/80; B: +6.22 [+4.32,+7.98], 63/80 | V2-G2-TEST-1, V2-G2-TEST-2 |

## B. Numbers from code / config, not from the results ledger

| § | Claim | Value | Source | tag in .tex |
|---|---|---|---|---|
| Abstract, §1, §3 | parameter count | 5.307 M (abstract quotes 5.3 M) | `v2model/setnet.py` cfg A | `V2-CODE-PARAM` |
| §3 | STFT 512/256, 48 ch, 4 GridNet blocks, LSTM 128, 6 queries, kmax 4, AdamW lr 1e-3, batch 2 × accum 2, 40 000 steps, best @38 000 | as listed | `runs/setA/config.json`, PLAN §5 | `V2-CFG` |
| §3 | loss w_ang 2.0 / w_e 1.0; cost angular weight 1.0 | as listed | `runs/setA/config.json`; `v2model/train.py --w-exist` default; `v2model/setnet.py pair_costs(w_ang=1.0)` | `V2-CFG` |
| §3 | training cost | 2.21 s/step ≈ 24.5 h on one 2080 Ti | `docs/STATUS.md` 2026-08-31 | `V2-TRAIN-COST` |
| §3 | scene distribution (k, T60, DRR, room, gains, 25 °/s, 4 s, 16 kHz, order 3) | as listed | `render/scenes.py` defaults | (in-text) |
| §4 | corpus composition and split | dialogue 110 + expedition 10; 47 train / 11 tuning / 31 held-out; order-5 render, 16 kHz | v1 paper §2, `docs/PAPER_TRACK.md` §3-F | (in-text) |
| §4 | model consumes ACN 0–15 of the order-5 render | — | `tools/eval_dml.py:150` | (in-text) |
| §4 | read B pool size | 28 recovered records | `docs/F_split_v2test.md`, PLAN §5b | (in-text) |
| §4, **Table 1 caption** | primary statistic and n vs the companion | paired median fixed in the pre-registration; companion uses the paired mean (sparse effect) over n=160, our draw is n=80. The Table 1 caption now repeats this so its medians are not read against the companion's Table 1 means | `PLAN.md` §5, v1 `paper/main.tex:169` | (in-text) |
| §4 | **baseline self-containment (new paragraph, "The baseline")**: `classic` = `classic_cond`, the v1 chain with the TRUE count k supplied and no escalation stage; the companion's primary policy, tuned on the same tuning split before either read and not retuned; no external learned baseline exists that takes order-3 HOA with unknown k and emits stems + trajectories; **updated 2026-09-07**: the learned fixed-k comparison **is** the uPIT ablation of this backbone, scored on the tuning split as shipped and under a selection oracle (§5); it is no longer described as owed | — | `tools/eval_dml.py:113-117` (`--classic-tracker soft`, `--k 2 3`, no `--blind-k`) and v1 `tools/b4_real_eval.py:989` (`k_use = k` on that path) | (in-text) |
| §4 | **split disjointness (new)**: splits are disjoint at the scene level only; they are *not* disjoint in production chain, and talker disjointness **has not been verified** | — | `docs/F_split_v2test.md` (scene-level cross-check only; no talker-identity check exists in docs/) | (in-text) |
| §5 | read B angular scope: 14 records with a defined angular reference; only 13 of 80 windows fully in scope | — | `PLAN.md` §5b, `docs/F_split_v2test.md` | (in-text) |
| §1 | v1 companion numbers (+1.14 dB soft association; −5.16 dB learned head; 14.6 M params) | — | v1 `docs/30_results/NUMBERS.md` **X2** (association-only; cross-checked by X33 — **not** X1, which is the +1.21 dB system total) and **X20**; 14.6 M from v1 `paper/main.tex` | (in-text, `\cite{paik2027v1}`) |

## C. Open `\todo` placeholders

None as of 2026-09-04: the B ablation block (`abl_q4`, `abl_l2`, `abl_half`) is
filled from the ledger rows V2-ABL-Q4/L2/HALF (generated by
`tools/table2_rows.py`, source `runs/eval_dml_val_<run>_final.json`). The A
count-head levers (`a_q8`, `a_wexist3`) are TASLP material and are not in the
4-page paper. The second-seed run (V2-SEED-1, landed 2026-09-05, ledgered
2026-09-07) replaced the §6 "single run / no seed sweep" sentence with the
measured val statement and added one Table 2 row; it does not touch the
headline, the checkpoint, or either read. The A levers (V2-A-Q8; V2-A-WEXIST3
pending) stay TASLP-only.

There is **no** acknowledgment `\todo` in this version: ICASSP allows the
acknowledgment to be omitted, and the space was needed for the 4-page limit.
Add one before submission if the corpus licence requires it.

## D. Deltas against the 8-page draft

Content dropped for length, not because it is unsupported: the related-work
table, the DeepASA transfer probe (§6.3 of the draft), the re-spatialisation
table (kept as two sentences), the k̂ confusion figure, the standalone angular
table (kept in-text), and both pre-registration appendices. `refs.bib` is a
16-entry subset of the draft's 26.

The wording locks of `paper/CLAIMS.md` §D apply here unchanged, in particular:
the corpus is *rendered*, never "real recordings"; expedition-only +1.15 dB
(n=7) is not significant and is not claimed; V2-COUNT-1/2 are exploratory, never
"pre-registered"; the hybrid's angular recovery is supported on read A and on
val/synthetic but **unsupported within read B's pre-registered scope**; and the
two held-out reads are closed.

## E. Format facts

- Built with `pdflatex` + `bibtex` (TeX Live 2025 at
  `~/texlive/2025/bin/x86_64-linux`), `spconf.sty` + `IEEEbib.bst` copied from
  the v1 ICASSP paper.
- 5 pages: 4 pages of body, page 5 references only. 0 undefined
  references/citations. **0 overfull hboxes** as of 2026-09-07: eq. (2) is now a
  two-line `split` and Table 1 is wrapped in `\resizebox{\textwidth}{!}{...}`.
  Fig. 1 is back at its original `0.76\columnwidth`; the page budget for the
  new §4 baseline paragraph and the §5 framing paragraph was paid by
  wording-only compression across §1–§7 plus the ≤170-word abstract. The
  2026-09-08 order-matched sentence (V2-ORDER3) was paid the same way: the
  §4 `model_k` gloss duplicated from Table 1's caption, the §5 restatement of
  strict scoring, expedition's "an interval that includes zero", §3 architecture
  and training-scene wording, §6's image-source detail (already in §3) and §7.
  No number was dropped (gate MISSING: none).
- No font or margin shrinking was used to reach 4 pages.

- **V2-R-PIT_Q4 (2026-09-08, §4 baseline paragraph, §5 uPIT paragraph, Table 2 row).**
  The deployable learned fixed-$k$ baseline: same backbone, uPIT cost, exactly
  $k_{\max}=4$ query slots, cfg A otherwise identical, best.pt@37000, tuning
  split n=80. Sentences bound to the row: separation indistinguishable from the
  full model (13.60 dB blind; paired −0.43 [−0.93,+0.57]), count accuracy 0.39
  against 0.66, over-counting 52.5 % of windows, Δ vs classic +10.07
  [+6.03,+11.48]. Tuning/synthetic only, no test read. The oracle sentence
  (V2-PIT-SEL) is kept; the new evidence is deployable, not oracle.

## 프레이밍 패스 2026-09-09 (수치 불변)

Wording-only pass for conservative reviewers; **no ledger row changed, no number
added or removed** (`check_tex_numbers.py --distinct`, MISSING none / ADDED none;
the only allow-listed tokens are the ORCID URL another lane inserted into the
address block and the `\\[-2pt]` of the deleted `split` environment).
`% NUMBERS:` tag count 49 -> 49. Sentence-level old -> new is in
`REVIEW_2026-09-07b_cold.md` §「프레이밍 패스 2026-09-09」.

Rows whose *sentence* changed while the value stayed identical:

- **V2-G2-TEST-1** — abstract now reads "…(23.1 vs 4.25), so the hybrid arm,
  which recovers 4.96 there, is the deliverable"; §5 merges the strict-scoring
  and count-oracle sentences ("so the gain depends on neither convention nor
  count"). Each number keeps its own `% NUMBERS:` tag.
- **V2-G2-TEST-1 / V2-G2-TEST-2** — §1 states the two reads in one clause
  instead of two sentences.
- **V2-PIT-SEL / V2-R-PIT_Q4** — the "selection and counting, not separation"
  reading is now also an explicit **contribution** in §1 (no new number; the
  oracle upper bound and the deployable arm are still never mixed in a sentence).
- **V2-ORDER3** — the order-matched control is additionally named in §1 as a
  fairness clause ("shows that comparison to be the one unfavourable to us");
  the numbers stay only in §4.

New citations (no numbers in text): `lee2024septda`, `zhu2021multidecoder`,
`guzik2022ntf` in §2; `guzik2024ambisonic` added to `refs.bib` but **not cited**
(page budget). All four bibtex entries are copied verbatim from
`docs/PRIOR_ART_DEEP_2026-09-09.md` §7 (verified against primary sources).

Layout note superseding the earlier "no font or margin shrinking" bullet: the
page budget for the related-work paragraph was paid by prose compression plus
**scaling of existing floats** — eq. (2) collapsed from a two-line `split` to one
line, Fig. 1 to `0.38\columnwidth`, Table 1 to `\resizebox{0.95\textwidth}`,
Table 2 to `\resizebox{0.88\columnwidth}`. Margins and the document font are
untouched.

## 형식 준수 패스 2026-09-09 (수치 불변, Fig. 1 삭제)

ICASSP 2027 paper kit의 9 pt 하한을 적용하면서 **수치는 하나도 바뀌지 않았다**
(`check_tex_numbers.py --distinct`: MISSING none / ADDED none; `% NUMBERS:` 49 -> 49).

- **Fig. 1 (`fig_window_delta`) 삭제.** 9 pt 글자로 `width=\columnwidth`에 넣으면 어떤 높이로도
  4쪽에 들어가지 않는다(1.85/1.50/1.30/1.15 in 전부 6쪽). 그림이 그리던 수치는 전부
  **표 1과 §5**에 있으므로 distinct 수치 집합은 불변이고, 원장 id `V2-G2-TEST-1`/`V2-G2-TEST-2`는
  표 1 블록의 주석으로 옮겨 태그 수를 유지했다. 재생성 경로는
  `PAPER_FIG_PROFILE=icassp PAPER_FIG1_HEIGHT=<in> python3 tools/paper_figs.py`.
- **표 헤더·팔 이름 축약**(값 불변): 표 1의 `$\Delta$ blind $-$ classic` -> `$\Delta$ blind`
  (정의는 캡션), `model_blind` -> `blind`; 표 2의 팔 이름 6건. 행·수치·구간 불변.
- **초록 150 단어**(kit 상한). 초록에서 뺀 수치(23.1, 4.25, 4.96)는 **§5 본문에 그대로** 있고,
  5.3 M·+7.23·+6.22·37 %·5x는 초록에 남겼다.
- 이전 "no font or margin shrinking" 및 `\resizebox` 관련 서술은 **폐기**: `\resizebox`는 전부
  제거되었고 표는 `\small`(9 pt) 자연 크기다. 각주(연구비 문장)는 `\thanks{\small ...}`로 9 pt.


## 2026-09-09 최종 냉정 리뷰(R-7) 상환 — 수치 불변

문구만 고쳤다. `check_tex_numbers.py --distinct main_pre_final_2026-09-09.tex main.tex`
= MISSING none / ADDED none (distinct 233 -> 233). 문장 단위 old -> new는
`paper/icassp/REVIEW_2026-09-07b_cold.md` §「최종 냉정 리뷰 상환 2026-09-09」.

- **제목 변경**(위 머리말).
- **초록 150 -> 148 단어.** 뺀 것은 수치가 아니라 절 하나(", so it does not come from
  better trajectories") 뿐이고, 그 주장은 바로 앞 "the gain survives oracle trajectories"가
  이미 담고 있다. 초록의 수치 집합은 불변(5.3 M, +7.23, +6.22, 37 %, 5x).
- **범위 라벨 3건 추가**(초록 uPIT 문장 = tuning split + oracle selection, §1 order-matched
  대조 = tuning split/exploratory, §5 strict scoring = read A 한정). 값은 전부 그대로.
- **리뷰가 제안한 "0.57 dB"(oracle_ref − classic)는 넣지 않았다**: 본문에 없는 새 수치라
  ADDED none 게이트를 깬다. 대신 "which are worth little to the chain"로 말했고 두 값은
  표 1에 있다.
- **그림 1 재생성**(`bbox_inches="tight"`): y축 라벨·눈금 잘림 수정. `tools/paper_figs.py`가
  원장 대비 자체 assert(+7.23 65/80, +6.22 63/80)를 통과했으므로 플롯된 값은 불변.


## 2026-09-09 (밤) libri_only 등재 — 코퍼스 스템 0 대조

원장 행 `V2-R-LIBRI_ONLY`(`docs/NUMBERS.md`). 학습에 DML 코퍼스 스템을 전혀 쓰지 않고
LibriSpeech train-clean-100만 온더플라이 렌더, 그 외 cfg A 동일. 튜닝 분할(val) n=80.

| 주장(본문 §5, 표 2) | 값 | 출처 |
|---|---|---|
| `model_blind` SI-SDR | 9.53 dB (strict 10.31) | `runs/eval_dml_val_libri_only_final.json` |
| classic 대비 짝 median | +6.36 dB [+5.02, +8.28] | 같은 파일 |
| setA 대비 짝 median(같은 80창) | −1.49 dB [−3.57, −0.44] (구분됨) | `runs/chain_R_libri_only_report.json` |
| 개수 정확도 | 0.55 (setA 0.66) | `runs/eval_dml_val_libri_only_final.json` |
| 각오차 median | 17.5° | 같은 파일 |

읽기(본문과 동일): 코퍼스 스템을 전혀 보지 않아도 고전 사슬 대비 **+6.36 dB**가 남으므로
헬드아웃 이득은 같은 프로덕션 스템 노출의 산물이 아니다. 그 노출의 가격은 짝 1.49 dB와
개수 0.11이며, 온더플라이 렌더가 장면 다양성에서 이 팔에 유리하므로 **상한**으로 읽는다.
리뷰 M1(화자/프로덕션 누설)의 **부분 상환**이며 화자 disjointness 검증이 아니다.
§4의 미검증 진술은 그대로 두고 이 대조를 가리키는 절만 덧붙였다.
게이트: `check_tex_numbers.py --distinct main_pre_libri_2026-09-09.tex main.tex`
= MISSING none, ADDED = {9.53, 6.36, 5.02, 8.28, −1.49, −3.57, −0.44, 17.5} (모두 이 행의 수치),
NUMBERS 태그 50 → 52, 5쪽·overfull 0.

## 2026-09-10 (밤) slot_fixed 등재 — 매칭 없는 고정 슬롯(chain R 3/3)

원장 행 `V2-R-SLOT_FIXED`. 같은 백본·4 쿼리·전체 손실(스템·각도·존재)에서 Hungarian
매칭만 제거하고 쿼리 i ↔ 참조 i 고정 순서(DeepASA식 ordered slots)로 학습. 튜닝/합성 전용,
헬드아웃 판독 0.

| 수치(본문·표 2) | 값 | 출처 |
|---|---|---|
| `model_blind` SI-SDR (DML val n=80) | 4.77 dB (`model_k` 5.48) | `runs/eval_dml_val_slot_fixed_final.json` |
| classic 대비 짝 median | +1.80 dB [+0.20, +4.39] | 같은 파일 |
| setA 대비 짝 median(같은 80창) | −6.87 dB [−8.82, −5.42] (구분됨) | `runs/chain_R_slot_fixed_report.json` |
| 각오차 median | 52.7° (setA 대비 +32.4° 악화) | 같은 파일 |
| 개수 정확도 | 0.49 (setA 0.66) | `runs/eval_dml_val_slot_fixed_final.json` |

읽기(본문과 동일): 매칭을 빼면 분리(−6.87 dB)와 방향(+32.4°)이 무너지고 개수는 덜 무너진다
(0.49). pit_q4(매칭 유지·존재 항 제거 → 분리는 동률, 개수 붕괴)와 짝을 이루어 세트 비용이
양쪽으로 분해된다: **배정이 분리와 방향을, 존재 항이 개수를 산다.** 리뷰 M4(학습 베이스라인)
상환 완료.
게이트: `check_tex_numbers.py --distinct main_pre_slot_2026-09-10.tex main.tex`
= MISSING none, ADDED = {4.77, 0.49, 1.80, 0.20, 4.39, −6.87, −8.82, −5.42, 52.7, 32.4}
(모두 이 행의 수치), NUMBERS 태그 52 → 54, 5쪽·overfull 0·초록 147단어.
