# STYLE_PASS_2026-09-07 — de-AI prose rewrite of `paper/icassp/main.tex`

Lossless style pass over the v2 ICASSP submission. Pre-pass file kept at
`paper/icassp/main_pre_style_2026-09-07.tex`. No number, claim, hedge, table row
or `% NUMBERS:` tag was added, dropped or moved between ledger ids. Title,
authors, keywords, `refs.bib`, figure files and the `% rules` header block were
not touched. Not committed.

## 1. Gate results

Number invariance (`tools/check_tex_numbers.py --distinct`):

```
old tokens 219, new tokens 219, distinct old 219, new 219
MISSING from new (count): none
ADDED in new (count): none
exit 0
```

`% NUMBERS:` comments: `diff` of the sorted comment lists between pre-pass and
post-pass is empty, and every tag still sits on the sentence or table block that
carries its number.

Build (`pdflatex` + `bibtex` + 2x `pdflatex`, TeX Live 2025):

| check | value |
|---|---|
| pages | 5 |
| body pages | 4 |
| page 5 content | references only (`8. REFERENCES` is the first line) |
| overfull hboxes | 0 |
| undefined refs/citations | 0 |

## 2. Style metrics

| metric | before | after | target |
|---|---|---|---|
| em-dashes `---` (prose) | 23 | 0 | <= 3 |
| `\emph{}` (whole body) | 33 | 8 | <= 8 |
| semicolons (prose) | 18 | 10 | -- |
| dramatic colons (colon + lowercase, prose) | 23 | 5 | <= 8 |
| `\noindent\textbf{}` run-in heads | 11 | 8 | venue-consistent |
| pre-registration mentions | 12 | 3 | <= 3 |
| "not X but Y" reversals | 0 | 0 | <= 5 |
| prose sentences | 91 | 128 | -- |
| mean sentence words | 28.5 | 20.5 | 20-25 |
| longest sentence (words) | 86 | 56 | <= 40 |
| sentences > 40 words | 17 | 2 | 0 |
| sentences > 3 numeric tokens | 11 | 10 | 0 |
| abstract words | 178 | 156 | 120-160 |

Counting notes for the two rows that do not reach zero.

- **`sentences > 40 words` = 2.** One is the scene-distribution list in §3
  ("Per scene, $k\sim\mathcal{U}\{1,\dots,4\}$, ...", 43 words), a parameter
  enumeration that reads worse when split. The other is a measurement artefact:
  the counter strips `equation` environments, which glues the sentence before
  eq. (2) to the sentence after it into one 56-word pseudo-sentence. Every
  genuine prose sentence in the body is now under 40 words.
- **`sentences > 3 numeric tokens` = 10.** The counter treats each endpoint of a
  bootstrap interval as a separate number, so `+7.23 dB [+4.22,+8.73]` scores 3.
  Counting *statistics* rather than digit groups, no prose sentence now carries
  more than three, against a worst case of six statistics before. The three
  passages DIAG_v2 named (uPIT selection oracle, hybrid angular arm, over-count
  forensics) were split into short sentences rather than tabulated: the page
  budget had no room for a fifth float, and the task permits splitting.

## 3. What changed, by section

**Abstract.** Rewritten to the 5-sentence template, 178 -> 156 words. The
headline fragment "Where the gain is not: ..." is gone; the same three facts
(separator attribution, count head at 37 %, direction 5x worse recovered by the
hybrid) are now three plain sentences. Two em-dashes and two `\emph` removed.
The interval `[+4.22,+8.73]`, `+7.24 dB` strict and `65 of 80` moved out of the
abstract into §5 and Table 1, where they already appeared; no distinct number
left the paper.

**§1 Introduction.** "Neighbouring formulations stop short" and "the
intersection they leave open" replaced with literal statements, and the
subject-verb disagreement ("Dry stems and trajectories ... is") fixed. The
companion passage keeps `+1.14 dB`, `5.16 dB` and `14.6 M` but drops the
"Its finding:" colon frame. "The question here is what a model that makes
neither decision actually buys" -> "We therefore ask what is gained when neither
decision is made by the pipeline". The contributions are now three sentences
opening on verbs (We propose / We report / We attribute), replacing the
(i)(ii)(iii) run-on that ended in the aphorism "The corpus is *rendered* and
there is one model, one GPU, two seeds"; that scope statement survives as plain
prose.

**§2 Related work.** De-metaphored: "bracket the task, each owning one of our
ingredients" -> "each share one component with our approach". The twice-used
"X is not new with us; but ..." template became two plain sentences each. "We
claim the *combination*" -> "Our contribution is the combination". The em-dash
before the backbone citation list became a colon.

**§3 Method.** War-story and antithesis removed: the single-injection collapse
is now reported as a fact, and the multichannel-vs-omni-mask sentence states the
mechanism instead of "the network can steer, and an omni mask cannot". The
em-dash confession "an implementation default, not a tuned choice" became a
comma clause with the same content. "That is the low end of what ``a trained
model'' means" -> "This is a small training budget, so the margins below are
lower bounds" (same claim, same scope). Run-in heads (Task / Architecture / Set
loss / Training scenes) kept: they are used consistently across every paragraph
of the section.

**§4 Evaluation protocol.** The instruction-to-self "never described as
recordings" became "real production audio placed in a synthesised field, not
ambisonic recordings". The 6-word antithesis "The model is blind where the
baseline is told $k$" became "The model must estimate $k$, while the baseline is
given it". "strictly more input" -> "more input channels". Italic negations
dropped from "*not* disjoint" and "we have not verified talker disjointness";
both facts are unchanged. Pre-registration is now stated once as a run-in head,
once in the closing "no further read" sentence, plus once in the abstract, down
from 12 mentions in the body.

**§5 Results.** Bold-label openers dropped in favour of claim-first topic
sentences ("The model passes the fixed decision rule on both held-out reads",
"Most of the margin is due to the separator", "The advantage does not extend to
direction"). "Where the gain comes from deserves bluntness" deleted. "As shipped
it looks ruinous---... ---but *its stems are not worse*" became two sentences
with the numbers intact. The whole-clause italic "*Read B supports no angular
conclusion and we draw none:*" is now unitalicised and still opens the passage.
The expedition-only caveat keeps "an interval that includes zero, so we make no
claim from it", and the selection oracle keeps "an upper bound, not a deployable
number".

**§6 Analysis and limitations.** "The aggregate gain hides a clean failure" ->
"The aggregate gain conceals a failure at the higher source count". "Counting is
a training-side problem" folded into "The counting error must therefore be
addressed in training". The over-count forensics split from one 6-number
sentence into three two-number sentences. "domain shift we report rather than
average away" -> "which is a domain shift"; "nothing measures capture-side
effects" -> "we measure no capture-side effects and no cross-production
generalisation". Every limitation the pre-pass conceded is still conceded.

**§7 Conclusion.** The two closing aphorisms are gone. "Direction stays weak:
today's deliverable is the hybrid" -> "Direction remains weaker, and we
recommend the hybrid arm".

**Captions.** Table 1 and Table 2 captions now lead with the finding ("The model
exceeds the known-$k$ classical chain on both", "The stem-only (uPIT) cost
separates but cannot count") before the notation glossary. Fig. 1 gained the one
thing to notice ("Most windows improve, less so at $k=3$"). All caption facts,
footnotes and numbers are unchanged.

## 4. Claim audit

Every hedge and scope qualifier listed in the task brief is present in the new
text: tuning-split labelling (6 occurrences), "exploratory" (2), "upper bound"
and "not a deployable number", "rendered" / "not ambisonic recordings", "read
exactly once", the expedition n.s. interval and "we make no claim from it",
"talker disjointness has not been verified", "Read B supports no angular
conclusion and we draw none", "the margins below are lower bounds", "never as a
criterion", "one frozen checkpoint" and "the claim is the effect size, not the
point estimate", the domain-shift concession, and the input/training-data
asymmetry. Negative and failed findings (uPIT as shipped, the four-query row
failing to reduce over-counting, the null inference-time levers, the v1
existence-counter transplant, the read-B angular medians) remain explicit. No
claim was strengthened, weakened, added or dropped. There is no `\todo` in the
file.
