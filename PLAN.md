# Analysis plan

Written on 15 December 2026 at 11:47 IST, after the pilot (24 training problems) and after the main run
started, before any main-run output was read. The README reports against this plan and flags anything
that departs from it.

## Setup fixed before the main run

* Model: Qwen2.5-1.5B-Instruct (bf16, MLX), greedy decoding, at most 1,024 tokens, hunch's prompt.
* Direction: stratified hard-minus-easy difference of means at the last prompt token, from hunch's
  600 training problems (hard = 0 of 4 attempts right, easy = 4 of 4). Layer 17, chosen as the best
  validation AUROC among layers 8 to 24.
* Steering: add `alpha * v` to the residual stream after block 17 at every position. `alpha = 1`
  moves a state by the full average easy-to-hard gap (|v| = 4.08, about 7.5% of a typical state's norm).
* Grid: difficulty direction at alpha in {-4, -2, -1, 0, 1, 2, 4}. Controls: two random directions of
  the same length, drawn from the activations' covariance, orthogonal to `v` and carrying no difficulty
  signal on training problems, at alpha = +-4; one of them also at +-2.
* Problems: hunch's 400 validation and test problems, none of them used to estimate the direction.
* The pilot showed |alpha| = 8 breaks the model (repetition, 0% accuracy), so it is excluded.

## Hypotheses

1. **Manipulation check.** Steering towards "hard" lowers a separate P(correct) probe read four layers
   later (layer 24), and steering towards "easy" raises it. Random directions move it much less.
2. **Effort.** Towards "hard": longer solutions and more self-checking phrases. Towards "easy": shorter,
   fewer.
3. **Accuracy.** Two-sided: does making a problem look hard help (more care) or hurt (giving up,
   derailing)? The question that matters is whether any change is *specific*: the difficulty direction
   must differ from random directions of the same length at the same alpha.

## Measures

* Accuracy (hunch's grader; truncated = wrong). Paired differences from alpha = 0, with 95% intervals
  from 2,000 bootstrap resamples of problems.
* Tokens written, truncation rate, 4-gram repetition, and fluency: average negative log-likelihood of the
  steered text under the unsteered model, on a fixed subset of 100 problems.
* Behaviour counts from fixed regexes (`hardmode/behaviour.py`): self-checking, second thoughts, hedging,
  declaring the problem unsolvable.
* Heterogeneity: effects split by how hunch's four sampled attempts did on each problem (0 of 4, 1 to 3,
  4 of 4).

## Decision rules

* "Specific to difficulty" requires the difficulty-direction effect at alpha = +-4 to fall outside the
  range spanned by the random controls at the same alpha, with a paired interval excluding the random
  controls' mean.
* Text-quality guard: an alpha whose repetition or negative log-likelihood is far above alpha = 0 is
  reported as "broken", and accuracy changes there are not interpreted as behaviour.

## Amendments (15 December 2026, 11:58 IST, before any main-run output was read)

An independent code review, run on the pilot outputs only, led to these changes:

1. **Behaviour patterns tightened** (`hardmode/behaviour.py`). A bare "let's check" was mostly trial and
   error ("let's check each value"), and it appeared more at alpha = +4, which would have inflated
   "checks more when hard". Verification now needs explicit vocabulary (verify, double-check, recheck,
   sanity check) or "check" + an object ("check the answer"). The catch-all "let's re-..." in second
   thoughts (it matched "let's rewrite") became an explicit verb list. "Calls it unsolvable" is only
   looked for in the conclusion (last 400 characters) and needs a subject ("this is impossible"),
   because "no integer solutions" is routine in case analysis. A per-1,000-token rate was added because
   length changes with alpha. Matches on the pilot were hand-checked after the change.
2. **Fluency subset**: a fixed random sample of 100 evaluation problems (seed 0), not the first 100
   by id, which skipped whole subjects.
3. **Manipulation check**: the readout also reports the shift expected if the added vector simply
   passed through blocks 18 to 24 unchanged (alpha times the probe weight dotted with the vector), so
   only the measured shift beyond that is credited to the model.
4. **Correction**: layer 24 is seven layers after layer 17, not four.
5. **Sensitivity**: because the layer was chosen on validation problems, the main comparisons are also
   reported on the 200 test problems alone.
6. **Note on controls**: random direction 1 shows a little difficulty signal on held-out problems
   (validation AUROC 0.58, test 0.55, against 0.53 on training), which makes the specificity test
   slightly conservative.

## Changes after the main results were read (15 December 2026, from 13:31 IST)

None of these changes a planned measure or test. Item 3 is a judgement the plan's text-quality rule left open,
and the README says which result depends on it.

1. **Exploratory analysis added**: the rank correlation, across all 13 settings, between the layer-24
   readout and each behaviour (`exploratory_readout_vs_behaviour` in `results/analysis.json`, and
   `fig_confidence.png`). It was suggested by the results, so the README labels it exploratory.
2. **Viewer examples**: the fixed rules that pick examples were reordered so the first cards show the
   most common outcome at ±4 (a right answer going wrong), and the card titles were reworded to describe
   what each rule selects rather than an interpretation. Examples are still chosen by rule, from test
   problems only.
3. **Text-quality guard**: the plan did not put a number on "far above". The README gives the values
   and explains the call made (±4 strained, not broken).
4. `analyze.py` can read the compressed generations shipped in `results/`.
5. **Independent review of the first write-up** (an agent re-checked every README claim against the data).
   Checks it prompted were added to `analyze.py` under `post_hoc`, with their own random stream so the
   planned numbers did not move:
   - self-checking, hedging and accuracy at ±4 against each random direction separately;
   - the share of solutions that end in a repetitive loop;
   - test-only versions of the behaviour comparisons.
   The README was corrected where the review found errors or overstatements. The main ones:
   - self-checking at +4 is not specific against random direction 0 alone;
   - +4 text is more surprising than the random directions' text;
   - some solutions at ±4 end in loops;
   - the "gives up" pattern's matches in 2 unsteered solutions were ordinary reasoning steps, not giving up;
   - the wording changes appear only at +4, the setting whose text quality needed a judgement call.
6. **Disclosure.** `steer_generate.py`'s resume code (skipping a partly written last line) was edited at
   11:58, while the main run was in progress. The running process kept the version it started with. The
   two differ only in that resume path, and the run was never resumed. `behaviour.py` was edited at the
   same time, before any scoring of the main run.

