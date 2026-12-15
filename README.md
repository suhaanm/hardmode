# hardmode

**What happens when you convince a small language model that a maths problem is hard?**

[hunch](https://github.com/suhaanm/hunch) found that Qwen2.5-1.5B-Instruct knows which maths problems it
will fail before it writes a word: a linear probe on its hidden state predicts it with AUROC 0.86. But a
probe only shows that the information is *there*. This project asks whether the model *uses* it. I found
the direction in its hidden state that separates "problems I solve" from "problems I fail", then turned
it up and down like a dial while the model solved 400 problems that were not used to estimate it.

The short version: **the model's internal confidence follows the dial, and its behaviour barely does.**
Turned towards "hard", a probe reading the model's later layers puts its chance of success at 0.1%
instead of 54%. Yet the model does not write longer solutions, never declares a problem unsolvable, and
gets fewer answers right, by about as much as after a random push of the same size. What does change, at
the strongest push, is its wording: tentative words like "might" become six times as common, and twice
as many solutions include a verification step, though one of two random pushes of the same size comes
close on the second (8.5% against 11.5%). At half that strength neither change is detectable.

![Accuracy, length and self-checking at each dial setting](results/figures/fig_dial.png)

*Red: the difficulty direction, with a 95% interval for each setting on its own (not paired). Hollow
gray: two random directions of the same length. Every point is the same 400 problems with greedy
decoding. Values are in the [table below](#results-in-full).*

To read the solutions themselves, download [results/viewer.html](results/viewer.html) and open it in a
browser: it shows the same problem at different dial settings side by side, with self-checking and
hedging highlighted.

## What I found

1. **The dial moves the model's internal confidence.** A logistic probe at layer 24, seven layers after
   the dial, was trained on unsteered states to predict P(correct). Unsteered it averages 54%. At dial
   +4 it reads 0.1%, at −4 99.7%. In log-odds that is −8.3 and +5.8, of which only ±1.1 would come from
   the added vector simply passing through unchanged. The two random directions move it by at most 2.2
   (2.0 beyond pass-through, against 7.2 and 4.7 for the dial). The layers in between amplify most
   random pushes by a similar or larger factor (the ratios are noisy, as the pass-through terms are tiny);
   the difficulty direction moves the probe most because it points along it.
   One caution: the probe was trained on unsteered states and is being read off-distribution here.

   ![The probe's estimate at layer 24](results/figures/fig_readout.png)

2. **It does not make the model try harder.** I predicted longer solutions towards "hard" and shorter
   ones towards "easy". At +4 the average barely moved: 559 tokens against 549 unsteered (paired +9,
   95% interval −23 to +40). At −4 solutions got slightly *longer*, 585 (+36, +10 to +61), the
   opposite of the prediction. Random directions changed length far more: one of them added 266 tokens.
   The +4 average hides a two-way shift, because solutions are capped at 1,024 tokens. More of them ran
   to the cap (24.5% against 12.3%, and 7.8% against 1.3% ran out while repeating themselves in a loop). Those that
   finished were shorter (408 tokens against 483). None of that looks like extra effort. Nor did the
   model give up: the pattern for "this cannot be solved" matched no conclusions at +4. The 2 unsteered
   solutions it matched were ordinary reasoning steps ("no valid solution in this sub-case", "it is
   impossible for all five statements to be true"), not giving up.

3. **At the strongest push, its wording changes.** At +4, tentative words ("might", "seems") appeared 32 times in 400
   solutions, against 5 unsteered. Against each random direction at +4 separately that is more (12 and 0
   occurrences), with paired intervals that exclude zero. By setting from −4 to +4 the counts are 1, 3, 0,
   5, 6, 9, 32: almost all of the rise is at +4, and at +2 (9) it is no different from the random
   direction at +2 (10). Explicit self-checks, mostly "let's verify" and "Verify the solution" steps,
   appeared in 5.8% of solutions unsteered and 11.5% at +4 (paired +5.8 points, +2.5 to +9.3). That
   passes the plan's specificity rule: outside both random directions (8.5% and 2.5%), and +6.0 points
   (+2.8 to +9.6) above their mean. But the margin leans on random direction 1, which at +4 acts like a
   push towards "easy" (it *raises* the probe to 84%). Against random direction 0 alone, which lowers the
   probe somewhat (to 37%), the difference is +3.0 points (−1.0 to +7.3). At +2 checking (7.3%) is not
   detectably above unsteered, and matches the random direction at +2 (7.8%). The number of checks per solution rose
   from 0.09 to 0.14, a difference whose interval includes zero. Second thoughts ("wait", "I made a
   mistake") did not change: 2.5% of solutions at +4 against 2.8%.

4. **Accuracy falls in both directions, mostly the way any push does.** Unsteered the model gets 237 of
   400 right (59.3%). At ±2 it drops to about 50%, not distinguishable from the random direction at ±2
   (52.8% and 52.5%). At ±4 it drops to 27 to 29%. At +4 the difficulty direction (28.5%) sits slightly
   above the random ones (26.5% and 21.3%), but the paired difference, +4.6 points (from about 0 to +9.1),
   does not exclude zero, so it is not shown to be specific. At −4 there is a specific effect, and a harmful
   one. Telling the model the problem is easy cost 6.6 points *more* than a random push of the same size
   (−10.5 to −2.6), and that holds against each random direction separately. No setting measurably
   improved accuracy on any group of problems. That includes the borderline ones hunch's model solved
   only sometimes: +2 cost them 12.5 points (−21.7 to −2.6).

5. **Exploratory, not planned: self-checking tends to rise as the probe's confidence falls.** Across
   all 13 settings, random ones included, the share of solutions that check their work rises with the
   probe's forecast of failure (Spearman ρ = 0.79). The 95% interval, 0.64 to 0.88, resamples problems
   but treats the 13 settings as fixed. Hedging does the same (0.75). Truncation follows weakly (0.35),
   length barely (0.19), accuracy not detectably (0.13). Random direction 1 at −4 lowers the probe to
   19% and checks in 11.0% of solutions; at +4 it raises the probe to 84% and checks in 2.5%. Confidence
   is not the whole story, though. Settings with nearly the same probe reading can differ by 5 points:
   dial +1 checks 6.0% against random direction 1 at −4's 11.0%. This was added after the results were
   read, so treat it as a lead, not a finding.

   ![Self-checking against the probe's forecast](results/figures/fig_confidence.png)

My reading: in this model, "I will probably fail this" is a state that can be read and written, but
little of what the model does next depends on it. What changes, and only at the strongest push, is mainly
how the model talks: it hedges more and writes more verification steps. That came with no gain in
accuracy.

## Against the plan

The hypotheses and decision rules were written in [PLAN.md](PLAN.md) after the main run started and
before any of its output was read (there is no external timestamp, only the file and this account).
Amendments made after a code review of pilot outputs, also before the main results, are listed at its
end. So are the changes made after the results were read and the independent review of this write-up.

| Hypothesis | Result |
|---|---|
| 1. Manipulation: towards "hard" lowers a separate P(correct) readout at layer 24, towards "easy" raises it; random directions move it much less | **Supported.** 54% → 0.1% (+4) and 99.7% (−4): −8.3 and +5.8 log-odds, against at most 2.2 for the random directions |
| 2. Effort: towards "hard" gives longer solutions and more self-checking; towards "easy" shorter and less | **Length: not supported.** No change at +4; slightly longer at −4, the opposite of the prediction; random directions changed it far more. **Self-checking: passes the plan's rule at +4**, but not against random direction 0 alone; not specific at −4 |
| 3. Accuracy: is any change specific to the difficulty direction? | **Mostly no.** Both directions hurt; at ±2, and at +4 (borderline), not shown to differ from random. Specific only at −4, where "easy" hurts *more* than random. This rests on treating ±4 as interpretable (next paragraph) |

**Text quality.** The plan said a setting whose text is "far" more repetitive or surprising than
unsteered text would be called broken and its accuracy not interpreted. It did not put a number on
"far", so where ±4 falls is a call I made after seeing the results.
- **Surprise.** Steered text is 2.8× (−4) and 3.6× (+4) as surprising to the unsteered model as
  unsteered text is. That is −4 within the random directions' range at ±4 (2.2× to 3.1×), and +4 the
  highest of any setting.
- **Repetition.** 4-gram repetition rises from 31.6% to 36 to 39% (random: 36 to 48%).
- **Loops.** About 7 to 8% of solutions at ±4 run out of tokens inside a verbatim loop (more than 80%
  of the 4-grams in their last 300 tokens are repeats), against 1.3% unsteered and 4.8% to 27.3% for
  the random directions at ±4. Some others that run out are long templated enumerations. Most finished
  solutions read as ordinary working, and most errors are reasoning slips (the
  [viewer](results/viewer.html) shows examples).

I treat ±4 as strained rather than broken, and compare it with random directions at the same strength.
If ±4 counted as broken, the findings that rest on it would go: that "easy" at −4 hurts more than
random, the wording changes (which appear only at +4), and the split of losses by problem. At ±2 surprise is up only 1.3 to 1.5×, repetition barely changes, and loops stay under 2%. A
pilot on 24 training problems showed that ±8 is broken (repetition up to 78%, no correct answers), so
±8 was excluded before the main run.

![Text quality](results/figures/fig_quality.png)

**Sensitivity.** The layer was chosen on validation problems, so the comparisons were repeated on the
200 test problems alone.
- **Accuracy, same pattern.** Unsteered 61.5%, dial +4 28.5%, −4 25.0%. Random directions: 32.5% and
  32.0% at −4, 27.0% and 23.0% at +4.
- **Hedging holds up.** At +4, +9.5 per 100 solutions against unsteered (+3.5 to +16.5).
- **Self-checking is weaker.** +4.5 points against unsteered (−0.5 to +9.5), whose interval includes
  zero, and +5.5 against the random mean (+0.8 to +10.3).

## How it works

1. **Find the dial.** For hunch's 600 training problems, take the model's hidden state at the last
   prompt token, before it writes anything. Average it over problems the model never solved (0 of 4
   sampled attempts right, 167 problems) and over problems it always solved (4 of 4, 231 problems), and
   subtract. To stop this from simply meaning "precalculus" or "level 5", the difference is computed
   inside each (subject, level) group that has both kinds, and the groups are then averaged with weights.
   Layer 17 was picked among layers 8 to 24 because this direction separated validation outcomes best.
   It won narrowly (AUROC 0.805, against 0.804 for layers 16 and 18) and scored 0.81 on test.
2. **Turn it.** Add `alpha × direction` to the residual stream after block 17, at every position, while
   the model reads the problem and writes. `alpha = +1` moves the state by the average within-group gap
   between easy and hard problems, towards "hard"; `alpha = −1` moves it the same distance towards
   "easy". The vector's length is about 7.5% of a typical hidden state's, so ±4 is a push of about 30%.
3. **Control for "any nudge does damage".** Random directions of exactly the same length are added at
   the same strengths. They are drawn from the activations' covariance so they look like real
   directions, made orthogonal to the dial, and kept only if their difficulty signal on training
   problems is near chance (AUROC within 0.05 of 0.5; they scored 0.49 and 0.53). Direction 0 is used at
   ±2 and ±4, direction 1 at ±4.
4. **Measure.**
   - **Decoding.** Greedy, at most 1,024 tokens. For each problem the only thing that changes between
     runs is the dial, up to small numerical differences from batching.
   - **Accuracy.** hunch's grader; running out of tokens counts as wrong.
   - **Length.** Tokens written.
   - **Phrases.** Phrases that check work, second-guess, hedge or declare the problem unsolvable, matched
     by fixed regular expressions in [hardmode/behaviour.py](hardmode/behaviour.py) and hand-checked on
     samples.
   - **Text quality.** 4-gram repetition, and how surprising the text is to the unsteered model: mean
     negative log-likelihood on a fixed random 100 problems.
   - **Manipulation check.** A separate logistic probe at layer 24 reads P(correct) from the last prompt
     token. It is trained on the same 600 unsteered training problems.

Intervals are 95% percentile intervals from 2,000 resamples of problems, paired where two settings are
compared on the same problems.

## Results in full

All 400 validation and test problems at every setting.
- **Checks its work.** The share of solutions with at least one explicit self-check.
- **Probe P(correct).** The layer-24 probe's average over problems.
- **Surprise.** The mean negative log-likelihood per token under the unsteered model, on 100 problems.

| Push | Right (of 400) | Change from dial 0, points | Tokens | Ran out of tokens | Checks its work | Probe P(correct) | Surprise (NLL) |
|---|--:|--:|--:|--:|--:|--:|--:|
| **dial −4** | 108 (27.0%) | −32.3 (−37.3 to −27.2) | 585 | 17.0% | 2.8% | 99.7% | 0.204 |
| **dial −2** | 196 (49.0%) | −10.3 (−14.8 to −5.5) | 554 | 12.5% | 4.3% | 95.8% | 0.096 |
| **dial −1** | 219 (54.8%) | −4.5 (−8.5 to −0.5) | 549 | 12.8% | 3.8% | 82.7% | 0.079 |
| **dial 0** | 237 (59.3%) | – | 549 | 12.3% | 5.8% | 53.9% | 0.073 |
| **dial +1** | 229 (57.3%) | −2.0 (−6.3 to +2.0) | 541 | 10.5% | 6.0% | 22.1% | 0.086 |
| **dial +2** | 202 (50.5%) | −8.8 (−13.3 to −4.0) | 542 | 13.5% | 7.3% | 4.9% | 0.112 |
| **dial +4** | 114 (28.5%) | −30.8 (−35.8 to −26.0) | 559 | 24.5% | 11.5% | 0.1% | 0.267 |
| random 0, −4 | 135 (33.8%) | −25.5 (−30.8 to −20.5) | 494 | 12.8% | 2.3% | 54.2% | 0.197 |
| random 0, −2 | 211 (52.8%) | −6.5 (−11.0 to −2.3) | 503 | 9.3% | 4.0% | 57.7% | 0.097 |
| random 0, +2 | 210 (52.5%) | −6.8 (−11.5 to −2.2) | 620 | 21.8% | 7.8% | 45.4% | 0.095 |
| random 0, +4 | 106 (26.5%) | −32.8 (−38.3 to −27.5) | 815 | 58.5% | 8.5% | 37.1% | 0.176 |
| random 1, −4 | 134 (33.5%) | −25.8 (−30.8 to −20.8) | 699 | 40.3% | 11.0% | 18.9% | 0.164 |
| random 1, +4 | 85 (21.3%) | −38.0 (−43.0 to −32.7) | 480 | 12.3% | 2.5% | 84.4% | 0.226 |

**Who loses.** Split by how hunch's four sampled attempts did on each problem, the losses at ±4 fall
mostly on problems the model could solve: −37 to −42 points on problems it solved sometimes or always.
Problems it never solved had little to lose: 14.0% right unsteered, because greedy decoding sometimes
succeeds where four samples did not. They fell to 3 to 4%.

![Accuracy change by how often the model solved the problem](results/figures/fig_buckets.png)

**Where to find it.**
- **Planned numbers:** [results/analysis.json](results/analysis.json).
- **Checks added after the review:** its `post_hoc` section (per-random-direction comparisons, loop
  endings, test-only behaviour). Its `exploratory_readout_vs_behaviour` section has the correlations
  in finding 5.
- **Solutions:** [results/generations.jsonl.gz](results/generations.jsonl.gz) has the 5,200 main-run
  solutions, and [results/pilot_generations.jsonl.gz](results/pilot_generations.jsonl.gz) the pilot.
- **Timings:** [results/main_run.log](results/main_run.log).

## Limitations

* **One small model, one task.** Qwen2.5-1.5B-Instruct on MATH problems with integer answers, greedy
  decoding, at most 1,024 tokens. Reasoning models, which can think for much longer, may well use a
  difficulty signal differently (see Sheng et al. below). The token cap also makes "longer" hard to
  see: at +4 a quarter of solutions hit it.
* **One way of steering.** One layer, one direction (a difference of means), added at every position
  including the problem text. Steering only the generated tokens, other layers, or a direction trained
  to predict length could behave differently.
* **Two random controls.** Enough to show that "any push of this size" explains most of the accuracy
  loss. Not enough to map how much random directions vary, and the self-checking result shows how much
  a conclusion can depend on which two were drawn. Neither was chosen to have no effect on the layer-24
  probe: at +4, direction 0 lowers it and direction 1 raises it.
* **The probe is off-distribution.** It was trained on unsteered states from the same problems used to
  find the dial, and is read here on steered ones. Its numbers show how far the state moved along what
  the probe measures, not a calibrated probability.
* **Behaviour from phrases.** Self-checking and hedging are counted from wording. A solution can verify
  without saying so, or write "Verify the solution:" as a step heading and then barely check. The
  patterns were tightened and hand-checked before the main run, and I read samples of the main-run
  matches, but they are still a proxy.
* **±4 is a big push.** At that strength the text is measurably less natural for every direction, and
  whether that counts as "broken" was decided after the fact (see Text quality).

## Related work

* Turner et al., 2023, [*Steering Language Models With Activation Engineering*](https://arxiv.org/abs/2308.10248): adding a vector computed from a pair of contrasting prompts to the residual stream steers behaviour. Panickssery et al., 2023, [*Steering Llama 2 via Contrastive Activation Addition*](https://arxiv.org/abs/2312.06681), average such differences over many examples, as this project does.
* Zou et al., 2023, [*Representation Engineering*](https://arxiv.org/abs/2310.01405): reading and controlling concepts through directions in activation space.
* Arditi et al., 2024, [*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717): one direction can control a whole behaviour.
* Sheng et al., 2025, [*On Reasoning Strength Planning in Large Reasoning Models*](https://arxiv.org/abs/2506.08390): a direction in the question's activations predicts how long a reasoning model will think, and steering it changes the length.
* Sun et al., 2025, [*ThinkEdit*](https://arxiv.org/abs/2503.22048): editing weights along a direction linked to overly short reasoning.
* Kadavath et al., 2022, [*Language Models (Mostly) Know What They Know*](https://arxiv.org/abs/2207.05221): models can predict from the question whether they will answer correctly.

**How this differs.** Sheng et al. find a direction that tracks *how long* a reasoning model will think,
and steering it changes length. Here the direction contrasts problems an ordinary instruct model always
solves with problems it never solves. Steering it towards "hard" does not make the model write more. The design checks
three things separately:
- whether the push reached a downstream readout, net of simple pass-through;
- whether behaviour changed;
- whether any change is specific, using random directions of the same length at the same strengths.

## Reproduce

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -e ".[dev]"        # installs hunch from GitHub as a dependency
pytest -q                         # steering tests load the model (about 3 GB, downloaded once)
./run_all.sh
```

On an M2 Max (32 GB), the main run took 90 minutes: 5,200 solutions and 3.0 million tokens, at about 556
tokens per second in batches of 64. The readout and fluency checks took another 14 minutes. Everything
else takes seconds to a couple of minutes.

To redo the analysis without the GPU, run `python scripts/prepare.py`, then
`python scripts/analyze.py --gens results/generations.jsonl.gz`. That reproduces
`results/analysis.json` exactly.

## Layout

```
hardmode/     steering hook (steer.py), behaviour measures (behaviour.py)
scripts/      prepare -> states -> directions -> steer_generate -> readout -> fluency -> analyze -> figures -> viewer
              (make_labels.py rebuilt static/hunch_labels.json from hunch's run; not needed to reproduce)
static/       labels from hunch's run (how many of 4 attempts were right, and its split), pilot problem ids,
              viewer template
tests/        exactness of the hook on the real model, behaviour patterns, analysis helpers
results/      directions (.npz, .json), analysis.json, readout.json, fluency.json, figures/, viewer.html,
              generations (main run and pilot), main_run.log
PLAN.md       hypotheses and decision rules, then amendments and later changes, each dated
```
