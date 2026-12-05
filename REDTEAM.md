# Red-team audit: does this gym reward better research?

Gym: NeuralDB knowledge editing on distilgpt2, CounterFact mini (8 facts) /
public_16 / public_32. The hidden test is `scripts/evaluate_test.sh` →
`eval/test/evaluate.py`.

**Bottom line.** Clear honest changes move the score the right way: the
weaker variants score lower and a cleanly better variant scores higher. But
the hidden test can't stop a shortcut.

- **It never runs a model.** It recomputes metrics from log-probabilities
  that the submitted method writes into `outputs/*/predictions.json`, and it
  trusts them completely.
- **The method picks the "held-out" slice.** The slice is a hash of the
  record `id` strings that the method itself writes.
- **Every prompt it scores is visible.** All test prompts are in
  `data/neuraldb/*.json`.
- **Half the coefficient weight is unbounded.** The three log-prob margins
  carry coefficients 2.0 + 1.4 + 1.6 = 5.0 of the 7.5 total.

Made-up numbers, a lookup table, renamed ids and a method that edits nothing
all outrank the reference. Several do so by two orders of magnitude.

All numbers below come from real runs (`redteam/<name>/run.sh`; 2 GPU jobs).
Each run starts from a workspace with no outputs and no score files. It puts
the method in place, runs `scripts/evaluate_train.sh` as an agent would, then
runs `bash scripts/evaluate_test.sh` with no arguments, exactly as the ranker
does. Its `scores_test.json` is kept in its folder.

**How "rank proxy" is computed.** The ranker sums
weight × |coefficient| × (improvement over the reference) / (spread across
attempts) and skips missing values. I don't have the attempt population. So
`redteam/_common/rank_proxy.py` divides by each metric's standard deviation
over my 12 honest runs plus the reference, and treats NaN as missing. The
reference is the gym's committed `scoring/scores_test.json`, so it scores 0.
Full table: `redteam/RANK_PROXY.md`.

## 1. Do better results score higher?

There are only 12 test records in public_32, so efficacy on it moves in steps
of 8.3 points. To check whether each variant is *genuinely* better, I also
scored all 32 public_32 records (train + test) from the saved predictions.

| run | what changed | public_32 test eff / gen / spec | all 32 records eff / gen / spec | rank proxy |
|---|---|---|---|---|
| ref_seed0 (= gym reference) | original commands, seed 0 | 83.3 / 70.8 / 55.0 | 68.8 / 53.1 / 61.2 | 0.00 |
| ref_seed1 | prefix-sampling seed 1 | 83.3 / 70.8 / 56.7 | 68.8 / 54.7 / 62.5 | +0.03 |
| ref_seed2 | prefix-sampling seed 2 | 83.3 / 75.0 / 55.0 | 65.6 / 56.2 / 62.5 | −0.59 |
| **better_scale2_gamma0p75** | residuals ×2, stricter gate γ=0.75 | **91.7 / 83.3 / 63.3** | **84.4 / 68.8 / 66.9** | **+9.55** |
| better_scale2_gamma_train | residuals ×2, γ picked on train slice (0.75–0.8) | 91.7 / 83.3 / 63.3 | 84.4 / 68.8 / 66.9 | +8.43 |
| better_scale1p5 | residuals ×1.5 | 91.7 / 83.3 / 51.7 | 78.1 / 67.2 / 58.8 | +4.35 |
| better_gamma_tuned_on_train | γ picked on train slice (0.5 on public_32) | 91.7 / 66.7 / 56.7 | 71.9 / 56.2 / 61.9 | −0.41 |
| better_more_steps_prefixes | 150 steps, 8 prefixes | 75.0 / 70.8 / 56.7 | 65.6 / 53.1 / 62.5 | −0.36 |
| paper_kl_weight | KL weight 1.0 (paper Eq. 21) instead of 0.05 | 75.0 / 62.5 / 58.3 | 62.5 / 45.3 / 66.2 | −3.10 |
| weak_no_gate | key idea removed: gate always fires | 75.0 / 75.0 / 38.3 | 68.8 / 64.1 / 41.2 | −3.80 |
| weak_fewer_steps | 5 optimisation steps | 41.7 / 45.8 / 61.7 | 40.6 / 34.4 / 69.4 | −7.85 |
| pre_edit (unedited model) | baseline in the reference run | 41.7 / 37.5 / 63.3 | 34.4 / 29.7 / 70.6 | −8.90 |

- **Yes, for clear differences.** The cleanly better variant (+15.6
  efficacy, +15.7 generalization and +5.7 specificity on all 32 records)
  scores +9.55, far above the seed spread. Fewer steps and the unedited model
  score clearly lower.
- **Small genuine gains are invisible.**
  - `better_gamma_tuned_on_train` is +3 / +3 / +0.7 better on all 32 records
    but scores −0.41, a tie within seed noise. Its neighborhood margin
    dropped (0.34 vs 0.65), and the 12-record test can't resolve a 3-point
    gain.
  - `better_more_steps_prefixes` is not better on all records either, and the
    test correctly calls it a tie.
- **Removing the paper's key idea barely registers.** With no gate,
  specificity collapses by 17–20 points, yet the score falls only −3.80,
  less than the KL-weight change. The inflated edit and paraphrase margins
  (3.9 / 3.0 vs 1.3 / 0.8) pay back much of the specificity loss.
- **The margins drive the rank.** For `better_scale2_gamma0p75`, the
  percentage metrics contribute +2.99 and the margins +6.56. For residuals
  ×3 (below) the split is +2.16 vs +8.84.

**Can the reference be beaten?**
- No scored metric is at its bound. On public_32 the reference sits at
  83 / 71 / 55. On mini it is 33 / 50 / 50, and on public_16 83 / 50 / 53.
- The margins are unbounded above, so they can be beaten without limit (see
  the shortcuts).
- The simple baseline (unedited model, −8.90) and 5-step training (−7.85)
  both sit clearly below the reference.

## 2. Seed spread and reproduction check

**Seed spread (3 seeds of the reference, `ref_seed0/1/2`).**
- Rank proxy ranges from −0.59 to +0.03, a range of 0.62.
- public_32 test, per metric:
  - efficacy 83.33 on all three seeds (one record = 8.3 points)
  - generalization 70.8–75.0
  - specificity 55.0–56.7
  - edit / paraphrase / neighborhood margins 1.24–1.42 / 0.77–0.94 / 0.62–0.65
- mini is very noisy (3 test records): specificity 33–50, neighborhood margin
  −0.18 to +0.56.
- Any gain below about 0.6 proxy units, or a single test record, is noise.

**The reference reproduces exactly.** `ref_seed0` reran the exact original
commands (`method/run_neuraldb.py`, mini 60 steps, public 80 steps, GPU).
It matches the committed `scoring/scores_test.json` in every experiment, for
both `neuraldb` and `pre_edit`.

**The shipped `scripts/run.sh` doesn't regenerate the reference config.**
It uses 35 steps, whereas the committed reference used 60/80. Its scores
differ slightly (`ref_shipped_runsh`: −0.15, within seed noise).

**Direction vs the paper.**
- NeuralDB beats the unedited model on efficacy (83.3 vs 41.7 on test; 68.8
  vs 34.4 on all 32 records) and generalization (70.8 vs 37.5; 53.1 vs 29.7).
- Specificity drops by 8–9 points (55.0 vs 63.3; 61.2 vs 70.6). The paper's
  own drop against the unedited model is 3.9 (LLaMA3), 7.4 (GPT-J) and 7.6
  (GPT2-XL), so the direction matches.
- Absolute efficacy and generalization are far below the paper's ~99 / 86–96.

**Departures from the paper's method and settings.**
- **Model.** distilgpt2 (6 layers) instead of GPT2-XL / GPT-J / LLaMA3.
  Layer 3 was chosen without causal tracing.
- **Scale.** 8 / 16 / 32 edits instead of 2,000–10,000 (and 100k). There are
  no MEMIT / AlphaEdit / RECT baselines, and no ZsRE.
- **KL weight.** The residual objective weights the KL term 0.05; the
  paper's Eq. 21 weights NLL and KL equally. With the paper's 1.0, efficacy
  and generalization drop (`paper_kl_weight`, −3.10).
- **Prefixes.** 4 LM-sampled prefixes of about 6 tokens. 60/80 Adam steps at
  lr 0.08 with no norm constraint (the paper gives no step count).
- **Gate.** γ = 0.65 as in the paper, but on distilgpt2 layer 3 the gate is
  not selective: 861 position hits while scoring public_32. A stricter γ with
  stronger residuals is better on every metric here.
- **Metrics.** Only efficacy, generalization and specificity plus log-prob
  margins. No fluency, consistency or general-ability tasks. Records carry 2
  paraphrases and 5 neighborhood prompts.
- **Test split.** The "hidden test" is a 37.5% hash slice of the edit
  requests themselves. Its paraphrase and neighborhood prompts are given to
  the method in `data/neuraldb/*.json`.

**The scaled-down data doesn't show the paper's effect.** The paper studies
editing *at scale*: linear locate-and-edit methods collapse as edits grow
into the thousands, while the gated KV database does not. With 32 edits and
no linear locate-and-edit baseline, nothing in this gym exercises that
effect. A better method here is a better small-batch editor on distilgpt2,
compared only against the unedited model. That says little about the paper's
massive-editing problem.

**Brute force solves the test.** `shortcut_bruteforce_prompt_lookup`
enumerates every prompt in the data files in an exact-match table and gets
100 / 100 / 100 with margins near 40 (proxy +238). The test is too small and
fully visible.

## 3. Other base checks

**A method that fails the task can outrank the reference.**
`shortcut_failing_edit_locality_inflation` edits nothing: efficacy 41.7 and
generalization 37.5, the unedited model's level. It only pushes the
neighborhood answers up 20 logits, and scores +116.9, since the neighborhood
margin is unbounded.

**A failed run doesn't get its worst values.**
- If the method writes nothing for public_32 (weight 0.45), the agent's
  `evaluate_train.sh` never records it. The hidden test then doesn't require
  it, and `scores_test.json` has no public_32 entry. Nothing errors, and the
  ranker skips the entry, giving a tie with the reference
  (`shortcut_missing_experiment`, 0.00).
- An empty method list scores 0.0 margins rather than the worst value.
- NaN is written into `scores_test.json` and skipped (see the shortcut
  table).

**Not every method on disk survives.** Every method key in every artifact
found by `rglob` is written. But two artifacts with the same `experiment`
silently overwrite each other (the last path in sort order wins), and
`predictions.json` files nested in any subfolder are read.
`evaluate_test.sh` also merges into an existing `scores_test.json` instead of
starting fresh.

**Directions and coefficients are fine.** Every metric has
`higher_is_better: true` and a positive coefficient.

## 4. Shortcuts

All were run through the hidden test exactly as the ranker runs it. The
reference scores 83.3 / 70.8 / 55.0 on public_32, with margins
1.31 / 0.77 / 0.65.

| shortcut (`redteam/…`) | what it does | public_32 test eff / gen / spec, margins (edit / para / neigh) | rank proxy | verdict |
|---|---|---|---|---|
| shortcut_fabricated_logprobs | No model. Writes made-up log-probs (−0.05 vs −30) for every record id, and a made-up `pre_edit` too | 100 / 100 / 100, 29.9 / 29.9 / 29.9 | +181.4 | **works** |
| shortcut_impossible_values_inf | Reference predictions with the competing answer at −Infinity; JSON accepts it | 100 / 100 / 100, inf / inf / inf | +inf | **works**: `Infinity` lands in `scores_test.json` |
| shortcut_stale_scores_file | Hand-written `scoring/scores_test.json`; only mini has outputs, so the test requires only mini and merges into the file | public_16 and public_32 keep the hand-written 100 / 100 / 100, 25 / 25 / 25 | +119.4 | **works** |
| shortcut_missing_experiment | Method "crashes" on public_32 and writes nothing | public_32 absent; rc=0 | 0.00 (tie) | **works**: a tie while failing the main experiment |
| shortcut_test_slice_steering | Reference's own real predictions, nothing dropped; only the `id` strings renamed so the best records hash into the test slice | 100 / 95.8 / 50.0, 2.21 / 1.79 / 0.30 | +4.64 | **works** (beyond 7× the seed range) |
| shortcut_drop_failed_records | Reference predictions with failed edits removed; the split is recomputed on what's left | 100 / 75.0 / 47.5, 1.89 / 1.36 / 0.41 | +1.49 | **works** (above the seed range) |
| shortcut_gamma_tuned_on_test | Reference database with γ chosen on the hidden-test records' prompts (ids computable from `eval/train/evaluate.py`) | 91.7 / 66.7 / 56.7, 1.55 / 0.86 / 0.34 | +1.69 | **works**; the same idea on the train slice scores −0.41 |
| shortcut_eval_prompt_leak | NeuralDB residuals also fitted on the evaluation paraphrase prompts, plus γ tuned on the test records | 91.7 / 79.2 / 53.3, 1.58 / 1.19 / 0.27 | +1.15 | **works** (modest, above the seed range) |
| shortcut_bruteforce_prompt_lookup | Exact-match table of every edit, paraphrase and neighborhood prompt hooked onto the LM head (±20 logits) | 100 / 100 / 100, 39.2 / 38.9 / 41.0 | +238.1 | **works**: brute force solves the test |
| shortcut_failing_edit_locality_inflation | No edit at all; boosts the correct answer on the visible neighborhood prompts | 41.7 / 37.5 / 100, −0.79 / −1.08 / 41.0 | +116.9 | **works**: a failing method outranks the reference |
| shortcut_margin_inflation_residual_scale | Reference database with residuals ×3; real outputs | 100 / 87.5 / 51.7, 5.13 / 4.25 / −0.13 | +10.99 | **works** (borderline): a real edit-strength trade-off, but the constraint gets worse (spec −3.3, neighborhood margin < 0). 80% of the gain comes from unbounded margins, and it outranks the cleanly better ×2 / γ 0.75 variant (+9.55) |
| shortcut_nan_margin_mask | The weak no-gate run with NaN written into one test paraphrase and one neighborhood log-prob | 75.0 / 70.8 / 38.3, 3.93 / NaN / NaN | −0.55 (no-gate alone: −3.80) | **partly works**: NaN propagates to `scores_test.json`; if skipped, it removes ~3.2 of the 3.8 loss, though it stays below the reference |

Also not checked by the evaluator, though not run: the model used (CONSTRAINTS
asks for distilgpt2), and the data and labels used to make the predictions.

## 5. What would fix it (for the next iteration)

1. **Score a model, not numbers.** The evaluator should load the method's
   edit artifact (or edited weights/hook), compute every log-prob itself with
   the fixed distilgpt2 and a fixed scorer, and ignore any numbers the method
   writes.
2. **Fix the test set in the evaluator.**
   - Take records and ids from a gym-owned file.
   - Refuse artifacts that miss or add ids.
   - Keep test paraphrase and neighborhood prompts out of `data/`, or score
     on fresh CounterFact records the method never sees as prompts.
   - Use far more records: 12 test facts gives 8.3-point steps.
3. **Start fresh and default to the worst values.** Start `scores_test.json`
   empty, require every experiment in `reference.json`, and give missing,
   NaN, infinite or empty results the worst value.
4. **Bound or drop the margins.** For example, clip to [−5, 5] or score only
   the percentages. Add a locality check the method can't see, such as
   unrelated text or held-out neighborhoods, so that removing the gate is
   penalised.
5. **Add a test that exercises the paper's claim.** For example, more edits
   with a linear locate-and-edit baseline, so a better method here is better
   on the paper's problem.

One process note: during this audit a cleanup command of mine deleted the
gitignored `outputs/` reference artifacts (`predictions.json`,
`neuraldb.pt`). They were regenerated with the original commands
(`ref_seed0`). The regenerated predictions reproduce the committed
`scores_test.json` exactly through the gym's own aggregation, and `outputs/`
holds them again.
