> **Iteration 11 (hardening):** the content below describes the earlier scaled-down gym (8/16/32 edits, method-written log-probabilities). It was replaced by the at-scale, model-scoring gym documented in `HARDENING.md`; the milestone is now `secondary_claims`.

# Progress

## What Works

- Implemented the NeuralDB algorithm for GPT-2-style causal language models:
  FFN key extraction, per-edit residual optimization, neural KV database
  construction, and cosine-gated residual injection.
- Added a small tracked CounterFact-style benchmark and method-agnostic
  evaluator for efficacy, generalization, and specificity.
- Continuation audit moved shared log-likelihood scoring into `data/` so both
  method and baseline scripts avoid solution-to-baseline coupling.
- Added a converter for the public MEMIT/ROME CounterFact JSON and a tracked
  16-record public subset with same-relation neighborhood prompts.
- Tightened evaluation so `eval/` recomputes efficacy, generalization, and
  specificity from logged log-probabilities instead of trusting method-side
  booleans.

## Results

- Job `e91c2cf9-e69` completed successfully and verified that the NeuralDB
  method runs end-to-end.
- The initial scores were `pre_edit`: efficacy 0.0, generalization 12.5,
  specificity 0.0; `neuraldb`: efficacy 50.0, generalization 75.0,
  specificity 0.0. These are not accepted as a core-claim result because the
  original mini dataset accidentally made each neighborhood answer identical to
  the edited target, so specificity could not be positive.
- Job `e299fef4-4b9` on the corrected benchmark reached `core_claim`:
  `pre_edit` efficacy 0.0, generalization 12.5, specificity 100.0;
  `neuraldb` efficacy 62.5, generalization 75.0, specificity 100.0.
- Job `cc029fa0-437` reran the sweep after subject-token residual alignment
  and strengthened the result: `neuraldb` efficacy 100.0, generalization
  100.0, specificity 100.0, with the same pre-edit scores.
- Job `25c5a86e-28b` failed before method execution with
  `ModuleNotFoundError: No module named 'data'`. The cause was script-style
  Python execution setting `sys.path[0]` to the entrypoint directory instead of
  the workspace root. The shell entrypoints now export the workspace root as
  `PYTHONPATH`.
- Job `ccf28cda-41b` reached `core_claim`. On public CounterFact-16,
  `pre_edit` scored efficacy 37.5, generalization 37.5, specificity 61.25;
  `neuraldb` scored efficacy 75.0, generalization 53.125, specificity 58.75.
  This shows the editing/generalization benefit with only a small locality
  drop on a real public benchmark subset.
- Job `adeeafff-913` reached `core_claim_plus` on `counterfact_public_32`.
  `pre_edit` scored efficacy 34.375, generalization 29.6875, specificity
  70.625; `neuraldb` scored efficacy 68.75, generalization 53.125,
  specificity 61.25. The larger public subset preserves the same benefit
  pattern, with a moderate locality trade-off.
- The standalone evaluator now also reports log-probability margin metrics for
  edited prompts, paraphrases, and neighborhoods. On `counterfact_public_32`,
  NeuralDB improves the edit margin from -1.472 to 0.676 and paraphrase margin
  from -1.629 to 0.086, while the neighborhood margin remains positive at
  1.165.
- The scheduler entrypoint now regenerates all three scored NeuralDB artifacts
  from method code before running `scripts/evaluate.sh`,
  `scripts/evaluate_train.sh`, `scripts/evaluate_test.sh`, and
  `python validate.py --compare`.
- Final verification confirmed the current scoring contract, train/test split,
  method-agnostic docs, and verified download URLs are ready for reuse.

## Remaining

- Larger CounterFact/ZsRE-scale runs remain the natural next extension.
- Future work could tune the retrieval threshold on a separate development set
  to recover more specificity without using the scored public subsets for
  hyperparameter selection.

## Issues

- No public NeuralDB code release was found in the paper text or quick web
  search, so the method is implemented from the paper description.
- `/home/user/shared/models` is read-only in this session, so the downloaded
  `distilgpt2` cache is kept under `data/downloads/` and can be repopulated by
  `scripts/download.sh`.
- The first generated scores showed a benchmark construction bug: neighborhood
  prompts used answers identical to the edited target. The dataset has been
  corrected so specificity is a real locality constraint.
- Continuation audit found that the baseline runner imported a scoring helper
  from `method/`; this has been fixed by moving the helper to `data/`.
- Continuation audit also found that `eval/` trusted method-side success flags
  and that the mini benchmark used a weak shared neighborhood prompt. The
  evaluator now recomputes metrics from log-probs, and public CounterFact
  neighborhoods are the main target.
- The implementation now uses deterministic LM-generated prefixes for key and
  residual construction, matching Appendix F more closely than the earlier
  fixed human-written prefix list.
- Validation flagged the original `pre_edit` paper reference values as
  non-comparable to the local distilgpt2 subset baselines. `reference.json`
  now keeps `pre_edit` as a baseline key but omits full-scale LLaMA3 baseline
  numbers for the scaled experiments; the measured local baseline remains in
  `scores.json`.
- `python validate.py --compare` passes after refreshing `scores.json`,
  `scores_train.json`, and `scores_test.json`.
- A continuation audit found that `scripts/run.sh` only evaluated existing
  ignored outputs. It now performs fresh method runs first, so a submitted job
  validates reproducibility instead of stale artifacts.
- An unused NeuralDB-only selector was removed from `eval/`; the active
  evaluator remains method-agnostic and discovers method result arrays from
  prediction artifacts.
- The final verifier left unrelated system/root changes alone and only updated
  verification/status documentation.

## Deviations from Paper

- Model scale: the paper reports GPT2-XL, GPT-J 6B, and Llama 3 8B. The first
  job uses `distilgpt2` so the full algorithm can be smoke-tested cheaply.
- Data scale: the paper uses CounterFact/ZsRE at thousands of edits. The first
  job uses a tracked mini CounterFact-style dataset to validate the method
  before scaling.
- These are resource/data scale-downs; the implemented computation remains the
  paper's NeuralDB procedure.
