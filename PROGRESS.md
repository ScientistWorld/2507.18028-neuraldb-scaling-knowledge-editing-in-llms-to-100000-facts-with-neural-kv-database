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
- Continuation audit found the previous mini-specificity setup too weak for a
  robust `core_claim`; the current milestone remains `method_runs` until the
  stricter public CounterFact job completes.
- Job `25c5a86e-28b` failed before method execution with
  `ModuleNotFoundError: No module named 'data'`. The cause was script-style
  Python execution setting `sys.path[0]` to the entrypoint directory instead of
  the workspace root. The shell entrypoints now export the workspace root as
  `PYTHONPATH`.

## Remaining

- Run the fixed-config job in `scripts/run.sh` to score both the strengthened
  mini benchmark and `counterfact_public_16`.
- If public CounterFact results support improved efficacy/generalization while
  preserving specificity, update to `core_claim_plus`; otherwise inspect the
  artifact and tune on a separate development split before rescoring.
- Larger CounterFact/ZsRE-scale runs remain the natural next extension.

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

## Deviations from Paper

- Model scale: the paper reports GPT2-XL, GPT-J 6B, and Llama 3 8B. The first
  job uses `distilgpt2` so the full algorithm can be smoke-tested cheaply.
- Data scale: the paper uses CounterFact/ZsRE at thousands of edits. The first
  job uses a tracked mini CounterFact-style dataset to validate the method
  before scaling.
- These are resource/data scale-downs; the implemented computation remains the
  paper's NeuralDB procedure.
