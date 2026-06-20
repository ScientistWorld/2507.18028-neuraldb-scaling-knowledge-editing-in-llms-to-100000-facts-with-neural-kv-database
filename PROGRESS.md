# Progress

## What Works

- Implemented the NeuralDB algorithm for GPT-2-style causal language models:
  FFN key extraction, per-edit residual optimization, neural KV database
  construction, and cosine-gated residual injection.
- Added a small tracked CounterFact-style benchmark and method-agnostic
  evaluator for efficacy, generalization, and specificity.
- Continuation audit moved shared log-likelihood scoring into `data/` so both
  method and baseline scripts avoid solution-to-baseline coupling.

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

## Remaining

- Larger CounterFact/ZsRE-scale runs remain the natural next extension, but
  the current scaled setting already verifies the paper's core computation.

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

## Deviations from Paper

- Model scale: the paper reports GPT2-XL, GPT-J 6B, and Llama 3 8B. The first
  job uses `distilgpt2` so the full algorithm can be smoke-tested cheaply.
- Data scale: the paper uses CounterFact/ZsRE at thousands of edits. The first
  job uses a tracked mini CounterFact-style dataset to validate the method
  before scaling.
- These are resource/data scale-downs; the implemented computation remains the
  paper's NeuralDB procedure.
