# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-20 05:05] - method_runs
- Implemented the NeuralDB computation: FFN key extraction, residual optimization, neural KV database construction, and cosine-gated FFN residual injection.
- A compute job ran the scaled distilgpt2 pipeline end-to-end on the mini benchmark.

### [2026-06-20 05:25] - method_runs
- Tightened evaluation to recompute metrics from logged log-likelihoods instead of trusting method-provided success flags.
- Added a converted public CounterFact subset and prepared a fixed-config job to test the core claim on real benchmark prompts.

### [2026-06-20 05:30] - method_runs
- Job `25c5a86e-28b` failed before computation because script-style Python entrypoints did not include the workspace root on `PYTHONPATH`.
- Fixed the reusable shell scripts to export the workspace root before running method, baseline, evaluation, and reproduction entrypoints.

### [2026-06-20 05:36] - core_claim
- Job `ccf28cda-41b` ran NeuralDB end-to-end on the strengthened mini set and public CounterFact-16.
- On public CounterFact-16, NeuralDB improved efficacy from 37.5 to 75.0 and generalization from 37.5 to 53.125 while keeping specificity close to the pre-edit baseline (58.75 vs 61.25).
- Added a 32-record public CounterFact target for a next expansion run toward `core_claim_plus`.

### [2026-06-20 05:44] - core_claim_plus
- Job `adeeafff-913` ran the expanded fixed NeuralDB evaluation on mini, public CounterFact-16, and public CounterFact-32.
- On public CounterFact-32, NeuralDB improved efficacy from 34.375 to 68.75 and generalization from 29.6875 to 53.125, with specificity 61.25 compared with the pre-edit baseline's 70.625.
- The core edit/generalization/locality pattern is now reproduced on an additional public-data setting beyond the minimum.

### [2026-06-22 23:18] - core_claim_plus
- Refreshed the standalone evaluator so `scores.json` includes all declared success-rate and margin metrics.
- Validation passes with `python validate.py --compare`, including method/eval import separation and train/test score checks.

### [2026-06-22 23:22] - core_claim_plus
- Final verification kept the milestone at `core_claim_plus`.
- Generalized the standalone evaluator to score any method key in the shared prediction artifact schema.
- Cleaned method-facing language out of problem/evaluation guidance and revalidated the workspace.

### [2026-06-22 23:25] - core_claim_plus
- Updated the scheduler entrypoint so the next job regenerates NeuralDB outputs for mini, public CounterFact-16, and public CounterFact-32 before running all evaluators.
- Removed an unused NeuralDB-specific selector from `eval/` so the evaluator surface stays method-agnostic.
- Submitting a fresh GPU smoke job to prove the packaged environment can reproduce the current scores from method code and downloaded data, not stale ignored outputs.

### [2026-06-22 23:35] - core_claim_plus
- Final verification passed `python validate.py --compare`.
- Confirmed the strict method-agnostic files, scoring files, train/test evaluators, and download sources are suitable for gym use.
- Kept the milestone at `core_claim_plus`.

## Stop Justification
- Completed at milestone `core_claim_plus`; final verification found the workspace ready for gym use with scaled-down public CounterFact experiments.
