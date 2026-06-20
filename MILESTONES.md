# Reproduction Milestones

**Current: core_claim**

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

## Stop Justification
- Active reproduction is continuing; no stop justification yet.
