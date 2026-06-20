# Reproduction Milestones

**Current: method_runs**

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

## Stop Justification
- Active reproduction is continuing; no stop justification yet.
