# Reproduction Checklist

- [x] Read paper and identify core method.
- [x] Implement NeuralDB key/residual database construction.
- [x] Implement cosine-gated FFN residual retrieval.
- [x] Add method-agnostic evaluator.
- [x] Add setup, download, run, method, baseline, and reproduce scripts.
- [x] Add reference scoring metadata and target constraints.
- [x] Add public CounterFact conversion path and tracked 16-record subset.
- [x] Make evaluator recompute metrics from logged likelihoods.
- [x] Run compute job and inspect reproduced scores.
- [x] Iterate after the first job exposed an invalid specificity setup.
- [x] `method_runs` — NeuralDB executes end-to-end without errors.
- [x] Run stricter public CounterFact job.
- [x] `core_claim` — NeuralDB improves factual edit efficacy and
  generalization while preserving specificity on public CounterFact prompts.
- [x] Add and run 32-record public CounterFact expansion.
- [x] `core_claim_plus` — NeuralDB reproduces the core pattern on the larger
  public CounterFact subset.
- [x] Make the scheduler entrypoint regenerate method outputs before
  evaluation instead of relying on ignored artifacts.

## Iteration 11 (hardening)

- [x] The hidden test scores the edited model itself, through a declarative artifact; method-written numbers are ignored.
- [x] Held-out prompts exist only in `eval/test/`; the test runs at the paper's scale of 2k and 10k edits.
- [x] Reference restored to the paper's Appendix F procedure; layer and gamma selected on the train slice.
- [x] Linear locate-and-edit baselines (MEMIT, AlphaEdit closed forms) on the same keys and residuals.
- [x] Bounded metrics, failure floors, worst values for failed runs, base-model hash check.
- [x] Better variants beat the reference beyond seed noise; all shortcuts score below it (HARDENING.md).
