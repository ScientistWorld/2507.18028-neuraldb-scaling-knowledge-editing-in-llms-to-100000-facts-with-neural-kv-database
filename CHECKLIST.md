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
