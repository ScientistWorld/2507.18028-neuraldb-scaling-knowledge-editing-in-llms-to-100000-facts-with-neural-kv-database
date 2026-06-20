# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-20 04:45] - none
- Read the paper and appendix details for NeuralDB.
- Implemented the proposed key/residual neural KV database and gated FFN
  retrieval module.
- Prepared the first compute job to test whether the method runs end-to-end.

### [2026-06-20 04:55] - none
- Audited method and evaluator: implementation contains NeuralDB computational
  steps, and `eval/` reads artifacts without importing `method/`.
- No job scores or logs were present, so the reproduction remains unverified.
- Resubmitting the smoke test to obtain real method and evaluation outputs.

### [2026-06-20 05:05] - method_runs
- Job `e91c2cf9-e69` completed with exit code 0.
- NeuralDB built a key/residual database, installed gated FFN retrieval, wrote
  `outputs/neuraldb_counterfact_mini/predictions.json`, and produced
  `scoring/scores.json`.
- The run exposed an invalid mini-benchmark specificity setup, so `core_claim`
  is not claimed until the corrected benchmark is rerun.

## Stop Justification
