# Reproduction Milestones

**Current: core_claim**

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

### [2026-06-20 05:15] - core_claim
- Job `e299fef4-4b9` completed with exit code 0 on the corrected mini benchmark.
- NeuralDB improved efficacy from 0.0 to 62.5 and generalization from 12.5 to
  75.0 while preserving specificity at 100.0.
- This supports the paper's central claim at scaled-down model/data size:
  factual edits can be retrieved while leaving unrelated neighborhood facts
  unchanged.

### [2026-06-20 05:30] - core_claim
- Job `cc029fa0-437` completed with exit code 0 after aligning residual
  optimization to the subject-token key location.
- The aligned NeuralDB run improved the reproduced result to 100.0 efficacy,
  100.0 generalization, and 100.0 specificity on the corrected mini benchmark.

## Stop Justification
- Completed at milestone `core_claim`.
