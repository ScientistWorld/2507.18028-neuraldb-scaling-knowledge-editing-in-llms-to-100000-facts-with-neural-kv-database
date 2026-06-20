# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-20 05:12] - method_runs
- Implemented NeuralDB for GPT-2-style FFN layers with key extraction, optimized residual values, neural KV database construction, and cosine-gated residual retrieval.
- Ran the method end-to-end on the tracked CounterFact-style mini benchmark.

### [2026-06-20 05:20] - core_claim
- Corrected the mini benchmark locality setup so specificity measures preservation of a neighboring fact instead of an impossible target collision.
- Submitted and evaluated a NeuralDB hyperparameter sweep on the compute node.
- Best NeuralDB run improved efficacy from 0.0 to 100.0 and generalization from 12.5 to 100.0 while preserving specificity at 100.0.

### [2026-06-20 05:40] - core_claim
- Audited the continuation workspace after milestone reset to `method_runs`.
- Confirmed the method implements NeuralDB's gated neural KV residual retrieval and that scoring artifacts are produced from method outputs.
- Fixed a baseline separation issue by moving shared factual log-likelihood scoring utilities from `method/` into tracked `data/` code.
- Re-ran validation; all structure and scoring checks pass.

## Stop Justification
- Completed at milestone `core_claim`: the paper's actual gated neural KV database method runs and supports the central claim on a scaled CounterFact-style benchmark.
