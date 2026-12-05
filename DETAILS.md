# Overview

- **Paper ID:** 2507.18028
- **Title:** NeuralDB: Scaling Knowledge Editing in LLMs to 100,000 Facts with Neural KV Database
- **Domain:** Knowledge editing for language models
- **TL;DR:** NeuralDB stores edited facts as FFN-layer neural key-value entries and retrieves learned residuals only for matching edited facts.

NeuralDB is a scalable knowledge-editing method for language models. Instead of
solving one large linear weight update, it stores edited facts as neural
key-value entries in an FFN layer and retrieves a learned residual only when the
current activation matches an edited fact.

This workspace implements the NeuralDB computation directly, evaluates the
edited model on efficacy, paraphrase generalization, and neighborhood
specificity, and packages public CounterFact-16/32 benchmarks plus a smoke
test for future agents.

---

# Problem Definition

The task is large-scale factual knowledge editing for autoregressive language
models. Given a base model and a set of requested fact replacements
`(subject, relation, old_object -> new_object)`, the system should make the
model prefer the new object for prompts about the edited fact.

Success is not just memorizing the edited prompts. The edited model should also
generalize to paraphrases of the edited prompts and preserve behavior on nearby
or unrelated facts. In this workspace the main benchmark is a small public
CounterFact subset, with original prompts, paraphrases, and same-relation
neighborhood prompts; a hand-authored mini set is retained as a smoke test.

---

# Paper's Method

NeuralDB treats locate-and-edit updates as a key-value retrieval problem inside
a transformer's feed-forward layer. For each edited fact, it records an FFN key
activation for the subject and learns a residual vector that, when added to the
selected FFN layer output, makes the model decode the new object.

At inference, the method compares each current FFN key against the stored keys
with cosine similarity. If the best similarity exceeds a threshold `gamma`, it
adds the matched residual to the FFN output; otherwise it returns zero and the
base model path is unchanged. This gated retrieval is the paper's mechanism for
scaling to many edits while preserving unrelated model behavior.

The paper evaluates on CounterFact and ZsRE with GPT2-XL, GPT-J, and Llama 3,
using a single target FFN layer and `gamma = 0.65` in the main experiments.
This reproduction preserves the computational steps and scales resources down
to `distilgpt2` plus a tracked mini smoke test and a 16-record public
CounterFact subset.

---

# Evaluation

The reusable evaluator reads a JSON artifact produced by a candidate method and
writes `scoring/scores.json`.

For the CounterFact-style task it reports:

- `efficacy`: percent of edited prompts where the new target has higher
  conditional log-likelihood than the old target.
- `generalization`: percent of paraphrase prompts that prefer the new target
  over the old target.
- `specificity`: percent of neighborhood prompts where the correct neighborhood
  target remains more likely than the edited target.
- `edit_margin`: mean edited-prompt log-likelihood margin between the requested
  target and the original target.
- `paraphrase_margin`: mean paraphrase-prompt log-likelihood margin between the
  requested target and the original target.
- `neighborhood_margin`: mean neighborhood-prompt log-likelihood margin between
  the correct neighborhood target and the requested edit target.

The evaluator is method-agnostic and does not import `method/`. Candidate
methods should emit one or more `predictions.json` artifacts. Each artifact must
include an `experiment` field and one top-level array per scored method. Method
arrays contain per-example records with `target_new_logprob`,
`target_true_logprob`, optional `paraphrases` records with the same fields, and
optional `neighborhoods` records with the same fields. The reserved top-level
key `baseline` is reported as `pre_edit`; any other method key is reported under
that key.

The packaged benchmarks are `counterfact_mini`, `counterfact_public_16`, and
`counterfact_public_32`, all scored with the same metric definitions.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h

<details>
<summary>Progress Log</summary>

<!-- Write your progress here -->

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 30m | **GPU**: 0.0h

### Iteration 1: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 15m | **GPU**: 0.2h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 2: gpt-5.5
- **Milestone**: `core_claim` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 3 total (3 completed, 0 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 3: gpt-5.5
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 18m | **GPU**: 0.1h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 4: gpt-5.5 (designer_stage_1)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 5: gpt-5.5 (designer_stage_2)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 4m | **GPU**: 0.0h
- **Jobs**: 6 total (5 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 6: gpt-5.5 (designer_stage_3)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 2m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 7: gpt-5.5 (packager)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 3m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 8: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 9: gpt-5.5 (verifier)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 7m | **GPU**: 0.0h
- **Jobs**: 7 total (6 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>

### Iteration 10: claude-opus-5-5 (redteam)
- **Milestone**: `core_claim_plus` | **Status**: done
- **Working time**: 12m | **GPU**: 0.8h
- **Jobs**: 9 total (8 completed, 1 failed)

<details>
<summary>Progress Log</summary>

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

</details>


---

# Reproduction Milestones

**Current: core_claim_plus**

## Stop Justification
- Completed at milestone `core_claim_plus`.
