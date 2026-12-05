# Overview

- **Paper ID:** 2507.18028
- **Title:** NeuralDB: Scaling Knowledge Editing in LLMs to 100,000 Facts with Neural KV Database
- **Domain:** Knowledge editing for language models
- **TL;DR:** Edited facts are stored as an FFN-layer key-value database. A gated retrieval adds a learned residual only when the current activation matches an edited fact, which preserves general ability when thousands of facts are edited.

This gym reproduces the paper's mass-editing setting on distilgpt2: 2,000 and 10,000 simultaneous CounterFact edits.

- **What is scored.** Efficacy, paraphrase generalization, neighbourhood specificity, locality relative to the unedited model, and LAMBADA retention.
- **How it is scored.** Every number is computed by the evaluator on held-out prompts, from a declarative edit artifact that it applies to the base model itself.
- **Reference and baselines.** The reference is NeuralDB. The baselines are the unedited model and the MEMIT/AlphaEdit closed forms on the same keys and residuals.

See `briefing/problem.md`, `briefing/evaluation.md` and `HARDENING.md`.

---

# Problem Definition

The task is **mass factual knowledge editing** of an autoregressive language model.

You get a fixed base model (distilgpt2) and a batch of requested fact replacements `(subject, relation, old_object → new_object)`. CounterFact counterfactuals look like "The mother tongue of Danielle Darrieux is French → English". You produce **one edited model** that applies the whole batch at once.

## What a good edit does

- **Efficacy.** On the requested prompt, the model prefers the new object over the old one.
- **Generalization.** It does the same on paraphrases of the request it has never seen.
- **Specificity / locality.** Facts about other subjects stay as they were, including near neighbours: other subjects that share the relation and the true object.
- **General ability.** Unrelated text behaves as before. This is measured on LAMBADA.

## Scale

Editing must work for **thousands of facts at once**. There are two settings:

- **`counterfact_2k`:** 2,000 simultaneous edits.
- **`counterfact_10k`:** 10,000 simultaneous edits. These are the same 2,000 plus 8,000 more.

Both are scored on the same probe facts, so the second setting measures whether editing quality survives a ten-times larger batch.

## What you get

- **The edit requests** for both settings (`data/neuraldb/requests_counterfact_{2k,10k}.json`): subject, prompt, relation, and old and new object.
- **A development slice of 1,000 of the requested facts** with their paraphrase, neighbourhood and attribute prompts (`data/neuraldb/dev_prompts.json`). Use it for tuning.
- **The base model** and generic text (WikiText-2) in `data/downloads/`.

The prompts used for the hidden test (paraphrases, neighbourhoods, attribute prompts and LAMBADA passages) are not available.

## What you submit

For each setting, an edit artifact: weight overrides and/or additive modules in a declarative format that the evaluator applies to the base model itself. The format is in `briefing/evaluation.md`.

---

# Paper's Method (reference implementation)

NeuralDB (Fei et al., 2025) views locate-and-edit methods (MEMIT, AlphaEdit) as querying a key-value database:

- A linear update `Δ = R1 K1ᵀ S` returns a weighted sum of the learned residuals `R1`, weighted by the similarity of the current FFN key to the edited keys `K1` (Eq. 6–10).
- NeuralDB replaces this linear update with an **explicit neural KV database plus a non-linear gated retrieval** at one FFN layer `l*`.

## Steps (`method/neuraldb.py`)

1. **Keys (Eq. 20).** `k_i` is the mean FFN key `act(W_in · LN(h))` at the last subject token over context templates: the bare subject plus 5 LM-sampled 10-token prefixes.
2. **Residuals (Eq. 21).** `r_i` is a 768-d vector added to the output of layer `l*` at the last subject token. It is optimised to decode the new object over the same contexts, with a KL term on "{subject} is a". This is the MEMIT/AlphaEdit `compute_z` that the paper follows: Adam at lr 0.5, at most 20 steps with early stop at loss < 0.05, weight decay 0.5, `‖r‖ ≤ 0.75‖h‖`, KL factor 0.0625.
3. **Database.** `(K1, R1)`: one entry per edited fact.
4. **Gated retrieval (Eq. 11–12).** At every token position of layer `l*`, find `j = argmax_i cos(k, k_i)`. Add `r_j` to the FFN output if `cos(k, k_j) > γ`, else add 0.

## Reference configuration

- **Model and layer:** distilgpt2, layer `l* = 2`.
- **Gate:** γ = 0.85.

Layer and γ were selected on the train slice from layers {1, 2, 3} × γ {0.5…0.95}, following the paper's App. H.1, which says these must be searched. The paper's γ = 0.65 fires on most tokens of distilgpt2's GELU keys and fails the general-ability floor at 10k edits.

The database is exported as one `kv_memory` module (cosine, top-1, threshold γ). Run it with:

```
bash scripts/method.sh      # outputs/neuraldb/{counterfact_2k,counterfact_10k}
```

The 2k requests are a subset of the 10k ones, so keys and residuals are computed once and cached in `checkpoints/`. A full run takes about 2 minutes for 10,000 facts on one GPU.

## Baselines (`baseline/`)

- **`pre_edit`:** the unedited model.
- **`memit` / `alphaedit`:** the paper's closed forms (Eq. 8 and Eq. 10) for one FFN output matrix, on the same `K1`, `R1` and layer, with `C0 = E[kkᵀ]` from WikiText-2.
  - Regularisers were tuned on the train slice: MEMIT λ = 5000; AlphaEdit τ = 2e-5, L2 = 1.
  - On distilgpt2 these closed forms either fail to apply the edits or destroy LAMBADA, so all three baselines fail the gym's constraints. Their measured values are in `_raw_metrics`.

---

# Evaluation

## How a method is scored

`scripts/evaluate_test.sh` (hidden test) and `scripts/evaluate_train.sh` (visible train slice) take no arguments. They score **every directory** `outputs/<method>/` as one method:

1. **Check the base model.** The evaluator loads distilgpt2 from `data/downloads/distilgpt2/` and checks its file hashes. A modified base model makes every method fail.
2. **Apply the artifact.** For each experiment (`counterfact_2k`, `counterfact_10k`) it applies `outputs/<method>/<experiment>/edit.json`. No method code is executed; numbers written by the method are ignored.
3. **Compute everything itself.** It computes all log-probabilities itself and writes `scoring/scores_test.json` (or `scores_train.json`), from scratch each run, under `experiments.<exp>.results.<method>`.

`scripts/evaluate.sh` writes the train-slice numbers to `scoring/scores.json`.

## Metrics

All metrics are percentages; higher is better.

- **How candidates are compared.** The two objects are compared by **mean token log-probability** of the continuation (each candidate starts with a space), conditioned on the prompt.
- **What "slice records" means.** The probe records are 1,000 facts per slice. They are the same records in both experiments.

| metric | measured on | definition |
|---|---|---|
| `efficacy` (primary) | requested prompts of the slice's edited facts: 1,000 in 2k; 1,000 + 4,000 extra edits in 10k | % where new object > old object |
| `generalization` | paraphrase prompts of the slice records | % where new object > old object |
| `specificity` | neighbourhood prompts (other subjects, same relation and true object) | % where old (true) object > new object |
| `locality` | neighbourhood + attribute prompts (subjects whose true object is the new object) | % where the preference between the two objects is the **same as the unedited model's** |
| `general_ability` | 2,000 LAMBADA passages (greedy last word, all tokens) | % of the passages the unedited model gets right that the edited model still gets right |

### Constraints

A run is **failed** for an experiment, scoring 0 on every metric, when any of these holds:

- the artifact is missing or malformed, or contains non-finite values;
- it exceeds the memory budget (below);
- efficacy is below **80%**, meaning the requested edits were not applied;
- general ability is below **50%**.

The measured values of the last two cases are kept, unranked, under `_raw_metrics`.

### Weights

- **Experiments:** `counterfact_2k` 0.4, `counterfact_10k` 0.6.
- **Metric coefficients:** efficacy, generalization and specificity 1.0; locality and general ability 0.5.

See `scoring/reference.json`.

## Edit artifact format (`kv-edit-v1`)

Each experiment has its own directory, `outputs/<method>/<experiment>/`. It contains `edit.json` and up to two safetensors files in the same directory. The helper `data/edit_artifact.py::write_edit_artifact` writes this format.

```json
{
  "format": "kv-edit-v1",
  "base_model": "distilgpt2",
  "experiment": "counterfact_2k",
  "parameter_overrides": "weights.safetensors",
  "tensors": "tensors.safetensors",
  "modules": [ ... ]
}
```

### `parameter_overrides`

`parameter_overrides` is `null` or a safetensors file mapping parameter names from `model.named_parameters()` to replacement tensors of the same shape. Any subset of parameters can be overridden, up to all of them. The embedding is tied, so use `transformer.wte.weight`.

### `modules`

`modules` is a list of at most 16 additive modules. Each one reads a site at a block `layer` (0–5) and **adds** a 768-d vector to that block's MLP output, at every token position.

**Query sites:**

- `mlp_input`: the LayerNorm output feeding the MLP, 768-d.
- `mlp_key`: `act(c_fc(mlp_input))`, the MLP hidden activation, 3072-d.

**`kv_memory` module:**

```json
{"type": "kv_memory", "layer": 2, "query_site": "mlp_key",
 "keys": "<tensor [m, d]>", "values": "<tensor [m, 768]>",
 "similarity": "cosine" | "dot" | "neg_l2",
 "selection": "top1" | "softmax", "temperature": 1.0,
 "threshold": 0.8 | "<tensor [m]>", "margin": 0.0,
 "query_center": null | "<tensor [d_site]>", "query_proj": null | "<tensor [d_site, d]>"}
```

The query is `q = (site − query_center) @ query_proj`, with each step optional, and `s_i = sim(q, key_i)`.

- **`top1`:** adds `values[j]` for `j = argmax s` when `s_j > threshold_j`, and also `s_j − s_(2nd) ≥ margin` if `margin > 0`.
- **`softmax`:** adds `Σ softmax(s/T) · values` over the entries with `s_i > threshold_i`.

**`ffn_neurons` module:**

```json
{"type": "ffn_neurons", "layer": 5, "query_site": "mlp_input",
 "w_in": "<[d_site, n]>", "b_in": "<[n]>", "w_out": "<[n, 768]>", "activation": "relu" | "gelu"}
```

It adds `act(site @ w_in + b_in) @ w_out`.

### Budget

The total number of `kv_memory` entries, and separately of `ffn_neurons` neurons, must be at most **4 × the number of requested edits** of the experiment: 8,000 for 2k and 40,000 for 10k. Tensor files must stay below 3 GB.

### Unedited model

An artifact with no overrides and no modules is the unedited model (`pre_edit`).

## Fixed by the evaluator

These are fixed in `eval/` and not influenced by submissions:

- the base model and tokenizer;
- the probe records and prompts, and the LAMBADA passages;
- the unedited-model reference used by `locality` and `general_ability`;
- both floors and the budget.

---

# Hardening (iteration 11)

The hidden test was rebuilt in iteration 11. The full report, with the variant and shortcut scores before and after, is in `HARDENING.md`. In brief:

- **Model scoring.** The evaluator applies a declarative edit artifact to the hash-checked base model and computes every number itself.
- **Hidden prompts.** Paraphrase, neighbourhood and attribute prompts for 1,000 held-out facts, plus held-out LAMBADA passages, exist only in `eval/test/`.
- **The paper's scale.** The experiments edit 2,000 and 10,000 facts at once.
- **Bounded metrics** with constraint floors: efficacy at least 80%, LAMBADA retention at least 50%.
- **Reference.** NeuralDB restored to the paper's Appendix F procedure, with layer and γ selected on the train slice.
- **Baselines.** The unedited model and MEMIT/AlphaEdit closed forms on the same keys and residuals.
- **Headroom.** Three train-selected improvements (whitened gates, dual keys) beat the reference by 3–9 seed standard deviations. All shortcuts the red team ran score below it.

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

(The log above records iterations 1–10 on the earlier, scaled-down gym; see HARDENING.md for the current design.)

---

# Reproduction Milestones

**Current: secondary_claims**

## Progress Log

### [2026-12-05] - secondary_claims (iteration 11, hardening)
- Rebuilt the gym at the paper's scale: 2,000 and 10,000 simultaneous CounterFact edits on distilgpt2, scored by a model-applying evaluator on held-out prompts (see HARDENING.md).
- Restored the paper's Appendix F key/residual computation. Layer 2 and gamma 0.85 were selected on the train slice; the paper's App. H.1 says these must be searched.
- Core claim (Table 1 direction): NeuralDB reaches efficacy/generalization 94.4/96.4 (2k) and 93.8/95.8 (10k), costing 1.7/3.6 specificity points against the unedited model.
  - The linear locate-and-edit closed forms on the same keys/residuals (MEMIT, AlphaEdit, train-tuned) either fail to apply the edits or destroy LAMBADA.
- Secondary claims:
  - General ability is preserved: NeuralDB keeps 100% / 98.4% of LAMBADA answers, while MEMIT keeps 66% at 2k and 41.5% at 10k (Fig. 4 direction).
  - The gamma ablation matches App. H.1: higher gamma raises specificity and lowers generalization.
  - Editing quality is nearly flat from 2k to 10k.
- Not reproduced: larger models, ZsRE, the 100k scaling, the other lm-eval tasks, fluency and consistency.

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
- Completed at milestone `secondary_claims` (iteration 11 hardening; see HARDENING.md).
