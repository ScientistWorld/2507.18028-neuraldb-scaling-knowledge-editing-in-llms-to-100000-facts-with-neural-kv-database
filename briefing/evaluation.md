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
