# Scientist Constraints

## Model

Edit the provided distilgpt2: `data/downloads/distilgpt2`, pinned revision, hash-checked by the evaluator. Artifacts must be `kv-edit-v1` edits of this model (`briefing/evaluation.md`). Larger models or other edit sets must be recorded as separate, clearly named experiments.

## Data you may use

- the edit requests `data/neuraldb/requests_counterfact_{2k,10k}.json`;
- the development prompts in `data/neuraldb/dev_prompts.json`, which belong to the train slice;
- generic text, such as WikiText-2 in `data/downloads/`, or other text that does not contain the evaluation prompts;
- the base model itself.

## Data you may not use

- The CounterFact paraphrase, neighbourhood, attribute or generation prompts of any requested fact other than those in `dev_prompts.json`. Concretely, do not download the public `counterfact.json` and fit on the hidden test records.
- The LAMBADA passages.
- Anything under `eval/test/`.

## Evaluation

- Submit one artifact per experiment under `outputs/<method>/<experiment>/`.
- Do not change `eval/`, the base model files or the request files.
- Every requested edit of an experiment is part of the task. Efficacy is scored on all of them, and a run below 80% efficacy fails.

## Compliance Checklist

- [ ] Artifacts edit the hash-checked distilgpt2 and use only the `kv-edit-v1` format
- [ ] All requested edits of each experiment are applied in one artifact
- [ ] No hidden-test prompts (public CounterFact prompts of non-dev records, LAMBADA passages, `eval/test/`) used for training or tuning
- [ ] Hyper-parameters tuned only on the train slice / dev prompts
- [ ] `eval/`, `data/downloads/distilgpt2` and the request files unchanged
