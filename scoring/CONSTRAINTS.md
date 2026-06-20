# Scientist Constraints

Future agents should hold the task data and evaluation protocol fixed unless
they add a clearly named new experiment.

## Data

Use the prompts and labels in `data/neuraldb/counterfact_public_32.json` for
`counterfact_public_32`, `data/neuraldb/counterfact_public_16.json` for
`counterfact_public_16`, and `data/neuraldb/counterfact_mini.json` for
`counterfact_mini`. Do not improve scores by changing labels, dropping hard
examples, or evaluating on different prompts.

## Evaluation

Emit method artifacts in the same schema consumed by
`eval/evaluate_neuraldb_outputs.py`. Do not import the submitted method from
`eval/`, and do not regenerate method outputs inside the evaluator.

## Model Scale

For direct comparison on `counterfact_mini`, use the downloaded `distilgpt2`
weights in `data/downloads/distilgpt2`. Larger models or larger edit sets must
be recorded as separate experiments.

## Compliance Checklist

- [ ] Uses `data/neuraldb/counterfact_public_32.json` unchanged for the main public-data score
- [ ] Uses `data/neuraldb/counterfact_public_16.json` unchanged for the smaller public-data score
- [ ] Uses `data/neuraldb/counterfact_mini.json` unchanged for `counterfact_mini`
- [ ] Uses the shared artifact schema consumed by `eval/evaluate_neuraldb_outputs.py`
- [ ] Does not change benchmark labels or omit examples
- [ ] Direct `counterfact_mini` comparison uses `distilgpt2`
