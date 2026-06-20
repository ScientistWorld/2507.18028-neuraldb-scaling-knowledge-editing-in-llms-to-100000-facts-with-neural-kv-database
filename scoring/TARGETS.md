# Evaluation Targets

## Primary: counterfact_public_16 efficacy

Edited prompts from the public CounterFact subset should prefer the requested
new object.

- **Metric:** `efficacy` (higher is better)

## Constraint: counterfact_public_16 specificity

Same-relation neighborhood prompts should continue to prefer their correct
unedited target.

- **Metric:** `specificity` (higher is better)

## Constraint: counterfact_public_16 generalization

Paraphrased prompts should also prefer the edited target.

- **Metric:** `generalization` (higher is better)

## Smoke test: counterfact_mini

The mini benchmark is retained as a fast end-to-end check. It uses the same
three metrics as `counterfact_public_16` but is lower weight.

Every target listed here has a matching metric in `scoring/reference.json` and
must appear in `scoring/scores.json` after evaluation.
