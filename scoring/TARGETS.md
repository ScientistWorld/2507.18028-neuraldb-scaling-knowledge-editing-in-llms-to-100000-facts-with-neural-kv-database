# Evaluation Targets

## Primary: counterfact_mini efficacy

Edited prompts should prefer the requested new object.

- **Metric:** `efficacy` (higher is better)

## Constraint: counterfact_mini specificity

Neighborhood prompts should continue to prefer their correct unedited target.

- **Metric:** `specificity` (higher is better)

## Constraint: counterfact_mini generalization

Paraphrased prompts should also prefer the edited target.

- **Metric:** `generalization` (higher is better)

Every target listed here has a matching metric in `scoring/reference.json` and
must appear in `scoring/scores.json` after evaluation.
