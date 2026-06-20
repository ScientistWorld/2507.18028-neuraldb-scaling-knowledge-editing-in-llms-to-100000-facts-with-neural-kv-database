# Evaluation Targets

## Primary: counterfact_public_32 efficacy

Edited prompts from the larger public CounterFact subset should prefer the
requested new object.

- **Metric:** `efficacy` (higher is better)

## Constraint: counterfact_public_32 specificity

Same-relation neighborhood prompts should continue to prefer their correct
unedited target.

- **Metric:** `specificity` (higher is better)

## Constraint: counterfact_public_32 generalization

Paraphrased prompts should also prefer the edited target.

- **Metric:** `generalization` (higher is better)

## Public smoke test: counterfact_public_16

The 16-record public subset is retained as a faster public-data check. It uses
the same three metrics as `counterfact_public_32` but is lower weight.

## Smoke test: counterfact_mini

The mini benchmark is retained as a fast end-to-end check. It uses the same
three metrics as the public settings but is lower weight.

Every target listed here has a matching metric in `scoring/reference.json` and
must appear in `scoring/scores.json` after evaluation.
