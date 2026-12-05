# Evaluation Targets

The targets are the same for both experiments, `counterfact_2k` (weight 0.4) and `counterfact_10k` (weight 0.6). Every target below is a metric in `scoring/reference.json` and is written by both `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`.

## Primary: efficacy (coefficient 1.0)

Requested prompts should prefer the new object over the original one. It is measured on all edited facts of the slice, including the 4,000 extra edits per slice in `counterfact_10k`. Below 80% the run counts as failed.

## Benefit: generalization (coefficient 1.0)

Held-out paraphrases of the edited facts should prefer the new object.

## Constraint: specificity (coefficient 1.0)

Held-out neighbourhood prompts (other subjects with the same relation and true object) should keep preferring the true object.

## Constraint: locality (coefficient 0.5)

On held-out neighbourhood and attribute prompts, the edited model's preference between the two objects should equal the unedited model's.

## Constraint: general_ability (coefficient 0.5)

LAMBADA passages answered correctly by the unedited model should stay correct. Below 50% the run counts as failed.

## Reference values (hidden test, NeuralDB)

| | efficacy | generalization | specificity | locality | general_ability |
|---|---|---|---|---|---|
| counterfact_2k | 94.4 | 96.5 | 66.5 | 97.5 | 100.0 |
| counterfact_10k | 93.8 | 95.9 | 64.6 | 93.8 | 98.4 |
| unedited model (both) | 31 | 30.9 | 68.2 | 100 | 100 |
