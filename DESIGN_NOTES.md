# Train/Test Evaluation Design Notes

## What I checked

- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train script invokes `eval/train/evaluate.py` and writes `scoring/scores_train.json`; the test script invokes `eval/test/evaluate.py` and writes `scoring/scores_test.json`.
- Read both slice evaluators. They score method-produced `predictions.json` artifacts and do not import from `method/`, `eval/train/`, or `eval/test/` across the split.
- Checked for hardcoded method defaults in the train/test shell scripts. The evaluators enumerate method result arrays from each artifact instead.
- Checked `scoring/reference.json` for paper-agreement metric names. The active metric names measure edit success, generalization, specificity, and log-probability margins rather than agreement with published numbers.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` are absent.
- Ran `bash -n` on both train/test shell scripts and grep checks for cross-slice imports and forbidden metric names.

## What I changed

- Added three margin metrics to both `eval/train/evaluate.py` and `eval/test/evaluate.py`:
  - `edit_margin`: average `target_new_logprob - target_true_logprob` on edited prompts.
  - `paraphrase_margin`: average new-over-true margin on paraphrased edited prompts.
  - `neighborhood_margin`: average true-over-new margin on neighborhood prompts.
- Added these metrics to every existing experiment in `scoring/reference.json`, with `higher_is_better`, coefficients, and descriptions.
- Added missing descriptions to the existing `efficacy`, `generalization`, and `specificity` metric definitions.
- Changed the held-out test slice salt from the visible train split salt to `neuraldb-counterfact-heldout-v2`. This avoids making the hidden test selection a trivial complement of the visible train selection.

## Problems fixed

- The first-pass design used only binary threshold metrics. A method could game those by barely crossing the log-probability threshold while leaving fragile or overconfident edits. The new margin metrics make the score more sensitive to how strongly edits and locality constraints are satisfied.
- `reference.json` metric entries were missing required `description` fields. They now include the required three fields for all metrics.
- The original train/test split used the same salt with first-half versus second-half selection. The hidden test evaluator now uses a distinct salt, reducing leakage from visible train code.

## Runtime concerns for the next iteration

- The runner should confirm that margin coefficients are on a sensible scale for the current artifacts. The binary metrics are percentages while margins are log-probability differences, so the coefficients intentionally give margins influence without making them dominate, but this should be checked with actual scores.
- The smallest experiment slices are still small, especially `counterfact_mini` and `counterfact_public_16`; train/test gaps there may be noisy. The higher-weight `counterfact_public_32` should carry the main signal.
- The evaluators trust method-produced `predictions.json` artifacts. This follows the existing lightweight artifact-scoring design, but it means the benchmark relies on the method pipeline producing honest log-probability artifacts rather than fabricated numbers.
- Because the test split now uses an independent hidden salt, train and test are not guaranteed to be exact complements. This improves resistance to inferring held-out IDs from visible train code, but the runner should verify the resulting slice sizes and score variance are acceptable.
