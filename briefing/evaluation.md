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
