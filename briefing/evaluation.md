# Evaluation

The reusable evaluator reads a JSON artifact produced by a candidate method and
writes `scoring/scores.json`.

For the CounterFact-style task it reports:

- `efficacy`: percent of edited prompts where the new target has higher
  conditional log-likelihood than the old target.
- `generalization`: percent of examples where a majority of paraphrase prompts
  prefer the new target over the old target.
- `specificity`: percent of neighborhood prompts where the correct neighborhood
  target remains more likely than the edited target.

The evaluator is method-agnostic and does not import `method/`. Candidate
methods should emit the same `predictions.json` structure as
`method/run_neuraldb.py`.
