# Train/Test Evaluation Design Notes (iteration 11)

The earlier notes in this file described the old artifact-of-numbers design, which was replaced in iteration 11. The current design:

- **One interface for both slices.** `scripts/evaluate_train.sh` → `eval/train/evaluate.py` → `scoring/scores_train.json`, and `scripts/evaluate_test.sh` → `eval/test/evaluate.py` → `scoring/scores_test.json`. Both take no arguments, score every `outputs/<method>/` directory through the same `kv-edit-v1` artifact interface, share no code and import nothing from the workspace.
- **Slices.** CounterFact records are split by (relation, true object) group into a public train pool and a hidden test pool (`eval/test/build_split.py`).
  - Each slice has 1,000 probe records with paraphrase, neighbourhood and attribute prompts, plus 4,000 extra edits scored for efficacy in the 10k experiment, plus 2,000 LAMBADA passages.
  - Test prompts exist only in `eval/test/data/`.
- **Self-contained evaluator.** It computes every log-probability itself from the base model plus the artifact, checks the base model's hashes, rewrites the scores file from scratch, and gives failed runs the worst value on every metric.
- **Train and test agree.** The reference scores alike on both slices: 2k train 94.1/96.1/69.3/97.1/99.6 vs test 94.4/96.4/66.2/97.5/100. A lookup tuned on the public dev prompts lifts train specificity 69 → 85 but does nothing on test.

See HARDENING.md for the full report.
