> **Iteration 11 (hardening):** the content below describes the earlier scaled-down gym (8/16/32 edits, method-written log-probabilities). It was replaced by the at-scale, model-scoring gym documented in `HARDENING.md`; the milestone is now `secondary_claims`.

# Verification Report

## Initial Assessment

The workspace started at milestone `core_claim_plus`. The claimed milestone is
justified: `scores.json` shows the reproduced method improving edit efficacy
and paraphrase generalization over the pre-edit baseline on the public
CounterFact-16 and CounterFact-32 subsets, while specificity and neighborhood
margins are measured as locality constraints.

The repository already had method outputs, full/train/test score artifacts,
container setup, reusable scripts, and method/problem documentation. I treated
this pass as a quality check rather than a new reproduction run.

## Issues Found

- Minor, fixed: the milestone stop note still described a pending regeneration
  submission, which was stale for final verification.
- Minor, fixed: `scoring/CONSTRAINTS.md` scoped the direct-comparison model
  constraint to `counterfact_mini`; the same fixed model is required for all
  existing scored experiments.
- Residual limitation: the gym is intentionally scaled down to `distilgpt2` and
  8/16/32-record CounterFact-style settings, so it is not a full-scale
  reproduction of the paper's thousands-of-edits LLaMA/GPT-J experiments.

## Fixes Applied

- Updated `MILESTONES.md`, `PROGRESS.md`, and this report to reflect final
  verification rather than another pending job.
- Clarified `scoring/CONSTRAINTS.md` so direct comparisons on the existing
  scored experiments must keep the fixed `distilgpt2` model.
- Verified `scripts/download.sh` is self-contained and `shared/`-free. The
  CounterFact URL and the Hugging Face model artifact both resolve to `200 OK`
  targets.
- Ran `python validate.py --compare`; all checks passed, including import
  separation, method-output evaluation, train/test independence, method-key
  parity, and primary-metric discrimination.

## Final Judgment

The workspace is ready to serve as a research gym in improve mode and
from-scratch mode. The strict problem/evaluation files are method-agnostic, the
scoring captures edit success plus locality and paraphrase constraints, the
evaluator reads candidate artifacts rather than importing the method, and the
download path is portable.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: medium
- Key limitation: scaled-down reproduction with `distilgpt2` and public
  CounterFact subsets rather than the full paper-scale LLaMA3 experiments.
