# Verification Report

## Initial Assessment

The workspace started at milestone `core_claim_plus`. The claim was justified:
existing outputs show the method improving edit efficacy and paraphrase
generalization over the pre-edit baseline on `counterfact_public_16` and
`counterfact_public_32`, with specificity tracked as the locality constraint.
The repository already had split train/test scoring artifacts and passed the
main validator before final cleanup.

## Issues Found

- Critical, fixed: the standalone evaluator only recognized hardcoded method
  keys, so a future candidate method using the same output schema would not be
  scored automatically.
- Minor, fixed: `briefing/evaluation.md` referenced a method implementation path
  in a method-agnostic file.
- Minor, fixed: `scoring/DIRECTION.md` used low-level method language that was
  too specific for the from-scratch problem view.

## Fixes Applied

- Updated `eval/evaluate_neuraldb_outputs.py` and `scripts/evaluate.sh` so the
  reusable evaluator discovers prediction artifacts under `outputs/` and scores
  any top-level method array in the artifact schema.
- Clarified `briefing/evaluation.md` with the generic prediction artifact
  contract and all scored metrics.
- Removed implementation-specific phrasing from `scoring/DIRECTION.md` and
  pointed `scoring/CONSTRAINTS.md` at the public evaluation interface.
- Rebuilt `scoring/scores.json` from the existing prediction artifacts and ran
  `python validate.py --compare`; all checks passed.

## Final Judgment

The workspace is ready to serve as a research gym in improve mode and
from-scratch mode. Problem/evaluation files are method-agnostic, the scoring
captures both edit success and locality/generalization constraints, and the
standalone evaluator now accepts future method outputs through the same artifact
schema.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled-down reproduction with `distilgpt2` and public
  CounterFact subsets rather than the full paper-scale LLaMA3 experiments.
