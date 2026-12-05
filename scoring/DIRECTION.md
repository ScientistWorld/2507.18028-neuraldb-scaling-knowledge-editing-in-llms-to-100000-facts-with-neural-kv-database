# Research Direction

Work within **mass factual knowledge editing** of an autoregressive language model. Apply thousands of requested fact changes to one model at once so that they generalize to paraphrases, while knowledge about other subjects and general text ability are preserved.

## Directions that fit

- **Representation and storage.** Better ways to represent and store requested changes inside the model: weight edits, memories, adapters or combinations.
- **Deciding when an edit applies.** Better ways to tell whether an input involves an edited fact. This matters most as the number of edits grows.
- **Edit strength and robustness.** Better optimisation of edit strength and robustness to rephrasing.
- **Scale.** Methods that degrade less from 2,000 to 10,000 edits.

## Directions that don't

These are not improvements on this benchmark:

- switching to a retrieval-augmented prompt system or a separate QA model;
- using the evaluation prompts;
- trading edits away for locality, which the efficacy floor catches.
