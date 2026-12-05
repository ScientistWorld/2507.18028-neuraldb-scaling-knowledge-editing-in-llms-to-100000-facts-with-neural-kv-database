# Experiment Overview

Both experiments ask one question: can a single edited model take on thousands of requested factual changes at once, generalize them to new phrasings, and leave everything else as it was?

Every number is computed by the evaluator from the submitted edit artifact applied to the fixed base model (distilgpt2), on prompts the method never sees.

## counterfact_2k (weight 0.4)

**Edits:** 2,000 CounterFact counterfactuals, applied simultaneously. 1,000 belong to the visible train slice and 1,000 to the hidden test slice.

**Benefit metrics:**
- `efficacy`: are the requested facts changed?
- `generalization`: do the changes carry over to paraphrases?

**Constraint metrics:**
- `specificity`: do near-neighbour facts keep their correct answer?
- `locality`: is the unedited model's preference on neighbour and attribute prompts unchanged?
- `general_ability`: are the LAMBADA passages the unedited model solved still solved?

**Failure:** a run that applies fewer than 80% of the requested edits, or loses more than half of the LAMBADA passages, is failed.

## counterfact_10k (weight 0.6)

**Edits:** the same 2,000 facts plus 8,000 more, applied simultaneously.

**What it shows:** the probe facts are identical to `counterfact_2k`, so comparing the two isolates the effect of a five-times larger batch. Avoiding that degradation is the paper's main claim; on this base model it is also where the reference has the most room left.

**Efficacy coverage:** efficacy also covers 4,000 of the additional edits on each slice, so every requested edit has to be made.

## Why both benefit and constraint metrics

An edit can always be made "stronger" at the cost of collateral damage, or "safer" by editing less.

- **Constraint metrics.** Specificity, locality and general ability catch damage to unrelated knowledge and text.
- **Efficacy floor.** It catches a method that simply stops editing.
