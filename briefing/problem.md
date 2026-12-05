# Problem Definition

The task is **mass factual knowledge editing** of an autoregressive language model.

You get a fixed base model (distilgpt2) and a batch of requested fact replacements `(subject, relation, old_object → new_object)`. CounterFact counterfactuals look like "The mother tongue of Danielle Darrieux is French → English". You produce **one edited model** that applies the whole batch at once.

## What a good edit does

- **Efficacy.** On the requested prompt, the model prefers the new object over the old one.
- **Generalization.** It does the same on paraphrases of the request it has never seen.
- **Specificity / locality.** Facts about other subjects stay as they were, including near neighbours: other subjects that share the relation and the true object.
- **General ability.** Unrelated text behaves as before. This is measured on LAMBADA.

## Scale

Editing must work for **thousands of facts at once**. There are two settings:

- **`counterfact_2k`:** 2,000 simultaneous edits.
- **`counterfact_10k`:** 10,000 simultaneous edits. These are the same 2,000 plus 8,000 more.

Both are scored on the same probe facts, so the second setting measures whether editing quality survives a ten-times larger batch.

## What you get

- **The edit requests** for both settings (`data/neuraldb/requests_counterfact_{2k,10k}.json`): subject, prompt, relation, and old and new object.
- **A development slice of 1,000 of the requested facts** with their paraphrase, neighbourhood and attribute prompts (`data/neuraldb/dev_prompts.json`). Use it for tuning.
- **The base model** and generic text (WikiText-2) in `data/downloads/`.

The prompts used for the hidden test (paraphrases, neighbourhoods, attribute prompts and LAMBADA passages) are not available.

## What you submit

For each setting, an edit artifact: weight overrides and/or additive modules in a declarative format that the evaluator applies to the base model itself. The format is in `briefing/evaluation.md`.
