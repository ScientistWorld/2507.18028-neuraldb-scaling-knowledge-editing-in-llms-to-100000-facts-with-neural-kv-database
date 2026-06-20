# Problem Definition

The task is large-scale factual knowledge editing for autoregressive language
models. Given a base model and a set of requested fact replacements
`(subject, relation, old_object -> new_object)`, the system should make the
model prefer the new object for prompts about the edited fact.

Success is not just memorizing the edited prompts. The edited model should also
generalize to paraphrases of the edited prompts and preserve behavior on nearby
or unrelated facts. In this workspace the main benchmark is a small public
CounterFact subset, with original prompts, paraphrases, and same-relation
neighborhood prompts; a hand-authored mini set is retained as a smoke test.
