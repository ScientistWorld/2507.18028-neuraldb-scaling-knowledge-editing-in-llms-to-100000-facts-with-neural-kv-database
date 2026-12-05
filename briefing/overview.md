# Overview

- **Paper ID:** 2507.18028
- **Title:** NeuralDB: Scaling Knowledge Editing in LLMs to 100,000 Facts with Neural KV Database
- **Domain:** Knowledge editing for language models
- **TL;DR:** Edited facts are stored as an FFN-layer key-value database. A gated retrieval adds a learned residual only when the current activation matches an edited fact, which preserves general ability when thousands of facts are edited.

This gym reproduces the paper's mass-editing setting on distilgpt2: 2,000 and 10,000 simultaneous CounterFact edits.

- **What is scored.** Efficacy, paraphrase generalization, neighbourhood specificity, locality relative to the unedited model, and LAMBADA retention.
- **How it is scored.** Every number is computed by the evaluator on held-out prompts, from a declarative edit artifact that it applies to the base model itself.
- **Reference and baselines.** The reference is NeuralDB. The baselines are the unedited model and the MEMIT/AlphaEdit closed forms on the same keys and residuals.

See `briefing/problem.md`, `briefing/evaluation.md` and `HARDENING.md`.
