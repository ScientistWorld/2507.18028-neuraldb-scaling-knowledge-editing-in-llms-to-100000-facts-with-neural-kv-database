# Experiment Overview

## counterfact_mini

This experiment checks whether a candidate can update a small batch of factual
associations in a language model while preserving nearby facts. It reports the
benefit metric (`efficacy`) together with two required constraint metrics
(`generalization` and `specificity`).

The experiment is intentionally small so jobs can smoke-test the full
reproduction pipeline. Future agents can add larger CounterFact or ZsRE
experiments as separate scoring entries.

## counterfact_public_16

This experiment uses records converted from the public CounterFact dataset. It
checks the same edit/generalization/locality behavior on real benchmark prompts,
including same-relation neighborhood prompts for each edited fact.

This is the main scored setting for extending the reproduction beyond the
hand-authored smoke test.
