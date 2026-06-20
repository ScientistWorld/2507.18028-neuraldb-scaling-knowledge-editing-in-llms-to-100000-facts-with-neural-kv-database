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

This is a faster public-data setting for checking the reproduction beyond the
hand-authored smoke test.

## counterfact_public_32

This experiment uses a larger prefix of the same public CounterFact conversion.
It checks whether the edit/generalization/locality trade-off remains visible
when the edit set is doubled from 16 to 32 facts.

This is the main scored public-data setting for future comparisons.
