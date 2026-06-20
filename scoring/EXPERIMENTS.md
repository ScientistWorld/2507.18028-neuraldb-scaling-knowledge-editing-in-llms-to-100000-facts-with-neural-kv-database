# Experiment Overview

## counterfact_mini

This experiment checks whether a candidate can update a small batch of factual
associations in a language model while preserving nearby facts. It reports the
benefit metric (`efficacy`) together with two required constraint metrics
(`generalization` and `specificity`).

The experiment is intentionally small so jobs can smoke-test the full
reproduction pipeline. Future agents can add larger CounterFact or ZsRE
experiments as separate scoring entries.
