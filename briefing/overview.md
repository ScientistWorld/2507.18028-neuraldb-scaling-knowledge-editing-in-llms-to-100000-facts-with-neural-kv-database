# Overview

- **Paper ID:** 2507.18028
- **Title:** NeuralDB: Scaling Knowledge Editing in LLMs to 100,000 Facts with Neural KV Database
- **Domain:** Knowledge editing for language models
- **TL;DR:** NeuralDB stores edited facts as FFN-layer neural key-value entries and retrieves learned residuals only for matching edited facts.

NeuralDB is a scalable knowledge-editing method for language models. Instead of
solving one large linear weight update, it stores edited facts as neural
key-value entries in an FFN layer and retrieves a learned residual only when the
current activation matches an edited fact.

This workspace implements the NeuralDB computation directly, evaluates the
edited model on efficacy, paraphrase generalization, and neighborhood
specificity, and packages a small public CounterFact benchmark plus a smoke
test for future agents.
