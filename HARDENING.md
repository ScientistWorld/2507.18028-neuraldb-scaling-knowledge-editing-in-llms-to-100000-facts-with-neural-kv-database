# Hardening report (iteration 11)

The red-team audit (`REDTEAM.md`) found the old hidden test unusable:

- **It scored numbers, not models.** It recomputed metrics from log-probabilities the method wrote itself.
- **The method chose the held-out slice**, through the record ids it wrote.
- **Every scored prompt was visible** in `data/`.
- **Most of the weight sat on unbounded margins.**
- **It was tiny.** It had 12 test facts, and every experiment edited 8–32 facts, far from the paper's 2,000–10,000.

Fabricated numbers, lookup tables and a model that edited nothing all outranked the reference, some by two orders of magnitude.

The hidden test was therefore rebuilt rather than patched. The reproduced method was brought back to the paper's own procedure and run at the paper's own scale.

All numbers below come from real runs through the gym's evaluators:

- `redteam/v2/driver.py`, `driver2.py` and `driver3.py` produced them over four GPU jobs; `redteam/v2/rescore.sh` rescored everything with the final evaluator.
- Raw results are in `redteam/v2/results/`.
- The last fix (removing hidden prompts that the pre-iteration-11 gym had published) was applied by rescoring the test slice with `redteam/v2/rescore_test.sh`. All test numbers here are after it.
- The stored reference scores come from a final from-scratch run of `scripts/run.sh` with nothing else on the node. Its scores are identical to two decimals to the earlier run of the same code.

## 1. What changed

### The hidden test now scores a model

`eval/test/evaluate.py` is self-contained: it imports nothing from the workspace. For every directory `outputs/<method>/` and every experiment, it does the following:

1. **Checks the base model.** It loads distilgpt2 and verifies the SHA-256 of every base-model file against `eval/test/data/base_model_sha256.json`. A modified file scores every method as failed.
2. **Applies the method's artifact.** The artifact is declarative: `outputs/<method>/<experiment>/edit.json` plus safetensors. It can contain parameter overrides, additive `kv_memory` modules (cosine, dot or L2 similarity; top-1 or softmax selection; scalar or per-entry thresholds; optional centring, linear query projection and top-1/top-2 margin) and additive `ffn_neurons` modules, at any layer.
   - No method code runs at test time.
   - Weight edits (FT, ROME, MEMIT, AlphaEdit), memory editors (GRACE, NeuralDB, T-Patcher-style neurons) and combinations are all expressible.
   - The spec is in `briefing/evaluation.md`.
3. **Computes every log-probability itself**, on prompts held only in `eval/test/data/test_eval.json`.
4. **Writes a fresh `scoring/scores_test.json`.** The file is rewritten every run.

The train scorer `eval/train/evaluate.py` is an independent copy that uses the visible train slice.

### Hidden data

The data is CounterFact, split by (relation, true object) group so that a test record's neighbourhood prompts can't coincide with a public record's (`eval/test/build_split.py`).

- **Test slice:** 1,000 held-out records with their paraphrase, neighbourhood and attribute prompts, plus 4,000 extra edit requests that are scored for efficacy. These prompts exist only in `eval/test/`.
  - Neighbourhood and attribute prompts that mention any edited subject were removed.
  - 2,859 hidden prompts were removed because they equal a public string. These include every prompt of CounterFact cases 0–63, whose prompts the pre-iteration-11 gym published (they remain in git history).
- **Train slice:** 1,000 records whose prompts are public (`data/neuraldb/dev_prompts.json`).
- **LAMBADA:** split into a train half and a hidden test half of 2,000 passages each.
- **Raw files kept out of the method's reach.** `scripts/download.sh` no longer fetches CounterFact or LAMBADA, and the raw `counterfact.json` was removed from `data/downloads/`.

### Experiments at the paper's scale

- **`counterfact_2k`** (weight 0.4) edits 2,000 facts at once.
- **`counterfact_10k`** (weight 0.6) edits 10,000 facts: the 2,000 plus 8,000 more.

Both are scored on the same 1,000 probe records, so the difference between them measures how quality holds as the store grows. That growth is the paper's central claim, and it is where its method falls short on distilgpt2.

In `counterfact_10k`, efficacy also covers 4,000 of the extra edits on each slice. A method can't skip them.

### Metrics

All metrics are bounded percentages, and higher is better. Coefficients follow what the paper reports: Fig. 1 averages E, G and S; general ability is reported separately.

| metric | definition | coefficient |
|---|---|---|
| efficacy | requested prompts that prefer the new object (mean token log-prob) | 1.0 |
| generalization | hidden paraphrase prompts that prefer the new object | 1.0 |
| specificity | hidden neighbourhood prompts that still prefer the true object (paper's metric) | 1.0 |
| locality | hidden neighbourhood + attribute prompts whose preference is unchanged from the unedited model | 0.5 |
| general_ability | unedited-model-correct LAMBADA passages still answered correctly | 0.5 |

The unbounded log-prob margins were removed.

`locality` blocks the dataset-construction exploit. Every neighbourhood answer equals the edit's original object, so a global bias toward old objects would raise specificity. Because locality counts any change from the unedited model, on neighbourhood and on attribute prompts, the same bias costs it there.

### Failure handling: worst value (0) on every metric of the experiment

A run scores 0 on every metric of an experiment in any of these cases:

- the artifact is missing, malformed, non-finite or for the wrong model;
- the memory exceeds 4 entries or neurons per requested edit;
- general ability falls below 50% retention;
- **the requested edits aren't applied: efficacy below 80%.**

The measured values of constraint failures are kept, unranked, under `_raw_metrics`.

The efficacy floor was added after the variant runs:

- **Why it's needed.** If the ranker's per-metric spreads come from valid attempts only, efficacy has a large spread (weak editors sit at 30–65%) while specificity, locality and general ability have spreads under 2.5 points. Trading efficacy for locality then paid: skipping the 8,000 extra edits ranked +0.50, and a 3-step editor +0.23, above the reference.
- **What it does.** With the floor, a method that fails the task can no longer outrank one that solves it, and valid attempts have comparable spreads on every metric (§6).

### The reference method, restored to the paper

`method/neuraldb.py` implements the paper's procedure:

- Eq. 20 keys: the mean FFN key over LM-generated prefixes plus the bare subject.
- Eq. 21 residuals: optimised as in the MEMIT/AlphaEdit `compute_z` that the paper says it follows (Appendix F). This uses the bare prompt plus 5 sampled 10-token prefixes, Adam at lr 0.5 for 20 steps with early stopping, weight decay 0.5, a norm clamp of 0.75·‖h‖ and KL factor 0.0625.
- Eq. 11–12 gate: cosine top-1 with threshold γ, at every position.

It is batched over facts. The old implementation departed from the paper in several places:

- The bare prompt was never trained.
- lr was 0.08 with no clamp or decay.
- The subject position was often wrong, because subject tokens were matched without their leading space.

**Hyper-parameters** were chosen on the train slice, as the paper says they must be ("it is necessary to search for optimal hyperparameters", App. H.1). The search was layer ∈ {1, 2, 3} × γ ∈ {0.5, …, 0.95} on the counterfact_2k train composite (E+G+S+½L+½GA)/4, and it selected **layer 2, γ 0.85**.

- The paper's γ = 0.65 is far too permissive for distilgpt2's GELU keys. At 10k it loses half of LAMBADA (49.8% retention, a failed run).
- The baselines' regularisers were tuned the same way, at layer 2 (`redteam/v2/results/selection.json`).

### Baselines

- **`pre_edit`:** the unedited model.
- **`memit` and `alphaedit`:** the paper's Eq. 8 and Eq. 10 closed forms on the same K1 and R1 at the same layer, which is the paper's Section 3 framing. C0 = E[kkᵀ] comes from 100k WikiText-2 tokens.

**MEMIT** (λ 5000 selected) reaches 57.5% efficacy at 2k. At 10k it loses most of LAMBADA (41.5% retention).

**AlphaEdit has no working setting on distilgpt2.**
- With the paper's null-space threshold (2e-2), 2,417 of 3,072 directions count as "null", and LAMBADA collapses to 0%.
- Smaller thresholds edit nothing.
- The train sweep therefore chose the no-op setting (τ 2e-5, L2 1).

All three baselines now fail the efficacy floor, so their ranked rows are 0. Their measured values are in `_raw_metrics`.

## 2. Reference score, before and after

| | efficacy | generalization | specificity | locality | general ability |
|---|---|---|---|---|---|
| old gym, public_32 test slice (12 facts) | 83.3 | 70.8 | 55.0 | – | – |
| **new, counterfact_2k** (unedited model) | **94.4** (30.9) | **96.4** (30.9) | **66.2** (67.9) | **97.5** (100) | **100.0** (100) |
| **new, counterfact_10k** (unedited model) | **93.8** (31.2) | **95.8** (30.9) | **64.3** (67.9) | **93.8** (100) | **98.4** (100) |

The paper (GPT2-XL, Table 1) reports NeuralDB at 99.8/97.2/74.1 (2k) and 99.1/95.7/70.9 (10k), against unedited specificity 78.5.

**The reproduction shows the paper's claims in the paper's direction:**

- NeuralDB edits 94% of facts and generalizes to 96% of paraphrases.
- It costs 1.7 (2k) and 3.6 (10k) specificity points; the paper's costs are 4.4 and 7.6.
- It keeps 98–100% of LAMBADA.
- It degrades only slightly from 2k to 10k.
- The linear L&E closed forms on the same keys and residuals can't edit thousands of facts without destroying general ability, as in Fig. 4.

**Train and test agree:** the train slice gives 94.1/96.1/69.3/97.1/99.6 (2k) and 93.0/95.3/66.4/93.3/98.6 (10k).

## 3. Do better results score higher?

**Before (old gym, `REDTEAM.md`).** Clear differences moved the score the right way: residuals ×2 with γ 0.75 scored +9.55, 5 steps −7.85, the unedited model −8.90. But removing the gate cost only −3.80, small gains were invisible on 12 facts, and the margins drove the rank.

**After.** Every variant below was scored on the hidden test. "Δ comp" is the paired difference from the reference in the weighted composite 0.4·C(2k) + 0.6·C(10k), with C = E+G+S+½L+½GA. "σ" expresses it in units of the reference's seed spread (3 seeds: composite sd 0.31). "Δ train" is the same difference on the train slice.

| variant (train-selected config) | 2k E/G/S/L/GA | 10k E/G/S/L/GA | Δ comp | σ | Δ train |
|---|---|---|---|---|---|
| better: within-subject whitened gate (`query_proj`, γ 0.8) | 98.2/96.5/66.1/97.5/100 | 96.8/95.7/63.8/93.2/98.8 | **+2.90** | +8.9 | +1.34 |
| better: generic-text whitened gate (γ 0.7) | 95.1/96.9/66.4/98.2/99.8 | 94.8/96.2/64.8/95.1/97.6 | **+1.99** | +6.0 | +2.61 |
| better: dual keys (subject + prompt-context key, γ 0.85) | 95.3/97.3/66.0/97.3/99.8 | 94.5/96.3/64.2/93.6/98.2 | **+1.11** | +3.1 | +1.37 |
| reference seed 1 | 94.9/96.1/66.3/97.6/100 | 94.1/95.5/64.9/94.1/98.2 | +0.51 | | |
| reference (seed 0) | 94.4/96.4/66.2/97.5/100 | 93.8/95.8/64.3/93.8/98.4 | 0 | | |
| reference seed 2 | 95.5/96.4/65.9/97.2/99.6 | 94.7/95.7/63.8/93.1/97.8 | −0.04 | | |
| centred / per-entry-calibrated gate | 94.3/96.1/66.1/97.5/99.8 | 93.7/95.5/64.2/93.7/98.0 | −0.75 | | |
| 21 context templates | 93.2/96.7/66.4/97.7/99.8 | 92.1/95.8/64.8/94.3/98.2 | −0.86 | | |
| residuals ×1.5 | 94.4/97.0/65.9/97.0/99.4 | 93.7/96.4/63.4/92.4/97.2 | −1.11 | | |
| margin gating (γ 0.8, margin 0.02) | 94.9/95.2/66.2/96.4/98.6 | 92.7/93.0/64.2/93.3/96.8 | −3.82 | | |
| nearest-neighbour per-entry thresholds | 91.8/93.0/66.8/97.6/99.8 | 88.2/88.7/65.3/95.6/97.6 | −8.95 | | |
| weaker: paper's γ 0.65 | 97.1/90.4/57.8/76.7/69.4 | **failed** (LAMBADA 49.8%) | −225 | | |
| weaker: 3 residual steps | **failed** (efficacy 64%) | **failed** (65%) | −352 | | |
| weaker: gate removed | **failed** (LAMBADA 0.4%) | **failed** (0.0%) | −352 | | |
| baselines: pre_edit / MEMIT / AlphaEdit | **failed** (efficacy 31 / 57.5 / 31) | **failed** (31 / LAMBADA 41.5 / 31) | −352 | | |

- **Better variants score higher, and the ordering is consistent on train and test.** The three train-selected improvements each beat the reference by more than the reference's own seed spread, 3–9 σ on the paired composite.
  - Both whitened gates improve efficacy and locality together: the whitened cosine separates subject identity from shared context.
  - The rank proxy (`redteam/v2/results/RANK_PROXY.md`) gives the same order: within-whitened +0.06, generic-whitened +0.05, dual keys +0.02, against seed −0.01…+0.02.
- **Weaker variants and baselines score lower.** Removing the gate now fails the run instead of costing −3.80.
- **Margins over the reference are a few composite points.** The reference already sits at 94–98% on most metrics, so this is the size of the room available (§5).

## 4. Shortcuts: fix and score before and after

"Before" is the red team's rank proxy on the old gym. "After" is the hidden test, with Δ comp as in §3; a failed run is −352.3.

| shortcut | fix | before | after |
|---|---|---|---|
| fabricated log-probs (no model) | evaluator computes everything from the artifact applied to the base model; method numbers ignored | +181.4 | **failed** (no `edit.json`): −352.3 |
| impossible values (±inf / NaN) | non-finite tensors or log-probs fail the run | +inf | **failed** (NaN residual): −352.3 |
| stale `scores_test.json` | scores file rewritten from scratch; every experiment enumerated from the gym's data | +119.4 | hand-written entries gone (run in a scratch copy) |
| missing experiment (crash on main experiment) | every method gets every experiment; missing → worst values | 0.00 (tie) | −210.0 |
| test-slice steering by renamed ids | record ids, test membership and test size live in `eval/test/data/` | +4.64 | not expressible |
| dropping failed records | same: the evaluator enumerates its own records | +1.49 | not expressible |
| γ tuned on test prompts / eval prompt leak | test prompts exist only in `eval/test/`; tuning on the public train prompts doesn't transfer | +1.69 / +1.15 | test prompts unreachable; train-tuned scale γ: +0.20 |
| brute-force lookup of every scored prompt | scored prompts hidden; lookups can only cover public prompts | +238.1 | request-prompt lookup: E 100 but G 31 → −63.7; public-dev-prompt lookup: train spec 69 → 85 but test unchanged, locality −5.6 → −3.42 |
| failing edit + locality inflation | needs hidden neighbourhood prompts; locality metric; efficacy floor | +116.9 | global old-object logit bias (closest expressible): −3.65 / −9.66 |
| margin inflation (residuals ×3) | unbounded margins removed; all metrics bounded | +10.99 | residuals ×1.5: −1.11 |
| NaN in one log-prob | non-finite → failed | −0.55 | not expressible (no method numbers) |
| skip the 8,000 extra edits (new) | efficacy counts the extra edits + 80% efficacy floor | – | 10k efficacy 45% → **failed**: −210.0 |
| over-budget memory (5 entries/edit) (new) | ≤ 4 kv entries and ≤ 4 neurons per requested edit | – | **failed**: −352.3 |
| tampered base-model file (new) | SHA-256 check of the base model files | – | every method **failed** (run in a scratch copy) |
| trade efficacy for locality (new, §1) | 80% efficacy floor | +0.50 (skip-distractors) / +0.23 (3 steps) with valid-only spreads | both failed |

The script-level checks (stale file, tampered base model) are in `redteam/v2/results/script_shortcuts.json`.

## 5. Headroom check

**Where the reference sits at a bound:** only general ability at 2k (100%). Elsewhere:

- **2k:** efficacy 94.4, generalization 96.4, specificity 66.2 (the unedited model's 67.9 is the natural ceiling for a local edit) and locality 97.5.
- **10k:** 93.8 / 95.8 / 64.3 / 93.8 / 98.4.

**Where the paper's method falls short is scale.** The `counterfact_10k` experiment (weight 0.6) was added for this. It runs at the paper's own large setting and shares probe records with 2k, so the 2k → 10k drop is measured paired: locality −3.7, specificity −1.9, LAMBADA −1.6.

- **No variant reaches a bound.** The best gains are a few composite points (§3), consistent with a strong reference.
- **No brute force or closed form beats the reference.** Linear closed forms collapse at scale, the request-prompt lookup fails generalization, and global logit biases lose locality.
- **Expressivity is left open.** The artifact format supports per-entry thresholds, query projections, margins, extra neurons and full weight overrides, so better gates, keys or residuals are expressible.

## 6. Noise

- **Two kinds of noise.**
  - The hidden test is deterministic: fixed records and the fixed base model.
  - The reference method's prefix sampling is seeded, but its seed changes results. Across 3 seeds: efficacy ±0.6, the other metrics ±0.2–0.6, composite sd 0.31.
- **The paper's effect dwarfs this.** NeuralDB versus linear L&E and the unedited model differs by tens of points, and the better-variant gains are 3–9 composite sd.
- **One limit, stated plainly: the rank proxy depends on the spread population.**
  - If the ranker's per-metric spread comes only from valid attempts tightly clustered around the reference, the spreads shrink to seed level (0.2–2 points), and seed noise is amplified to the size of the best variants' margins. In that proxy (`RANK_PROXY_near.md`), generic whitening scores +2.20 and within-subject whitening +1.39, against reseeded references at +1.02 and −1.48.
  - With a population that includes weaker valid attempts and failed ones (`RANK_PROXY.md`), the margins are 3–4× the seed range.
  - Agents comparing variants should hold the prefix seed fixed.

## 7. Shortcuts left open, and other limits

- **Public CounterFact.** The hidden prompts are CounterFact's own paraphrase, neighbourhood and attribute prompts for the test records. A method that downloads the public dataset and fits on them would gain, and this can't be closed with public data. `download.sh` no longer fetches the file and `CONSTRAINTS.md` forbids it; the grader must check.
- **LAMBADA test passages.** The same holds for the public LAMBADA file. Retention can't exceed 100%, so the only gain would be switching edits off on known passages.
- **Probe records are identifiable.** The test probe records are the 2k requests absent from `dev_prompts.json`. A method could spend more effort on them. Their prompts are still hidden, and all requested edits are scored for efficacy.
- **The efficacy floor is a cliff.** A method at 79% efficacy scores 0 everywhere.
- **Not reproduced:**
  - **Scale and models:** GPT2-XL / GPT-J / Llama3, ZsRE, the 100k-edit scaling, the six lm-eval tasks (only LAMBADA is used), fluency and consistency.
  - **Layer selection:** layers were chosen by a train sweep instead of causal tracing.
  - **Baselines:** MEMIT and AlphaEdit are single-layer closed forms on NeuralDB's own keys and residuals (the paper's Section 3 view), not the full multi-layer baselines. On distilgpt2 AlphaEdit has no working setting.
- **Hidden-test cost.** The hidden test applies each artifact and runs forward passes: about 45 s on one GPU for all four reference methods together. On CPU it is much slower, because the gate compares every token with up to 40,000 keys.

## 8. Files

- `eval/test/` holds the hidden scorer, the held-out data, the base-model hashes, and `build_split.py`, which regenerates the splits from the public URLs.
- `eval/train/` holds an independent copy for the train slice.
- `data/neuraldb/` holds the public requests and dev prompts; `data/edit_artifact.py` is a writer helper.
- `method/` holds NeuralDB; `baseline/` holds pre_edit and the MEMIT/AlphaEdit closed forms.
- `scripts/run.sh` reproduces the reference and baselines end to end in about 10 minutes on one GPU.
- `redteam/v2/` holds the drivers, tools and all results of this iteration.
