# Paper's Method (reference implementation)

NeuralDB (Fei et al., 2025) views locate-and-edit methods (MEMIT, AlphaEdit) as querying a key-value database:

- A linear update `Δ = R1 K1ᵀ S` returns a weighted sum of the learned residuals `R1`, weighted by the similarity of the current FFN key to the edited keys `K1` (Eq. 6–10).
- NeuralDB replaces this linear update with an **explicit neural KV database plus a non-linear gated retrieval** at one FFN layer `l*`.

## Steps (`method/neuraldb.py`)

1. **Keys (Eq. 20).** `k_i` is the mean FFN key `act(W_in · LN(h))` at the last subject token over context templates: the bare subject plus 5 LM-sampled 10-token prefixes.
2. **Residuals (Eq. 21).** `r_i` is a 768-d vector added to the output of layer `l*` at the last subject token. It is optimised to decode the new object over the same contexts, with a KL term on "{subject} is a". This is the MEMIT/AlphaEdit `compute_z` that the paper follows: Adam at lr 0.5, at most 20 steps with early stop at loss < 0.05, weight decay 0.5, `‖r‖ ≤ 0.75‖h‖`, KL factor 0.0625.
3. **Database.** `(K1, R1)`: one entry per edited fact.
4. **Gated retrieval (Eq. 11–12).** At every token position of layer `l*`, find `j = argmax_i cos(k, k_i)`. Add `r_j` to the FFN output if `cos(k, k_j) > γ`, else add 0.

## Reference configuration

- **Model and layer:** distilgpt2, layer `l* = 2`.
- **Gate:** γ = 0.85.

Layer and γ were selected on the train slice from layers {1, 2, 3} × γ {0.5…0.95}, following the paper's App. H.1, which says these must be searched. The paper's γ = 0.65 fires on most tokens of distilgpt2's GELU keys and fails the general-ability floor at 10k edits.

The database is exported as one `kv_memory` module (cosine, top-1, threshold γ). Run it with:

```
bash scripts/method.sh      # outputs/neuraldb/{counterfact_2k,counterfact_10k}
```

The 2k requests are a subset of the 10k ones, so keys and residuals are computed once and cached in `checkpoints/`. A full run takes about 2 minutes for 10,000 facts on one GPU.

## Baselines (`baseline/`)

- **`pre_edit`:** the unedited model.
- **`memit` / `alphaedit`:** the paper's closed forms (Eq. 8 and Eq. 10) for one FFN output matrix, on the same `K1`, `R1` and layer, with `C0 = E[kkᵀ]` from WikiText-2.
  - Regularisers were tuned on the train slice: MEMIT λ = 5000; AlphaEdit τ = 2e-5, L2 = 1.
  - On distilgpt2 these closed forms either fail to apply the edits or destroy LAMBADA, so all three baselines fail the gym's constraints. Their measured values are in `_raw_metrics`.
