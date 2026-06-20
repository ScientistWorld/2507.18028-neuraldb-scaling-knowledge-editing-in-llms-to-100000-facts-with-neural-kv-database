# Paper's Method

NeuralDB treats locate-and-edit updates as a key-value retrieval problem inside
a transformer's feed-forward layer. For each edited fact, it records an FFN key
activation for the subject and learns a residual vector that, when added to the
selected FFN layer output, makes the model decode the new object.

At inference, the method compares each current FFN key against the stored keys
with cosine similarity. If the best similarity exceeds a threshold `gamma`, it
adds the matched residual to the FFN output; otherwise it returns zero and the
base model path is unchanged. This gated retrieval is the paper's mechanism for
scaling to many edits while preserving unrelated model behavior.

The paper evaluates on CounterFact and ZsRE with GPT2-XL, GPT-J, and Llama 3,
using a single target FFN layer and `gamma = 0.65` in the main experiments.
This reproduction preserves the computational steps and scales resources down
to `distilgpt2` plus a tracked mini smoke test and a 16-record public
CounterFact subset.
