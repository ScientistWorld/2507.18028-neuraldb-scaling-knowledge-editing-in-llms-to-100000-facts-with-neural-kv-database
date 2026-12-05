"""NeuralDB (Fei et al., 2025) on GPT-2-family models, batched over facts.

Paper mapping
  * Eq. (2):  FFN key  k = act(W_in LN(h + a))  -> ``mlp_key`` at layer l*.
  * Eq. (20): k_i = mean_j k(x_j + s_i) over random LM-generated prefixes x_j
              (plus the bare subject, as in the MEMIT/AlphaEdit code the paper
              says it follows).
  * Eq. (21): r_i = argmin_r  NLL(o* | x_j + p; h^{l*} += r) + KL term on
              "{subject} is a", optimised exactly as MEMIT/AlphaEdit's
              ``compute_z`` (Adam, weight decay, norm clamp, early stop).
  * Eq. (11)/(12): gated retrieval  v = W k + r_j * 1[cos(k, k_j) > gamma],
              j = argmax_i cos(k, k_i), at every position of layer l*.
The database is exported as a ``kv_memory`` module of the gym's declarative
edit format (see data/edit_artifact.py); the evaluator executes the gate.
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

CONTEXT_SEEDS = ("The", "Therefore", "Because", "I", "You")


@dataclass
class ResidualConfig:
    steps: int = 20               # MEMIT/AlphaEdit GPT-2 XL: v_num_grad_steps
    lr: float = 0.5               # v_lr
    weight_decay: float = 0.5     # v_weight_decay
    clamp_norm_factor: float = 0.75
    kl_factor: float = 0.0625
    early_stop_loss: float = 5e-2
    batch_facts: int = 64


def load_model(path: str | Path, device: torch.device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(path), local_files_only=True)
    model.float().to(device).eval()
    model.requires_grad_(False)
    return model, tok


def ids(tok, text: str) -> list[int]:
    return tok(text, add_special_tokens=False)["input_ids"]


def pad_batch(seqs: list[list[int]], pad: int) -> torch.Tensor:
    width = max(len(s) for s in seqs)
    out = torch.full((len(seqs), width), pad, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


@torch.no_grad()
def generate_context_templates(model, tok, device: torch.device, seed: int = 0,
                               spec: tuple[tuple[int, int], ...] = ((10, 5),), top_k: int = 5) -> list[str]:
    """['{}'] + LM-sampled prefixes (MEMIT ``get_context_templates``; spec = ((length, count), ...))."""
    gen = torch.Generator().manual_seed(seed)
    templates = ["{}"]
    words = [(length, CONTEXT_SEEDS[i % len(CONTEXT_SEEDS)]) for length, count in spec for i in range(count)]
    for length, word in words:
        seq = ids(tok, word)
        while len(seq) < length:
            logits = model(torch.tensor([seq], device=device), use_cache=False).logits[0, -1].float().cpu()
            top = torch.topk(logits, top_k)
            pick = top.indices[torch.multinomial(torch.softmax(top.values, -1), 1, generator=gen)].item()
            seq.append(int(pick))
        text = tok.decode(seq)
        templates.append(text.replace("{", " ").replace("}", " ") + ". {}")
    return templates


class _MLPKeyCapture:
    def __init__(self, model, layer: int):
        self.mlp = model.transformer.h[layer].mlp
        self.value = None
        self.handle = self.mlp.register_forward_hook(self._hook, with_kwargs=True)

    def _hook(self, module, args, kwargs, output):
        x = args[0] if args else kwargs["hidden_states"]
        self.value = self.mlp.act(self.mlp.c_fc(x))

    def remove(self):
        self.handle.remove()


@torch.no_grad()
def compute_keys(model, tok, subjects: list[str], layer: int, templates: list[str], device: torch.device,
                 batch_size: int = 512) -> torch.Tensor:
    """Eq. (20): mean FFN key at the last subject token over context templates."""
    texts, owners = [], []
    for i, s in enumerate(subjects):
        for t in templates:
            texts.append(t.replace("{}", s))
            owners.append(i)
    d_ff = model.transformer.h[layer].mlp.c_fc.weight.shape[1]
    total = torch.zeros(len(subjects), d_ff, dtype=torch.float64)
    count = torch.zeros(len(subjects), dtype=torch.float64)
    cap = _MLPKeyCapture(model, layer)
    try:
        for start in range(0, len(texts), batch_size):
            chunk = [ids(tok, t) for t in texts[start : start + batch_size]]
            inp = pad_batch(chunk, tok.eos_token_id).to(device)
            model.transformer(input_ids=inp, use_cache=False)
            last = torch.tensor([len(c) - 1 for c in chunk], device=device)
            k = cap.value[torch.arange(len(chunk), device=device), last].double().cpu()
            own = torch.tensor(owners[start : start + len(chunk)])
            total.index_add_(0, own, k)
            count.index_add_(0, own, torch.ones(len(chunk), dtype=torch.float64))
    finally:
        cap.remove()
    return (total / count[:, None]).float()


def _rewrite_rows(tok, req: dict, templates: list[str]):
    """Token rows for one request: rewriting prompts (one per template) + KL prompt."""
    tgt = ids(tok, req["target_new"])
    subj = req["subject"]
    rows = []
    for ctx in templates:
        full = ctx.replace("{}", req["prompt_template"], 1)
        cut = full.index("{}")
        before, after = full[:cut], full[cut + 2 :]
        p_ids = ids(tok, before + subj + after)
        lookup = len(ids(tok, before + subj)) - 1
        lookup = max(0, min(lookup, len(p_ids) - 1))
        rows.append({"ids": p_ids + tgt[:-1], "lookup": lookup, "label_start": len(p_ids) - 1})
    kl_ids = ids(tok, subj + " is a")
    kl = {"ids": kl_ids, "lookup": len(ids(tok, subj)) - 1, "label_start": None}
    return tgt, rows, kl


class _BlockInjector:
    """Adds delta[fact(row)] to the output of block l* at each row's lookup position."""

    def __init__(self, model, layer: int):
        self.block = model.transformer.h[layer]
        self.delta = None
        self.fact = None
        self.lookup = None
        self.capture = False
        self.captured = None
        self.handle = self.block.register_forward_hook(self._hook)

    def _hook(self, module, args, output):
        hs = output[0] if isinstance(output, tuple) else output
        ar = torch.arange(hs.shape[0], device=hs.device)
        if self.capture:
            self.captured = hs[ar, self.lookup].detach()
        if self.delta is not None:
            add = torch.zeros_like(hs).index_put((ar, self.lookup), self.delta[self.fact])
            hs = hs + add
        if isinstance(output, tuple):
            return (hs,) + tuple(output[1:])
        return hs

    def remove(self):
        self.handle.remove()


def compute_residuals(model, tok, requests: list[dict], layer: int, templates: list[str],
                      cfg: ResidualConfig, device: torch.device, log=print) -> tuple[torch.Tensor, list[dict]]:
    """Eq. (21) residuals, one per request, optimised in batches of facts."""
    d_model = model.config.n_embd
    out = torch.zeros(len(requests), d_model)
    stats: list[dict] = []
    inj = _BlockInjector(model, layer)
    n_t = len(templates)
    try:
        for b0 in range(0, len(requests), cfg.batch_facts):
            batch = requests[b0 : b0 + cfg.batch_facts]
            nb = len(batch)
            seqs, row_fact, row_lookup = [], [], []
            lab_row, lab_pos, lab_tok, lab_fact = [], [], [], []
            kl_row, kl_pos = [], []
            first_row = []
            tgt_len = []
            for f, req in enumerate(batch):
                tgt, rows, kl = _rewrite_rows(tok, req, templates)
                tgt_len.append(len(tgt))
                for ti, row in enumerate(rows):
                    r = len(seqs)
                    if ti == 0:
                        first_row.append(r)
                    seqs.append(row["ids"])
                    row_fact.append(f)
                    row_lookup.append(row["lookup"])
                    for j, t in enumerate(tgt):
                        lab_row.append(r)
                        lab_pos.append(row["label_start"] + j)
                        lab_tok.append(t)
                        lab_fact.append(f)
                r = len(seqs)
                seqs.append(kl["ids"])
                row_fact.append(f)
                row_lookup.append(kl["lookup"])
                kl_row.append(r)
                kl_pos.append(len(kl["ids"]) - 1)

            T = lambda x: torch.tensor(x, device=device)  # noqa: E731
            inp = pad_batch(seqs, tok.eos_token_id).to(device)
            row_fact_t, row_lookup_t = T(row_fact), T(row_lookup)
            lab_row_t, lab_pos_t, lab_tok_t, lab_fact_t = T(lab_row), T(lab_pos), T(lab_tok), T(lab_fact)
            kl_row_t, kl_pos_t = T(kl_row), T(kl_pos)
            tgt_len_t = torch.tensor(tgt_len, device=device, dtype=torch.float32)

            # Initial pass: target_init (block output at the bare prompt) and KL reference.
            with torch.no_grad():
                inj.delta, inj.fact, inj.lookup, inj.capture = None, row_fact_t, row_lookup_t, True
                hidden = model.transformer(input_ids=inp, use_cache=False).last_hidden_state
                target_init = inj.captured[T(first_row)].float()
                kl_init = torch.log_softmax(model.lm_head(hidden[kl_row_t, kl_pos_t]).float(), -1)
                inj.capture = False
            init_norm = target_init.norm(dim=1).clamp_min(1e-6)

            delta = torch.zeros(nb, d_model, device=device, requires_grad=True)
            opt = torch.optim.Adam([delta], lr=cfg.lr)
            active = torch.ones(nb, dtype=torch.bool, device=device)
            final_loss = torch.zeros(nb, device=device)
            final_nll = torch.zeros(nb, device=device)
            steps_used = torch.zeros(nb, dtype=torch.long, device=device)
            for it in range(cfg.steps):
                row_sel = active[row_fact_t].nonzero(as_tuple=True)[0]
                pos_in_sub = torch.full((len(seqs),), -1, dtype=torch.long, device=device)
                pos_in_sub[row_sel] = torch.arange(len(row_sel), device=device)
                inj.delta, inj.fact, inj.lookup = delta, row_fact_t[row_sel], row_lookup_t[row_sel]
                hidden = model.transformer(input_ids=inp[row_sel], use_cache=False).last_hidden_state

                lm = active[lab_fact_t]
                lp = torch.log_softmax(
                    model.lm_head(hidden[pos_in_sub[lab_row_t[lm]], lab_pos_t[lm]]).float(), -1
                ).gather(1, lab_tok_t[lm][:, None])[:, 0]
                lf = lab_fact_t[lm]
                nll = torch.zeros(nb, device=device).index_add(0, lf, -lp / (tgt_len_t[lf] * n_t))

                ka = active.nonzero(as_tuple=True)[0]
                kl_lp = torch.log_softmax(
                    model.lm_head(hidden[pos_in_sub[kl_row_t[ka]], kl_pos_t[ka]]).float(), -1
                )
                kl_vals = (kl_lp.exp() * (kl_lp - kl_init[ka])).sum(-1)
                kl = torch.zeros(nb, device=device).index_put((ka,), kl_vals)
                wd = cfg.weight_decay * delta.norm(dim=1) / init_norm**2
                loss = nll + cfg.kl_factor * kl + wd

                with torch.no_grad():
                    final_loss = torch.where(active, loss.detach(), final_loss)
                    final_nll = torch.where(active, nll.detach(), final_nll)
                    steps_used = torch.where(active, torch.full_like(steps_used, it), steps_used)
                    done = active & (loss.detach() < cfg.early_stop_loss)
                step_mask = active & ~done
                if it == cfg.steps - 1 or not bool(step_mask.any()):
                    break
                opt.zero_grad(set_to_none=True)
                loss[step_mask].sum().backward()
                with torch.no_grad():
                    saved = delta.detach().clone()
                opt.step()
                with torch.no_grad():
                    delta[~step_mask] = saved[~step_mask]
                    max_norm = cfg.clamp_norm_factor * init_norm
                    norms = delta.norm(dim=1)
                    scale = torch.where(norms > max_norm, max_norm / norms.clamp_min(1e-12), torch.ones_like(norms))
                    delta.mul_(scale[:, None])
                active = step_mask
            inj.delta = None
            out[b0 : b0 + nb] = delta.detach().float().cpu()
            for f in range(nb):
                stats.append({
                    "loss": float(final_loss[f]),
                    "nll": float(final_nll[f]),
                    "steps": int(steps_used[f]),
                    "norm_ratio": float(delta[f].detach().norm() / init_norm[f]),
                })
            if log is not None and (b0 // cfg.batch_facts) % 20 == 0:
                done_frac = sum(s["nll"] < 0.5 for s in stats) / max(1, len(stats))
                log(f"  residuals {b0 + nb}/{len(requests)}  mean nll {sum(s['nll'] for s in stats) / len(stats):.3f}"
                    f"  frac nll<0.5 {done_frac:.3f}")
    finally:
        inj.remove()
    return out, stats


@torch.no_grad()
def compute_key_stats(model, tok, text_path: str | Path, layer: int, device: torch.device,
                      n_tokens: int = 100_000, seq_len: int = 128, keep_sample: int = 20_000,
                      seed: int = 0, max_chars: int = 3_000_000) -> dict[str, Any]:
    """Uncentered second moment C0 = E[k k^T] (MEMIT 'mom2') and mean of layer keys on generic text."""
    text = Path(text_path).read_text(encoding="utf-8")[:max_chars]
    all_ids = ids(tok, text)
    chunks = [all_ids[i : i + seq_len] for i in range(0, len(all_ids) - seq_len, seq_len)]
    rng = random.Random(seed)
    rng.shuffle(chunks)
    chunks = chunks[: n_tokens // seq_len + 1]
    cap = _MLPKeyCapture(model, layer)
    d_ff = model.transformer.h[layer].mlp.c_fc.weight.shape[1]
    mom2 = torch.zeros(d_ff, d_ff, dtype=torch.float64, device=device)
    s1 = torch.zeros(d_ff, dtype=torch.float64, device=device)
    n = 0
    sample = []
    gen = torch.Generator().manual_seed(seed)
    try:
        for start in range(0, len(chunks), 64):
            inp = torch.tensor(chunks[start : start + 64], dtype=torch.long, device=device)
            model.transformer(input_ids=inp, use_cache=False)
            k = cap.value.reshape(-1, d_ff).double()
            mom2 += k.T @ k
            s1 += k.sum(0)
            n += k.shape[0]
            pick = torch.randperm(k.shape[0], generator=gen)[: max(1, keep_sample // max(1, len(chunks) // 64))]
            sample.append(k[pick.to(device)].float().cpu())
    finally:
        cap.remove()
    return {
        "layer": layer,
        "n": n,
        "mom2": (mom2 / n).float().cpu(),
        "mean": (s1 / n).float().cpu(),
        "sample": torch.cat(sample)[:keep_sample].half(),
    }


def neuraldb_module(layer: int, gamma: float, keys_name: str = "keys", values_name: str = "residuals") -> dict:
    """Eq. (11)-(12) as a kv_memory module: cosine top-1 gate on the FFN key at layer l*."""
    return {
        "type": "kv_memory",
        "layer": int(layer),
        "query_site": "mlp_key",
        "keys": keys_name,
        "values": values_name,
        "similarity": "cosine",
        "selection": "top1",
        "threshold": float(gamma),
    }
