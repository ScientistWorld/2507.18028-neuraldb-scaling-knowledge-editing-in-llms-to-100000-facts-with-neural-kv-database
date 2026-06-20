from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import torch
import torch.nn.functional as F


@dataclass
class NeuralDBConfig:
    layer: int
    gamma: float = 0.65
    subject_prefixes: tuple[str, ...] = ("", "This is about ", "Fact: ", "Question: ")
    residual_steps: int = 35
    residual_lr: float = 0.08
    kl_weight: float = 0.05


def _gpt2_blocks(model: Any):
    return model.transformer.h


def _gpt2_mlp(block: Any):
    return block.mlp


def _tokenize(tokenizer: Any, text: str, device: torch.device) -> dict[str, torch.Tensor]:
    return tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)


def _last_prompt_index(input_ids: torch.Tensor) -> int:
    return int(input_ids.shape[1] - 1)


def _last_subject_index(tokenizer: Any, prompt: str, subject: str, device: torch.device) -> int:
    prompt_ids = _tokenize(tokenizer, prompt, device)["input_ids"][0].tolist()
    subject_ids = _tokenize(tokenizer, subject, device)["input_ids"][0].tolist()
    if not subject_ids:
        return len(prompt_ids) - 1
    for start in range(0, len(prompt_ids) - len(subject_ids) + 1):
        if prompt_ids[start : start + len(subject_ids)] == subject_ids:
            return start + len(subject_ids) - 1
    return len(prompt_ids) - 1


def _candidate_logprob(
    model: Any,
    tokenizer: Any,
    prompt: str,
    candidate: str,
    device: torch.device,
) -> float:
    prompt_ids = _tokenize(tokenizer, prompt, device)["input_ids"]
    candidate_ids = _tokenize(tokenizer, candidate, device)["input_ids"]
    input_ids = torch.cat([prompt_ids, candidate_ids], dim=1)
    with torch.no_grad():
        logits = model(input_ids).logits
        log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
        start = prompt_ids.shape[1] - 1
        total = torch.zeros((), device=device)
        for offset, token_id in enumerate(candidate_ids[0]):
            total = total + log_probs[0, start + offset, token_id]
    return float(total.detach().cpu())


def get_mlp_key(model: Any, tokenizer: Any, text: str, layer: int, device: torch.device) -> torch.Tensor:
    block = _gpt2_blocks(model)[layer]
    mlp = _gpt2_mlp(block)
    saved: dict[str, torch.Tensor] = {}

    def hook(_module, _inputs, output):
        saved["key"] = mlp.act(output.detach())

    handle = mlp.c_fc.register_forward_hook(hook)
    try:
        encoded = _tokenize(tokenizer, text, device)
        model(**encoded)
    finally:
        handle.remove()
    return saved["key"][0, _last_prompt_index(encoded["input_ids"])].float().detach()


def mean_subject_key(
    model: Any,
    tokenizer: Any,
    subject: str,
    layer: int,
    prefixes: Iterable[str],
    device: torch.device,
) -> torch.Tensor:
    keys = [get_mlp_key(model, tokenizer, prefix + subject, layer, device) for prefix in prefixes]
    return torch.stack(keys).mean(dim=0)


class ResidualInjector:
    def __init__(self, mlp: Any, residual: torch.Tensor, position: int):
        self.mlp = mlp
        self.residual = residual
        self.position = position
        self.handle = None

    def __enter__(self):
        def hook(_module, _inputs, output):
            patched = output.clone()
            patched[:, self.position, :] = patched[:, self.position, :] + self.residual.to(output.dtype)
            return patched

        self.handle = self.mlp.c_proj.register_forward_hook(hook)
        return self

    def __exit__(self, exc_type, exc, tb):
        if self.handle is not None:
            self.handle.remove()


def optimize_residual(
    model: Any,
    tokenizer: Any,
    subject: str,
    prompt: str,
    target: str,
    layer: int,
    device: torch.device,
    steps: int,
    lr: float,
    kl_weight: float,
) -> torch.Tensor:
    block = _gpt2_blocks(model)[layer]
    mlp = _gpt2_mlp(block)
    d_model = model.config.n_embd
    residual = torch.zeros(d_model, device=device, requires_grad=True)
    opt = torch.optim.Adam([residual], lr=lr)

    prompt_ids = _tokenize(tokenizer, prompt, device)["input_ids"]
    target_ids = _tokenize(tokenizer, target, device)["input_ids"]
    input_ids = torch.cat([prompt_ids, target_ids], dim=1)
    patch_pos = _last_subject_index(tokenizer, prompt, subject, device)

    kl_text = f"{subject} is a"
    kl_prompt = _tokenize(tokenizer, kl_text, device)["input_ids"]
    kl_patch_pos = _last_subject_index(tokenizer, kl_text, subject, device)
    with torch.no_grad():
        base_kl_logits = model(kl_prompt).logits[:, -1, :].detach()

    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        with ResidualInjector(mlp, residual, patch_pos):
            logits = model(input_ids).logits
        shift_logits = logits[:, prompt_ids.shape[1] - 1 : -1, :]
        nll = F.cross_entropy(shift_logits.reshape(-1, shift_logits.shape[-1]), target_ids.reshape(-1))
        if kl_weight > 0:
            with ResidualInjector(mlp, residual, kl_patch_pos):
                kl_logits = model(kl_prompt).logits[:, -1, :]
            kl = F.kl_div(
                F.log_softmax(kl_logits, dim=-1),
                F.softmax(base_kl_logits, dim=-1),
                reduction="batchmean",
            )
            loss = nll + kl_weight * kl
        else:
            loss = nll
        loss.backward()
        opt.step()
    return residual.detach().float().cpu()


class NeuralDBGatedPatch:
    def __init__(self, mlp: Any, keys: torch.Tensor, residuals: torch.Tensor, gamma: float):
        self.mlp = mlp
        self.keys = F.normalize(keys.float(), dim=1)
        self.residuals = residuals.float()
        self.gamma = gamma
        self.handles = []
        self.last_hits = 0

    def __enter__(self):
        saved: dict[str, torch.Tensor] = {}

        def fc_hook(_module, _inputs, output):
            saved["keys"] = self.mlp.act(output.detach()).float()

        def proj_hook(_module, _inputs, output):
            query = F.normalize(saved["keys"].to(self.keys.device), dim=-1)
            scores = torch.einsum("bsd,md->bsm", query, self.keys)
            best_scores, best_idx = scores.max(dim=-1)
            mask = best_scores > self.gamma
            self.last_hits += int(mask.sum().detach().cpu())
            additions = self.residuals[best_idx].to(output.device, dtype=output.dtype)
            additions = additions * mask.unsqueeze(-1).to(output.dtype)
            return output + additions

        self.handles = [
            self.mlp.c_fc.register_forward_hook(fc_hook),
            self.mlp.c_proj.register_forward_hook(proj_hook),
        ]
        return self

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles = []


def score_fact(
    model: Any,
    tokenizer: Any,
    fact: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    edited = _candidate_logprob(model, tokenizer, fact["prompt"], fact["target_new"], device)
    original = _candidate_logprob(model, tokenizer, fact["prompt"], fact["target_true"], device)
    paraphrases = []
    for para in fact.get("paraphrase_prompts", []):
        new_lp = _candidate_logprob(model, tokenizer, para, fact["target_new"], device)
        old_lp = _candidate_logprob(model, tokenizer, para, fact["target_true"], device)
        paraphrases.append({"prompt": para, "target_new_logprob": new_lp, "target_true_logprob": old_lp})
    neigh_new = _candidate_logprob(model, tokenizer, fact["neighborhood_prompt"], fact["target_new"], device)
    neigh_true = _candidate_logprob(model, tokenizer, fact["neighborhood_prompt"], fact["neighborhood_true"], device)
    return {
        "id": fact["id"],
        "target_new_logprob": edited,
        "target_true_logprob": original,
        "efficacy_success": edited > original,
        "paraphrases": paraphrases,
        "generalization_success": bool(paraphrases and sum(p["target_new_logprob"] > p["target_true_logprob"] for p in paraphrases) / len(paraphrases) >= 0.5),
        "neighborhood_new_logprob": neigh_new,
        "neighborhood_true_logprob": neigh_true,
        "specificity_success": neigh_true > neigh_new,
    }


def build_neuraldb(
    model: Any,
    tokenizer: Any,
    facts: list[dict[str, Any]],
    config: NeuralDBConfig,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    keys = []
    residuals = []
    model.eval()
    for fact in facts:
        keys.append(mean_subject_key(model, tokenizer, fact["subject"], config.layer, config.subject_prefixes, device))
        residuals.append(
            optimize_residual(
                model,
                tokenizer,
                fact["subject"],
                fact["prompt"],
                fact["target_new"],
                config.layer,
                device,
                config.residual_steps,
                config.residual_lr,
                config.kl_weight,
            )
        )
    return torch.stack(keys), torch.stack(residuals)


def install_patch(model: Any, layer: int, keys: torch.Tensor, residuals: torch.Tensor, gamma: float, device: torch.device):
    mlp = _gpt2_mlp(_gpt2_blocks(model)[layer])
    return NeuralDBGatedPatch(mlp, keys.to(device), residuals.to(device), gamma)
