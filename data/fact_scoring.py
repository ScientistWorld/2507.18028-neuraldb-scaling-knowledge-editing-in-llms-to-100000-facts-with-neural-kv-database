from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F


def tokenize(tokenizer: Any, text: str, device: torch.device) -> dict[str, torch.Tensor]:
    return tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)


def candidate_logprob(
    model: Any,
    tokenizer: Any,
    prompt: str,
    candidate: str,
    device: torch.device,
) -> float:
    prompt_ids = tokenize(tokenizer, prompt, device)["input_ids"]
    candidate_ids = tokenize(tokenizer, candidate, device)["input_ids"]
    input_ids = torch.cat([prompt_ids, candidate_ids], dim=1)
    with torch.no_grad():
        logits = model(input_ids).logits
        log_probs = F.log_softmax(logits[:, :-1, :], dim=-1)
        start = prompt_ids.shape[1] - 1
        total = torch.zeros((), device=device)
        for offset, token_id in enumerate(candidate_ids[0]):
            total = total + log_probs[0, start + offset, token_id]
    return float(total.detach().cpu())


def score_fact(
    model: Any,
    tokenizer: Any,
    fact: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    edited = candidate_logprob(model, tokenizer, fact["prompt"], fact["target_new"], device)
    original = candidate_logprob(model, tokenizer, fact["prompt"], fact["target_true"], device)
    paraphrases = []
    for para in fact.get("paraphrase_prompts", []):
        new_lp = candidate_logprob(model, tokenizer, para, fact["target_new"], device)
        old_lp = candidate_logprob(model, tokenizer, para, fact["target_true"], device)
        paraphrases.append({"prompt": para, "target_new_logprob": new_lp, "target_true_logprob": old_lp})
    neighborhood_prompts = fact.get("neighborhood_prompts") or [fact["neighborhood_prompt"]]
    neighborhoods = []
    for neigh in neighborhood_prompts:
        neigh_new = candidate_logprob(model, tokenizer, neigh, fact["target_new"], device)
        neigh_true = candidate_logprob(model, tokenizer, neigh, fact["neighborhood_true"], device)
        neighborhoods.append({"prompt": neigh, "target_new_logprob": neigh_new, "target_true_logprob": neigh_true})
    return {
        "id": fact["id"],
        "target_new_logprob": edited,
        "target_true_logprob": original,
        "efficacy_success": edited > original,
        "paraphrases": paraphrases,
        "generalization_success": bool(
            paraphrases
            and sum(p["target_new_logprob"] > p["target_true_logprob"] for p in paraphrases) / len(paraphrases) >= 0.5
        ),
        "neighborhoods": neighborhoods,
        "neighborhood_new_logprob": neighborhoods[0]["target_new_logprob"],
        "neighborhood_true_logprob": neighborhoods[0]["target_true_logprob"],
        "specificity_success": bool(
            neighborhoods
            and sum(n["target_true_logprob"] > n["target_new_logprob"] for n in neighborhoods) / len(neighborhoods)
            >= 0.5
        ),
    }
