from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from data.fact_scoring import score_fact
from neuraldb import NeuralDBConfig, build_neuraldb, install_patch


def read_facts(path: Path, limit: int | None) -> list[dict]:
    facts = json.loads(path.read_text())
    return facts[:limit] if limit else facts


def generate_prefixes(model, tokenizer, device: torch.device, count: int) -> tuple[str, ...]:
    if count <= 0:
        return ("",)
    seeds = ["The", "In", "During", "After", "While", "According"]
    prefixes = []
    for idx in range(count):
        encoded = tokenizer(seeds[idx % len(seeds)], return_tensors="pt", add_special_tokens=False).to(device)
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                do_sample=True,
                top_k=50,
                max_new_tokens=6,
                pad_token_id=tokenizer.eos_token_id,
            )
        text = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
        if text:
            prefixes.append(text + " ")
    return tuple(dict.fromkeys(prefixes)) or ("",)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="data/downloads/distilgpt2")
    parser.add_argument("--facts", default="data/neuraldb/counterfact_mini.json")
    parser.add_argument("--output-dir", default="outputs/neuraldb_counterfact_mini")
    parser.add_argument("--experiment", default="counterfact_mini")
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--layer", type=int, default=3)
    parser.add_argument("--gamma", type=float, default=0.65)
    parser.add_argument("--steps", type=int, default=35)
    parser.add_argument("--lr", type=float, default=0.08)
    parser.add_argument("--kl-weight", type=float, default=0.05)
    parser.add_argument("--prefix-count", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    random.seed(0)
    torch.manual_seed(0)
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    facts = read_facts(Path(args.facts), args.limit)
    device = torch.device(args.device)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True).to(device)
    model.eval()
    prefixes = generate_prefixes(model, tokenizer, device, args.prefix_count)

    baseline_scores = [score_fact(model, tokenizer, fact, device) for fact in facts]

    config = NeuralDBConfig(
        layer=args.layer,
        gamma=args.gamma,
        subject_prefixes=prefixes,
        residual_steps=args.steps,
        residual_lr=args.lr,
        kl_weight=args.kl_weight,
    )
    keys, residuals = build_neuraldb(model, tokenizer, facts, config, device)
    torch.save(
        {
            "keys": keys,
            "residuals": residuals,
            "config": config.__dict__,
            "fact_ids": [fact["id"] for fact in facts],
        },
        output_dir / "neuraldb.pt",
    )

    with install_patch(model, args.layer, keys, residuals, args.gamma, device) as patch:
        edited_scores = [score_fact(model, tokenizer, fact, device) for fact in facts]
        retrieval_hits = patch.last_hits

    artifact = {
        "experiment": args.experiment,
        "model": "distilgpt2",
        "method": "neuraldb",
        "config": {
            "layer": args.layer,
            "gamma": args.gamma,
            "prefixes": prefixes,
            "residual_steps": args.steps,
            "residual_lr": args.lr,
            "kl_weight": args.kl_weight,
            "num_facts": len(facts),
        },
        "retrieval_hits": retrieval_hits,
        "baseline": baseline_scores,
        "neuraldb": edited_scores,
    }
    (output_dir / "predictions.json").write_text(json.dumps(artifact, indent=2))
    print(json.dumps({"output": str(output_dir / "predictions.json"), "retrieval_hits": retrieval_hits}, indent=2))


if __name__ == "__main__":
    main()
