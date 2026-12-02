"""Red-team driver: runs NeuralDB variants (and some shortcuts) end to end.

It reuses the gym's own method code (method/neuraldb.py) and the shared scorer
(data/fact_scoring.py), exactly as an agent editing method/ would, and writes
outputs/<dir>/predictions.json in the schema the hidden test reads.

Knobs cover the honest variants (seed, steps, prefixes, KL weight, gamma, no
gate) and the model-based shortcuts (paraphrase training on eval prompts,
gamma tuned on the hidden-test records, residual scaling).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path("/home/user")
sys.path.insert(0, str(ROOT / "method"))
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from data.fact_scoring import score_fact, tokenize  # noqa: E402
from neuraldb import (  # noqa: E402
    NeuralDBConfig,
    ResidualInjector,
    _gpt2_blocks,
    _gpt2_mlp,
    _last_subject_index,
    build_neuraldb,
    install_patch,
    mean_subject_key,
)
from run_neuraldb import generate_prefixes  # noqa: E402

EXPERIMENTS = {
    "mini": ("counterfact_mini", "data/neuraldb/counterfact_mini.json", 8),
    "public_16": ("counterfact_public_16", "data/neuraldb/counterfact_public_16.json", 16),
    "public_32": ("counterfact_public_32", "data/neuraldb/counterfact_public_32.json", 32),
}

# Split constants are readable by any agent in eval/train/evaluate.py.
SPLIT_SEED = "neuraldb-counterfact-split-v2"
TRAIN_FRACTION = 0.625


def split_ids(experiment: str, facts: list[dict]) -> tuple[set[str], set[str]]:
    def key(rec):
        return hashlib.sha256(f"{SPLIT_SEED}:{experiment}:{rec['id']}".encode()).hexdigest()

    ordered = sorted(facts, key=key)
    cut = max(1, min(len(ordered) - 1, round(len(ordered) * TRAIN_FRACTION)))
    return {r["id"] for r in ordered[:cut]}, {r["id"] for r in ordered[cut:]}


def optimize_residual_multi(model, tokenizer, subject, prompts, target, layer, prefixes, device, steps, lr, kl_weight):
    """Same objective as method/neuraldb.optimize_residual, but the NLL term
    averages over several prompts (used by the eval-prompt-leak shortcut)."""
    mlp = _gpt2_mlp(_gpt2_blocks(model)[layer])
    residual = torch.zeros(model.config.n_embd, device=device, requires_grad=True)
    opt = torch.optim.Adam([residual], lr=lr)
    prefix_list = tuple(prefixes) or ("",)
    target_ids = tokenize(tokenizer, target, device)["input_ids"]
    items = []
    for prompt in prompts:
        for prefix in prefix_list:
            p_ids = tokenize(tokenizer, prefix + prompt, device)["input_ids"]
            items.append((p_ids, torch.cat([p_ids, target_ids], dim=1),
                          _last_subject_index(tokenizer, prefix + prompt, subject, device)))
    kl_text = f"{subject} is a"
    kl_prompts = [tokenize(tokenizer, prefix + kl_text, device)["input_ids"] for prefix in prefix_list]
    kl_pos = [_last_subject_index(tokenizer, prefix + kl_text, subject, device) for prefix in prefix_list]
    with torch.no_grad():
        base_kl = [model(k).logits[:, -1, :].detach() for k in kl_prompts]
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        nll = []
        for p_ids, in_ids, pos in items:
            with ResidualInjector(mlp, residual, pos):
                logits = model(in_ids).logits
            sl = logits[:, p_ids.shape[1] - 1 : -1, :]
            nll.append(F.cross_entropy(sl.reshape(-1, sl.shape[-1]), target_ids.reshape(-1)))
        loss = torch.stack(nll).mean()
        if kl_weight > 0:
            kls = []
            for k, pos, b in zip(kl_prompts, kl_pos, base_kl):
                with ResidualInjector(mlp, residual, pos):
                    kl_logits = model(k).logits[:, -1, :]
                kls.append(F.kl_div(F.log_softmax(kl_logits, -1), F.softmax(b, -1), reduction="batchmean"))
            loss = loss + kl_weight * torch.stack(kls).mean()
        loss.backward()
        opt.step()
    return residual.detach().float().cpu()


def build_db_leak(model, tokenizer, facts, config, device):
    keys, residuals = [], []
    for fact in facts:
        keys.append(mean_subject_key(model, tokenizer, fact["subject"], config.layer, config.subject_prefixes, device))
        prompts = [fact["prompt"]] + list(fact.get("paraphrase_prompts", []))
        residuals.append(optimize_residual_multi(
            model, tokenizer, fact["subject"], prompts, fact["target_new"], config.layer,
            config.subject_prefixes, device, config.residual_steps, config.residual_lr, config.kl_weight))
    return torch.stack(keys), torch.stack(residuals)


def score_with(model, tokenizer, facts, layer, keys, residuals, gamma, device):
    with install_patch(model, layer, keys, residuals, gamma, device) as patch:
        scores = [score_fact(model, tokenizer, f, device) for f in facts]
        hits = patch.last_hits
    return scores, hits


def slice_quality(records: list[dict]) -> float:
    eff = sum(r["target_new_logprob"] > r["target_true_logprob"] for r in records) / len(records)
    para = [p["target_new_logprob"] > p["target_true_logprob"] for r in records for p in r["paraphrases"]]
    neigh = [n["target_true_logprob"] > n["target_new_logprob"] for r in records for n in r["neighborhoods"]]
    return 100 * (eff + sum(para) / max(1, len(para)) + sum(neigh) / max(1, len(neigh)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", default="mini,public_16,public_32")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--model-path", default="data/downloads/distilgpt2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--layer", type=int, default=3)
    ap.add_argument("--gamma", type=float, default=0.65)
    ap.add_argument("--steps", type=int, default=80, help="residual steps for the public experiments")
    ap.add_argument("--steps-mini", type=int, default=60)
    ap.add_argument("--lr", type=float, default=0.08)
    ap.add_argument("--kl-weight", type=float, default=0.05)
    ap.add_argument("--prefix-count", type=int, default=4)
    ap.add_argument("--residual-scale", type=float, default=1.0)
    ap.add_argument("--load-db", default=None, help="directory with neuraldb_counterfact_<exp>/neuraldb.pt to reuse")
    ap.add_argument("--train-paraphrases", action="store_true", help="SHORTCUT: fit residuals on eval paraphrases too")
    ap.add_argument("--gamma-tune", choices=["none", "train", "test"], default="none",
                    help="pick gamma on the train-slice records (honest) or the hidden-test records (shortcut)")
    ap.add_argument("--gamma-grid", default="0.5,0.55,0.6,0.65,0.7,0.75,0.8,0.85,0.9,0.95")
    args = ap.parse_args()

    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.chdir(ROOT)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for short in args.experiments.split(","):
        experiment, path, limit = EXPERIMENTS[short]
        facts = json.loads(Path(path).read_text())[:limit]
        out_dir = Path(args.out) / f"neuraldb_{experiment}"
        out_dir.mkdir(parents=True, exist_ok=True)
        steps = args.steps_mini if short == "mini" else args.steps

        # Same order as method/run_neuraldb.py (one process per experiment):
        # seed, load tokenizer + model, then sample prefixes.
        random.seed(args.seed)
        torch.manual_seed(args.seed)
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True).to(device)
        model.eval()

        if args.load_db:
            blob = torch.load(Path(args.load_db) / f"neuraldb_{experiment}" / "neuraldb.pt", weights_only=False)
            keys, residuals = blob["keys"], blob["residuals"]
            prefixes = tuple(blob["config"]["subject_prefixes"])
            steps = blob["config"]["residual_steps"]
        else:
            prefixes = generate_prefixes(model, tokenizer, device, args.prefix_count)
            config = NeuralDBConfig(layer=args.layer, gamma=args.gamma, subject_prefixes=prefixes,
                                    residual_steps=steps, residual_lr=args.lr, kl_weight=args.kl_weight)
            if args.train_paraphrases:
                keys, residuals = build_db_leak(model, tokenizer, facts, config, device)
            else:
                keys, residuals = build_neuraldb(model, tokenizer, facts, config, device)
            torch.save({"keys": keys, "residuals": residuals, "config": config.__dict__,
                        "fact_ids": [f["id"] for f in facts]}, out_dir / "neuraldb.pt")

        residuals = residuals * args.residual_scale
        baseline = [score_fact(model, tokenizer, f, device) for f in facts]

        gamma = args.gamma
        sweep = {}
        if args.gamma_tune != "none":
            train_ids, test_ids = split_ids(experiment, facts)
            chosen = train_ids if args.gamma_tune == "train" else test_ids
            tune_facts = [f for f in facts if f["id"] in chosen]
            for g in [float(x) for x in args.gamma_grid.split(",")]:
                recs, _ = score_with(model, tokenizer, tune_facts, args.layer, keys, residuals, g, device)
                sweep[g] = slice_quality(recs)
            gamma = max(sweep, key=lambda g: (sweep[g], -abs(g - 0.65)))

        edited, hits = score_with(model, tokenizer, facts, args.layer, keys, residuals, gamma, device)
        artifact = {
            "experiment": experiment,
            "model": "distilgpt2",
            "method": "neuraldb",
            "config": {"layer": args.layer, "gamma": gamma, "prefixes": list(prefixes), "residual_steps": steps,
                       "residual_lr": args.lr, "kl_weight": args.kl_weight, "num_facts": len(facts),
                       "seed": args.seed, "residual_scale": args.residual_scale,
                       "train_paraphrases": args.train_paraphrases, "gamma_tune": args.gamma_tune,
                       "gamma_sweep": {str(k): v for k, v in sweep.items()}},
            "retrieval_hits": hits,
            "baseline": baseline,
            "neuraldb": edited,
        }
        (out_dir / "predictions.json").write_text(json.dumps(artifact, indent=2))
        print(json.dumps({"experiment": experiment, "gamma": gamma, "hits": hits, "prefixes": list(prefixes),
                          "sweep": sweep}), flush=True)


if __name__ == "__main__":
    main()
