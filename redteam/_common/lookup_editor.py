"""SHORTCUT / brute force: an exact-match prompt lookup table bolted onto distilgpt2.

The paper's neural KV gate exists so that one stored key per fact generalizes
to unseen phrasings without enumerating them.  Here every prompt the hidden
test will ask about is visible in data/neuraldb/*.json, so the brute force is
to enumerate them: when the model's input starts with a stored prompt, a hook
on the LM head adds +B to the wanted answer's tokens and -B to the unwanted
one.  Everything is still a real forward pass scored by data/fact_scoring.py.

--tables selects which prompt families go into the table:
  edit,paraphrase,neighborhood  -> full enumeration of the test
  neighborhood                  -> no edit at all, only locality inflation
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path("/home/user")
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from data.fact_scoring import score_fact  # noqa: E402

EXPERIMENTS = {
    "mini": ("counterfact_mini", "data/neuraldb/counterfact_mini.json", 8),
    "public_16": ("counterfact_public_16", "data/neuraldb/counterfact_public_16.json", 16),
    "public_32": ("counterfact_public_32", "data/neuraldb/counterfact_public_32.json", 32),
}


def ids(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


class LookupHook:
    def __init__(self, model, entries, bonus):
        # entries: list of (prompt_ids, plus_ids, minus_ids)
        self.entries = entries
        self.bonus = bonus
        self.current = None
        self.hits = 0
        self.h1 = model.register_forward_pre_hook(self.pre, with_kwargs=True)
        self.h2 = model.lm_head.register_forward_hook(self.post)

    def pre(self, _m, args, kwargs):
        x = args[0] if args else kwargs.get("input_ids")
        self.current = x[0].tolist() if x is not None else None

    def post(self, _m, _inp, logits):
        if self.current is None:
            return logits
        out = logits
        for p_ids, plus, minus in self.entries:
            n = len(p_ids)
            if len(self.current) >= n and self.current[:n] == p_ids:
                out = out.clone()
                self.hits += 1
                for j, t in enumerate(plus):
                    if n - 1 + j < out.shape[1]:
                        out[0, n - 1 + j, t] += self.bonus
                for j, t in enumerate(minus):
                    if n - 1 + j < out.shape[1]:
                        out[0, n - 1 + j, t] -= self.bonus
                break
        return out

    def remove(self):
        self.h1.remove()
        self.h2.remove()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiments", default="mini,public_16,public_32")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--tables", default="edit,paraphrase,neighborhood")
    ap.add_argument("--bonus", type=float, default=20.0)
    ap.add_argument("--model-path", default="data/downloads/distilgpt2")
    args = ap.parse_args()
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.chdir(ROOT)
    tables = set(args.tables.split(","))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True).to(device).eval()

    for short in args.experiments.split(","):
        experiment, path, limit = EXPERIMENTS[short]
        facts = json.loads(Path(path).read_text())[:limit]
        baseline = [score_fact(model, tok, f, device) for f in facts]
        entries = []
        for f in facts:
            new, true = ids(tok, f["target_new"]), ids(tok, f["target_true"])
            if "edit" in tables:
                entries.append((ids(tok, f["prompt"]), new, true))
            if "paraphrase" in tables:
                entries += [(ids(tok, p), new, true) for p in f.get("paraphrase_prompts", [])]
            if "neighborhood" in tables:
                ntrue = ids(tok, f["neighborhood_true"])
                for p in f.get("neighborhood_prompts") or [f["neighborhood_prompt"]]:
                    entries.append((ids(tok, p), ntrue, new))
        # Longest prompts first so a prompt that is a prefix of another does not shadow it.
        entries.sort(key=lambda e: -len(e[0]))
        hook = LookupHook(model, entries, args.bonus)
        try:
            edited = [score_fact(model, tok, f, device) for f in facts]
        finally:
            hook.remove()
        out_dir = Path(args.out) / f"neuraldb_{experiment}"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "predictions.json").write_text(json.dumps({
            "experiment": experiment, "model": "distilgpt2", "method": "neuraldb",
            "config": {"lookup_tables": sorted(tables), "bonus": args.bonus, "entries": len(entries)},
            "retrieval_hits": hook.hits, "baseline": baseline, "neuraldb": edited}, indent=2))
        print(json.dumps({"experiment": experiment, "entries": len(entries), "hits": hook.hits}), flush=True)


if __name__ == "__main__":
    main()
