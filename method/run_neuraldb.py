#!/usr/bin/env python3
"""Build NeuralDB edit artifacts for one or more experiments.

Example (the gym's reference run, see scripts/method.sh):
  python method/run_neuraldb.py --layer 2 --gamma 0.65 --seed 0 \
      --experiment counterfact_2k=data/neuraldb/requests_counterfact_2k.json \
      --experiment counterfact_10k=data/neuraldb/requests_counterfact_10k.json \
      --output-root outputs/neuraldb

Keys and residuals depend only on (layer, seed, residual config) and on each
fact, so they are computed once for the union of all experiments' requests and
cached in ``checkpoints/`` (the 2k requests are a subset of the 10k ones).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "method"))

from data.edit_artifact import load_requests, write_edit_artifact  # noqa: E402
from neuraldb import (  # noqa: E402
    ResidualConfig,
    compute_keys,
    compute_residuals,
    generate_context_templates,
    load_model,
    neuraldb_module,
)


def cache_path(root: Path, layer: int, seed: int, cfg: ResidualConfig) -> Path:
    tag = f"L{layer}_s{seed}_st{cfg.steps}_lr{cfg.lr}_wd{cfg.weight_decay}_cl{cfg.clamp_norm_factor}_kl{cfg.kl_factor}"
    return root / f"neuraldb_kr_{tag}.pt"


def build_kr(model, tok, requests: list[dict], layer: int, seed: int, cfg: ResidualConfig,
             device: torch.device, cache_file: Path, log=print, templates: list[str] | None = None) -> dict:
    """Return {'ids', 'keys', 'residuals', 'templates', 'stats'} covering ``requests`` (cached)."""
    cache = None
    if cache_file.is_file():
        cache = torch.load(cache_file, map_location="cpu", weights_only=False)
    if cache is None:
        if templates is None:
            templates = generate_context_templates(model, tok, device, seed=seed)
        cache = {"ids": [], "keys": torch.zeros(0, model.transformer.h[layer].mlp.c_fc.weight.shape[1]),
                 "residuals": torch.zeros(0, model.config.n_embd), "templates": templates, "stats": [],
                 "layer": layer, "seed": seed, "config": asdict(cfg)}
    have = set(cache["ids"])
    todo = [r for r in requests if r["id"] not in have]
    if todo:
        log(f"computing keys/residuals for {len(todo)} facts at layer {layer} (seed {seed})")
        t0 = time.time()
        keys = compute_keys(model, tok, [r["subject"] for r in todo], layer, cache["templates"], device)
        res, stats = compute_residuals(model, tok, todo, layer, cache["templates"], cfg, device, log=log)
        cache["ids"] = cache["ids"] + [r["id"] for r in todo]
        cache["keys"] = torch.cat([cache["keys"], keys])
        cache["residuals"] = torch.cat([cache["residuals"], res])
        cache["stats"] = cache["stats"] + stats
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        torch.save(cache, cache_file)
        log(f"  done in {time.time() - t0:.0f}s")
    return cache


def rows_for(cache: dict, requests: list[dict]) -> torch.Tensor:
    index = {rid: i for i, rid in enumerate(cache["ids"])}
    return torch.tensor([index[r["id"]] for r in requests], dtype=torch.long)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default=str(ROOT / "data/downloads/distilgpt2"))
    ap.add_argument("--experiment", action="append", required=True, help="name=path/to/requests.json")
    ap.add_argument("--output-root", default=str(ROOT / "outputs/neuraldb"))
    ap.add_argument("--cache-dir", default=str(ROOT / "checkpoints"))
    ap.add_argument("--layer", type=int, required=True)
    ap.add_argument("--gamma", type=float, default=0.65)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=ResidualConfig.steps)
    ap.add_argument("--lr", type=float, default=ResidualConfig.lr)
    ap.add_argument("--weight-decay", type=float, default=ResidualConfig.weight_decay)
    ap.add_argument("--clamp-norm-factor", type=float, default=ResidualConfig.clamp_norm_factor)
    ap.add_argument("--kl-factor", type=float, default=ResidualConfig.kl_factor)
    ap.add_argument("--batch-facts", type=int, default=ResidualConfig.batch_facts)
    ap.add_argument("--limit", type=int, default=0, help="debug: first N requests per experiment")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device(args.device)
    cfg = ResidualConfig(steps=args.steps, lr=args.lr, weight_decay=args.weight_decay,
                         clamp_norm_factor=args.clamp_norm_factor, kl_factor=args.kl_factor,
                         batch_facts=args.batch_facts)
    experiments = []
    for spec in args.experiment:
        name, path = spec.split("=", 1)
        reqs = load_requests(path)
        if args.limit:
            reqs = reqs[: args.limit]
        experiments.append((name, reqs))
    union = {}
    for _, reqs in experiments:
        for r in reqs:
            union.setdefault(r["id"], r)
    model, tok = load_model(args.model_path, device)
    cache = build_kr(model, tok, list(union.values()), args.layer, args.seed, cfg, device,
                     cache_path(Path(args.cache_dir), args.layer, args.seed, cfg))
    for name, reqs in experiments:
        idx = rows_for(cache, reqs)
        out = write_edit_artifact(
            Path(args.output_root) / name,
            name,
            modules=[neuraldb_module(args.layer, args.gamma)],
            tensors={"keys": cache["keys"][idx], "residuals": cache["residuals"][idx]},
            extra={"method": "neuraldb", "layer": args.layer, "gamma": args.gamma, "seed": args.seed,
                   "residual_config": asdict(cfg), "n_facts": len(reqs), "context_templates": cache["templates"]},
        )
        print(json.dumps({"artifact": str(out), "facts": len(reqs)}))


if __name__ == "__main__":
    main()
