#!/usr/bin/env python3
"""Linear locate-and-edit baselines on the same keys/residuals as NeuralDB.

The paper (Sec. 3) writes MEMIT and AlphaEdit as closed-form linear updates of
one FFN output matrix W (here ``transformer.h[l].mlp.c_proj.weight``, Conv1D
layout [d_ff, d_model], y = k @ W):

  MEMIT     (Eq. 8):  Delta = (lambda * C0 + K1^T K1)^-1 K1^T R1
  AlphaEdit (Eq. 10): Delta = (P K1^T K1 + L2 * I)^-1 P K1^T R1,
                      P = projector on the null space of C0 (eigvals < tau)

with K1 [m, d_ff] the fact keys, R1 [m, d_model] the learned residuals and
C0 = E[k k^T] over generic text (WikiText-2 here; Wikipedia in the paper).
Hyper-parameters follow the GPT-2 XL settings of the MEMIT/AlphaEdit code:
lambda = 20000, L2 = 10, tau = 2e-2.  Single-layer editing, as in the
paper's Sec. 3 analysis.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "method"))

from data.edit_artifact import load_requests, write_edit_artifact  # noqa: E402
from neuraldb import compute_key_stats, load_model  # noqa: E402


def key_stats(model, tok, layer: int, text: Path, cache_dir: Path, device) -> dict:
    path = cache_dir / f"keystats_L{layer}.pt"
    if path.is_file():
        return torch.load(path, map_location="cpu", weights_only=False)
    stats = compute_key_stats(model, tok, text, layer, device)
    cache_dir.mkdir(parents=True, exist_ok=True)
    torch.save(stats, path)
    return stats


def linear_delta(method: str, K1: torch.Tensor, R1: torch.Tensor, C0: torch.Tensor, lam: float, l2: float,
                 tau: float, device) -> tuple[torch.Tensor, dict]:
    K = K1.double().to(device)
    R = R1.double().to(device)
    C = C0.double().to(device)
    KtK = K.T @ K
    info: dict = {}
    if method == "memit":
        delta = torch.linalg.solve(lam * C + KtK, K.T @ R)
    elif method == "alphaedit":
        evals, evecs = torch.linalg.eigh(C)
        null = evecs[:, evals < tau]
        info["null_space_dim"] = int(null.shape[1])
        info["eig_min_median_max"] = [float(evals.min()), float(evals.median()), float(evals.max())]
        P = null @ null.T
        eye = torch.eye(C.shape[0], dtype=C.dtype, device=device)
        delta = torch.linalg.solve(P @ KtK + l2 * eye, P @ K.T @ R)
    else:
        raise ValueError(method)
    fit = (K @ delta - R).norm() / R.norm().clamp_min(1e-12)
    info["relative_fit_error"] = float(fit)
    return delta.float().cpu(), info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["memit", "alphaedit"], required=True)
    ap.add_argument("--kr-cache", required=True, help="checkpoint written by method/run_neuraldb.py")
    ap.add_argument("--experiment", action="append", required=True, help="name=path/to/requests.json")
    ap.add_argument("--output-root", required=True)
    ap.add_argument("--model-path", default=str(ROOT / "data/downloads/distilgpt2"))
    ap.add_argument("--text", default=str(ROOT / "data/downloads/wikitext-2-raw/wiki.train.raw"))
    ap.add_argument("--cache-dir", default=str(ROOT / "checkpoints"))
    ap.add_argument("--mom2-weight", type=float, default=20000.0)
    ap.add_argument("--l2", type=float, default=10.0)
    ap.add_argument("--nullspace-threshold", type=float, default=2e-2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    device = torch.device(args.device)
    cache = torch.load(args.kr_cache, map_location="cpu", weights_only=False)
    layer = int(cache["layer"])
    model, tok = load_model(args.model_path, device)
    stats = key_stats(model, tok, layer, Path(args.text), Path(args.cache_dir), device)
    name = f"transformer.h.{layer}.mlp.c_proj.weight"
    W = dict(model.named_parameters())[name].detach().float().cpu()
    index = {rid: i for i, rid in enumerate(cache["ids"])}
    for spec in args.experiment:
        exp, path = spec.split("=", 1)
        reqs = load_requests(path)
        if args.limit:
            reqs = reqs[: args.limit]
        idx = torch.tensor([index[r["id"]] for r in reqs], dtype=torch.long)
        delta, info = linear_delta(args.method, cache["keys"][idx], cache["residuals"][idx], stats["mom2"],
                                   args.mom2_weight, args.l2, args.nullspace_threshold, device)
        info.update({"method": args.method, "layer": layer, "n_facts": len(reqs), "mom2_weight": args.mom2_weight,
                     "l2": args.l2, "nullspace_threshold": args.nullspace_threshold,
                     "delta_rel_norm": float(delta.norm() / W.norm())})
        out = write_edit_artifact(Path(args.output_root) / exp, exp, parameter_overrides={name: W + delta}, extra=info)
        print(json.dumps({"artifact": str(out), **info}))


if __name__ == "__main__":
    main()
