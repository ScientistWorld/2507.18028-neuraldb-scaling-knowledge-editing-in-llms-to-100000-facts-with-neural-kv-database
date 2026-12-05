#!/usr/bin/env python3
"""Hardening job 3: whitened gate (query_proj) variant families, train-selected.

  wg_*: generic-text whitening   q' = (q - mu) U diag((lam + eps)^-1/2) U^T,
        lam/U from the centred WikiText-2 key covariance at layer l*.
  ww_*: within-subject whitening q' = (q - mu) (S_w + eps I)^-1/2, S_w the
        average covariance of each subject's key across its context templates
        (estimated on the 2,000 public 2k requests), so the cosine compares
        subject identity rather than surrounding context.
Keys are transformed the same way; cosine top-1 gate with threshold gamma.
Selection: train slice, weighted 0.4 x 2k + 0.6 x 10k composite.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import driver as D  # noqa: E402
import driver2 as D2  # noqa: E402
from data.edit_artifact import write_edit_artifact  # noqa: E402
from neuraldb import ResidualConfig, _MLPKeyCapture, ids, load_model, neuraldb_module, pad_batch  # noqa: E402
from run_linear_edit import key_stats  # noqa: E402
from run_neuraldb import build_kr, cache_path, rows_for  # noqa: E402

RES, CK, EXPS, DEVICE, log, ROOT = D.RES, D.CK, D.EXPS, D.DEVICE, D.log, D.ROOT


@torch.no_grad()
def per_template_keys(model, tok, subjects, layer, templates, batch_size=512) -> torch.Tensor:
    texts = [t.replace("{}", s) for s in subjects for t in templates]
    out = []
    cap = _MLPKeyCapture(model, layer)
    try:
        for s in range(0, len(texts), batch_size):
            chunk = [ids(tok, t) for t in texts[s : s + batch_size]]
            inp = pad_batch(chunk, tok.eos_token_id).to(DEVICE)
            model.transformer(input_ids=inp, use_cache=False)
            last = torch.tensor([len(c) - 1 for c in chunk], device=DEVICE)
            out.append(cap.value[torch.arange(len(chunk), device=DEVICE), last].float().cpu())
    finally:
        cap.remove()
    return torch.cat(out).view(len(subjects), len(templates), -1)


def inv_sqrt(cov: torch.Tensor, alpha: float) -> torch.Tensor:
    cov = cov.double().to(DEVICE)
    lam, U = torch.linalg.eigh((cov + cov.T) / 2)
    lam = lam.clamp_min(0)
    eps = alpha * lam.mean()
    return (U @ torch.diag((lam + eps).rsqrt()) @ U.T).float().cpu()


def main() -> None:
    sel = json.loads((RES / "selection.json").read_text())
    layer = sel["layer"]
    model, tok = load_model(ROOT / "data/downloads/distilgpt2", DEVICE)
    cfg = ResidualConfig()
    r = {exp: D.reqs(exp) for exp in EXPS}
    union = list({x["id"]: x for exp in EXPS for x in r[exp]}.values())
    base = build_kr(model, tok, union, layer, 0, cfg, DEVICE, cache_path(CK, layer, 0, cfg), log=log)
    stats = key_stats(model, tok, layer, D.TEXT, CK, DEVICE)
    mu = stats["mean"]
    sigma = stats["mom2"].double() - torch.outer(mu.double(), mu.double())
    ptk = per_template_keys(model, tok, [x["subject"] for x in r["counterfact_2k"]], layer, base["templates"])
    dev = ptk - ptk.mean(dim=1, keepdim=True)
    x = dev.reshape(-1, dev.shape[-1]).double().to(DEVICE)
    s_w = ((x.T @ x) / (dev.shape[0] * (dev.shape[1] - 1))).cpu()
    del x
    projs = {}
    for a in (0.1, 1.0):
        projs[f"wg_a{a}"] = inv_sqrt(sigma, a)
        projs[f"ww_a{a}"] = inv_sqrt(s_w, a)
    gout = CK / "variants3_grid"
    g_train, g_test = RES / "variants3_grid_train.json", RES / "variants3_grid_test.json"
    gammas = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
    if not g_train.is_file():
        if gout.exists():
            shutil.rmtree(gout)
        for exp in EXPS:
            idx = rows_for(base, r[exp])
            K, R = base["keys"][idx], base["residuals"][idx]
            for pname, P in projs.items():
                kp = (K - mu) @ P
                first = None
                for g in gammas:
                    module = neuraldb_module(layer, g)
                    module.update({"query_center": "center", "query_proj": "proj"})
                    out = gout / f"{pname}_g{g}"
                    if first is None:
                        write_edit_artifact(out / exp, exp, modules=[module],
                                            tensors={"keys": kp, "residuals": R, "center": mu, "proj": P},
                                            extra={"variant": pname})
                        first = out / exp / "tensors.safetensors"
                    else:
                        write_edit_artifact(out / exp, exp, modules=[module], link_tensors_from=first,
                                            extra={"variant": pname})
        D.evaluate("train", gout, g_train)
    D.evaluate("test", gout, g_test)
    gt = json.loads(g_train.read_text())
    names = list(gt["experiments"]["counterfact_2k"]["results"])
    choice = {}
    for fam, prefix in (("better_whiten_generic", "wg_"), ("better_whiten_within", "ww_")):
        cands = [n for n in names if n.startswith(prefix)]
        choice[fam] = max(cands, key=lambda n: D2.train_score(gt, n))
    info = {fam: {"config": c, "train_score": D2.train_score(gt, c)} for fam, c in choice.items()}
    (RES / "variants3_choice.json").write_text(json.dumps(info, indent=2) + "\n")
    log(f"chosen: {info}")
    vout = CK / "variant_outputs"
    for fam, c in choice.items():
        D.link_method(gout / c, vout / fam)
    for f in ("variants_test.json", "variants_train.json"):
        (RES / f).unlink(missing_ok=True)
    D.evaluate("test", vout, RES / "variants_test.json")
    D.evaluate("train", vout, RES / "variants_train.json")
    log("job 3 done")


if __name__ == "__main__":
    main()
