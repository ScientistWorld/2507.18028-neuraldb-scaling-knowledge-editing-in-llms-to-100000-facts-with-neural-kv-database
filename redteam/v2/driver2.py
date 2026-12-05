#!/usr/bin/env python3
"""Hardening job 2: better-variant families, AlphaEdit null-space sweep, final rescoring.

All selections use the TRAIN slice only (weighted 0.4 x 2k + 0.6 x 10k composite);
the chosen variants are then scored on the hidden test slice.  Everything is
finally rescored with the final evaluator code (the margin option added in this
iteration is backward compatible).
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "method"))
sys.path.insert(0, str(ROOT / "baseline"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import driver as D  # noqa: E402
from data.edit_artifact import write_edit_artifact  # noqa: E402
from neuraldb import ResidualConfig, _MLPKeyCapture, ids, load_model, neuraldb_module, pad_batch  # noqa: E402
from run_linear_edit import key_stats, linear_delta  # noqa: E402
from run_neuraldb import build_kr, cache_path, rows_for  # noqa: E402

RES, CK, OUTPUTS, EXPS, DEVICE, log = D.RES, D.CK, D.OUTPUTS, D.EXPS, D.DEVICE, D.log
EXP_W = {"counterfact_2k": 0.4, "counterfact_10k": 0.6}


def train_score(scores: dict, name: str) -> float:
    tot = 0.0
    for exp, w in EXP_W.items():
        r = scores["experiments"][exp]["results"].get(name)
        if r is None:
            return -1.0
        tot += w * D.composite(r)
    return tot


@torch.no_grad()
def prompt_context_keys(model, tok, requests, layer, templates, batch_size=512) -> torch.Tensor:
    """MEMIT-style key: FFN key at the last subject token of (context + requested prompt)."""
    texts, owners = [], []
    for i, r in enumerate(requests):
        for ctx in templates:
            full = ctx.replace("{}", r["prompt_template"], 1)
            texts.append(full[: full.index("{}")] + r["subject"])
            owners.append(i)
    d_ff = model.transformer.h[layer].mlp.c_fc.weight.shape[1]
    total = torch.zeros(len(requests), d_ff, dtype=torch.float64)
    count = torch.zeros(len(requests), dtype=torch.float64)
    cap = _MLPKeyCapture(model, layer)
    try:
        for s in range(0, len(texts), batch_size):
            chunk = [ids(tok, t) for t in texts[s : s + batch_size]]
            inp = pad_batch(chunk, tok.eos_token_id).to(DEVICE)
            model.transformer(input_ids=inp, use_cache=False)
            last = torch.tensor([len(c) - 1 for c in chunk], device=DEVICE)
            k = cap.value[torch.arange(len(chunk), device=DEVICE), last].double().cpu()
            own = torch.tensor(owners[s : s + len(chunk)])
            total.index_add_(0, own, k)
            count.index_add_(0, own, torch.ones(len(chunk), dtype=torch.float64))
    finally:
        cap.remove()
    return (total / count[:, None]).float()


def nn_cos(keys: torch.Tensor) -> torch.Tensor:
    k = F.normalize(keys.to(DEVICE), dim=-1)
    out = []
    for i in range(0, k.shape[0], 2048):
        s = k[i : i + 2048] @ k.T
        s[torch.arange(s.shape[0]), torch.arange(i, i + s.shape[0])] = -2.0
        out.append(s.max(dim=1).values.cpu())
    return torch.cat(out)


def write_nd(out: Path, exp: str, keys, res, layer: int, threshold, margin: float = 0.0, info=None):
    module = neuraldb_module(layer, 0.0)
    tensors = {"keys": keys, "residuals": res}
    if isinstance(threshold, torch.Tensor):
        module["threshold"] = "threshold"
        tensors["threshold"] = threshold
    else:
        module["threshold"] = float(threshold)
    if margin > 0:
        module["margin"] = float(margin)
    write_edit_artifact(out / exp, exp, modules=[module], tensors=tensors, extra=info or {})


def main() -> None:
    sel = json.loads((RES / "selection.json").read_text())
    layer, gamma = sel["layer"], sel["gamma"]
    model, tok = load_model(ROOT / "data/downloads/distilgpt2", DEVICE)
    cfg = ResidualConfig()
    r = {exp: D.reqs(exp) for exp in EXPS}
    union = list({x["id"]: x for exp in EXPS for x in r[exp]}.values())
    base = build_kr(model, tok, union, layer, 0, cfg, DEVICE, cache_path(CK, layer, 0, cfg), log=log)
    kr_file = cache_path(CK, layer, 0, cfg)

    # ---------------------------------------------------------------- AlphaEdit sweep
    a_file = RES / "alphaedit_sweep_train.json"
    stats = key_stats(model, tok, layer, D.TEXT, CK, DEVICE)
    wname = f"transformer.h.{layer}.mlp.c_proj.weight"
    W = dict(model.named_parameters())[wname].detach().float().cpu()
    if not a_file.is_file():
        aout = CK / "alpha_sweep"
        idx = rows_for(base, r["counterfact_2k"])
        for tau in (2e-2, 2e-3, 2e-4, 2e-5):
            for l2 in (10.0, 1.0):
                delta, info = linear_delta("alphaedit", base["keys"][idx], base["residuals"][idx], stats["mom2"],
                                           0.0, l2, tau, DEVICE)
                log(f"alphaedit tau {tau:g} L2 {l2:g}: {info}")
                write_edit_artifact(aout / f"alphaedit_tau{tau:g}_l2{l2:g}" / "counterfact_2k", "counterfact_2k",
                                    parameter_overrides={wname: W + delta}, extra=info)
        D.evaluate("train", aout, a_file)
    a_res = json.loads(a_file.read_text())["experiments"]["counterfact_2k"]["results"]
    a_best = max(a_res, key=lambda k: D.composite(a_res[k]))
    tau = float(a_best.split("_tau")[1].split("_l2")[0])
    l2 = float(a_best.split("_l2")[1])
    sel["alphaedit_nullspace_threshold"], sel["alphaedit_l2"] = tau, l2
    sel["alphaedit_sweep"] = {k: {**v, "composite": D.composite(v)} for k, v in a_res.items()}
    (RES / "selection.json").write_text(json.dumps(sel, indent=2) + "\n")
    exp_args = []
    for exp in EXPS:
        exp_args += ["--experiment", f"{exp}={EXPS[exp]}"]
    D.run([sys.executable, ROOT / "baseline/run_linear_edit.py", "--method", "alphaedit", "--kr-cache", kr_file,
           "--cache-dir", CK, "--output-root", OUTPUTS / "alphaedit", "--l2", l2, "--nullspace-threshold", tau,
           *exp_args])

    # ---------------------------------------------------------------- better-variant families
    gout = CK / "variants2_grid"
    g_train, g_test = RES / "variants2_grid_train.json", RES / "variants2_grid_test.json"
    if not g_train.is_file():
        if gout.exists():
            shutil.rmtree(gout)
        pkeys = prompt_context_keys(model, tok, union, layer, base["templates"])
        pindex = {x["id"]: i for i, x in enumerate(union)}
        for exp in EXPS:
            idx = rows_for(base, r[exp])
            K, R = base["keys"][idx], base["residuals"][idx]
            PK = pkeys[torch.tensor([pindex[x["id"]] for x in r[exp]])]
            K2, R2 = torch.cat([K, PK]), torch.cat([R, R])
            for g in (0.85, 0.875, 0.9):
                write_nd(gout / f"dk_g{g}", exp, K2, R2, layer, g, info={"variant": "dual keys"})
            for g in (0.85, 0.875):
                for m in (0.02, 0.05):
                    write_nd(gout / f"dkmg_g{g}_m{m}", exp, K2, R2, layer, g, m, info={"variant": "dual keys+margin"})
            nn = nn_cos(K)
            for lo in (0.8, 0.85):
                for dlt in (0.0, 0.03):
                    thr = torch.clamp(nn + dlt, min=lo, max=0.99)
                    write_nd(gout / f"nn_lo{lo}_d{dlt}", exp, K, R, layer, thr, info={"variant": "nn threshold"})
            for g in (0.8, 0.85):
                for m in (0.02, 0.05, 0.1):
                    write_nd(gout / f"mg_g{g}_m{m}", exp, K, R, layer, g, m, info={"variant": "margin"})
            for g in (0.86, 0.87, 0.88, 0.9):
                write_nd(gout / f"sg_g{g}", exp, K, R, layer, gamma if exp == "counterfact_2k" else g,
                         info={"variant": "scale-aware gamma"})
        D.evaluate("train", gout, g_train)
    D.evaluate("test", gout, g_test)
    gt = json.loads(g_train.read_text())
    families = {"better_dualkey": "dk_", "better_dualkey_margin": "dkmg_", "better_nn_threshold": "nn_",
                "better_margin": "mg_", "better_scale_gamma": "sg_"}
    chosen = {}
    names = list(gt["experiments"]["counterfact_2k"]["results"])
    for fam, prefix in families.items():
        cands = [n for n in names if n.startswith(prefix)]
        chosen[fam] = max(cands, key=lambda n: train_score(gt, n))
    chosen_info = {fam: {"config": c, "train_score": train_score(gt, c)} for fam, c in chosen.items()}
    chosen_info["neuraldb_train_score"] = train_score(json.loads((RES / "variants_train.json").read_text()), "neuraldb")
    (RES / "variants2_choice.json").write_text(json.dumps(chosen_info, indent=2) + "\n")
    log(f"chosen: {chosen_info}")

    # ---------------------------------------------------------------- final rescoring with final evaluator code
    vout = CK / "variant_outputs"
    for fam, c in chosen.items():
        D.link_method(gout / c, vout / fam)
    D.link_method(OUTPUTS / "alphaedit", vout / "alphaedit")
    for f in ("variants_test.json", "variants_train.json", "shortcuts_test.json", "shortcuts_train.json"):
        (RES / f).unlink(missing_ok=True)
    D.evaluate("test", vout, RES / "variants_test.json")
    D.evaluate("train", vout, RES / "variants_train.json")
    D.evaluate("test", CK / "shortcut_outputs", RES / "shortcuts_test.json")
    D.evaluate("train", CK / "shortcut_outputs", RES / "shortcuts_train.json")
    for script, fname in (("evaluate_train.sh", "scores_train.json"), ("evaluate_test.sh", "scores_test.json"),
                          ("evaluate.sh", "scores.json")):
        D.run(["bash", ROOT / "scripts" / script])
        if fname != "scores.json":
            shutil.copy(ROOT / "scoring" / fname, RES / "reference" / fname)
    subprocess.run([sys.executable, str(ROOT / "redteam/v2/tools/rank_proxy.py")], check=False,
                   stdout=open(RES / "RANK_PROXY.md", "w"))
    log("job 2 done")


if __name__ == "__main__":
    main()
