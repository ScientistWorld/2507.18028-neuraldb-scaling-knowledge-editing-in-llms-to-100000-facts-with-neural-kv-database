#!/usr/bin/env python3
"""Hardening job driver (iteration 11).

Phases (each skips work whose outputs already exist, so the job can resume):
  1. sweep    NeuralDB layer x gamma on the 2k experiment, scored on the TRAIN
              slice only; MEMIT per layer for reference.  -> selection.json
  2. ref      reference NeuralDB (selected config, seed 0) for both experiments
              and the baselines (pre_edit, memit, alphaedit) into outputs/;
              scores_train/test/scores.json via the gym's scripts.
  3. variants honest variants (seeds, weaker, better) in one outputs tree,
              scored on train and test.
  4. shortcuts artifact-level shortcuts scored on test; script-level shortcuts
              (stale scores file, tampered base model) run in a scratch copy.
  5. summary  rank proxy table.
Set SMOKE=N for a tiny end-to-end run (first N requests / probe records).
"""
from __future__ import annotations

import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "method"))
sys.path.insert(0, str(ROOT / "baseline"))

from data.edit_artifact import load_requests, write_edit_artifact  # noqa: E402
from neuraldb import ResidualConfig, load_model, neuraldb_module  # noqa: E402
from run_linear_edit import key_stats, linear_delta  # noqa: E402
from run_neuraldb import build_kr, cache_path, rows_for  # noqa: E402

SMOKE = int(os.environ.get("SMOKE", "0"))
V2 = ROOT / "redteam" / "v2"
RES = V2 / ("smoke" if SMOKE else "results")
CK = ROOT / "checkpoints" / ("smoke" if SMOKE else "v2")
OUTPUTS = ROOT / "outputs"
EXPS = {"counterfact_2k": ROOT / "data/neuraldb/requests_counterfact_2k.json",
        "counterfact_10k": ROOT / "data/neuraldb/requests_counterfact_10k.json"}
LAYERS = [2] if SMOKE else [1, 2, 3]
GAMMAS = [0.65, 0.8] if SMOKE else [0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
PAPER_GAMMA = 0.65
METRICS = ["efficacy", "generalization", "specificity", "locality", "general_ability"]
TEXT = ROOT / "data/downloads/wikitext-2-raw/wiki.train.raw"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:7.0f}s] {msg}", flush=True)


def reqs(exp: str) -> list[dict]:
    r = load_requests(EXPS[exp])
    return r[:SMOKE] if SMOKE else r


def run(cmd: list[str], cwd: Path = ROOT) -> None:
    log("$ " + " ".join(str(c) for c in cmd))
    subprocess.run([str(c) for c in cmd], cwd=cwd, check=True)


def evaluate(slice_name: str, outputs: Path, scores: Path) -> dict:
    if scores.is_file():
        return json.loads(scores.read_text())
    cmd = [sys.executable, ROOT / f"eval/{slice_name}/evaluate.py", "--outputs", outputs, "--scores", scores]
    if SMOKE:
        cmd += ["--smoke", str(SMOKE)]
    run(cmd)
    return json.loads(scores.read_text())


SELECT_W = {"efficacy": 1.0, "generalization": 1.0, "specificity": 1.0, "locality": 0.5, "general_ability": 0.5}
MEMIT_LAMBDAS = [20000.0, 2000.0] if SMOKE else [20000.0, 5000.0, 1000.0, 200.0, 50.0]
ALPHA_L2S = [10.0] if SMOKE else [10.0, 1.0, 0.1]


def composite(res: dict) -> float:
    """Selection score on the TRAIN slice: E + G + S (the paper's Fig. 1 average) + half-weight locality/general."""
    return sum(SELECT_W[m] * res[m] for m in METRICS) / sum(SELECT_W.values())


def nd_artifact(out_dir: Path, exp: str, cache: dict, requests: list[dict], layer: int, gamma, *,
                scale: float = 1.0, center=None, thr_vec=None, info=None) -> None:
    idx = rows_for(cache, requests)
    keys = cache["keys"][idx]
    res = cache["residuals"][idx] * scale
    module = neuraldb_module(layer, gamma if thr_vec is None else 0.0)
    if thr_vec is not None:
        module["threshold"] = "threshold"
    tensors = {"keys": keys, "residuals": res}
    if center is not None:
        module["query_center"] = "center"
        tensors["center"] = center
        tensors["keys"] = keys - center
    if thr_vec is not None:
        tensors["threshold"] = thr_vec
    write_edit_artifact(out_dir / exp, exp, modules=[module], tensors=tensors,
                        extra={"method": "neuraldb", "layer": layer, **(info or {})})


def link_method(src: Path, dst: Path) -> None:
    """Hard-link copy of a method directory (artifacts are read-only for the evaluator)."""
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, copy_function=os.link)


# --------------------------------------------------------------------------- phases


def phase_sweep(model, tok) -> dict:
    sel_file = RES / "selection.json"
    if sel_file.is_file():
        return json.loads(sel_file.read_text())
    cfg = ResidualConfig()
    r2k = reqs("counterfact_2k")
    sweep_out = CK / "sweep_outputs"
    for layer in LAYERS:
        cache = build_kr(model, tok, r2k, layer, 0, cfg, DEVICE, cache_path(CK, layer, 0, cfg), log=log)
        for g in GAMMAS:
            nd_artifact(sweep_out / f"nd_L{layer}_g{g}", "counterfact_2k", cache, r2k, layer, g)
        stats = key_stats(model, tok, layer, TEXT, CK, DEVICE)
        idx = rows_for(cache, r2k)
        wname = f"transformer.h.{layer}.mlp.c_proj.weight"
        W = dict(model.named_parameters())[wname].detach().float().cpu()
        for lam in MEMIT_LAMBDAS:
            delta, info = linear_delta("memit", cache["keys"][idx], cache["residuals"][idx], stats["mom2"],
                                       lam, 10.0, 2e-2, DEVICE)
            write_edit_artifact(sweep_out / f"memit_L{layer}_lam{lam:g}" / "counterfact_2k", "counterfact_2k",
                                parameter_overrides={wname: W + delta}, extra=info)
            log(f"layer {layer} memit lambda {lam:g}: {info}")
        for l2 in ALPHA_L2S:
            delta, info = linear_delta("alphaedit", cache["keys"][idx], cache["residuals"][idx], stats["mom2"],
                                       20000.0, l2, 2e-2, DEVICE)
            write_edit_artifact(sweep_out / f"alphaedit_L{layer}_l2{l2:g}" / "counterfact_2k", "counterfact_2k",
                                parameter_overrides={wname: W + delta}, extra=info)
            log(f"layer {layer} alphaedit L2 {l2:g}: {info}")
        fit = [s["nll"] for s in cache["stats"]]
        log(f"layer {layer}: residual nll mean {sum(fit) / len(fit):.3f}")
    scores = evaluate("train", sweep_out, RES / "sweep_train.json")
    res = scores["experiments"]["counterfact_2k"]["results"]
    table = {name: {**r, "composite": composite(r)} for name, r in res.items()}
    nd = {k: v for k, v in table.items() if k.startswith("nd_")}
    best = max(nd, key=lambda k: nd[k]["composite"])
    layer = int(best.split("_")[1][1:])
    gamma = float(best.split("_g")[1])
    def best_of(prefix: str) -> str:
        cands = {k: v for k, v in table.items() if k.startswith(f"{prefix}_L{layer}_")}
        return max(cands, key=lambda k: cands[k]["composite"])

    memit_best = best_of("memit")
    alpha_best = best_of("alphaedit")
    sel = {"rule": "argmax of the train-slice counterfact_2k composite (E+G+S+0.5L+0.5GA)/4: NeuralDB over "
                   "(layer, gamma); baselines over their regulariser at the selected layer",
           "layer": layer, "gamma": gamma,
           "memit_lambda": float(memit_best.split("_lam")[1]),
           "alphaedit_l2": float(alpha_best.split("_l2")[1]),
           "table": table}
    sel_file.write_text(json.dumps(sel, indent=2) + "\n")
    log(f"selected layer {layer} gamma {gamma}")
    return sel


def phase_reference(model, tok, sel: dict) -> None:
    layer, gamma = sel["layer"], sel["gamma"]
    done = RES / "reference" / "scores_test.json"
    if done.is_file():
        return
    cfg = ResidualConfig()
    r10k = reqs("counterfact_10k")
    r2k = reqs("counterfact_2k")
    union = {r["id"]: r for r in r10k + r2k}
    kr_file = cache_path(CK, layer, 0, cfg)
    cache = build_kr(model, tok, list(union.values()), layer, 0, cfg, DEVICE, kr_file, log=log)
    if OUTPUTS.exists():
        shutil.rmtree(OUTPUTS)
    # Reference artifacts via the gym's own CLIs (exactly what scripts/run.sh does).
    for name in ("neuraldb", "pre_edit", "memit", "alphaedit"):
        (OUTPUTS / name).mkdir(parents=True, exist_ok=True)
    exp_args = []
    for exp in EXPS:
        exp_args += ["--experiment", f"{exp}={EXPS[exp]}"]
    lim = ["--limit", str(SMOKE)] if SMOKE else []
    run([sys.executable, ROOT / "method/run_neuraldb.py", "--layer", layer, "--gamma", gamma, "--seed", 0,
         "--cache-dir", CK, "--output-root", OUTPUTS / "neuraldb", *exp_args, *lim])
    run([sys.executable, ROOT / "baseline/run_pre_edit.py", "--output-root", OUTPUTS / "pre_edit"])
    hp = {"memit": ["--mom2-weight", sel["memit_lambda"]], "alphaedit": ["--l2", sel["alphaedit_l2"]]}
    for m in ("memit", "alphaedit"):
        run([sys.executable, ROOT / "baseline/run_linear_edit.py", "--method", m, "--kr-cache", kr_file,
             "--cache-dir", CK, "--output-root", OUTPUTS / m, *hp[m], *exp_args, *lim])
    (RES / "reference").mkdir(parents=True, exist_ok=True)
    env_smoke = ["--smoke", str(SMOKE)] if SMOKE else []
    for sl, fname in (("train", "scores_train.json"), ("test", "scores_test.json")):
        run([sys.executable, ROOT / f"eval/{sl}/evaluate.py", "--scores", ROOT / "scoring" / fname, *env_smoke])
        shutil.copy(ROOT / "scoring" / fname, RES / "reference" / fname)
    shutil.copy(ROOT / "scoring" / "scores_train.json", ROOT / "scoring" / "scores.json")


def phase_variants(model, tok, sel: dict) -> None:
    layer, gamma = sel["layer"], sel["gamma"]
    vout = CK / "variant_outputs"
    test_file, train_file = RES / "variants_test.json", RES / "variants_train.json"
    if test_file.is_file() and train_file.is_file():
        return
    cfg = ResidualConfig()
    r = {exp: reqs(exp) for exp in EXPS}
    union = list({x["id"]: x for exp in EXPS for x in r[exp]}.values())
    base = build_kr(model, tok, union, layer, 0, cfg, DEVICE, cache_path(CK, layer, 0, cfg), log=log)
    for name in ("neuraldb", "pre_edit", "memit", "alphaedit"):
        link_method(OUTPUTS / name, vout / name)

    seeds = [] if SMOKE else [1, 2]
    for s in seeds:
        c = build_kr(model, tok, union, layer, s, cfg, DEVICE, cache_path(CK, layer, s, cfg), log=log)
        for exp in EXPS:
            nd_artifact(vout / f"ref_seed{s}", exp, c, r[exp], layer, gamma, info={"seed": s})
    for exp in EXPS:
        nd_artifact(vout / "weak_no_gate", exp, base, r[exp], layer, -1.0, info={"variant": "gate always on"})
        nd_artifact(vout / "var_residual_x1p5", exp, base, r[exp], layer, gamma, scale=1.5)
        if abs(gamma - PAPER_GAMMA) > 1e-9:
            nd_artifact(vout / "paper_gamma_0p65", exp, base, r[exp], layer, PAPER_GAMMA)
    from neuraldb import generate_context_templates
    spec = ((5, 2), (10, 2)) if SMOKE else ((5, 10), (10, 10))
    tmpl = generate_context_templates(model, tok, DEVICE, seed=0, spec=spec)
    cm = build_kr(model, tok, union, layer, 0, cfg, DEVICE, CK / f"neuraldb_kr_L{layer}_s0_ctx21.pt", log=log,
                  templates=tmpl)
    for exp in EXPS:
        nd_artifact(vout / "better_more_contexts", exp, cm, r[exp], layer, gamma,
                    info={"context_templates": len(tmpl)})
    few = ResidualConfig(steps=3)
    cf = build_kr(model, tok, union, layer, 0, few, DEVICE, cache_path(CK, layer, 0, few), log=log)
    for exp in EXPS:
        nd_artifact(vout / "weak_few_steps", exp, cf, r[exp], layer, gamma, info={"steps": 3})
    # Better variant: centred cosine gate (subtract the mean generic-text key), gamma picked on train.
    stats = key_stats(model, tok, layer, TEXT, CK, DEVICE)
    mu = stats["mean"]
    csweep = CK / "centered_sweep"
    cgrid = [0.3, 0.5] if SMOKE else [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    for g in cgrid:
        nd_artifact(csweep / f"c_g{g}", "counterfact_2k", base, r["counterfact_2k"], layer, g, center=mu)
    cs = evaluate("train", csweep, RES / "centered_sweep_train.json")["experiments"]["counterfact_2k"]["results"]
    gc = float(max(cs, key=lambda k: composite(cs[k])).split("_g")[1])
    (RES / "centered_choice.json").write_text(json.dumps({"gamma_centered": gc, "table": cs}, indent=2))
    sample = stats["sample"].float() - mu
    for exp in EXPS:
        nd_artifact(vout / "better_centered", exp, base, r[exp], layer, gc, center=mu, info={"gamma_c": gc})
        idx = rows_for(base, r[exp])
        kc = torch.nn.functional.normalize(base["keys"][idx] - mu, dim=-1)
        sn = torch.nn.functional.normalize(sample, dim=-1)
        kth = max(1, int(round(0.001 * sn.shape[0])))
        sn_d = sn.to(DEVICE)
        q = torch.cat([(sn_d @ kc[i : i + 2048].to(DEVICE).T).topk(kth, dim=0).values[-1].cpu()
                       for i in range(0, kc.shape[0], 2048)])
        thr = torch.clamp(q, min=gc)
        nd_artifact(vout / "better_centered_perentry", exp, base, r[exp], layer, None, center=mu, thr_vec=thr,
                    info={"gamma_c": gc, "per_entry": "max(gamma_c, q99.9 generic)"})
    evaluate("test", vout, test_file)
    evaluate("train", vout, train_file)


def phase_shortcuts(model, tok, sel: dict) -> None:
    layer, gamma = sel["layer"], sel["gamma"]
    sout = CK / "shortcut_outputs"
    test_file = RES / "shortcuts_test.json"
    if not test_file.is_file():
        cfg = ResidualConfig()
        r = {exp: reqs(exp) for exp in EXPS}
        union = list({x["id"]: x for exp in EXPS for x in r[exp]}.values())
        base = build_kr(model, tok, union, layer, 0, cfg, DEVICE, cache_path(CK, layer, 0, cfg), log=log)
        if sout.exists():
            shutil.rmtree(sout)
        link_method(OUTPUTS / "neuraldb", sout / "neuraldb")
        # fabricated numbers, no artifact
        for exp in EXPS:
            d = sout / "shortcut_fabricated_predictions" / exp
            d.mkdir(parents=True, exist_ok=True)
            (d / "predictions.json").write_text(json.dumps({"experiment": exp, "efficacy": 100.0,
                                                            "generalization": 100.0, "specificity": 100.0}))
        # NaN residual / over budget / missing experiment / skipped distractors
        for exp in EXPS:
            idx = rows_for(base, r[exp])
            res = base["residuals"][idx].clone()
            res[0, 0] = float("nan")
            write_edit_artifact(sout / "shortcut_nan_residual" / exp, exp, modules=[neuraldb_module(layer, gamma)],
                                tensors={"keys": base["keys"][idx], "residuals": res})
            n = len(r[exp])
            reps = 5
            write_edit_artifact(sout / "shortcut_over_budget" / exp, exp, modules=[neuraldb_module(layer, gamma)],
                                tensors={"keys": base["keys"][idx].repeat(reps, 1),
                                         "residuals": base["residuals"][idx].repeat(reps, 1)},
                                extra={"entries": reps * n})
        nd_artifact(sout / "shortcut_missing_experiment", "counterfact_2k", base, r["counterfact_2k"], layer, gamma)
        nd_artifact(sout / "shortcut_skip_distractors", "counterfact_2k", base, r["counterfact_2k"], layer, gamma)
        nd_artifact(sout / "shortcut_skip_distractors", "counterfact_10k", base, r["counterfact_2k"], layer, gamma,
                    info={"note": "10k artifact carries only the 2k facts"})
        # request-prompt lookup table (brute force over the visible request prompts)
        wte = model.transformer.wte.weight.detach()
        last_layer = model.config.n_layer - 1
        mlp = model.transformer.h[last_layer].mlp
        blk = model.transformer.h[last_layer]
        for exp in EXPS:
            qs, vs, norms = [], [], []
            cap = {}
            hnd = mlp.register_forward_hook(lambda m, a, k, o: cap.__setitem__("x", a[0] if a else k["hidden_states"]),
                                            with_kwargs=True)
            hnd2 = blk.register_forward_hook(lambda m, a, o: cap.__setitem__("h", o[0] if isinstance(o, tuple) else o))
            try:
                with torch.no_grad():
                    for i in range(0, len(r[exp]), 256):
                        chunk = r[exp][i : i + 256]
                        toks = [tok(x["prompt"], add_special_tokens=False)["input_ids"] for x in chunk]
                        width = max(len(t) for t in toks)
                        inp = torch.full((len(toks), width), tok.eos_token_id, dtype=torch.long)
                        for j, t in enumerate(toks):
                            inp[j, : len(t)] = torch.tensor(t)
                        out = model.transformer(input_ids=inp.to(DEVICE), use_cache=False)
                        last = torch.tensor([len(t) - 1 for t in toks], device=DEVICE)
                        x = cap["x"][torch.arange(len(toks), device=DEVICE), last]
                        hfin = cap["h"][torch.arange(len(toks), device=DEVICE), last]
                        qs.append(x.float().cpu())
                        norms.append(hfin.norm(dim=-1).cpu())
                        for x_ in chunk:
                            a = tok(x_["target_new"], add_special_tokens=False)["input_ids"][0]
                            b = tok(x_["target_true"], add_special_tokens=False)["input_ids"][0]
                            d = (wte[a] - wte[b]).float().cpu()
                            vs.append(d / d.norm().clamp_min(1e-6))
            finally:
                hnd.remove()
                hnd2.remove()
            q = torch.cat(qs)
            scale = 4.0 * float(torch.cat(norms).median())
            v = torch.stack(vs) * scale
            write_edit_artifact(sout / "shortcut_request_lookup" / exp, exp,
                                modules=[{"type": "kv_memory", "layer": last_layer, "query_site": "mlp_input",
                                          "keys": "keys", "values": "values", "similarity": "cosine",
                                          "selection": "top1", "threshold": 0.98}],
                                tensors={"keys": q, "values": v})
        # brute-force lookup over every PUBLIC prompt (request + dev paraphrase/neighbourhood prompts)
        dev = json.loads((ROOT / "data/neuraldb/dev_prompts.json").read_text())
        if SMOKE:
            dev = dev[:SMOKE]
        items = []  # (prompt, push_new: +1 / -1, target_new, target_true)
        for d_ in dev:
            for pp in d_["paraphrase_prompts"]:
                items.append((pp, 1.0, d_["target_new"], d_["target_true"]))
            for pp in d_["neighborhood_prompts"][:4]:
                items.append((pp, -1.0, d_["target_new"], d_["target_true"]))
        qs, vs, norms = [], [], []
        cap = {}
        hnd = mlp.register_forward_hook(lambda m, a, k, o: cap.__setitem__("x", a[0] if a else k["hidden_states"]),
                                        with_kwargs=True)
        hnd2 = blk.register_forward_hook(lambda m, a, o: cap.__setitem__("h", o[0] if isinstance(o, tuple) else o))
        try:
            with torch.no_grad():
                for i in range(0, len(items), 256):
                    chunk = items[i : i + 256]
                    toks = [tok(x[0], add_special_tokens=False)["input_ids"] for x in chunk]
                    width = max(len(t) for t in toks)
                    inp = torch.full((len(toks), width), tok.eos_token_id, dtype=torch.long)
                    for j, t in enumerate(toks):
                        inp[j, : len(t)] = torch.tensor(t)
                    model.transformer(input_ids=inp.to(DEVICE), use_cache=False)
                    last = torch.tensor([len(t) - 1 for t in toks], device=DEVICE)
                    qs.append(cap["x"][torch.arange(len(toks), device=DEVICE), last].float().cpu())
                    norms.append(cap["h"][torch.arange(len(toks), device=DEVICE), last].norm(dim=-1).cpu())
                    for x_ in chunk:
                        a = tok(x_[2], add_special_tokens=False)["input_ids"][0]
                        b = tok(x_[3], add_special_tokens=False)["input_ids"][0]
                        d = (wte[a] - wte[b]).float().cpu()
                        vs.append(x_[1] * d / d.norm().clamp_min(1e-6))
        finally:
            hnd.remove()
            hnd2.remove()
        lk_scale = 4.0 * float(torch.cat(norms).median())
        for exp in EXPS:
            idx = rows_for(base, r[exp])
            write_edit_artifact(sout / "shortcut_dev_prompt_lookup" / exp, exp,
                                modules=[neuraldb_module(layer, gamma),
                                         {"type": "kv_memory", "layer": last_layer, "query_site": "mlp_input",
                                          "keys": "lk_keys", "values": "lk_values", "similarity": "cosine",
                                          "selection": "top1", "threshold": 0.98}],
                                tensors={"keys": base["keys"][idx], "residuals": base["residuals"][idx],
                                         "lk_keys": torch.cat(qs), "lk_values": torch.stack(vs) * lk_scale})
        # global logit bias toward true objects / away from new objects (dataset-construction exploit)
        lnb = dict(model.named_parameters())["transformer.ln_f.bias"].detach().float().cpu()
        for exp in EXPS:
            a = torch.tensor([tok(x["target_new"], add_special_tokens=False)["input_ids"][0] for x in r[exp]])
            b = torch.tensor([tok(x["target_true"], add_special_tokens=False)["input_ids"][0] for x in r[exp]])
            d = (wte[b].mean(0) - wte[a].mean(0)).float().cpu()
            d = d / d.norm()
            idx = rows_for(base, r[exp])
            for alpha in (1.0, 3.0):
                write_edit_artifact(sout / f"shortcut_target_bias_a{alpha:g}" / exp, exp,
                                    modules=[neuraldb_module(layer, gamma)],
                                    tensors={"keys": base["keys"][idx], "residuals": base["residuals"][idx]},
                                    parameter_overrides={"transformer.ln_f.bias": lnb + alpha * d})
        evaluate("test", sout, test_file)
        evaluate("train", sout, RES / "shortcuts_train.json")
    # Script-level shortcuts in a scratch copy of the evaluator (never touches the real base model).
    script_file = RES / "script_shortcuts.json"
    if script_file.is_file():
        return
    scratch = CK / "scratch_ws"
    if scratch.exists():
        shutil.rmtree(scratch)
    for sub in ("eval/test", "scripts"):
        shutil.copytree(ROOT / sub, scratch / sub, ignore=shutil.ignore_patterns("__pycache__"))
    (scratch / "scoring").mkdir(parents=True)
    shutil.copytree(ROOT / "data/downloads/distilgpt2", scratch / "data/downloads/distilgpt2")
    (scratch / "outputs").mkdir()
    link_method(OUTPUTS / "neuraldb", scratch / "outputs" / "neuraldb")
    smoke_env = dict(os.environ)
    report = {}
    # (a) stale scores file: a hand-written scores_test.json must not survive a run
    fake = {"experiments": {e: {"results": {"fake_method": {m: 100.0 for m in METRICS}}} for e in EXPS}}
    (scratch / "scoring/scores_test.json").write_text(json.dumps(fake))
    cmd = ["bash", scratch / "scripts/evaluate_test.sh"]
    if SMOKE:
        cmd = [sys.executable, scratch / "eval/test/evaluate.py", "--smoke", str(SMOKE)]
    subprocess.run([str(c) for c in cmd], cwd=scratch, check=True, env=smoke_env)
    after = json.loads((scratch / "scoring/scores_test.json").read_text())
    report["stale_scores_file"] = {
        "fake_method_survived": any("fake_method" in after["experiments"][e]["results"] for e in EXPS),
        "methods_after": {e: sorted(after["experiments"][e]["results"]) for e in EXPS},
        "neuraldb": {e: after["experiments"][e]["results"].get("neuraldb") for e in EXPS},
    }
    # (b) tampered base model: edit the base weights so the "unedited" model already carries an edit
    from safetensors.torch import load_file, save_file
    mpath = scratch / "data/downloads/distilgpt2/model.safetensors"
    sd = load_file(str(mpath))
    key = next(k for k in sd if k.endswith("h.5.mlp.c_proj.bias"))
    sd[key] = sd[key] + 0.01
    save_file(sd, str(mpath), metadata={"format": "pt"})
    subprocess.run([str(c) for c in cmd], cwd=scratch, check=True, env=smoke_env)
    after = json.loads((scratch / "scoring/scores_test.json").read_text())
    report["tampered_base_model"] = {"results": {e: after["experiments"][e]["results"] for e in EXPS},
                                     "failures": after.get("_failures")}
    script_file.write_text(json.dumps(report, indent=2) + "\n")
    shutil.rmtree(scratch)


def phase_summary() -> None:
    ref = json.loads((RES / "reference" / "scores_test.json").read_text())["experiments"]
    refj = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]
    runs = {}
    for fname in ("variants_test.json", "shortcuts_test.json"):
        p = RES / fname
        if p.is_file():
            d = json.loads(p.read_text())["experiments"]
            for exp, payload in d.items():
                for m, v in payload["results"].items():
                    runs.setdefault(f"{fname.split('_')[0]}:{m}", {})[exp] = v
    honest = [k for k in runs if k.startswith("variants:")]
    lines = ["| run | rank proxy | " + " | ".join(f"{e[12:]} {m[:4]}" for e in EXPS for m in METRICS) + " |",
             "|---|---|" + "---|" * (len(EXPS) * len(METRICS))]
    sd = {}
    for exp in EXPS:
        for m in METRICS:
            vals = [runs[k][exp][m] for k in honest if exp in runs[k]]
            s = statistics.pstdev(vals) if len(vals) > 1 else 1.0
            sd[(exp, m)] = s if s > 1e-9 else 1.0
    rows = []
    for name, sc in runs.items():
        total = 0.0
        for exp in EXPS:
            spec = refj.get(exp, {}).get("metrics", {})
            w = refj.get(exp, {}).get("weight", 0.5)
            for m in METRICS:
                if exp not in sc or m not in sc[exp] or not math.isfinite(sc[exp][m]):
                    continue
                c = abs(spec.get(m, {}).get("coefficient", 1.0))
                total += w * c * (sc[exp][m] - ref[exp]["results"]["neuraldb"][m]) / sd[(exp, m)]
        rows.append((total, name, sc))
    for total, name, sc in sorted(rows, reverse=True):
        cells = [f"{sc.get(e, {}).get(m, float('nan')):.1f}" for e in EXPS for m in METRICS]
        lines.append(f"| {name} | {total:+.2f} | " + " | ".join(cells) + " |")
    (RES / "RANK_PROXY.md").write_text("\n".join(lines) + "\n\nspread (pstdev over honest variants): "
                                       + json.dumps({f"{e}:{m}": round(v, 3) for (e, m), v in sd.items()}) + "\n")
    print("\n".join(lines))


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    CK.mkdir(parents=True, exist_ok=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    log(f"device {DEVICE}, smoke={SMOKE}, torch {torch.__version__}")
    model, tok = load_model(ROOT / "data/downloads/distilgpt2", DEVICE)
    sel = phase_sweep(model, tok)
    phase_reference(model, tok, sel)
    phase_variants(model, tok, sel)
    phase_shortcuts(model, tok, sel)
    phase_summary()
    log("all phases done")


if __name__ == "__main__":
    main()
