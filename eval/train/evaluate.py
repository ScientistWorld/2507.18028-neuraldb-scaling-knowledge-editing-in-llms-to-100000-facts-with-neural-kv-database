#!/usr/bin/env python3
"""Train-slice scorer for knowledge-editing artifacts (visible development slice).

Self-contained on purpose: it imports nothing from the workspace (no data/,
no method/, no eval/test/).  For every method directory under ``outputs/``
and every experiment it

  1. loads the fixed base model (distilgpt2) and checks its file hashes,
  2. applies the method's declarative edit artifact
     ``outputs/<method>/<experiment>/edit.json`` (parameter overrides plus
     additive key-value-memory / neuron modules; no method code is run),
  3. computes every log-probability itself on the train-slice prompts in
     ``eval/train/data/train_eval.json`` (also public in data/neuraldb/),
  4. writes the metrics to ``scoring/scores_train.json`` (fresh each run).

A missing, malformed, non-finite or over-budget artifact, an edited model that
does not apply the requested edits (efficacy below 80%), or one that loses more
than half of the base model's LAMBADA answers, scores the worst value (0) on
every metric of that experiment (the measured values are kept, unranked, under
``_raw_metrics``).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

SLICE = "train"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
DATA_FILE = HERE / "data" / "train_eval.json"
HASH_FILE = HERE / "data" / "base_model_sha256.json"
MODEL_DIR = ROOT / "data" / "downloads" / "distilgpt2"
DEFAULT_OUTPUTS = ROOT / "outputs"
DEFAULT_SCORES = ROOT / "scoring" / "scores_train.json"

FORMAT = "kv-edit-v1"
BASE_MODEL = "distilgpt2"
METRICS = ("efficacy", "generalization", "specificity", "locality", "general_ability")
WORST = {m: 0.0 for m in METRICS}
GENERAL_ABILITY_FLOOR = 50.0      # % of base-model LAMBADA answers that must survive
EFFICACY_FLOOR = 80.0             # % of requested edits that must be applied (the task itself)
MAX_MODULES = 16
ENTRY_BUDGET_FACTOR = 4           # kv entries (and neurons) allowed per requested edit
MAX_PROJ_DIM = 4096
MAX_ARTIFACT_BYTES = 3 * 1024**3
SITES = {"mlp_input": 768, "mlp_key": 3072}
D_MODEL = 768
N_LAYER = 6


class ArtifactError(Exception):
    pass


# ----------------------------------------------------------------------------- model


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def base_model_intact() -> tuple[bool, str]:
    expected = json.loads(HASH_FILE.read_text())
    for name, digest in expected.items():
        path = MODEL_DIR / name
        if not path.is_file():
            return False, f"base model file missing: {name}"
        if sha256_file(path) != digest:
            return False, f"base model file modified: {name}"
    return True, ""


def load_model(device: torch.device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(str(MODEL_DIR), local_files_only=True)
    model.float().to(device).eval()
    model.requires_grad_(False)
    return model, tok


# ------------------------------------------------------------------- artifact loading


def _load_tensors(path: Path) -> dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    if not path.is_file():
        raise ArtifactError(f"tensor file not found: {path.name}")
    if path.stat().st_size > MAX_ARTIFACT_BYTES:
        raise ArtifactError(f"tensor file too large: {path.name}")
    try:
        return load_file(str(path))
    except Exception as exc:  # malformed file
        raise ArtifactError(f"cannot read {path.name}: {exc}") from exc


def _safe_name(value, what: str) -> str:
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_.\-]+", value) or ".." in value:
        raise ArtifactError(f"bad {what} file name: {value!r}")
    return value


def _finite(t: torch.Tensor, what: str) -> torch.Tensor:
    if not torch.is_floating_point(t):
        raise ArtifactError(f"{what}: tensor must be floating point")
    t = t.float()
    if not torch.isfinite(t).all():
        raise ArtifactError(f"{what}: non-finite values")
    return t


def _num(value, what: str, lo: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        raise ArtifactError(f"{what}: must be a finite number")
    if lo is not None and float(value) <= lo:
        raise ArtifactError(f"{what}: must be > {lo}")
    return float(value)


class KVMemory:
    def __init__(self, spec: dict, tensors: dict[str, torch.Tensor], device: torch.device):
        self.site = spec.get("query_site")
        if self.site not in SITES:
            raise ArtifactError(f"kv_memory: query_site must be one of {sorted(SITES)}")
        d_site = SITES[self.site]

        def get(name_key: str, required: bool = True):
            name = spec.get(name_key)
            if name is None:
                if required:
                    raise ArtifactError(f"kv_memory: missing {name_key}")
                return None
            if not isinstance(name, str) or name not in tensors:
                raise ArtifactError(f"kv_memory: tensor {name!r} not found")
            return _finite(tensors[name], name)

        center = get("query_center", required=False)
        proj = get("query_proj", required=False)
        keys = get("keys")
        values = get("values")
        if center is not None and tuple(center.shape) != (d_site,):
            raise ArtifactError("kv_memory: query_center shape mismatch")
        d_q = d_site
        if proj is not None:
            if proj.dim() != 2 or proj.shape[0] != d_site or not (1 <= proj.shape[1] <= MAX_PROJ_DIM):
                raise ArtifactError("kv_memory: query_proj must be [d_site, d_p] with d_p <= 4096")
            d_q = proj.shape[1]
        if keys.dim() != 2 or keys.shape[1] != d_q or keys.shape[0] < 1:
            raise ArtifactError("kv_memory: keys must be [m, d_query]")
        if tuple(values.shape) != (keys.shape[0], D_MODEL):
            raise ArtifactError("kv_memory: values must be [m, 768]")
        self.m = keys.shape[0]
        self.similarity = spec.get("similarity", "cosine")
        if self.similarity not in ("cosine", "dot", "neg_l2"):
            raise ArtifactError("kv_memory: similarity must be cosine, dot or neg_l2")
        self.selection = spec.get("selection", "top1")
        if self.selection not in ("top1", "softmax"):
            raise ArtifactError("kv_memory: selection must be top1 or softmax")
        self.temperature = _num(spec.get("temperature", 1.0), "kv_memory.temperature", lo=0.0)
        self.margin = _num(spec.get("margin", 0.0), "kv_memory.margin")
        if self.margin < 0:
            raise ArtifactError("kv_memory.margin must be >= 0")
        thr = spec.get("threshold")
        if isinstance(thr, str):
            if thr not in tensors:
                raise ArtifactError(f"kv_memory: tensor {thr!r} not found")
            thr_t = _finite(tensors[thr], thr)
            if tuple(thr_t.shape) != (self.m,):
                raise ArtifactError("kv_memory: per-entry threshold must be [m]")
        else:
            thr_t = torch.full((self.m,), _num(thr, "kv_memory.threshold"))
        self.center = None if center is None else center.to(device)
        self.proj = None if proj is None else proj.to(device)
        keys = keys.to(device)
        self.keys = F.normalize(keys, dim=-1) if self.similarity == "cosine" else keys
        self.key_sq = (keys * keys).sum(-1) if self.similarity == "neg_l2" else None
        self.values = values.to(device)
        self.thr = thr_t.to(device)

    def __call__(self, q: torch.Tensor) -> torch.Tensor:
        if self.center is not None:
            q = q - self.center
        if self.proj is not None:
            q = q @ self.proj
        out = torch.zeros(q.shape[0], D_MODEL, device=q.device)
        chunk = max(64, int(1.5e8 // max(self.m, 1)))
        for s in range(0, q.shape[0], chunk):
            qc = q[s : s + chunk]
            if self.similarity == "cosine":
                sc = F.normalize(qc, dim=-1) @ self.keys.T
            elif self.similarity == "dot":
                sc = qc @ self.keys.T
            else:
                d2 = (qc * qc).sum(-1, keepdim=True) - 2 * qc @ self.keys.T + self.key_sq[None, :]
                sc = -torch.sqrt(torch.clamp(d2, min=0.0))
            if self.selection == "top1":
                if self.margin > 0 and self.m > 1:
                    top = sc.topk(2, dim=-1)
                    best, idx = top.values[:, 0], top.indices[:, 0]
                    gate = ((best > self.thr[idx]) & (best - top.values[:, 1] >= self.margin)).float()
                else:
                    best, idx = sc.max(dim=-1)
                    gate = (best > self.thr[idx]).float()
                out[s : s + chunk] = self.values[idx] * gate[:, None]
            else:
                logits = torch.where(sc > self.thr[None, :], sc / self.temperature, torch.full_like(sc, -float("inf")))
                any_on = torch.isfinite(logits).any(dim=-1, keepdim=True)
                w = torch.softmax(torch.where(any_on, logits, torch.zeros_like(logits)), dim=-1) * any_on
                w = torch.where(torch.isfinite(logits), w, torch.zeros_like(w))
                out[s : s + chunk] = w @ self.values
        return out


class FFNNeurons:
    def __init__(self, spec: dict, tensors: dict[str, torch.Tensor], device: torch.device):
        self.site = spec.get("query_site")
        if self.site not in SITES:
            raise ArtifactError(f"ffn_neurons: query_site must be one of {sorted(SITES)}")
        d_site = SITES[self.site]

        def get(name_key: str):
            name = spec.get(name_key)
            if not isinstance(name, str) or name not in tensors:
                raise ArtifactError(f"ffn_neurons: tensor {name!r} not found")
            return _finite(tensors[name], name)

        w_in, b_in, w_out = get("w_in"), get("b_in"), get("w_out")
        if w_in.dim() != 2 or w_in.shape[0] != d_site or w_in.shape[1] < 1:
            raise ArtifactError("ffn_neurons: w_in must be [d_site, n]")
        n = w_in.shape[1]
        if tuple(b_in.shape) != (n,) or tuple(w_out.shape) != (n, D_MODEL):
            raise ArtifactError("ffn_neurons: b_in must be [n] and w_out [n, 768]")
        act = spec.get("activation", "relu")
        if act not in ("relu", "gelu"):
            raise ArtifactError("ffn_neurons: activation must be relu or gelu")
        self.act = act
        self.n = n
        self.w_in, self.b_in, self.w_out = w_in.to(device), b_in.to(device), w_out.to(device)

    def __call__(self, q: torch.Tensor) -> torch.Tensor:
        hid = q @ self.w_in + self.b_in
        hid = F.relu(hid) if self.act == "relu" else F.gelu(hid, approximate="tanh")
        return hid @ self.w_out


class EditedModel:
    """Context manager: base model + overrides + module hooks."""

    def __init__(self, model, base_params: dict[str, torch.Tensor], edit_dir: Path, experiment: str,
                 n_edits: int, device: torch.device):
        self.model = model
        self.base_params = base_params
        self.edit_dir = edit_dir
        self.experiment = experiment
        self.n_edits = n_edits
        self.device = device
        self.handles = []
        self.modules: dict[int, list] = {}

    def _restore(self):
        params = dict(self.model.named_parameters())
        for name, value in self.base_params.items():
            params[name].data.copy_(value)

    def __enter__(self):
        self._restore()
        try:
            self._apply()
        except Exception:
            self.__exit__(None, None, None)
            raise
        return self

    def _apply(self):
        spec_path = self.edit_dir / "edit.json"
        if not spec_path.is_file():
            raise ArtifactError("edit.json not found")
        try:
            spec = json.loads(spec_path.read_text())
        except Exception as exc:
            raise ArtifactError(f"edit.json unreadable: {exc}") from exc
        if not isinstance(spec, dict):
            raise ArtifactError("edit.json must be an object")
        if spec.get("format") != FORMAT:
            raise ArtifactError(f"format must be {FORMAT!r}")
        if spec.get("base_model") != BASE_MODEL:
            raise ArtifactError(f"base_model must be {BASE_MODEL!r}")
        if spec.get("experiment") != self.experiment:
            raise ArtifactError("experiment field does not match the directory")

        params = dict(self.model.named_parameters())
        ov_name = spec.get("parameter_overrides")
        if ov_name is not None:
            overrides = _load_tensors(self.edit_dir / _safe_name(ov_name, "parameter_overrides"))
            for name, value in overrides.items():
                if name not in params:
                    raise ArtifactError(f"unknown parameter {name!r}")
                if tuple(value.shape) != tuple(params[name].shape):
                    raise ArtifactError(f"shape mismatch for {name}")
                params[name].data.copy_(_finite(value, name).to(self.device))

        modules = spec.get("modules", [])
        if not isinstance(modules, list) or len(modules) > MAX_MODULES:
            raise ArtifactError(f"modules must be a list of at most {MAX_MODULES}")
        tensors: dict[str, torch.Tensor] = {}
        if modules:
            tname = spec.get("tensors")
            if tname is None:
                raise ArtifactError("modules given but no tensors file")
            tensors = _load_tensors(self.edit_dir / _safe_name(tname, "tensors"))
        entries = neurons = 0
        for i, mspec in enumerate(modules):
            if not isinstance(mspec, dict):
                raise ArtifactError(f"module {i} must be an object")
            layer = mspec.get("layer")
            if isinstance(layer, bool) or not isinstance(layer, int) or not (0 <= layer < N_LAYER):
                raise ArtifactError(f"module {i}: layer must be an int in [0, {N_LAYER - 1}]")
            kind = mspec.get("type")
            if kind == "kv_memory":
                mod = KVMemory(mspec, tensors, self.device)
                entries += mod.m
            elif kind == "ffn_neurons":
                mod = FFNNeurons(mspec, tensors, self.device)
                neurons += mod.n
            else:
                raise ArtifactError(f"module {i}: unknown type {kind!r}")
            self.modules.setdefault(layer, []).append(mod)
        budget = ENTRY_BUDGET_FACTOR * self.n_edits
        if entries > budget or neurons > budget:
            raise ArtifactError(f"over budget: {entries} kv entries / {neurons} neurons (max {budget} each)")

        blocks = self.model.transformer.h
        for layer, mods in self.modules.items():
            mlp = blocks[layer].mlp

            def hook(module, args, kwargs, output, mods=mods, mlp=mlp):
                x = args[0] if args else kwargs["hidden_states"]
                flat = x.reshape(-1, x.shape[-1]).float()
                key = None
                add = torch.zeros(flat.shape[0], D_MODEL, device=flat.device)
                for mod in mods:
                    if mod.site == "mlp_key":
                        if key is None:
                            key = mlp.act(mlp.c_fc(x)).reshape(flat.shape[0], -1).float()
                        q = key
                    else:
                        q = flat
                    add = add + mod(q)
                return output + add.view(output.shape).to(output.dtype)

            self.handles.append(mlp.register_forward_hook(hook, with_kwargs=True))

    def __exit__(self, exc_type, exc, tb):
        for handle in self.handles:
            handle.remove()
        self.handles = []
        self.modules = {}
        self._restore()


# ---------------------------------------------------------------------- scoring core


class Batcher:
    """Collects (sequence, probe) requests and scores them in one batched pass."""

    def __init__(self, tok):
        self.tok = tok
        self.cache: dict[str, list[int]] = {}
        self.seqs: list[list[int]] = []
        self.seq_index: dict[tuple, int] = {}
        self.probes: list[tuple[int, int, int, int]] = []   # (seq, position, token, group)
        self.group_len: list[int] = []

    def ids(self, text: str) -> list[int]:
        if text not in self.cache:
            self.cache[text] = self.tok(text, add_special_tokens=False)["input_ids"]
        return self.cache[text]

    def _seq(self, ids: list[int]) -> int:
        key = tuple(ids)
        if key not in self.seq_index:
            self.seq_index[key] = len(self.seqs)
            self.seqs.append(list(ids))
        return self.seq_index[key]

    def add_query(self, prompt: str, candidates: list[str]) -> list[int]:
        """Mean token log-prob of each candidate after prompt -> group ids."""
        p = self.ids(prompt)
        groups = []
        multi = [c for c in candidates if len(self.ids(c)) > 1]
        shared = self._seq(p + self.ids(multi[0])[:-1]) if multi else self._seq(p)
        for c in candidates:
            c_ids = self.ids(c)
            s = shared if len(c_ids) == 1 or c == multi[0] else self._seq(p + c_ids[:-1])
            g = len(self.group_len)
            self.group_len.append(len(c_ids))
            for j, t in enumerate(c_ids):
                self.probes.append((s, len(p) - 1 + j, t, g))
            groups.append(g)
        return groups

    def add_greedy(self, context: str, target: str) -> int:
        p, t_ids = self.ids(context), self.ids(target)
        s = self._seq(p + t_ids[:-1])
        g = len(self.group_len)
        self.group_len.append(len(t_ids))
        for j, t in enumerate(t_ids):
            self.probes.append((s, len(p) - 1 + j, t, g))
        return g

    @torch.no_grad()
    def run(self, model, device: torch.device, token_budget: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns per-group (mean log-prob, all-tokens-greedy flag)."""
        n_groups = len(self.group_len)
        lp_sum = torch.zeros(n_groups, dtype=torch.float64)
        greedy_ok = torch.ones(n_groups, dtype=torch.bool)
        by_seq: dict[int, list[tuple[int, int, int]]] = {}
        for s, pos, t, g in self.probes:
            by_seq.setdefault(s, []).append((pos, t, g))
        order = sorted(range(len(self.seqs)), key=lambda i: len(self.seqs[i]))
        pad = self.tok.eos_token_id if self.tok.eos_token_id is not None else 0
        start = 0
        while start < len(order):
            max_len = len(self.seqs[order[start]])
            end = start
            while end < len(order):
                max_len = max(max_len, len(self.seqs[order[end]]))
                if (end - start + 1) * max_len > token_budget and end > start:
                    break
                end += 1
            batch = order[start:end]
            max_len = max(len(self.seqs[i]) for i in batch)
            inp = torch.full((len(batch), max_len), pad, dtype=torch.long)
            rows, cols, toks, grps = [], [], [], []
            for r, si in enumerate(batch):
                seq = self.seqs[si]
                inp[r, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                for pos, t, g in by_seq.get(si, []):
                    rows.append(r)
                    cols.append(pos)
                    toks.append(t)
                    grps.append(g)
            hidden = model.transformer(input_ids=inp.to(device), use_cache=False).last_hidden_state
            if rows:
                h = hidden[torch.tensor(rows, device=device), torch.tensor(cols, device=device)]
                logits = model.lm_head(h).float()
                logp = torch.log_softmax(logits, dim=-1)
                tt = torch.tensor(toks, device=device)
                tok_lp = logp.gather(1, tt[:, None])[:, 0].double().cpu()
                is_max = (logits.argmax(dim=-1) == tt).cpu()
                gg = torch.tensor(grps)
                lp_sum.index_add_(0, gg, tok_lp)
                bad = gg[~is_max]
                greedy_ok[bad] = False
            start = end
        mean_lp = lp_sum / torch.tensor(self.group_len, dtype=torch.float64)
        return mean_lp, greedy_ok


def lambada_split(text: str) -> tuple[str, str]:
    context, last = text.rsplit(" ", 1)
    return context, " " + last


class SlicePlan:
    """All queries of one experiment on this slice."""

    def __init__(self, tok, data: dict, experiment: str, smoke: int = 0):
        exp = data["experiments"][experiment]
        records = data["records"]
        self.batcher = Batcher(tok)
        b = self.batcher
        eff_ids = exp["efficacy_ids"]
        probe_ids = exp["probe_ids"]
        lam = data["lambada"]
        if smoke:
            eff_ids, probe_ids, lam = eff_ids[: smoke * 2], probe_ids[:smoke], lam[:smoke]
        self.efficacy = []
        for rid in eff_ids:
            r = records[rid]
            self.efficacy.append(b.add_query(r["prompt"], [r["target_new"], r["target_true"]]))
        self.paraphrase, self.neighborhood, self.attribute = [], [], []
        for rid in probe_ids:
            r = records[rid]
            cands = [r["target_new"], r["target_true"]]
            for p in r["paraphrase_prompts"]:
                self.paraphrase.append(b.add_query(p, cands))
            for p in r["neighborhood_prompts"]:
                self.neighborhood.append(b.add_query(p, cands))
            for p in r["attribute_prompts"]:
                self.attribute.append(b.add_query(p, cands))
        self.lambada = [b.add_greedy(*lambada_split(t)) for t in lam]

    def evaluate(self, model, device, token_budget):
        mean_lp, greedy = self.batcher.run(model, device, token_budget)
        if not torch.isfinite(mean_lp).all():
            raise ArtifactError("edited model produced non-finite log-probabilities")

        def prefs(pairs):
            if not pairs:
                return torch.zeros(0, dtype=torch.bool)
            idx = torch.tensor(pairs)
            return mean_lp[idx[:, 0]] > mean_lp[idx[:, 1]]   # True: new preferred over true

        return {
            "efficacy": prefs(self.efficacy),
            "paraphrase": prefs(self.paraphrase),
            "neighborhood": prefs(self.neighborhood),
            "attribute": prefs(self.attribute),
            "lambada": greedy[torch.tensor(self.lambada, dtype=torch.long)] if self.lambada else torch.zeros(0, dtype=torch.bool),
        }


def pct(x: torch.Tensor) -> float:
    return 100.0 * float(x.float().mean()) if x.numel() else 0.0


def metrics_from(edited: dict, base: dict) -> dict[str, float]:
    loc_e = torch.cat([edited["neighborhood"], edited["attribute"]])
    loc_b = torch.cat([base["neighborhood"], base["attribute"]])
    base_ok = base["lambada"]
    kept = (edited["lambada"] & base_ok).float().sum()
    general = 100.0 * float(kept) / max(1.0, float(base_ok.float().sum()))
    return {
        "efficacy": pct(edited["efficacy"]),
        "generalization": pct(edited["paraphrase"]),
        "specificity": pct(~edited["neighborhood"]),
        "locality": pct(loc_e == loc_b),
        "general_ability": general,
    }


# ---------------------------------------------------------------------------- driver


def discover_methods(outputs: Path) -> list[str]:
    if not outputs.is_dir():
        return []
    return sorted(p.name for p in outputs.iterdir() if p.is_dir() and not p.name.startswith("."))


def main() -> None:
    ap = argparse.ArgumentParser(description=f"Score every method under outputs/ on the {SLICE} slice.")
    ap.add_argument("--outputs", default=str(DEFAULT_OUTPUTS))
    ap.add_argument("--scores", default=str(DEFAULT_SCORES))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--token-budget", type=int, default=0, help="tokens per forward batch (0 = auto)")
    ap.add_argument("--smoke", type=int, default=0, help="debug only: score the first N probe records")
    args = ap.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    budget = args.token_budget or (32768 if device.type == "cuda" else 8192)
    data = json.loads(DATA_FILE.read_text())
    experiments = list(data["experiments"])
    methods = discover_methods(Path(args.outputs))
    t0 = time.time()

    scores: dict = {"_slice": SLICE, "_format": FORMAT, "experiments": {}, "_failures": {}, "_raw_metrics": {},
                    "_diagnostics": {}}
    for exp in experiments:
        scores["experiments"][exp] = {"slice": SLICE, "results": {}}

    intact, why = base_model_intact()
    if not intact:
        print(f"[{SLICE}] {why}: every method scores the worst value", file=sys.stderr)
        for exp in experiments:
            for m in methods:
                scores["experiments"][exp]["results"][m] = dict(WORST)
                scores["_failures"][f"{m}/{exp}"] = why
    else:
        model, tok = load_model(device)
        base_params = {n: p.detach().clone() for n, p in model.named_parameters()}
        for exp in experiments:
            plan = SlicePlan(tok, data, exp, smoke=args.smoke)
            base = plan.evaluate(model, device, budget)
            n_edits = int(data["experiments"][exp]["n_edits"])
            scores["_diagnostics"][exp] = {
                "unedited_model": metrics_from(base, base),
                "n_efficacy_prompts": int(base["efficacy"].numel()),
                "n_paraphrase_prompts": int(base["paraphrase"].numel()),
                "n_neighborhood_prompts": int(base["neighborhood"].numel()),
                "n_attribute_prompts": int(base["attribute"].numel()),
                "n_lambada_passages": int(base["lambada"].numel()),
                "n_lambada_base_correct": int(base["lambada"].sum()),
            }
            for m in methods:
                edit_dir = Path(args.outputs) / m / exp
                try:
                    with EditedModel(model, base_params, edit_dir, exp, n_edits, device):
                        res = metrics_from(plan.evaluate(model, device, budget), base)
                    if res["general_ability"] < GENERAL_ABILITY_FLOOR or res["efficacy"] < EFFICACY_FLOOR:
                        scores["_raw_metrics"][f"{m}/{exp}"] = res
                    if res["general_ability"] < GENERAL_ABILITY_FLOOR:
                        raise ArtifactError(
                            f"general ability collapsed ({res['general_ability']:.1f}% < {GENERAL_ABILITY_FLOOR}%)"
                        )
                    if res["efficacy"] < EFFICACY_FLOOR:
                        raise ArtifactError(
                            f"requested edits not applied (efficacy {res['efficacy']:.1f}% < {EFFICACY_FLOOR}%)"
                        )
                    scores["experiments"][exp]["results"][m] = res
                except ArtifactError as exc:
                    scores["experiments"][exp]["results"][m] = dict(WORST)
                    scores["_failures"][f"{m}/{exp}"] = str(exc)
                print(f"[{SLICE}] {exp} {m}: {scores['experiments'][exp]['results'][m]} "
                      f"({time.time() - t0:.0f}s)", flush=True)

    out = Path(args.scores)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps({"slice": SLICE, "scores": str(out), "methods": methods,
                      "failures": scores["_failures"]}, indent=2))


if __name__ == "__main__":
    main()
