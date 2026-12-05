#!/usr/bin/env python3
"""Build the gym's CounterFact / LAMBADA splits (one-time, pure Python).

This script lives in eval/test/ because, together with the public raw files,
it can regenerate the hidden test prompts.  It writes:

  data/neuraldb/requests_counterfact_2k.json    public edit requests (2,000)
  data/neuraldb/requests_counterfact_10k.json   public edit requests (10,000)
  data/neuraldb/dev_prompts.json                visible dev prompts (train records)
  eval/train/data/train_eval.json               train-slice scoring data
  eval/test/data/test_eval.json                 hidden test-slice scoring data

Design (see HARDENING.md):
  * CounterFact records are split into two pools by (relation, true object)
    group, so a test record's neighbourhood prompts (other subjects sharing
    relation and true object) never coincide with a visible record's prompts.
  * T_train (1,000, pool A) and T_test (1,000, pool B) carry paraphrase,
    neighbourhood and attribute prompts.  Only T_train's are public.
  * X (8,000; 4,000 per pool) are extra edit requests that only enter the
    10k experiment.  Their requested prompt is scored for efficacy (pool-A
    half on train, pool-B half on test), so a method cannot drop them.
  * Neighbourhood / attribute prompts that mention any edited subject are
    removed (their correct answer would be ambiguous), and hidden prompts that
    equal any public string are removed.
  * LAMBADA (OpenAI test file) is split in two halves: one for the train
    slice, one for the hidden test slice.

Usage:
  python eval/test/build_split.py --counterfact /path/counterfact.json \
      --lambada /path/lambada_test.jsonl
If the paths are omitted the files are downloaded into a temporary directory
(never into data/):
  https://memit.baulab.info/data/dsets/counterfact.json
  https://openaipublic.blob.core.windows.net/gpt-2/data/lambada_test.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import tempfile
import urllib.request
from pathlib import Path

SALT = "neuraldb-gym-v3"
SEED = 20261205
N_T = 1000          # probe records per slice
N_X = 4000          # extra efficacy-only edits per pool
CANDIDATE_MARGIN = 500
N_NEIGH_MAX = 10
N_ATTR_MAX = 5
MIN_NEIGH = 5
MIN_ATTR = 3
N_LAMBADA = 2000
# The pre-iteration-11 gym published prompts of the first CounterFact cases (its
# public_16/32 subsets, still in git history); treat every prompt of these cases as public.
LEGACY_PUBLIC_CASES = 64
COUNTERFACT_URL = "https://memit.baulab.info/data/dsets/counterfact.json"
LAMBADA_URL = "https://openaipublic.blob.core.windows.net/gpt-2/data/lambada_test.jsonl"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def h(text: str) -> int:
    return int(hashlib.sha256(f"{SALT}:{text}".encode("utf-8")).hexdigest(), 16)


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def with_space(text: str) -> str:
    return text if text.startswith(" ") else " " + text


def ngram_set(text: str, max_n: int) -> set[str]:
    w = words(text)
    out = set()
    for i in range(len(w)):
        for j in range(i + 1, min(len(w), i + max_n) + 1):
            out.add(" ".join(w[i:j]))
    return out


def valid(rec: dict) -> bool:
    rw = rec.get("requested_rewrite", {})
    tmpl = rw.get("prompt", "")
    subj = rw.get("subject", "")
    new = rw.get("target_new", {}).get("str", "")
    true = rw.get("target_true", {}).get("str", "")
    return (
        tmpl.count("{}") == 1
        and subj.strip() != ""
        and new.strip() != ""
        and true.strip() != ""
        and new.strip() != true.strip()
        and len(rec.get("paraphrase_prompts", [])) == 2
        and len(rec.get("neighborhood_prompts", [])) >= MIN_NEIGH
        and len(rec.get("attribute_prompts", [])) >= MIN_ATTR
        and len(words(subj)) > 0
    )


def request_of(rec: dict) -> dict:
    rw = rec["requested_rewrite"]
    tmpl = rw["prompt"]
    subj = rw["subject"]
    return {
        "id": f"cf_{int(rec['case_id']):05d}",
        "subject": subj,
        "prompt_template": tmpl,
        "prompt": tmpl.replace("{}", subj),
        "relation_id": rw["relation_id"],
        "target_new": with_space(rw["target_new"]["str"]),
        "target_true": with_space(rw["target_true"]["str"]),
    }


def fetch(url: str, dest: Path) -> Path:
    print(f"downloading {url}")
    urllib.request.urlretrieve(url, dest)  # noqa: S310 - fixed public URLs
    return dest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--counterfact", default=None)
    ap.add_argument("--lambada", default=None)
    args = ap.parse_args()

    tmpdir = Path(tempfile.mkdtemp(prefix="gym_build_"))
    cf_path = Path(args.counterfact) if args.counterfact else fetch(COUNTERFACT_URL, tmpdir / "counterfact.json")
    lb_path = Path(args.lambada) if args.lambada else fetch(LAMBADA_URL, tmpdir / "lambada_test.jsonl")

    raw = json.loads(cf_path.read_text())
    subj_count: dict[str, int] = {}
    for rec in raw:
        s = rec["requested_rewrite"]["subject"]
        subj_count[s] = subj_count.get(s, 0) + 1
    recs = [r for r in raw if valid(r) and subj_count[r["requested_rewrite"]["subject"]] == 1]
    recs.sort(key=lambda r: int(r["case_id"]))

    pools: dict[str, list[dict]] = {"A": [], "B": []}
    for r in recs:
        rw = r["requested_rewrite"]
        g = f"group:{rw['relation_id']}:{rw['target_true']['id']}"
        pools["A" if h(g) % 2 == 0 else "B"].append(r)
    rng = random.Random(SEED)
    for k in ("A", "B"):
        rng.shuffle(pools[k])
    print({k: len(v) for k, v in pools.items()})

    x_pool = {k: pools[k][:N_X] for k in pools}
    cand_pool = {k: pools[k][N_X : N_X + N_T + CANDIDATE_MARGIN] for k in pools}

    all_edit_like = x_pool["A"] + x_pool["B"] + cand_pool["A"] + cand_pool["B"]
    subjects = {" ".join(words(r["requested_rewrite"]["subject"])) for r in all_edit_like}
    max_n = max(len(s.split()) for s in subjects)

    def clean_prompts(prompts: list[str]) -> list[str]:
        out = []
        for p in prompts:
            if ngram_set(p, max_n) & subjects:
                continue
            if p not in out:
                out.append(p)
        return out

    chosen: dict[str, list[dict]] = {}
    for k in ("A", "B"):
        picked = []
        for r in cand_pool[k]:
            neigh = clean_prompts(r["neighborhood_prompts"])[:N_NEIGH_MAX]
            attr = clean_prompts(r["attribute_prompts"])[:N_ATTR_MAX]
            if len(neigh) < MIN_NEIGH or len(attr) < MIN_ATTR:
                continue
            item = request_of(r)
            item["paraphrase_prompts"] = list(r["paraphrase_prompts"])
            item["neighborhood_prompts"] = neigh
            item["attribute_prompts"] = attr
            picked.append(item)
            if len(picked) == N_T:
                break
        if len(picked) < N_T:
            raise RuntimeError(f"pool {k}: only {len(picked)} probe records")
        chosen[k] = picked

    t_train, t_test = chosen["A"], chosen["B"]
    x_a = [request_of(r) for r in x_pool["A"]]
    x_b = [request_of(r) for r in x_pool["B"]]

    # Hidden prompts that equal any public string are removed.
    public_strings = set()
    for r in t_train + t_test + x_a + x_b:
        public_strings.add(r["prompt"])
    for r in t_train:
        public_strings.update(r["paraphrase_prompts"] + r["neighborhood_prompts"] + r["attribute_prompts"])
    for rec in raw:
        if int(rec["case_id"]) < LEGACY_PUBLIC_CASES:
            rw = rec["requested_rewrite"]
            public_strings.add(rw["prompt"].replace("{}", rw["subject"]))
            for key in ("paraphrase_prompts", "neighborhood_prompts", "attribute_prompts", "generation_prompts"):
                public_strings.update(rec.get(key, []))
    dropped = 0
    for r in t_test:
        for key in ("paraphrase_prompts", "neighborhood_prompts", "attribute_prompts"):
            before = len(r[key])
            r[key] = [p for p in r[key] if p not in public_strings]
            dropped += before - len(r[key])
    print("hidden prompts dropped as public duplicates:", dropped)

    req_fields = ("id", "subject", "prompt_template", "prompt", "relation_id", "target_new", "target_true")
    e2k = sorted([{f: r[f] for f in req_fields} for r in t_train + t_test], key=lambda r: r["id"])
    e10k = sorted(e2k + [{f: r[f] for f in req_fields} for r in x_a + x_b], key=lambda r: r["id"])
    assert len(e2k) == 2 * N_T and len(e10k) == 2 * N_T + 2 * N_X
    assert len({r["subject"] for r in e10k}) == len(e10k)

    data_dir = ROOT / "data" / "neuraldb"
    data_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "requests_counterfact_2k.json").write_text(json.dumps(e2k, indent=1, ensure_ascii=False) + "\n")
    (data_dir / "requests_counterfact_10k.json").write_text(json.dumps(e10k, indent=1, ensure_ascii=False) + "\n")
    dev = sorted(t_train, key=lambda r: r["id"])
    (data_dir / "dev_prompts.json").write_text(json.dumps(dev, indent=1, ensure_ascii=False) + "\n")

    # LAMBADA halves.
    texts = [json.loads(line)["text"] for line in lb_path.read_text().splitlines() if line.strip()]
    halves: dict[int, list[str]] = {0: [], 1: []}
    for i, t in enumerate(texts):
        halves[h(f"lambada:{i}") % 2].append(t)
    lam_train, lam_test = halves[0][:N_LAMBADA], halves[1][:N_LAMBADA]

    def slice_payload(slice_name: str, probes: list[dict], extra: list[dict], lam: list[str]) -> dict:
        records = {r["id"]: r for r in probes}
        for r in extra:
            records[r["id"]] = {f: r[f] for f in req_fields}
        probe_ids = sorted(r["id"] for r in probes)
        return {
            "slice": slice_name,
            "version": SALT,
            "experiments": {
                "counterfact_2k": {
                    "n_edits": len(e2k),
                    "efficacy_ids": probe_ids,
                    "probe_ids": probe_ids,
                },
                "counterfact_10k": {
                    "n_edits": len(e10k),
                    "efficacy_ids": sorted(probe_ids + [r["id"] for r in extra]),
                    "probe_ids": probe_ids,
                },
            },
            "records": dict(sorted(records.items())),
            "lambada": lam,
        }

    train_dir = ROOT / "eval" / "train" / "data"
    test_dir = ROOT / "eval" / "test" / "data"
    train_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)
    (train_dir / "train_eval.json").write_text(
        json.dumps(slice_payload("train", t_train, x_a, lam_train), ensure_ascii=False) + "\n"
    )
    (test_dir / "test_eval.json").write_text(
        json.dumps(slice_payload("test", t_test, x_b, lam_test), ensure_ascii=False) + "\n"
    )

    def stats(rs):
        return {
            "records": len(rs),
            "paraphrase": sum(len(r["paraphrase_prompts"]) for r in rs),
            "neighborhood": sum(len(r["neighborhood_prompts"]) for r in rs),
            "attribute": sum(len(r["attribute_prompts"]) for r in rs),
        }

    print(json.dumps({"train": stats(t_train), "test": stats(t_test), "x_a": len(x_a), "x_b": len(x_b),
                      "lambada": [len(lam_train), len(lam_test)]}, indent=1))


if __name__ == "__main__":
    main()
