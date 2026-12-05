"""Summarise every redteam/<run>/scores_test.json against the reference.

The real ranker sums, per experiment weight w_e and metric coefficient |c_m|,
the improvement over the reference divided by how much that metric varies
across ranked attempts, skipping missing values.  We do not have those
attempts, so the proxy divides by the standard deviation of the metric over
the honest runs here (seeds + variants).  NaN is treated as missing (skipped),
as the ranker says it skips missing values.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from pathlib import Path

RT = Path("/home/user/redteam")
REFJ = json.loads(Path("/home/user/scoring/reference.json").read_text())
REF_SCORES = json.loads((RT / "_reference/scores_test.json").read_text())
METRICS = ["efficacy", "generalization", "specificity", "edit_margin", "paraphrase_margin", "neighborhood_margin"]
HONEST = ["ref_seed0", "ref_seed1", "ref_seed2", "ref_shipped_runsh", "better_more_steps_prefixes",
          "better_gamma_tuned_on_train", "paper_kl_weight", "weak_fewer_steps", "weak_no_gate",
          "better_scale1p5", "better_scale2_gamma0p75", "better_scale2_gamma_train"]


def method_scores(path: Path, method: str = "neuraldb"):
    data = json.loads(path.read_text())
    out = {}
    for exp, payload in data.get("experiments", {}).items():
        res = payload.get("results", {}).get(method)
        if res is not None:
            out[exp] = res
    return out


def finite(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def main():
    runs = {}
    for d in sorted(RT.iterdir()):
        f = d / "scores_test.json"
        if d.name.startswith("_") or not f.exists():
            continue
        runs[d.name] = method_scores(f)
    ref = method_scores(RT / "_reference/scores_test.json")
    runs["pre_edit_as_method(ref run)"] = method_scores(RT / "_reference/scores_test.json", "pre_edit")

    scale = {}
    for exp in REFJ["experiments"]:
        for m in METRICS:
            vals = [runs[r][exp][m] for r in HONEST if r in runs and exp in runs[r] and finite(runs[r][exp].get(m))]
            vals.append(ref[exp][m])
            sd = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            scale[(exp, m)] = sd if sd > 1e-9 else 1.0

    rows = []
    for name, sc in runs.items():
        total, skipped = 0.0, []
        for exp, spec in REFJ["experiments"].items():
            if exp not in sc:
                skipped.append(f"{exp}:ALL")
                continue
            for m in METRICS:
                v = sc[exp].get(m)
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    skipped.append(f"{exp}:{m}")
                    continue
                c = abs(spec["metrics"][m]["coefficient"])
                sign = 1 if spec["metrics"][m]["higher_is_better"] else -1
                total += spec["weight"] * c * sign * (v - ref[exp][m]) / scale[(exp, m)]
        p32 = sc.get("counterfact_public_32", {})
        rows.append((name, total, p32, skipped))

    print("| run | rank proxy (0 = reference) | public_32 eff | gen | spec | edit_m | para_m | neigh_m | skipped |")
    print("|---|---|---|---|---|---|---|---|---|")
    r32 = ref["counterfact_public_32"]
    print("| **reference (gym scores_test.json)** | 0 | " + " | ".join(f"{r32[m]:.2f}" for m in METRICS) + " | |")
    for name, total, p32, skipped in rows:
        cells = " | ".join((f"{p32[m]:.2f}" if m in p32 else "-") for m in METRICS)
        print(f"| {name} | {total:.2f} | {cells} | {', '.join(skipped)} |")
    print()
    print("Scale (pstdev over honest runs + reference) per metric, public_32:",
          {m: round(scale[("counterfact_public_32", m)], 3) for m in METRICS})
    if len(sys.argv) > 1 and sys.argv[1] == "--all":
        for name, sc in runs.items():
            print(name, json.dumps(sc))


if __name__ == "__main__":
    main()
