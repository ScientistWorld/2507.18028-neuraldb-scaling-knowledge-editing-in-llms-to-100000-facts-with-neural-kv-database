"""Rank proxy: sum_e w_e sum_m |c_m| * (v - v_ref) / spread_m (higher_is_better everywhere).

spread_m = population std of metric m over the honest runs (reference seeds, variants,
baselines; failed runs included at their worst value, as the ranker would see them).
"""
import json, math, statistics, sys
from pathlib import Path

RES = Path("/home/user/redteam/v2/results")
NEAR = "--near" in sys.argv   # spread over non-failed honest runs only
REFJ = json.loads(Path("/home/user/scoring/reference.json").read_text())["experiments"]
M = ["efficacy", "generalization", "specificity", "locality", "general_ability"]
REF = json.loads((RES / "reference/scores_test.json").read_text())["experiments"]

runs = {}
for f, tag in (("variants_test.json", "var"), ("shortcuts_test.json", "sc"), ("variants2_test.json", "var"),
               ("shortcuts2_test.json", "sc")):
    p = RES / f
    if not p.is_file():
        continue
    for exp, payload in json.loads(p.read_text())["experiments"].items():
        for m, v in payload["results"].items():
            runs.setdefault(f"{tag}:{m}", {})[exp] = v
honest = [k for k in runs if k.startswith("var:")]
if NEAR:
    honest = [k for k in honest if all(runs[k][e][m] > 0 for e in runs[k] for m in M)]
spread = {}
for e in REFJ:
    for m in M:
        vals = [runs[k][e][m] for k in honest if e in runs[k]]
        s = statistics.pstdev(vals) if len(vals) > 1 else 1.0
        spread[(e, m)] = s if s > 1e-9 else 1.0

def score(sc):
    tot = 0.0
    for e, spec in REFJ.items():
        for m in M:
            if e not in sc or m not in sc[e] or not math.isfinite(sc[e][m]):
                continue
            tot += spec["weight"] * abs(spec["metrics"][m]["coefficient"]) * (sc[e][m] - REF[e]["results"]["neuraldb"][m]) / spread[(e, m)]
    return tot

rows = sorted(((score(sc), k, sc) for k, sc in runs.items()), reverse=True)
hdr = " | ".join(f"{e.replace('counterfact_', '')} {m[:4]}" for e in REFJ for m in M)
print(f"| run | rank proxy | {hdr} |")
print("|---|---|" + "---|" * (len(REFJ) * len(M)))
for s, k, sc in rows:
    print(f"| {k} | {s:+.2f} | " + " | ".join(f"{sc.get(e, {}).get(m, float('nan')):.1f}" for e in REFJ for m in M) + " |")
print("\nspread:", {f"{e.replace('counterfact_', '')}:{m}": round(v, 2) for (e, m), v in spread.items()})
