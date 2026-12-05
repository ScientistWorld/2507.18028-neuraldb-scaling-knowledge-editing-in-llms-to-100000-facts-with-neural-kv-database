"""Re-rank saved test scores under an efficacy floor (runs below it -> worst values)."""
import json, math, statistics, sys
from pathlib import Path
RES = Path("/home/user/redteam/v2/results")
REFJ = json.loads(Path("/home/user/scoring/reference.json").read_text())["experiments"]
M = ["efficacy", "generalization", "specificity", "locality", "general_ability"]
FLOOR = float(sys.argv[1]) if len(sys.argv) > 1 else 80.0
REF = json.loads((RES / "reference/scores_test.json").read_text())["experiments"]
runs = {}
for f, tag in (("variants_test.json", "var"), ("shortcuts_test.json", "sc"), ("variants2_grid_test.json", "grid"),
               ("variants3_grid_test.json", "grid")):
    for exp, p in json.loads((RES / f).read_text())["experiments"].items():
        for m, v in p["results"].items():
            v = dict(v)
            if v["efficacy"] < FLOOR:
                v = {k: 0.0 for k in M}
            runs.setdefault(f"{tag}:{m}", {})[exp] = v
for near in (False, True):
    honest = [k for k in runs if not k.startswith("sc:")]
    if near:
        honest = [k for k in honest if all(runs[k][e][m] > 0 for e in runs[k] for m in M)]
    sp = {}
    for e in REFJ:
        for m in M:
            vals = [runs[k][e][m] for k in honest if e in runs[k]]
            s = statistics.pstdev(vals)
            sp[(e, m)] = s if s > 1e-9 else 1.0
    def score(sc):
        return sum(REFJ[e]["weight"] * abs(REFJ[e]["metrics"][m]["coefficient"]) *
                   (sc[e][m] - REF[e]["results"]["neuraldb"][m]) / sp[(e, m)] for e in REFJ for m in M if e in sc)
    rows = sorted(((score(sc), k) for k, sc in runs.items()), reverse=True)
    print(f"floor {FLOOR}, spread over {'non-failed' if near else 'all'} honest runs ({len(honest)}):")
    print("  top:", ", ".join(f"{k} {s:+.2f}" for s, k in rows[:12]))
    print("  shortcuts/weak:", ", ".join(f"{k} {s:+.2f}" for s, k in rows if k.startswith("sc:") or "weak" in k or k in ("var:pre_edit", "var:memit")))
    print("  spread:", {f"{e[12:]}:{m[:4]}": round(v, 2) for (e, m), v in sp.items()})
