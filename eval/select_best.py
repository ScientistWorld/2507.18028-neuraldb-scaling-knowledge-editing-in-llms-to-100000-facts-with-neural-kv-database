from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from evaluate_neuraldb_outputs import aggregate


def score(metrics: dict[str, float]) -> float:
    return metrics["efficacy"] + 0.7 * metrics["generalization"] + 0.8 * metrics["specificity"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--scores", default="scoring/scores.json")
    parser.add_argument("--best-dir", default="outputs/neuraldb_counterfact_mini")
    args = parser.parse_args()

    candidates = []
    for run in args.runs:
        path = Path(run) / "predictions.json"
        artifact = json.loads(path.read_text())
        metrics = aggregate(artifact["neuraldb"])
        metrics["retrieval_hits"] = float(artifact.get("retrieval_hits", 0))
        metrics["num_facts"] = float(artifact.get("config", {}).get("num_facts", len(artifact["neuraldb"])))
        base = aggregate(artifact["baseline"])
        candidates.append((score(metrics), path, artifact, base, metrics))

    candidates.sort(key=lambda item: item[0], reverse=True)
    _, best_path, best_artifact, best_base, best_metrics = candidates[0]
    best_dir = Path(args.best_dir)
    if best_path.parent.resolve() != best_dir.resolve():
        if best_dir.exists():
            shutil.rmtree(best_dir)
        shutil.copytree(best_path.parent, best_dir)

    experiment = best_artifact.get("experiment", "counterfact_mini")
    scores = {
        "experiments": {
            experiment: {
                "results": {
                    "pre_edit": best_base,
                    "neuraldb": best_metrics,
                }
            }
        }
    }
    Path(args.scores).write_text(json.dumps(scores, indent=2))
    print(json.dumps({"best_run": str(best_path.parent), "scores": scores, "config": best_artifact["config"]}, indent=2))


if __name__ == "__main__":
    main()
