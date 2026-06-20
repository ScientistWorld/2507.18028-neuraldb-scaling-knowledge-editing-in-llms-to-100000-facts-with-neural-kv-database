from __future__ import annotations

import argparse
import json
from pathlib import Path


def aggregate(records: list[dict]) -> dict[str, float]:
    if not records:
        return {"efficacy": 0.0, "generalization": 0.0, "specificity": 0.0}
    return {
        "efficacy": 100.0 * sum(bool(r["efficacy_success"]) for r in records) / len(records),
        "generalization": 100.0 * sum(bool(r["generalization_success"]) for r in records) / len(records),
        "specificity": 100.0 * sum(bool(r["specificity_success"]) for r in records) / len(records),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs/neuraldb_counterfact_mini/predictions.json")
    parser.add_argument("--scores", default="scoring/scores.json")
    args = parser.parse_args()

    artifact = json.loads(Path(args.input).read_text())
    results = {}
    if "baseline" in artifact:
        results["pre_edit"] = aggregate(artifact["baseline"])
    if "neuraldb" in artifact:
        neuraldb = aggregate(artifact["neuraldb"])
        neuraldb["retrieval_hits"] = float(artifact.get("retrieval_hits", 0))
        neuraldb["num_facts"] = float(artifact.get("config", {}).get("num_facts", len(artifact["neuraldb"])))
        results["neuraldb"] = neuraldb

    experiment = artifact.get("experiment", "counterfact_mini")
    scores = {"experiments": {experiment: {"results": results}}}
    Path(args.scores).write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
