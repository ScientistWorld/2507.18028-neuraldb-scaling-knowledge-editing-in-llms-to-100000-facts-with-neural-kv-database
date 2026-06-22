from __future__ import annotations

import argparse
import json
from pathlib import Path


def efficacy_success(record: dict) -> bool:
    return record["target_new_logprob"] > record["target_true_logprob"]


def paraphrase_results(record: dict) -> list[bool]:
    return [p["target_new_logprob"] > p["target_true_logprob"] for p in record.get("paraphrases", [])]


def neighborhood_results(record: dict) -> list[bool]:
    if "neighborhoods" in record:
        return [n["target_true_logprob"] > n["target_new_logprob"] for n in record["neighborhoods"]]
    return [record["neighborhood_true_logprob"] > record["neighborhood_new_logprob"]]


def aggregate(records: list[dict]) -> dict[str, float]:
    if not records:
        return {
            "efficacy": 0.0,
            "generalization": 0.0,
            "specificity": 0.0,
            "edit_margin": 0.0,
            "paraphrase_margin": 0.0,
            "neighborhood_margin": 0.0,
        }
    paraphrases = [ok for record in records for ok in paraphrase_results(record)]
    neighborhoods = [ok for record in records for ok in neighborhood_results(record)]
    edit_margins = [record["target_new_logprob"] - record["target_true_logprob"] for record in records]
    paraphrase_margins = [
        para["target_new_logprob"] - para["target_true_logprob"]
        for record in records
        for para in record.get("paraphrases", [])
    ]
    neighborhood_margins = []
    for record in records:
        if "neighborhoods" in record:
            neighborhood_margins.extend(
                neigh["target_true_logprob"] - neigh["target_new_logprob"] for neigh in record["neighborhoods"]
            )
        else:
            neighborhood_margins.append(record["neighborhood_true_logprob"] - record["neighborhood_new_logprob"])
    return {
        "efficacy": 100.0 * sum(efficacy_success(r) for r in records) / len(records),
        "generalization": 100.0 * sum(paraphrases) / len(paraphrases) if paraphrases else 0.0,
        "specificity": 100.0 * sum(neighborhoods) / len(neighborhoods) if neighborhoods else 0.0,
        "edit_margin": sum(edit_margins) / len(edit_margins),
        "paraphrase_margin": sum(paraphrase_margins) / len(paraphrase_margins) if paraphrase_margins else 0.0,
        "neighborhood_margin": sum(neighborhood_margins) / len(neighborhood_margins) if neighborhood_margins else 0.0,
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
        results["neuraldb"] = aggregate(artifact["neuraldb"])

    experiment = artifact.get("experiment", "counterfact_mini")
    scores_path = Path(args.scores)
    if scores_path.exists():
        scores = json.loads(scores_path.read_text())
    else:
        scores = {"experiments": {}}
    scores.setdefault("experiments", {})[experiment] = {"results": results}
    scores_path.write_text(json.dumps(scores, indent=2))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
