from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any


METADATA_KEYS = {"experiment", "model", "method", "config", "retrieval_hits"}
METHOD_ALIASES = {"baseline": "pre_edit"}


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


def is_method_records(value: Any) -> bool:
    if not isinstance(value, list) or not value:
        return False
    first = value[0]
    return isinstance(first, dict) and "target_new_logprob" in first and "target_true_logprob" in first


def artifact_methods(artifact: dict[str, Any]) -> dict[str, list[dict]]:
    methods = {}
    for key, value in artifact.items():
        if key in METADATA_KEYS:
            continue
        if is_method_records(value):
            methods[METHOD_ALIASES.get(key, key)] = value
    return methods


def discover_inputs(input_spec: str) -> list[Path]:
    if any(ch in input_spec for ch in "*?["):
        paths = [Path(p) for p in sorted(Path().glob(input_spec))]
    else:
        paths = [Path(input_spec)]
    discovered: list[Path] = []
    for path in paths:
        if path.is_dir():
            discovered.extend(sorted(path.glob("*/predictions.json")))
        else:
            discovered.append(path)
    missing = [str(path) for path in discovered if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Missing prediction artifact(s): {', '.join(missing)}")
    if not discovered:
        raise FileNotFoundError(f"No prediction artifacts found for input: {input_spec}")
    return discovered


def update_scores(scores_path: Path, artifacts: Iterable[Path]) -> dict:
    if scores_path.exists():
        scores = json.loads(scores_path.read_text())
    else:
        scores = {"experiments": {}}

    for artifact_path in artifacts:
        artifact = json.loads(artifact_path.read_text())
        results = {method: aggregate(records) for method, records in artifact_methods(artifact).items()}
        if not results:
            raise ValueError(f"No scoreable method outputs found in {artifact_path}")
        experiment = artifact.get("experiment", artifact_path.parent.name)
        scores.setdefault("experiments", {})[experiment] = {"results": results}

    scores_path.write_text(json.dumps(scores, indent=2))
    return scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="outputs")
    parser.add_argument("--scores", default="scoring/scores.json")
    args = parser.parse_args()

    scores = update_scores(Path(args.scores), discover_inputs(args.input))
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
