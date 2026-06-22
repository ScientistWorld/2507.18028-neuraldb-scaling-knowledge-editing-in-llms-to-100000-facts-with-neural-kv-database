from __future__ import annotations

import argparse
import glob
import hashlib
import json
from pathlib import Path
from typing import Any


SLICE = "test"
SPLIT_SEED = "neuraldb-counterfact-split-v2"
TRAIN_FRACTION = 0.625
METADATA_KEYS = {"experiment", "model", "method", "config", "retrieval_hits"}
METHOD_ALIASES = {"baseline": "pre_edit"}


def efficacy_success(record: dict[str, Any]) -> bool:
    return record["target_new_logprob"] > record["target_true_logprob"]


def paraphrase_results(record: dict[str, Any]) -> list[bool]:
    return [p["target_new_logprob"] > p["target_true_logprob"] for p in record.get("paraphrases", [])]


def neighborhood_results(record: dict[str, Any]) -> list[bool]:
    if "neighborhoods" in record:
        return [n["target_true_logprob"] > n["target_new_logprob"] for n in record["neighborhoods"]]
    return [record["neighborhood_true_logprob"] > record["neighborhood_new_logprob"]]


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def aggregate(records: list[dict[str, Any]]) -> dict[str, float]:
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
    edit_margins = [r["target_new_logprob"] - r["target_true_logprob"] for r in records]
    paraphrase_margins = [
        p["target_new_logprob"] - p["target_true_logprob"]
        for record in records
        for p in record.get("paraphrases", [])
    ]
    neighborhood_margins = []
    for record in records:
        if "neighborhoods" in record:
            neighborhood_margins.extend(
                n["target_true_logprob"] - n["target_new_logprob"] for n in record["neighborhoods"]
            )
        else:
            neighborhood_margins.append(record["neighborhood_true_logprob"] - record["neighborhood_new_logprob"])
    return {
        "efficacy": 100.0 * sum(efficacy_success(r) for r in records) / len(records),
        "generalization": 100.0 * sum(paraphrases) / len(paraphrases) if paraphrases else 0.0,
        "specificity": 100.0 * sum(neighborhoods) / len(neighborhoods) if neighborhoods else 0.0,
        "edit_margin": mean(edit_margins),
        "paraphrase_margin": mean(paraphrase_margins),
        "neighborhood_margin": mean(neighborhood_margins),
    }


def split_key(experiment: str, record: dict[str, Any]) -> str:
    record_id = str(record.get("id", json.dumps(record, sort_keys=True)))
    payload = f"{SPLIT_SEED}:{experiment}:{record_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def select_records(experiment: str, records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if len(records) <= 1:
        return records
    ordered = sorted(records, key=lambda record: split_key(experiment, record))
    cutoff = max(1, min(len(ordered) - 1, round(len(ordered) * TRAIN_FRACTION)))
    return ordered[cutoff:]


def is_method_records(value: Any) -> bool:
    return (
        isinstance(value, list)
        and all(isinstance(record, dict) for record in value)
        and all("target_new_logprob" in record and "target_true_logprob" in record for record in value)
    )


def artifact_methods(artifact: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    methods = {
        METHOD_ALIASES.get(key, key): value
        for key, value in artifact.items()
        if key not in METADATA_KEYS and is_method_records(value)
    }
    if not methods:
        raise ValueError("artifact does not contain any method result arrays")
    return methods


def discover_inputs(input_spec: str) -> list[Path]:
    path = Path(input_spec)
    if path.is_file():
        return [path]
    if path.is_dir():
        return sorted(path.rglob("predictions.json"))
    return sorted(Path(match) for match in glob.glob(input_spec))


def required_methods(train_scores_path: Path) -> dict[str, set[str]]:
    if not train_scores_path.exists():
        return {}
    train_scores = json.loads(train_scores_path.read_text())
    requirements = {}
    for experiment, payload in train_scores.get("experiments", {}).items():
        if not isinstance(payload, dict):
            continue
        methods = payload.get("results", payload)
        if isinstance(methods, dict):
            requirements[experiment] = {name for name in methods if not name.startswith("_")}
    return requirements


def update_scores(scores_path: Path, artifacts: list[Path], requirements: dict[str, set[str]]) -> dict[str, Any]:
    if scores_path.exists():
        scores = json.loads(scores_path.read_text())
    else:
        scores = {"experiments": {}}
    scores["_slice"] = SLICE
    experiments = scores.setdefault("experiments", {})
    scored_experiments = set()

    for artifact_path in artifacts:
        artifact = json.loads(artifact_path.read_text())
        experiment = artifact.get("experiment", artifact_path.parent.name)
        methods = artifact_methods(artifact)
        expected = requirements.get(experiment, set(methods))
        missing = sorted(expected.difference(methods))
        if missing:
            raise ValueError(
                f"{artifact_path} is missing method entries scored on the train slice for "
                f"{experiment}: {', '.join(missing)}"
            )
        results = {
            method_name: aggregate(select_records(experiment, methods[method_name]))
            for method_name in sorted(expected)
        }
        experiments[experiment] = {"slice": SLICE, "source": str(artifact_path), "results": results}
        scored_experiments.add(experiment)
    missing_experiments = sorted(set(requirements).difference(scored_experiments))
    if missing_experiments:
        raise ValueError(
            "test input did not include prediction artifacts for train-scored experiments: "
            + ", ".join(missing_experiments)
        )
    return scores


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the held-out test slice of NeuralDB prediction artifacts.")
    parser.add_argument("--input", default="outputs", help="Prediction JSON file, directory, or glob pattern.")
    parser.add_argument("--scores", default="scoring/scores_test.json", help="Output scores JSON path.")
    parser.add_argument(
        "--train-scores",
        default="scoring/scores_train.json",
        help="Train scores used to enforce the same experiment/method result keys on test.",
    )
    args = parser.parse_args()

    artifacts = discover_inputs(args.input)
    if not artifacts:
        raise FileNotFoundError(f"no prediction artifacts found for input {args.input!r}")

    scores_path = Path(args.scores)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    scores = update_scores(scores_path, artifacts, required_methods(Path(args.train_scores)))
    scores_path.write_text(json.dumps(scores, indent=2) + "\n")
    print(json.dumps({"slice": SLICE, "scores": str(scores_path), "artifacts": [str(p) for p in artifacts]}, indent=2))


if __name__ == "__main__":
    main()
