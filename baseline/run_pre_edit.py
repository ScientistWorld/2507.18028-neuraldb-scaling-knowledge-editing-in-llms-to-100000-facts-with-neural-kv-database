from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.append(str(Path(__file__).resolve().parents[1] / "method"))
from neuraldb import score_fact  # only used by the baseline runner, never by eval


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="data/downloads/distilgpt2")
    parser.add_argument("--facts", default="data/neuraldb/counterfact_mini.json")
    parser.add_argument("--output-dir", default="outputs/pre_edit_counterfact_mini")
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()

    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    facts = json.loads(Path(args.facts).read_text())[: args.limit]
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True).to(device)
    model.eval()
    scores = [score_fact(model, tokenizer, fact, device) for fact in facts]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "predictions.json").write_text(
        json.dumps(
            {
                "experiment": "counterfact_mini",
                "model": "distilgpt2",
                "method": "pre_edit",
                "baseline": scores,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
