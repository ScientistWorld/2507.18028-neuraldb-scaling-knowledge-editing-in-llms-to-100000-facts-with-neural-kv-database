from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def with_leading_space(text: str) -> str:
    return text if text.startswith(" ") else f" {text}"


def convert_record(record: dict[str, Any]) -> dict[str, Any] | None:
    rewrite = record.get("requested_rewrite", {})
    subject = rewrite.get("subject")
    prompt_template = rewrite.get("prompt")
    target_new = rewrite.get("target_new", {}).get("str")
    target_true = rewrite.get("target_true", {}).get("str")
    paraphrases = record.get("paraphrase_prompts") or []
    neighborhoods = record.get("neighborhood_prompts") or []
    if not all([subject, prompt_template, target_new, target_true, paraphrases, neighborhoods]):
        return None
    prompt = prompt_template.format(subject)
    return {
        "id": f"counterfact_{int(record['case_id']):05d}",
        "subject": subject,
        "prompt": prompt,
        "paraphrase_prompts": paraphrases[:2],
        "neighborhood_prompt": neighborhoods[0],
        "neighborhood_prompts": neighborhoods[:5],
        "target_new": with_leading_space(target_new),
        "target_true": with_leading_space(target_true),
        "neighborhood_true": with_leading_space(target_true),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/downloads/counterfact.json")
    parser.add_argument("--output", default="data/neuraldb/counterfact_public_16.json")
    parser.add_argument("--limit", type=int, default=16)
    args = parser.parse_args()

    raw = json.loads(Path(args.input).read_text())
    converted = []
    for record in raw:
        item = convert_record(record)
        if item is not None:
            converted.append(item)
        if len(converted) >= args.limit:
            break
    if len(converted) < args.limit:
        raise RuntimeError(f"Only converted {len(converted)} records; requested {args.limit}")
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(converted, indent=2, ensure_ascii=True))
    print(json.dumps({"output": str(out), "records": len(converted)}, indent=2))


if __name__ == "__main__":
    main()
