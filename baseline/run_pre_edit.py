#!/usr/bin/env python3
"""Unedited-model baseline: an empty edit artifact for every experiment."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.edit_artifact import write_edit_artifact  # noqa: E402

EXPERIMENTS = ("counterfact_2k", "counterfact_10k")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-root", default=str(ROOT / "outputs/pre_edit"))
    args = ap.parse_args()
    for exp in EXPERIMENTS:
        out = write_edit_artifact(Path(args.output_root) / exp, exp, extra={"method": "pre_edit"})
        print(out)


if __name__ == "__main__":
    main()
