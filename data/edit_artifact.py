"""Writer for the gym's declarative edit-artifact format (``kv-edit-v1``).

Any editing method submits, per experiment, a directory
``outputs/<method>/<experiment>/`` containing ``edit.json`` and up to two
safetensors files.  The evaluator applies the artifact to the fixed base model
itself; see briefing/evaluation.md for the full specification.  This helper is
a convenience for writers; the evaluators do not import it.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import Any

FORMAT = "kv-edit-v1"
BASE_MODEL = "distilgpt2"


def write_edit_artifact(
    out_dir: str | Path,
    experiment: str,
    modules: list[dict[str, Any]] | None = None,
    tensors: dict[str, Any] | None = None,
    parameter_overrides: dict[str, Any] | None = None,
    link_tensors_from: str | Path | None = None,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Write ``edit.json`` (+ tensors) into ``out_dir`` (replacing its contents).

    ``link_tensors_from`` reuses an existing ``tensors.safetensors`` (hard link,
    falling back to a copy) instead of writing ``tensors``.
    """
    from safetensors.torch import save_file

    out = Path(out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    spec: dict[str, Any] = {
        "format": FORMAT,
        "base_model": BASE_MODEL,
        "experiment": experiment,
        "parameter_overrides": None,
        "tensors": None,
        "modules": list(modules or []),
    }
    if link_tensors_from is not None:
        src = Path(link_tensors_from)
        try:
            os.link(src, out / "tensors.safetensors")
        except OSError:
            shutil.copyfile(src, out / "tensors.safetensors")
        spec["tensors"] = "tensors.safetensors"
    elif tensors:
        save_file({k: v.detach().contiguous().cpu() for k, v in tensors.items()}, str(out / "tensors.safetensors"))
        spec["tensors"] = "tensors.safetensors"
    if parameter_overrides:
        save_file(
            {k: v.detach().contiguous().cpu() for k, v in parameter_overrides.items()},
            str(out / "weights.safetensors"),
        )
        spec["parameter_overrides"] = "weights.safetensors"
    if extra:
        spec["info"] = extra
    (out / "edit.json").write_text(json.dumps(spec, indent=2) + "\n")
    return out


def load_requests(path: str | Path) -> list[dict[str, Any]]:
    return json.loads(Path(path).read_text())
