"""Dump approved generated problems as a question bank (JSONL + optional PDF)."""
import json
from pathlib import Path

from .config import settings
from .schema import GeneratedProblem


def export_bank(problems: list[GeneratedProblem], out_path: Path | None = None) -> Path:
    out_path = out_path or settings.data_generated / "question_bank.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        for p in problems:
            f.write(p.model_dump_json() + "\n")
    return out_path
