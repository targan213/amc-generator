"""Convert raw scraped HTML/text files in data/raw/ into clean JSONL in data/processed/."""
import json
from pathlib import Path

from .config import settings
from .schema import Problem


def clean_raw_files() -> None:
    raise NotImplementedError("Implement parsing logic for your raw data format.")


if __name__ == "__main__":
    clean_raw_files()
