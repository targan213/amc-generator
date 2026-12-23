"""
Generate a single AMC-style problem and print it to stdout.

Usage:
    python scripts/generate_one.py --topic geometry --difficulty 4
    python scripts/generate_one.py --topic algebra --difficulty 3 --concepts 'quadratics,discriminant'
    python scripts/generate_one.py --topic number_theory --difficulty 5 --n-examples 6 --dry-run

Generated problem is appended to data/generated/drafts.jsonl.
Pass --dry-run to skip the API call and output path.
Pass --flat to retrieve examples directly from amc_tagged.jsonl instead of ChromaDB
(useful while the vector index is being rebuilt).
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path

# Allow running directly or via `python scripts/generate_one.py`
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from amc_gen.config import settings
from amc_gen.generate import AMCGenerator

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s  %(message)s",
)


class _ChromaRetriever:
    """Retrieves via ChromaDB vector index (requires rebuilt index)."""
    def retrieve_similar(self, **kwargs):
        import amc_gen.retrieve as _m
        return _m.retrieve_similar(**kwargs)


class _FlatFileRetriever:
    """
    Retrieves examples directly from amc_tagged.jsonl by topic+difficulty.
    No vector index required — useful while ChromaDB is being rebuilt.
    """
    def __init__(self, jsonl_path: Path | None = None) -> None:
        path = jsonl_path or settings.data_processed / "amc_tagged.jsonl"
        self._records: list[dict] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                self._records.append(json.loads(line))

    def retrieve_similar(
        self,
        topic: str,
        difficulty: int,
        concepts: list[str] | None = None,
        n: int = 4,
        exclude_ids: list[str] | None = None,
    ) -> list[dict]:
        exclude = set(exclude_ids or [])
        pool = [
            r for r in self._records
            if r.get("topic") == topic
            and r.get("difficulty") == difficulty
            and r.get("source") not in exclude
        ]
        # Prefer records that share at least one concept if concepts are given
        if concepts and len(pool) >= n:
            concepts_lower = {c.lower() for c in concepts}
            scored = sorted(
                pool,
                key=lambda r: -len(concepts_lower & {c.lower() for c in r.get("concepts", [])}),
            )
            pool = scored

        chosen = pool[:n] if len(pool) >= n else pool
        results = []
        for r in chosen:
            concepts_list = r.get("concepts") or []
            results.append({
                "source":       r.get("source", ""),
                "document":     r.get("problem", ""),
                "topic":        r.get("topic", ""),
                "difficulty":   r.get("difficulty", 0),
                "subtopic":     r.get("subtopic", ""),
                "concepts_str": "|".join(concepts_list),
                "score":        1.0,
            })
        return results


# ── Pretty printer ─────────────────────────────────────────────────────────────

def _pretty_print(p: dict) -> None:
    sep = "-" * 60
    print()
    print(f"Topic      : {p['topic']}")
    print(f"Subtopic   : {p['subtopic']}")
    print(f"Difficulty : {p['difficulty']} / 5")
    print(f"Concepts   : {', '.join(p['concepts'])}")
    print()
    print("PROBLEM")
    print(sep)
    print(p["problem"])
    print()
    print("CHOICES")
    print(sep)
    for letter in ("A", "B", "C", "D", "E"):
        marker = " <-- ANSWER" if letter == p["answer"] else ""
        print(f"  ({letter})  {p['choices'][letter]}{marker}")
    print()
    print("SOLUTION")
    print(sep)
    print(p["solution"])
    print()
    print("GENERATOR NOTES")
    print(sep)
    print(p["generator_notes"])
    print()
    print("Source examples:")
    for sid in p["source_example_ids"]:
        print(f"  {sid}")
    print()


# ── CLI ────────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate one AMC-style problem with Claude.")
    p.add_argument("--topic", required=True,
                   help="e.g. geometry, algebra, number_theory, combinatorics, probability, trigonometry")
    p.add_argument("--difficulty", required=True, type=int, choices=range(1, 6), metavar="1-5")
    p.add_argument("--concepts", default=None,
                   help="Comma-separated concepts, e.g. 'inscribed angle,power of a point'")
    p.add_argument("--n-examples", type=int, default=4, dest="n_examples",
                   help="Number of retrieval examples to use (default: 4)")
    p.add_argument("--temperature", type=float, default=0.8,
                   help="Sampling temperature (default: 0.8)")
    p.add_argument("--model", default="claude-sonnet-4-6")
    p.add_argument("--output", type=Path, default=None,
                   help="JSONL file to append to (default: data/generated/drafts.jsonl)")
    p.add_argument("--flat", action="store_true",
                   help="Use flat-file retriever (no ChromaDB) — for use while index rebuilds")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the prompt that would be sent, then exit without calling the API")
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    concepts = (
        [c.strip() for c in args.concepts.split(",") if c.strip()]
        if args.concepts else None
    )

    output_path: Path = args.output or (settings.data_generated / "drafts.jsonl")

    if args.dry_run:
        from amc_gen.generate import _build_prompt, SYSTEM_PROMPT
        dummy_examples = [
            {
                "source": "example:1",
                "document": "<problem text would appear here>",
                "topic": args.topic,
                "difficulty": args.difficulty,
                "subtopic": "example subtopic",
                "concepts_str": ("|".join(concepts) if concepts else ""),
            }
        ]
        prompt = _build_prompt(args.topic, args.difficulty, concepts, dummy_examples)
        print("=== SYSTEM PROMPT ===")
        print(SYSTEM_PROMPT)
        print()
        print("=== USER PROMPT ===")
        print(prompt)
        return

    if args.flat:
        retriever = _FlatFileRetriever()
        print("Using flat-file retriever (ChromaDB index not required).")
    else:
        retriever = _ChromaRetriever()

    gen = AMCGenerator(retriever=retriever, model=args.model)

    print(f"Generating {args.topic} difficulty={args.difficulty} problem …")
    result = gen.generate(
        topic=args.topic,
        difficulty=args.difficulty,
        concepts=concepts,
        n_examples=args.n_examples,
        temperature=args.temperature,
    )

    if result is None:
        print("ERROR: generation failed — check logs above.", file=sys.stderr)
        sys.exit(1)

    _pretty_print(result)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(f"Appended to {output_path}")
    print(f"Total API cost this session: ${gen.total_cost:.4f}")


if __name__ == "__main__":
    main()
