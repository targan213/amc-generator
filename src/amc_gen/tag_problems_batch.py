"""
Tag AMC problems via Anthropic's Message Batches API (~50% cheaper, async).

Two-step workflow:
  1. Submit:  python -m amc_gen.tag_problems_batch submit [--yes]
  2. Collect: python -m amc_gen.tag_problems_batch collect

The batch ID is saved to data/processed/.batch_id so you can close the terminal
between steps. Results arrive within 1–24 hours.

Resumable: already-tagged sources are skipped on re-submit.
"""

import argparse
import json
import re
import sys
from pathlib import Path

import anthropic
from pydantic import ValidationError

from .config import settings
from .tag_problems import (
    AVG_INPUT_TOKENS,
    AVG_OUTPUT_TOKENS,
    SYSTEM_PROMPT,
    TagResponse,
    build_user_prompt,
    extract_json,
    load_tagged_sources,
)

# ── Batch pricing (50% off standard) ─────────────────────────────────────────

MODEL = "claude-sonnet-4-6"
PRICE_INPUT_PER_1K  = 0.0015   # $ / 1 000 input tokens
PRICE_OUTPUT_PER_1K = 0.0075   # $ / 1 000 output tokens

BATCH_ID_FILE = Path("data/processed/.batch_id")
ID_MAP_FILE   = Path("data/processed/.batch_id_map.json")

# ── Paths ─────────────────────────────────────────────────────────────────────

DEFAULT_INPUT  = Path("data/processed/amc_clean.jsonl")
DEFAULT_OUTPUT = Path("data/processed/amc_tagged.jsonl")

# ── Submit ────────────────────────────────────────────────────────────────────

def submit(input_path: Path, output_path: Path, yes: bool) -> None:
    records = [
        json.loads(l)
        for l in input_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]

    already_tagged = load_tagged_sources(output_path)
    untagged = [r for r in records if not r.get("topic") and r["source"] not in already_tagged]

    if not untagged:
        print("Nothing to tag — all problems already have a topic.")
        return

    n = len(untagged)
    ic = n * AVG_INPUT_TOKENS  * PRICE_INPUT_PER_1K  / 1000
    oc = n * AVG_OUTPUT_TOKENS * PRICE_OUTPUT_PER_1K / 1000
    print(f"\nBatch cost estimate for {n:,} problems:")
    print(f"  Input  : {n * AVG_INPUT_TOKENS:,} tokens  × ${PRICE_INPUT_PER_1K}/1K  = ${ic:.2f}")
    print(f"  Output : {n * AVG_OUTPUT_TOKENS:,} tokens  × ${PRICE_OUTPUT_PER_1K}/1K = ${oc:.2f}")
    print(f"  Total  : ${ic + oc:.2f}  (batch rate, ~50% off streaming)")
    print(f"  Model  : {MODEL}")
    print()

    if not yes:
        print("Dry run — pass --yes to submit the batch.")
        return

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    def _safe_id(source: str, idx: int) -> str:
        # Batch API allows only [a-zA-Z0-9_-], max 64 chars
        safe = re.sub(r"[^a-zA-Z0-9_-]", "_", source)
        return safe[:60] + f"_{idx:04d}"

    requests = []
    for idx, record in enumerate(untagged):
        user_prompt = build_user_prompt(
            record["problem"],
            record.get("solution"),
            record.get("problem_number"),
        )
        requests.append(
            anthropic.types.message_create_params.MessageCreateParamsNonStreaming(
                custom_id=_safe_id(record["source"], idx),
                params={
                    "model": MODEL,
                    "max_tokens": 256,
                    "system": SYSTEM_PROMPT,
                    "messages": [{"role": "user", "content": user_prompt}],
                },
            )
        )

    # Save custom_id → original source mapping so collect() can merge correctly
    id_map = {_safe_id(r["source"], i): r["source"] for i, r in enumerate(untagged)}
    ID_MAP_FILE.parent.mkdir(parents=True, exist_ok=True)
    ID_MAP_FILE.write_text(json.dumps(id_map), encoding="utf-8")

    print(f"Submitting batch of {n:,} requests …")
    batch = client.messages.batches.create(requests=requests)

    BATCH_ID_FILE.parent.mkdir(parents=True, exist_ok=True)
    BATCH_ID_FILE.write_text(batch.id, encoding="utf-8")

    print(f"Batch submitted!  ID: {batch.id}")
    print(f"Status: {batch.processing_status}")
    print(f"Saved batch ID to {BATCH_ID_FILE}")
    print()
    print("Run the following when results are ready (usually 1–24 hours):")
    print(f"  python -m amc_gen.tag_problems_batch collect")


# ── Collect ───────────────────────────────────────────────────────────────────

def collect(output_path: Path, batch_id: str | None = None) -> None:
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    if not batch_id:
        if not BATCH_ID_FILE.exists():
            sys.exit(f"No batch ID found at {BATCH_ID_FILE}. Pass --batch-id explicitly.")
        batch_id = BATCH_ID_FILE.read_text(encoding="utf-8").strip()

    print(f"Checking batch {batch_id} …")
    batch = client.messages.batches.retrieve(batch_id)
    print(f"Status           : {batch.processing_status}")
    print(f"Request counts   : {batch.request_counts}")

    if batch.processing_status != "ended":
        print("\nBatch not finished yet — try again later.")
        return

    # Load custom_id → original source mapping saved at submit time
    id_map: dict[str, str] = {}
    if ID_MAP_FILE.exists():
        id_map = json.loads(ID_MAP_FILE.read_text(encoding="utf-8"))

    # Load existing tagged sources so we can merge without overwriting
    already_tagged = load_tagged_sources(output_path)

    # Load original clean records keyed by source for field merging
    clean_path = DEFAULT_INPUT
    source_to_record: dict[str, dict] = {}
    if clean_path.exists():
        for l in clean_path.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                source_to_record[r["source"]] = r

    output_path.parent.mkdir(parents=True, exist_ok=True)

    succeeded = failed = skipped = 0

    with open(output_path, "a", encoding="utf-8") as f:
        for result in client.messages.batches.results(batch_id):
            # Resolve sanitized custom_id back to original source string
            source = id_map.get(result.custom_id, result.custom_id)

            if source in already_tagged:
                skipped += 1
                continue

            if result.result.type != "succeeded":
                print(f"  FAILED  {source}: {result.result.type}")
                failed += 1
                continue

            raw_text = result.result.message.content[0].text
            try:
                data = json.loads(extract_json(raw_text))
                tag = TagResponse(**data)
            except (json.JSONDecodeError, ValidationError) as exc:
                print(f"  BAD JSON  {source}: {exc}")
                failed += 1
                continue

            base = source_to_record.get(source, {"source": source})
            merged = dict(base)
            merged["topic"]      = tag.topic
            merged["subtopic"]   = tag.subtopic
            merged["concepts"]   = tag.concepts
            merged["difficulty"] = tag.difficulty

            f.write(json.dumps(merged, ensure_ascii=False) + "\n")
            succeeded += 1

    print(f"\nResults written to {output_path}")
    print(f"  Succeeded : {succeeded:,}")
    print(f"  Failed    : {failed:,}")
    print(f"  Skipped   : {skipped:,}  (already tagged)")

    if succeeded > 0:
        BATCH_ID_FILE.unlink(missing_ok=True)
        print(f"Cleared {BATCH_ID_FILE}")


# ── Status ────────────────────────────────────────────────────────────────────

def status(batch_id: str | None = None) -> None:
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    if not batch_id:
        if not BATCH_ID_FILE.exists():
            sys.exit(f"No batch ID at {BATCH_ID_FILE}. Pass --batch-id explicitly.")
        batch_id = BATCH_ID_FILE.read_text(encoding="utf-8").strip()

    batch = client.messages.batches.retrieve(batch_id)
    counts = batch.request_counts
    print(f"Batch ID : {batch_id}")
    print(f"Status   : {batch.processing_status}")
    print(f"Counts   : processing={counts.processing}  succeeded={counts.succeeded}"
          f"  errored={counts.errored}  canceled={counts.canceled}")
    if batch.processing_status == "ended":
        print("Ready — run:  python -m amc_gen.tag_problems_batch collect")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Tag AMC problems via Anthropic Batch API (50% cheaper, async)."
    )
    sub = p.add_subparsers(dest="command", required=True)

    # submit
    s = sub.add_parser("submit", help="Build and submit a batch to Anthropic")
    s.add_argument("--input",  type=Path, default=DEFAULT_INPUT)
    s.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    s.add_argument("--yes", action="store_true",
                   help="Actually submit (shows cost estimate without --yes)")

    # collect
    c = sub.add_parser("collect", help="Download results and write tagged JSONL")
    c.add_argument("--output",   type=Path, default=DEFAULT_OUTPUT)
    c.add_argument("--batch-id", type=str, default=None,
                   help="Override batch ID (default: reads from .batch_id file)")

    # status
    t = sub.add_parser("status", help="Check batch processing status")
    t.add_argument("--batch-id", type=str, default=None)

    return p.parse_args()


def main() -> None:
    args = _parse_args()
    if args.command == "submit":
        submit(args.input, args.output, args.yes)
    elif args.command == "collect":
        collect(args.output, getattr(args, "batch_id", None))
    elif args.command == "status":
        status(getattr(args, "batch_id", None))


if __name__ == "__main__":
    main()
