"""
Tag cleaned AMC problems with topic, subtopic, concepts, and difficulty via Claude.

Usage:
    python -m amc_gen.tag_problems [--yes] [--input FILE] [--output FILE] [--concurrency N]

--yes is required to actually send API requests (cost estimate is shown first).
Interrupted runs can be resumed: already-tagged problems are skipped on restart.
"""

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Literal

import anthropic
from pydantic import BaseModel, ValidationError, field_validator
from tqdm import tqdm

from .config import settings

# ── Pricing constants ────────────────────────────────────────────────────────
# Haiku 4.5: $0.80/M input, $4.00/M output  → ~$9 for 12k problems
# Sonnet 4.6: $3.00/M input, $15.00/M output → ~$36 for 12k problems

MODEL = "claude-sonnet-4-6"
PRICE_INPUT_PER_1K  = 0.003   # $ / 1 000 input tokens
PRICE_OUTPUT_PER_1K = 0.015   # $ / 1 000 output tokens

# Measured averages from the cleaned dataset:
AVG_INPUT_TOKENS  = 350   # system + user prompt per problem
AVG_OUTPUT_TOKENS = 120   # JSON response

# ── Prompts ───────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are an expert on AMC 10 and AMC 12 math competitions. "
    "Given a problem and its solution, classify it precisely. "
    "Return ONLY valid JSON matching the requested schema. "
    "Do not include any prose, markdown code fences, or text outside the JSON object."
)


def build_user_prompt(problem: str, solution: str | None, problem_number: int | None) -> str:
    pnum_hint = str(problem_number) if problem_number else "unknown"
    sol_block = f"\nSolution:\n{solution}" if solution else ""
    return (
        f"Classify this competition math problem.\n\n"
        f"Problem:\n{problem}"
        f"{sol_block}\n\n"
        f"Return a JSON object with exactly these keys:\n"
        f'- "topic": one of ["algebra", "geometry", "number_theory", '
        f'"combinatorics", "probability", "trigonometry"]\n'
        f'- "subtopic": a 2-5 word phrase (e.g. "inscribed circles", '
        f'"modular arithmetic")\n'
        f'- "concepts": list of 2-5 specific mathematical techniques needed\n'
        f'- "difficulty": integer 1-5 where 1-2 = problems 1-10, '
        f'3 = problems 11-20, 4-5 = problems 21-25 on a 25-problem test. '
        f'Problem number hint: {pnum_hint} (trust your own judgment above this hint)\n'
    )


# ── Tag response model ────────────────────────────────────────────────────────

VALID_TOPICS = Literal[
    "algebra", "geometry", "number_theory",
    "combinatorics", "probability", "trigonometry",
]


class TagResponse(BaseModel):
    topic: VALID_TOPICS
    subtopic: str
    concepts: list[str]
    difficulty: int

    @field_validator("difficulty")
    @classmethod
    def check_difficulty(cls, v: int) -> int:
        if v not in range(1, 6):
            raise ValueError(f"difficulty must be 1-5, got {v}")
        return v

    @field_validator("concepts")
    @classmethod
    def check_concepts(cls, v: list[str]) -> list[str]:
        if not (2 <= len(v) <= 5):
            raise ValueError(f"concepts must have 2-5 items, got {len(v)}")
        return v

    @field_validator("subtopic")
    @classmethod
    def check_subtopic(cls, v: str) -> str:
        words = v.strip().split()
        if not (2 <= len(words) <= 5):
            raise ValueError(f"subtopic must be 2-5 words, got {len(words)}: {v!r}")
        return v.strip()


# ── JSON extraction ───────────────────────────────────────────────────────────

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_BRACE_RE = re.compile(r"\{.*\}", re.DOTALL)


def extract_json(text: str) -> str:
    m = _FENCE_RE.search(text)
    if m:
        return m.group(1)
    m = _BRACE_RE.search(text)
    if m:
        return m.group(0)
    return text


# ── Claude call with exponential backoff ──────────────────────────────────────

async def _call_api(
    client: anthropic.AsyncAnthropic,
    user_prompt: str,
    max_retries: int = 5,
) -> str:
    """Return Claude's raw text, retrying on rate-limit errors."""
    delay = 1.0
    for attempt in range(max_retries):
        try:
            response = await client.messages.create(
                model=MODEL,
                max_tokens=256,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return response.content[0].text
        except anthropic.RateLimitError:
            if attempt == max_retries - 1:
                raise
            await asyncio.sleep(delay)
            delay *= 2
        except anthropic.APIStatusError as e:
            # Surface non-rate-limit errors immediately
            raise RuntimeError(f"API error {e.status_code}: {e.message}") from e
    raise RuntimeError("Unreachable")


async def tag_one(
    client: anthropic.AsyncAnthropic,
    record: dict,
    semaphore: asyncio.Semaphore,
) -> dict | None:
    """
    Tag a single record. Returns the record dict with tag fields filled in,
    or None if classification fails after one retry.
    """
    async with semaphore:
        user_prompt = build_user_prompt(
            record["problem"],
            record.get("solution"),
            record.get("problem_number"),
        )
        for attempt in range(2):   # retry once on bad JSON
            try:
                raw = await _call_api(client, user_prompt)
                data = json.loads(extract_json(raw))
                tag = TagResponse(**data)
            except (json.JSONDecodeError, ValidationError):
                if attempt == 1:
                    return None   # give up after one retry
                continue          # retry
            else:
                break

        tagged = dict(record)
        tagged["topic"]      = tag.topic
        tagged["subtopic"]   = tag.subtopic
        tagged["concepts"]   = tag.concepts
        tagged["difficulty"] = tag.difficulty
        return tagged


# ── Resume support ────────────────────────────────────────────────────────────

def load_tagged_sources(output_path: Path) -> set[str]:
    """Return the set of `source` values already written to the output file."""
    if not output_path.exists():
        return set()
    tagged: set[str] = set()
    for line in output_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                tagged.add(json.loads(line)["source"])
            except (json.JSONDecodeError, KeyError):
                pass
    return tagged


# ── Cost estimation ───────────────────────────────────────────────────────────

def estimate_cost(n: int) -> tuple[float, float, float]:
    """Return (input_cost, output_cost, total_cost) in USD."""
    input_cost  = n * AVG_INPUT_TOKENS  * PRICE_INPUT_PER_1K  / 1000
    output_cost = n * AVG_OUTPUT_TOKENS * PRICE_OUTPUT_PER_1K / 1000
    return input_cost, output_cost, input_cost + output_cost


# ── Main async runner ─────────────────────────────────────────────────────────

async def run_async(
    input_path: Path,
    output_path: Path,
    concurrency: int,
    limit: int | None = None,
) -> None:
    records = [
        json.loads(line)
        for line in input_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    already_tagged = load_tagged_sources(output_path)
    untagged = [r for r in records if not r.get("topic") and r["source"] not in already_tagged]
    if limit:
        untagged = untagged[:limit]

    print(f"  Total problems    : {len(records):,}")
    print(f"  Already tagged    : {len(already_tagged):,}")
    print(f"  To tag this run   : {len(untagged):,}"
          + (f"  (limited to {limit})" if limit else ""))

    if not untagged:
        print("Nothing left to tag.")
        return

    client = anthropic.AsyncAnthropic(api_key=settings.anthropic_api_key)
    semaphore = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    written = 0
    failed = 0

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "a", encoding="utf-8") as f, \
         tqdm(total=len(untagged), desc="Tagging", unit="prob") as pbar:

        async def process(record: dict) -> None:
            nonlocal written, failed
            result = await tag_one(client, record, semaphore)
            async with write_lock:
                if result:
                    f.write(json.dumps(result, ensure_ascii=False) + "\n")
                    written += 1
                    if written % 20 == 0:
                        f.flush()
                else:
                    failed += 1
            pbar.update(1)

        await asyncio.gather(*[process(r) for r in untagged])

    print(f"\nTagged   : {written:,}")
    print(f"Failed   : {failed:,}")
    print(f"Output   : {output_path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Tag cleaned AMC problems using Claude."
    )
    p.add_argument(
        "--input", type=Path,
        default=Path("data/processed/amc_clean.jsonl"),
        help="Clean JSONL to read (default: data/processed/amc_clean.jsonl)",
    )
    p.add_argument(
        "--output", type=Path,
        default=Path("data/processed/amc_tagged.jsonl"),
        help="Tagged JSONL to write/append (default: data/processed/amc_tagged.jsonl)",
    )
    p.add_argument(
        "--concurrency", type=int, default=10,
        help="Concurrent Claude requests (default: 10)",
    )
    p.add_argument(
        "--limit", type=int, default=None,
        help="Only tag the first N untagged problems (useful for test runs)",
    )
    p.add_argument(
        "--yes", action="store_true",
        help="Confirm spend and actually send API requests",
    )
    return p.parse_args()


def main() -> None:
    args = _parse_args()

    if not args.input.exists():
        sys.exit(f"Input not found: {args.input}")

    records = [
        json.loads(l) for l in args.input.read_text(encoding="utf-8").splitlines() if l.strip()
    ]
    already_tagged = load_tagged_sources(args.output)
    n_to_tag = sum(1 for r in records if not r.get("topic") and r["source"] not in already_tagged)
    n_effective = min(n_to_tag, args.limit) if args.limit else n_to_tag

    ic, oc, total = estimate_cost(n_effective)
    print(f"\nCost estimate for {n_effective:,} problems"
          + (f" (--limit {args.limit} of {n_to_tag:,} untagged)" if args.limit else "") + ":")
    print(f"  Input  : {n_effective * AVG_INPUT_TOKENS:,} tokens  × ${PRICE_INPUT_PER_1K}/1K  = ${ic:.4f}")
    print(f"  Output : {n_effective * AVG_OUTPUT_TOKENS:,} tokens  × ${PRICE_OUTPUT_PER_1K}/1K = ${oc:.4f}")
    print(f"  Total  : ${total:.4f}  (conservative estimate)")
    print(f"  Model  : {MODEL}  |  concurrency: {args.concurrency}")
    print()

    if not args.yes:
        print("Dry run — pass --yes to send API requests and incur this cost.")
        return

    asyncio.run(run_async(args.input, args.output, args.concurrency, args.limit))


if __name__ == "__main__":
    main()
