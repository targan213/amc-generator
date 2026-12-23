"""
Normalize raw JSONL records into validated AMCProblem objects.

Usage:
    python -m amc_gen.clean_dataset --input data/raw --output data/processed/amc_clean.jsonl
"""

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from pydantic import ValidationError

from .schema import AMCProblem

# ── LaTeX normalisation ───────────────────────────────────────────────────────

# Inline math delimiters: \( ... \) → $ ... $
_INLINE_OPEN  = re.compile(r'\\\(')
_INLINE_CLOSE = re.compile(r'\\\)')

# Display math delimiters: \[ ... \] → $$ ... $$
_DISPLAY_OPEN  = re.compile(r'\\\[')
_DISPLAY_CLOSE = re.compile(r'\\\]')

# Spacing/style commands that add no content
_STRIP_COMMANDS = re.compile(
    r'\\(?:displaystyle|textstyle|scriptstyle|scriptscriptstyle)\s*'
)


def normalize_latex(text: str) -> str:
    text = _INLINE_OPEN.sub('$', text)
    text = _INLINE_CLOSE.sub('$', text)
    text = _DISPLAY_OPEN.sub('$$', text)
    text = _DISPLAY_CLOSE.sub('$$', text)
    text = _STRIP_COMMANDS.sub('', text)
    return text.strip()


# ── Answer-choice extraction ──────────────────────────────────────────────────

# Matches both plain "(A)" and LaTeX "\textbf{(A)}" or "\textbf{(A) }" markers.
_CHOICE_MARKER = re.compile(
    r'(?:'
    r'\\textbf\s*\{\s*\(([A-E])\)\s*\}'   # \textbf{(A)}
    r'|'
    r'(?<![A-Za-z])\(([A-E])\)(?![A-Za-z])'  # bare (A), not inside a word
    r')'
)

# Junk between a choice marker and its text
_CHOICE_PREFIX_JUNK = re.compile(r'^[\s\\]+(?:quad|qquad|,|;)*\s*')


def extract_choices(text: str) -> dict[str, str] | None:
    """Return {"A": ..., "B": ..., "C": ..., "D": ..., "E": ...} or None."""
    markers = list(_CHOICE_MARKER.finditer(text))
    # Need at least A–E (5 markers); grab only the first occurrence of each letter
    seen: dict[str, int] = {}   # label → match index
    ordered: list[tuple[str, int, int]] = []  # (label, start, end)

    for m in markers:
        label = m.group(1) or m.group(2)
        if label not in seen:
            seen[label] = len(ordered)
            ordered.append((label, m.start(), m.end()))

    if not {"A", "B", "C", "D", "E"}.issubset({lbl for lbl, *_ in ordered}):
        return None

    # Keep only A–E in order
    ordered = [(lbl, s, e) for lbl, s, e in ordered if lbl in "ABCDE"]
    ordered.sort(key=lambda x: x[1])

    choices: dict[str, str] = {}
    for i, (label, _, marker_end) in enumerate(ordered):
        next_start = ordered[i + 1][1] if i + 1 < len(ordered) else len(text)
        raw = text[marker_end:next_start]
        raw = _CHOICE_PREFIX_JUNK.sub('', raw)
        # Strip trailing LaTeX spacing
        raw = re.sub(r'[\s\\]*(?:quad|qquad)[\s\\]*$', '', raw).strip()
        choices[label] = raw

    return choices if len(choices) == 5 else None


# ── Boxed-answer extraction ───────────────────────────────────────────────────

# Matches \boxed{...} with balanced single-level braces
_BOXED = re.compile(r'\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}')

# Text commands wrapping a letter: \text{A}, \textbf{A}, \mathbf{A}
_TEXT_WRAP = re.compile(r'\\(?:text|textbf|mathbf|mathrm)\{([A-E])\}')


def extract_boxed_answer(solution: str) -> str | None:
    """Return the last \\boxed{} value that is a single letter A–E, else None."""
    for m in reversed(list(_BOXED.finditer(solution))):
        content = m.group(1).strip()
        if content in ("A", "B", "C", "D", "E"):
            return content
        tw = _TEXT_WRAP.match(content)
        if tw:
            return tw.group(1)
    return None


# ── Competition metadata ──────────────────────────────────────────────────────

_CONTEST_RE = re.compile(
    r'(?P<year>\d{4})\s+AMC\s*(?P<grade>10|12)\s*(?P<version>[AB])?',
    re.IGNORECASE,
)


def parse_contest_meta(raw: dict) -> dict:
    """Extract competition, version, year, problem_number from a raw record."""
    out: dict = {}

    # Use pre-parsed fields if present
    contest: str = raw.get("contest") or ""
    m = re.match(r'AMC(10|12)([AB])?', contest, re.IGNORECASE)
    if m:
        out["competition"] = f"AMC {m.group(1)}"
        if m.group(2):
            out["version"] = m.group(2).upper()

    if raw.get("year"):
        out["year"] = int(raw["year"])
    if raw.get("problem_number"):
        out["problem_number"] = int(raw["problem_number"])

    # Fall back to text scan if we still don't have a competition
    if "competition" not in out:
        for field in ("statement", "solution"):
            text = raw.get(field) or ""
            fm = _CONTEST_RE.search(text)
            if fm:
                out["competition"] = f"AMC {fm.group('grade')}"
                out["year"] = int(fm.group("year"))
                if fm.group("version"):
                    out["version"] = fm.group("version").upper()
                break

    return out


# ── Map HF topic name to our canonical list ───────────────────────────────────

_HF_TOPIC_MAP = {
    "Algebra": "Algebra",
    "Counting & Probability": "Counting & Probability",
    "Geometry": "Geometry",
    "Intermediate Algebra": "Intermediate Algebra",
    "Number Theory": "Number Theory",
    "Prealgebra": "Prealgebra",
    "Precalculus": "Precalculus",
}


# ── Core record cleaner ───────────────────────────────────────────────────────

def clean_record(raw: dict) -> AMCProblem:
    """
    Raise ValidationError (Pydantic) or ValueError on bad data.
    topic / subtopic / concepts / difficulty are intentionally left None —
    they will be filled in Step 3.3 (tag_problems.py).
    """
    statement: str = raw.get("statement") or raw.get("problem") or ""
    solution: str  = raw.get("solution") or ""

    statement = normalize_latex(statement)
    solution  = normalize_latex(solution)

    choices  = extract_choices(statement)
    answer   = extract_boxed_answer(solution) if solution else None
    meta     = parse_contest_meta(raw)

    # hf_type carries the topic name; leave None per instructions
    # (we keep it available as raw data but don't validate here)

    return AMCProblem(
        source         = raw.get("source") or raw.get("id") or "",
        competition    = meta.get("competition"),
        version        = meta.get("version"),
        year           = meta.get("year"),
        problem_number = meta.get("problem_number"),
        problem        = statement,
        choices        = choices,
        answer         = answer,
        solution       = solution or None,
        # tagging deferred
        topic          = None,
        subtopic       = None,
        concepts       = [],
        difficulty     = None,
    )


# ── Pipeline ──────────────────────────────────────────────────────────────────

def run(input_dir: Path, output_path: Path) -> None:
    rejected_path = output_path.parent.parent / "rejected" / "amc_rejected.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rejected_path.parent.mkdir(parents=True, exist_ok=True)

    raw_files = sorted(input_dir.glob("*.jsonl"))
    if not raw_files:
        print(f"No .jsonl files found in {input_dir}")
        return

    total = clean = 0
    rejection_reasons: dict[str, int] = defaultdict(int)
    by_year: dict[int, int] = defaultdict(int)
    by_competition: dict[str, int] = defaultdict(int)

    with open(output_path, "w", encoding="utf-8") as f_clean, \
         open(rejected_path, "w", encoding="utf-8") as f_rej:

        for raw_file in raw_files:
            print(f"Processing {raw_file.name} …")
            for line in raw_file.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                total += 1
                raw = json.loads(line)

                try:
                    record = clean_record(raw)
                except (ValidationError, ValueError) as exc:
                    reason = _first_error(exc)
                    rejection_reasons[reason] += 1
                    raw["rejection_reason"] = reason
                    f_rej.write(json.dumps(raw, ensure_ascii=False) + "\n")
                    continue

                f_clean.write(record.model_dump_json() + "\n")
                clean += 1
                if record.year:
                    by_year[record.year] += 1
                comp = record.competition or "unknown"
                ver  = record.version or ""
                by_competition[f"{comp}{ver}"] += 1

    _print_summary(total, clean, rejection_reasons, by_year, by_competition,
                   output_path, rejected_path)


def _first_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        e = exc.errors()[0]
        field = ".".join(str(x) for x in e["loc"])
        return f"{field}: {e['msg']}"
    return str(exc)


def _print_summary(
    total: int,
    clean: int,
    rejection_reasons: dict,
    by_year: dict,
    by_competition: dict,
    output_path: Path,
    rejected_path: Path,
) -> None:
    rejected = total - clean
    print(f"\n{'='*60}")
    print(f"Total in  : {total:>6,}")
    print(f"Clean     : {clean:>6,}  → {output_path}")
    print(f"Rejected  : {rejected:>6,}  → {rejected_path}")

    if rejection_reasons:
        print("\nRejections by reason:")
        for reason, count in sorted(rejection_reasons.items(), key=lambda x: -x[1]):
            print(f"  {count:>5}  {reason}")

    if by_competition:
        print("\nClean problems by competition:")
        for comp, count in sorted(by_competition.items()):
            print(f"  {comp or 'unknown':<12}  {count:>5,}")

    if by_year:
        print("\nClean problems by year:")
        for year in sorted(by_year):
            print(f"  {year}  {by_year[year]:>5,}")

    print("=" * 60)


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Clean raw AMC JSONL files into validated AMCProblem records."
    )
    p.add_argument(
        "--input", type=Path, default=Path("data/raw"),
        help="Directory containing raw *.jsonl files (default: data/raw)",
    )
    p.add_argument(
        "--output", type=Path, default=Path("data/processed/amc_clean.jsonl"),
        help="Destination file for clean records (default: data/processed/amc_clean.jsonl)",
    )
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run(args.input, args.output)
