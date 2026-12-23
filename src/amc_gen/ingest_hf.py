"""
Download EleutherAI/hendrycks_math from Hugging Face and save the full
competition-math corpus to data/raw/hf_amc.jsonl.

The original hendrycks/competition_math was DMCA-taken down.
EleutherAI/hendrycks_math is the accessible MIT-licensed mirror with an
identical schema (problem, solution, level, type), structured as 7 named
subsets (one per math subject).

The dataset does NOT label individual problems by competition name in the
text, so an AMC-mention regex is applied as a best-effort enricher for the
handful of problems that do mention their source.  All 12 500 problems are
saved; they are all legitimate competition-math problems suitable for the
retrieval index.

Run:
    uv run python -m amc_gen.ingest_hf
"""

import json
import re
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm

from .config import settings

# ---------------------------------------------------------------------------
# Best-effort competition-source parser
# ---------------------------------------------------------------------------

_AMC_RE = re.compile(
    r"""
    (?:
        (?P<year1>\d{4})\s+AMC\s*(?P<grade1>10|12)(?P<variant1>[AB])?
        |
        AMC\s*(?P<grade2>10|12)(?P<variant2>[AB])?\s+(?P<year2>\d{4})
        |
        AMC\s*(?P<grade3>10|12)(?P<variant3>[AB])?
    )
    """,
    re.VERBOSE | re.IGNORECASE,
)

_PROBLEM_NUM_RE = re.compile(r"[Pp]roblem\s*#?\s*(\d+)")

# Difficulty heuristic when no competition grade is known
_LEVEL_TO_DIFFICULTY = {
    1: "AMC10_easy",
    2: "AMC10_easy",
    3: "AMC10_medium",
    4: "AMC12_medium",
    5: "AMC12_hard",
}
_LEVEL_TO_DIFFICULTY_10 = {1: "AMC10_easy", 2: "AMC10_easy",
                            3: "AMC10_medium", 4: "AMC10_hard", 5: "AMC10_hard"}
_LEVEL_TO_DIFFICULTY_12 = {1: "AMC12_easy", 2: "AMC12_easy",
                            3: "AMC12_medium", 4: "AMC12_hard", 5: "AMC12_hard"}


def _parse_amc_meta(text: str) -> dict:
    m = _AMC_RE.search(text)
    if not m:
        return {}
    year = m.group("year1") or m.group("year2")
    grade = m.group("grade1") or m.group("grade2") or m.group("grade3")
    variant = m.group("variant1") or m.group("variant2") or m.group("variant3") or ""
    result: dict = {"grade": int(grade)}
    if year:
        result["year"] = int(year)
    if variant:
        result["variant"] = variant.upper()
    pnum = _PROBLEM_NUM_RE.search(text)
    if pnum:
        result["problem_number"] = int(pnum.group(1))
    return result


def _record_from_row(row: dict, subset: str, idx: int) -> dict:
    problem_text: str = row.get("problem", "")
    solution_text: str = row.get("solution", "")
    level_str: str = row.get("level", "")
    level_num = int(level_str.split()[-1]) if level_str and level_str[-1].isdigit() else 0

    # Best-effort: try to find a competition name in the text
    meta = _parse_amc_meta(problem_text) or _parse_amc_meta(solution_text)
    grade = meta.get("grade")
    variant = meta.get("variant", "")

    if grade == 10:
        contest = f"AMC10{variant}"
        difficulty = _LEVEL_TO_DIFFICULTY_10.get(level_num, "AMC10_medium")
    elif grade == 12:
        contest = f"AMC12{variant}"
        difficulty = _LEVEL_TO_DIFFICULTY_12.get(level_num, "AMC12_medium")
    else:
        contest = None
        difficulty = _LEVEL_TO_DIFFICULTY.get(level_num, "AMC10_medium")

    return {
        "id": f"hf_{subset}_{idx:05d}",
        "source": f"EleutherAI/hendrycks_math/{subset}:{idx}",
        "year": meta.get("year"),
        "contest": contest,
        "problem_number": meta.get("problem_number"),
        "statement": problem_text,
        "answer_choices": None,   # not present in this dataset
        "answer": None,           # embedded in solution prose, not extracted
        "solution": solution_text,
        "topics": [row.get("type", "")],
        "difficulty": difficulty,
        "hf_level": level_str,
        "hf_type": row.get("type", ""),
    }


_HF_SUBSETS = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]

_HF_DATASET = "EleutherAI/hendrycks_math"


def ingest(out_path: Path | None = None) -> Path:
    out_path = out_path or settings.data_raw / "hf_amc.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading {_HF_DATASET} — {len(_HF_SUBSETS)} subsets …")

    records: list[dict] = []
    level_counts: dict[str, int] = defaultdict(int)
    subject_counts: dict[str, int] = defaultdict(int)
    amc_tagged = 0
    global_idx = 0

    for subset in _HF_SUBSETS:
        print(f"  {subset}")
        ds = load_dataset(_HF_DATASET, subset)
        for split_name in ("train", "test"):
            rows = list(ds[split_name])
            for row in tqdm(rows, desc=f"    {split_name}", leave=False):
                rec = _record_from_row(row, subset, global_idx)
                global_idx += 1
                records.append(rec)
                level_counts[rec["hf_level"]] += 1
                subject_counts[subset] += 1
                if rec["contest"]:
                    amc_tagged += 1

    # Deduplicate on first 200 chars of statement
    seen: set[str] = set()
    deduped: list[dict] = []
    for r in records:
        sig = r["statement"].strip()[:200]
        if sig not in seen:
            seen.add(sig)
            deduped.append(r)

    with open(out_path, "w", encoding="utf-8") as f:
        for r in deduped:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n{'='*60}")
    print(f"Saved {len(deduped):,} problems to {out_path}")
    print(f"  Duplicates removed : {len(records) - len(deduped)}")
    print(f"  AMC-tagged (regex) : {amc_tagged}  (rest have contest=null)")
    print()
    print("By subject:")
    for s, n in sorted(subject_counts.items()):
        print(f"  {s:<30s} {n:>5}")
    print()
    print("By difficulty level:")
    for lv in sorted(level_counts):
        print(f"  {lv:<12s} {level_counts[lv]:>5}")
    print()
    print("Fields present  : id, source, statement, solution, topics,")
    print("                  difficulty, hf_level, hf_type")
    print("                  year / contest / problem_number — best-effort regex only")
    print("Fields MISSING  : answer_choices (A-E), answer (letter)")
    print(f"{'='*60}")
    return out_path


if __name__ == "__main__":
    ingest()
