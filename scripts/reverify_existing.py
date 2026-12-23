"""Re-verify existing approved problems using Layer 2 (SymPy).

For each approved problem, asks Claude to generate a sympy_check expression,
then runs Layer 2 on it. Problems that fail are moved to rejected.jsonl.

Usage:
    .\.venv\Scripts\python.exe scripts/reverify_existing.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import anthropic

# Allow running from repo root without installing the package
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from amc_gen.config import settings
from amc_gen.verify import _check_layer2

CLIENT = anthropic.Anthropic(api_key=settings.anthropic_api_key)

_SYMPY_CHECK_PROMPT = """\
Given this AMC math problem and its stated correct answer, write a SymPy expression \
that independently computes the correct answer.

Problem:
{problem}

Choices:
{choices}

Stated answer: ({answer}) {answer_value}

Rules:
- Return ONLY a JSON object: {{"sympy_check": "<expression or null>"}}
- All SymPy names are pre-loaded (Point, Polygon, Triangle, Rational, sqrt, etc.) — no import statements.
- For geometry with areas or distances: use Polygon(Point(...), ...).area or Triangle(Point(...), ...).area. Never hand-code coordinate formulas.
- For arithmetic/algebraic answers: use Rational(p,q), sqrt(n), or a plain expression.
- If the answer is a count or cannot be expressed as a SymPy eval: use null.
- The expression must be a single Python expression evaluable by eval() — no assignments.
"""


def _ask_for_sympy_check(problem: dict) -> str | None:
    choices_text = "\n".join(
        f"  ({k}) {v}" for k, v in sorted(problem.get("choices", {}).items())
    )
    answer_key = problem.get("answer", "")
    answer_value = problem.get("choices", {}).get(answer_key, "")
    prompt = _SYMPY_CHECK_PROMPT.format(
        problem=problem.get("problem", ""),
        choices=choices_text,
        answer=answer_key,
        answer_value=answer_value,
    )
    try:
        resp = CLIENT.messages.create(
            model="claude-sonnet-4-6",
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = resp.content[0].text.strip()
        # Extract JSON from response
        start = raw.find("{")
        end = raw.rfind("}") + 1
        if start == -1 or end == 0:
            print(f"  [warn] could not find JSON in response: {raw[:200]}")
            return None
        data = json.loads(raw[start:end])
        return data.get("sympy_check")
    except Exception as e:
        print(f"  [warn] Claude call failed: {e}")
        return None


def _write_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    approved_path = settings.data_generated / "approved" / "approved.jsonl"
    rejected_path = settings.data_generated / "rejected" / "rejected.jsonl"
    reapproved_path = settings.data_generated / "approved" / "approved_reverified.jsonl"

    if not approved_path.exists():
        print(f"No approved problems found at {approved_path}")
        return

    records = []
    for line in approved_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            records.append(json.loads(line))

    print(f"Re-verifying {len(records)} approved problem(s) with Layer 2 (SymPy)...\n")

    still_approved = 0
    moved_to_rejected = 0
    skipped = 0

    for rec in records:
        gid = rec.get("generated_id", "?")
        problem = rec.get("problem") or {}
        topic = rec.get("topic", "?")
        difficulty = rec.get("difficulty", "?")
        print(f"  [{topic}-{difficulty}] {gid[:8]}...", end=" ", flush=True)

        sympy_check = _ask_for_sympy_check(problem)
        if not sympy_check:
            print("sympy_check=null → skipped (no SymPy expression generated)")
            skipped += 1
            _write_jsonl(reapproved_path, rec)
            continue

        print(f"sympy_check={sympy_check[:60]!r}", end=" → ", flush=True)

        augmented = {**problem, "sympy_check": sympy_check}
        ok, reasons = _check_layer2(augmented)

        if ok is False:
            print(f"FAIL — moving to rejected")
            for r in reasons:
                print(f"    {r}")
            rejected_rec = {
                **rec,
                "status": "rejected",
                "reverification": {
                    "layer_2_ok": False,
                    "sympy_check": sympy_check,
                    "reasons": reasons,
                    "moved_from": "approved",
                    "reason": "layer_2_failed_on_reverification",
                },
            }
            _write_jsonl(rejected_path, rejected_rec)
            moved_to_rejected += 1
        elif ok is True:
            print("PASS")
            _write_jsonl(reapproved_path, rec)
            still_approved += 1
        else:
            print("indeterminate (SymPy error or non-numeric) → keeping in approved")
            skipped += 1
            _write_jsonl(reapproved_path, rec)

    print(f"\n{'='*60}")
    print(f"Results: {still_approved} passed, {moved_to_rejected} failed (→ rejected), {skipped} skipped")
    if moved_to_rejected:
        print(f"  Rejected records written to: {rejected_path}")
    print(f"  Remaining approved written to: {reapproved_path}")
    print(
        "\nNOTE: The original approved.jsonl is unchanged. "
        "Review approved_reverified.jsonl and replace approved.jsonl manually if satisfied."
    )


if __name__ == "__main__":
    main()
