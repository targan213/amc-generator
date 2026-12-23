"""Verify generated AMC problems through three layers of checks."""
from __future__ import annotations

import json
import logging
import multiprocessing
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import anthropic

from .config import settings
from .generate import _extract_json

logger = logging.getLogger(__name__)

_LAYER2_LOG: Path = settings.data_generated / "logs" / "layer2.jsonl"


def _log_layer2(entry: dict) -> None:
    _LAYER2_LOG.parent.mkdir(parents=True, exist_ok=True)
    with _LAYER2_LOG.open("a", encoding="utf-8") as f:
        f.write(json.dumps({**entry, "ts": datetime.now(timezone.utc).isoformat()}) + "\n")

# ── Constants ──────────────────────────────────────────────────────────────────
JUDGE_MODEL = "claude-opus-4-7"
_JUDGE_MODEL_PRICING: dict[str, tuple[float, float]] = {
    "claude-haiku-4-5-20251001": (0.80,  4.00),
    "claude-sonnet-4-6":         (3.00,  15.00),
    "claude-opus-4-7":           (15.00, 75.00),
    "claude-opus-5-5":           (2.00,  10.00),  # batch pricing
}
_JUDGE_DEFAULT_PRICING = (15.00, 75.00)
SYMPY_TIMEOUT = 5  # seconds
# If the judge emits more than this many output tokens the problem is likely
# too hard for a ~3-minute AMC problem.
JUDGE_VERBOSITY_WARN = 800


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class VerificationResult:
    passed: bool
    layer_1_ok: bool
    layer_2_ok: bool | None   # None if sympy_check absent or non-numeric result
    layer_3_verdict: str      # 'approve' | 'approve_with_revisions' | 'reject'
    reasons: list[str] = field(default_factory=list)
    judge_raw: dict = field(default_factory=dict)
    judge_cost_usd: float = field(default=0.0)


# ── Layer 1: structural checks ────────────────────────────────────────────────

_UNESCAPED_DOLLAR = re.compile(r"(?<!\\)\$")


def _check_layer1(p: dict) -> tuple[bool, list[str]]:
    reasons: list[str] = []

    choices = p.get("choices") or {}
    if set(choices.keys()) != {"A", "B", "C", "D", "E"}:
        reasons.append(
            f"choices keys must be exactly A-E, got {sorted(choices.keys())}"
        )
    else:
        for k, v in choices.items():
            if not str(v).strip():
                reasons.append(f"choice {k!r} is empty")
        vals = list(choices.values())
        if len(set(vals)) != len(vals):
            reasons.append("choice values are not all distinct")

    answer = p.get("answer", "")
    if answer not in ("A", "B", "C", "D", "E"):
        reasons.append(f"answer must be A-E, got {answer!r}")
    elif answer not in choices:
        reasons.append(f"answer {answer!r} not present in choices")

    prob = p.get("problem", "")
    if not (50 <= len(prob) <= 3000):
        reasons.append(f"problem length {len(prob)} outside [50, 3000]")

    soln = p.get("solution", "")
    if not (100 <= len(soln) <= 5000):
        reasons.append(f"solution length {len(soln)} outside [100, 5000]")

    for fname, text in [("problem", prob), ("solution", soln)]:
        n = len(_UNESCAPED_DOLLAR.findall(text))
        if n % 2 != 0:
            reasons.append(f"{fname} has odd number of unescaped $ ({n})")

    return len(reasons) == 0, reasons


# ── Layer 2: SymPy subprocess ─────────────────────────────────────────────────
# _sympy_worker must be module-level so Windows 'spawn' context can pickle it.

def _sympy_worker(
    expr_str: str,
    result_queue: "multiprocessing.Queue[dict]",
) -> None:
    try:
        import sympy as _sympy  # noqa: PLC0415

        safe_builtins: dict[str, Any] = {
            "True": True, "False": False, "None": None,
            "abs": abs, "round": round,
            "int": int, "float": float, "str": str,
            "len": len, "range": range,
            "min": min, "max": max, "sum": sum,
            "list": list, "tuple": tuple, "dict": dict, "set": set,
            "pow": pow, "divmod": divmod,
        }
        safe_globals: dict[str, Any] = {
            "__builtins__": safe_builtins,
            **{
                name: getattr(_sympy, name)
                for name in dir(_sympy)
                if not name.startswith("_")
            },
        }
        # Pre-define common single-letter symbols so Claude-generated expressions
        # like solve(x**2 - 4, x) work without explicit Symbol declarations.
        for _sym_name in "x y z n k a b c m r s t h w l d p q".split():
            safe_globals[_sym_name] = _sympy.Symbol(_sym_name)

        # Try eval mode (single expression). Fall back to exec if the expression
        # uses assignment statements — exec requires a 'result' variable to be set.
        try:
            result = eval(  # noqa: S307
                compile(expr_str, "<sympy_check>", "eval"),
                safe_globals,
                {},
            )
        except SyntaxError:
            local_ns: dict[str, Any] = {}
            exec(  # noqa: S102
                compile(expr_str, "<sympy_check>", "exec"),
                safe_globals,
                local_ns,
            )
            if "result" not in local_ns:
                raise ValueError(
                    "exec mode: expression did not assign to 'result'"
                )
            result = local_ns["result"]

        result_queue.put({"ok": True, "value": str(result)})
    except Exception as exc:
        result_queue.put({"ok": False, "error": str(exc)})


def _run_sympy(expr_str: str) -> dict:
    """Evaluate expr_str in a sandboxed spawned process, hard-killed after SYMPY_TIMEOUT."""
    ctx = multiprocessing.get_context("spawn")
    q: multiprocessing.Queue = ctx.Queue()
    proc = ctx.Process(target=_sympy_worker, args=(expr_str, q), daemon=True)
    proc.start()
    proc.join(timeout=SYMPY_TIMEOUT)
    if proc.is_alive():
        proc.terminate()
        proc.join(1)
        return {"ok": False, "error": "timed out", "timeout": True}
    try:
        return q.get_nowait()
    except Exception:
        return {"ok": False, "error": "no result from worker"}


_DOLLAR_RE = re.compile(r"^\$+|\\boxed\{([^}]*)\}|\$+$")
_FRAC_RE   = re.compile(r"\\d?frac\{([^}]*)\}\{([^}]*)\}")
_SQRT_RE   = re.compile(r"\\sqrt\{([^}]*)\}")
_SQRT2_RE  = re.compile(r"\\sqrt(\d+)")  # \sqrt12 (no braces)


def _strip_latex(s: str) -> str:
    """Strip/convert LaTeX to a Python/SymPy-parseable string.

    Handles: \\boxed{}, surrounding $, \\frac{a}{b} → (a)/(b),
    \\sqrt{N} → sqrt(N), \\cdot → *, \\pi → pi.
    """
    s = s.strip()
    # Unwrap \boxed{...}
    m = re.search(r"\\boxed\{([^}]*)\}", s)
    if m:
        s = m.group(1).strip()
    # Strip surrounding dollar signs and whitespace
    s = s.strip("$").strip()
    # Convert \frac{a}{b} → (a)/(b)
    s = _FRAC_RE.sub(lambda mo: f"({mo.group(1)})/({mo.group(2)})", s)
    # Convert \sqrt{N} → sqrt(N)
    s = _SQRT_RE.sub(lambda mo: f"sqrt({mo.group(1)})", s)
    # Convert \sqrt12 (no braces) → sqrt(12)
    s = _SQRT2_RE.sub(lambda mo: f"sqrt({mo.group(1)})", s)
    # Common LaTeX tokens → SymPy equivalents
    s = s.replace(r"\cdot", "*").replace(r"\times", "*")
    s = s.replace(r"\pi", "pi").replace(r"\infty", "oo")
    s = s.replace(r"\left(", "(").replace(r"\right)", ")")
    s = s.replace(r"\left[", "[").replace(r"\right]", "]")
    s = s.replace(r"\$", "").replace(r"\ ", " ")  # currency \$ and escaped space
    s = s.strip()
    return s


def _sympify_robust(s: str):
    """Try sympify, then parse_latex as a fallback for LaTeX expressions."""
    import sympy  # noqa: PLC0415
    try:
        return sympy.sympify(s)
    except Exception:
        pass
    try:
        from sympy.parsing.latex import parse_latex  # noqa: PLC0415
        return parse_latex(s)
    except Exception:
        pass
    raise ValueError(f"cannot parse {s!r} as a SymPy expression")


def _numeric_equal(a: str, b: str, tol: float = 1e-9) -> bool:
    """Return True if sympy confirms a and b are numerically equal.

    Both inputs may be plain numbers, Python-style expressions, or LaTeX
    wrapped in dollar signs (e.g. '$12$' or '$\\frac{1}{2}$').
    """
    try:
        import sympy  # noqa: PLC0415
        va = _sympify_robust(_strip_latex(a))
        vb = _sympify_robust(_strip_latex(b))
        diff = sympy.simplify(va - vb)
        if diff == 0:
            return True
        n = complex(diff.evalf())
        return abs(n) < tol
    except Exception:
        return False


def _check_layer2(p: dict) -> tuple[bool | None, list[str]]:
    reasons: list[str] = []
    expr = p.get("sympy_check")
    if not expr:
        return None, reasons

    out = _run_sympy(expr)
    if not out.get("ok"):
        if out.get("timeout"):
            msg = "sympy_check timed out (5 s) — result indeterminate"
            reasons.append(msg)
            logger.warning("layer2 timeout: %s", expr[:120])
            _log_layer2({"outcome": None, "reason": msg, "expr": expr})
        else:
            err = out.get("error", "?")
            msg = f"sympy_check error: {err}"
            reasons.append(msg)
            logger.warning("layer2 error: %s", err)
            _log_layer2({"outcome": None, "reason": msg, "expr": expr})
        return None, reasons  # can't evaluate → indeterminate, not a hard fail

    computed = out["value"]
    answer_key = p.get("answer", "")
    stated = (p.get("choices") or {}).get(answer_key, "")

    try:
        if _numeric_equal(computed, stated):
            logger.info("layer2 pass: computed=%r stated=%r", computed, stated)
            _log_layer2({"outcome": True, "computed": computed, "stated": stated, "expr": expr})
            return True, reasons
        msg = (
            f"sympy_check → {computed!r}, "
            f"stated answer ({answer_key}) = {stated!r}"
        )
        reasons.append(msg)
        logger.warning("layer2 FAIL: %s", msg)
        _log_layer2({"outcome": False, "computed": computed, "stated": stated, "expr": expr, "reason": msg})
        return False, reasons
    except Exception:
        _log_layer2({"outcome": None, "reason": "non-numeric comparison failed", "expr": expr})
        return None, reasons  # non-numeric — cannot compare


# ── Layer 3: LLM judge ────────────────────────────────────────────────────────

JUDGE_SYSTEM = (
    "You are an expert AMC 10/12 math competition judge. "
    "Your job is to independently verify generated problems for mathematical correctness, "
    "quality, and suitability for AMC 10/12 competitions. "
    "Be rigorous and skeptical — reject problems with any mathematical error, ambiguity, "
    "or style that is unsuitable for the AMC 10/12 audience."
)

_JUDGE_REQUIRED = frozenset(
    {"verdict", "independent_answer", "difficulty_assessed", "clarity",
     "amc_level_appropriate", "issues"}
)
_VALID_VERDICTS = frozenset({"approve", "approve_with_revisions", "reject"})


def _build_judge_prompt(p: dict) -> str:
    choices_text = "\n".join(
        f"  ({k})  {v}" for k, v in sorted((p.get("choices") or {}).items())
    )
    return (
        "Verify the following AMC-style math problem.\n\n"
        f"PROBLEM:\n{p.get('problem', '')}\n\n"
        f"CHOICES:\n{choices_text}\n\n"
        f"STATED ANSWER: {p.get('answer', '')}\n\n"
        "SOLUTION (written by the generator — do NOT treat this as ground truth):\n"
        f"{p.get('solution', '')}\n\n"
        "Your task — work independently:\n"
        "1. Solve the problem from scratch, showing your reasoning.\n"
        "2. Compare your answer to the stated answer.\n"
        "3. Check each distractor: is any other choice also arguably correct?\n"
        "4. Rate actual difficulty 1-5 (1=easy early AMC, 5=hardest AMC 10/12 problems).\n"
        "5. Rate clarity 1-5 (5=perfectly precise and unambiguous).\n"
        "6. Judge AMC-level appropriateness: would this problem fit naturally on an AMC 10 "
        "or AMC 12 exam? It should require no calculus, be solvable in ~3 minutes, have "
        "clean numerical or algebraic answer choices, and test genuine mathematical insight "
        "rather than tedious computation.\n\n"
        "OUTPUT INSTRUCTION: Return ONLY a JSON object — no text before or after:\n"
        "{\n"
        '  "verdict": "approve" | "approve_with_revisions" | "reject",\n'
        '  "independent_answer": "<one of A B C D E>",\n'
        '  "difficulty_assessed": <integer 1-5>,\n'
        '  "clarity": <integer 1-5>,\n'
        '  "amc_level_appropriate": true | false,\n'
        '  "issues": ["<issue1>", ...]  // empty list if none\n'
        "}\n\n"
        'Use "approve" only if mathematically correct, unambiguous, and appropriate for '
        'AMC 10/12. Use "approve_with_revisions" if correct but minor wording or style '
        'issues. Use "reject" if: (a) any mathematical error, (b) your answer disagrees '
        "with the stated answer, (c) any distractor is also arguably correct, or "
        "(d) the problem is not suitable for AMC 10/12 (requires calculus, too trivial, "
        "too research-level, answer choices are messy)."
    )


def _check_layer3(
    p: dict,
    client: anthropic.Anthropic | None = None,
    model: str = JUDGE_MODEL,
) -> tuple[str, list[str], dict, float]:
    """Call the LLM judge. Returns (verdict, reasons, raw_dict, cost_usd)."""
    if client is None:
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    reasons: list[str] = []

    try:
        response = client.messages.create(
            model=model,
            max_tokens=2048,
            system=JUDGE_SYSTEM,
            messages=[{"role": "user", "content": _build_judge_prompt(p)}],
        )
        raw_text = response.content[0].text
        price_in, price_out = _JUDGE_MODEL_PRICING.get(model, _JUDGE_DEFAULT_PRICING)
        cost = (
            response.usage.input_tokens  / 1_000_000 * price_in
            + response.usage.output_tokens / 1_000_000 * price_out
        )
        out_tokens = response.usage.output_tokens
        logger.info(
            "judge tokens in=%d out=%d cost=$%.4f",
            response.usage.input_tokens, out_tokens, cost,
        )
        if out_tokens > JUDGE_VERBOSITY_WARN:
            reasons.append(
                f"judge used {out_tokens} output tokens — problem likely requires "
                f"more than 3 minutes to solve and is too hard for AMC 10/12"
            )
    except anthropic.APIStatusError as e:
        reasons.append(f"judge API error {e.status_code}: {e.message}")
        return "reject", reasons, {}, 0.0
    except Exception as e:
        reasons.append(f"judge API call failed: {e}")
        return "reject", reasons, {}, 0.0

    try:
        raw = json.loads(_extract_json(raw_text))
    except Exception as e:
        reasons.append(f"could not parse judge JSON: {e}")
        return "reject", reasons, {}, cost

    if not isinstance(raw, dict):
        reasons.append("judge response was not a JSON object")
        return "reject", reasons, {}, cost

    missing = _JUDGE_REQUIRED - raw.keys()
    if missing:
        reasons.append(f"judge response missing keys: {sorted(missing)}")
        return "reject", reasons, raw, cost

    verdict = raw.get("verdict", "reject")
    if verdict not in _VALID_VERDICTS:
        reasons.append(f"unrecognized verdict {verdict!r}")
        verdict = "reject"

    stated = p.get("answer", "")
    judge_ans = raw.get("independent_answer", "")
    if judge_ans != stated:
        reasons.append(
            f"judge independently answered {judge_ans!r}, "
            f"stated answer is {stated!r}"
        )

    if not raw.get("amc_level_appropriate", True):
        reasons.append("judge: problem is not suitable for AMC 10/12")

    for issue in (raw.get("issues") or []):
        reasons.append(f"judge: {issue}")

    return verdict, reasons, raw, cost


# ── Public entry point ────────────────────────────────────────────────────────

def verify(
    problem: dict,
    client: anthropic.Anthropic | None = None,
    judge_model: str = JUDGE_MODEL,
) -> VerificationResult:
    """
    Run three-layer verification on a generated problem dict.

    Layer 1 — structural (no API): choice keys/values, answer, text lengths, $ balance.
    Layer 2 — SymPy (no API, optional): runs problem['sympy_check'] in a sandboxed
              subprocess and compares result to the stated answer numerically.
    Layer 3 — LLM judge (Claude Opus): independent solve, distractor check, difficulty
              rating, and AMC 10/12 level appropriateness.

    Parameters
    ----------
    problem : dict with keys: problem, choices, answer, solution.
              Optional 'sympy_check' (Python/sympy expression) enables Layer 2.
    client  : optional pre-built Anthropic client (useful for tests or batching).

    Returns
    -------
    VerificationResult — passed = layer_1_ok AND (layer_2_ok in {True, None})
                                  AND layer_3_verdict == 'approve'
    """
    reasons: list[str] = []

    layer_1_ok, l1 = _check_layer1(problem)
    reasons.extend(l1)

    if not layer_1_ok:
        # Hard structural failure — skip API calls
        return VerificationResult(
            passed=False,
            layer_1_ok=False,
            layer_2_ok=None,
            layer_3_verdict="reject",
            reasons=reasons,
            judge_raw={},
        )

    layer_2_ok, l2 = _check_layer2(problem)
    reasons.extend(l2)

    layer_3_verdict, l3, judge_raw, judge_cost = _check_layer3(
        problem, client=client, model=judge_model
    )
    reasons.extend(l3)

    passed = (
        layer_1_ok
        and (layer_2_ok is True or layer_2_ok is None)
        and layer_3_verdict == "approve"
    )

    return VerificationResult(
        passed=passed,
        layer_1_ok=layer_1_ok,
        layer_2_ok=layer_2_ok,
        layer_3_verdict=layer_3_verdict,
        reasons=reasons,
        judge_raw=judge_raw,
        judge_cost_usd=judge_cost,
    )
