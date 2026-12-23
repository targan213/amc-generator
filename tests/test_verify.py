"""Tests for verify.py — three-layer AMC problem verification."""
from __future__ import annotations

import json
from unittest.mock import MagicMock

import pytest

from amc_gen.verify import (
    VerificationResult,
    _check_layer1,
    _check_layer2,
    _check_layer3,
    verify,
)

# ── Shared fixtures ───────────────────────────────────────────────────────────

GOOD_PROBLEM: dict = {
    "problem": (
        "If $x + y = 5$ and $xy = 6$, what is the value of $x^2 + y^2$?"
    ),
    "choices": {"A": "10", "B": "12", "C": "13", "D": "14", "E": "25"},
    "answer": "C",
    "solution": (
        "We use the identity $(x+y)^2 = x^2 + 2xy + y^2$. "
        "Substituting the given values, $x^2 + y^2 = (x+y)^2 - 2xy = 5^2 - 2 \\cdot 6 "
        "= 25 - 12 = 13$. Therefore the answer is $\\boxed{13}$, choice $\\text{(C)}$."
    ),
    "topic": "algebra",
    "subtopic": "symmetric expressions",
    "concepts": ["algebraic identity"],
    "difficulty": 2,
    "generator_notes": "Verified: 25 - 12 = 13.",
}


def _make_mock_client(judge_json: dict) -> MagicMock:
    """Return an Anthropic client mock whose messages.create returns judge_json."""
    mock_client = MagicMock()
    mock_msg = MagicMock()
    mock_msg.content = [MagicMock(text=json.dumps(judge_json))]
    mock_msg.usage = MagicMock(input_tokens=500, output_tokens=300)
    mock_client.messages.create.return_value = mock_msg
    return mock_client


_APPROVE_RESPONSE = {
    "verdict": "approve",
    "independent_answer": "C",
    "difficulty_assessed": 2,
    "clarity": 5,
    "amc_level_appropriate": True,
    "issues": [],
}

_REJECT_RESPONSE = {
    "verdict": "reject",
    "independent_answer": "B",
    "difficulty_assessed": 2,
    "clarity": 4,
    "amc_level_appropriate": True,
    "issues": ["The stated answer C is incorrect; the correct answer is B."],
}


# ── Layer 1: structural checks ─────────────────────────────────────────────────

class TestLayer1:
    def test_good_problem_passes(self):
        ok, reasons = _check_layer1(GOOD_PROBLEM)
        assert ok
        assert reasons == []

    # choices key validation
    def test_missing_choice_key(self):
        p = {**GOOD_PROBLEM, "choices": {"A": "10", "B": "12", "C": "13", "D": "14"}}
        ok, reasons = _check_layer1(p)
        assert not ok
        assert any("A-E" in r for r in reasons)

    def test_extra_choice_key(self):
        p = {**GOOD_PROBLEM, "choices": {
            "A": "10", "B": "12", "C": "13", "D": "14", "E": "25", "F": "99"
        }}
        ok, reasons = _check_layer1(p)
        assert not ok

    def test_empty_choice_value(self):
        p = {**GOOD_PROBLEM, "choices": {
            "A": "10", "B": "", "C": "13", "D": "14", "E": "25"
        }}
        ok, reasons = _check_layer1(p)
        assert not ok
        assert any("empty" in r for r in reasons)

    def test_whitespace_only_choice_value(self):
        p = {**GOOD_PROBLEM, "choices": {
            "A": "10", "B": "   ", "C": "13", "D": "14", "E": "25"
        }}
        ok, reasons = _check_layer1(p)
        assert not ok

    def test_duplicate_choice_values(self):
        p = {**GOOD_PROBLEM, "choices": {
            "A": "13", "B": "12", "C": "13", "D": "14", "E": "25"
        }}
        ok, reasons = _check_layer1(p)
        assert not ok
        assert any("distinct" in r for r in reasons)

    # answer validation
    def test_answer_not_a_to_e(self):
        p = {**GOOD_PROBLEM, "answer": "F"}
        ok, reasons = _check_layer1(p)
        assert not ok
        assert any("A-E" in r for r in reasons)

    def test_answer_lowercase_rejected(self):
        p = {**GOOD_PROBLEM, "answer": "c"}
        ok, reasons = _check_layer1(p)
        assert not ok

    def test_answer_not_in_choices(self):
        # C is in choices but we claim answer is E and choices has no E match issue
        # (choices has E but its value is "25", which is fine — the answer key E is present)
        # Test a case where answer key is present but was removed:
        p = {
            **GOOD_PROBLEM,
            "choices": {"A": "10", "B": "12", "C": "13", "D": "14", "E": "25"},
            "answer": "E",  # E exists in choices, so this actually passes key check
        }
        ok, _ = _check_layer1(p)
        assert ok  # E is present in choices

    # problem length
    def test_problem_too_short(self):
        p = {**GOOD_PROBLEM, "problem": "Find $x$."}  # < 50 chars
        ok, reasons = _check_layer1(p)
        assert not ok
        assert any("problem length" in r for r in reasons)

    def test_problem_too_long(self):
        p = {**GOOD_PROBLEM, "problem": "x" * 3001}
        ok, reasons = _check_layer1(p)
        assert not ok

    def test_problem_at_boundary_passes(self):
        p = {**GOOD_PROBLEM, "problem": "A" * 50}
        ok, _ = _check_layer1(p)
        assert ok

    # solution length
    def test_solution_too_short(self):
        p = {**GOOD_PROBLEM, "solution": "Just compute it."}  # < 100 chars
        ok, reasons = _check_layer1(p)
        assert not ok
        assert any("solution length" in r for r in reasons)

    def test_solution_too_long(self):
        p = {**GOOD_PROBLEM, "solution": "s" * 5001}
        ok, reasons = _check_layer1(p)
        assert not ok

    # LaTeX $ balance
    def test_odd_dollars_in_problem(self):
        # One unescaped $ → odd
        p = {**GOOD_PROBLEM, "problem": "Compute $x + 1 for all real $x$ and $y$?"}
        # Count: $, $, $, $ = 4 in "for all real $x$ and $y$" but let's make it explicit
        p = {**GOOD_PROBLEM, "problem": "A" * 50 + " $x is a number"}  # 1 dollar
        ok, reasons = _check_layer1(p)
        assert not ok
        assert any("odd" in r and "problem" in r for r in reasons)

    def test_even_dollars_passes(self):
        p = {**GOOD_PROBLEM, "problem": "A" * 50 + " $x$ is a number"}  # 2 dollars
        ok, _ = _check_layer1(p)
        assert ok

    def test_escaped_dollar_not_counted(self):
        # \$ should not count as an unescaped dollar
        p = {**GOOD_PROBLEM, "problem": "A" * 50 + r" costs \$5 and $y$ is real"}
        # \$ is escaped (not counted), $y$ is 2 unescaped → even
        ok, _ = _check_layer1(p)
        assert ok

    def test_odd_dollars_in_solution(self):
        p = {**GOOD_PROBLEM, "solution": "x" * 100 + " value is $13"}  # 1 dollar
        ok, reasons = _check_layer1(p)
        assert not ok
        assert any("solution" in r and "odd" in r for r in reasons)

    def test_multiple_failures_reported(self):
        p = {
            **GOOD_PROBLEM,
            "answer": "Z",
            "problem": "short",  # too short AND bad answer
        }
        ok, reasons = _check_layer1(p)
        assert not ok
        assert len(reasons) >= 2


# ── Layer 2: SymPy subprocess ──────────────────────────────────────────────────

class TestLayer2:
    def test_no_sympy_check_returns_none(self):
        ok, reasons = _check_layer2(GOOD_PROBLEM)
        assert ok is None
        assert reasons == []

    def test_correct_sympy_check(self):
        p = {
            **GOOD_PROBLEM,
            "choices": {"A": "10", "B": "12", "C": "13", "D": "14", "E": "25"},
            "answer": "C",
            "sympy_check": "5**2 - 2*6",  # = 13
        }
        ok, reasons = _check_layer2(p)
        assert ok is True
        assert reasons == []

    def test_wrong_sympy_check(self):
        p = {
            **GOOD_PROBLEM,
            "choices": {"A": "10", "B": "12", "C": "13", "D": "14", "E": "25"},
            "answer": "C",
            "sympy_check": "5**2 - 2*6 + 1",  # = 14, not 13
        }
        ok, reasons = _check_layer2(p)
        assert ok is False
        assert any("14" in r or "sympy_check" in r for r in reasons)

    def test_sympy_check_with_rational(self):
        p = {
            **GOOD_PROBLEM,
            "choices": {"A": "10", "B": "12", "C": "13", "D": "7/2", "E": "25"},
            "answer": "D",
            "sympy_check": "Rational(7, 2)",  # = 7/2
        }
        ok, reasons = _check_layer2(p)
        assert ok is True

    def test_sympy_check_with_sqrt(self):
        p = {
            **GOOD_PROBLEM,
            "choices": {
                "A": "1", "B": "2", "C": "sqrt(5)", "D": "4", "E": "5"
            },
            "answer": "C",
            "sympy_check": "sqrt(5)",
        }
        ok, reasons = _check_layer2(p)
        assert ok is True

    def test_sympy_check_error_is_indeterminate(self):
        p = {**GOOD_PROBLEM, "sympy_check": "1/0"}
        ok, reasons = _check_layer2(p)
        assert ok is None  # error → indeterminate, not hard fail
        assert any("error" in r.lower() for r in reasons)

    def test_sympy_check_symbolic_vs_numeric_mismatch(self):
        # sympy_check produces a symbolic result; the stated answer is a plain number.
        # _numeric_equal("x + 1", "14") tries complex() on x-13, which fails → False.
        p = {
            **GOOD_PROBLEM,
            "choices": {"A": "10", "B": "12", "C": "13", "D": "14", "E": "25"},
            "answer": "D",                  # stated answer is 14
            "sympy_check": "Symbol('x') + 1",  # evaluates to symbolic "x + 1"
        }
        ok, reasons = _check_layer2(p)
        # Cannot confirm equality → either False (numeric mismatch) or None (indeterminate)
        assert ok is not True

    def test_sympy_cannot_import_os(self):
        """The sandbox should prevent importing os in the sympy expression."""
        p = {**GOOD_PROBLEM, "sympy_check": "__import__('os').getcwd()"}
        ok, reasons = _check_layer2(p)
        # __import__ is not in safe_builtins so this should raise NameError → None
        assert ok is None


# ── Layer 3: LLM judge (mocked) ────────────────────────────────────────────────

class TestLayer3:
    def test_approve_response(self):
        client = _make_mock_client(_APPROVE_RESPONSE)
        verdict, reasons, raw, _ = _check_layer3(GOOD_PROBLEM, client=client)
        assert verdict == "approve"
        assert raw == _APPROVE_RESPONSE
        assert reasons == []  # no issues, answer matches

    def test_reject_response(self):
        client = _make_mock_client(_REJECT_RESPONSE)
        verdict, reasons, raw, _ = _check_layer3(GOOD_PROBLEM, client=client)
        assert verdict == "reject"
        assert any("independently answered" in r for r in reasons)

    def test_approve_with_revisions(self):
        response = {**_APPROVE_RESPONSE, "verdict": "approve_with_revisions",
                    "issues": ["Slightly ambiguous wording in part 2."]}
        client = _make_mock_client(response)
        verdict, reasons, raw, _ = _check_layer3(GOOD_PROBLEM, client=client)
        assert verdict == "approve_with_revisions"
        assert any("ambiguous" in r for r in reasons)

    def test_answer_mismatch_adds_reason(self):
        response = {**_APPROVE_RESPONSE, "independent_answer": "B"}
        client = _make_mock_client(response)
        verdict, reasons, raw, _ = _check_layer3(GOOD_PROBLEM, client=client)
        assert any("independently answered 'B'" in r for r in reasons)
        assert any("'C'" in r for r in reasons)

    def test_not_amc_level_adds_reason(self):
        response = {
            **_APPROVE_RESPONSE,
            "amc_level_appropriate": False,
            "issues": ["Requires calculus."],
        }
        client = _make_mock_client(response)
        verdict, reasons, raw, _ = _check_layer3(GOOD_PROBLEM, client=client)
        assert any("not suitable for AMC" in r for r in reasons)

    def test_missing_keys_in_response(self):
        partial = {"verdict": "approve", "independent_answer": "C"}
        client = _make_mock_client(partial)
        verdict, reasons, raw, _ = _check_layer3(GOOD_PROBLEM, client=client)
        assert verdict == "reject"
        assert any("missing keys" in r for r in reasons)

    def test_invalid_verdict_defaults_to_reject(self):
        response = {**_APPROVE_RESPONSE, "verdict": "maybe"}
        client = _make_mock_client(response)
        verdict, reasons, raw, _ = _check_layer3(GOOD_PROBLEM, client=client)
        assert verdict == "reject"
        assert any("unrecognized verdict" in r for r in reasons)

    def test_api_error_returns_reject(self):
        import anthropic as _anthropic
        client = MagicMock()
        client.messages.create.side_effect = _anthropic.APIStatusError(
            "rate limited", response=MagicMock(status_code=429), body={}
        )
        verdict, reasons, raw, _ = _check_layer3(GOOD_PROBLEM, client=client)
        assert verdict == "reject"
        assert any("API error" in r for r in reasons)

    def test_judge_issues_are_propagated(self):
        response = {
            **_APPROVE_RESPONSE,
            "verdict": "approve_with_revisions",
            "issues": ["Distractor B is too close to the answer.", "Typo in problem."],
        }
        client = _make_mock_client(response)
        _, reasons, _, _ = _check_layer3(GOOD_PROBLEM, client=client)
        assert any("Distractor B" in r for r in reasons)
        assert any("Typo" in r for r in reasons)


# ── Full verify() integration ──────────────────────────────────────────────────

class TestVerify:
    def test_passes_all_layers(self):
        client = _make_mock_client(_APPROVE_RESPONSE)
        result = verify(GOOD_PROBLEM, client=client)
        assert result.passed
        assert result.layer_1_ok
        assert result.layer_2_ok is None  # no sympy_check
        assert result.layer_3_verdict == "approve"

    def test_layer1_failure_skips_api(self):
        bad = {**GOOD_PROBLEM, "answer": "Z"}
        client = _make_mock_client(_APPROVE_RESPONSE)
        result = verify(bad, client=client)
        assert not result.passed
        assert not result.layer_1_ok
        assert result.layer_3_verdict == "reject"
        client.messages.create.assert_not_called()

    def test_layer2_failure_causes_overall_fail(self):
        p = {
            **GOOD_PROBLEM,
            "choices": {"A": "10", "B": "12", "C": "13", "D": "14", "E": "25"},
            "answer": "C",
            "sympy_check": "42",  # wrong — answer is 13
        }
        client = _make_mock_client(_APPROVE_RESPONSE)
        result = verify(p, client=client)
        assert result.layer_1_ok
        assert result.layer_2_ok is False
        assert not result.passed

    def test_layer2_none_does_not_fail(self):
        client = _make_mock_client(_APPROVE_RESPONSE)
        result = verify(GOOD_PROBLEM, client=client)  # no sympy_check → None
        assert result.layer_2_ok is None
        assert result.passed  # None doesn't block passing

    def test_layer3_reject_causes_overall_fail(self):
        client = _make_mock_client(_REJECT_RESPONSE)
        result = verify(GOOD_PROBLEM, client=client)
        assert result.layer_1_ok
        assert not result.passed
        assert result.layer_3_verdict == "reject"

    def test_approve_with_revisions_fails_overall(self):
        response = {**_APPROVE_RESPONSE, "verdict": "approve_with_revisions"}
        client = _make_mock_client(response)
        result = verify(GOOD_PROBLEM, client=client)
        assert result.layer_3_verdict == "approve_with_revisions"
        assert not result.passed  # must be exactly 'approve'

    def test_all_reasons_aggregated(self):
        # Use a problem that fails layer 3 with issues
        response = {
            **_APPROVE_RESPONSE,
            "verdict": "reject",
            "independent_answer": "B",
            "issues": ["Answer B is correct, not C."],
        }
        client = _make_mock_client(response)
        result = verify(GOOD_PROBLEM, client=client)
        assert not result.passed
        assert len(result.reasons) >= 2  # answer mismatch + the issue

    def test_result_dataclass_fields(self):
        client = _make_mock_client(_APPROVE_RESPONSE)
        result = verify(GOOD_PROBLEM, client=client)
        assert isinstance(result, VerificationResult)
        assert isinstance(result.passed, bool)
        assert isinstance(result.layer_1_ok, bool)
        assert isinstance(result.layer_3_verdict, str)
        assert isinstance(result.reasons, list)
        assert isinstance(result.judge_raw, dict)
