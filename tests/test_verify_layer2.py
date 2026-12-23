"""Layer 2 (SymPy) verification tests — includes the Problem 1 regression fixture."""
from __future__ import annotations

from unittest.mock import patch

import pytest

from amc_gen.verify import _check_layer2, _run_sympy, verify

# ── Problem 1 regression fixture ──────────────────────────────────────────────
# generated_id: 8c027f4c-e1b8-4c1c-8933-d843ed45856b
# Stated answer C = 10, but the correct area is 6.
# Both the generator and judge used an invalid shoelace formula and approved it.
# This fixture must fail Layer 2 with layer_2_ok = False.

PROBLEM_1 = {
    "problem": (
        "In the figure, square $ABCD$ has side length $4$. "
        "Point $E$ is the midpoint of $\\overline{CD}$, and point $F$ is on "
        "$\\overline{AB}$ such that $AF = 1$. What is the area of quadrilateral $AECF$?"
    ),
    "choices": {"A": "$8$", "B": "$9$", "C": "$10$", "D": "$11$", "E": "$12$"},
    "answer": "C",  # stated answer: 10 — this is WRONG
    "solution": (
        "Set up coordinates: $A=(0,4)$, $B=(4,4)$, $C=(4,0)$, $D=(0,0)$. "
        "Point $E$ is the midpoint of $\\overline{CD}$, so $E=(2,0)$. "
        "Point $F$ is on $\\overline{AB}$ with $AF=1$, so $F=(1,4)$. "
        "Applying the Shoelace Formula to $A$, $E$, $C$, $F$ gives area $= 10$."
    ),
    "topic": "geometry",
    "subtopic": "area of quadrilateral in square",
    "concepts": ["coordinate geometry", "shoelace formula"],
    "difficulty": 2,
    "generator_notes": "Verified with shoelace formula.",
    # Polygon(Point(0,4), Point(2,0), Point(4,0), Point(1,4)).area = 6, not 10
    "sympy_check": "Polygon(Point(0,4), Point(2,0), Point(4,0), Point(1,4)).area",
}

# A correct geometry problem: triangle with vertices (0,0),(4,0),(0,3), area = 6
CORRECT_GEOMETRY = {
    "problem": "A" * 60,
    "choices": {"A": "3", "B": "6", "C": "9", "D": "12", "E": "15"},
    "answer": "B",
    "solution": "s" * 120,
    "topic": "geometry",
    "subtopic": "triangle area",
    "concepts": ["area"],
    "difficulty": 1,
    "generator_notes": "ok",
    "sympy_check": "Triangle(Point(0,0), Point(4,0), Point(0,3)).area",
}

NO_SYMPY_CHECK = {
    "problem": "For how many integers $n$ with $1 \\le n \\le 100$ is $n^2 - n + 41$ prime? " + "x" * 20,
    "choices": {"A": "$0$", "B": "$1$", "C": "$2$", "D": "$3$", "E": "$4$"},
    "answer": "B",
    "solution": "s" * 120,
    "topic": "number_theory",
    "subtopic": "prime generation",
    "concepts": ["primes"],
    "difficulty": 3,
    "generator_notes": "ok",
    # No sympy_check field — Layer 2 should be skipped
}

BAD_EXPR = {
    **CORRECT_GEOMETRY,
    "sympy_check": "1 / 0",  # raises ZeroDivisionError inside subprocess
}

TIMEOUT_EXPR = {
    **CORRECT_GEOMETRY,
    "sympy_check": "some_expr_that_hangs",
}


# ── Test cases ────────────────────────────────────────────────────────────────

class TestLayer2Regression:
    def test_correct_geometry_passes(self):
        """Triangle area via SymPy geometry matches stated answer 6 → True."""
        ok, reasons = _check_layer2(CORRECT_GEOMETRY)
        assert ok is True
        assert reasons == []

    def test_problem_1_fixture_fails(self):
        """Problem 1: Polygon.area=6, stated answer=$10$ → layer_2_ok=False."""
        ok, reasons = _check_layer2(PROBLEM_1)
        assert ok is False, (
            "Problem 1 (8c027f4c) must fail Layer 2: "
            "correct area is 6 but stated answer is 10"
        )
        assert any("6" in r for r in reasons), f"Expected '6' in reasons, got: {reasons}"

    def test_problem_1_causes_overall_fail(self):
        """Problem 1 must have passed=False even if judge would approve."""
        from unittest.mock import MagicMock
        import json

        mock_client = MagicMock()
        mock_msg = MagicMock()
        mock_msg.content = [MagicMock(text=json.dumps({
            "verdict": "approve",
            "independent_answer": "C",
            "difficulty_assessed": 2,
            "clarity": 4,
            "amc_level_appropriate": True,
            "issues": [],
        }))]
        mock_msg.usage = MagicMock(input_tokens=500, output_tokens=200)
        mock_client.messages.create.return_value = mock_msg

        result = verify(PROBLEM_1, client=mock_client)
        assert result.layer_2_ok is False
        assert result.passed is False, (
            "A Layer 2 failure must set passed=False regardless of judge verdict"
        )

    def test_no_sympy_check_is_none(self):
        """Absent sympy_check → layer_2_ok=None (skip, not a failure)."""
        ok, reasons = _check_layer2(NO_SYMPY_CHECK)
        assert ok is None
        assert reasons == []

    def test_exception_in_sympy_check_is_indeterminate(self):
        """Division by zero inside subprocess → layer_2_ok=None, reason logged."""
        ok, reasons = _check_layer2(BAD_EXPR)
        assert ok is None
        assert any("error" in r.lower() for r in reasons)

    def test_timeout_is_indeterminate(self):
        """Subprocess that times out → layer_2_ok=None, reason mentions timeout."""
        with patch("amc_gen.verify._run_sympy") as mock_run:
            mock_run.return_value = {"ok": False, "error": "timed out", "timeout": True}
            ok, reasons = _check_layer2(TIMEOUT_EXPR)
        assert ok is None
        assert any("timed out" in r for r in reasons)
