import pytest
from pydantic import ValidationError

from amc_gen.schema import (
    ALLOWED_TOPICS,
    AMCProblem,
    Difficulty,
    GeneratedProblem,
)


# ── Helper ────────────────────────────────────────────────────────────────────

def valid_problem(**overrides) -> dict:
    """Return a minimal valid AMCProblem payload, with optional overrides."""
    base = dict(
        problem="What is $1 + 1$?",
        choices={"A": "1", "B": "2", "C": "3", "D": "4", "E": "5"},
        answer="B",
        solution="Clearly $1+1=\\boxed{2}$.",
        competition="AMC 10",
        version="A",
        year=2022,
        difficulty=3,
        topic="Algebra",
        concepts=["addition"],
    )
    base.update(overrides)
    return base


# ── Happy path ────────────────────────────────────────────────────────────────

def test_valid_problem_passes():
    p = AMCProblem(**valid_problem())
    assert p.competition == "AMC 10"
    assert p.answer == "B"


def test_all_optional_fields_can_be_none():
    """Minimal record with only the required field."""
    p = AMCProblem(problem="What is $2+2$?")
    assert p.competition is None
    assert p.answer is None
    assert p.difficulty is None
    assert p.concepts == []


# ── competition validator ─────────────────────────────────────────────────────

def test_competition_rejects_bad_value():
    with pytest.raises(ValidationError, match="AMC 10"):
        AMCProblem(**valid_problem(competition="AMC 8"))


def test_competition_rejects_wrong_format():
    with pytest.raises(ValidationError):
        AMCProblem(**valid_problem(competition="amc10"))


def test_competition_accepts_none():
    p = AMCProblem(**valid_problem(competition=None))
    assert p.competition is None


# ── version validator ─────────────────────────────────────────────────────────

def test_version_rejects_bad_value():
    with pytest.raises(ValidationError, match="'A' or 'B'"):
        AMCProblem(**valid_problem(version="C"))


def test_version_rejects_lowercase():
    with pytest.raises(ValidationError):
        AMCProblem(**valid_problem(version="a"))


def test_version_accepts_none():
    p = AMCProblem(**valid_problem(version=None))
    assert p.version is None


# ── difficulty validator ──────────────────────────────────────────────────────

def test_difficulty_rejects_zero():
    with pytest.raises(ValidationError, match="1–5"):
        AMCProblem(**valid_problem(difficulty=0))


def test_difficulty_rejects_six():
    with pytest.raises(ValidationError):
        AMCProblem(**valid_problem(difficulty=6))


def test_difficulty_accepts_all_valid():
    for d in range(1, 6):
        p = AMCProblem(**valid_problem(difficulty=d))
        assert p.difficulty == d


# ── topic validator ───────────────────────────────────────────────────────────

def test_topic_rejects_unknown():
    with pytest.raises(ValidationError, match="one of"):
        AMCProblem(**valid_problem(topic="Calculus"))


def test_topic_accepts_all_allowed():
    for t in ALLOWED_TOPICS:
        p = AMCProblem(**valid_problem(topic=t))
        assert p.topic == t


def test_topic_accepts_none():
    p = AMCProblem(**valid_problem(topic=None))
    assert p.topic is None


# ── answer validator ──────────────────────────────────────────────────────────

def test_answer_rejects_f():
    with pytest.raises(ValidationError, match="A–E"):
        AMCProblem(**valid_problem(answer="F"))


def test_answer_rejects_lowercase():
    with pytest.raises(ValidationError):
        AMCProblem(**valid_problem(answer="a"))


def test_answer_rejects_number():
    with pytest.raises(ValidationError):
        AMCProblem(**valid_problem(answer="1"))


# ── problem / solution non-empty validators ───────────────────────────────────

def test_problem_rejects_empty_string():
    with pytest.raises(ValidationError, match="empty"):
        AMCProblem(**valid_problem(problem=""))


def test_problem_rejects_blank_whitespace():
    with pytest.raises(ValidationError, match="empty"):
        AMCProblem(**valid_problem(problem="   "))


def test_solution_rejects_empty_string():
    with pytest.raises(ValidationError, match="empty"):
        AMCProblem(**valid_problem(solution=""))


# ── concepts validator ────────────────────────────────────────────────────────

def test_concepts_rejects_six_items():
    with pytest.raises(ValidationError, match="1–5"):
        AMCProblem(**valid_problem(concepts=["a", "b", "c", "d", "e", "f"]))


def test_concepts_accepts_one_to_five():
    for n in range(1, 6):
        p = AMCProblem(**valid_problem(concepts=[f"c{i}" for i in range(n)]))
        assert len(p.concepts) == n


def test_concepts_empty_list_allowed():
    p = AMCProblem(**valid_problem(concepts=[]))
    assert p.concepts == []


# ── choices key validator ─────────────────────────────────────────────────────

def test_choices_rejects_invalid_keys():
    with pytest.raises(ValidationError, match="invalid keys"):
        AMCProblem(**valid_problem(choices={"A": "1", "F": "6"}))


# ── cross-field: answer must be in choices ────────────────────────────────────

def test_answer_not_in_choices_raises():
    # choices only has A–D; answer E is not among them
    with pytest.raises(ValidationError, match="not a key in choices"):
        AMCProblem(
            problem="What is $1+1$?",
            choices={"A": "1", "B": "2", "C": "3", "D": "4"},
            answer="E",
        )


def test_answer_in_choices_passes():
    p = AMCProblem(**valid_problem(answer="C"))
    assert p.answer == "C"


def test_answer_none_with_choices_passes():
    """answer=None is allowed even when choices are present."""
    p = AMCProblem(**valid_problem(answer=None))
    assert p.answer is None


# ── Existing GeneratedProblem tests (kept for regression) ────────────────────

def test_generated_problem_defaults():
    p = GeneratedProblem(
        statement="What is 1+1?",
        answer_choices=["1", "2", "3", "4", "5"],
        answer="B",
        solution="1+1=2",
        topics=["arithmetic"],
        difficulty=Difficulty.amc10_easy,
    )
    assert not p.verified
    assert p.inspiration_ids == []


def test_difficulty_values():
    assert Difficulty.amc10_easy == "AMC10_easy"
    assert Difficulty.amc12_hard == "AMC12_hard"
