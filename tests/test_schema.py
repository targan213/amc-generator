import pytest
from amc_gen.schema import Difficulty, GeneratedProblem, Problem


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
