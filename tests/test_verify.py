import pytest
from amc_gen.schema import Difficulty, GeneratedProblem


@pytest.fixture
def sample_problem():
    return GeneratedProblem(
        statement="What is 2+2?",
        answer_choices=["2", "3", "4", "5", "6"],
        answer="C",
        solution="2+2=4",
        topics=["arithmetic"],
        difficulty=Difficulty.amc10_easy,
    )


def test_verify_placeholder(sample_problem):
    # TODO: replace with real verify_problem call once implemented
    assert sample_problem.answer == "C"
