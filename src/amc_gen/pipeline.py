"""Orchestrate the full generate → verify loop."""
import anthropic

from .config import settings
from .generate import generate_problem
from .retrieve import retrieve_similar
from .schema import Difficulty, GeneratedProblem
from .verify import verify_problem


def run_pipeline(
    topics: list[str],
    difficulty: Difficulty,
    n_attempts: int = 3,
) -> GeneratedProblem | None:
    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
    examples_text = [p.statement for p in retrieve_similar(" ".join(topics))]
    for _ in range(n_attempts):
        problem = generate_problem(topics, difficulty, examples_text, client)
        passed, notes = verify_problem(problem, client)
        problem.verified = passed
        problem.verification_notes = notes
        if passed:
            return problem
    return None
