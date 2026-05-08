"""Call Claude to generate a new AMC-style problem given retrieved examples."""
import anthropic

from .config import settings
from .schema import Difficulty, GeneratedProblem


def generate_problem(
    topics: list[str],
    difficulty: Difficulty,
    examples: list[str],
    client: anthropic.Anthropic,
) -> GeneratedProblem:
    raise NotImplementedError
