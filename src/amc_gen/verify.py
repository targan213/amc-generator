"""Verify a generated problem: SymPy check + Claude double-check."""
import anthropic

from .config import settings
from .schema import GeneratedProblem


def verify_problem(
    problem: GeneratedProblem,
    client: anthropic.Anthropic,
) -> tuple[bool, str]:
    """Return (passed, notes)."""
    raise NotImplementedError
