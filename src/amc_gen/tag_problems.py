"""Use Claude to tag each problem with math topics."""
import anthropic

from .config import settings
from .schema import Problem


def tag_problem(problem: Problem, client: anthropic.Anthropic) -> list[str]:
    raise NotImplementedError


if __name__ == "__main__":
    tag_problem.__doc__
