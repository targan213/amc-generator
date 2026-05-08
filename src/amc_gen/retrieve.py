"""Search the ChromaDB vector index for similar problems."""
from .config import settings
from .schema import Problem


def retrieve_similar(query: str, n: int | None = None) -> list[Problem]:
    raise NotImplementedError
