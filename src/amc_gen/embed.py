"""Create vector embeddings for problems and store them in ChromaDB."""
from .config import settings


def build_index() -> None:
    raise NotImplementedError


if __name__ == "__main__":
    build_index()
