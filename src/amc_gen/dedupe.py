"""Post-generation deduplication against the source ChromaDB index.

Embeds a generated problem and queries the source collection for its nearest
neighbour.  Returns (True, source_id) if cosine similarity exceeds the
threshold, (False, None) otherwise.

Falls back to (False, None) when ChromaDB is unavailable so that deduplication
never blocks the pipeline.
"""
from __future__ import annotations

import logging

logger = logging.getLogger(__name__)


def is_duplicate(
    problem_text: str,
    threshold: float = 0.92,
) -> tuple[bool, str | None]:
    """Return (True, nearest_id) if problem_text is too similar to any indexed problem.

    Parameters
    ----------
    problem_text : raw problem statement text
    threshold    : cosine-similarity cutoff; default 0.92 means near-identical wording

    Returns
    -------
    (True, source_id)  — too similar, reject
    (False, None)      — sufficiently novel, or ChromaDB unavailable
    """
    try:
        from .embed import get_collection, load_model, EMBED_MODEL, BGE_QUERY_PREFIX  # noqa: PLC0415

        model = load_model(EMBED_MODEL)
        query = BGE_QUERY_PREFIX + "Problem: " + problem_text
        embedding = model.encode([query], show_progress_bar=False).tolist()[0]

        collection = get_collection()
        if collection.count() == 0:
            return False, None

        results = collection.query(
            query_embeddings=[embedding],
            n_results=1,
            include=["distances"],
        )

        if not results["ids"][0]:
            return False, None

        distance = results["distances"][0][0]
        similarity = 1.0 - distance  # ChromaDB cosine: distance = 1 - similarity

        if similarity > threshold:
            nearest_id = results["ids"][0][0]
            logger.warning(
                "Duplicate detected: similarity=%.4f threshold=%.4f nearest=%s",
                similarity, threshold, nearest_id,
            )
            return True, nearest_id

        return False, None

    except Exception as exc:
        logger.debug("Deduplication check unavailable: %s", exc)
        return False, None
