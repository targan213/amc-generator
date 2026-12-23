"""
Retrieve similar AMC problems from the ChromaDB vector index.

Usage (from Python):
    from amc_gen.retrieve import retrieve_similar

    problems = retrieve_similar(
        topic="geometry",
        difficulty=4,
        concepts=["similar triangles", "area ratios"],
        n=5,
    )
"""

from __future__ import annotations

from .embed import EMBED_MODEL, BGE_QUERY_PREFIX, get_collection, load_model

_model = None


def _get_model():
    global _model
    if _model is None:
        _model = load_model(EMBED_MODEL)
    return _model


# ── MMR helpers ───────────────────────────────────────────────────────────────

def _cosine_sim(a: list[float], b: list[float]) -> float:
    import numpy as np  # noqa: PLC0415
    av, bv = np.array(a, dtype=float), np.array(b, dtype=float)
    denom = np.linalg.norm(av) * np.linalg.norm(bv)
    return float(np.dot(av, bv) / denom) if denom > 1e-9 else 0.0


def _mmr_select(
    candidate_embeddings: list[list[float]],
    sim_to_query: list[float],
    n: int,
    mmr_lambda: float = 0.5,
    noise_scale: float = 0.005,
) -> list[int]:
    """Return indices of n candidates chosen by Maximal Marginal Relevance.

    Maximises: lambda * sim_to_query[i] - (1-lambda) * max_sim_to_already_picked[i]

    A small Gaussian noise (std=noise_scale) is added to the similarity scores
    before selection so that repeated calls with the same query return varied
    examples rather than the identical deterministic top-n.
    """
    import random  # noqa: PLC0415

    k = len(candidate_embeddings)
    if k <= n:
        return list(range(k))

    # Perturb similarity scores slightly so tied/near-tied candidates vary across calls
    perturbed = [s + random.gauss(0, noise_scale) for s in sim_to_query]

    selected: list[int] = []
    remaining: list[int] = list(range(k))

    # Seed with the candidate most similar to the query (after perturbation)
    best = max(remaining, key=lambda i: perturbed[i])
    selected.append(best)
    remaining.remove(best)

    while len(selected) < n and remaining:
        scores: list[tuple[float, int]] = []
        for i in remaining:
            max_redundancy = max(
                _cosine_sim(candidate_embeddings[i], candidate_embeddings[j])
                for j in selected
            )
            score = mmr_lambda * perturbed[i] - (1 - mmr_lambda) * max_redundancy
            scores.append((score, i))
        best = max(scores, key=lambda x: x[0])[1]
        selected.append(best)
        remaining.remove(best)

    return selected


# ── Public retrieval function ─────────────────────────────────────────────────

def retrieve_similar(
    topic: str,
    difficulty: int,
    concepts: list[str] | None = None,
    n: int = 4,
    exclude_ids: list[str] | None = None,
    subtopic: str | None = None,
    mmr_k: int = 20,
    mmr_lambda: float = 0.5,
) -> list[dict]:
    """
    Return n diverse problems matching topic/difficulty using MMR selection.

    Parameters
    ----------
    topic       : e.g. "geometry", "algebra"
    difficulty  : integer 1-5
    concepts    : optional list of concept strings used to build the query
    n           : number of results to return
    exclude_ids : source IDs to exclude (e.g. recently used examples)
    subtopic    : optional subtopic hint added to the embedding query
    mmr_k       : candidate pool size before MMR selection (default 20)
    mmr_lambda  : MMR trade-off; 1.0 = pure similarity, 0.0 = pure diversity
    """
    concepts = concepts or []

    query_text = (
        BGE_QUERY_PREFIX
        + f"Topic: {topic}. "
        + (f"Subtopic: {subtopic}. " if subtopic else "")
        + (f"Concepts: {', '.join(concepts)}. " if concepts else "")
        + f"Difficulty: {difficulty}."
    )

    model = _get_model()
    query_embedding = model.encode([query_text], show_progress_bar=False).tolist()[0]

    collection = get_collection()

    where: dict = {
        "$and": [
            {"topic":      {"$eq": topic}},
            {"difficulty": {"$eq": difficulty}},
        ]
    }

    # Fetch a large candidate pool for MMR; over-fetch to absorb exclusions
    exclude = set(exclude_ids or [])
    total = collection.count()
    fetch_k = min(mmr_k + len(exclude) + 10, total)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=fetch_k,
        where=where,
        include=["documents", "metadatas", "distances", "embeddings"],
    )

    ids        = results["ids"][0]
    documents  = results["documents"][0]
    metadatas  = results["metadatas"][0]
    distances  = results["distances"][0]
    embeddings = results["embeddings"][0]

    # Python-side exclusion (works even if source not yet in metadata)
    candidates = [
        {
            "idx":       i,
            "id":        doc_id,
            "doc":       doc,
            "meta":      meta,
            "sim":       round(1.0 - dist, 6),
            "embedding": emb,
        }
        for i, (doc_id, doc, meta, dist, emb) in enumerate(
            zip(ids, documents, metadatas, distances, embeddings)
        )
        if doc_id not in exclude
    ]

    if not candidates:
        return []

    # Apply MMR on the filtered candidate pool (up to mmr_k)
    pool = candidates[:mmr_k]
    selected_indices = _mmr_select(
        candidate_embeddings=[c["embedding"] for c in pool],
        sim_to_query=[c["sim"] for c in pool],
        n=n,
        mmr_lambda=mmr_lambda,
    )

    output = []
    for idx in selected_indices:
        c = pool[idx]
        entry = dict(c["meta"])
        entry["source"]   = c["id"]
        entry["document"] = c["doc"]
        entry["score"]    = c["sim"]
        output.append(entry)

    return output
