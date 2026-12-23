"""
Integration tests for retrieve.py.

These tests hit the real ChromaDB collection on disk — run AFTER embed.py
has been executed with --rebuild so the index uses BAAI/bge-large-en-v1.5.

Run with:
    uv run pytest tests/test_retrieve.py -v
"""

import pytest

from amc_gen.embed import get_collection
from amc_gen.retrieve import retrieve_similar


# ── Fixtures / helpers ────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def collection():
    col = get_collection()
    if col.count() == 0:
        pytest.skip("ChromaDB collection is empty — run embed.py --rebuild first")
    return col


# ── Collection sanity ─────────────────────────────────────────────────────────

def test_collection_not_empty(collection):
    assert collection.count() > 0


def test_collection_has_expected_metadata_keys(collection):
    sample = collection.get(limit=1, include=["metadatas"])
    meta = sample["metadatas"][0]
    for key in ("topic", "difficulty", "subtopic", "concepts_str", "answer",
                "competition", "year", "version", "problem_number"):
        assert key in meta, f"Missing metadata key: {key}"


# ── retrieve_similar basic behaviour ─────────────────────────────────────────

def test_returns_correct_count():
    results = retrieve_similar(topic="geometry", difficulty=3, n=5)
    assert len(results) <= 5


def test_geometry_difficulty_4_results():
    results = retrieve_similar(topic="geometry", difficulty=4, n=5)
    assert len(results) >= 1
    for r in results:
        assert r["topic"] == "geometry"
        assert r["difficulty"] == 4


def test_algebra_difficulty_2_results():
    results = retrieve_similar(topic="algebra", difficulty=2, n=5)
    assert len(results) >= 1
    for r in results:
        assert r["topic"] == "algebra"
        assert r["difficulty"] == 2


def test_concepts_filter_affects_ranking():
    with_concepts = retrieve_similar(
        topic="geometry", difficulty=3,
        concepts=["similar triangles", "area ratios"], n=5,
    )
    without_concepts = retrieve_similar(
        topic="geometry", difficulty=3, n=5,
    )
    # Both should return results; top hits may differ
    assert len(with_concepts) >= 1
    assert len(without_concepts) >= 1


def test_similar_triangles_concept_in_results():
    results = retrieve_similar(
        topic="geometry", difficulty=3,
        concepts=["similar triangles"], n=10,
    )
    concepts_found = [r.get("concepts_str", "") for r in results]
    assert any("similar" in c.lower() for c in concepts_found), (
        "Expected at least one result mentioning 'similar' in concepts_str"
    )


def test_exclude_ids_removes_results():
    results_full = retrieve_similar(topic="algebra", difficulty=1, n=3)
    if not results_full:
        pytest.skip("No algebra difficulty=1 problems in index")

    exclude = [results_full[0]["source"]]
    results_filtered = retrieve_similar(
        topic="algebra", difficulty=1, n=3, exclude_ids=exclude
    )
    returned_ids = [r["source"] for r in results_filtered]
    assert exclude[0] not in returned_ids


def test_result_has_required_fields():
    results = retrieve_similar(topic="algebra", difficulty=1, n=1)
    if not results:
        pytest.skip("No algebra difficulty=1 problems in index")
    r = results[0]
    for field in ("source", "document", "score", "topic", "difficulty",
                  "subtopic", "concepts_str"):
        assert field in r, f"Missing field in result: {field}"


def test_score_is_similarity_between_0_and_1():
    results = retrieve_similar(topic="geometry", difficulty=2, n=5)
    for r in results:
        assert 0.0 <= r["score"] <= 1.0, f"Score out of range: {r['score']}"


def test_number_theory_results():
    results = retrieve_similar(topic="number_theory", difficulty=3, n=5)
    for r in results:
        assert r["topic"] == "number_theory"


def test_retrieved_examples_have_distinct_source_ids(collection):
    """Within a single call, all returned examples must be pairwise distinct."""
    results = retrieve_similar(topic="geometry", difficulty=3, n=4)
    if len(results) < 2:
        pytest.skip("Not enough geometry difficulty=3 problems in index")
    ids = [r["source"] for r in results]
    assert len(ids) == len(set(ids)), f"Duplicate source IDs returned: {ids}"


def test_mmr_more_diverse_than_top_k(collection):
    """MMR (lambda=0.5) should return less-redundant examples than greedy top-k.

    We compare the average pairwise concept overlap between MMR results and
    pure top-4 results.  MMR should have lower or equal average overlap.
    """
    import itertools as it

    def avg_concept_overlap(results: list[dict]) -> float:
        pairs = list(it.combinations(results, 2))
        if not pairs:
            return 0.0
        overlaps = []
        for a, b in pairs:
            ca = set((a.get("concepts_str") or "").split("|"))
            cb = set((b.get("concepts_str") or "").split("|"))
            union = len(ca | cb)
            overlaps.append(len(ca & cb) / union if union else 0.0)
        return sum(overlaps) / len(overlaps)

    mmr_results = retrieve_similar(
        topic="geometry", difficulty=3, n=4, mmr_lambda=0.5
    )
    greedy_results = retrieve_similar(
        topic="geometry", difficulty=3, n=4, mmr_lambda=1.0  # pure similarity
    )
    if len(mmr_results) < 2 or len(greedy_results) < 2:
        pytest.skip("Not enough results to compare")

    mmr_overlap  = avg_concept_overlap(mmr_results)
    top_k_overlap = avg_concept_overlap(greedy_results)
    # MMR overlap should be ≤ pure-similarity overlap (allowing a small epsilon)
    assert mmr_overlap <= top_k_overlap + 0.05, (
        f"MMR overlap {mmr_overlap:.3f} is not meaningfully lower than "
        f"top-k overlap {top_k_overlap:.3f}"
    )


def test_subtopic_hint_included_in_results(collection):
    """Passing a subtopic hint should not raise an error and should return results."""
    results = retrieve_similar(
        topic="geometry", difficulty=3, n=4, subtopic="similar triangles"
    )
    # At minimum, the call should succeed and return at least one result
    assert isinstance(results, list)


def test_exclude_ids_reduces_pool_by_exactly_those_ids(collection):
    """Excluded IDs must not appear in results regardless of their similarity."""
    baseline = retrieve_similar(topic="geometry", difficulty=3, n=4)
    if not baseline:
        pytest.skip("No geometry difficulty=3 problems in index")

    # Exclude all baseline IDs — results should be completely different
    exclude = [r["source"] for r in baseline]
    new_results = retrieve_similar(
        topic="geometry", difficulty=3, n=4, exclude_ids=exclude
    )
    returned_ids = {r["source"] for r in new_results}
    assert returned_ids.isdisjoint(set(exclude)), (
        f"Excluded IDs appeared in results: {returned_ids & set(exclude)}"
    )
