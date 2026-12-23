"""Orchestrate the full generate → verify loop."""
from __future__ import annotations

import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

import anthropic

from .config import settings
from .generate import AMCGenerator, GENERATOR_PROMPT_VERSION
from .verify import JUDGE_MODEL, verify

logger = logging.getLogger(__name__)

_SUBDIR: dict[str, str] = {
    "approved":     "approved",
    "needs_review": "needs_review",
    "rejected":     "rejected",
    "error":        "errors",
}


# ── Retrievers ────────────────────────────────────────────────────────────────

class _ChromaRetriever:
    def retrieve_similar(self, **kwargs):
        from . import retrieve as _r
        return _r.retrieve_similar(**kwargs)


def _flat_mmr_select(pool: list[dict], n: int, query_concepts: set[str]) -> list[dict]:
    """Greedy concept-Jaccard MMR for the flat-file retriever (no embeddings).

    Shuffles the candidate list before selection so that ties in concept-overlap
    score are broken randomly, producing different examples across repeated calls
    with the same query.
    """
    import random  # noqa: PLC0415

    if len(pool) <= n:
        return pool[:]

    def jaccard(a: dict, b: dict) -> float:
        ca = {c.lower() for c in a.get("concepts", [])}
        cb = {c.lower() for c in b.get("concepts", [])}
        union = len(ca | cb)
        return len(ca & cb) / union if union else 0.0

    def relevance(r: dict) -> float:
        rc = {c.lower() for c in r.get("concepts", [])}
        return len(rc & query_concepts) if query_concepts else 0.0

    selected: list[dict] = []
    # Shuffle first so Python's stable max() breaks score-ties randomly
    remaining = list(pool)
    random.shuffle(remaining)

    while len(selected) < n and remaining:
        def score(r: dict) -> float:
            max_sim = max((jaccard(r, s) for s in selected), default=0.0)
            return 0.5 * relevance(r) - 0.5 * max_sim

        best = max(remaining, key=score)
        selected.append(best)
        remaining.remove(best)

    return selected


class _FlatFileRetriever:
    def __init__(self, jsonl_path: Path | None = None) -> None:
        path = jsonl_path or (settings.data_processed / "amc_tagged.jsonl")
        self._records: list[dict] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                self._records.append(json.loads(line))
        # Load curated hard corpus (d≥3) for sharper few-shot examples at higher difficulties
        hard_path = settings.data_processed / "amc_hard_corpus.jsonl"
        self._hard_records: list[dict] = []
        self._hard_topics: set[str] = set()
        if hard_path.exists():
            for line in hard_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line:
                    self._hard_records.append(json.loads(line))
            self._hard_topics = {r.get("topic") for r in self._hard_records}

    def _candidate_source(self, topic: str, difficulty: int) -> list[dict]:
        """Use hard corpus for d≥3 when the topic has ≥2 examples at this difficulty."""
        if difficulty >= 3 and topic in self._hard_topics:
            count = sum(
                1 for r in self._hard_records
                if r.get("topic") == topic and r.get("difficulty") == difficulty
            )
            if count >= 2:
                return self._hard_records
        return self._records

    def retrieve_similar(
        self,
        topic: str,
        difficulty: int,
        concepts: list[str] | None = None,
        n: int = 4,
        exclude_ids: list[str] | None = None,
        subtopic: str | None = None,
        **_kwargs,  # absorb mmr_k / mmr_lambda from ChromaDB path
    ) -> list[dict]:
        exclude = set(exclude_ids or [])
        query_concepts = {c.lower() for c in (concepts or [])}
        subtopic_lower = subtopic.lower() if subtopic else None

        pool = []
        for r in self._candidate_source(topic, difficulty):
            if r.get("topic") != topic:
                continue
            if r.get("difficulty") != difficulty:
                continue
            if r.get("source") in exclude:
                continue
            # Soft subtopic filter: keyword match in stored subtopic or concepts_str
            if subtopic_lower:
                stored_sub = (r.get("subtopic") or "").lower()
                stored_con = (r.get("concepts_str") or "").lower()
                if subtopic_lower not in stored_sub and subtopic_lower not in stored_con:
                    # Try individual words of the subtopic hint
                    words = subtopic_lower.split()
                    if not any(w in stored_sub or w in stored_con for w in words):
                        continue
            pool.append(r)

        # Sort by concept overlap with query, then apply MMR-lite for diversity
        if query_concepts:
            pool.sort(key=lambda r: -len(query_concepts & {c.lower() for c in r.get("concepts", [])}))

        selected = _flat_mmr_select(pool, n, query_concepts)

        results = []
        for r in selected:
            concepts_list = r.get("concepts") or []
            results.append({
                "source":       r.get("source", ""),
                "document":     r.get("problem", ""),
                "topic":        r.get("topic", ""),
                "difficulty":   r.get("difficulty", 0),
                "subtopic":     r.get("subtopic", ""),
                "concepts_str": "|".join(concepts_list),
                "score":        1.0,
            })
        return results


_retriever_instance = None


def _get_retriever():
    global _retriever_instance
    if _retriever_instance is not None:
        return _retriever_instance
    try:
        from . import retrieve as _r
        _r.retrieve_similar(topic="algebra", difficulty=2, n=1)
        _retriever_instance = _ChromaRetriever()
        logger.info("pipeline: using ChromaDB retriever")
    except Exception as exc:
        logger.warning("pipeline: ChromaDB unavailable (%s) — using flat-file retriever", exc)
        _retriever_instance = _FlatFileRetriever()
    return _retriever_instance


# ── Status logic ──────────────────────────────────────────────────────────────

def _compute_status(vr) -> str:
    if vr.passed:
        return "approved"
    if vr.layer_1_ok:
        if vr.layer_3_verdict == "approve_with_revisions":
            return "needs_review"
        if vr.layer_2_ok is False and vr.layer_3_verdict == "approve":
            return "needs_review"
    return "rejected"


# ── JSONL output ──────────────────────────────────────────────────────────────

def _write_record(record: dict, out_dir: Path, status: str) -> Path:
    subdir = out_dir / _SUBDIR[status]
    subdir.mkdir(parents=True, exist_ok=True)
    out_file = subdir / f"{status}.jsonl"
    with open(out_file, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return out_file


# ── Public entry point ────────────────────────────────────────────────────────

def generate_and_verify(
    topic: str,
    difficulty: int,
    concepts: list[str] | None = None,
    subtopic: str | None = None,
    generator_model: str = "claude-sonnet-4-6",
    judge_model: str = JUDGE_MODEL,
    out_dir: Path | None = None,
    n_examples: int = 4,
    temperature: float = 0.8,
    anthropic_client: anthropic.Anthropic | None = None,
    exclude_ids: list[str] | None = None,
) -> dict:
    """Generate one AMC-style problem and verify it.

    Returns a dict with keys:
        generated_id, status, topic, difficulty, concepts,
        generation_cost_usd, judge_cost_usd, total_cost_usd,
        timestamp, prompt_template_version, problem, verification.

    status: 'approved' | 'needs_review' | 'rejected' | 'error'
    """
    out_dir = out_dir or settings.data_generated
    generated_id = str(uuid.uuid4())
    timestamp = datetime.now(timezone.utc).isoformat()

    client = anthropic_client or anthropic.Anthropic(api_key=settings.anthropic_api_key)
    retriever = _get_retriever()
    gen = AMCGenerator(retriever=retriever, model=generator_model)

    problem = gen.generate(
        topic=topic,
        difficulty=difficulty,
        concepts=concepts,
        n_examples=n_examples,
        temperature=temperature,
        subtopic=subtopic,
        exclude_ids=exclude_ids,
    )

    if problem is None:
        record: dict = {
            "generated_id":            generated_id,
            "status":                  "error",
            "topic":                   topic,
            "difficulty":              difficulty,
            "concepts":                concepts or [],
            "generation_cost_usd":     gen.total_cost,
            "judge_cost_usd":          0.0,
            "total_cost_usd":          gen.total_cost,
            "timestamp":               timestamp,
            "prompt_template_version": GENERATOR_PROMPT_VERSION,
            "problem":                 None,
            "verification":            None,
        }
        _write_record(record, out_dir, "error")
        return record

    generation_cost = gen.total_cost

    vr = verify(problem, client=client, judge_model=judge_model)
    status = _compute_status(vr)

    # Post-verification deduplication check (only for problems that would be approved)
    dup_reason: str | None = None
    if status == "approved":
        try:
            from .dedupe import is_duplicate  # noqa: PLC0415
            is_dup, dup_id = is_duplicate(problem.get("problem", ""))
            if is_dup:
                status = "rejected"
                dup_reason = f"duplicate_of_{dup_id}"
                logger.warning("Generated problem rejected as duplicate of %s", dup_id)
        except Exception as e:
            logger.debug("Deduplication check skipped: %s", e)

    verification_reasons = list(vr.reasons)
    if dup_reason:
        verification_reasons.append(dup_reason)

    record = {
        "generated_id":            generated_id,
        "status":                  status,
        "topic":                   topic,
        "difficulty":              difficulty,
        "concepts":                problem.get("concepts") or [],
        "generation_cost_usd":     generation_cost,
        "judge_cost_usd":          vr.judge_cost_usd,
        "total_cost_usd":          generation_cost + vr.judge_cost_usd,
        "timestamp":               timestamp,
        "prompt_template_version": problem["prompt_template_version"],
        "problem":                 problem,
        "verification": {
            "passed":          vr.passed and dup_reason is None,
            "layer_1_ok":      vr.layer_1_ok,
            "layer_2_ok":      vr.layer_2_ok,
            "layer_3_verdict": vr.layer_3_verdict,
            "reasons":         verification_reasons,
            "judge_raw":       vr.judge_raw,
        },
    }
    _write_record(record, out_dir, status)
    return record
