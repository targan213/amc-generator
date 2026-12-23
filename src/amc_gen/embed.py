"""
Build a ChromaDB vector index from data/processed/amc_tagged.jsonl.

Embedding text format:
    "Topic: {topic}. {subtopic}. Concepts: {concepts}. Problem: {problem} Solution: {solution}"

Usage:
    python -m amc_gen.embed [--input FILE] [--rebuild]

--rebuild drops and recreates the collection from scratch.
Re-running without --rebuild is safe (skips already-indexed IDs).
"""

import argparse
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from .config import settings

COLLECTION_NAME = "amc_problems"
BATCH_SIZE = 32
EMBED_MODEL = "BAAI/bge-large-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


# ── Helpers used by retrieve.py ───────────────────────────────────────────────

def get_collection(
    chroma_path: str | None = None,
    collection_name: str = COLLECTION_NAME,
) -> chromadb.Collection:
    """Return the persistent ChromaDB collection (creates if absent)."""
    path = chroma_path or settings.chroma_path
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )


def load_model(model_name: str = EMBED_MODEL) -> SentenceTransformer:
    return SentenceTransformer(model_name)


# ── Text preparation ──────────────────────────────────────────────────────────

def _embed_text(record: dict) -> str:
    topic    = record.get("topic", "") or ""
    subtopic = record.get("subtopic", "") or ""
    concepts = record.get("concepts") or []
    problem  = record.get("problem", "") or ""
    solution = record.get("solution", "") or ""
    concepts_str = ", ".join(concepts) if isinstance(concepts, list) else concepts
    return (
        f"Topic: {topic}. {subtopic}. "
        f"Concepts: {concepts_str}. "
        f"Problem: {problem} Solution: {solution}"
    )


def _metadata(record: dict) -> dict:
    """Flatten record fields into ChromaDB-compatible metadata (str/int/float only)."""
    concepts = record.get("concepts") or []
    concepts_str = "|".join(concepts) if isinstance(concepts, list) else (concepts or "")
    return {
        "source":         str(record.get("source") or ""),  # stored for $nin filtering
        "competition":    str(record.get("competition") or ""),
        "year":           int(record.get("year") or 0),
        "version":        str(record.get("version") or ""),
        "problem_number": int(record.get("problem_number") or 0),
        "difficulty":     int(record.get("difficulty") or 0),
        "topic":          str(record.get("topic") or ""),
        "subtopic":       str(record.get("subtopic") or ""),
        "answer":         str(record.get("answer") or ""),
        "concepts_str":   concepts_str,
    }


# ── Main index builder ────────────────────────────────────────────────────────

def build_index(
    input_path: Path | None = None,
    chroma_path: str | None = None,
    rebuild: bool = False,
) -> None:
    input_path = input_path or settings.data_processed / "amc_tagged.jsonl"

    if not input_path.exists():
        raise FileNotFoundError(f"Tagged dataset not found: {input_path}")

    records = [
        json.loads(l)
        for l in input_path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    print(f"Loaded {len(records):,} records from {input_path.name}")

    # ── ChromaDB setup ────────────────────────────────────────────────────────
    path = chroma_path or settings.chroma_path
    client = chromadb.PersistentClient(path=path)

    if rebuild:
        try:
            client.delete_collection(COLLECTION_NAME)
            print(f"Dropped existing collection '{COLLECTION_NAME}'")
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    existing = collection.count()
    print(f"Collection '{COLLECTION_NAME}': {existing:,} existing vectors")

    if existing > 0 and not rebuild:
        existing_ids = set(collection.get(include=[])["ids"])
        records = [r for r in records if r["source"] not in existing_ids]
        print(f"Skipping {existing:,} already indexed — embedding {len(records):,} new")

    if not records:
        print("Nothing to embed.")
        return

    # ── Load embedding model ──────────────────────────────────────────────────
    print(f"Loading embedding model '{EMBED_MODEL}' …")
    model = load_model()

    # ── Embed and upsert in batches ───────────────────────────────────────────
    with tqdm(total=len(records), desc="Embedding", unit="prob") as pbar:
        for i in range(0, len(records), BATCH_SIZE):
            batch = records[i : i + BATCH_SIZE]

            texts      = [_embed_text(r) for r in batch]
            embeddings = model.encode(texts, show_progress_bar=False).tolist()
            ids        = [r["source"] for r in batch]
            documents  = [r.get("problem", "") for r in batch]
            metadatas  = [_metadata(r) for r in batch]

            collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=documents,
                metadatas=metadatas,
            )
            pbar.update(len(batch))

    final_count = collection.count()
    print(f"\nDone. Collection now contains {final_count:,} vectors.")
    print(f"ChromaDB path: {path}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build ChromaDB vector index from tagged problems.")
    p.add_argument("--input", type=Path, default=None,
                   help="Tagged JSONL (default: data/processed/amc_tagged.jsonl)")
    p.add_argument("--chroma-path", type=str, default=None,
                   help="ChromaDB directory (default: chroma_db/)")
    p.add_argument("--rebuild", action="store_true",
                   help="Drop and rebuild the collection from scratch")
    return p.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    build_index(
        input_path=args.input,
        chroma_path=args.chroma_path,
        rebuild=args.rebuild,
    )
