"""
Extract 50 hard (difficulty >= 3) problems per topic from amc_tagged.jsonl.
Output: data/processed/amc_hard_corpus.jsonl  (200 problems total)
"""
import json
import random
from collections import defaultdict
from pathlib import Path

TOPICS = ["algebra", "geometry", "number_theory", "combinatorics"]
N_PER_TOPIC = 50
MIN_DIFFICULTY = 3
SEED = 42

src = Path("data/processed/amc_tagged.jsonl")
dst = Path("data/processed/amc_hard_corpus.jsonl")

records = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines() if l.strip()]

buckets: dict[str, list] = defaultdict(list)
for r in records:
    t = r.get("topic")
    d = r.get("difficulty")
    if t in TOPICS and isinstance(d, int) and d >= MIN_DIFFICULTY:
        buckets[t].append(r)

rng = random.Random(SEED)
selected = []
for topic in TOPICS:
    pool = buckets[topic]
    n = min(N_PER_TOPIC, len(pool))
    chosen = rng.sample(pool, n)
    # Sort within topic by difficulty descending so hardest come first
    chosen.sort(key=lambda r: r.get("difficulty", 0), reverse=True)
    selected.extend(chosen)
    print(f"{topic}: {n} problems  (d3={sum(1 for r in chosen if r.get('difficulty')==3)}, "
          f"d4={sum(1 for r in chosen if r.get('difficulty')==4)}, "
          f"d5={sum(1 for r in chosen if r.get('difficulty')==5)})")

dst.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in selected) + "\n", encoding="utf-8")
print(f"\nWrote {len(selected)} problems to {dst}")
