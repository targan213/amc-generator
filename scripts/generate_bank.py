"""Batch-generate 1000 AMC-style problems and export to a question bank."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tqdm import tqdm

from amc_gen.export import export_bank
from amc_gen.pipeline import run_pipeline
from amc_gen.schema import Difficulty

TOPICS = ["algebra", "geometry", "number theory", "combinatorics", "probability"]
DIFFICULTIES = list(Difficulty)
TARGET = 1000


def main() -> None:
    problems = []
    with tqdm(total=TARGET) as bar:
        while len(problems) < TARGET:
            import random
            topic = random.sample(TOPICS, k=2)
            diff = random.choice(DIFFICULTIES)
            result = run_pipeline(topic, diff)
            if result:
                problems.append(result)
                bar.update(1)
    path = export_bank(problems)
    print(f"Saved {len(problems)} problems to {path}")


if __name__ == "__main__":
    main()
