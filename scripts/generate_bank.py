"""Batch-generate AMC problems from a YAML plan file.

Usage:
    python scripts/generate_bank.py --plan plans/smoke_test.yaml
    python scripts/generate_bank.py --plan plans/balanced_bank.yaml --concurrency 3
    python scripts/generate_bank.py --plan plans/balanced_bank.yaml --dry-run
    python scripts/generate_bank.py --plan plans/balanced_bank.yaml --resume --max-spend 5.00
    python scripts/generate_bank.py --plan plans/smoke_test.yaml --until-approved 3
"""
from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import logging
import signal
import sys
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from amc_gen.config import settings
from amc_gen.pipeline import generate_and_verify

logging.basicConfig(level=logging.WARNING, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)


# ── Plan loading ──────────────────────────────────────────────────────────────

@dataclass
class Task:
    idx: int
    topic: str
    difficulty: int
    concepts: list[str] | None
    subtopic: str | None = None


def _load_plan(plan_path: Path) -> tuple[str, dict, list[Task]]:
    with open(plan_path, encoding="utf-8") as f:
        plan = yaml.safe_load(f)

    name = plan.get("name", plan_path.stem)
    meta = {k: v for k, v in plan.items() if k != "problems"}

    tasks: list[Task] = []
    for item in plan.get("problems", []):
        topic = item["topic"]
        difficulty = int(item["difficulty"])
        concepts_raw = item.get("concepts")
        concepts = list(concepts_raw) if concepts_raw else None

        if "subtopics" in item:
            # Expand each subtopic entry into its own batch of tasks
            for sub in item["subtopics"]:
                sub_name = sub["name"]
                count = int(sub.get("count", 1))
                for _ in range(count):
                    tasks.append(Task(
                        idx=len(tasks),
                        topic=topic,
                        difficulty=difficulty,
                        concepts=concepts,
                        subtopic=sub_name,
                    ))
        else:
            count = int(item.get("count", 1))
            for _ in range(count):
                tasks.append(Task(
                    idx=len(tasks),
                    topic=topic,
                    difficulty=difficulty,
                    concepts=concepts,
                    subtopic=None,
                ))

    return name, meta, tasks


# ── Progress / resume ─────────────────────────────────────────────────────────

def _progress_path(out_dir: Path, plan_name: str) -> Path:
    return out_dir / f".{plan_name}.progress.json"


def _load_done(progress_file: Path) -> set[int]:
    if not progress_file.exists():
        return set()
    try:
        data = json.loads(progress_file.read_text(encoding="utf-8"))
        return set(data.get("done", []))
    except Exception:
        return set()


def _save_done(progress_file: Path, done: set[int]) -> None:
    progress_file.parent.mkdir(parents=True, exist_ok=True)
    progress_file.write_text(
        json.dumps({"done": sorted(done)}, indent=2),
        encoding="utf-8",
    )


def _count_approved(out_dir: Path) -> int:
    approved_file = out_dir / "approved" / "approved.jsonl"
    if not approved_file.exists():
        return 0
    try:
        return sum(1 for line in approved_file.open(encoding="utf-8") if line.strip())
    except Exception:
        return 0


# ── Stats ─────────────────────────────────────────────────────────────────────

@dataclass
class _Stats:
    counts: dict[str, int] = field(default_factory=lambda: {
        "approved": 0, "needs_review": 0, "rejected": 0, "error": 0
    })
    total_spend: float = 0.0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def record(self, result: dict) -> None:
        with self.lock:
            status = result.get("status", "error")
            self.counts[status] = self.counts.get(status, 0) + 1
            self.total_spend += result.get("total_cost_usd", 0.0)

    def postfix(self, until_approved: int | None = None) -> dict[str, Any]:
        c = self.counts
        d: dict[str, Any] = {
            "ok": c["approved"],
            "rev": c["needs_review"],
            "rej": c["rejected"],
            "err": c["error"],
            "spend": f"${self.total_spend:.3f}",
        }
        if until_approved:
            d["target"] = until_approved
        return d


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Batch-generate AMC problems from a YAML plan.")
    p.add_argument("--plan", required=True, type=Path, help="Path to plan YAML file")
    p.add_argument("--concurrency", type=int, default=2,
                   help="Number of parallel generate+verify threads (default: 2)")
    p.add_argument("--dry-run", action="store_true",
                   help="Print the expanded task list without calling the API")
    p.add_argument("--resume", action="store_true",
                   help="Skip tasks already recorded in the progress file")
    p.add_argument("--max-spend", type=float, default=None, metavar="USD",
                   help="Stop submitting new tasks once total spend exceeds this amount")
    p.add_argument("--until-approved", type=int, default=None, metavar="N",
                   help="Keep cycling the plan until N approved problems exist in the output dir")
    p.add_argument("--out-dir", type=Path, default=None,
                   help="Output directory (default: data/generated)")
    p.add_argument("--generator-model", default="claude-sonnet-4-6")
    p.add_argument("--judge-model", default="claude-opus-4-7")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    out_dir: Path = args.out_dir or settings.data_generated
    plan_name, meta, all_tasks = _load_plan(args.plan)
    progress_file = _progress_path(out_dir, plan_name)

    generator_model: str = meta.get("generator_model", args.generator_model)
    judge_model: str     = meta.get("judge_model", args.judge_model)

    if args.dry_run:
        mode = f"until {args.until_approved} approved" if args.until_approved else f"{len(all_tasks)} tasks"
        print(f"Plan: {plan_name}  ({mode})")
        print(f"  generator_model : {generator_model}")
        print(f"  judge_model     : {judge_model}")
        print(f"  out_dir         : {out_dir}")
        print()
        for t in all_tasks:
            concepts_str = ", ".join(t.concepts) if t.concepts else "—"
            sub_str = f"  subtopic={t.subtopic!r}" if t.subtopic else ""
            print(f"  [{t.idx:3d}] {t.topic:<20} diff={t.difficulty}  concepts={concepts_str}{sub_str}")
        if args.until_approved:
            print(f"\n  Will cycle the above tasks until {args.until_approved} approved problems exist.")
        return

    # ── Task source ───────────────────────────────────────────────────────────
    if args.until_approved:
        n_approved_start = _count_approved(out_dir)
        if n_approved_start >= args.until_approved:
            print(f"Already have {n_approved_start} approved problems — nothing to do.")
            return
        print(
            f"Plan '{plan_name}': running until {args.until_approved} approved "
            f"(have {n_approved_start} so far, need "
            f"{args.until_approved - n_approved_start} more)  "
            f"concurrency={args.concurrency}"
        )
        task_iter: Iterator[Task] = itertools.cycle(all_tasks)
        tqdm_total = None  # unknown upfront
        done: set[int] = set()
    else:
        done = _load_done(progress_file) if args.resume else set()
        if done:
            print(f"Resume: skipping {len(done)} already-completed task(s).")
        tasks = [t for t in all_tasks if t.idx not in done]
        if not tasks:
            print("All tasks already complete.")
            return
        print(
            f"Plan '{plan_name}': {len(tasks)} task(s) to run  "
            f"(concurrency={args.concurrency}, max_spend={args.max_spend})"
        )
        task_iter = iter(tasks)
        tqdm_total = len(tasks)

    stats = _Stats()
    n_approved = _count_approved(out_dir) if args.until_approved else 0
    stop_event = threading.Event()

    # Track source_example_ids used in the last 30 generations to force diversity
    _RECENT_IDS_PER_GEN = 4
    recent_ids: deque[str] = deque(maxlen=30 * _RECENT_IDS_PER_GEN)
    recent_ids_lock = threading.Lock()

    def _signal_handler(sig, frame):  # noqa: ARG001
        stop_event.set()
        print("\nInterrupt — waiting for in-flight tasks to finish…", flush=True)

    signal.signal(signal.SIGINT, _signal_handler)

    def _run(task: Task) -> dict | None:
        if stop_event.is_set():
            return None
        with recent_ids_lock:
            exclude = list(recent_ids)
        try:
            result = generate_and_verify(
                topic=task.topic,
                difficulty=task.difficulty,
                concepts=task.concepts,
                subtopic=task.subtopic,
                generator_model=generator_model,
                judge_model=judge_model,
                out_dir=out_dir,
                exclude_ids=exclude,
            )
        except Exception as exc:
            logger.error("Task failed unexpectedly: %s", exc)
            return {"status": "error", "total_cost_usd": 0.0}
        # Record source IDs used so next generations avoid them
        used = (result.get("problem") or {}).get("source_example_ids") or []
        if used:
            with recent_ids_lock:
                recent_ids.extend(used)
        return result

    # ── Dynamic producer-consumer loop ────────────────────────────────────────
    with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
        pending: dict[concurrent.futures.Future, Task] = {}

        def _submit_next() -> bool:
            """Submit the next task. Returns False if the source is exhausted."""
            if stop_event.is_set():
                return False
            try:
                task = next(task_iter)
                pending[executor.submit(_run, task)] = task
                return True
            except StopIteration:
                return False

        # Seed the initial batch
        for _ in range(args.concurrency):
            if not _submit_next():
                break

        with tqdm(total=tqdm_total, unit="prob", desc=plan_name) as pbar:
            while pending:
                done_futs, _ = concurrent.futures.wait(
                    pending, return_when=concurrent.futures.FIRST_COMPLETED
                )
                for future in done_futs:
                    task = pending.pop(future)
                    result = future.result()

                    if result is not None:
                        stats.record(result)
                        if not args.until_approved:
                            done.add(task.idx)
                            _save_done(progress_file, done)
                        if result.get("status") == "approved":
                            n_approved += 1

                    pbar.update(1)
                    pbar.set_postfix(stats.postfix(args.until_approved))

                    # Check stop conditions
                    if args.until_approved and n_approved >= args.until_approved:
                        print(
                            f"\nReached {n_approved} approved problem(s) — stopping.",
                            flush=True,
                        )
                        stop_event.set()

                    if args.max_spend and stats.total_spend >= args.max_spend and not stop_event.is_set():
                        print(f"\nSpend cap ${args.max_spend:.2f} reached — stopping.", flush=True)
                        stop_event.set()

                    # Submit next task to refill the pool
                    if not stop_event.is_set():
                        _submit_next()

    c = stats.counts
    print(
        f"\nDone. approved={c['approved']}  needs_review={c['needs_review']}  "
        f"rejected={c['rejected']}  error={c['error']}  "
        f"total_spend=${stats.total_spend:.4f}"
    )
    if args.until_approved:
        total_approved = _count_approved(out_dir)
        print(f"Total approved in output dir: {total_approved} / {args.until_approved}")


if __name__ == "__main__":
    main()
