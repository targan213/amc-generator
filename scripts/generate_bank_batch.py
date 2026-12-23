"""
Overnight batch-API variant of generate_bank.py.

Uses the Anthropic Messages Batch API for both generation and judging, giving
significant cost savings vs real-time API for long runs.

Two-phase flow:
  Phase 1 — submit all generation requests as one batch, poll until done,
             run Layer 1 + Layer 2 (structural + SymPy) locally.
  Phase 2 — submit all Layer-1 passers to a judge batch, poll until done,
             finalize status and write output files.

State is saved after each phase so the run can be interrupted and resumed
with --resume.

Usage:
  python scripts/generate_bank_batch.py --plan plans/hundred.yaml --until-approved 100
  python scripts/generate_bank_batch.py --plan plans/hundred.yaml --until-approved 100 --resume
  python scripts/generate_bank_batch.py --plan plans/hundred.yaml --until-approved 100 --n-attempts 250
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import yaml
from pydantic import ValidationError

import anthropic

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from amc_gen.config import settings
from amc_gen.generate import (
    GENERATOR_PROMPT_VERSION,
    SYSTEM_PROMPT,
    _MODEL_PRICING,
    _DEFAULT_PRICING,
    _build_prompt,
    _extract_json,
    GeneratedProblemRaw,
)
from amc_gen.verify import (
    _JUDGE_MODEL_PRICING,
    _JUDGE_DEFAULT_PRICING,
    _VALID_VERDICTS,
    JUDGE_VERBOSITY_WARN,
    _build_judge_prompt,
    _check_layer1,
    _check_layer2,
)
from amc_gen.pipeline import _get_retriever, _write_record

# ── Constants ─────────────────────────────────────────────────────────────────

DEFAULT_GENERATOR_MODEL  = "claude-opus-5-5"
DEFAULT_JUDGE_MODEL      = "claude-sonnet-4-6"
_APPROVAL_RATE_ESTIMATE  = 0.45   # conservative; used to auto-size the batch
_BATCH_OVERSAMPLE        = 1.5    # submit 50% more than the bare minimum
POLL_INTERVAL            = 60     # seconds between status checks

JUDGE_SYSTEM = (
    "You are an expert AMC 10/12 math competition judge. "
    "Your job is to independently verify generated problems for mathematical correctness, "
    "quality, and suitability for AMC 10/12 competitions. "
    "Be rigorous and skeptical — reject problems with any mathematical error, ambiguity, "
    "or style that is unsuitable for the AMC 10/12 audience."
)


# ── Plan loading ──────────────────────────────────────────────────────────────

@dataclass
class Task:
    idx:        int
    topic:      str
    difficulty: int
    concepts:   list[str] | None
    subtopic:   str | None = None


def _load_plan(plan_path: Path) -> tuple[str, dict, list[Task]]:
    with open(plan_path, encoding="utf-8") as f:
        plan = yaml.safe_load(f)
    name = plan.get("name", plan_path.stem)
    meta = {k: v for k, v in plan.items() if k != "problems"}
    tasks: list[Task] = []
    for item in plan.get("problems", []):
        count = int(item.get("count", 1))
        concepts_raw = item.get("concepts")
        concepts = list(concepts_raw) if concepts_raw else None
        for _ in range(count):
            tasks.append(Task(
                idx=len(tasks),
                topic=item["topic"],
                difficulty=int(item["difficulty"]),
                concepts=concepts,
                subtopic=None,
            ))
    return name, meta, tasks


# ── Output directory helpers ──────────────────────────────────────────────────

def _count_approved(out_dir: Path) -> int:
    f = out_dir / "approved" / "approved.jsonl"
    if not f.exists():
        return 0
    return sum(1 for line in f.open(encoding="utf-8") if line.strip())


# ── State helpers ─────────────────────────────────────────────────────────────

def _state_path(out_dir: Path, plan_name: str) -> Path:
    return out_dir / f".{plan_name}.batch_state.json"


def _load_state(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {}


def _save_state(path: Path, state: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")


# ── Custom ID helpers (batch API: [a-zA-Z0-9_-], max 64 chars) ───────────────

def _gen_cid(idx: int) -> str:
    return f"gen_{idx:04d}_{uuid.uuid4().hex[:8]}"


def _judge_cid(gen_custom_id: str) -> str:
    return "jdg_" + gen_custom_id[4:]   # swap "gen_" prefix → "jdg_"


# ── Batch polling ─────────────────────────────────────────────────────────────

def _poll_until_done(client: anthropic.Anthropic, batch_id: str, label: str) -> None:
    while True:
        batch = client.messages.batches.retrieve(batch_id)
        c = batch.request_counts
        ts = datetime.now().strftime("%H:%M:%S")
        print(
            f"  [{ts}] {label}: {batch.processing_status}  "
            f"processing={c.processing}  succeeded={c.succeeded}  errored={c.errored}",
            flush=True,
        )
        if batch.processing_status == "ended":
            return
        time.sleep(POLL_INTERVAL)


# ── Phase 1: submit generation batch ─────────────────────────────────────────

def phase_submit_gen(
    state:           dict,
    all_tasks:       list[Task],
    n_attempts:      int,
    generator_model: str,
    client:          anthropic.Anthropic,
    state_path:      Path,
) -> None:
    print(f"\nPhase 1 — building prompts and submitting {n_attempts} generation requests …")
    retriever = _get_retriever()

    batch_requests = []
    task_meta      = []

    for i, task in enumerate(itertools.islice(itertools.cycle(all_tasks), n_attempts)):
        examples = retriever.retrieve_similar(
            topic=task.topic,
            difficulty=task.difficulty,
            concepts=task.concepts,
            n=4,
            subtopic=task.subtopic,
        )
        prompt = _build_prompt(task.topic, task.difficulty, task.concepts, examples, subtopic=task.subtopic)
        cid = _gen_cid(i)

        batch_requests.append({
            "custom_id": cid,
            "params": {
                "model":      generator_model,
                "max_tokens": 8192,
                "system":     SYSTEM_PROMPT,
                "messages":   [{"role": "user", "content": prompt}],
            },
        })
        task_meta.append({
            "custom_id":               cid,
            "generated_id":            str(uuid.uuid4()),
            "topic":                   task.topic,
            "difficulty":              task.difficulty,
            "concepts":                task.concepts or [],
            "source_example_ids":      [ex["source"] for ex in examples],
            "timestamp":               datetime.now(timezone.utc).isoformat(),
            "prompt_template_version": GENERATOR_PROMPT_VERSION,
        })

    batch = client.messages.batches.create(requests=batch_requests)
    print(f"  Submitted  batch_id={batch.id}  n={len(batch_requests)}")

    state.update({
        "gen_batch_id":  batch.id,
        "gen_submitted": True,
        "gen_done":      False,
        "tasks":         task_meta,
        "gen_results":   {},
    })
    _save_state(state_path, state)


# ── Phase 2: collect generation results, run L1 + L2 ─────────────────────────

def phase_collect_gen(
    state:           dict,
    generator_model: str,
    client:          anthropic.Anthropic,
    state_path:      Path,
) -> None:
    batch_id = state["gen_batch_id"]
    print(f"\nPhase 2 — waiting for generation batch {batch_id} …")
    _poll_until_done(client, batch_id, "generation")

    tasks_by_cid: dict[str, dict] = {t["custom_id"]: t for t in state["tasks"]}
    price_in, price_out = _MODEL_PRICING.get(generator_model, _DEFAULT_PRICING)
    gen_results: dict[str, dict] = {}

    print("  Processing results + running Layer 1/2 …")
    for result in client.messages.batches.results(batch_id):
        cid  = result.custom_id
        task = tasks_by_cid.get(cid, {})

        if result.result.type != "succeeded":
            gen_results[cid] = {"outcome": "api_error", "error": str(result.result.type), "cost": 0.0}
            continue

        msg  = result.result.message
        cost = (
            msg.usage.input_tokens  / 1_000_000 * price_in
            + msg.usage.output_tokens / 1_000_000 * price_out
        )

        raw_text = next((b.text for b in msg.content if b.type == "text"), None)
        if raw_text is None:
            gen_results[cid] = {"outcome": "parse_error", "error": "no text block in response", "cost": cost}
            continue

        try:
            data   = json.loads(_extract_json(raw_text))
            parsed = GeneratedProblemRaw(**data)
        except (json.JSONDecodeError, ValidationError) as exc:
            gen_results[cid] = {"outcome": "parse_error", "error": str(exc), "cost": cost}
            continue

        problem = parsed.model_dump()
        problem["source_example_ids"]      = task.get("source_example_ids", [])
        problem["prompt_template_version"] = task.get("prompt_template_version", GENERATOR_PROMPT_VERSION)

        l1_ok, l1_reasons = _check_layer1(problem)
        if not l1_ok:
            gen_results[cid] = {
                "outcome":    "l1_fail",
                "problem":    problem,
                "l1_ok":      False,
                "l2_ok":      None,
                "l1_reasons": l1_reasons,
                "l2_reasons": [],
                "cost":       cost,
            }
            continue

        l2_ok, l2_reasons = _check_layer2(problem)
        gen_results[cid] = {
            "outcome":    "l1_pass",
            "problem":    problem,
            "l1_ok":      True,
            "l2_ok":      l2_ok,
            "l1_reasons": [],
            "l2_reasons": l2_reasons,
            "cost":       cost,
        }

    state["gen_results"] = gen_results
    state["gen_done"]    = True

    outcomes = {}
    for r in gen_results.values():
        outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
    print(f"  Generation complete: {outcomes}")
    _save_state(state_path, state)


# ── Phase 3: submit judge batch ───────────────────────────────────────────────

def phase_submit_judge(
    state:       dict,
    judge_model: str,
    client:      anthropic.Anthropic,
    state_path:  Path,
) -> None:
    # All Layer-1 passers go to the judge (L2 result informs status but doesn't gate L3)
    candidates = {
        cid: r
        for cid, r in state["gen_results"].items()
        if r["outcome"] == "l1_pass"
    }
    print(f"\nPhase 3 — submitting {len(candidates)} problems to judge …")

    if not candidates:
        print("  No candidates — all failed Layer 1.")
        state.update({"judge_submitted": True, "judge_done": True, "judge_map": {}})
        _save_state(state_path, state)
        return

    batch_requests = []
    judge_map: dict[str, str] = {}   # judge_cid → gen_cid

    for gen_cid, r in candidates.items():
        jcid = _judge_cid(gen_cid)
        batch_requests.append({
            "custom_id": jcid,
            "params": {
                "model":      judge_model,
                "max_tokens": 2048,
                "system":     JUDGE_SYSTEM,
                "messages":   [{"role": "user", "content": _build_judge_prompt(r["problem"])}],
            },
        })
        judge_map[jcid] = gen_cid

    batch = client.messages.batches.create(requests=batch_requests)
    print(f"  Submitted  batch_id={batch.id}  n={len(batch_requests)}")

    state.update({
        "judge_batch_id":  batch.id,
        "judge_submitted": True,
        "judge_done":      False,
        "judge_map":       judge_map,
    })
    _save_state(state_path, state)


# ── Phase 4: collect judge results, write outputs ─────────────────────────────

def phase_collect_judge(
    state:       dict,
    judge_model: str,
    out_dir:     Path,
    client:      anthropic.Anthropic,
    state_path:  Path,
) -> None:
    batch_id  = state["judge_batch_id"]
    judge_map = state["judge_map"]      # judge_cid → gen_cid
    gen_results   = state["gen_results"]
    tasks_by_cid  = {t["custom_id"]: t for t in state["tasks"]}

    print(f"\nPhase 4 — waiting for judge batch {batch_id} …")
    _poll_until_done(client, batch_id, "judging")

    price_in, price_out = _JUDGE_MODEL_PRICING.get(judge_model, _JUDGE_DEFAULT_PRICING)
    judged_gen_cids: set[str] = set()

    print("  Processing judge results and writing outputs …")

    for jresult in client.messages.batches.results(batch_id):
        jcid    = jresult.custom_id
        gen_cid = judge_map.get(jcid)
        if not gen_cid:
            continue

        gen_r   = gen_results[gen_cid]
        task    = tasks_by_cid.get(gen_cid, {})
        problem = gen_r["problem"]

        judge_cost  = 0.0
        l3_verdict  = "reject"
        l3_reasons: list[str] = []
        judge_raw:  dict      = {}

        if jresult.result.type != "succeeded":
            l3_reasons.append(f"judge API error: {jresult.result.type}")
        else:
            msg        = jresult.result.message
            out_tokens = msg.usage.output_tokens
            judge_cost = (
                msg.usage.input_tokens  / 1_000_000 * price_in
                + out_tokens            / 1_000_000 * price_out
            )

            if out_tokens > JUDGE_VERBOSITY_WARN:
                l3_reasons.append(
                    f"judge used {out_tokens} output tokens — problem likely too hard for AMC 10/12"
                )

            judge_text = next((b.text for b in msg.content if b.type == "text"), None)
            try:
                judge_raw = json.loads(_extract_json(judge_text or ""))
            except Exception as exc:
                l3_reasons.append(f"could not parse judge JSON: {exc}")

            if judge_raw:
                raw_verdict = judge_raw.get("verdict", "reject")
                l3_verdict  = raw_verdict if raw_verdict in _VALID_VERDICTS else "reject"
                stated      = problem.get("answer", "")
                judge_ans   = judge_raw.get("independent_answer", "")
                if judge_ans != stated:
                    l3_reasons.append(
                        f"judge independently answered {judge_ans!r}, stated answer is {stated!r}"
                    )
                if not judge_raw.get("amc_level_appropriate", True):
                    l3_reasons.append("judge: problem is not suitable for AMC 10/12")
                for issue in judge_raw.get("issues") or []:
                    l3_reasons.append(f"judge: {issue}")
            else:
                l3_reasons.append("judge returned empty/unparseable response")

        # Compute status (mirrors pipeline._compute_status + verify logic)
        l1_ok = gen_r["l1_ok"]
        l2_ok = gen_r["l2_ok"]
        all_reasons = gen_r["l2_reasons"] + l3_reasons

        if l1_ok and (l2_ok is True or l2_ok is None) and l3_verdict == "approve":
            status = "approved"
        elif l1_ok and l3_verdict == "approve_with_revisions":
            status = "needs_review"
        elif l1_ok and l2_ok is False and l3_verdict == "approve":
            status = "needs_review"
        else:
            status = "rejected"

        # Deduplication for approved
        if status == "approved":
            try:
                from amc_gen.dedupe import is_duplicate  # noqa: PLC0415
                is_dup, dup_id = is_duplicate(problem.get("problem", ""))
                if is_dup:
                    status = "rejected"
                    all_reasons.append(f"duplicate_of_{dup_id}")
            except Exception:
                pass

        _write_record({
            "generated_id":            task.get("generated_id", str(uuid.uuid4())),
            "status":                  status,
            "topic":                   task.get("topic", problem.get("topic", "")),
            "difficulty":              task.get("difficulty", problem.get("difficulty", 0)),
            "concepts":                problem.get("concepts") or [],
            "generation_cost_usd":     gen_r["cost"],
            "judge_cost_usd":          judge_cost,
            "total_cost_usd":          gen_r["cost"] + judge_cost,
            "timestamp":               task.get("timestamp", datetime.now(timezone.utc).isoformat()),
            "prompt_template_version": task.get("prompt_template_version", GENERATOR_PROMPT_VERSION),
            "problem":                 problem,
            "verification": {
                "passed":          status == "approved",
                "layer_1_ok":      l1_ok,
                "layer_2_ok":      l2_ok,
                "layer_3_verdict": l3_verdict,
                "reasons":         all_reasons,
                "judge_raw":       judge_raw,
            },
        }, out_dir, status)
        judged_gen_cids.add(gen_cid)

    # Write records that never reached the judge (L1 fail, api_error, parse_error)
    for gen_cid, gen_r in gen_results.items():
        if gen_cid in judged_gen_cids:
            continue
        task    = tasks_by_cid.get(gen_cid, {})
        problem = gen_r.get("problem") or {}
        outcome = gen_r["outcome"]
        status  = "error" if outcome in ("api_error", "parse_error") else "rejected"
        reasons = gen_r.get("l1_reasons", []) + gen_r.get("l2_reasons", [])
        if gen_r.get("error"):
            reasons.append(gen_r["error"])

        _write_record({
            "generated_id":            task.get("generated_id", str(uuid.uuid4())),
            "status":                  status,
            "topic":                   task.get("topic", ""),
            "difficulty":              task.get("difficulty", 0),
            "concepts":                problem.get("concepts") or task.get("concepts") or [],
            "generation_cost_usd":     gen_r.get("cost", 0.0),
            "judge_cost_usd":          0.0,
            "total_cost_usd":          gen_r.get("cost", 0.0),
            "timestamp":               task.get("timestamp", datetime.now(timezone.utc).isoformat()),
            "prompt_template_version": task.get("prompt_template_version", GENERATOR_PROMPT_VERSION),
            "problem":                 problem or None,
            "verification": {
                "passed":          False,
                "layer_1_ok":      gen_r.get("l1_ok", False),
                "layer_2_ok":      gen_r.get("l2_ok"),
                "layer_3_verdict": "reject",
                "reasons":         reasons,
                "judge_raw":       {},
            },
        }, out_dir, status)

    state["judge_done"] = True
    state["complete"]   = True
    _save_state(state_path, state)

    total_gen_cost   = sum(r.get("cost", 0.0) for r in gen_results.values())
    total_approved   = _count_approved(out_dir)
    print(f"\nDone.")
    print(f"  Total approved in output dir : {total_approved} / {state.get('target_approved', '?')}")
    print(f"  Generation batch cost        : ${total_gen_cost:.4f}")
    print(f"  (Judge cost tracked per-record in output files)")


# ── CLI ───────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Overnight batch-API AMC problem generator."
    )
    p.add_argument("--plan",           required=True, type=Path)
    p.add_argument("--until-approved", required=True, type=int, metavar="N",
                   help="Target total approved problems in the output dir")
    p.add_argument("--n-attempts",     type=int, default=None,
                   help="Override number of generation requests (default: auto-calculated)")
    p.add_argument("--out-dir",        type=Path, default=None)
    p.add_argument("--resume",         action="store_true",
                   help="Resume from saved state file (skip already-submitted phases)")
    p.add_argument("--generator-model", default=DEFAULT_GENERATOR_MODEL)
    p.add_argument("--judge-model",     default=DEFAULT_JUDGE_MODEL)
    return p.parse_args()


def main() -> None:
    args     = _parse_args()
    out_dir  = args.out_dir or settings.data_generated
    plan_name, meta, all_tasks = _load_plan(args.plan)

    generator_model = meta.get("generator_model", args.generator_model)
    judge_model     = meta.get("judge_model",     args.judge_model)

    n_approved_start = _count_approved(out_dir)
    need = max(0, args.until_approved - n_approved_start)
    if need == 0:
        print(f"Already have {n_approved_start} approved — nothing to do.")
        return

    n_attempts = args.n_attempts or math.ceil(need / _APPROVAL_RATE_ESTIMATE * _BATCH_OVERSAMPLE)
    print(
        f"Plan '{plan_name}'  |  approved so far: {n_approved_start}  |  need: {need}  |  "
        f"submitting: {n_attempts} gen requests\n"
        f"  generator={generator_model}  judge={judge_model}"
    )

    state_path = _state_path(out_dir, plan_name)
    state      = _load_state(state_path) if args.resume else {}

    if not state.get("gen_submitted"):
        state.update({
            "plan_name":        plan_name,
            "generator_model":  generator_model,
            "judge_model":      judge_model,
            "target_approved":  args.until_approved,
            "n_approved_start": n_approved_start,
            "n_attempts":       n_attempts,
        })

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    if not state.get("gen_submitted"):
        phase_submit_gen(state, all_tasks, n_attempts, generator_model, client, state_path)

    if not state.get("gen_done"):
        phase_collect_gen(state, generator_model, client, state_path)

    if not state.get("judge_submitted"):
        phase_submit_judge(state, judge_model, client, state_path)

    if not state.get("judge_done"):
        phase_collect_judge(state, judge_model, out_dir, client, state_path)

    if state.get("complete") and state_path.exists():
        state_path.unlink()


if __name__ == "__main__":
    main()
