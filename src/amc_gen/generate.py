"""Generate novel AMC-style problems using Claude + retrieved examples."""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any

import anthropic
from pydantic import BaseModel, ValidationError, field_validator

from .config import settings

logger = logging.getLogger(__name__)

# ── Pricing by model ──────────────────────────────────────────────────────────
_MODEL_PRICING: dict[str, tuple[float, float]] = {
    "claude-haiku-4-5-20251001": (0.80,  4.00),
    "claude-sonnet-4-6":         (3.00,  15.00),
    "claude-opus-4-7":           (15.00, 75.00),
    "claude-opus-5-5":           (2.00,  10.00),  # batch pricing
}
_DEFAULT_PRICING = (3.00, 15.00)

# ── Prompt versioning ─────────────────────────────────────────────────────────
GENERATOR_PROMPT_VERSION = "v5"
_PROMPTS_DIR = Path(__file__).parent / "prompts"


def _load_template(version: str) -> str:
    return (_PROMPTS_DIR / f"generator_{version}.txt").read_text(encoding="utf-8")

VALID_TOPICS = frozenset([
    "algebra", "geometry", "number_theory",
    "combinatorics", "probability", "trigonometry",
])

# ── Output parse model ────────────────────────────────────────────────────────

class GeneratedProblemRaw(BaseModel):
    problem: str
    choices: dict[str, str]
    answer: str
    solution: str
    topic: str
    subtopic: str
    concepts: list[str]
    difficulty: int
    generator_notes: str
    sympy_check: str | None = None

    @field_validator("answer")
    @classmethod
    def check_answer(cls, v: str) -> str:
        if v not in ("A", "B", "C", "D", "E"):
            raise ValueError(f"answer must be A-E, got {v!r}")
        return v

    @field_validator("difficulty")
    @classmethod
    def check_difficulty(cls, v: int) -> int:
        if v not in range(1, 6):
            raise ValueError(f"difficulty must be 1-5, got {v}")
        return v

    @field_validator("topic")
    @classmethod
    def check_topic(cls, v: str) -> str:
        if v.lower() not in VALID_TOPICS:
            raise ValueError(f"topic must be one of {sorted(VALID_TOPICS)}, got {v!r}")
        return v.lower()

    @field_validator("choices")
    @classmethod
    def check_choices(cls, v: dict) -> dict:
        if set(v.keys()) != {"A", "B", "C", "D", "E"}:
            raise ValueError(f"choices must have exactly keys A-E, got {sorted(v.keys())}")
        return v

    @field_validator("concepts")
    @classmethod
    def check_concepts(cls, v: list[str]) -> list[str]:
        if not (1 <= len(v) <= 5):
            raise ValueError(f"concepts must have 1-5 items, got {len(v)}")
        return v


# ── JSON extraction ────────────────────────────────────────────────────────────

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
_DECODER = json.JSONDecoder()


def _extract_json(text: str) -> str:
    """Extract the last valid JSON object that contains all required fields.

    Scans every '{' from right to left and returns the rightmost object that
    has all GeneratedProblemRaw required keys. Falls back to the first valid
    JSON object if none pass the key check.

    Rationale: Claude often sketches placeholder JSON objects early in its
    reasoning; the real answer is always the last one emitted.
    """
    m = _FENCE_RE.search(text)
    if m:
        return m.group(1)

    required = {"problem", "choices", "answer", "solution", "topic",
                "subtopic", "concepts", "difficulty", "generator_notes"}
    candidates: list[str] = []
    for i, ch in enumerate(text):
        if ch == "{":
            try:
                obj, end = _DECODER.raw_decode(text, i)
                if isinstance(obj, dict):
                    candidates.append(text[i:end])
            except json.JSONDecodeError:
                continue

    # Prefer the last candidate that has all required keys
    for blob in reversed(candidates):
        try:
            if required.issubset(json.loads(blob).keys()):
                return blob
        except json.JSONDecodeError:
            continue

    return candidates[0] if candidates else text


# ── Prompt construction ────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are an expert AMC 10/12 competition math problem writer with deep knowledge of "
    "competition mathematics. You write problems that are precise, unambiguous, and "
    "mathematically elegant. Your problems follow AMC conventions exactly."
)


def _format_example(n: int, ex: dict) -> str:
    concepts_raw = ex.get("concepts_str", "")
    concepts = concepts_raw.replace("|", ", ") if concepts_raw else ""
    header = (
        f"PROBLEM EXAMPLE {n} "
        f"[topic: {ex.get('topic', '?')}, difficulty: {ex.get('difficulty', '?')}, "
        f"subtopic: {ex.get('subtopic', '?')}, concepts: {concepts}]:"
    )
    return f"{header}\n{ex.get('document', '').strip()}"


def _build_prompt(
    topic: str,
    difficulty: int,
    concepts: list[str] | None,
    examples: list[dict],
    version: str = GENERATOR_PROMPT_VERSION,
    subtopic: str | None = None,
) -> str:
    examples_block = "\n\n".join(
        _format_example(i + 1, ex) for i, ex in enumerate(examples)
    )
    return (
        _load_template(version)
        .replace("<<TOPIC>>", topic)
        .replace("<<SUBTOPIC>>", subtopic or "not specified")
        .replace("<<DIFFICULTY>>", str(difficulty))
        .replace("<<CONCEPTS>>", ", ".join(concepts) if concepts else "not specified")
        .replace("<<EXAMPLES>>", examples_block)
        .replace("<<VALID_TOPICS>>", ", ".join(sorted(VALID_TOPICS)))
    )


# ── Generator class ────────────────────────────────────────────────────────────

class AMCGenerator:
    def __init__(
        self,
        retriever: Any,
        model: str = "claude-sonnet-4-6",
        max_tokens: int = 8192,
    ) -> None:
        self.retriever = retriever
        self.model = model
        self.max_tokens = max_tokens
        self._client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        self._total_input_tokens = 0
        self._total_output_tokens = 0
        self._price_in, self._price_out = _MODEL_PRICING.get(model, _DEFAULT_PRICING)

    @property
    def total_cost(self) -> float:
        return (
            self._total_input_tokens  / 1_000_000 * self._price_in
            + self._total_output_tokens / 1_000_000 * self._price_out
        )

    def _call_api(
        self, prompt: str, temperature: float, max_retries: int = 5
    ) -> tuple[str, Any]:
        delay = 1.0
        for attempt in range(max_retries):
            try:
                response = self._client.messages.create(
                    model=self.model,
                    max_tokens=self.max_tokens,
                    temperature=temperature,
                    system=SYSTEM_PROMPT,
                    messages=[{"role": "user", "content": prompt}],
                )
                return response.content[0].text, response.usage
            except anthropic.RateLimitError:
                if attempt == max_retries - 1:
                    raise
                logger.warning("Rate limited — retrying in %.1fs", delay)
                time.sleep(delay)
                delay = min(delay * 2, 60.0)
            except anthropic.APIStatusError as e:
                raise RuntimeError(f"API error {e.status_code}: {e.message}") from e
        raise RuntimeError("Unreachable")

    def generate(
        self,
        topic: str,
        difficulty: int,
        concepts: list[str] | None = None,
        n_examples: int = 4,
        temperature: float = 0.8,
        subtopic: str | None = None,
        exclude_ids: list[str] | None = None,
    ) -> dict | None:
        """
        Generate a new AMC-style problem.

        Returns a dict with GeneratedProblemRaw fields plus 'source_example_ids',
        or None if generation fails after one retry.
        """
        examples = self.retriever.retrieve_similar(
            topic=topic,
            difficulty=difficulty,
            concepts=concepts,
            n=n_examples,
            exclude_ids=exclude_ids,
            subtopic=subtopic,
        )
        example_ids = [ex["source"] for ex in examples]

        prompt = _build_prompt(topic, difficulty, concepts, examples, subtopic=subtopic)
        retry_prefix = (
            "Your previous response was not valid JSON. "
            "Return ONLY a JSON object — nothing before or after the braces.\n\n"
        )

        for attempt in range(2):
            full_prompt = (retry_prefix + prompt) if attempt == 1 else prompt
            try:
                raw_text, usage = self._call_api(full_prompt, temperature)
            except Exception as e:
                logger.error("API call failed: %s", e)
                return None

            self._total_input_tokens  += usage.input_tokens
            self._total_output_tokens += usage.output_tokens
            cost_this = (
                usage.input_tokens  / 1_000_000 * self._price_in
                + usage.output_tokens / 1_000_000 * self._price_out
            )
            logger.info(
                "tokens in=%d out=%d cost=$%.4f running=$%.4f",
                usage.input_tokens, usage.output_tokens,
                cost_this, self.total_cost,
            )

            try:
                data = json.loads(_extract_json(raw_text))
                parsed = GeneratedProblemRaw(**data)
            except (json.JSONDecodeError, ValidationError) as e:
                if attempt == 0:
                    logger.warning("Parse failed (attempt 1): %s — retrying", e)
                    continue
                logger.error(
                    "Parse failed (attempt 2): %s\nRaw response:\n%s", e, raw_text
                )
                return None

            result = parsed.model_dump()
            result["source_example_ids"] = example_ids
            result["prompt_template_version"] = GENERATOR_PROMPT_VERSION
            return result

        return None
