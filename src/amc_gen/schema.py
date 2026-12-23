from enum import Enum
from pydantic import BaseModel, Field, field_validator, model_validator

# ── Topics ────────────────────────────────────────────────────────────────────

ALLOWED_TOPICS = [
    "Algebra",
    "Counting & Probability",
    "Geometry",
    "Intermediate Algebra",
    "Number Theory",
    "Prealgebra",
    "Precalculus",
]

# ── Primary cleaned-data model ────────────────────────────────────────────────

class AMCProblem(BaseModel):
    # Identity
    source: str = ""
    competition: str | None = None      # "AMC 10" | "AMC 12"
    version: str | None = None          # "A" | "B"
    year: int | None = None
    problem_number: int | None = None

    # Content
    problem: str
    choices: dict[str, str] | None = None   # {"A": "...", ..., "E": "..."}
    answer: str | None = None               # "A" – "E"
    solution: str | None = None

    # Tagging — left None until Step 3.3
    topic: str | None = None
    subtopic: str | None = None
    concepts: list[str] = Field(default_factory=list)
    difficulty: int | None = None           # 1 – 5

    # ── Field validators ──────────────────────────────────────────────────────

    @field_validator("competition")
    @classmethod
    def check_competition(cls, v: str | None) -> str | None:
        if v is not None and v not in ("AMC 10", "AMC 12"):
            raise ValueError(f"must be 'AMC 10' or 'AMC 12', got {v!r}")
        return v

    @field_validator("version")
    @classmethod
    def check_version(cls, v: str | None) -> str | None:
        if v is not None and v not in ("A", "B"):
            raise ValueError(f"must be 'A' or 'B', got {v!r}")
        return v

    @field_validator("difficulty")
    @classmethod
    def check_difficulty(cls, v: int | None) -> int | None:
        if v is not None and v not in range(1, 6):
            raise ValueError(f"must be 1–5, got {v!r}")
        return v

    @field_validator("topic")
    @classmethod
    def check_topic(cls, v: str | None) -> str | None:
        if v is not None and v not in ALLOWED_TOPICS:
            raise ValueError(f"must be one of {ALLOWED_TOPICS}, got {v!r}")
        return v

    @field_validator("answer")
    @classmethod
    def check_answer(cls, v: str | None) -> str | None:
        if v is not None and v not in ("A", "B", "C", "D", "E"):
            raise ValueError(f"must be A–E, got {v!r}")
        return v

    @field_validator("problem", "solution")
    @classmethod
    def check_non_empty(cls, v: str | None) -> str | None:
        if v is not None and not v.strip():
            raise ValueError("must not be an empty or blank string")
        return v

    @field_validator("concepts")
    @classmethod
    def check_concepts(cls, v: list[str]) -> list[str]:
        if v and not (1 <= len(v) <= 5):
            raise ValueError(f"concepts must have 1–5 items, got {len(v)}")
        return v

    @field_validator("choices")
    @classmethod
    def check_choices_keys(cls, v: dict | None) -> dict | None:
        if v is not None:
            bad = set(v.keys()) - {"A", "B", "C", "D", "E"}
            if bad:
                raise ValueError(f"choices has invalid keys: {bad}")
        return v

    # ── Cross-field validator ─────────────────────────────────────────────────

    @model_validator(mode="after")
    def answer_must_be_in_choices(self) -> "AMCProblem":
        if self.answer is not None and self.choices is not None:
            if self.answer not in self.choices:
                raise ValueError(
                    f"answer {self.answer!r} is not a key in choices "
                    f"{sorted(self.choices.keys())}"
                )
        return self


# ── Used by pipeline/generate/verify ─────────────────────────────────────────

class Difficulty(str, Enum):
    amc10_easy   = "AMC10_easy"
    amc10_medium = "AMC10_medium"
    amc10_hard   = "AMC10_hard"
    amc12_easy   = "AMC12_easy"
    amc12_medium = "AMC12_medium"
    amc12_hard   = "AMC12_hard"


class GeneratedProblem(BaseModel):
    statement: str
    answer_choices: list[str]   # exactly 5: A–E
    answer: str                  # one of A–E
    solution: str
    topics: list[str]
    difficulty: Difficulty
    inspiration_ids: list[str] = Field(default_factory=list)
    verified: bool = False
    verification_notes: str = ""
