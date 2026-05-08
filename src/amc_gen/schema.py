from enum import Enum
from typing import Literal
from pydantic import BaseModel, Field


class Difficulty(str, Enum):
    amc10_easy = "AMC10_easy"
    amc10_medium = "AMC10_medium"
    amc10_hard = "AMC10_hard"
    amc12_easy = "AMC12_easy"
    amc12_medium = "AMC12_medium"
    amc12_hard = "AMC12_hard"


class Problem(BaseModel):
    id: str
    source: str  # e.g. "AMC10A_2022_P7"
    year: int | None = None
    contest: str | None = None  # "AMC10A" | "AMC12B" | ...
    problem_number: int | None = None
    statement: str
    answer_choices: list[str] | None = None  # A–E for MC problems
    answer: str
    solution: str | None = None
    topics: list[str] = Field(default_factory=list)
    difficulty: Difficulty | None = None


class GeneratedProblem(BaseModel):
    statement: str
    answer_choices: list[str]  # exactly 5: A–E
    answer: str                # one of A–E
    solution: str
    topics: list[str]
    difficulty: Difficulty
    inspiration_ids: list[str] = Field(default_factory=list)
    verified: bool = False
    verification_notes: str = ""
