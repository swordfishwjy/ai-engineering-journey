"""Data shapes shared by every Week 2 stage: chunks (what we index) and golden questions (how we grade)."""

from typing import Literal, Self

from pydantic import BaseModel, Field, computed_field, model_validator


class Chunk(BaseModel):
    path: str  # posix path relative to the corpus root, e.g. "fastapi/routing.py"
    start_line: int = Field(ge=1)  # 1-based, inclusive: what a citation points at
    end_line: int = Field(ge=1)
    kind: Literal["md", "py"]
    heading: str  # "Request Body > Create your data model" | "APIRouter.add_api_route"
    text: str  # cleaned text: what the LLM reads and the user sees

    @computed_field
    @property
    def id(self) -> str:
        return f"{self.path}#L{self.start_line}-L{self.end_line}"

    def embed_text(self) -> str:
        """What gets embedded (Ex2): a context header makes 'set it to True' findable."""
        return f"{self.path} > {self.heading}\n\n{self.text}"


class Span(BaseModel):
    path: str
    lines: tuple[int, int]  # 1-based, inclusive

    @model_validator(mode="after")
    def _ordered(self) -> Self:
        if not 1 <= self.lines[0] <= self.lines[1]:
            raise ValueError(f"bad line range {self.lines}")
        return self


QuestionKind = Literal["normal", "paraphrase", "identifier", "unanswerable"]


class GoldItem(BaseModel):
    id: str
    q: str = Field(min_length=5)
    kind: QuestionKind
    gold: list[Span] = []  # any one span retrieved = hit

    @model_validator(mode="after")
    def _gold_matches_kind(self) -> Self:
        if (self.kind == "unanswerable") != (not self.gold):
            raise ValueError("unanswerable questions have no gold spans; all others need at least one")
        return self

    @property
    def answerable(self) -> bool:
        return self.kind != "unanswerable"


def overlaps(chunk: Chunk, span: Span) -> bool:
    """Hit test. Labels are line ranges, not chunk ids, so re-chunking never invalidates the golden set."""
    return chunk.path == span.path and chunk.start_line <= span.lines[1] and span.lines[0] <= chunk.end_line
