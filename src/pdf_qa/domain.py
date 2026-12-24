"""One citation points to one page in one immutable revision."""

import hashlib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
MAX_QUESTION_LENGTH = 800


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Block(BaseModel):
    id: str
    paper: str
    page: int = Field(ge=1)
    kind: Literal["text", "figure", "table", "row", "equation"]
    section: str
    text: str
    box: list[float] = []

    @property
    def searchable(self) -> str:
        return f"{self.section}\n{self.text}"


class Question(BaseModel):
    model_config = {"extra": "forbid"}
    history: list[Annotated[str, Field(min_length=1, max_length=MAX_QUESTION_LENGTH)]] = Field(
        default_factory=list, max_length=4
    )
    documents: list[Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]] = Field(
        default_factory=list, max_length=100
    )
    text: str = Field(min_length=1, max_length=MAX_QUESTION_LENGTH)


def auth_headers() -> dict[str, str]:
    key = (DATA / "inference.key").read_text().strip()
    if not key:
        raise RuntimeError("Set up the local inference key before starting")
    return {"Authorization": f"Bearer {key}"}
