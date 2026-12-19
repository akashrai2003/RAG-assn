"""One citation points to one page in one immutable revision."""

import hashlib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PDF = DATA / "paper.pdf"
REVISION = "2512.02556v1"
PDF_HASH = "2bec0671778769c159ec389412727d1f3d4889fe1c71564b61edaa24705bd17b"


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Block(BaseModel):
    id: str
    page: int = Field(ge=1)
    kind: Literal["text", "figure", "table", "row", "equation"]
    section: str
    text: str
    parent: str = ""
    equation: str = ""
    cells: dict[str, str] = {}
    box: list[float] = []
    links: list[str] = []

    @property
    def searchable(self) -> str:
        return f"{self.section}\n{self.text}"


class Question(BaseModel):
    history: list[Annotated[str, Field(min_length=1, max_length=800)]] = Field(
        default_factory=list, max_length=4
    )
    scope: str = "default"
    text: str = Field(min_length=1, max_length=800)


def auth_headers() -> dict[str, str]:
    key = (DATA / "inference.key").read_text().strip()
    if not key:
        raise RuntimeError("Set up the local inference key before starting")
    return {"Authorization": f"Bearer {key}"}
