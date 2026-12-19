"""Local paper library. Publish each manifest only after its index is ready."""

import hashlib
import json
import os
import re
from pathlib import Path

import pymupdf
from fastapi import HTTPException

from .domain import DATA, PDF, PDF_HASH, Block, digest
from .retrieval import Search, embed, index, tokens

DIRECTORY = DATA / "papers"


def parse_upload(raw: bytes, key: str):
    if not raw.startswith(b"%PDF-"):
        raise HTTPException(422, "Choose a PDF file.")
    blocks = []
    try:
        with pymupdf.open(stream=raw, filetype="pdf") as doc:
            if doc.needs_pass or not 1 <= len(doc) <= 120:
                raise HTTPException(422, "Use an unlocked PDF with up to 120 pages.")
            for page in doc:
                for x, y, r, b, text, _, kind in page.get_text("blocks", sort=True):
                    if kind or not text.strip():
                        continue
                    text = " ".join(re.sub(r"(?<=[a-z])-\n(?=[a-z])", "", text).split())
                    if len(text) < 4:
                        continue
                    box = [
                        x / page.rect.width,
                        y / page.rect.height,
                        r / page.rect.width,
                        b / page.rect.height,
                    ]
                    for start in range(0, len(text), 750):
                        part = text[start : start + 750]
                        if (
                            blocks
                            and blocks[-1].page == page.number + 1
                            and len(blocks[-1].text) + len(part) < 800
                        ):
                            prev = blocks[-1]
                            prev.text += " " + part
                            prev.box = [
                                min(prev.box[0], box[0]),
                                min(prev.box[1], box[1]),
                                max(prev.box[2], box[2]),
                                max(prev.box[3], box[3]),
                            ]
                        else:
                            blocks.append(
                                Block(
                                    id=f"{key}-{len(blocks)}",
                                    page=page.number + 1,
                                    section=f"Page {page.number + 1}",
                                    kind="text",
                                    text=part,
                                    box=box,
                                )
                            )
                        if len(blocks) > 600:
                            raise HTTPException(413, "Paper exceeds the local indexing limit.")
            if not blocks:
                raise HTTPException(422, "This PDF needs OCR. Select a PDF with searchable text.")
            return blocks, len(doc)
    except (ValueError, RuntimeError, pymupdf.FileDataError) as exc:
        raise HTTPException(422, "Unable to read this PDF.") from exc


class Library:
    def __init__(self, default):
        self.entries = {"default": {"id": "default", "title": "DeepSeek-V3.2", "pages": 23}}
        self.searches = {"default": default}
        DIRECTORY.mkdir(exist_ok=True)
        for path in sorted(DIRECTORY.glob("*.json")):
            manifest = json.loads(path.read_text())
            if digest(path.with_suffix(".pdf")) != path.stem:
                continue
            self.register(manifest["paper"], [Block.model_validate(b) for b in manifest["blocks"]])

    def register(self, paper, blocks):
        key = paper["id"]
        self.searches[key] = Search(blocks, index(blocks, os.getenv("PL_MEMORY") == "1"))
        self.entries[key] = paper

    def upload(self, raw, title):
        key = hashlib.sha256(raw).hexdigest()
        if key == PDF_HASH:
            return self.entries["default"]
        if key in self.entries:
            return self.entries[key]
        blocks, pages = parse_upload(raw, key)
        paper = {"id": key, "title": Path(title).stem[:120] or "Untitled paper", "pages": pages}
        search = Search(blocks, index(blocks, os.getenv("PL_MEMORY") == "1"))
        try:
            (DIRECTORY / f"{key}.pdf").write_bytes(raw)
            temp = DIRECTORY / f"{key}.tmp"
            temp.write_text(
                json.dumps({"paper": paper, "blocks": [b.model_dump() for b in blocks]})
            )
            temp.replace(DIRECTORY / f"{key}.json")
        except OSError:
            temp_path = DIRECTORY / f"{key}.tmp"
            temp_path.unlink(missing_ok=True)
            raise
        self.searches[key] = search
        self.entries[key] = paper
        return paper

    def path(self, key):
        if key not in self.entries:
            raise HTTPException(404)
        return PDF if key == "default" else DIRECTORY / f"{key}.pdf"

    def retrieve(self, q, scope):
        if scope == "default":
            return self.searches["default"].retrieve(q)
        keys = list(self.entries) if scope == "all" else [scope]
        vector = embed([q], True)
        groups = []
        for key in keys:
            hits = self.searches[key].retrieve(q, vector=vector)
            title = self.entries[key]["title"]
            groups.append(
                [b.model_copy(update={"section": f"{title} · {b.section}"}) for b in hits]
            )
        # Reserve evidence from different papers within the generator context budget.
        if len(groups) > 6:
            terms = set(tokens(q))
            groups.sort(
                key=lambda group: len(terms.intersection(tokens(group[0].searchable))), reverse=True
            )
        return [group[i] for i in range(6) for group in groups if i < len(group)][:6]
