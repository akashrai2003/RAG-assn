"""Local paper library. Publish each manifest only after its index is ready."""

import hashlib
import json
import os
import re
from itertools import zip_longest
from pathlib import Path

from fastapi import HTTPException

from . import retrieval
from .domain import DATA, Block, digest
from .ingest import VERSION, parse_upload
from .retrieval import Search, index

DIRECTORY = DATA / "papers"


class Library:
    def __init__(self):
        self.entries = {}
        self.blocks = []
        self.collections = {}
        DIRECTORY.mkdir(exist_ok=True, parents=True)
        for path in sorted(DIRECTORY.glob("*.json")):
            pdf = path.with_suffix(".pdf")
            if not pdf.exists() or digest(pdf) != path.stem:
                continue
            manifest = json.loads(path.read_text())
            paper = manifest["paper"]
            if paper["id"] != path.stem:
                continue
            if manifest.get("version") != VERSION:
                self.upload(pdf.read_bytes(), paper["title"] + ".pdf")
                continue
            blocks = [Block.model_validate(b) for b in manifest["blocks"]]
            self.collections[path.stem] = index(blocks, os.getenv("PL_MEMORY") == "1")
            self.blocks.extend(blocks)
            self.entries[path.stem] = paper
        self.search = Search(self.blocks, self.collections)

    def upload(self, raw, title):
        key = hashlib.sha256(raw).hexdigest()
        if key in self.entries:
            return self.entries[key]
        blocks, pages = parse_upload(raw, key)
        paper = {"id": key, "title": Path(title).stem[:120] or "Untitled paper", "pages": pages}
        collection = index(blocks, os.getenv("PL_MEMORY") == "1")
        try:
            (DIRECTORY / f"{key}.pdf").write_bytes(raw)
            temp = DIRECTORY / f"{key}.tmp"
            temp.write_text(
                json.dumps(
                    {"version": VERSION, "paper": paper, "blocks": [b.model_dump() for b in blocks]}
                )
            )
            temp.replace(DIRECTORY / f"{key}.json")
        except OSError:
            temp_path = DIRECTORY / f"{key}.tmp"
            temp_path.unlink(missing_ok=True)
            raise
        self.collections[key] = collection
        self.blocks.extend(blocks)
        self.search = Search(self.blocks, self.collections)
        self.entries[key] = paper
        return paper

    def path(self, key):
        if key not in self.entries:
            raise HTTPException(404)
        return DIRECTORY / f"{key}.pdf"

    def retrieve(self, q, documents):
        allowed = list(dict.fromkeys(documents or self.entries))
        # Exact filename mentions disambiguate papers with the same figure numbers.
        named = []
        for key in allowed:
            title = re.sub(r"^\d{4}\.\d{4,5}(?:v\d+)?[-_ ]+", "", self.entries[key]["title"])
            if (
                len(title) >= 3
                and title.lower() not in {"paper", "document", "untitled"}
                and re.search(rf"(?<!\w){re.escape(title)}(?!\w)", q, re.IGNORECASE)
            ):
                named.append(key)
        compare = re.search(
            r"\b(compare|versus|vs|differ\w*|contrast|these papers)\b", q, re.IGNORECASE
        )
        targets = named if len(named) >= 2 else allowed
        if compare and len(targets) > 1:
            vector = retrieval.embed([q], True)
            groups = [self.search.retrieve(q, documents=[key], vector=vector) for key in targets]
            if len(groups) > 6:
                leaders = self.search.retrieve(q, documents=targets, vector=vector, limit=30)
                order = list(dict.fromkeys(b.paper for b in leaders))
                groups.sort(
                    key=lambda group: (
                        order.index(group[0].paper) if group[0].paper in order else len(order)
                    )
                )
            hits = [hit for row in zip_longest(*groups) for hit in row if hit][:6]
        else:
            reference = re.search(
                r"\b(?:fig(?:ure)?|table|eq(?:uation)?)\.?\s*\(?\d+", q, re.IGNORECASE
            )
            hits = self.search.retrieve(q, documents=named if named and reference else allowed)
        return [
            b.model_copy(update={"section": self.entries[b.paper]["title"] + " · " + b.section})
            for b in hits
        ]
