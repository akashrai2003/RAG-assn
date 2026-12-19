"""Local hybrid retrieval. A collection belongs to exactly one embedding space and revision."""

import hashlib
import os
import re
from collections import defaultdict
from itertools import batched, pairwise

import chromadb
import httpx
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

from .domain import DATA, PDF, PDF_HASH, REVISION, Block, auth_headers, digest

STOP = {
    "a",
    "an",
    "as",
    "and",
    "are",
    "by",
    "do",
    "does",
    "did",
    "how",
    "is",
    "in",
    "it",
    "of",
    "on",
    "or",
    "the",
    "this",
    "to",
    "was",
    "what",
    "were",
    "with",
    "why",
    "which",
    "for",
    "from",
    "its",
    "their",
    "that",
    "they",
    "about",
    "give",
    "me",
    "explain",
    "paper",
}


def tokens(text: str) -> list[str]:
    text = (
        text.lower()
        .replace("november", "nov")
        .replace("february", "feb")
        .replace("non-thinking", "nonthinking")
    )
    return [w for w in re.findall(r"[a-z]+|\d+(?:\.\d+)?", text) if w not in STOP]


def embed(inputs: list[str], query=False) -> list[list[float]]:
    if query:
        inputs = [
            f"Instruct: Retrieve passages from a research paper that answer the question\nQuery: {s}"
            for s in inputs
        ]
    with httpx.Client(timeout=120, trust_env=False, headers=auth_headers()) as client:
        response = client.post(
            "http://127.0.0.1:8190/v1/embeddings", json={"model": "qwen3", "input": inputs}
        )
        response.raise_for_status()
        result = sorted(response.json()["data"], key=lambda r: r["index"])
        if len(result) != len(inputs):
            raise ValueError("Incomplete embedding batch")
        return [item["embedding"] for item in result]


def database(memory: bool):
    settings = Settings(anonymized_telemetry=False)
    if memory:
        return chromadb.EphemeralClient(settings=settings)
    return chromadb.PersistentClient(path=str(DATA / "chroma"), settings=settings)


def collection_id(blocks):
    h = hashlib.sha256(b"qwen3-0.6b-06507c7b-v1")
    for b in blocks:
        h.update(b.model_dump_json().encode())
    return f"paper-{REVISION}-{h.hexdigest()[:16]}"


def index(blocks, memory=False):
    client = database(memory)
    table = client.get_or_create_collection(
        collection_id(blocks),
        embedding_function=None,
        metadata={"hnsw:space": "cosine", "revision": REVISION},
    )
    existing = set(table.get(include=[])["ids"])
    pending = [b for b in blocks if b.id not in existing]
    for batch in batched(pending, 4):
        vectors = embed([b.searchable for b in batch])
        table.upsert(
            ids=[b.id for b in batch],
            embeddings=vectors,
            documents=[b.text for b in batch],
            metadatas=[{"page": b.page, "revision": REVISION, "kind": b.kind} for b in batch],
        )
        print(f"Indexed {table.count()}/{len(blocks)}", flush=True)
    return table


def read_blocks():
    if digest(PDF) != PDF_HASH:
        raise ValueError("PDF has changed")
    return [
        Block.model_validate_json(line) for line in (DATA / "blocks.jsonl").read_text().splitlines()
    ]


def fuse(*rankings):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] += 1 / (60 + rank)
    return scores


class Search:
    def __init__(self, blocks, collection=None):
        self.blocks = {b.id: b for b in blocks}
        self.bm25 = BM25Okapi([tokens(b.searchable) for b in blocks])
        self.collection = collection
        self.continuations = {}
        for left, right in pairwise(blocks):
            if (
                left.kind == right.kind == "text"
                and left.section == right.section
                and right.page == left.page + 1
                and left.text[-1] not in ".?!"
            ):
                self.continuations[left.id] = right.id
                self.continuations[right.id] = left.id

    @classmethod
    def open(cls):
        blocks = read_blocks()
        if os.getenv("PL_MEMORY") == "1":
            return cls(blocks, index(blocks, True))
        table = database(False).get_collection(collection_id(blocks), embedding_function=None)
        if table.count() != len(blocks):
            raise ValueError("Finish indexing first")
        return cls(blocks, table)

    def retrieve(self, question, mode="hybrid", limit=6, vector=None):
        terms = tokens(question)
        lexical = self.bm25.get_scores(terms)
        sparse = [
            key for key, v in sorted(zip(self.blocks, lexical), key=lambda x: -x[1]) if v > 0
        ][:20]
        if mode == "bm25":
            return [self.blocks[k] for k in sparse[:limit]]
        dense = self.collection.query(
            query_embeddings=vector or embed([question], True),
            n_results=min(20, len(self.blocks)),
            where={"revision": REVISION},
            include=["distances"],
        )["ids"][0]
        if mode == "dense":
            return [self.blocks[k] for k in dense[:limit]]
        scores = fuse(dense, sparse)
        references = re.findall(
            r"\b(eq(?:uation)?|formula|table|fig(?:ure)?)\.?\s*\(?(\d+)\)?", question, re.IGNORECASE
        )
        wanted = {
            ("E" if name.lower() == "formula" else name[0].upper()) + n for name, n in references
        }
        for key in wanted & self.blocks.keys():
            scores[key] += 0.12
        for key in list(scores):
            b = self.blocks[key]
            if b.parent in wanted:
                scores[key] += 0.022
            if b.kind == "row":
                label = b.text.split("|")[1]
                common = set(tokens(label)) & set(terms)
                if common - {"2025", "agent", "thinking", "code", "pass", "1", "2.0"}:
                    scores[key] += 0.008 * len(common)
                if "speciale" in terms and "Speciale" in b.text:
                    scores[key] += 0.012
                if "nonthinking" in terms and b.parent == "T9":
                    scores[key] += 0.018
            if "sparse" in terms and "training" in terms and "sparse training" in b.text.lower():
                scores[key] += 0.018
        # Expand at most one local neighbor per leading result before filling remaining slots.
        ordered = sorted(scores, key=scores.get, reverse=True)
        selected = ordered[:3]
        # A caption often points to a mechanism described on the preceding page.
        if len(wanted) == 1 and ordered[0].startswith("F") and ordered[0] in wanted:
            figure = self.blocks[ordered[0]]
            mention = re.compile(rf"\bFig(?:ure)?\.?\s*{figure.id[1:]}\b", re.IGNORECASE)
            prose = [b for b in self.blocks.values() if b.kind == "text"]
            for i, block in enumerate(prose):
                if abs(block.page - figure.page) <= 1 and mention.search(block.text):
                    selected[1:1] = [
                        b.id
                        for b in reversed(prose[max(0, i - 2) : i + 1])
                        if b.section == block.section
                    ]
                    break
        for key in selected.copy():
            selected.extend(self.blocks[key].links[:1])
        # Preserve cross-page sentences, and lexical hits lost in rank fusion.
        for key in ordered[:3]:
            if key in self.continuations:
                selected.insert(3, self.continuations[key])
        if not wanted and all(self.blocks[k].kind == "text" for k in ordered[:3]):
            selected.extend(sparse[:2])
        return [self.blocks[k] for k in dict.fromkeys(selected + ordered)][:limit]


if __name__ == "__main__":
    index(read_blocks())
