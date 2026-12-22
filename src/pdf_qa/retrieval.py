"""Local hybrid retrieval. A collection belongs to exactly one embedding space and revision."""

import hashlib
import re
from collections import defaultdict
from itertools import batched, pairwise

import chromadb
import httpx
from chromadb.config import Settings
from rank_bm25 import BM25Okapi

from .domain import DATA, auth_headers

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
    return f"paper-{h.hexdigest()[:16]}"


def index(blocks, memory=False):
    client = database(memory)
    table = client.get_or_create_collection(
        collection_id(blocks),
        embedding_function=None,
        metadata={"hnsw:space": "cosine"},
    )
    existing = set(table.get(include=[])["ids"])
    pending = [b for b in blocks if b.id not in existing]
    for batch in batched(pending, 4):
        vectors = embed([b.searchable for b in batch])
        table.upsert(
            ids=[b.id for b in batch],
            embeddings=vectors,
            documents=[b.text for b in batch],
            metadatas=[{"paper": b.paper, "page": b.page, "kind": b.kind} for b in batch],
        )
        print(f"Indexed {table.count()}/{len(blocks)}", flush=True)
    return table


def fuse(*rankings):
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, key in enumerate(ranking, 1):
            scores[key] += 1 / (60 + rank)
    return scores


class Search:
    """Rank eligible documents together. Cosine distances share one embedding space."""

    def __init__(self, blocks, collections):
        self.blocks = {b.id: b for b in blocks}
        self.collections = collections
        self.continuations = {}
        prose = [b for b in blocks if b.kind == "text"]
        for a, b in pairwise(prose):
            if (
                a.paper == b.paper
                and b.page == a.page + 1
                and a.section == b.section
                and a.text[-1:].isalpha()
                and b.text[:1].islower()
            ):
                self.continuations[a.id] = b.id
                self.continuations[b.id] = a.id
        self.bm25 = BM25Okapi([tokens(b.searchable) for b in blocks]) if blocks else None

    def retrieve(self, question, mode="hybrid", limit=6, documents=(), vector=None):
        allowed = set(documents or self.collections)
        eligible = [b for b in self.blocks.values() if b.paper in allowed]
        if not eligible:
            return []
        terms = tokens(question)
        lexical = dict(zip(self.blocks, self.bm25.get_scores(terms)))
        sparse = sorted(
            (b.id for b in eligible if lexical[b.id] > 0), key=lexical.get, reverse=True
        )[:30]
        if mode == "bm25":
            return [self.blocks[k] for k in sparse[:limit]]
        vector = vector or embed([question], True)
        nearest = []
        for key in sorted(allowed):
            collection = self.collections[key]
            result = collection.query(
                query_embeddings=vector,
                n_results=min(30, collection.count()),
                include=["distances"],
            )
            nearest.extend(zip(result["distances"][0], result["ids"][0]))
        dense = [key for _, key in sorted(nearest)[:30]]
        if mode == "dense":
            return [self.blocks[k] for k in dense[:limit]]
        scores = fuse(dense, sparse)
        for name, num in re.findall(
            r"\b(eq(?:uation)?|formula|table|fig(?:ure)?)\.?\s*\(?(\d+)", question, re.IGNORECASE
        ):
            kind = {"f": "figure", "e": "equation", "t": "table"}[name[0].lower()]
            if name.lower() == "formula":
                kind = "equation"
            pattern = re.compile(rf"^(?:{kind}|{kind[:3]})\.?\s*{num}\b", re.IGNORECASE)
            for i, b in enumerate(eligible):
                if b.kind != kind or not pattern.match(b.text):
                    continue
                scores[b.id] += 0.04
                for neighbor in eligible[max(0, i - 1) : i + 2]:
                    if (
                        neighbor.paper == b.paper
                        and neighbor.kind == "text"
                        and abs(neighbor.page - b.page) <= 1
                    ):
                        scores[neighbor.id] += 0.015

        if re.search(
            r"\b(conclusions?|limitations?|summary|contributions?)\b", question, re.IGNORECASE
        ):
            for b in eligible:
                if re.search(r"abstract|conclusion|limitation", b.section, re.IGNORECASE):
                    scores[b.id] += 0.011
        ordered = sorted(scores, key=scores.get, reverse=True)
        # Preserve a strong hit from each retriever even if fusion favors duplicates.
        priority = ordered[:2]
        if priority and priority[0] in self.continuations:
            priority.append(self.continuations[priority[0]])
        priority.extend(sparse[:1] + dense[:1])
        return [self.blocks[k] for k in dict.fromkeys(priority + ordered)][:limit]
