from collections import Counter

import pytest
from fastapi.testclient import TestClient

from pdf_qa import api, retrieval
from pdf_qa.answer import calculations, validate
from pdf_qa.domain import Block
from pdf_qa.ingest import parse, rows
from pdf_qa.tables import lookup


@pytest.fixture(scope="module")
def paper():
    return parse()


def test_source_coverage(paper):
    assert {b.page for b in paper} == set(range(1, 24))
    assert Counter(b.parent for b in paper if b.cells) == {
        "T1": 4,
        "T2": 19,
        "T3": 8,
        "T4": 4,
        "T5": 3,
        "T9": 7,
    }
    assert all(b.equation and b.links for b in paper if b.kind == "equation")
    assert all(set(b.links) <= {x.id for x in paper} for b in paper)
    assert any(b.section.startswith("5.") and "token efficiency" in b.text for b in paper)


def test_equations(paper):
    eq = {b.id: b for b in paper if b.kind == "equation"}
    assert set(eq) == {f"E{i}" for i in range(1, 10)}
    assert eq["E1"].page == 3
    assert eq["E9"].page == 8


def test_table_alignment(paper):
    aime = next(b for b in paper if b.parent == "T3" and "AIME" in b.text)
    assert aime.cells["DeepSeek-V3.2 Speciale"] == "96.0 (23k)"
    assert aime.cells["DeepSeek-V3.2 Thinking"] == "93.1 (16k)"
    with pytest.raises(ValueError):
        list(rows(3, "a\nb\nc\nshort 11"))


def test_calculations(paper):
    result = lookup("Compare Speciale and Thinking on AIME 2025.", paper)
    assert "+2.9 percentage points" in result[0]["text"]
    assert "+7k" in result[1]["text"]
    assert not lookup("Compare Speciale and Thinking on AIME 2025 and HMMT Feb 2025", paper)
    assert "25608" in str(calculations(paper, "How many more search tasks?"))


def test_framework_exception(paper):
    claims = lookup("What is the non-thinking Terminal Bench score?", paper)
    assert "37.1" in claims[0]["text"] and "Claude Code" in claims[0]["text"]
    assert "39.3" in claims[1]["text"] and "Terminus" in claims[1]["text"]


@pytest.mark.parametrize(
    "line",
    ["[0] Invalid.", "[4] Spoof.", "[1] Score 98.2.", "Uncited", "[1] <script>", "[1] <think>"],
)
def test_invalid_claims(line):
    assert validate(line, {1: "Score 91.2"}) is None


def test_supported_number():
    assert validate("[1,1] Used 23,000 tokens.", {1: "23k tokens"})["refs"] == [1]


def test_persistence_and_isolation(tmp_path, monkeypatch):
    monkeypatch.setattr(retrieval, "DATA", tmp_path)
    monkeypatch.setattr(retrieval, "embed", lambda texts: [[1.0, 0.0] for _ in texts])
    block = Block(id="a", page=1, kind="text", section="A", text="hello")
    table = retrieval.index([block])
    assert retrieval.index([block]).count() == 1
    assert (
        retrieval.database(False).get_collection(table.name, embedding_function=None).count() == 1
    )
    assert table.name not in [c.name for c in retrieval.database(True).list_collections()]
    assert retrieval.index([block.model_copy(update={"text": "changed"})]).name != table.name


def test_api(monkeypatch, paper):
    class Fake:
        blocks = paper

        def retrieve(self, q):
            return paper[:1]

    monkeypatch.setattr(api.Search, "open", lambda: Fake())
    monkeypatch.setattr(api, "generate", lambda *args: iter([]))
    with TestClient(api.app) as client:
        assert client.post("/api/ask", json={"text": " "}).status_code == 422
        assert client.post("/api/ask", json={"text": "a" * 801}).status_code == 422
        assert (
            client.post(
                "/api/ask", headers={"Origin": "https://outside.example"}, json={"text": "ok"}
            ).status_code
            == 403
        )
        answer = client.post("/api/ask", json={"text": "unsupported"})
        assert answer.headers["cache-control"] == "no-store"
        assert "event: sources" in answer.text and '"answered": false' in answer.text
        assert "frame-ancestors 'none'" in answer.headers["content-security-policy"]


def test_generated_equation_is_rejected_and_source_is_preserved(paper):
    from pdf_qa.answer import generate

    assert validate(r"[1] Estimated $x=\sum_i w_i$.", {1: "Equation"}) is None
    eq = next(b for b in paper if b.id == "E1")
    claim = next(generate("What does equation 1 mean?", [eq]))
    assert claim["image"] == "/api/equations/1" and claim["refs"] == [1]


def test_pdf_only_round_trip(tmp_path, monkeypatch):
    """A fresh working directory contains only the PDF, never companion HTML."""
    import shutil

    import pymupdf
    from bs4 import BeautifulSoup

    from pdf_qa import ingest, preview

    pdf = tmp_path / "paper.pdf"
    shutil.copyfile(ingest.PDF, pdf)
    for module in (ingest, preview):
        monkeypatch.setattr(module, "PDF", pdf)
        monkeypatch.setattr(module, "DATA", tmp_path)
    monkeypatch.chdir(tmp_path)
    blocks = ingest.parse()
    preview.render(blocks)
    soup = BeautifulSoup((tmp_path / "review.html").read_bytes(), "lxml")
    assert [node["id"] for node in soup.select("article")] == [b.id for b in blocks]
    assert not soup.select("script, iframe, object")
    for block in blocks:
        node = soup.find(id=block.id)
        if block.cells:
            assert [c.get_text() for c in node.select("th")] == list(block.cells)
            assert [c.get_text() for c in node.select("td")] == list(block.cells.values())
        if block.equation:
            assert node.img["src"].startswith("data:image/png;base64,")
            pix = pymupdf.Pixmap(str(tmp_path / f"{block.id}.png"))
            assert pix.width > 1000 and pix.height > 70
            assert min(pix.samples) < 64
            assert block.page == [3, 3, 4, 4, 7, 7, 7, 8, 8][int(block.id[1:]) - 1]


def test_upload_and_reload(tmp_path, monkeypatch):
    import pymupdf

    from pdf_qa import library

    monkeypatch.setattr(library, "DIRECTORY", tmp_path / "papers")
    monkeypatch.setattr(retrieval, "DATA", tmp_path)
    monkeypatch.setattr(retrieval, "embed", lambda texts: [[1.0, 0.0] for _ in texts])
    monkeypatch.setattr(library, "embed", lambda *args: [[1.0, 0.0]])
    monkeypatch.setattr(api.Search, "open", lambda: None)
    with TestClient(api.app) as client:
        assert client.post("/api/papers", content=b"invalid").status_code == 422
        for title in ("Atlas", "Delta"):
            with pymupdf.open() as doc:
                doc.new_page().insert_text((30, 50), f"{title} is a machine learning method.")
                raw = doc.tobytes()
            r = client.post("/api/papers", content=raw, headers={"x-filename": title + ".pdf"})
            assert r.status_code == 200
            key = r.json()["id"]
            assert client.get("/api/document", params={"id": key}).content == raw
            assert client.post("/api/papers", content=raw).json()["id"] == key
        restored = library.Library(None)
        assert len(restored.entries) == 3
        assert [b.text for b in restored.retrieve("method", key)] == [
            "Delta is a machine learning method."
        ]
