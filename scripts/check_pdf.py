"""Compare independent HTML conversions and check numeric cells against PDF page text."""

import json
import re
import subprocess
import tempfile
import unicodedata
from collections import Counter
from pathlib import Path

import pymupdf
from bs4 import BeautifulSoup

root = Path(__file__).resolve().parents[1]
data = root / "data"
pdf = data / "paper.pdf"


def compact(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).lower()


def words(text):
    """Multiset comparison preserves repeated words and ignores layout whitespace."""
    return Counter(re.findall(r"[a-z]{4,}", re.sub(r"-\s*\n", "", text.lower())))


def coverage(doc, blocks):
    rows = []
    for page in doc:
        source = words(page.get_text())
        evidence = words(
            " ".join(b["section"] + " " + b["text"] for b in blocks if b["page"] == page.number + 1)
        )
        rows.append(
            {
                "page": page.number + 1,
                "matched": sum((source & evidence).values()),
                "total": sum(source.values()),
                "unmatched": source - evidence,
            }
        )
    print(
        "Matching word occurrences",
        sum(r["matched"] for r in rows),
        "of",
        sum(r["total"] for r in rows),
    )
    (data / "coverage.json").write_text(json.dumps(rows, indent=2))


def compare():
    with tempfile.TemporaryDirectory() as tmp, pymupdf.open(pdf) as doc:
        subprocess.run(["pdftohtml", "-q", "-s", "-c", str(pdf), f"{tmp}/pop.html"], check=True)
        outputs = {
            "Poppler": Path(tmp, "pop-html.html").read_bytes(),
            "MuPDF": "".join(p.get_text("html") for p in doc),
            "PDF Q&A Assignment": (data / "review.html").read_bytes(),
        }
        probes = [
            "lightning indexer",
            "DeepSeek Sparse Attention",
            "activation function for throughput",
            "context management",
            "93.1",
            "23k",
            "39.3",
            "943.7B",
            "2048",
            "50275",
            "10/12",
            "82%",
        ]
        for name, output in outputs.items():
            soup = BeautifulSoup(output, "lxml")
            text = compact(soup.get_text())
            missing = [p for p in probes if compact(p) not in text]
            print(
                name,
                "missing",
                missing,
                "of",
                len(probes),
                "table cells",
                len(soup.select("td")),
                "images",
                len(soup.select("img")),
            )
            if name == "PDF Q&A Assignment":
                assert not missing and len(soup.select("section")) == 23
                assert len(soup.select("td")) == 230 and len(soup.select("article img")) == 9
        blocks = [json.loads(line) for line in (data / "blocks.jsonl").read_text().splitlines()]
        coverage(doc, blocks)
        counts = Counter()
        for b in blocks:
            if b["cells"]:
                values = [compact(v) for v in b["cells"].values()]
                source = compact(doc[b["page"] - 1].get_text())
                counts["cells"] += len(values)
                counts["rows"] += 1
                if "".join(values) not in source:
                    print("row mismatch", b["id"], values)
                    counts["mismatch"] += 1
        print(counts)
        assert counts["rows"] == 45 and counts["cells"] == 230 and not counts["mismatch"]
        return counts


if __name__ == "__main__":
    compare()
