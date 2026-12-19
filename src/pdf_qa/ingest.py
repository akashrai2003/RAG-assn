"""Pinned-paper adapter. Poppler preserves table columns, MuPDF locates citations.
Display math is preserved directly from the source page.
"""

import re
import subprocess
import unicodedata
from collections import Counter

import pymupdf

from .domain import DATA, PDF, PDF_HASH, Block, digest

# Column order transcribed from multi-line headers in this PDF revision.
HEADERS = {
    1: "Tasks|Environment|Prompt",
    2: "Claude-4.5-Sonnet|GPT-5 High|Gemini-3.0 Pro|Kimi-K2 Thinking|MiniMax M2|DeepSeek-V3.2 Thinking",
    3: "GPT-5 High|Gemini-3.0 Pro|Kimi-K2 Thinking|DeepSeek-V3.2 Thinking|DeepSeek-V3.2 Speciale",
    4: "P1|P2|P3|P4|P5|P6|Overall|Medal",
    5: "DeepSeek-V3.2-Exp|Sonnet-4.5|Gemini-3.0 Pro|GPT-5-Thinking",
    9: "Non-thinking|Thinking",
}
SKIP = {1: 1, 2: 3, 3: 3, 4: 1, 5: 1, 9: 1}


def clean(s: str) -> str:
    s = re.sub(r"(?<=[a-z])-\n\s*(?=[a-z])", "", s)
    s = re.sub(r"[\x00-\x08\x0b-\x1f]", "", s)
    return " ".join(unicodedata.normalize("NFKC", s).split())


def rows(n: int, raw: str):
    headers = HEADERS[n].split("|")
    if n == 4 and "ICPC" in raw:
        headers = list("ABCDEFGHIJKL") + ["Overall", "Medal"]
    category = ""
    for line in raw.strip().splitlines()[SKIP[n] :]:
        line = clean(line)
        if not line:
            continue
        if n == 3:
            line = re.sub(r" (\(\d+k\))", r"_\1", line)
        parts = line.rsplit(" ", len(headers))
        if len(parts) == 1 and n in (2, 9):
            continue
        if len(parts) != len(headers) + 1:
            raise ValueError(f"Misaligned Table {n}: {line}")
        label, *values = parts
        if n == 2:
            if label.startswith("MMLU"):
                category = "English"
            if label.startswith("LiveCode"):
                category = "Code"
            if label.startswith("AIME"):
                category = "Math"
            if label.startswith("Terminal"):
                category = "Code Agent"
            if label.startswith("BrowseComp "):
                category = "Search Agent"
            if "Bench(Pass" in label:
                category = "ToolUse"
            label = category + " / " + label.removeprefix(category + " ")
        if n == 5:
            label = "Pass@" + label
        yield label, dict(zip(headers, (v.replace("_", " ") for v in values), strict=True))


def locate(page, raw: str) -> list[float]:
    """Return relative bounds, independent of viewer scale."""
    hits = []
    for line in raw.splitlines():
        for phrase in re.split(r" {2,}", line.strip()):
            if len(phrase) < 4:
                continue
            found = page.search_for(phrase[:55])
            if len(found) == 1:
                hits.append(found[0])
    if not hits:
        return []
    return [
        0.09,
        min(r.y0 for r in hits) / page.rect.height,
        0.91,
        max(r.y1 for r in hits) / page.rect.height,
    ]


def equation_box(page, eq):
    """Find the right-margin number and stop at adjacent prose lines."""
    marks = [
        w for w in page.get_text("words") if w[4] == f"({eq})" and w[0] > 0.8 * page.rect.width
    ]
    if len(marks) != 1:
        raise ValueError(f"Missing or ambiguous equation {eq}")
    y = marks[0][1]
    prose = [
        b
        for b in page.get_text("blocks")
        if re.search(r"[a-z]{4}", b[4])
        and b[0] < 100
        and b[4].strip() != "where"
        and b[3] - b[1] > 10
    ]
    top = max((b[3] for b in prose if b[3] < y), default=0)
    bottom = min((b[1] for b in prose if b[1] > y), default=page.rect.height)
    # Multi-line displays have their number on the final line.
    return [
        0.08,
        max(top + 1, y - 57 if 55 < y - top < 70 else y - 22) / page.rect.height,
        0.92,
        min(bottom - 1, y + 31) / page.rect.height,
    ]


def parse() -> list[Block]:
    if digest(PDF) != PDF_HASH:
        raise ValueError("Unexpected source revision. Check the source files.")
    pages = (
        subprocess.check_output(["pdftotext", "-layout", str(PDF), "-"]).decode().split("\f")[:23]
    )
    doc = pymupdf.open(PDF)
    if len(doc) != 23 or len(pages) != 23:
        raise ValueError("Page count mismatch")
    titles = {clean(title) for _, title, _ in doc.get_toc()}
    section = "Abstract"
    blocks = []

    for number, raw in enumerate(pages, 1):
        page = doc[number - 1]
        raw = re.sub(r"\n\s*" + str(number) + r"\s*$", "", raw)
        raw = re.sub(r"\n(?=Table [678] \|)", "\n\n", raw)
        # Some headings are flush against the paragraph below in the text layer.
        lines = []
        for line in raw.split("\n"):
            title = re.sub(r"^(?:[1-5](?:\.\d+)*|[A-E])\. ", "", clean(line))
            lines.append(f"\n{line}\n" if title in titles or title == "References" else line)
        raw = "\n".join(lines)
        paragraphs = re.split(r"\n[ \t]*\n+", raw.strip())
        table = 0
        for i, para in enumerate(paragraphs):
            text = clean(para)
            if not text:
                continue
            if re.match(r"^(?:[1-5](?:\.\d+)*|[A-E])\. [A-Z]", text) and len(text) < 100:
                section = text
                continue
            if text == "References":
                section = text
            if match := re.match(r"(Table|Figure) (\d+) \|", text):
                kind, num = match.groups()
                table = int(num) if kind == "Table" else 0
                blocks.append(
                    Block(
                        id=kind[0] + num,
                        page=number,
                        kind=kind.lower(),
                        section=section,
                        text=text,
                        box=locate(page, para),
                    )
                )
                continue
            if table and table in HEADERS:
                for j, (label, cells) in enumerate(rows(table, para)):
                    body = " · ".join(f"{k}: {v}" for k, v in cells.items())
                    blocks.append(
                        Block(
                            id=f"T{table}-{i}-{j}",
                            page=number,
                            kind="row",
                            section=section,
                            parent=f"T{table}",
                            cells=cells,
                            text=f"Table {table} | {label} | {body}",
                            box=locate(page, label.split(" / ")[-1].split(" (")[0]),
                        )
                    )
                if table != 4 or "ICPC" in para:
                    table = 0
                continue
            if table in (6, 7, 8):
                blocks[-1].text += "\n" + text
                table = 0
                continue
            # Exclude flattened plot coordinates from the prose index.
            if number == 1 and i != 3:
                continue
            if number == 4 and i < 5:
                continue
            if not re.search(r"[a-z]{4}", text) and not re.search(r"\([1-9]\)\s*$", text):
                continue
            if number == 20 and section.startswith("A.") and not text.startswith("Figure 7"):
                continue
            if number == 17 and i < 2:
                continue
            for eq in re.findall(r"\(([1-9])\)\s*$", para, re.MULTILINE):
                if number not in (3, 4, 7, 8):
                    continue
                context = clean(re.sub(r"^.{0,15} {5,}.*$", "", para, flags=re.MULTILINE))
                blocks.append(
                    Block(
                        id="E" + eq,
                        page=number,
                        kind="equation",
                        section=section,
                        text=f"Equation {eq} | {context[:600]}",
                        equation=f"/api/equations/{eq}",
                        box=equation_box(page, eq),
                    )
                )
            if number == 3 and i in (4, 5):
                continue
            if number == 3 and i == 6:
                text = clean("\n".join(paragraphs[4:7]))
            # Keep sentence boundaries for long paragraphs.
            chunk = ""
            for sentence in re.split(r"(?<=\.)\s+(?=[A-Z])", text) + [""]:
                if chunk and (not sentence or len(chunk) + len(sentence) > 1050):
                    if len(chunk) > 30:
                        blocks.append(
                            Block(
                                id=f"P{number}-{len(blocks)}",
                                page=number,
                                section=section,
                                kind="text",
                                text=chunk,
                                box=locate(page, chunk[:60]) or locate(page, para),
                            )
                        )
                    chunk = ""
                chunk = (chunk + " " + sentence).strip()
    doc.close()
    counts = Counter(b.kind for b in blocks)
    if (counts["equation"], counts["table"], counts["figure"]) != (9, 9, 7) or len(
        {b.id for b in blocks}
    ) != len(blocks):
        raise ValueError(f"Review source alignment: {counts}")
    for i, b in enumerate(blocks):
        if b.kind == "equation":
            b.links = [
                other.id
                for other in blocks[max(0, i - 1) : i + 3]
                if other.page == b.page and other.kind == "text"
            ]
        elif b.parent:
            b.links = [b.parent]
    return blocks


if __name__ == "__main__":
    blocks = parse()
    from .preview import render

    render(blocks)
    print(Counter(b.kind for b in blocks))
    (DATA / "blocks.jsonl").write_text("".join(b.model_dump_json() + "\n" for b in blocks))
