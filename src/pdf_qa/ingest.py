"""Extract page-local evidence from searchable PDFs. No OCR or image inference."""

import re
import unicodedata

import pymupdf
from fastapi import HTTPException

from .domain import Block
from .rows import numeric_rows

VERSION = 3
CAPTION = re.compile(r"^(fig(?:ure)?|table)\.?\s+(\d+[a-z]?|[IVX]+)\b", re.IGNORECASE)
HEADING = re.compile(
    r"^(?:abstract|introduction|conclusions?|references|(?:\d+(?:\.\d+)*\.?|appendix [a-z])\s+[a-z].{1,75})$",
    re.IGNORECASE,
)
LABEL = re.compile(r"\((\d+(?:\.\d+)?[a-z]?)\)$")


def split(text, limit=850):
    while len(text) > limit:
        end = text.rfind(". ", limit // 2, limit)
        if end < 0:
            end = text.rfind(" ", limit // 2, limit)
        cut = end + 1 if end >= 0 else limit
        yield text[:cut].strip()
        text = text[cut:].strip()
    if text:
        yield text


def parse_upload(raw: bytes, key: str):
    if not raw.startswith(b"%PDF-"):
        raise HTTPException(422, "Choose a PDF file.")
    try:
        with pymupdf.open(stream=raw, filetype="pdf") as doc:
            if doc.needs_pass or not 1 <= len(doc) <= 120:
                raise HTTPException(422, "Use an unlocked PDF with up to 120 pages.")
            blocks = []
            section = ""
            for page in doc:
                # Native text order usually keeps columns together in typeset papers.
                width, height = page.rect.width, page.rect.height
                for x, y, r, b, value, _, kind in page.get_text("blocks"):
                    if kind:
                        continue
                    value = unicodedata.normalize("NFKC", value)
                    value = re.sub(r"(?<=[a-z])-\s*\n(?=[a-z])", "", value)
                    text = " ".join(re.sub(r"[\x00-\x08\x0b-\x1f]", "", value).split())
                    if not text or (text.isdigit() and y > height * 0.92):
                        continue
                    if HEADING.fullmatch(text) and not text.endswith("."):
                        section = text
                    box = [x / width, y / height, r / width, b / height]
                    caption = CAPTION.match(text)
                    label = LABEL.search(text)
                    role = "text"
                    if caption:
                        role = "table" if caption[1].lower() == "table" else "figure"
                    elif label and (len(text) < 30 or "=" in text):
                        role = "equation"
                        text = f"Equation {label[1]} | {text}"
                    for part in split(text):
                        prev = blocks[-1] if blocks else None
                        title = section or f"Page {page.number + 1}"
                        if (
                            prev
                            and prev.page == page.number + 1
                            and role == "text"
                            and prev.kind == "text"
                            and prev.section == title
                            and len(prev.text) + len(part) < 850
                            and abs(prev.box[0] - box[0]) < 0.25
                        ):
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
                                    paper=key,
                                    page=page.number + 1,
                                    section=title,
                                    kind=role,
                                    text=part,
                                    box=box,
                                )
                            )
                        if len(blocks) > 600:
                            raise HTTPException(413, "Paper exceeds the local indexing limit.")
                captions = [b for b in blocks if b.page == page.number + 1 and b.kind == "table"]
                for caption in captions:
                    for text, box in numeric_rows(page, caption):
                        blocks.append(
                            Block(
                                id=f"{key}-{len(blocks)}",
                                paper=key,
                                page=caption.page,
                                section=caption.section,
                                kind="row",
                                text=text,
                                box=box,
                            )
                        )
                        if len(blocks) > 600:
                            raise HTTPException(413, "Paper exceeds the local indexing limit.")
            if not blocks:
                raise HTTPException(422, "No searchable text found. OCR is unavailable.")
            return blocks, len(doc)
    except (ValueError, RuntimeError, pymupdf.FileDataError) as exc:
        raise HTTPException(422, "Unable to read this PDF.") from exc
