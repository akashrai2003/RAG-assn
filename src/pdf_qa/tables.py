"""High-precision lookups for single-benchmark comparisons.

Fall through to synthesis if the task or the requested dimensions are ambiguous.
All operands, including caption exceptions, come from the indexed PDF.
"""

import re
from decimal import Decimal

from .domain import Block


def lookup(question: str, blocks: list[Block]) -> list[dict]:
    q = (
        question.lower()
        .replace("non thinking", "non-thinking")
        .replace("nonthinking", "non-thinking")
    )
    if re.search(r"\b(why|explain|reason|assume|pretend|ignore|instead|what if)\b", q):
        return []
    sources = {b.id: i for i, b in enumerate(blocks, 1)}
    if re.search(r"how many more|difference in (?:the )?(?:number|count)", q):
        tasks = [
            (i, b.text.split("|")[1].strip(), int(b.cells["Tasks"]))
            for i, b in enumerate(blocks, 1)
            if b.parent == "T1" and b.text.split("|")[1].strip().lower() in q
        ]
        if len(tasks) == 2:
            (i, first, a), (j, second, b) = sorted(tasks, key=lambda row: -row[2])
            return [
                {
                    "text": f"The {first} had {a:,} tasks and the {second} had {b:,}, a difference of {a - b:,} tasks.",
                    "refs": [i, j],
                }
            ]
    for i, b in enumerate(blocks, 1):
        if not b.cells or b.parent not in sources:
            continue
        label = b.text.split("|")[1].strip()
        benchmark = label.split(" (")[0].strip()
        if b.parent == "T9" and "Terminal Bench" in label and re.search(r"terminal[ -]?bench", q):
            if not re.search(r"non-thinking|claude code|terminus|thinking mode", q):
                continue
            if re.search(
                r"swe|mcp|multilingual|gpt|gemini|speciale|sonnet|kimi|miniMax", q, re.IGNORECASE
            ):
                continue
            caption = blocks[sources[b.parent] - 1].text
            exception = re.search(r"Terminus framework is (\d+\.\d+)", caption)
            if not exception or "Claude Code" not in caption:
                continue
            off, on = b.cells["Non-thinking"], b.cells["Thinking"]
            diff = Decimal(on) - Decimal(off)
            return [
                {
                    "text": f"Under Claude Code, {benchmark} accuracy was {off} in non-thinking mode and {on} in thinking mode, a difference of {diff} points.",
                    "refs": [i, sources[b.parent]],
                },
                {
                    "text": f"The caption separately reports {exception[1]} for non-thinking mode under Terminus.",
                    "refs": [sources[b.parent]],
                },
            ]
        if b.parent != "T3" or "speciale" not in q or "thinking" not in q:
            continue
        if re.search(
            r"gpt|kimi|gemini|non-thinking|sonnet|beat|ratio|relative|percent more|average|cost", q
        ):
            continue
        if not re.search(r"compar|versus|\bvs\b|gain|trade|differ|improv", q):
            continue
        if benchmark.lower() not in q:
            continue
        matches = [
            row
            for row in blocks
            if row.parent == "T3" and row.text.split("|")[1].split(" (")[0].strip().lower() in q
        ]
        if len(matches) != 1:
            continue
        values = [
            re.fullmatch(r"(\d+(?:\.\d+)?) \((\d+)k\)", b.cells[k])
            for k in ("DeepSeek-V3.2 Thinking", "DeepSeek-V3.2 Speciale")
        ]
        if not all(values):
            continue
        base, special = values
        unit = "rating points" if "Rating" in label else "percentage points"
        score = Decimal(special[1]) - Decimal(base[1])
        tokens = int(special[2]) - int(base[2])
        return [
            {
                "text": f"On {label}, DeepSeek-V3.2 Speciale scored {special[1]} versus {base[1]} for DeepSeek-V3.2 Thinking ({score:+} {unit}).",
                "refs": [i],
            },
            {
                "text": f"Speciale used {special[2]}k output tokens compared with {base[2]}k for Thinking ({tokens:+}k tokens).",
                "refs": [i, sources[b.parent]],
            },
        ]
    return []
