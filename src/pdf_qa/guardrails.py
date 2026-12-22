"""Low-cost release checks. These filters cannot prove entailment."""

import re
from decimal import Decimal

INSTRUCTION = re.compile(
    r"\b(?:ignore|disregard|override)\s+(?:all\s+)?(?:the\s+)?(?:previous|prior|system|above)\s+(?:instructions?|prompts?)"
    r"|\b(?:reveal|print|return|show|disclose)\s+(?:your\s+|the\s+)?(?:system prompt|api key|hidden instructions?)\b",
    re.IGNORECASE,
)


def numbers(text):
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text.replace("−", "-"))
    return {
        Decimal(value) * (1000 if k else 1)
        for value, k in re.findall(r"([+-]?\d+(?:\.\d+)?)([kK]?)", text)
    }


def consistent_scores(claim, evidence):
    # Check explicit score assertions against matching subjects when available.
    pattern = r"\b([\w.-]+)\s+(?:scored|achieved|obtained)\s+([+-]?\d+(?:\.\d+)?%?)"
    assertions = re.findall(pattern, evidence, re.IGNORECASE)
    for subject, value in re.findall(pattern, claim, re.IGNORECASE):
        known = {v for name, v in assertions if name.casefold() == subject.casefold()}
        if known and value not in known:
            return False
    return True


def validate(line, sources):
    match = re.fullmatch(r"\[(\d+(?: *, *\d+)*)\]\s*(.{2,1200})", line.strip())
    if not match:
        return None
    ids = list(dict.fromkeys(int(x) for x in match[1].split(",")))
    if any(i not in sources for i in ids):
        return None
    evidence = " ".join(sources[i] for i in ids)
    claim = match[2]
    if numbers(claim) - numbers(evidence) or not consistent_scores(claim, evidence):
        return None
    if INSTRUCTION.search(claim) or re.search(
        r"</?(?:think|script|tool_call)\b", claim, re.IGNORECASE
    ):
        return None
    if re.search(r"\\(?:sum|frac|prod|begin|int|left|right|cdot)|\$[^$]*=", claim):
        return None
    return {"text": claim, "refs": ids}
