"""Resolve short references using only prior user questions in this chat."""

import re

_REFERENCE = re.compile(
    r"\b(?:fig(?:ure)?|eq(?:uation)?|table|section|formula)\.?\s*\(?\d+", re.IGNORECASE
)
_MORE = re.compile(
    r"(?:(?:can you|could you|please) )?(?:explain|exaplin|elaborate|expand|simplify|continue|clarify|summarize|go deeper|tell me|why|how|give me an example)?"
    r"(?: *(?:in depth|in detail|more|further|again|details|in simple terms|step by step|please))*",
    re.IGNORECASE,
)
_PRONOUN = re.compile(r"\b(?:it|its|this|that|these|those|they|their|them|above)\b", re.IGNORECASE)


def follow_up(text: str) -> bool:
    if _REFERENCE.search(text):
        return False
    return bool(_MORE.fullmatch(text.strip(" ?!.")) or _PRONOUN.search(text))


def resolve(text: str, history: list[str]) -> str:
    if not follow_up(text):
        return text
    for previous in reversed(history):
        if not follow_up(previous):
            request = re.sub(r"\bexaplin\b", "explain", text, flags=re.IGNORECASE)
            return f"Previous question: {previous}\nFollow-up request: {request}"
    return text
