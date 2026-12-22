"""Recover aligned numeric rows only when repeated column positions support a header."""

import itertools
import re
from statistics import mean

VALUE = re.compile(r"^(?:[-–—]|[+-]?\d+(?:\.\d+)?%?[*]?)$")
DETAIL = re.compile(r"^\(\d+(?:\.\d+)?[kK%]?\)$")


def lines(words):
    groups = []
    for word in sorted(words, key=lambda w: (w[1], w[0])):
        if not groups or word[1] - groups[-1][0][1] > 4:
            groups.append([])
        groups[-1].append(word)
    return [sorted(line, key=lambda w: w[0]) for line in groups]


def cells(line):
    """Read numeric cells from the right, leaving the row label intact."""
    values = []
    i = len(line)
    while i:
        end = i
        if DETAIL.fullmatch(line[i - 1][4]):
            i -= 1
        if not i or not VALUE.fullmatch(line[i - 1][4]):
            i = end
            break
        i -= 1
        values.append(((line[i][0] + line[end - 1][2]) / 2, " ".join(w[4] for w in line[i:end])))
    return " ".join(w[4] for w in line[:i]), values[::-1]


def numeric_rows(page, caption):
    rect = page.rect
    bottom = caption.box[3] * rect.height
    words = [
        w
        for w in page.get_text("words")
        if w[1] >= bottom - 1
        and w[1] < bottom + 330
        and w[0] >= caption.box[0] * rect.width - 12
        and w[2] <= caption.box[2] * rect.width + 12
    ]
    rows = lines(words)
    for n, row in enumerate(rows[:5]):
        label, values = cells(row)
        if any(cells(line)[1] for line in rows[:n]):
            return
        if not n or not label or len(values) < 3 or n + 1 >= len(rows):
            continue
        _, second = cells(rows[n + 1])
        if len(second) != len(values) or any(
            abs(x - y) > 8 for (x, _), (y, _) in zip(values, second)
        ):
            continue
        centers = [v[0] for v in values]
        spacing = min(b - a for a, b in itertools.pairwise(centers))
        if spacing < 16:
            continue
        headers = [[] for _ in values]
        for line in rows[:n]:
            for x, _, r, _, word, *_ in line:
                pos = mean((x, r))
                col = min(range(len(centers)), key=lambda i: abs(centers[i] - pos))
                if abs(centers[col] - pos) < spacing * 0.48:
                    headers[col].append(word)
        names = [" ".join(words) for words in headers]
        if (
            any(len(col) > 2 for col in headers)
            or any(VALUE.fullmatch(word) for col in headers for word in col)
            or not all(names)
            or len(set(names)) != len(names)
        ):
            continue
        for line in rows[n:]:
            label, values = cells(line)
            if not values and len(line) == 1 and line[0][2] < centers[0]:
                continue
            if (
                not re.search("[A-Za-z]", label)
                or len(values) != len(names)
                or any(abs(x - y) > 9 for (x, _), y in zip(values, centers))
            ):
                break
            text = " | ".join(f"{name}: {v}" for name, (_, v) in zip(names, values))
            box = [
                min(w[0] for w in line) / rect.width,
                min(w[1] for w in line) / rect.height,
                max(w[2] for w in line) / rect.width,
                max(w[3] for w in line) / rect.height,
            ]
            yield f"{caption.text.split('|')[0][:65].strip()} | {label} | {text}", box
        break
