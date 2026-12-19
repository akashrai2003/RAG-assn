"""Score exact evidence retrieval, including multi-source questions.

Labels are tied to this parser revision. An alternative accepted passage can
be specified with |. A space separates independently required sources.
"""

import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).parent
LABELS = {
    "dev": [
        "P3-7",
        "E1|P3-9",
        "P3-11",
        "E1|P3-9 E2|P3-11",
        "E2|P3-11 P4-20",
        "P4-20",
        "T1-4-1",
        "T1-4-0 T1-4-1",
        "T2 T2-2-12",
        "T2-2-4",
        "T3-1-2",
        "T3-1-0",
        "T3-1-5",
        "T9 T9-2-0",
        "T9 T9-2-0",
        "T6",
        "T7",
    ],
    "holdout": [
        "P2-5",
        "P4-17",
        "P4-17",
        "P4-16|E3",
        "P5-22",
        "P5-25",
        "P5-25",
        "F4",
        "P9-54",
        "P9-55",
        "P11-70",
        "P11-67",
        "P11-69",
        "P13-80",
        "T3-1-6",
        "T4-4-0",
        "T4-5-0",
        "T5-1-2",
        "P17-137 P18-138",
        "F7",
        "P22-172",
        "P22-173",
        "P22-172",
    ],
}


def hit(label, blocks):
    return all(set(group.split("|")).intersection(blocks) for group in label.split())


def main():
    for dataset in ("dev", "holdout-first", "holdout"):
        name = dataset.split("-")[0]
        labels = {f"{name}-{index:02}": value for index, value in enumerate(LABELS[name], 1)}
        for mode in ("bm25", "dense", "hybrid"):
            cases = [
                json.loads(line)
                for line in (ROOT / "reports" / dataset / f"{mode}.jsonl").read_text().splitlines()
            ]
            answerable = [row for row in cases if row["pages"]]
            assert {case["id"] for case in answerable} == labels.keys()
            hits = [
                sum(hit(labels[row["id"]], row["blocks"][:k]) for row in answerable) for k in (5, 6)
            ]
            print(dataset, mode, len(labels), *hits, median(row["retrieval_ms"] for row in cases))


if __name__ == "__main__":
    main()
