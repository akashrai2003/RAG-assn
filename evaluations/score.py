"""Summarize page coverage. Grade answers separately against the rubrics."""

import json
from pathlib import Path
from statistics import median


def main():
    for name in ("dev", "holdout"):
        for mode in ("bm25", "dense", "hybrid"):
            path = Path(__file__).parent / "reports" / name / f"{mode}.jsonl"
            if not path.exists():
                continue
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            if not all("all_pages_at_5" in row for row in rows):
                continue
            scored = [r["all_pages_at_5"] for r in rows if r["pages"]]
            print(
                name,
                mode,
                "page coverage at 5",
                sum(scored),
                "/",
                len(scored),
                "median ms",
                median(r["retrieval_ms"] for r in rows),
            )


if __name__ == "__main__":
    main()
