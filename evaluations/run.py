"""Measure page coverage and export answers for manual grading. Run with both inference services ready."""

import argparse
import json
import statistics
import time
from pathlib import Path

from pdf_qa.answer import generate
from pdf_qa.domain import digest
from pdf_qa.ingest import parse_upload
from pdf_qa.retrieval import Search, index


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true")
    parser.add_argument("--dataset", default="evaluations/dev.jsonl")
    parser.add_argument("--pdf", type=Path, default=Path("data/paper.pdf"))
    args = parser.parse_args()
    key = digest(args.pdf)
    blocks, _ = parse_upload(args.pdf.read_bytes(), key)
    search = Search(blocks, {key: index(blocks, True)})
    output = Path("evaluations/reports") / Path(args.dataset).stem
    output.mkdir(exist_ok=True, parents=True)
    cases = [json.loads(line) for line in Path(args.dataset).read_text().splitlines()]
    for mode in ["hybrid"] if args.answers else ["bm25", "dense", "hybrid"]:
        times = []
        scores = []
        with (output / f"{'answers' if args.answers else mode}.jsonl").open("w") as report:
            for case in cases:
                start = time.monotonic()
                blocks = search.retrieve(case["question"], mode)
                ms = round(1000 * (time.monotonic() - start))
                times.append(ms)
                covered = (
                    set(case["pages"]).issubset({b.page for b in blocks[:5]})
                    if case["pages"]
                    else None
                )
                if covered is not None:
                    scores.append(covered)
                claims = list(generate(case["question"], blocks)) if args.answers else []
                row = dict(
                    case,
                    blocks=[b.id for b in blocks],
                    retrieval_ms=ms,
                    all_pages_at_5=covered,
                    claims=claims,
                    elapsed_ms=round(1000 * (time.monotonic() - start)),
                )
                print(json.dumps(row, ensure_ascii=False), file=report, flush=True)
                print(case["id"], row["blocks"], covered, claims, flush=True)
        print(mode, sum(scores), len(scores), statistics.median(times), flush=True)


if __name__ == "__main__":
    main()
