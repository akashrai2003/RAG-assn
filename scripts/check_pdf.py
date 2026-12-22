"""Show extracted passages by type and flag missing page or coordinate metadata."""

import sys
from collections import Counter
from pathlib import Path

from pdf_qa.domain import digest
from pdf_qa.ingest import parse_upload

for path in map(Path, sys.argv[1:]):
    blocks, pages = parse_upload(path.read_bytes(), digest(path))
    assert len({b.id for b in blocks}) == len(blocks)
    assert all(1 <= b.page <= pages and len(b.box) == 4 and b.text.strip() for b in blocks)
    missing = set(range(1, pages + 1)) - {b.page for b in blocks}
    print(path, pages, Counter(b.kind for b in blocks), "pages without text", sorted(missing))
