"""Self-contained review copy built from exactly the evidence sent to search."""

from base64 import b64encode
from html import escape
from itertools import groupby

import pymupdf

from .domain import DATA, PDF


def render(blocks):
    parts = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PDF Q&amp;A Assignment · PDF extraction audit</title>
<style>
body{font:16px/1.6 system-ui;color:#182f2b;background:#f6f7f4;margin:0}
header,section{max-width:1600px;margin:auto;padding:0 3vw}
h1{font:42px Georgia;margin:32px 0 8px}
nav{display:flex;gap:6px;flex-wrap:wrap}
a{color:#165849;text-decoration:none;border:1px solid #c7d6d0;border-radius:5px;padding:3px 9px}
a:hover,article:target{background:#dcebe7}
h2{margin-top:40px;padding-top:16px;border-top:1px solid #becfc7}
.grid{display:grid;grid-template-columns:46% minmax(0,1fr);gap:2vw;align-items:start}
.source{position:sticky;top:12px;box-shadow:0 3px 12px #1232}
article{background:white;padding:14px;margin-bottom:12px;overflow:auto}
small{color:#116458;font-weight:600}p{margin:6px 0;overflow-wrap:anywhere}
img{width:100%;display:block}table{border-collapse:collapse;width:100%;font-size:14px}
caption{text-align:left;padding:8px 0}th,td{border:1px solid #ddd;padding:6px}
@media(max-width:800px){.grid{display:block}.source{position:static;margin-bottom:16px}}
</style><header><h1>PDF extraction audit</h1>
<p>DeepSeek-V3.2 · Original page and indexed passages. Select a page to compare the two.</p><nav>"""
    ]
    parts.extend(f'<a href="#page-{page}">{page}</a>' for page in range(1, 24))
    parts.append("</nav></header>")
    with pymupdf.open(PDF) as doc:
        for page, items in groupby(blocks, key=lambda b: b.page):
            parts.append(f'<section id="page-{page}"><h2>Page {page}</h2>')
            jpg = doc[page - 1].get_pixmap(dpi=135).tobytes("jpeg", jpg_quality=89)
            parts.append(
                f'<div class="grid"><img class="source" loading="lazy" alt="Original PDF page {page}" src="data:image/jpeg;base64,{b64encode(jpg).decode()}"><div>'
            )
            for b in items:
                parts.append(f'<article id="{b.id}"><small>{b.id} · {escape(b.section)}</small>')
                if b.equation:
                    p = doc[page - 1]
                    clip = pymupdf.Rect(b.box) * pymupdf.Matrix(p.rect.width, p.rect.height)
                    png = p.get_pixmap(clip=clip, dpi=216).tobytes()
                    (DATA / f"{b.id}.png").write_bytes(png)
                    parts.append(
                        f'<img alt="Equation {b.id[1:]}" src="data:image/png;base64,{b64encode(png).decode()}">'
                    )
                if b.cells:
                    parts.append(
                        "<table><caption>" + escape(b.text.split("|")[1]) + "</caption><tr>"
                    )
                    parts.extend(f"<th>{escape(k)}</th>" for k in b.cells)
                    parts.append("</tr><tr>")
                    parts.extend(f"<td>{escape(v)}</td>" for v in b.cells.values())
                    parts.append("</tr></table>")
                else:
                    parts.append(f"<p>{escape(b.text)}</p>")
                parts.append("</article>")
            parts.append("</div></div></section>")
    (DATA / "review.html").write_text("\n".join(parts))
