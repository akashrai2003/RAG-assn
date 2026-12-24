import asyncio
import json
import logging
import re
import time
from contextlib import asynccontextmanager
from urllib.parse import unquote
from uuid import uuid4

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import iterate_in_threadpool, run_in_threadpool
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .answer import UNKNOWN, generate
from .conversation import resolve
from .domain import ROOT, Question
from .guardrails import INSTRUCTION
from .library import Library


@asynccontextmanager
async def lifespan(app):
    app.state.library = Library()
    app.state.slot = asyncio.Lock()
    yield


app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"])
log = logging.getLogger("uvicorn.error")


@app.middleware("http")
async def headers(request: Request, call_next):
    if request.method == "POST":
        if request.headers.get("origin") not in (None, str(request.base_url).rstrip("/")):
            return Response(status_code=403)
        limit = 20 * 1024 * 1024 if request.url.path == "/api/papers" else 8192
        length = request.headers.get("content-length", "")
        if (
            not length.isascii()
            or not length.isdecimal()
            or len(length) > 10
            or int(length) > limit
        ):
            return Response(status_code=413)
    response = await call_next(request)
    response.headers.update(
        {
            "X-Content-Type-Options": "nosniff",
            "Referrer-Policy": "no-referrer",
            "Content-Security-Policy": "default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; img-src 'self' data: blob:; worker-src 'self' blob:; frame-ancestors 'none'; object-src 'none'",
        }
    )
    return response


@app.get("/api/document")
def document(id: str):
    return FileResponse(app.state.library.path(id), media_type="application/pdf")


@app.get("/api/papers")
def papers():
    return list(app.state.library.entries.values())


@app.post("/api/papers")
async def upload(request: Request):
    async with app.state.slot:
        return await run_in_threadpool(
            app.state.library.upload,
            await request.body(),
            unquote(request.headers.get("x-filename", "paper.pdf")),
        )


@app.get("/api/health")
def health():
    services = {}
    with httpx.Client(timeout=2, trust_env=False) as client:
        for name, port in [("generator", 8189), ("embedder", 8190)]:
            try:
                services[name] = client.get(f"http://127.0.0.1:{port}/health").is_success
            except httpx.HTTPError:
                services[name] = False
    return {
        "papers": len(app.state.library.entries),
        "blocks": len(app.state.library.blocks),
        **services,
    }


def event(name, data):
    return f"event: {name}\ndata: {json.dumps(data)}\n\n"


def stream(question, scope, history):
    start = time.perf_counter()
    ms = lambda: round((time.perf_counter() - start) * 1000)
    trace = uuid4().hex[:12]
    sent = 0
    try:
        blocked = bool(INSTRUCTION.search(question))
        search_query = question
        if history and not blocked:
            yield event("status", "Resolving question context…")
            search_query = resolve(question, history)
        yield event("status", "Searching papers…")
        search_start = ms()
        blocks = [] if blocked else app.state.library.retrieve(search_query, scope)
        blocks = [b for b in blocks if not INSTRUCTION.search(b.searchable)]
        yield event(
            "sources",
            {
                "blocks": [b.model_dump() for b in blocks],
                "search": ms() - search_start,
                "trace": trace,
            },
        )
        yield event("status", "Reading the evidence…")
        first = None
        claims = generate(
            question, blocks, search_query=search_query if search_query != question else None
        )
        cited = set()
        for claim in claims:
            if first is None:
                first = ms()
            cited.update(blocks[i - 1].paper for i in claim["refs"])
            sent += 1
            for word in re.findall(r"\S+\s*", claim["text"]):
                yield event("word", word)
            yield event("claim", claim)
        if not sent:
            yield event("claim", {"text": UNKNOWN, "refs": []})
        if (
            sent
            and re.search(
                r"\b(compare|versus|vs|differ\w*|contrast)\b", search_query, re.IGNORECASE
            )
            and len(cited) < len({b.paper for b in blocks})
        ):
            yield event(
                "claim",
                {
                    "text": "This comparison is partial. I could only verify claims for the cited papers.",
                    "refs": [],
                },
            )
        yield event("done", {"total": ms(), "first": first, "answered": bool(sent)})
        log.info(
            "trace=%s sources=%s claims=%s ms=%s",
            trace,
            [b.id for b in blocks],
            sent,
            ms(),
        )
    except (httpx.HTTPError, ValueError, KeyError, RuntimeError, IndexError) as exc:
        log.error("trace=%s failure=%s", trace, type(exc).__name__)
        yield event(
            "failure", "Local inference was interrupted. Check the model services and retry."
        )


@app.post("/api/ask")
async def ask(body: Question):
    if not app.state.library.entries:
        raise HTTPException(409, "Upload a paper first")
    if set(body.documents).difference(app.state.library.entries):
        raise HTTPException(404)
    if not body.text.strip():
        raise HTTPException(422)
    if app.state.slot.locked():
        raise HTTPException(429, "One question is already running")

    async def events():
        async with app.state.slot:
            async for packet in iterate_in_threadpool(
                stream(body.text.strip(), body.documents, body.history)
            ):
                yield packet

    return StreamingResponse(
        events(), media_type="text/event-stream", headers={"Cache-Control": "no-store"}
    )


app.mount("/", StaticFiles(directory=ROOT / "frontend/dist", html=True, check_dir=False))
