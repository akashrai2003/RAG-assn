import { displayTex } from "./math";
import { useEffect, useRef, useState } from "react";
import {
  ArrowUp,
  ArrowUpRight,
  BookOpenText,
  ChartNoAxesColumn,
  ChevronDown,
  Copy,
  Check,
  FileText,
  FunctionSquare,
  Layers3,
  PanelRight,
  RotateCcw,
  Square,
} from "lucide-react";
import katex from "katex";
import "katex/dist/katex.min.css";
import "@fontsource-variable/inter/index.css";
import "@fontsource/source-serif-4/latin-400.css";
import { Reader, type Block } from "./Reader";
import "./style.css";

const suggestions = [Layers3, ChartNoAxesColumn, FunctionSquare];
type Paper = { id: string; title: string; pages: number };
type Claim = { text: string; refs: number[] };
type Turn = {
  answered?: boolean;
  draft?: string;
  question: string;
  claims: Claim[];
  blocks: Block[];
  status: string;
  search?: number;
  first?: number;
  total?: number;
  trace?: string;
};
const cover: Block = {
  page: 1,
  box: [],
  section: "",
  text: "",
  kind: "",
  id: "",
};
function Formula({ value }: { value: string }) {
  const node = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    try {
      katex.render(displayTex(value), node.current!, {
        throwOnError: true,
        trust: false,
        maxExpand: 500,
        maxSize: 10,
      });
    } catch {
      node.current!.textContent = value;
    }
  }, [value]);
  return <span className="math" ref={node} />;
}
function Answer({ turn, open }: { turn: Turn; open: (b: Block) => void }) {
  const [copied, setCopied] = useState(false);
  return (
    <article>
      <div className="question">{turn.question}</div>
      {turn.claims.map((c, i) => (
        <p key={i}>
          {c.text
            .split("$")
            .map((part, j) =>
              j % 2 ? <Formula key={j} value={part} /> : part,
            )}
          {c.refs.map((n) => (
            <button
              className="cite"
              key={n}
              onClick={() => open(turn.blocks[n - 1])}
            >
              {turn.blocks[n - 1].section?.includes(" · ") && (
                <span>{turn.blocks[n - 1].section.split(" · ")[0]} · </span>
              )}
              p. {turn.blocks[n - 1].page} <ArrowUpRight />
            </button>
          ))}
        </p>
      ))}
      {turn.draft && <p className="draft">{turn.draft}</p>}
      {turn.status && <div role="status">{turn.status}</div>}
      {turn.blocks.length > 0 && (
        <div className="details">
          <details>
            <summary>
              <BookOpenText /> {turn.blocks.length} excerpts <ChevronDown />
            </summary>
            <small>
              Retrieval {turn.search} ms{" "}
              {turn.first ? " · First claim " + turn.first + " ms" : ""}{" "}
              {turn.total ? " · Total " + turn.total + " ms" : ""} ·{" "}
              {turn.trace}
            </small>
            {turn.blocks.map((b, i) => (
              <button className="excerpt" key={b.id} onClick={() => open(b)}>
                <strong>
                  [{i + 1}] &nbsp; p. {b.page} · {b.section}
                </strong>
                {b.text}
              </button>
            ))}
          </details>
          {turn.claims.length > 0 && (
            <button
              title="Copy with citations"
              onClick={async () => {
                await navigator.clipboard.writeText(
                  turn.claims
                    .map(
                      (c) =>
                        c.text +
                        c.refs
                          .map(
                            (n) =>
                              " [" +
                              turn.blocks[n - 1].section +
                              ", p. " +
                              turn.blocks[n - 1].page +
                              "]",
                          )
                          .join(""),
                    )
                    .join("\n"),
                );
                setCopied(true);
                setTimeout(() => setCopied(false), 1800);
              }}
            >
              {copied ? <Check /> : <Copy />}
            </button>
          )}
        </div>
      )}
    </article>
  );
}
export function App() {
  const [visible, setVisible] = useState(innerWidth > 800),
    [focus, setFocus] = useState(cover);
  const [text, setText] = useState(""),
    [turns, setTurns] = useState<Turn[]>([]),
    [busy, setBusy] = useState(false);
  const [papers, setPapers] = useState<Paper[]>([]);
  const [documents, setDocuments] = useState<string[]>([]);
  const [notice, setNotice] = useState("");
  const input = useRef<HTMLInputElement>(null);
  const active = documents.length
    ? papers.filter((p) => documents.includes(p.id))
    : papers;
  const selected =
    documents.length === 0
      ? "All papers"
      : active.length === 1
        ? active[0].title
        : active.length + " papers";
  const preview = focus.paper ? focus : { ...cover, paper: active[0]?.id };
  useEffect(() => {
    fetch("/api/papers")
      .then((r) => r.json())
      .then((list) => {
        if (Array.isArray(list)) setPapers(list);
      })
      .catch(() => setNotice("Could not load papers."));
  }, []);
  function choose(ids: string[]) {
    setDocuments(ids);
    setFocus(cover);
    setTurns([]);
    setText("");
  }
  async function upload(files: File[]) {
    setVisible(innerWidth > 800);
    setBusy(true);
    const added = [];
    const errors = [];
    for (const file of files) {
      try {
        setNotice("Indexing " + file.name + "…");
        const r = await fetch("/api/papers", {
          method: "POST",
          headers: { "X-Filename": encodeURIComponent(file.name) },
          body: file,
        });
        if (!r.ok)
          throw Error(
            r.status === 413
              ? "PDF exceeds upload limits."
              : (await r.json()).detail,
          );
        const paper = await r.json();
        setPapers((old) =>
          old.some((p) => p.id === paper.id) ? old : [...old, paper],
        );
        added.push(paper);
      } catch (e) {
        errors.push(file.name + " · " + (e as Error).message);
      }
    }
    if (added.length) choose([]);
    setNotice(errors.join(" · "));
    setBusy(false);
  }
  const [online, setOnline] = useState<boolean | null>(null);
  const chat = useRef<HTMLDivElement>(null),
    abort = useRef<AbortController | null>(null);
  useEffect(() => {
    const check = () =>
      fetch("/api/health")
        .then((r) => r.json())
        .then((h) => setOnline(h.generator && h.embedder))
        .catch(() => setOnline(false));
    check();
    const timer = setInterval(check, 30000);
    return () => clearInterval(timer);
  }, []);
  useEffect(() => {
    if (chat.current) chat.current.scrollTop = chat.current.scrollHeight;
  }, [turns]);
  function open(b: Block) {
    setFocus({ ...b });
    setVisible(true);
  }
  async function ask(q: string) {
    if (busy || !papers.length || !q.trim()) return;
    setText("");
    setBusy(true);
    abort.current = new AbortController();
    let turn: Turn = {
      question: q,
      claims: [],
      blocks: [],
      status: "Searching papers…",
    };
    const update = (change: Partial<Turn>) => {
      turn = { ...turn, ...change };
      setTurns([...turns, turn]);
    };
    update({});
    try {
      const response = await fetch("/api/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          text: q,
          documents,
          history: turns
            .filter((t) => t.answered)
            .slice(-4)
            .map((t) => t.question),
        }),
        signal: abort.current.signal,
      });
      if (!response.ok)
        throw Error(
          response.status === 429
            ? "Another request is running. Try again shortly."
            : "Could not send question.",
        );
      const reader = response
        .body!.pipeThrough(new TextDecoderStream())
        .getReader();
      let buffer = "";
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += value;
        const events = buffer.split("\n\n");
        buffer = events.pop()!;
        for (const event of events) {
          const [name, line] = event.split("\n");
          const data = JSON.parse(line.slice(6));
          switch (name.slice(7)) {
            case "status":
            case "failure":
              update({ status: data });
              break;
            case "sources":
              update(data);
              break;
            case "word":
              if (abort.current.signal.aborted) throw Error("Stopped");
              update({ draft: (turn.draft || "") + data, status: "" });
              await new Promise((resolve) => setTimeout(resolve, 36));
              break;
            case "claim":
              if (!turn.claims.length && data.refs.length && innerWidth > 800)
                setFocus(turn.blocks[data.refs[0] - 1]);
              update({ draft: "", claims: [...turn.claims, data], status: "" });
              break;
            case "done":
              update({ ...data, status: "" });
          }
        }
      }
    } catch (e) {
      update({
        draft: "",
        status: abort.current.signal.aborted
          ? "Stopped."
          : (e as Error).message,
      });
    } finally {
      setBusy(false);
    }
  }
  return (
    <>
      <header>
        <div className="brand">
          <div className="mark">
            <BookOpenText />
          </div>
          PDF Q&A Assignment
        </div>
        <i />
        <div className="doc">
          <FileText />
          <details className="scope" key={papers.length}>
            <summary title="Filter papers">{selected} ▾</summary>
            <div>
              <button disabled={busy} onClick={() => choose([])}>
                Search all papers {documents.length === 0 ? "✓" : ""}
              </button>
              {papers.map((p) => (
                <label key={p.id}>
                  <input
                    type="checkbox"
                    disabled={busy}
                    checked={documents.includes(p.id)}
                    onChange={(e) =>
                      choose(
                        e.target.checked
                          ? [...documents, p.id]
                          : documents.filter((id) => id !== p.id),
                      )
                    }
                  />
                  {p.title} · {p.pages} pp.
                </label>
              ))}
              <small>Leave unchecked to search the entire library.</small>
            </div>
          </details>
        </div>
        <input
          hidden
          ref={input}
          type="file"
          multiple
          accept="application/pdf,.pdf"
          onChange={(e) => {
            void upload(Array.from(e.target.files || []));
            e.target.value = "";
          }}
        />
        <button
          className="upload"
          disabled={busy}
          onClick={() => input.current?.click()}
        >
          + Add PDFs
        </button>
        <div className={"state " + (online === false ? "offline" : "")}>
          <b />
          {online === null
            ? "Checking"
            : online
              ? "Local models"
              : "Models offline"}
        </div>
        <button
          disabled={busy}
          title="New conversation"
          onClick={() => {
            setTurns([]);
            setFocus(cover);
            setText("");
          }}
        >
          <RotateCcw />
        </button>
        <button
          title="Toggle paper"
          className={visible ? "active" : ""}
          onClick={() => setVisible(!visible)}
        >
          <PanelRight />
        </button>
      </header>
      <main className={visible && preview.paper ? "show" : ""}>
        <section>
          <div className="chat" ref={chat}>
            {turns.length ? (
              turns.map((t, i) => <Answer key={i} turn={t} open={open} />)
            ) : (
              <div className="welcome">
                <div className="eyebrow">
                  <span /> AI &amp; MATHEMATICS
                </div>
                <h1>
                  {!papers.length
                    ? "Add your first paper"
                    : active.length === 1
                      ? "Ask the paper"
                      : "Ask across papers"}
                </h1>
                <p>
                  {!papers.length
                    ? "Upload searchable academic or technical PDFs to get started."
                    : active.length === 1
                      ? active[0].title
                      : "Search " +
                        active.length +
                        " papers with citations linked to the original pages."}
                </p>
                <div className="suggestions">
                  {!papers.length ? (
                    <button
                      disabled={busy}
                      onClick={() => input.current?.click()}
                    >
                      <FileText />
                      Choose PDFs
                      <ArrowUpRight />
                    </button>
                  ) : (
                    (active.length === 1
                      ? [
                          "What is the main contribution?",
                          "What evidence supports the main results?",
                          "Which assumptions does the method rely on?",
                        ]
                      : [
                          "Compare the main contributions of these papers.",
                          "What methods do these papers use?",
                          "How do their limitations differ?",
                        ]
                    ).map((q, i) => {
                      const Icon = suggestions[i];
                      return (
                        <button key={q} onClick={() => ask(q)}>
                          <Icon />
                          {q}
                          <ArrowUpRight />
                        </button>
                      );
                    })
                  )}
                </div>
              </div>
            )}
          </div>
          <footer>
            {notice && <p role="status">{notice}</p>}
            <form
              onSubmit={(e) => {
                e.preventDefault();
                if (!busy) ask(text);
              }}
            >
              <textarea
                aria-label="Question"
                disabled={!papers.length}
                placeholder={
                  papers.length
                    ? "Ask about your papers…"
                    : "Upload a PDF to ask a question…"
                }
                rows={2}
                maxLength={800}
                value={text}
                onChange={(e) => setText(e.target.value)}
                onKeyDown={(e) => {
                  if (
                    e.key === "Enter" &&
                    !e.shiftKey &&
                    !e.nativeEvent.isComposing
                  ) {
                    e.preventDefault();
                    ask(text);
                  }
                }}
              />
              <div>
                <span>
                  <FileText />
                  {selected}
                </span>
                {busy ? (
                  <button
                    type="button"
                    title="Stop"
                    onClick={() => abort.current?.abort()}
                  >
                    <Square />
                  </button>
                ) : (
                  <button
                    title="Send"
                    disabled={!text.trim() || !papers.length}
                  >
                    <ArrowUp />
                  </button>
                )}
              </div>
            </form>
          </footer>
        </section>
        {visible && preview.paper && (
          <Reader key={preview.paper} focus={preview} />
        )}
      </main>
    </>
  );
}
