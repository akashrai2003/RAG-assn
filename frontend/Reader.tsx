import { useEffect, useRef, useState } from "react";
import {
  getDocument,
  GlobalWorkerOptions,
  type PDFDocumentProxy,
} from "pdfjs-dist";
import worker from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import {
  ChevronLeft,
  ChevronRight,
  Minus,
  Plus,
  Expand,
  Download,
} from "lucide-react";
GlobalWorkerOptions.workerSrc = worker;
export type Block = {
  paper?: string;
  id: string;
  page: number;
  section: string;
  text: string;
  kind: string;
  box: number[];
  equation: string;
};
export function Reader({ focus }: { focus: Block }) {
  const url = "/api/document?id=" + (focus.paper || "default");
  const [doc, setDoc] = useState<PDFDocumentProxy>(),
    [page, setPage] = useState(1),
    [zoom, setZoom] = useState(1);
  const [width, setWidth] = useState(0),
    [error, setError] = useState(false);
  const viewport = useRef<HTMLDivElement>(null),
    canvas = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const task = getDocument({url});
    task.promise.then(setDoc).catch(() => setError(true));
    const observer = new ResizeObserver(([entry]) =>
      setWidth(entry.contentRect.width),
    );
    observer.observe(viewport.current!);
    return () => {
      observer.disconnect();
      void task.destroy();
    };
  }, []);
  useEffect(() => setPage(focus.page), [focus]);
  useEffect(() => {
    if (!doc || !width) return;
    let disposed = false,
      cancel = () => {};
    doc
      .getPage(page)
      .then((p) => {
        if (disposed) return;
        const scale = Math.min(2, window.devicePixelRatio * 1.5);
        const view = p.getViewport({
          scale:
            (scale * zoom * (width - 48)) / p.getViewport({ scale: 1 }).width,
        });
        const el = canvas.current!;
        el.width = view.width;
        el.height = view.height;
        const task = p.render({ canvas: el, viewport: view });
        cancel = () => task.cancel();
        task.promise.catch((e) => {
          if (e.name !== "RenderingCancelledException") setError(true);
        });
        viewport.current!.scrollTo({
          top:
            focus.page === page && focus.box.length
              ? Math.max(0, (focus.box[1] * view.height) / scale - 110)
              : 0,
        });
      })
      .catch(() => setError(true));
    return () => {
      disposed = true;
      cancel();
    };
  }, [doc, page, zoom, width, focus]);
  const box = page === focus.page ? focus.box : [];
  return (
    <aside>
      <div className="tools">
        <button
          title="Previous page"
          disabled={page <= 1}
          onClick={() => setPage(page - 1)}
        >
          <ChevronLeft />
        </button>
        <select
          aria-label="Page"
          value={page}
          onChange={(e) => setPage(+e.target.value)}
        >
          {Array.from({ length: doc?.numPages || 1 }, (_, i) => (
            <option key={i}>{i + 1}</option>
          ))}
        </select>
        <span>/ {doc?.numPages || 1}</span>
        <button
          title="Next page"
          disabled={page >= (doc?.numPages || 1)}
          onClick={() => setPage(page + 1)}
        >
          <ChevronRight />
        </button>
        <i />
        <button
          title="Zoom out"
          disabled={zoom <= 0.6}
          onClick={() => setZoom(zoom - 0.2)}
        >
          <Minus />
        </button>
        <span>{Math.round(zoom * 100)}%</span>
        <button
          title="Zoom in"
          disabled={zoom >= 2}
          onClick={() => setZoom(zoom + 0.2)}
        >
          <Plus />
        </button>
        <button title="Fit width" onClick={() => setZoom(1)}>
          <Expand />
        </button>
        <a href={url} download="paper.pdf" title="Download PDF">
          <Download />
        </a>
      </div>
      <div ref={viewport} className="viewport">
        {error ? (
          <p>Unable to render this page. Download the PDF above.</p>
        ) : (
          <div className="sheet" style={{ width: (width - 48) * zoom }}>
            <canvas ref={canvas} />
            {box.length > 0 && (
              <div
                className="highlight"
                style={{
                  left: box[0] * 100 + "%",
                  top: box[1] * 100 + "%",
                  width: (box[2] - box[0]) * 100 + "%",
                  height: (box[3] - box[1]) * 100 + "%",
                }}
              />
            )}
          </div>
        )}
      </div>
    </aside>
  );
}
