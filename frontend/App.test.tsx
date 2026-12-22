// @vitest-environment jsdom
import { afterEach, expect, test, vi } from "vitest";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { App } from "./App";

vi.mock("./Reader", () => ({
  Reader: ({ focus }: { focus: { page: number } }) => (
    <aside>Page {focus.page}</aside>
  ),
}));
const papers = [{ id: "a".repeat(64), title: "Alpha", pages: 16 }];
afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

test("a streamed claim links to its page and can be cleared", async () => {
  const events = [
    [
      "sources",
      {
        blocks: [
          {
            paper: papers[0].id,
            page: 15,
            id: "T3",
            text: "source row",
            section: "Results",
          },
        ],
        search: 57,
      },
    ],
    ["claim", { text: "A comparison.", refs: [1] }],
    ["done", { first: 80, total: 85 }],
  ]
    .map(
      ([name, data]) =>
        "event: " + name + "\ndata: " + JSON.stringify(data) + "\n\n",
    )
    .join("");
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url) =>
      url === "/api/papers"
        ? Response.json(papers)
        : url === "/api/health"
          ? Response.json({ generator: true, embedder: true })
          : new Response(events),
    ),
  );
  render(<App />);
  await screen.findByText("Ask the paper");
  fireEvent.click(screen.getByText(/main contribution/));
  expect(await screen.findByText("A comparison.")).toBeTruthy();
  fireEvent.click(screen.getByText("p. 15"));
  expect(screen.getByText("Page 15")).toBeTruthy();
  fireEvent.click(screen.getByTitle("New conversation"));
  expect(screen.getByText("Page 1")).toBeTruthy();
});
test("a busy model returns a recoverable message", async () => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url) =>
      url === "/api/papers"
        ? Response.json(papers)
        : new Response("", { status: 429 }),
    ),
  );
  render(<App />);
  await screen.findByText("Ask the paper");
  fireEvent.change(screen.getByLabelText("Question"), {
    target: { value: "question" },
  });
  fireEvent.click(screen.getByTitle("Send"));
  expect(await screen.findByText(/Another request/)).toBeTruthy();
});

test("renders successive words before displaying the final citation", async () => {
  const message = "Each word appears separately before the citation.";
  const events = [
    [
      "sources",
      {
        blocks: [{ page: 7, id: "a", section: "Proof", text: message }],
        search: 10,
      },
    ],
    ...message.split(" ").map((word) => ["word", word + " "]),
    ["claim", { text: message, refs: [1] }],
    ["done", { total: 100 }],
  ]
    .map(
      ([name, data]) =>
        "event: " + name + "\ndata: " + JSON.stringify(data) + "\n\n",
    )
    .join("");
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url) =>
      url === "/api/ask" ? new Response(events) : Response.json(papers),
    ),
  );
  render(<App />);
  await screen.findByText("Ask the paper");
  fireEvent.click(screen.getByText(/main contribution/));
  expect(await screen.findByText("Each word")).toBeTruthy();
  expect(screen.queryByText("p. 7")).toBeNull();
  expect(await screen.findByText("Each word appears separately")).toBeTruthy();
  expect(await screen.findByText("p. 7")).toBeTruthy();
  expect(screen.getByText(message, { selector: "p" })).toBeTruthy();
});

test("sends answered questions only until the chat is cleared", async () => {
  const histories: string[][] = [];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url, init) => {
      if (url !== "/api/ask") return Response.json(papers);
      histories.push(JSON.parse(init.body).history);
      return new Response(
        'event: claim\ndata: {"text":"Answer ' +
          histories.length +
          '","refs":[]}\n\nevent: done\ndata: {"answered":true}\n\n',
      );
    }),
  );
  render(<App />);
  await screen.findByText("Ask the paper");
  async function ask(question: string, n: number) {
    fireEvent.change(screen.getByLabelText("Question"), {
      target: { value: question },
    });
    fireEvent.click(screen.getByTitle("Send"));
    await screen.findByText("Answer " + n);
  }
  await ask("Explain Figure 2", 1);
  await ask("Explain in depth", 2);
  fireEvent.click(screen.getByTitle("New conversation"));
  await ask("Explain Figure 3", 3);
  expect(histories).toEqual([[], ["Explain Figure 2"], []]);
});

test("empty library asks for a PDF", async () => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => Response.json([])),
  );
  render(<App />);
  expect(await screen.findByText("Add your first paper")).toBeTruthy();
  expect(screen.getByTitle("Send").hasAttribute("disabled")).toBe(true);
});

test("searches all by default and sends a checked subset", async () => {
  const scopes: string[][] = [];
  const list = [
    ...papers,
    { id: "b".repeat(64), title: "Beta", pages: 3 },
    { id: "c".repeat(64), title: "Gamma", pages: 5 },
  ];
  vi.stubGlobal(
    "fetch",
    vi.fn(async (url, init) => {
      if (url !== "/api/ask") return Response.json(list);
      scopes.push(JSON.parse(init.body).documents);
      return new Response(
        'event: claim\ndata: {"text":"Result","refs":[]}\n\nevent: done\ndata: {"answered":true}\n\n',
      );
    }),
  );
  render(<App />);
  fireEvent.click(await screen.findByText(/Compare the main/));
  await screen.findByText("Result");
  fireEvent.click(screen.getByLabelText(/Alpha/));
  fireEvent.click(screen.getByLabelText(/Beta/));
  fireEvent.click(screen.getByText(/Compare the main/));
  await screen.findByText("Result");
  expect(scopes).toEqual([[], list.slice(0, 2).map((p) => p.id)]);
});
