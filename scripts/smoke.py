"""Exercise the running app over the public interface, including the streamed result."""

import json

import httpx


def main():
    with httpx.Client(base_url="http://127.0.0.1:8765", timeout=90, trust_env=False) as client:
        health = client.get("/api/health").raise_for_status().json()
        assert health["generator"] and health["embedder"]
        papers = client.get("/api/papers").raise_for_status().json()
        if not papers:
            raise SystemExit("Upload a searchable PDF before running the smoke test.")
        paper = papers[0]["id"]
        assert client.get("/api/document", params={"id": paper}).content.startswith(b"%PDF")
        for question in ["What is the main contribution of this paper?"]:
            with client.stream(
                "POST", "/api/ask", json={"text": question, "documents": [paper]}
            ) as response:
                response.raise_for_status()
                events = []
                for line in response.iter_lines():
                    if line.startswith("event: "):
                        name = line[7:]
                    if line.startswith("data: "):
                        events.append((name, json.loads(line[6:])))
            assert events[-1][0] == "done" and events[-1][1]["answered"]
            claims = [data for name, data in events if name == "claim"]
            text = " ".join(item["text"] for item in claims)
            print(question, text, events[-1][1], flush=True)
            assert all(
                b["paper"] == paper
                for name, data in events
                if name == "sources"
                for b in data["blocks"]
            )
            assert all(item["refs"] for item in claims)


if __name__ == "__main__":
    main()
