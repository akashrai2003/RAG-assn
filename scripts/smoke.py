"""Exercise the running app over the public interface, including the streamed result."""

import json

import httpx


def main():
    with httpx.Client(base_url="http://127.0.0.1:8765", timeout=90, trust_env=False) as client:
        health = client.get("/api/health").raise_for_status().json()
        assert health["generator"] and health["embedder"]
        assert client.get("/api/document").content.startswith(b"%PDF")
        for n in range(1, 10):
            assert client.get(f"/api/equations/{n}").content.startswith(b"\x89PNG")
        for question, expected in [
            ("Compare Speciale and Thinking on AIME 2025.", ["2.9", "7k"]),
            ("What is the non-thinking Terminal Bench score?", ["Claude Code", "37.1", "39.3"]),
            ("What does Equation 1 measure?", ["Equation 1", "token"]),
        ]:
            with client.stream("POST", "/api/ask", json={"text": question}) as response:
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
            assert all(word in text for word in expected)
            assert all(item["refs"] for item in claims)


if __name__ == "__main__":
    main()
