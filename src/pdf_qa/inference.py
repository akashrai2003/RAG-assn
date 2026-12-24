"""Shared request settings for the local chat model."""

import json

CHAT_URL = "http://127.0.0.1:8189/v1/chat/completions"


def chat_request(system: str, data: dict, *, max_tokens: int, stream: bool) -> dict:
    return {
        "model": "bonsai",
        "stream": stream,
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(data, ensure_ascii=False)},
        ],
    }
