"""Minimal streaming client example for mini-engine OpenAI-compatible API."""
import argparse
import json
import httpx


def stream_chat(base_url: str, prompt: str, api_key: str = "") -> None:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "messages": [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 128,
        "temperature": 0.7,
        "stream": True,
    }

    with httpx.stream(
        "POST",
        f"{base_url.rstrip('/')}/v1/chat/completions",
        headers=headers,
        json=payload,
        timeout=60.0,
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line or not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            delta = chunk["choices"][0]["delta"].get("content", "")
            if delta:
                print(delta, end="", flush=True)
    print()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="[http://127.0.0.1:8000](http://127.0.0.1:8000)")
    p.add_argument("--prompt", default="Explain paged KV caching in two short sentences.")
    p.add_argument("--api-key", default="")
    args = p.parse_args()
    stream_chat(args.url, args.prompt, args.api_key)
