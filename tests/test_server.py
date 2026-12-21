# Cell 4: End-to-end API tests for OpenAI-compatible server, streaming, concurrency, and OOM
from concurrent.futures import ThreadPoolExecutor
import gc
import json

from fastapi.testclient import TestClient
import pytest
import torch
from transformers import AutoTokenizer

from mini_engine.config import DEFAULT_MODEL_DIR
from mini_engine.engine import EngineConfig, LLMEngine
from mini_engine.server import create_app
from mini_engine.weights import load_qwen2_model


@pytest.fixture(scope="module")
def model_and_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR)
    model = load_qwen2_model(DEFAULT_MODEL_DIR, device="cuda:0", dtype=torch.float16)
    yield model, tokenizer
    del model
    gc.collect()
    torch.cuda.empty_cache()


def _parse_sse_text(lines) -> tuple[str, str | None, bool]:
    text_parts = []
    finish_reason = None
    saw_done = False
    for raw in lines:
        if not raw or not raw.startswith("data: "):
            continue
        payload = raw[len("data: ") :].strip()
        if payload == "[DONE]":
            saw_done = True
            break
        data = json.loads(payload)
        choice = data["choices"][0]
        delta = choice.get("delta", {})
        if "content" in delta and delta["content"]:
            text_parts.append(delta["content"])
        if choice.get("finish_reason") is not None:
            finish_reason = choice["finish_reason"]
    return "".join(text_parts), finish_reason, saw_done


def test_health_and_models_endpoints(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    engine = LLMEngine(model, tokenizer, config=EngineConfig(num_kv_blocks=64), device="cuda:0")
    app = create_app(engine, model_name="qwen2.5-3b-test")

    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        h = r_health.json()
        assert h["status"] == "ok"
        assert h["model"] == "qwen2.5-3b-test"
        assert h["kv_blocks_used"] == 0

        r_models = client.get("/v1/models")
        assert r_models.status_code == 200
        m = r_models.json()
        assert m["object"] == "list"
        assert m["data"][0]["id"] == "qwen2.5-3b-test"


def test_chat_completions_non_streaming_and_streaming_match(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    engine = LLMEngine(model, tokenizer, config=EngineConfig(num_kv_blocks=128), device="cuda:0")
    app = create_app(engine)

    payload = {
        "messages": [{"role": "user", "content": "Say the capital of France in one word."}],
        "max_tokens": 16,
        "temperature": 0.0,
        "stream": False,
    }

    with TestClient(app) as client:
        # 1. Non-streaming
        resp = client.post("/v1/chat/completions", json=payload)
        assert resp.status_code == 200
        body = resp.json()
        assert body["object"] == "chat.completion"
        non_stream_text = body["choices"][0]["message"]["content"]
        assert "Paris" in non_stream_text
        assert body["usage"]["prompt_tokens"] > 0
        assert body["usage"]["completion_tokens"] > 0

        # 2. Streaming SSE
        stream_payload = {**payload, "stream": True}
        with client.stream("POST", "/v1/chat/completions", json=stream_payload) as sresp:
            assert sresp.status_code == 200
            assert "text/event-stream" in sresp.headers["content-type"]
            stream_text, finish_reason, saw_done = _parse_sse_text(sresp.iter_lines())

        assert saw_done is True
        assert finish_reason in ("stop", "length")
        assert stream_text == non_stream_text
        assert client.get("/health").json()["kv_blocks_used"] == 0


def test_concurrent_requests_over_http(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    engine = LLMEngine(
        model,
        tokenizer,
        config=EngineConfig(max_active_requests=4, num_kv_blocks=128),
        device="cuda:0",
    )
    app = create_app(engine)

    prompts = [
        "What is 2 + 2? Answer with just the number.",
        "Name the largest planet in our solar system in one word.",
        "What color is a clear daytime sky? One word.",
    ]

    with TestClient(app) as client:
        def call_api(prompt: str):
            r = client.post(
                "/v1/chat/completions",
                json={
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 12,
                    "temperature": 0.0,
                    "stream": False,
                },
            )
            return r.status_code, r.json()["choices"][0]["message"]["content"]

        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(call_api, prompts))

        for status, text in results:
            assert status == 200
            assert text.strip() != ""

        assert "4" in results[0][1]
        assert "Jupiter" in results[1][1]
        assert client.get("/health").json()["kv_blocks_used"] == 0


def test_request_limits_and_oom_http_errors(model_and_tokenizer):
    model, tokenizer = model_and_tokenizer
    tiny_engine = LLMEngine(
        model,
        tokenizer,
        config=EngineConfig(
            max_prompt_tokens=64,
            max_new_tokens_limit=32,
            block_size=8,
            num_kv_blocks=2,  # Only 16 tokens total KV capacity -> triggers OOM cleanly
        ),
        device="cuda:0",
    )
    app = create_app(tiny_engine)

    with TestClient(app) as client:
        # 1. Empty messages -> 400
        r_empty = client.post("/v1/chat/completions", json={"messages": []})
        assert r_empty.status_code == 400
        assert r_empty.json()["error"]["code"] == "empty_messages"

        # 2. max_tokens above engine limit -> 400
        r_limit = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 999},
        )
        assert r_limit.status_code == 400
        assert r_limit.json()["error"]["code"] == "request_limit_exceeded"

        # 3. Prompt exceeds tiny 16-token KV pool (chat template alone is ~30 tokens) -> 503 OOM
        r_oom = client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": "Hello world"}], "max_tokens": 8},
        )
        assert r_oom.status_code == 503
        assert r_oom.json()["error"]["code"] == "kv_cache_oom"
        assert client.get("/health").json()["kv_blocks_used"] == 0
