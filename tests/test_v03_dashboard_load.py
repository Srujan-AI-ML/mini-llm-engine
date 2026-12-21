# Cell 4: End-to-end tests for v0.3 dashboard, /metrics, and concurrent agent load test
import asyncio
import gc
import socket
import threading
import time

from fastapi.testclient import TestClient
import httpx
import pytest
import torch
from transformers import AutoTokenizer
import uvicorn

from mini_engine.config import DEFAULT_MODEL_DIR
from mini_engine.engine import EngineConfig, LLMEngine
from mini_engine.load_test import run_agent_load_test
from mini_engine.server import create_app
from mini_engine.weights import load_qwen2_model


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.fixture(scope="module")
def model_bundle(qwen_model_bundle):
    return qwen_model_bundle


def test_dashboard_and_metrics_endpoints(model_bundle):
    model, tokenizer = model_bundle
    engine = LLMEngine(
        model,
        tokenizer,
        config=EngineConfig(
            num_kv_blocks=128,
            enable_prefix_caching=True,
            eviction_policy="lfu",
            chunked_prefill_size=64,
        ),
        device="cuda:0",
    )
    app = create_app(engine, model_name="qwen2.5-3b-dashboard-test")

    with TestClient(app) as client:
        r_dash = client.get("/dashboard")
        assert r_dash.status_code == 200
        assert "text/html" in r_dash.headers["content-type"]
        assert "mini-engine Live Dashboard" in r_dash.text
        assert "/metrics" in r_dash.text

        r_metrics = client.get("/metrics")
        assert r_metrics.status_code == 200
        m = r_metrics.json()
        for key in (
            "active_requests",
            "waiting_requests",
            "decode_tok_per_s",
            "total_tok_per_s",
            "prefix_cache_hit_rate_pct",
            "kv_evictions",
            "eviction_policy",
            "kv_blocks_used",
            "kv_blocks_cached",
            "kv_pool_mb",
            "gpu_allocated_mb",
            "gpu_total_mb",
            "history",
        ):
            assert key in m, f"Missing key {key!r} in /metrics"

        assert m["eviction_policy"] == "lfu"
        assert m["gpu_allocated_mb"] > 0
        assert isinstance(m["history"], list) and len(m["history"]) >= 1


def test_agent_load_test_over_live_http(model_bundle):
    model, tokenizer = model_bundle
    engine = LLMEngine(
        model,
        tokenizer,
        config=EngineConfig(
            max_active_requests=4,
            block_size=16,
            num_kv_blocks=256,
            enable_prefix_caching=True,
            eviction_policy="lru",
            chunked_prefill_size=64,
        ),
        device="cuda:0",
    )
    app = create_app(engine)
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"

    uv_config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    server = uvicorn.Server(uv_config)
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    try:
        for _ in range(50):
            try:
                if httpx.get(f"{base_url}/health", timeout=1.0).status_code == 200:
                    break
            except Exception:
                time.sleep(0.1)

        report = asyncio.run(
            run_agent_load_test(
                base_url=base_url,
                num_agents=4,
                turns_per_agent=2,
                noise_requests=0,
                max_tokens=16,
                stagger_s=0.05,
            )
        )
        metrics_after = httpx.get(f"{base_url}/metrics", timeout=5.0).json()

        assert report.total_requests == 8
        assert report.succeeded == 8
        assert report.failed == 0
        assert report.prefix_hit_rate_pct > 25.0
        assert report.agg_decode_tok_per_s > 0.0
        assert metrics_after["kv_blocks_used"] == 0
        assert metrics_after["completed_requests"] == 8
    finally:
        server.should_exit = True
        thread.join(timeout=5)
        del server, uv_config, app, engine
